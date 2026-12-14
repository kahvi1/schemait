"""
Runs uploaded files through the pipeline in one background thread, one file at a time:
one at a time keeps the order of uploads and the load on the LLM API predictable.
"""

import logging
import queue
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path

from psycopg.types.json import Jsonb

import accept
import api_models
import catalogue
import extract
import llm
import matcher

log = logging.getLogger("schemait.worker")

# progress (0-100) and the message the UI shows while a job runs
STEPS = {
    "reading": (10, "Membaca berkas."),
    "meaning": (20, "LLM menulis makna berkas."),
    "schema": (50, "LLM menyusun kartu skema."),
    "matching": (80, "Mencocokkan dengan katalog."),
}

_queue: queue.Queue[str] = queue.Queue()
_thread: threading.Thread | None = None


def enqueue(submission_id):
    """Process this submission after the ones already waiting."""
    _queue.put(submission_id)


def start():
    """Start the worker thread, once."""
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_loop, name="schemait-worker", daemon=True)
        _thread.start()


def _loop():
    while True:
        submission_id = _queue.get()
        try:
            process(submission_id)
        finally:
            _queue.task_done()


def recover(conn):
    """Jobs that were running when the server stopped cannot resume: mark them failed."""
    conn.execute(
        """UPDATE submission SET job_status = 'failed',
                  message = 'Server berhenti saat memproses berkas ini. Unggah ulang berkas.'
        WHERE job_status = 'processing'"""
    )


def set_step(conn, submission_id, step):
    progress, message = STEPS[step]
    conn.execute(
        "UPDATE submission SET progress = %s, message = %s WHERE id = %s",
        (progress, message, submission_id),
    )


def process(submission_id):
    """Extract, store and match one submission; a failure is recorded on the job, not raised."""
    conn = catalogue.connect(catalogue.DB_SCHEMA)
    try:
        run(conn, submission_id)
    except Exception as e:  # the job must end as failed, whatever went wrong
        log.exception("submission %s failed", submission_id)
        conn.execute(
            "UPDATE submission SET job_status = 'failed', message = %s WHERE id = %s",
            (api_models.short(f"Gagal: {e}", 500), submission_id),
        )
    finally:
        conn.close()


def run(conn, submission_id):
    row = conn.execute(
        "SELECT file_name, sheet, file_bytes FROM submission WHERE id = %s",
        (submission_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"submission {submission_id} does not exist")
    file_name, sheet, file_bytes = row
    set_step(conn, submission_id, "reading")
    llm.check_models()
    # the loader reads a path, and the file name is part of what the LLM reads
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / file_name
        path.write_bytes(file_bytes)
        ext = extract.extract_schema(
            path, sheet, on_step=lambda step: set_step(conn, submission_id, step)
        )
    set_step(conn, submission_id, "matching")

    if catalogue.count_accepted(conn) == 0:
        auto_accept(conn, submission_id, ext)
        return
    entry_id = catalogue.store_card(conn, ext, "draft")
    conn.execute(
        "UPDATE submission SET entry_id = %s WHERE id = %s", (entry_id, submission_id)
    )
    propose(conn, submission_id, entry_id)


def propose(conn, submission_id, entry_id):
    """Match the draft and store the result on its submission, as the API shows it."""
    res = matcher.match(conn, entry_id)
    new = catalogue.card(conn, entry_id)
    tgt = None if res["match_id"] is None else catalogue.card(conn, res["match_id"])
    proposal = {
        "verdict": res["verdict"],
        # only None if the catalogue had no accepted entry, which auto_accept handles
        "similarity": res["similarity"] or 0.0,
        "reason": res["proposal_text"],
        "incoming": api_models.schema_card(new["schema"]),
        "matched": None if tgt is None else api_models.entry_ref(tgt),
    }
    reason = res["judge"]["reason"] if res["judge"] else res["proposal_text"]
    conn.execute(
        """UPDATE submission SET status = 'draft', verdict = %s, similarity = %s,
                  matched_file_name = %s, reason_short = %s, proposal = %s,
                  job_status = 'completed', progress = 100, message = %s
        WHERE id = %s""",
        (
            res["verdict"],
            res["similarity"],
            None if tgt is None else tgt["file_name"],
            api_models.short(reason),
            Jsonb(proposal),
            "Selesai. Proposal menunggu keputusan reviewer.",
            submission_id,
        ),
    )


def auto_accept(conn, submission_id, ext):
    """Scenario 1: the catalogue is empty, so the file becomes its first accepted entry."""
    decision = {
        "action": "accept",
        "verdict": "new_dataset",
        "target_entry_id": None,
        "note": "Katalog kosong: berkas pertama diterima otomatis.",
        "decided_by": "system",
        "decided_at": datetime.now(UTC).isoformat(),
    }
    with conn.transaction():
        entry_id = catalogue.store_card(conn, ext, "accepted")
        accept.record_auto_accept(conn, entry_id, submission_id)
        decision["target_entry_id"] = str(entry_id)
        conn.execute(
            """UPDATE submission SET entry_id = %s, status = 'accepted', verdict = 'new_dataset',
                      decision = %s, job_status = 'completed', progress = 100, message = %s
            WHERE id = %s""",
            (
                entry_id,
                Jsonb(decision),
                "Selesai. Katalog kosong: diterima otomatis sebagai dataset baru.",
                submission_id,
            ),
        )
