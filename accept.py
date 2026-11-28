from typing import Any

from psycopg.types.json import Jsonb

import catalogue
import llm

VERDICTS = ("duplicate", "enrichment", "new_source", "new_dataset", "needs_review")


class AcceptError(ValueError):
    """
    A decision that cannot be applied. `code` says why, so api.py can choose the HTTP status:
    not_draft, no_proposal, needs_review, stale (409); bad_verdict, bad_target (422);
    target_not_found (404).
    """

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def snapshot(conn, entry_id):
    """The part of an entry that a decision can change, for entry_history."""
    c = catalogue.card(conn, entry_id)
    s = c["schema"]
    return {
        "status": c["status"],
        "source": s["sumber_singkatan"] or s["sumber_data"],
        "sumber_key": c["sumber_key"],
        "years": c["years"],
        "columns": [
            {
                "nama_kolom": k["nama_kolom"],
                "nama_elemen": k["nama_elemen"],
                "tipe_data": k["tipe_data"],
            }
            for k in s["kolom"]
        ],
    }


def write_history(conn, entry_id, action, before, after, decided_by, **links):
    """One entry_history row; `links` may give proposal_id, submission_id, proposed_verdict."""
    conn.execute(
        """INSERT INTO entry_history (entry_id, proposal_id, submission_id, proposed_verdict,
                                      action, before, after, decided_by)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
        (
            entry_id,
            links.get("proposal_id"),
            links.get("submission_id"),
            links.get("proposed_verdict"),
            action,
            None if before is None else Jsonb(before),
            None if after is None else Jsonb(after),
            decided_by,
        ),
    )


def record_auto_accept(conn, entry_id, submission_id=None):
    """History of an entry that was accepted because the catalogue was empty (scenario 1)."""
    write_history(
        conn,
        entry_id,
        "auto_accepted",
        None,
        snapshot(conn, entry_id),
        "system",
        submission_id=submission_id,
    )


def draft_and_proposal(conn, entry_id):
    """The draft and its open proposal (None if it has none); raises if it is not a draft."""
    new = catalogue.card(conn, entry_id)
    if new["status"] != "draft":
        raise AcceptError(
            "not_draft",
            f"entry {entry_id} is {new['status']}, only a draft can be decided",
        )
    return new, catalogue.open_proposal(conn, entry_id)


def check_acceptable(conn, entry_id, verdict=None, target_id=None):
    """
    What accepting this draft would apply; raises AcceptError if it cannot be accepted (yet)

    Args:
        verdict: the reviewer's own verdict; None takes the proposal's
        target_id: the reviewer's own target entry; None takes the proposal's match

    Return:
        (proposal, verdict, target_id); target_id is None for new_dataset
    """
    _, p = draft_and_proposal(conn, entry_id)
    if p is None:
        raise AcceptError(
            "no_proposal", f"entry {entry_id} has no open proposal; run match first"
        )
    if verdict is None:
        if p["verdict"] == "needs_review":
            raise AcceptError(
                "needs_review",
                "needs_review cannot be accepted as it is; choose a verdict first",
            )
        verdict = p["verdict"]
    elif verdict not in VERDICTS or verdict == "needs_review":
        raise AcceptError(
            "bad_verdict", f"{verdict!r} is not a verdict that can be applied"
        )
    if verdict == "new_dataset":
        return p, verdict, None

    target_id = p["match_id"] if target_id is None else target_id
    if target_id is None:
        raise AcceptError("bad_target", f"{verdict} needs a target entry")
    if target_id == entry_id:
        raise AcceptError("bad_target", "an entry cannot be its own target")
    try:
        tgt = catalogue.card(conn, target_id)
    except ValueError:
        raise AcceptError(
            "target_not_found", f"entry {target_id} does not exist"
        ) from None
    if tgt["status"] != "accepted":
        code = "stale" if target_id == p["match_id"] else "bad_target"
        raise AcceptError(
            code, f"entry {target_id} is {tgt['status']}, not accepted; run match again"
        )
    # enrichment and duplicate compare years and columns with the matcher's target, which
    # must still be as the matcher saw it; a rejected or duplicate decision leaves it
    # unchanged (before = after). new_source only joins its dataset.
    if verdict in ("enrichment", "duplicate") and target_id == p["match_id"]:
        changed = conn.execute(
            """SELECT 1 FROM entry_history WHERE entry_id = %s AND decided_at > %s
            AND before IS DISTINCT FROM after""",
            (target_id, p["created_at"]),
        ).fetchone()
        if changed:
            raise AcceptError(
                "stale",
                f"entry {target_id} changed after this proposal was made; run match again",
            )
    return p, verdict, target_id


def plan_merge(conn, tgt_id, new) -> dict[str, Any]:
    """
    What accepting an enrichment writes into the target, worked out before the transaction

    Return:
        dict with the merged schema, the added columns, the position of the first
        added column, the embedded text and its vector (None if the text is unchanged)
    """
    t = catalogue.card(conn, tgt_id)
    schema = dict(t["schema"])
    schema["tahun"] = sorted(set(t["years"]) | set(new["years"]))
    added = [k for k in new["schema"]["kolom"] if k["nama_kolom"] not in t["columns"]]
    schema["kolom"] = schema["kolom"] + added
    doc = catalogue.embed_text(schema)
    row = conn.execute(
        "SELECT doc_text FROM embedding WHERE entry_id = %s", (tgt_id,)
    ).fetchone()
    vector = None if row is not None and row[0] == doc else llm.embed([doc])[0]
    return {
        "schema": schema,
        "added": added,
        "first_position": len(t["columns"]) + 1,
        "doc": doc,
        "vector": vector,
    }


def accept(
    conn,
    entry_id,
    decided_by="reviewer",
    verdict=None,
    target_id=None,
    submission_id=None,
):
    """
    Apply a draft's open proposal in one transaction; returns (verdict, target_id).

    A reviewer may give their own verdict and target; the history row then keeps
    both the applied verdict (action) and the proposed one (proposed_verdict).
    """
    p, verdict, tgt_id = check_acceptable(conn, entry_id, verdict, target_id)
    new = catalogue.card(conn, entry_id)
    merge = plan_merge(conn, tgt_id, new) if verdict == "enrichment" else None
    links = {
        "proposal_id": p["id"],
        "submission_id": submission_id,
        "proposed_verdict": p["verdict"],
    }

    with conn.transaction():
        if verdict in ("enrichment", "duplicate"):
            before = snapshot(conn, tgt_id)
            if merge is not None:
                conn.execute(
                    "UPDATE entry SET schema = %s, years = %s WHERE id = %s",
                    (Jsonb(merge["schema"]), Jsonb(merge["schema"]["tahun"]), tgt_id),
                )
                for pos, k in enumerate(merge["added"], merge["first_position"]):
                    conn.execute(
                        """INSERT INTO entry_column (entry_id, position, nama_kolom, nama_elemen,
                                                    peran, tipe_data, format_panjang, keterangan)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                        (
                            tgt_id,
                            pos,
                            k["nama_kolom"],
                            k["nama_elemen"],
                            k["peran"],
                            k["tipe_data"],
                            k["format_panjang"],
                            k["keterangan"],
                        ),
                    )
                if merge["vector"] is not None:
                    conn.execute(
                        """UPDATE embedding SET model = %s, doc_text = %s, vector = %s
                        WHERE entry_id = %s""",
                        (llm.EMBED_MODEL, merge["doc"], merge["vector"], tgt_id),
                    )
            conn.execute(
                "UPDATE entry SET status = 'merged', merged_into = %s WHERE id = %s",
                (tgt_id, entry_id),
            )
            write_history(
                conn,
                tgt_id,
                verdict,
                before,
                snapshot(conn, tgt_id),
                decided_by,
                **links,
            )
        else:  # new_source joins the target's dataset; new_dataset gets its own
            if verdict == "new_source":
                dataset_id = catalogue.card(conn, tgt_id)["dataset_id"]
            else:
                dataset_id = catalogue.upsert_dataset(
                    conn, new["schema"]["nama_dataset"]
                )
            conn.execute(
                "UPDATE entry SET status = 'accepted', dataset_id = %s WHERE id = %s",
                (dataset_id, entry_id),
            )
            write_history(
                conn,
                entry_id,
                verdict,
                None,
                snapshot(conn, entry_id),
                decided_by,
                **links,
            )
        conn.execute(
            "UPDATE proposal SET status = 'accepted' WHERE id = %s", (p["id"],)
        )
    return verdict, tgt_id


def reject(conn, entry_id, decided_by="reviewer", submission_id=None):
    """
    Delete a draft, with its columns, vector and proposals; the catalogue is unchanged.

    If the proposal pointed at an accepted entry, that entry's history gets a
    'rejected' row (before = after), so its history shows what was turned down.
    Returns the rejected proposal's verdict, or None if the draft had no proposal.
    """
    _, p = draft_and_proposal(conn, entry_id)
    with conn.transaction():
        if p is not None and p["match_id"] is not None:
            tgt = catalogue.card(conn, p["match_id"])
            if tgt["status"] == "accepted":
                snap = snapshot(conn, tgt["id"])
                write_history(
                    conn,
                    tgt["id"],
                    "rejected",
                    snap,
                    snap,
                    decided_by,
                    submission_id=submission_id,
                    proposed_verdict=p["verdict"],
                )
        conn.execute("DELETE FROM entry WHERE id = %s", (entry_id,))
    return None if p is None else p["verdict"]
