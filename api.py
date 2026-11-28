"""
HTTP API for the UI, following its contract v1.1.0 (github.com/Dinars34/schema-matcher).

Run from the project folder with the .venv active, reachable from the same Wi-Fi:

    uvicorn api:app --host 0.0.0.0 --port 8000

Environment variables:
    SCHEMAIT_UI_DIR        the UI's built `web/dist` folder; served at / if set
    SCHEMAIT_CORS_ORIGINS  extra allowed origins, comma-separated (private-network
                           addresses such as http://192.168.1.5:5173 are always allowed)
"""

import hashlib
import io
import os
import re
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, LiteralString
from urllib.parse import quote

import psycopg
from fastapi import APIRouter, Depends, FastAPI, File, Form, Query, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from python_calamine import CalamineError, CalamineWorkbook
from starlette.exceptions import HTTPException as StarletteHTTPException

import accept
import api_models as m
import catalogue
import worker

VERSION = "0.1.0"
MAX_FILE_SIZE = 50 * 1024 * 1024
MAX_REPORT_ROWS = 1000
MAX_REPORT_IDS = 100
XLSX_MAGIC = b"PK"
XLS_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")

# The Kamus holds staff names, phone numbers and e-mails (CLAUDE.md, Privacy): refuse it
# by its sheet names and header, without reading any cell below the first row.
PRIVATE_SHEETS = {"otorisasi", "struktur dan elemen"}
PRIVATE_COLUMNS = ("penanggung jawab", "review by pusdatin")

# browsers on the same Wi-Fi or hotspot: private-network addresses and .local names
LAN_ORIGINS = (
    r"https?://(localhost|127\.0\.0\.1|10(\.\d{1,3}){3}|192\.168(\.\d{1,3}){2}"
    r"|172\.(1[6-9]|2\d|3[01])(\.\d{1,3}){2}|[A-Za-z0-9-]+\.local)(:\d+)?"
)

SUMMARY_COLUMNS: LiteralString = """id, file_name, sheet, size_bytes, sha256, uploaded_at,
    status, verdict, similarity, matched_file_name, reason_short"""

# HTTP status for each accept.AcceptError code
ACCEPT_ERROR_STATUS = {
    "not_draft": 409,
    "no_proposal": 409,
    "needs_review": 409,
    "stale": 409,
    "bad_verdict": 422,
    "bad_target": 422,
    "target_not_found": 404,
}
ERROR_CODE = {404: "not_found", 409: "conflict", 422: "validation_error"}


class ApiError(Exception):
    """An error answered with the contract's ErrorResponse."""

    def __init__(self, status, message, code=None, details=None):
        super().__init__(message)
        self.status = status
        self.code = code or ERROR_CODE.get(status, "error")
        self.message = message
        self.details = details


def error_response(status, code, message, details=None):
    return JSONResponse(
        status_code=status,
        content={"code": code, "message": message, "details": details},
    )


def get_conn():
    """One database connection per request, closed afterwards."""
    conn = catalogue.connect(catalogue.DB_SCHEMA)
    try:
        yield conn
    finally:
        conn.close()


Conn = Annotated[psycopg.Connection, Depends(get_conn)]
Page = Annotated[int, Query(ge=1)]
PageSize = Annotated[int, Query(ge=1, le=100)]
Sort = Literal["uploaded_at", "-uploaded_at"]
StatusFilter = Annotated[m.SubmissionStatus | None, Query(alias="status")]

router = APIRouter()


# --- health


@router.get("/health", response_model=m.HealthResponse, tags=["health"])
def read_health():
    return {"status": "ok", "version": VERSION}


# --- submissions and jobs


def safe_filename(filename):
    """The uploaded file's own name, without folders or control characters."""
    name = PurePosixPath((filename or "").replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).replace('"', "").strip()
    if not name or name in {".", ".."}:
        name = "upload.xlsx"
    return name[:255]


def check_workbook(content, suffix, sheet):
    """
    The sheet to process; raises ApiError if the bytes are no workbook of this kind,
    the sheet is missing or ambiguous, or the workbook looks like the Kamus
    """
    magic = XLSX_MAGIC if suffix == ".xlsx" else XLS_MAGIC
    try:
        if not content.startswith(magic):
            raise CalamineError("wrong signature")
        wb = CalamineWorkbook.from_filelike(io.BytesIO(content))
        names = wb.sheet_names
    except CalamineError:
        raise ApiError(
            415,
            "Isi file tidak sesuai dengan format workbook yang dinyatakan.",
            "unsupported_media_type",
        ) from None
    if any(n.strip().casefold() in PRIVATE_SHEETS for n in names):
        raise ApiError(
            422, "Workbook ini tampak seperti Kamus Data (berisi data pribadi staf)."
        )
    if sheet is None:
        if len(names) != 1:
            raise ApiError(
                422,
                f"Workbook berisi {len(names)} sheet ({', '.join(names)}). Pilih satu sheet.",
            )
        sheet = names[0]
    elif sheet not in names:
        raise ApiError(422, f"Sheet {sheet!r} tidak ada di workbook.")
    header = wb.get_sheet_by_name(sheet).to_python(nrows=1)
    header_text = " ".join(str(v) for v in (header[0] if header else [])).casefold()
    if any(c in header_text for c in PRIVATE_COLUMNS):
        raise ApiError(
            422, "Sheet ini berisi kolom data pribadi staf dan tidak diproses."
        )
    return sheet


@router.post(
    "/submissions",
    status_code=202,
    response_model=m.UploadResponse,
    responses={s: {"model": m.ErrorResponse} for s in (400, 413, 415, 422)},
    tags=["submissions"],
)
def create_submission(
    conn: Conn,
    response: Response,
    file: Annotated[UploadFile, File()],
    sheet: Annotated[str | None, Form()] = None,
):
    file_name = safe_filename(file.filename)
    suffix = PurePosixPath(file_name).suffix.casefold()
    if suffix not in {".xlsx", ".xls"}:
        raise ApiError(
            415,
            "Format file tidak didukung. Unggah workbook .xlsx atau .xls yang valid.",
            "unsupported_media_type",
        )
    content = file.file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise ApiError(
            413, "Ukuran file terlalu besar. Maksimal 50 MB.", "payload_too_large"
        )
    sheet = check_workbook(
        content, suffix, sheet.strip() if sheet and sheet.strip() else None
    )

    submission_id = f"sub_{secrets.token_hex(6)}"
    job_id = f"job_{secrets.token_hex(6)}"
    sha256 = hashlib.sha256(content).hexdigest()
    conn.execute(
        """INSERT INTO submission (id, job_id, file_name, sheet, size_bytes, sha256, file_bytes)
        VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (submission_id, job_id, file_name, sheet, len(content), sha256, content),
    )
    worker.enqueue(submission_id)
    response.headers["Location"] = f"/jobs/{job_id}"
    return {
        "job_id": job_id,
        "submission_id": submission_id,
        "file_name": file_name,
        "size_bytes": len(content),
        "sha256": sha256,
        "status": "processing",
    }


@router.get(
    "/jobs/{job_id}",
    response_model=m.JobStatusResponse,
    responses={s: {"model": m.ErrorResponse} for s in (404, 422)},
    tags=["jobs"],
)
def get_job_status(conn: Conn, job_id: str):
    row = conn.execute(
        "SELECT job_id, job_status, progress, message FROM submission WHERE job_id = %s",
        (job_id,),
    ).fetchone()
    if row is None:
        raise ApiError(404, "Job not found.")
    return {"job_id": row[0], "status": row[1], "progress": row[2], "message": row[3]}


def submission_where(status, verdict, uploaded_from, uploaded_to, ids=None):
    """WHERE clause and its parameters for the submission filters of the contract."""
    if uploaded_from and uploaded_to and uploaded_from > uploaded_to:
        raise ApiError(422, "uploaded_from harus sebelum uploaded_to.")
    clauses: list[LiteralString] = []
    params: list[Any] = []
    if status is not None:
        clauses.append("status = %s")
        params.append(status.value)
    if verdict is not None:
        clauses.append("verdict = %s")
        params.append(verdict.value)
    if uploaded_from is not None:
        clauses.append("(uploaded_at AT TIME ZONE 'UTC')::date >= %s")
        params.append(uploaded_from)
    if uploaded_to is not None:
        clauses.append("(uploaded_at AT TIME ZONE 'UTC')::date <= %s")
        params.append(uploaded_to)
    if ids is not None:
        clauses.append("id = ANY(%s)")
        params.append(ids)
    where: LiteralString = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def summary(row):
    """A submission row as the contract's Submission (no proposal, decision or bytes)."""
    keys = (
        "id file_name sheet size_bytes sha256 uploaded_at status verdict "
        "matched_file_name reason_short"
    ).split()
    out = {k: row[k] for k in keys}
    out["similarity"] = None if row["similarity"] is None else float(row["similarity"])
    return out


@router.get(
    "/submissions",
    response_model=m.SubmissionPage,
    responses={422: {"model": m.ErrorResponse}},
    tags=["submissions"],
)
def read_submissions(
    conn: Conn,
    page: Page = 1,
    page_size: PageSize = 10,
    status: StatusFilter = None,
    verdict: m.Verdict | None = None,
    uploaded_from: date | None = None,
    uploaded_to: date | None = None,
    sort: Sort = "-uploaded_at",
):
    where, params = submission_where(status, verdict, uploaded_from, uploaded_to)
    order: LiteralString = "ASC" if sort == "uploaded_at" else "DESC"
    with conn.cursor(row_factory=dict_row) as cur:
        total = cur.execute(
            f"SELECT count(*) AS n FROM submission {where}", params
        ).fetchone()
        rows = cur.execute(
            f"""SELECT {SUMMARY_COLUMNS} FROM submission {where}
            ORDER BY uploaded_at {order}, id LIMIT %s OFFSET %s""",
            [*params, page_size, (page - 1) * page_size],
        ).fetchall()
    return {
        "items": [summary(r) for r in rows],
        "total": total["n"] if total else 0,
        "page": page,
        "page_size": page_size,
    }


def submission_row(conn, submission_id):
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            f"""SELECT {SUMMARY_COLUMNS}, job_status, entry_id, proposal, decision
            FROM submission WHERE id = %s""",
            (submission_id,),
        ).fetchone()
    if row is None:
        raise ApiError(404, "Submission not found.")
    return row


@router.get(
    "/submissions/{submission_id}",
    response_model=m.SubmissionDetail,
    responses={s: {"model": m.ErrorResponse} for s in (404, 422)},
    tags=["submissions"],
)
def read_submission_by_id(conn: Conn, submission_id: str):
    row = submission_row(conn, submission_id)
    return {**summary(row), "proposal": row["proposal"], "decision": row["decision"]}


@router.get(
    "/submissions/{submission_id}/file",
    responses={
        200: {
            "description": "Original uploaded bytes",
            "content": {
                "application/octet-stream": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
        },
        404: {"model": m.ErrorResponse},
        422: {"model": m.ErrorResponse},
    },
    tags=["submissions"],
)
def download_submission_file(conn: Conn, submission_id: str):
    row = conn.execute(
        "SELECT file_bytes, file_name FROM submission WHERE id = %s", (submission_id,)
    ).fetchone()
    if row is None:
        raise ApiError(404, "Submission not found.")
    return Response(
        content=bytes(row[0]),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(row[1])}"
        },
    )


@router.post(
    "/submissions/{submission_id}/decision",
    response_model=m.DecisionResponse,
    responses={s: {"model": m.ErrorResponse} for s in (404, 409, 422)},
    tags=["submissions"],
)
def make_submission_decision(
    conn: Conn, submission_id: str, decision: m.DecisionRequest
):
    row = submission_row(conn, submission_id)
    if row["status"] in ("accepted", "merged", "rejected") or row["decision"]:
        raise ApiError(409, "Submission sudah diputuskan.")
    if row["status"] == "processing" or row["entry_id"] is None:
        raise ApiError(409, "Submission masih diproses atau gagal diproses.")
    target_id = None
    if decision.target_entry_id:
        if not decision.target_entry_id.isdigit():
            raise ApiError(
                422, f"target_entry_id {decision.target_entry_id!r} tidak dikenal."
            )
        target_id = int(decision.target_entry_id)
    decided_by = decision.decided_by or "reviewer"
    record = {
        "action": decision.action,
        "note": decision.note,
        "decided_by": decision.decided_by,
        "decided_at": datetime.now(UTC).isoformat(),
    }
    try:
        with conn.transaction():
            if decision.action == "reject":
                accept.reject(conn, row["entry_id"], decided_by, submission_id)
                status, verdict, target = "rejected", row["verdict"], None
            else:
                verdict, tgt = accept.accept(
                    conn,
                    row["entry_id"],
                    decided_by,
                    verdict=None
                    if decision.verdict is None
                    else decision.verdict.value,
                    target_id=target_id,
                    submission_id=submission_id,
                )
                new_entry = verdict in ("new_dataset", "new_source")
                status = "accepted" if new_entry else "merged"
                target = str(row["entry_id"] if new_entry else tgt)
            record |= {"verdict": verdict, "target_entry_id": target}
            conn.execute(
                "UPDATE submission SET status = %s, verdict = %s, decision = %s WHERE id = %s",
                (status, verdict, Jsonb(record), submission_id),
            )
    except accept.AcceptError as e:
        if e.code == "stale":
            # the UI has no "match again"; do it here, so the reviewer sees a current proposal
            worker.propose(conn, submission_id, row["entry_id"])
            raise ApiError(
                409,
                "Entri target berubah setelah proposal dibuat. "
                "Proposal sudah diperbarui; tinjau lagi sebelum memutuskan.",
            ) from None
        raise ApiError(ACCEPT_ERROR_STATUS[e.code], str(e)) from None
    return {
        "submission_id": submission_id,
        "status": status,
        "action_taken": decision.action,
        "note": decision.note,
    }


# --- catalogue: accepted entries only; drafts are submissions, merged files live on in
# the history of the entry they were merged into

ENTRY_SELECT: LiteralString = """
    SELECT e.id, e.dataset_id, e.file_name, e.status, e.years, e.schema,
           d.nama_dataset AS dataset_name,
           GREATEST(e.created_at, (SELECT max(h.decided_at) FROM entry_history h
                                   WHERE h.entry_id = e.id)) AS updated_at
    FROM entry e JOIN dataset d ON d.id = e.dataset_id
    WHERE e.status = 'accepted'"""


def entry_summary(row):
    return {
        "entry_id": str(row["id"]),
        "dataset_id": str(row["dataset_id"]),
        "file_name": row["file_name"],
        "source": m.source_name(row["schema"]),
        "status": row["status"],
        "years": row["years"],
        "updated_at": row["updated_at"],
    }


def catalogue_entry(conn, entry_id):
    """An accepted entry by its id as text; raises 404 otherwise."""
    if not entry_id.isdigit():
        raise ApiError(404, "Entry not found.")
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(f"{ENTRY_SELECT} AND e.id = %s", (int(entry_id),)).fetchone()
    if row is None:
        raise ApiError(404, "Entry not found.")
    return row


@router.get(
    "/catalog/datasets",
    response_model=m.DatasetPage,
    responses={422: {"model": m.ErrorResponse}},
    tags=["catalog"],
)
def list_datasets(
    conn: Conn, q: str | None = None, page: Page = 1, page_size: PageSize = 10
):
    pattern = f"%{q}%" if q else "%"
    with conn.cursor(row_factory=dict_row) as cur:
        total = cur.execute(
            "SELECT count(*) AS n FROM dataset WHERE nama_dataset ILIKE %s", (pattern,)
        ).fetchone()
        rows = cur.execute(
            """SELECT d.id, d.nama_dataset,
                      count(e.id) FILTER (WHERE e.status = 'accepted') AS entry_count
            FROM dataset d LEFT JOIN entry e ON e.dataset_id = d.id
            WHERE d.nama_dataset ILIKE %s
            GROUP BY d.id ORDER BY lower(d.nama_dataset), d.id LIMIT %s OFFSET %s""",
            (pattern, page_size, (page - 1) * page_size),
        ).fetchall()
    return {
        "items": [
            {
                "dataset_id": str(r["id"]),
                "name": r["nama_dataset"],
                "entry_count": r["entry_count"],
            }
            for r in rows
        ],
        "total": total["n"] if total else 0,
        "page": page,
        "page_size": page_size,
    }


@router.get(
    "/catalog/datasets/{dataset_id}/entries",
    response_model=m.EntryPage,
    responses={s: {"model": m.ErrorResponse} for s in (404, 422)},
    tags=["catalog"],
)
def list_dataset_entries(
    conn: Conn, dataset_id: str, page: Page = 1, page_size: PageSize = 10
):
    exists = (
        dataset_id.isdigit()
        and conn.execute(
            "SELECT 1 FROM dataset WHERE id = %s", (int(dataset_id),)
        ).fetchone()
    )
    if not exists:
        raise ApiError(404, "Dataset not found.")
    with conn.cursor(row_factory=dict_row) as cur:
        total = cur.execute(
            "SELECT count(*) AS n FROM entry WHERE dataset_id = %s AND status = 'accepted'",
            (int(dataset_id),),
        ).fetchone()
        rows = cur.execute(
            f"""{ENTRY_SELECT} AND e.dataset_id = %s
            ORDER BY updated_at DESC, e.id LIMIT %s OFFSET %s""",
            (int(dataset_id), page_size, (page - 1) * page_size),
        ).fetchall()
    return {
        "items": [entry_summary(r) for r in rows],
        "total": total["n"] if total else 0,
        "page": page,
        "page_size": page_size,
    }


@router.get(
    "/catalog/entries/{entry_id}",
    response_model=m.EntryDetail,
    responses={s: {"model": m.ErrorResponse} for s in (404, 422)},
    tags=["catalog"],
)
def get_entry_detail(conn: Conn, entry_id: str):
    row = catalogue_entry(conn, entry_id)
    return {
        **entry_summary(row),
        "dataset_name": row["dataset_name"],
        "columns": [m.column_info(k) for k in row["schema"]["kolom"]],
    }


@router.get(
    "/catalog/entries/{entry_id}/history",
    response_model=m.HistoryPage,
    responses={s: {"model": m.ErrorResponse} for s in (404, 422)},
    tags=["catalog"],
)
def get_entry_history(
    conn: Conn, entry_id: str, page: Page = 1, page_size: PageSize = 10
):
    row = catalogue_entry(conn, entry_id)
    with conn.cursor(row_factory=dict_row) as cur:
        total = cur.execute(
            "SELECT count(*) AS n FROM entry_history WHERE entry_id = %s", (row["id"],)
        ).fetchone()
        rows = cur.execute(
            """SELECT id, entry_id, submission_id, action, decided_by, decided_at, before, after
            FROM entry_history WHERE entry_id = %s
            ORDER BY decided_at DESC, id DESC LIMIT %s OFFSET %s""",
            (row["id"], page_size, (page - 1) * page_size),
        ).fetchall()
    items = [
        {
            "event_id": str(r["id"]),
            "entry_id": str(r["entry_id"]),
            "submission_id": r["submission_id"],
            "action": r["action"],
            "decided_by": r["decided_by"],
            "decided_at": r["decided_at"],
            "before": m.entry_snapshot(r["before"]),
            "after": m.entry_snapshot(r["after"]),
        }
        for r in rows
    ]
    return {
        "items": items,
        "total": total["n"] if total else 0,
        "page": page,
        "page_size": page_size,
    }


@router.get(
    "/catalog/search",
    response_model=m.CatalogSearchResult,
    responses={422: {"model": m.ErrorResponse}},
    tags=["catalog"],
)
def catalog_search(conn: Conn, q: Annotated[str, Query(min_length=1)]):
    pattern = f"%{q}%"
    with conn.cursor(row_factory=dict_row) as cur:
        datasets = cur.execute(
            """SELECT d.id, d.nama_dataset,
                      count(e.id) FILTER (WHERE e.status = 'accepted') AS entry_count
            FROM dataset d LEFT JOIN entry e ON e.dataset_id = d.id
            WHERE d.nama_dataset ILIKE %s GROUP BY d.id ORDER BY lower(d.nama_dataset)""",
            (pattern,),
        ).fetchall()
        columns = cur.execute(
            """SELECT c.nama_kolom, e.id, e.dataset_id, e.file_name
            FROM entry_column c JOIN entry e ON e.id = c.entry_id
            WHERE e.status = 'accepted' AND c.nama_kolom ILIKE %s
            ORDER BY lower(e.file_name), lower(c.nama_kolom)""",
            (pattern,),
        ).fetchall()
    return {
        "datasets": [
            {
                "dataset_id": str(r["id"]),
                "name": r["nama_dataset"],
                "entry_count": r["entry_count"],
            }
            for r in datasets
        ],
        "columns": [
            {
                "column_name": r["nama_kolom"],
                "entry_id": str(r["id"]),
                "dataset_id": str(r["dataset_id"]),
                "file_name": r["file_name"],
            }
            for r in columns
        ],
    }


# --- reports


@router.get(
    "/reports/submissions",
    response_model=m.ReportData,
    responses={422: {"model": m.ErrorResponse}},
    tags=["reports"],
)
def export_submissions_report(
    conn: Conn,
    status: StatusFilter = None,
    verdict: m.Verdict | None = None,
    uploaded_from: date | None = None,
    uploaded_to: date | None = None,
    ids: str | None = None,
    sort: Sort = "-uploaded_at",
):
    id_list = [v.strip() for v in ids.split(",") if v.strip()] if ids else None
    if id_list is not None and len(id_list) > MAX_REPORT_IDS:
        raise ApiError(422, f"Maksimal {MAX_REPORT_IDS} submission ID.")
    where, params = submission_where(
        status, verdict, uploaded_from, uploaded_to, id_list
    )
    order: LiteralString = "ASC" if sort == "uploaded_at" else "DESC"
    with conn.cursor(row_factory=dict_row) as cur:
        total = cur.execute(
            f"SELECT count(*) AS n FROM submission {where}", params
        ).fetchone()
        count = total["n"] if total else 0
        if count > MAX_REPORT_ROWS:
            raise ApiError(
                422,
                f"Laporan melebihi batas {MAX_REPORT_ROWS} baris.",
                "report_too_large",
            )
        rows = cur.execute(
            f"SELECT {SUMMARY_COLUMNS} FROM submission {where} ORDER BY uploaded_at {order}, id",
            params,
        ).fetchall()
    return {
        "generated_at": datetime.now(UTC),
        "total": count,
        "rows": [summary(r) for r in rows],
    }


# --- the app


class FrontDoor:
    """
    In front of the API: /api/... is the API without the prefix (what the built UI calls),
    and if a UI folder is given, its files and pages are served for browser requests.
    The UI's pages share paths with the API (/submissions, /jobs/...), so a page is
    served only for a request that asks for HTML.
    """

    API_DOCS = ("/docs", "/redoc", "/openapi.json")

    def __init__(self, app, ui_dir=None):
        self.app = app
        self.ui_dir = None if ui_dir is None else Path(ui_dir).resolve()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"]
            if path == "/api" or path.startswith("/api/"):
                rest = path[4:] or "/"
                scope = {**scope, "path": rest, "raw_path": rest.encode()}
            elif (
                self.ui_dir is not None
                and scope["method"] in ("GET", "HEAD")
                and not path.startswith(self.API_DOCS)
            ):
                file = (self.ui_dir / path.lstrip("/")).resolve()
                if file.is_file() and file.is_relative_to(self.ui_dir):
                    return await FileResponse(file)(scope, receive, send)
                accept_header = dict(scope["headers"]).get(b"accept", b"")
                if b"text/html" in accept_header:
                    index = FileResponse(self.ui_dir / "index.html")
                    return await index(scope, receive, send)
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(_app):
    conn = catalogue.connect(catalogue.DB_SCHEMA)
    try:
        catalogue.init_db(conn)
        worker.recover(conn)
    finally:
        conn.close()
    worker.start()
    yield


def create_app(ui_dir=None, cors_origins=()):
    app = FastAPI(
        title="Schema Matcher API",
        version=VERSION,
        lifespan=lifespan,
        generate_unique_id_function=lambda route: route.name,
    )
    app.include_router(router)

    @app.exception_handler(ApiError)
    async def api_error(_request, exc: ApiError):
        return error_response(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, exc: RequestValidationError):
        return error_response(
            422,
            "validation_error",
            "Request tidak valid",
            jsonable_encoder(exc.errors()),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request, exc: StarletteHTTPException):
        code = ERROR_CODE.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail))

    app.add_middleware(FrontDoor, ui_dir=ui_dir)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_origin_regex=LAN_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["Location"],
    )
    return app


app = create_app(
    os.environ.get("SCHEMAIT_UI_DIR") or None,
    [
        o.strip()
        for o in os.environ.get("SCHEMAIT_CORS_ORIGINS", "").split(",")
        if o.strip()
    ],
)
