import hashlib
import io

import numpy
import openpyxl
import pytest
from fastapi.testclient import TestClient

import api
import extract
import llm
import matcher
import worker
from test_catalogue import CARD, vec

SEED = {
    **CARD,
    "sumber_data": "SSGI",
    "sumber_singkatan": "SSGI",
    "tahun": [2021, 2022, 2024],
}
CARDS = {
    "seed.xlsx": SEED,
    "ssgi_2025.xlsx": {**SEED, "tahun": [2025]},
    "ski_2023.xlsx": {
        **SEED,
        "sumber_data": "SKI",
        "sumber_singkatan": "SKI",
        "tahun": [2023],
    },
    "copy.xlsx": SEED,
}
HEADER = ["periode", "kode_wil_dagri", "nilai"]


def workbook(sheets=None, header=None):
    """xlsx bytes; `sheets` lists the sheet names, each with a header and two rows."""
    wb = openpyxl.Workbook()
    wb.remove(wb.worksheets[0])
    for name in sheets or ["Sheet1"]:
        ws = wb.create_sheet(name)
        ws.append(header or HEADER)
        ws.append([2024, 11, 26.4])
        ws.append([2024, 12, 19.8])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@pytest.fixture
def judge(monkeypatch):
    """Fake models; set judge["verdict"] to change what the fake judge says."""
    said = {"verdict": "same"}

    def extract_schema(path, sheet=None, on_step=None):
        if path.name == "broken.xlsx":
            raise RuntimeError("Ollama is down")
        return {
            "file_name": path.name,
            "sheet": sheet,
            "meaning": "Berkas uji.",
            "schema": CARDS[path.name],
            "seconds": {"meaning": 0.0, "schema": 0.0},
        }

    monkeypatch.setattr(extract, "extract_schema", extract_schema)
    monkeypatch.setattr(llm, "check_models", lambda: None)
    monkeypatch.setattr(
        llm, "embed", lambda texts: numpy.array([vec(1, 0)] * len(texts))
    )
    monkeypatch.setattr(
        matcher,
        "judge",
        lambda a, b: {"verdict": said["verdict"], "reason": "Alasan uji."},
    )
    return said


@pytest.fixture
def client(conn, judge, monkeypatch):
    """The API on the test schema; a job runs inside the upload request."""
    monkeypatch.setattr(worker, "enqueue", worker.process)
    monkeypatch.setattr(worker, "start", lambda: None)
    with TestClient(api.create_app()) as c:
        yield c


def upload(client, name, data=None, sheet=None):
    files = {"file": (name, workbook() if data is None else data)}
    return client.post(
        "/submissions", files=files, data={} if sheet is None else {"sheet": sheet}
    )


def submit(client, name):
    """Upload a file and return the finished submission."""
    r = upload(client, name)
    assert r.status_code == 202, r.text
    return client.get(f"/submissions/{r.json()['submission_id']}").json()


def decide(client, submission_id, **body):
    return client.post(f"/submissions/{submission_id}/decision", json=body)


# --- health, upload, jobs


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "version": api.VERSION,
        "contract_version": "1.1.0",
        "features": ["queue", "catalog", "history", "report"],
    }


def test_first_upload_is_accepted_automatically(client, conn):
    data = workbook()
    r = upload(client, "seed.xlsx", data)
    assert r.status_code == 202
    body = r.json()
    assert r.headers["location"] == f"/jobs/{body['job_id']}"
    assert body["status"] == "processing"
    assert body["sha256"] == hashlib.sha256(data).hexdigest()

    job = client.get(f"/jobs/{body['job_id']}").json()
    assert (job["status"], job["progress"]) == ("completed", 100)
    s = client.get(f"/submissions/{body['submission_id']}").json()
    assert (s["status"], s["verdict"], s["proposal"], s["sheet"]) == (
        "accepted",
        "new_dataset",
        None,
        "Sheet1",
    )
    assert s["decision"]["decided_by"] == "system"
    entry_id = s["decision"]["target_entry_id"]
    events = client.get(f"/catalog/entries/{entry_id}/history").json()["items"]
    assert [e["action"] for e in events] == ["auto_accepted"]
    assert events[0]["before"] is None
    assert events[0]["after"]["years"] == [2021, 2022, 2024]


def test_second_upload_gets_a_proposal(client):
    seed = submit(client, "seed.xlsx")
    s = submit(client, "ssgi_2025.xlsx")
    assert (s["status"], s["verdict"], s["similarity"]) == ("draft", "enrichment", 1.0)
    assert s["matched_file_name"] == "seed.xlsx"
    assert s["reason_short"] == "Alasan uji."
    p = s["proposal"]
    assert p["verdict"] == "enrichment"
    assert "dengan tahun baru 2025" in p["reason"]
    assert p["incoming"]["years"] == [2025]
    assert p["incoming"]["columns"][1] == {
        "name": "kode_wil_dagri",
        "element_name": "Kode Provinsi",
        "data_type": "number",
    }
    assert p["matched"]["entry_id"] == seed["decision"]["target_entry_id"]
    assert (p["matched"]["source"], p["matched"]["dataset"]) == (
        "SSGI",
        CARD["nama_dataset"],
    )


def test_failed_job(client):
    r = upload(client, "broken.xlsx")
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "failed"
    assert job["message"] == "Gagal: Ollama is down"
    s = client.get(f"/submissions/{r.json()['submission_id']}").json()
    assert s["status"] == "processing"
    assert decide(client, s["id"], action="accept").status_code == 409


def test_unfinished_jobs_fail_on_restart(conn, judge, monkeypatch):
    monkeypatch.setattr(worker, "start", lambda: None)
    conn.execute(
        """INSERT INTO submission (id, job_id, file_name, size_bytes, sha256, file_bytes)
        VALUES ('sub_x', 'job_x', 'a.xlsx', 1, 'ab', 'x')"""
    )
    with TestClient(api.create_app()) as c:
        job = c.get("/jobs/job_x").json()
    assert job["status"] == "failed"
    assert "Unggah ulang" in job["message"]


def test_unknown_job_and_submission(client):
    for path in (
        "/jobs/job_nope",
        "/submissions/sub_nope",
        "/submissions/sub_nope/file",
    ):
        r = client.get(path)
        assert r.status_code == 404
        assert r.json()["code"] == "not_found"


def test_download_returns_the_original_bytes(client):
    data = workbook()
    r = upload(client, "seed.xlsx", data)
    f = client.get(f"/submissions/{r.json()['submission_id']}/file")
    assert f.content == data
    assert f.headers["content-disposition"] == "attachment; filename*=UTF-8''seed.xlsx"


# --- upload validation


@pytest.mark.parametrize(
    "name, data",
    [
        ("data.csv", b"periode,nilai\n2024,1\n"),
        ("seed.xlsx", b"PK this is no workbook"),
        ("seed.xls", workbook()),  # xlsx content under an .xls name
    ],
)
def test_upload_refuses_what_is_no_workbook(client, name, data):
    r = upload(client, name, data)
    assert r.status_code == 415
    assert r.json()["code"] == "unsupported_media_type"


def test_upload_too_large(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_FILE_SIZE", 100)
    r = upload(client, "seed.xlsx")
    assert (r.status_code, r.json()["code"]) == (413, "payload_too_large")


def test_upload_needs_a_sheet_when_there_are_several(client):
    data = workbook(["8", "11"])
    r = upload(client, "seed.xlsx", data)
    assert r.status_code == 422
    assert "2 sheet" in r.json()["message"]
    assert upload(client, "seed.xlsx", data, sheet="99").status_code == 422
    r = upload(client, "seed.xlsx", data, sheet="11")
    assert r.status_code == 202
    s = client.get(f"/submissions/{r.json()['submission_id']}").json()
    assert s["sheet"] == "11"


def test_one_upload_per_sheet_gives_one_entry_per_sheet(client, conn):
    """Contract v1.1.0 has no "all sheets" upload: the same workbook is sent once per sheet."""
    data = workbook(["8", "11"])
    for sheet in ("8", "11"):
        assert upload(client, "seed.xlsx", data, sheet=sheet).status_code == 202
    rows = conn.execute(
        "SELECT file_name, sheet, status FROM entry ORDER BY id"
    ).fetchall()
    assert rows == [("seed.xlsx", "8", "accepted"), ("seed.xlsx", "11", "draft")]
    drafts = client.get("/submissions", params={"status": "draft"}).json()["items"]
    assert [d["sheet"] for d in drafts] == ["11"]
    detail = client.get(f"/submissions/{drafts[0]['id']}").json()
    assert "'seed.xlsx' (sheet '11')" in detail["proposal"]["reason"]


def test_upload_empty_sheet_field_means_none(client):
    assert upload(client, "seed.xlsx", sheet="").status_code == 202


@pytest.mark.parametrize(
    "data",
    [
        workbook(["Struktur dan Elemen", "Otorisasi"]),
        workbook(header=["No", "Penanggung Jawab Data Internal", "nilai"]),
        workbook(header=["No", "Review by Pusdatin", "nilai"]),
    ],
)
def test_upload_refuses_the_kamus(client, data):
    r = upload(client, "seed.xlsx", data, sheet=None)
    assert r.status_code == 422
    assert "pribadi" in r.json()["message"]


# --- decisions


def test_accept_enrichment(client):
    seed = submit(client, "seed.xlsx")
    s = submit(client, "ssgi_2025.xlsx")
    r = decide(client, s["id"], action="accept", decided_by="kahvi", note="ok")
    assert r.status_code == 200, r.text
    assert r.json() == {
        "submission_id": s["id"],
        "status": "merged",
        "action_taken": "accept",
        "note": "ok",
    }
    target = seed["decision"]["target_entry_id"]
    detail = client.get(f"/submissions/{s['id']}").json()
    assert detail["decision"]["target_entry_id"] == target
    assert detail["decision"]["verdict"] == "enrichment"
    entry = client.get(f"/catalog/entries/{target}").json()
    assert entry["years"] == [2021, 2022, 2024, 2025]
    events = client.get(f"/catalog/entries/{target}/history").json()["items"]
    assert [e["action"] for e in events] == ["enrichment", "auto_accepted"]
    assert events[0]["before"]["years"] == [2021, 2022, 2024]
    assert events[0]["after"]["years"] == [2021, 2022, 2024, 2025]
    assert (events[0]["decided_by"], events[0]["submission_id"]) == ("kahvi", s["id"])


def test_a_decision_is_final(client):
    submit(client, "seed.xlsx")
    s = submit(client, "copy.xlsx")
    assert decide(client, s["id"], action="accept").json()["status"] == "merged"
    r = decide(client, s["id"], action="reject")
    assert (r.status_code, r.json()["code"]) == (409, "conflict")


def test_needs_review_requires_a_verdict(client, judge, conn):
    seed = submit(client, "seed.xlsx")
    judge["verdict"] = "unsure"
    s = submit(client, "ski_2023.xlsx")
    assert s["verdict"] == "needs_review"
    assert decide(client, s["id"], action="accept").status_code == 409
    assert (
        decide(client, s["id"], action="accept", verdict="needs_review").status_code
        == 422
    )

    r = decide(
        client, s["id"], action="accept", verdict="new_source", decided_by="kahvi"
    )
    assert r.json()["status"] == "accepted"
    new_id = client.get(f"/submissions/{s['id']}").json()["decision"]["target_entry_id"]
    entry = client.get(f"/catalog/entries/{new_id}").json()
    seed_entry = client.get(
        f"/catalog/entries/{seed['decision']['target_entry_id']}"
    ).json()
    assert entry["dataset_id"] == seed_entry["dataset_id"]
    row = conn.execute(
        "SELECT action, proposed_verdict FROM entry_history WHERE entry_id = %s",
        (int(new_id),),
    ).fetchone()
    assert row == ("new_source", "needs_review")


@pytest.mark.parametrize("target, status", [("999", 404), ("abc", 422)])
def test_manual_target_must_exist(client, judge, target, status):
    submit(client, "seed.xlsx")
    judge["verdict"] = "unsure"
    s = submit(client, "ski_2023.xlsx")
    r = decide(
        client, s["id"], action="accept", verdict="enrichment", target_entry_id=target
    )
    assert r.status_code == status


def test_reject_deletes_the_draft_and_keeps_its_history(client, conn):
    seed = submit(client, "seed.xlsx")
    s = submit(client, "ssgi_2025.xlsx")
    draft_id = conn.execute(
        "SELECT entry_id FROM submission WHERE id = %s", (s["id"],)
    ).fetchone()[0]
    r = decide(client, s["id"], action="reject", decided_by="kahvi", note="data salah")
    assert r.json()["status"] == "rejected"

    assert (
        conn.execute("SELECT 1 FROM entry WHERE id = %s", (draft_id,)).fetchone()
        is None
    )
    detail = client.get(f"/submissions/{s['id']}").json()
    assert detail["status"] == "rejected"
    assert detail["proposal"]["verdict"] == "enrichment"
    assert (detail["decision"]["action"], detail["decision"]["note"]) == (
        "reject",
        "data salah",
    )
    target = seed["decision"]["target_entry_id"]
    assert client.get(f"/catalog/entries/{target}").json()["years"] == [
        2021,
        2022,
        2024,
    ]
    events = client.get(f"/catalog/entries/{target}/history").json()["items"]
    assert events[0]["action"] == "rejected"
    assert events[0]["before"] == events[0]["after"]
    assert events[0]["submission_id"] == s["id"]


def test_decision_validation(client):
    submit(client, "seed.xlsx")
    s = submit(client, "copy.xlsx")
    assert decide(client, "sub_nope", action="accept").status_code == 404
    r = decide(client, s["id"], action="accept", surprise=1)
    assert (r.status_code, r.json()["code"]) == (422, "validation_error")


# --- listing and reports


def test_list_submissions(client):
    submit(client, "seed.xlsx")
    submit(client, "copy.xlsx")
    submit(client, "ssgi_2025.xlsx")
    page = client.get("/submissions", params={"page_size": 2}).json()
    assert (page["total"], len(page["items"])) == (3, 2)
    assert page["items"][0]["file_name"] == "ssgi_2025.xlsx"
    oldest = client.get("/submissions", params={"sort": "uploaded_at"}).json()
    assert oldest["items"][0]["file_name"] == "seed.xlsx"
    drafts = client.get("/submissions", params={"status": "draft"}).json()
    assert {i["file_name"] for i in drafts["items"]} == {"copy.xlsx", "ssgi_2025.xlsx"}
    dup = client.get("/submissions", params={"verdict": "duplicate"}).json()
    assert [i["file_name"] for i in dup["items"]] == ["copy.xlsx"]


def test_list_validation_errors(client):
    r = client.get("/submissions", params={"page": 0})
    assert r.status_code == 422
    assert set(r.json()) == {"code", "message", "details"}
    r = client.get(
        "/submissions",
        params={"uploaded_from": "2026-11-12", "uploaded_to": "2026-11-01"},
    )
    assert r.status_code == 422


def test_report(client, monkeypatch):
    a = submit(client, "seed.xlsx")
    submit(client, "copy.xlsx")
    report = client.get("/reports/submissions").json()
    assert report["total"] == len(report["rows"]) == 2
    only = client.get("/reports/submissions", params={"ids": a["id"]}).json()
    assert [row["id"] for row in only["rows"]] == [a["id"]]
    ids = ",".join(f"sub_{i}" for i in range(101))
    assert client.get("/reports/submissions", params={"ids": ids}).status_code == 422
    monkeypatch.setattr(api, "MAX_REPORT_ROWS", 1)
    r = client.get("/reports/submissions")
    assert (r.status_code, r.json()["code"]) == (422, "report_too_large")


# --- catalogue


def test_catalogue(client):
    seed = submit(client, "seed.xlsx")
    draft = submit(client, "ssgi_2025.xlsx")
    datasets = client.get("/catalog/datasets").json()
    assert [(d["name"], d["entry_count"]) for d in datasets["items"]] == [
        (CARD["nama_dataset"], 1)
    ]
    assert client.get("/catalog/datasets", params={"q": "zzz"}).json()["total"] == 0
    dataset_id = datasets["items"][0]["dataset_id"]
    entries = client.get(f"/catalog/datasets/{dataset_id}/entries").json()["items"]
    assert [e["entry_id"] for e in entries] == [seed["decision"]["target_entry_id"]]
    entry = client.get(f"/catalog/entries/{entries[0]['entry_id']}").json()
    assert (entry["source"], entry["dataset_name"]) == ("SSGI", CARD["nama_dataset"])
    assert [c["data_type"] for c in entry["columns"]] == ["number", "number", "number"]

    hits = client.get("/catalog/search", params={"q": "kode"}).json()
    assert [h["column_name"] for h in hits["columns"]] == ["kode_wil_dagri"]
    assert client.get("/catalog/search", params={"q": ""}).status_code == 422

    # a draft is not part of the catalogue
    draft_entry = draft["proposal"]["matched"]["entry_id"]
    assert draft_entry == entry["entry_id"]
    for path in (
        "/catalog/entries/abc",
        "/catalog/entries/999",
        "/catalog/datasets/9/entries",
    ):
        assert client.get(path).status_code == 404


# --- serving the UI, the /api prefix and CORS


@pytest.fixture
def ui_client(conn, judge, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "start", lambda: None)
    ui = tmp_path / "dist"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text("<html>UI</html>")
    (ui / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("secret")
    with TestClient(api.create_app(ui_dir=ui)) as c:
        yield c


def test_pages_come_from_the_ui_and_data_from_the_api(ui_client):
    html = {"accept": "text/html,application/xhtml+xml"}
    assert ui_client.get("/", headers=html).text == "<html>UI</html>"
    assert ui_client.get("/submissions", headers=html).text == "<html>UI</html>"
    assert (
        ui_client.get("/submissions", headers={"accept": "application/json"}).json()[
            "total"
        ]
        == 0
    )
    assert ui_client.get("/assets/app.js").text == "console.log(1)"
    assert ui_client.get("/api/health").json()["status"] == "ok"
    assert ui_client.get("/api/submissions").json()["total"] == 0
    assert "swagger" in ui_client.get("/docs", headers=html).text.lower()


def test_ui_does_not_serve_files_outside_its_folder(ui_client):
    r = ui_client.get("/..%2Fsecret.txt")
    assert "secret" not in r.text


def test_cors_allows_the_local_network_only(client):
    lan = client.get("/health", headers={"origin": "http://192.168.1.20:5173"})
    assert lan.headers["access-control-allow-origin"] == "http://192.168.1.20:5173"
    # the UI reads the job's address from the upload's Location header
    assert lan.headers["access-control-expose-headers"] == "Location"
    local = client.get("/health", headers={"origin": "http://kahvi.local:5173"})
    assert local.headers["access-control-allow-origin"] == "http://kahvi.local:5173"
    public = client.get("/health", headers={"origin": "https://example.com"})
    assert "access-control-allow-origin" not in public.headers
    preflight = client.options(
        "/submissions",
        headers={
            "origin": "http://10.10.0.5:5173",
            "access-control-request-method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://10.10.0.5:5173"


def test_catalogue_count_after_reject_is_unchanged(client):
    submit(client, "seed.xlsx")
    s = submit(client, "copy.xlsx")
    decide(client, s["id"], action="reject")
    assert client.get("/catalog/datasets").json()["items"][0]["entry_count"] == 1


def test_new_source_is_not_stale_after_an_enrichment(client):
    submit(client, "seed.xlsx")
    enrich = submit(client, "ssgi_2025.xlsx")
    ski = submit(client, "ski_2023.xlsx")
    assert decide(client, enrich["id"], action="accept").status_code == 200
    assert decide(client, ski["id"], action="accept").json()["status"] == "accepted"


def test_a_stale_proposal_is_matched_again(client):
    submit(client, "seed.xlsx")
    first = submit(client, "ssgi_2025.xlsx")
    second = submit(client, "ssgi_2025.xlsx")
    assert second["verdict"] == "enrichment"
    assert decide(client, first["id"], action="accept").status_code == 200
    r = decide(client, second["id"], action="accept")
    assert (r.status_code, r.json()["code"]) == (409, "conflict")
    assert "diperbarui" in r.json()["message"]
    fresh = client.get(f"/submissions/{second['id']}").json()
    assert (fresh["status"], fresh["verdict"]) == ("draft", "duplicate")
    assert decide(client, second["id"], action="accept").json()["status"] == "merged"
