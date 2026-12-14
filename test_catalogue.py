import copy
from typing import Any

import numpy
import psycopg
import pytest

import catalogue
import llm

# the conn fixture is in conftest.py

TABLES = {
    "dataset",
    "entry",
    "entry_column",
    "embedding",
    "proposal",
    "submission",
    "entry_history",
}


def tables(conn):
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()"
    ).fetchall()
    return {r[0] for r in rows}


def test_init_db_creates_the_tables(conn):
    assert tables(conn) == TABLES


def test_init_db_twice_keeps_the_data(conn, monkeypatch):
    store(conn, monkeypatch, "A", vec(1, 0), "accepted")
    catalogue.init_db(conn)
    assert count(conn, "entry") == 1


def test_init_db_reset_deletes_the_data(conn, monkeypatch):
    store(conn, monkeypatch, "A", vec(1, 0), "accepted")
    catalogue.init_db(conn, reset=True)
    assert tables(conn) == TABLES
    assert count(conn, "entry") == 0


CARD: dict[str, Any] = {
    "nama_dataset": "Prevalensi Stunting Balita",
    "nama_entitas": "Prevalensi Stunting Balita Provinsi",
    "definisi": "Persentase balita dengan tinggi badan menurut umur di bawah standar.",
    "satuan": "Persen",
    "disagregasi": "Provinsi",
    "sumber_data": None,
    "sumber_singkatan": None,
    "tahun": [2024, 2023],
    "kolom": [
        {
            "nama_kolom": "periode",
            "nama_elemen": "Tahun",
            "peran": "waktu",
            "tipe_data": "integer",
            "format_panjang": None,
            "keterangan": "Tahun data.",
        },
        {
            "nama_kolom": "kode_wil_dagri",
            "nama_elemen": "Kode Provinsi",
            "peran": "kode_wilayah",
            "tipe_data": "integer",
            "format_panjang": 2,
            "keterangan": "Kode Kemendagri.",
        },
        {
            "nama_kolom": "nilai",
            "nama_elemen": "Prevalensi",
            "peran": "nilai",
            "tipe_data": "numeric",
            "format_panjang": None,
            "keterangan": "Persentase stunting.",
        },
    ],
}
EXT = {
    "file_name": "dummy_stunting_provinsi.xlsx",
    "meaning": "Berkas ini berisi prevalensi stunting balita per provinsi.",
    "schema": CARD,
}


@pytest.fixture
def fake_embed(monkeypatch):
    """Replace llm.embed with a fake that returns the same vector for every text."""

    def embed(texts):
        return numpy.full((len(texts), llm.EMBED_DIM), 0.5, dtype=numpy.float32)

    monkeypatch.setattr(llm, "embed", embed)


def count(conn, table):
    row = conn.execute(t"SELECT count(*) FROM {table:i}").fetchone()
    assert row is not None
    return row[0]


def test_store_card_accepted(conn, fake_embed):
    entry_id = catalogue.store_card(conn, EXT, "accepted")

    entry = conn.execute(
        "SELECT dataset_id, status, disagregasi, sumber_key, years FROM entry WHERE id = %s",
        (entry_id,),
    ).fetchone()
    assert entry is not None
    assert entry[0] is not None
    assert entry[1:] == ("accepted", "Provinsi", None, [2023, 2024])

    names = conn.execute(
        "SELECT nama_kolom FROM entry_column WHERE entry_id = %s ORDER BY position",
        (entry_id,),
    ).fetchall()
    assert [r[0] for r in names] == ["periode", "kode_wil_dagri", "nilai"]

    emb = conn.execute(
        "SELECT model, doc_text, vector FROM embedding WHERE entry_id = %s", (entry_id,)
    ).fetchone()
    assert emb is not None
    assert emb[0] == llm.EMBED_MODEL
    assert (
        emb[1]
        == "Prevalensi Stunting Balita. Persentase balita dengan tinggi badan menurut umur di bawah standar."
    )
    assert emb[2].dimensions() == llm.EMBED_DIM


def test_store_card_keeps_the_sheet(conn, fake_embed):
    """Two sheets of one workbook are two entries, told apart by `sheet`."""
    a = catalogue.store_card(conn, {**EXT, "sheet": "8"}, "accepted")
    b = catalogue.store_card(conn, {**EXT, "sheet": "11"}, "draft")
    c = catalogue.store_card(conn, EXT, "draft")  # a csv has no sheet
    assert [catalogue.card(conn, i)["sheet"] for i in (a, b, c)] == ["8", "11", None]
    assert [r["sheet"] for r in catalogue.list_entries(conn)] == ["8", "11", None]


def test_label():
    assert catalogue.label({"file_name": "a.xlsx", "sheet": "8"}) == "'a.xlsx' (sheet '8')"
    assert catalogue.label({"file_name": "a.csv", "sheet": None}) == "'a.csv'"


def test_init_db_adds_the_sheet_column_to_an_older_catalogue(conn):
    """A catalogue made before entries had a sheet gets the column, and keeps its rows."""
    conn.execute("ALTER TABLE entry DROP COLUMN sheet")
    catalogue.init_db(conn)
    assert conn.execute("SELECT sheet FROM entry").fetchall() == []


def test_store_card_draft_has_no_dataset(conn, fake_embed):
    entry_id = catalogue.store_card(conn, EXT, "draft")
    row = conn.execute(
        "SELECT dataset_id FROM entry WHERE id = %s", (entry_id,)
    ).fetchone()
    assert row == (None,)
    assert count(conn, "dataset") == 0


def test_store_card_writes_nothing_if_one_insert_fails(conn, fake_embed):
    card = copy.deepcopy(CARD)
    card["kolom"][1]["nama_kolom"] = None
    bad = {**EXT, "schema": card}
    with pytest.raises(psycopg.errors.NotNullViolation):
        catalogue.store_card(conn, bad, "accepted")
    assert count(conn, "entry") == 0
    assert count(conn, "dataset") == 0


def test_norm_key_and_source_key():
    assert (
        catalogue.norm_key("  Survei Status-Gizi  Indonesia ")
        == "survei status gizi indonesia"
    )
    assert (
        catalogue.source_key(
            {"sumber_singkatan": "SSGI", "sumber_data": "Survei Status Gizi Indonesia"}
        )
        == "ssgi"
    )
    assert catalogue.source_key({"sumber_singkatan": None, "sumber_data": None}) is None


def vec(*xs):
    """A vector of EMBED_DIM numbers: xs first, then zeros."""
    v = numpy.zeros(llm.EMBED_DIM, dtype=numpy.float32)
    v[: len(xs)] = xs
    return v


def store(conn, monkeypatch, nama, vector, status, file_name=None, **changes):
    """Store CARD under another name, with a vector chosen by the test; `changes` replace card fields."""
    monkeypatch.setattr(llm, "embed", lambda texts: numpy.array([vector]))
    ext = {
        **EXT,
        "file_name": file_name or EXT["file_name"],
        "schema": {**CARD, "nama_dataset": nama, **changes},
    }
    return catalogue.store_card(conn, ext, status)


def test_count_accepted(conn, monkeypatch):
    assert catalogue.count_accepted(conn) == 0
    store(conn, monkeypatch, "A", vec(1, 0), "draft")
    assert catalogue.count_accepted(conn) == 0
    store(conn, monkeypatch, "B", vec(1, 0), "accepted")
    assert catalogue.count_accepted(conn) == 1


def test_card_reads_back_a_draft(conn, monkeypatch):
    d = store(conn, monkeypatch, "Prevalensi Stunting Balita", vec(1, 0), "draft")
    c = catalogue.card(conn, d)
    assert c["status"] == "draft"
    assert c["dataset_name"] is None
    assert c["years"] == [2023, 2024]
    assert c["columns"] == ["periode", "kode_wil_dagri", "nilai"]
    assert c["schema"]["nama_dataset"] == "Prevalensi Stunting Balita"


def test_card_of_a_missing_entry(conn):
    with pytest.raises(ValueError):
        catalogue.card(conn, 999)


def test_nearest_finds_the_closest_accepted_entry(conn, monkeypatch):
    a = store(conn, monkeypatch, "A", vec(1, 0), "accepted")
    store(conn, monkeypatch, "B", vec(0, 1), "accepted")
    d = store(conn, monkeypatch, "D", vec(0.8, 0.6), "draft")
    assert catalogue.nearest(conn, d) == {"id": a, "similarity": 0.8}


def test_nearest_skips_drafts(conn, monkeypatch):
    a = store(conn, monkeypatch, "A", vec(1, 0), "accepted")
    store(conn, monkeypatch, "E", vec(0.8, 0.6), "draft")
    d = store(conn, monkeypatch, "D", vec(0.8, 0.6), "draft")
    assert catalogue.nearest(conn, d) == {"id": a, "similarity": 0.8}


def test_nearest_with_no_accepted_entry(conn, monkeypatch):
    d = store(conn, monkeypatch, "D", vec(1, 0), "draft")
    assert catalogue.nearest(conn, d) is None


PROPOSAL = {
    "match_id": None,
    "verdict": "new_dataset",
    "kinds": [],
    "similarity": None,
    "judge": None,
    "details": {},
    "proposal_text": "Katalog masih kosong.",
}


def test_save_proposal_supersedes_the_older_one(conn, monkeypatch):
    d = store(conn, monkeypatch, "D", vec(1, 0), "draft")
    first = catalogue.save_proposal(conn, d, PROPOSAL)
    second = catalogue.save_proposal(conn, d, {**PROPOSAL, "verdict": "needs_review"})
    p = catalogue.open_proposal(conn, d)
    assert p is not None
    assert (p["id"], p["verdict"]) == (second, "needs_review")
    row = conn.execute("SELECT status FROM proposal WHERE id = %s", (first,)).fetchone()
    assert row == ("superseded",)


def test_open_proposal_none_before_matching(conn, monkeypatch):
    d = store(conn, monkeypatch, "D", vec(1, 0), "draft")
    assert catalogue.open_proposal(conn, d) is None


def test_list_entries(conn, monkeypatch):
    a = store(conn, monkeypatch, "A", vec(1, 0), "accepted")
    d = store(conn, monkeypatch, "D", vec(1, 0), "draft")
    catalogue.save_proposal(conn, d, PROPOSAL)
    rows = catalogue.list_entries(conn)
    assert [(r["id"], r["status"], r["verdict"]) for r in rows] == [
        (a, "accepted", None),
        (d, "draft", "new_dataset"),
    ]
