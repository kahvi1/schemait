from pathlib import Path

import numpy

import catalogue
import cli
import extract
import llm
import matcher
from test_catalogue import CARD, vec

SEED = {
    **CARD,
    "sumber_data": "SSGI",
    "sumber_singkatan": "SSGI",
    "tahun": [2021, 2022, 2024],
}
YEAR_2025 = {**SEED, "tahun": [2025]}


def fake_models(monkeypatch, cards):
    """extract_schema returns the card stored under the file's name; embed and judge are fixed."""

    def extract_schema(path, sheet=None, on_step=None):
        return {
            "file_name": path.name,
            "meaning": "Berkas uji.",
            "schema": cards[path.name],
            "seconds": {"meaning": 0.0, "schema": 0.0},
        }

    monkeypatch.setattr(extract, "extract_schema", extract_schema)
    monkeypatch.setattr(llm, "check_ollama", lambda: None)
    monkeypatch.setattr(
        llm, "embed", lambda texts: numpy.array([vec(1, 0)] * len(texts))
    )
    monkeypatch.setattr(
        matcher, "judge", lambda a, b: {"verdict": "same", "reason": "Sama."}
    )


def verdicts(conn):
    return [(r["status"], r["verdict"]) for r in catalogue.list_entries(conn)]


def test_the_poc_story(conn, monkeypatch, capsys):
    """Notebook section 7: seed, enrichment, accept, the same file again is a duplicate."""
    fake_models(monkeypatch, {"seed.xlsx": SEED, "ssgi_2025.xlsx": YEAR_2025})

    assert cli.main(["ingest", "seed.xlsx"]) == 0
    assert "stored as accepted entry #1" in capsys.readouterr().out

    assert cli.main(["ingest", "ssgi_2025.xlsx"]) == 0
    out = capsys.readouterr().out
    assert "Proposal #1 (enrichment)" in out
    assert "dengan tahun baru 2025" in out

    assert cli.main(["accept", "2", "--by", "kahvi"]) == 0
    assert catalogue.card(conn, 1)["years"] == [2021, 2022, 2024, 2025]

    assert cli.main(["ingest", "ssgi_2025.xlsx"]) == 0
    assert "Proposal #2 (duplicate)" in capsys.readouterr().out
    assert verdicts(conn) == [
        ("accepted", None),
        ("merged", "enrichment"),
        ("draft", "duplicate"),
    ]

    assert cli.main(["list"]) == 0
    assert "#3" in capsys.readouterr().out


def test_errors_are_printed_not_raised(conn, monkeypatch, capsys):
    fake_models(monkeypatch, {})
    assert cli.main(["accept", "99"]) == 1
    assert "error: entry 99 does not exist" in capsys.readouterr().err


def test_match_writes_a_new_proposal(conn, monkeypatch, capsys):
    fake_models(monkeypatch, {"seed.xlsx": SEED, "ssgi_2025.xlsx": YEAR_2025})
    cli.main(["ingest", "seed.xlsx"])
    cli.main(["ingest", "ssgi_2025.xlsx"])
    capsys.readouterr()
    assert cli.main(["match", "2"]) == 0
    assert "Proposal #2 (enrichment)" in capsys.readouterr().out
    row = conn.execute(
        "SELECT count(*) FROM proposal WHERE entry_id = 2 AND status = 'open'"
    ).fetchone()
    assert row == (1,)


def test_ingest_uses_the_path_it_gets(conn, monkeypatch, capsys):
    fake_models(monkeypatch, {"seed.xlsx": SEED})
    cli.main(["ingest", str(Path("some/folder/seed.xlsx"))])
    assert catalogue.card(conn, 1)["file_name"] == "seed.xlsx"


def test_reject_and_accept_with_a_verdict(conn, monkeypatch, capsys):
    fake_models(monkeypatch, {"seed.xlsx": SEED, "ssgi_2025.xlsx": YEAR_2025})
    cli.main(["ingest", "seed.xlsx"])
    cli.main(["ingest", "ssgi_2025.xlsx"])
    cli.main(["ingest", "ssgi_2025.xlsx"])
    assert cli.main(["reject", "2", "--by", "kahvi"]) == 0
    assert "Rejected and deleted draft entry #2" in capsys.readouterr().out
    assert cli.main(["accept", "3", "--verdict", "duplicate"]) == 0
    assert "Accepted entry #3 as duplicate" in capsys.readouterr().out
    assert verdicts(conn) == [("accepted", None), ("merged", "enrichment")]
