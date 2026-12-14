from pathlib import Path

import numpy
import openpyxl

import catalogue
import cli
import extract
import input_loader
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


def fake_models(monkeypatch, cards, sheets=None):
    """
    extract_schema returns the card stored under the file's name, or under (file name, sheet)
    for a workbook listed in `sheets` ({file name: sheet names}); a stored exception is raised
    instead. No file is read. embed and judge are fixed.
    """
    sheets = sheets or {}

    def extract_schema(path, sheet=None, on_step=None):
        path = Path(path)
        card = cards[path.name] if sheet is None else cards[(path.name, sheet)]
        if isinstance(card, Exception):
            raise card
        return {
            "file_name": path.name,
            "sheet": sheet,
            "meaning": "Berkas uji.",
            "schema": card,
            "seconds": {"meaning": 0.0, "schema": 0.0},
        }

    monkeypatch.setattr(extract, "extract_schema", extract_schema)
    monkeypatch.setattr(llm, "check_claude", lambda: None)
    monkeypatch.setattr(
        input_loader, "list_sheets", lambda path: sheets.get(Path(path).name, [None])
    )
    monkeypatch.setattr(llm, "check_models", lambda: None)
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


# --- a workbook with several sheets: one entry per sheet

SKI_2023 = {**SEED, "sumber_data": "SKI", "sumber_singkatan": "SKI", "tahun": [2023]}
BOOK = {"book.xlsx": ["8", "8b", "11"]}
BOOK_CARDS = {
    ("book.xlsx", "8"): SEED,
    ("book.xlsx", "8b"): YEAR_2025,
    ("book.xlsx", "11"): SKI_2023,
}


def entries(conn):
    return [
        (r["sheet"], r["status"], r["verdict"]) for r in catalogue.list_entries(conn)
    ]


def test_ingest_every_sheet_of_a_workbook(conn, monkeypatch, capsys):
    """Into an empty catalogue: the first sheet is accepted, the others are matched against it."""
    fake_models(monkeypatch, BOOK_CARDS, BOOK)
    assert cli.main(["ingest", "book.xlsx"]) == 0
    assert entries(conn) == [
        ("8", "accepted", None),
        ("8b", "draft", "enrichment"),
        ("11", "draft", "new_source"),
    ]
    out = capsys.readouterr().out
    assert "sheet 2 of 3, '8b'" in out
    assert "Berkas 'book.xlsx' (sheet '8b') memperkaya entri #1" in out
    assert "Summary of book.xlsx: 3 sheets" in out
    # the columns line up whatever the length of the sheet names
    assert "  sheet '8'   #1     accepted\n  sheet '8b'  #2     enrichment\n" in out
    assert "run `python cli.py match <entry_id>` for the others: #2, #3" in out

    assert cli.main(["list"]) == 0
    assert "'book.xlsx' (sheet '11')" in capsys.readouterr().out


def test_ingest_one_sheet_of_a_workbook(conn, monkeypatch, capsys):
    fake_models(monkeypatch, BOOK_CARDS, BOOK)
    assert cli.main(["ingest", "book.xlsx", "--sheet", "11"]) == 0
    assert entries(conn) == [("11", "accepted", None)]
    assert "Summary" not in capsys.readouterr().out


def test_a_failing_sheet_does_not_stop_the_others(conn, monkeypatch, capsys):
    cards = {**BOOK_CARDS, ("book.xlsx", "8b"): ValueError("book.xlsx: sheet '8b' has no data rows")}
    fake_models(monkeypatch, cards, BOOK)
    assert cli.main(["ingest", "book.xlsx"]) == 1
    assert entries(conn) == [("8", "accepted", None), ("11", "draft", "new_source")]
    out = capsys.readouterr().out
    assert "Sheet '8b' was not stored: book.xlsx: sheet '8b' has no data rows" in out
    assert "failed: book.xlsx: sheet '8b' has no data rows" in out


def test_if_the_first_sheet_fails_the_next_one_seeds_the_catalogue(conn, monkeypatch):
    cards = {**BOOK_CARDS, ("book.xlsx", "8"): RuntimeError("cut off")}
    fake_models(monkeypatch, cards, BOOK)
    assert cli.main(["ingest", "book.xlsx"]) == 1
    assert entries(conn) == [("8b", "accepted", None), ("11", "draft", "new_source")]


def test_a_missing_file_is_an_error_not_a_traceback(conn, monkeypatch, capsys):
    monkeypatch.setattr(llm, "check_models", lambda: None)
    assert cli.main(["ingest", "no_such_file.xlsx"]) == 1
    assert "error:" in capsys.readouterr().err


def test_real_workbook_with_a_fake_llm(conn, monkeypatch, tmp_path, capsys):
    """Only the LLM is faked: the loader reads a real workbook with a data, an empty and a second data sheet."""
    wb = openpyxl.Workbook()
    wb.remove(wb.worksheets[0])
    for name, rows in {
        "8": [["periode", "nilai"], [2024, 21.5]],
        "kosong": [["periode", "nilai"]],
        "11": [["periode", "nilai"], [2023, 21.6]],
    }.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    path = tmp_path / "stunting.xlsx"
    wb.save(path)

    def chat_json(system, user, schema):
        return SKI_2023 if "Sheet name: 11\n" in user else SEED

    monkeypatch.setattr(llm, "check_models", lambda: None)
    monkeypatch.setattr(llm, "chat", lambda system, user: "Makna.")
    monkeypatch.setattr(llm, "chat_json", chat_json)
    monkeypatch.setattr(
        llm, "embed", lambda texts: numpy.array([vec(1, 0)] * len(texts))
    )
    monkeypatch.setattr(
        matcher, "judge", lambda a, b: {"verdict": "same", "reason": "Sama."}
    )
    assert cli.main(["ingest", str(path)]) == 1
    assert entries(conn) == [("8", "accepted", None), ("11", "draft", "new_source")]
    assert "sheet 'kosong' has no data rows" in capsys.readouterr().out
