"""
Command line for the schema matcher. Run from the project folder with the .venv active:

    python cli.py init-db [--reset]
    python cli.py ingest <file> [--sheet NAME]     every sheet of the file, or only NAME
    python cli.py match <entry_id>
    python cli.py accept <entry_id> [--by NAME] [--verdict VERDICT --target ENTRY_ID]
    python cli.py reject <entry_id> [--by NAME]
    python cli.py list
"""

import argparse
import json
import sys
from pathlib import Path

import accept
import catalogue
import extract
import input_loader
import llm
import matcher


def show_extraction(ext):
    s = ext["schema"]
    secs = ext["seconds"]
    print(
        f"{catalogue.label(ext)}  (meaning {secs['meaning']} s, schema {secs['schema']} s)\n"
    )
    print("Meaning:\n" + ext["meaning"] + "\n")
    print("Schema card:")
    print(json.dumps(s, indent=2, ensure_ascii=False))


def show_match(entry_id, res):
    print(f"\nMatching entry #{entry_id}:")
    for line in res["log"]:
        print("  " + line)
    print(
        f"\nProposal #{res['proposal_id']} ({res['verdict']}):\n{res['proposal_text']}"
    )


def ingest_sheet(conn, path, sheet=None):
    """
    Extract one sheet; store it as accepted (empty catalogue) or as a draft that is matched.

    Return:
        sheet, entry_id and outcome ("accepted", or the proposal's verdict for a draft)
    """
    ext = extract.extract_schema(path, sheet)
    show_extraction(ext)
    if catalogue.count_accepted(conn) == 0:
        entry_id = catalogue.store_card(conn, ext, "accepted")
        accept.record_auto_accept(conn, entry_id)
        print(f"\nThe catalogue was empty: stored as accepted entry #{entry_id}.")
        return {"sheet": ext["sheet"], "entry_id": entry_id, "outcome": "accepted"}
    entry_id = catalogue.store_card(conn, ext, "draft")
    print(f"\nStored as draft entry #{entry_id}.")
    res = matcher.match(conn, entry_id)
    show_match(entry_id, res)
    return {"sheet": ext["sheet"], "entry_id": entry_id, "outcome": res["verdict"]}


def ingest(conn, path, sheet=None):
    """
    Ingest a file: each sheet becomes its own entry, in the workbook's order.

    With `sheet`, only that sheet is read. A file with one sheet (or a csv) behaves as one
    sheet always did: an error stops the command. With several sheets, a sheet that fails
    is reported and the others still run, so one empty or oversized sheet does not cost the
    whole workbook. The catalogue is checked again before every sheet: into an empty
    catalogue the first sheet is accepted and the later ones are matched as drafts.

    Return:
        one dict per sheet: sheet, entry_id (None if it failed) and outcome
    """
    path = Path(path)
    llm.check_models()
    sheets = [sheet] if sheet is not None else input_loader.list_sheets(path)
    if len(sheets) == 1:
        return [ingest_sheet(conn, path, sheets[0])]

    results = []
    for i, name in enumerate(sheets, 1):
        print(f"\n=== {path.name}: sheet {i} of {len(sheets)}, {name!r} ===\n")
        try:
            results.append(ingest_sheet(conn, path, name))
        except (ValueError, RuntimeError) as e:
            print(f"Sheet {name!r} was not stored: {e}")
            results.append({"sheet": name, "entry_id": None, "outcome": f"failed: {e}"})
    show_summary(path, results)
    return results


def show_summary(path, results):
    print(f"\n=== Summary of {path.name}: {len(results)} sheets ===")
    width = max(len(repr(r["sheet"])) for r in results)
    for r in results:
        entry = "-" if r["entry_id"] is None else f"#{r['entry_id']}"
        print(f"  sheet {r['sheet']!r:<{width}}  {entry:<6} {r['outcome']}")
    drafts = [r["entry_id"] for r in results if r["outcome"] in accept.VERDICTS]
    if len(drafts) > 1:
        print(
            "\nEach proposal compares its sheet with the catalogue as it was at that moment; "
            "the drafts of this file were not compared with each other. After accepting one, "
            "run `python cli.py match <entry_id>` for the others: "
            + ", ".join(f"#{d}" for d in drafts)
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cli.py", description="Schema matcher for the Kamus Data"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init-db", help="create the tables")
    p.add_argument(
        "--reset", action="store_true", help="delete all tables and data first"
    )
    p = sub.add_parser(
        "ingest", help="extract every sheet of a file and store or match each"
    )
    p.add_argument("file", type=Path)
    p.add_argument("--sheet", help="read only this sheet of the workbook")
    p = sub.add_parser("match", help="match a draft again, as a new proposal")
    p.add_argument("entry_id", type=int)
    p = sub.add_parser("accept", help="apply the open proposal of a draft")
    p.add_argument("entry_id", type=int)
    p.add_argument(
        "--by", default="reviewer", help="who decided (stored in entry_history)"
    )
    p.add_argument(
        "--verdict", choices=accept.VERDICTS[:4], help="apply this verdict instead"
    )
    p.add_argument("--target", type=int, help="target entry for --verdict")
    p = sub.add_parser("reject", help="delete a draft; the catalogue stays as it is")
    p.add_argument("entry_id", type=int)
    p.add_argument(
        "--by", default="reviewer", help="who decided (stored in entry_history)"
    )
    sub.add_parser("list", help="show all entries and their latest verdict")
    args = parser.parse_args(argv)

    conn = catalogue.connect(catalogue.DB_SCHEMA)
    try:
        catalogue.init_db(conn, reset=args.command == "init-db" and args.reset)
        if args.command == "init-db":
            print(f"Tables ready in schema '{catalogue.DB_SCHEMA}'.")
        elif args.command == "ingest":
            results = ingest(conn, args.file, args.sheet)
            if any(r["entry_id"] is None for r in results):
                return 1
        elif args.command == "match":
            llm.check_claude()  # the judge; matching uses the stored vectors, so no Ollama
            show_match(args.entry_id, matcher.match(conn, args.entry_id))
        elif args.command == "accept":
            verdict, _ = accept.accept(
                conn,
                args.entry_id,
                decided_by=args.by,
                verdict=args.verdict,
                target_id=args.target,
            )
            print(f"Accepted entry #{args.entry_id} as {verdict}.")
        elif args.command == "reject":
            accept.reject(conn, args.entry_id, decided_by=args.by)
            print(f"Rejected and deleted draft entry #{args.entry_id}.")
        elif args.command == "list":
            for r in catalogue.list_entries(conn):
                merged = f" -> #{r['merged_into']}" if r["merged_into"] else ""
                print(
                    f"#{r['id']:<4} {r['status']:<9}{merged:<7} {str(r['years']):<26} "
                    f"{r['verdict'] or '':<13} {catalogue.label(r)}"
                )
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
