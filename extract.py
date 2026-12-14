import time
from pathlib import Path

import input_loader
import llm
import prompts


def extract_schema(path, sheet=None, on_step=None):
    """
    Two calls on one sheet: the meaning in words, then the schema card derived from it.

    Args:
        path: data file path
        sheet: sheet name; needed if the workbook has several sheets (cli.py's ingest
            calls this once per sheet), ignored for a csv
        on_step: optional callback, called with "meaning" and "schema" before each call

    Return:
        file_name, sheet (the sheet that was read; None for a csv), meaning, schema, seconds
    """
    path = Path(path)
    step = on_step or (lambda name: None)
    sheet = input_loader.resolve_sheet(path, sheet)
    ctx = input_loader.file_context(path, sheet)
    t0 = time.time()
    step("meaning")
    meaning = llm.chat(prompts.MEANING_SYSTEM, ctx)
    t1 = time.time()
    step("schema")
    schema = llm.chat_json(
        prompts.SCHEMA_SYSTEM,
        f"{ctx}\nDescription of the file:\n{meaning}",
        prompts.SCHEMA_FORMAT,
    )
    t2 = time.time()
    return {
        "file_name": path.name,
        "sheet": sheet,
        "meaning": meaning,
        "schema": schema,
        "seconds": {"meaning": round(t1 - t0, 1), "schema": round(t2 - t1, 1)},
    }
