import time
from pathlib import Path

import input_loader
import llm
import prompts


def extract_schema(path, sheet=None, on_step=None):
    """
    Two calls: the meaning in words, then the schema card derived from it.

    Args:
        path: data file path
        sheet: sheet name, for a workbook with several sheets
        on_step: optional callback, called with "meaning" and "schema" before each call
    """
    path = Path(path)
    step = on_step or (lambda name: None)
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
        "meaning": meaning,
        "schema": schema,
        "seconds": {"meaning": round(t1 - t0, 1), "schema": round(t2 - t1, 1)},
    }
