# Schema matcher for the Kamus Data (Pusdatin Bappenas intern project)

Context for Claude Code. This project turns the proof of concept in `../milestone_3/scenario_demo.ipynb` into a proper Python package. Read this file first; the notebook and diagrams in `milestone_3` are the reference implementation.

Owner: Kahvi (intern, data and knowledge management team, Pusdatin Bappenas). Last updated: 14 December 2026.

---

## 1. The task

The supervisor's description: given existing data (a bundle of Excel files that already has a "schema"), take new data, match it against the existing schema, and say whether the new data is a duplicate, an enrichment or something else. The system uses an LLM and embeddings. The team is heading towards Data Vault 2.0; this system sits **before** any data is loaded and works on **metadata only**.

For every incoming file the system decides, at the schema level:
1. Which existing catalogue entry does it describe, if any?
2. Which of its columns correspond to which existing columns?
3. What does it add compared with what exists?

The output is a **proposal** in Indonesian, written in the Kamus's terms. A person accepts or rejects it. **Nothing in the catalogue changes automatically.**

**Out of scope: row-level matching.** The system never matches or merges rows. Comparing the *set of distinct years* in `periode` is allowed, because it is a property of one column.

## 2. Current scope (what the POC proved)

The scope was deliberately reduced to **one existing entry, one new entry**, in two scenarios:

- **Scenario 1, empty catalogue.** A data file arrives **without a Kamus**. Gemma reads only the **file name and the sheet** (headers and all values as CSV). Call 1 writes the file's **meaning** (one Indonesian paragraph); call 2 turns it into a **schema card** (JSON in Kamus terms). The card is stored as `accepted` and embedded.
- **Scenario 2, one entry in the catalogue.** A new file goes through the same extraction and is stored as a `draft`. It is matched against the nearest accepted vector, then the verdict is **duplicate**, **enrichment**, **new_source**, **new_dataset**, or **needs_review** (safety exit).

The data source appears **only in the file name** (the bundle's sheets contain only `periode`, `nilai` and region codes). Test files are therefore single sheets renamed the way a producer might name them.

## 3. Pipeline (as built in the POC)

```
file (name + one sheet)
  -> read_sheet: format-only fixes (11.0 -> 11, '2024' -> 2024, empty padding rows dropped)
  -> LLM call 1: meaning paragraph (Indonesian)
  -> LLM call 2: schema card (JSON), checked with jsonschema, 1 retry with the errors listed
  -> embed nama_dataset + ". " + definisi with bge-m3
  -> catalogue empty?  yes: store as accepted (scenario 1)
                       no:  store as draft, run the matcher (scenario 2)
```

### Schema card (output of call 2)

```
nama_dataset, nama_entitas, definisi, satuan,
disagregasi: Nasional | Provinsi | Kabupaten/Kota,
sumber_data (as written, or null), sumber_singkatan (acronym, or null),
tahun: [int],
kolom: [{nama_kolom, nama_elemen, peran: waktu|nilai|kode_wilayah|lainnya,
         tipe_data: integer|numeric|text, format_panjang: int|null, keterangan}]
```

Prompt rules that the matcher depends on:
- `nama_dataset` and `definisi` must **not** mention source, level or years. Only these two fields are embedded; source, level and years are compared by rules. If the source were in the vector, SSGI-stunting and SKI-stunting would drift apart and "new source" would look like "new dataset".
- `sumber_singkatan` is the acronym, so "Survei Status Gizi Indonesia" and "SSGI" become the same key (`norm_key`).
- Domain knowledge in the prompt: Indonesian region codes have 2 digits for a province, 4 for a kabupaten/kota.
- `nama_entitas` contains level and source (as the Kamus does), so it is **not** embedded.

### Matcher (scenario 2)

| Step | Kind | Question | Outcome if it fails |
|---|---|---|---|
| 1. Nearest vector | pgvector `<=>` | closest accepted entry, similarity = 1 - distance | below `SIM_THRESHOLD` (0.60): **new_dataset** |
| 2. Same indicator? | Gemma judge | same quantity on the same population? `{verdict: same/different/unsure, reason (Indonesian)}` | different: **new_dataset**; unsure: **needs_review** |
| 3. Level | rule | same `disagregasi`? | **needs_review** |
| 4. Source | rule | both have a `sumber_key`, and equal? | missing: **needs_review**; different: **new_source** |
| 5. Years, columns | rule | set difference of `tahun` and column names | something new: **enrichment** (`new_year`, `new_column`); nothing new: **duplicate** |

### Accept (one transaction per proposal)

| Verdict | Effect |
|---|---|
| enrichment | save before-state to `entry_history`, merge years and new columns into the target card, re-embed only if the embedded text changed, draft -> `merged` |
| duplicate | target unchanged, draft -> `merged`, decision recorded |
| new_source | draft -> `accepted` under the target's `dataset` |
| new_dataset | draft -> `accepted` under a new `dataset` |
| needs_review | refused; a person decides first |

### Storage: PostgreSQL + pgvector (one database)

One database for catalogue and vectors, so accepting a proposal is one transaction and the two cannot drift apart. Tables (POC DDL in the notebook, section 2; schema `scenario`):

| Table | Holds |
|---|---|
| `dataset` | one row per indicator; `nama_key` = `norm_key(nama_dataset)`, unique |
| `entry` | one row per sheet of a file (`file_name`, `sheet`; `sheet` is NULL for a csv): `status` draft/accepted/merged, `merged_into`, `meaning_text`, `schema` jsonb (the whole card), `disagregasi`, `sumber_key`, `years` jsonb; `dataset_id` is NULL while draft |
| `entry_column` | one row per `kolom` item, PK (entry_id, position) |
| `embedding` | `vector(1024)` per entry, with `doc_text` and model name |
| `entry_history` | before/after jsonb of every accepted proposal |

Fallback if the team mandates MySQL: same tables, vectors in a BLOB/JSON column, similarity computed in Python with numpy (MySQL Community's VECTOR type has no distance function).

## 4. POC results (real models, 28 Oct 2026)

Five test files, cut from the bundle (`milestone_3/data/scenarios/`):

| Case | Built from | Similarity | Judge | Verdict |
|---|---|---|---|---|
| seed | sheet 8: stunting, Provinsi, SSGI, 2021/2022/2024 | – | – | stored as accepted |
| duplicate | sheet 8 again, renamed | 0.7771 (runs 1, 2) / 0.8150 (run 3) | same | duplicate ✓ |
| enrichment | 2024 rows of sheet 8 × U(0.85, 1.0) as 2025 (**synthetic**) | 0.9975 | same | enrichment, new_year ✓ |
| new_source | sheet 11: stunting, Provinsi, SKI 2023 | 0.8780 | same | new_source ✓ |
| new_dataset | sheet 22: underweight, Provinsi, SSGI 2024 | 0.8625 | different | new_dataset ✓ |

After accepting the enrichment, the seed covers [2021, 2022, 2024, 2025] and the same file matched again is a duplicate. Verdicts were identical in all three runs.

What this means; keep it in mind when changing the design:
- **The vector alone cannot decide.** The duplicate (identical data) scored *lower* than the underweight file (different indicator), because Gemma words cards differently. No threshold separates them; the **judge in step 2 does the real work**. The threshold only filters clearly unrelated files, and it has **never been tested** with one.
- **Gemma's wording is not stable across runs** (duplicate: 0.7771 vs 0.8150), even at temperature 0. Verdicts were stable; similarities are not.
- **Facts produced by Gemma vs measured by code** (notebook section 8): years, level, column names and source were correct for all 5 files. One error: `format_panjang` of `kode_wil_bps` was null for the underweight file (codes are 2 digits).
- **Known quality issues in the cards:** `sumber_data` often copies the whole file name; one `definisi` mentioned "tingkat provinsi" despite the rule. Neither affected a verdict.

## 5. Runtime and environment

Database and embeddings run locally on a MacBook Pro M1 Pro; the LLM is the Claude API.

- Python 3.15 with `pip` and a `.venv` (Kahvi's choice for this package; do not use `uv` here. The POC notebook ran on 3.12). POC dependencies: pandas, numpy, openpyxl, requests, psycopg[binary], pgvector, jsonschema (+ ipykernel for notebooks); `anthropic` since the switch to Claude.
- Setup: `python3.15 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`. No `pyproject.toml` and no `pip install -e .`: the modules are plain files in the project folder, so run `python` and `pytest` from there.
- Adding a dependency: `pip install <name>`, then add the name to `requirements.txt` (one name per line, no quotes: `psycopg[binary]`, not `"psycopg[binary]"`).
- **PostgreSQL + pgvector in Docker on port 5433**: `docker run -d --name schema-pg -e POSTGRES_PASSWORD=demo -p 5433:5432 -v schemait-pg:/var/lib/postgresql/data pgvector/pgvector:pg17` (pg 17.11, pgvector 0.8.7, checked 9 Nov 2026). The named volume `schemait-pg` keeps the data if the container is removed. Port **5432 is taken by a Homebrew `postgresql@17`** service (17.5, no pgvector, no `postgres` role); do not stop or reuse it. If the container exists: `docker start schema-pg`. Docker Desktop must be running.
- Database schemas inside the `postgres` database: `schemait` (the package's catalogue), `schemait_test` (created and dropped by every DB test), `scenario` (the POC notebook's tables).
- **LLM: Claude through the Anthropic API** (since 14 Dec 2026, Kahvi's decision; before that `gemma4:26b` in Ollama). `llm.py` uses the `anthropic` SDK with `claude-sonnet-5-5` (Kahvi's choice; `CHAT_MODEL`). Credentials are found by the SDK: `ant auth login`, or `ANTHROPIC_API_KEY`. **Extraction and judging are no longer local**: the file name, the sheet name and every value of a sheet are sent to Anthropic, and each call costs money.
- **Ollama 0.40.6** is still needed, for the embedding model only: `ollama serve`, model `bge-m3` (1024 dims). It is not started automatically.
- Timings with Claude have not been measured. With Gemma: meaning call 7–20 s, schema call 15–24 s, whole POC run about 3 minutes.

### Project structure

Flat layout (Kahvi's choice): every module is a file in the project folder, imported as `import catalogue`.

```
schemait/
├── requirements.txt      dependency names
├── input_loader.py       detect the file type, read xlsx/xls/csv with pandas (calamine), list_sheets, pick_sheet, norm_cell, file_context, the Kamus privacy guard
├── llm.py                Claude: chat (optionally with a JSON schema enforced by the API), parse_json, chat_json (validate + 1 retry), check_claude; Ollama: embed, check_ollama; check_models (both)
├── prompts.py            MEANING_SYSTEM, SCHEMA_SYSTEM, SCHEMA_FORMAT, JUDGE_SYSTEM, JUDGE_SCHEMA (from the POC; the two extraction prompts were changed for sheet names on 14 Dec)
├── extract.py            extract_schema(path, sheet, on_step): one sheet; meaning call, then schema call
├── catalogue.py          DDL (7 tables incl. submission), connect, init_db, store_card, card, nearest, proposals
├── matcher.py            describe, judge, decide (pure, steps 1-5), match (stores the proposal)
├── accept.py             accept (optionally with the reviewer's own verdict/target), reject, record_auto_accept
├── cli.py                python cli.py init-db [--reset] | ingest <file> [--sheet] (every sheet, or one) | match | accept [--verdict --target] | reject | list
├── api.py                FastAPI app, the UI's contract v1.1.0; also serves the built UI and /api/...
├── api_models.py         the contract's pydantic models + mapping from catalogue vocabulary
├── worker.py             background thread: one upload at a time through extract -> store -> match
├── conftest.py           the `conn` fixture: a fresh `schemait_test` schema per test
├── test_<module>.py      one per module, plus test_cli.py and test_api.py (the POC's story end to end)
└── data_dummy/           made-up dummy files only, never the real bundle
```

Tests: `pytest` runs everything that needs neither Ollama nor Claude (the Anthropic client is faked too); DB tests skip if `schema-pg` is down. Real-model tests are opt-in: `SCHEMAIT_REAL=1 pytest -s`. Rules and accept are tested with fake `llm.chat`, `llm.embed` and `matcher.judge` (via `monkeypatch`); call them as `llm.chat(...)`, never `from llm import chat`, or the fakes don't reach the code.

Differences from the POC (deliberate): proposals are stored in a `proposal` table (an older open one becomes `superseded`), `entry_history.proposal_id` links each decision to the text that was accepted, tables live in schema `schemait`, `init_db` only drops tables with `--reset`, vectors are computed before a transaction opens, and accept refuses a draft that is not a draft, has no open proposal, is `needs_review` without a reviewer verdict, or (enrichment/duplicate only) whose target changed since the proposal was made (run `match` again; the API does that by itself and answers 409).

### Workbooks with several sheets (built 14 Dec 2026, branch `multi-sheet`)

One sheet becomes one entry, as in the Kamus (an entry is one indicator + one level + one source; `1. Impact_Prevalensi Stunting.xlsx` holds 12 of them). `entry.sheet` records which sheet; it is NULL for a csv and for entries stored before this change.

- `python cli.py ingest <file>` goes through every sheet in the workbook's order; `--sheet NAME` reads only one. Each sheet is extracted, stored and matched before the next one starts, so into an empty catalogue the first sheet is accepted automatically and the later ones are matched as drafts.
- A sheet that fails (no data rows, too large, invalid card after the retry) is reported and the others still run; the command then exits with 1. A summary lists every sheet with its entry and outcome.
- The LLM is told the sheet name (`Sheet name:` line in `file_context`); the two extraction prompts say that a source may be named by the sheet name and that a default name or a bare number means nothing. Proposal texts, the matcher log and `list` name the sheet: `'file.xlsx' (sheet '8')`.
- Sheet size: with Gemma's 16,384-token context, Kab/Kota sheets did not fit (file 1: sheets 3, 6, 9 and 12) and a guard in `llm.py` refused them. That guard was removed with the switch to Claude, whose context window is 1M tokens. A request the API rejects becomes a `ValueError` for that sheet. Not yet run: a Kab/Kota sheet through Claude.
- The Kamus privacy guard lives in `input_loader.py` and covers the CLI too: a workbook with a sheet named `Otorisasi`/`Struktur dan Elemen` is refused whole, a sheet with a staff-data header is refused.
- The API is unchanged (contract v1.1.0): one upload is one sheet. `EntryRef` and `matched_file_name` have no sheet field, so two entries of one workbook look the same in the UI's catalogue; that needs a contract change with the UI's owner.

Measured **with Gemma, before the switch to Claude** (one run, 14 Dec 2026), a made-up workbook with sheets `Stunting SSGI`, `Stunting SKI`, `Catatan` (empty), `Underweight SSGI`, `5` (121 s in total):

| Sheet | Card | Verdict | Expected |
|---|---|---|---|
| Stunting SSGI | source SSGI, years 2021/2022/2024 | accepted (catalogue empty) | ✓ |
| Stunting SKI | source SKI, year 2023; `nama_dataset` and `definisi` identical to the first sheet's (similarity 1.0000) | **new_dataset** (judge: different, "sumber survei yang berbeda") | ✗ new_source |
| Catatan | – | not stored: no data rows | ✓ |
| Underweight SSGI | `sumber_singkatan` null although the sheet name says SSGI | new_dataset | ✓ (verdict), ✗ (source) |
| 5 | "Gizi Balita" from the file name, no source; the sheet name was not interpreted | new_dataset | ✓ |

What this run showed:
- **The judge can be misled by `nama_entitas`.** `matcher.describe` shows the judge `nama_entitas`, which contains the source. When two cards differ in nothing else, Gemma answered "different" because of the source, despite the prompt (3 of 3 calls). Without `nama_entitas` it answered "same" (2 of 2), and underweight vs stunting stayed "different" (1 of 1). `describe` was **not** changed: this is evidence from one pair of made-up sheets.
- Gemma read the source from the sheet name in two of three sheets that had one.
- Not measured: the POC's five cases with the changed prompts, and any file from the real bundle.
- **Nothing has been run with Claude yet** (no credentials were set up on 14 Dec): all of the above describes Gemma and has to be measured again.

Known limits:
- The matcher still looks at the one nearest accepted entry. As soon as two sources of one indicator are accepted (sheets 8 and 11), a new file may be compared with the wrong one. This is next step 5.
- Drafts of one workbook are not compared with each other; after accepting one, run `match` again for the others (the summary says which).
- A real bundle file names no source and its sheet names are Kamus IDs, so expect `needs_review` at the source rule.

### HTTP API for the UI (built 12 Nov 2026)

The UI is Kahvi's teammate's repo github.com/Dinars34/schema-matcher (React, `web/`); its `contract/` (CONTRACT.md, openapi.json v1.1.0, smoke_test.py) is the API's specification. `api.py` matches its OpenAPI paths, operation ids, parameters and models exactly; `contract/smoke_test.py` passes on all tiers.

- Run: `uvicorn api:app --host 0.0.0.0 --port 8000` (`0.0.0.0` = reachable from the same Wi-Fi/hotspot at `http://<mac-ip>:8000` or `http://kahvi.local:8000`). `SCHEMAIT_UI_DIR=<repo>/web/dist` also serves the built UI (`npm ci --legacy-peer-deps && npm run build` in `web/`; their lockfile has a TypeScript peer conflict). Pages are served for requests that accept HTML; `/api/...` is the API without the prefix (the UI's default base URL).
- CORS allows private-network origins only (10.x, 192.168.x, 172.16-31.x, localhost, *.local), plus `SCHEMAIT_CORS_ORIGINS`. A public HTTPS website cannot call this server (mixed content / local-network rules).
- No authentication: `decided_by` is self-declared. Use only on a trusted network or hotspot.
- Uploads: .xlsx/.xls only, 50 MiB, content checked with calamine, stored as `bytea` in `submission`. A workbook with several sheets needs `sheet`: contract v1.1.0 has no "all sheets" upload, so the same workbook is uploaded once per sheet (the bytes are stored once per upload). Workbooks with a sheet named `Otorisasi`/`Struktur dan Elemen`, or a header containing "Penanggung Jawab"/"Review by Pusdatin", are refused (Kamus privacy; only sheet names and the first row are read).
- Decisions agreed with Kahvi (12 Nov): a reviewer may accept any proposal with their own verdict and target (history keeps `proposed_verdict`); reject deletes the draft but keeps the submission (proposal + decision) and writes a `rejected` row on the target's history; the first file into an empty catalogue is accepted automatically (`decided_by: system`, history `auto_accepted`).
- Catalog endpoints show accepted entries only. Jobs still `processing` when the server restarts are marked failed (re-upload).

Naming rules:
- Short, lowercase names; the file is named after what it does.
- A package and a module inside it never share a name. `data_loader/data_loader.py` made basedpyright resolve `import data_loader` to the folder, so it found no functions.
- No standard library names (`io`, `test`).
- Test files are `test_<module>.py`, so pytest finds them.

### Gemma pitfalls (history: Gemma was replaced by Claude on 14 Dec 2026)

These explain why the code looked the way it did; they apply again only if a local model returns.

1. **No structured output.** `gemma4:26b` rejects Ollama's `format` parameter ("structured output is unavailable"), for both a JSON schema and `"json"`. Ask for JSON in the prompt (include the schema), cut the object out of the ```json fence, validate with `jsonschema`, retry once listing the problems, then fail loudly. Never store an unvalidated card.
2. **Thinking loops.** With `think: true`, the schema call ran 26+ minutes: Gemma reached the right answer, then repeated "Wait, `sumber_singkatan`: SSGI ..." until the token budget ran out, never emitting JSON. Use `think: false` and **always set `num_predict`** (POC: 2048); treat `done_reason == "length"` as an error.
3. Raise `num_ctx` (POC: 16384) so a Provinsi sheet (~3,000 tokens as CSV) is not truncated. Kab/Kota sheets (500+ rows) will need sampling or profiling before they fit.

## 6. The data

Bundle `gizi_dan_pangan` (26 Excel files), only at `/Users/mymac/code/dedup_project/milestone_2/profiling/data/gizi_dan_pangan/` (symlinked from `milestone_3/data/gizi_dan_pangan`). **Never commit data.**

- `0. Kamus Data Stunting.xlsx`: sheet `Struktur dan Elemen`, header on row 5, columns 0–10 entry-level with merged cells (forward-fill), 11+ one row per column. 86 entries = 26 indicators × levels × 11 sources (not all combinations).
- **An entry is one indicator + one level + one source.** Stunting Provinsi exists as #2 Riskesdas, #5 SSGBI, #8 SSGI, #11 SKI.
- Files 1–25: 82 sheets, each **named with a Kamus entry ID**; file `1. Impact_Prevalensi Stunting.xlsx` holds sheets 1–12.
- Only 4 column names exist anywhere: `periode`, `nilai`, `kode_wil_dagri`, `kode_wil_bps`. Columns almost never identify a table; the description (indicator, level, source) does.
- Province codes 2 digits, kab/kota 4 digits; `nilai` is a percentage. Values stored inconsistently (`11.0`, `'1109'`, `'2024'`), many sheets have ~1000 empty padding rows.
- Kemendagri vs BPS codes (sheet 9, kab level): 514 each, 199 kabupaten coded differently (Kemendagri 1109 = BPS 1101); ~30 codes exist in only one list (e.g. 1472 Kemendagri only, 1473 BPS only), which is how an unlabelled code column can be identified. At province level 32 of 38 agree.
- **Privacy:** Kamus columns "Penanggung Jawab Data Internal" and "Review by Pusdatin" contain staff names and phone numbers; sheet `Otorisasi` contains emails. **Never read, store, embed or print these.**

Known problems in the bundle (flag them, never silently fix): two indicators in one sheet (`periode, pneumonia, ispa`, sheets 33–36); MAD data under ISPA's entry numbers (sheets 37–40); Kamus entries without a sheet (41–44); 514 kabupaten rows pasted under a national value with names inside `periode` (sheet 4); `nilai = 0.0` meaning "no data" for new Papua provinces (codes 93–96) in 2021/2022 (sheet 8 and others); dataset name casing differs between entries 1–3 and 4–12.

## 7. Reference material (read, don't modify)

| Path (relative to `dedup_project/`) | What |
|---|---|
| `milestone_3/scenario_demo.ipynb` | **The POC.** All functions, prompts, DDL, test-file builder, section 8 fact check. Port from here. |
| `milestone_3/workflow-scenario.drawio` | page 1: the workflow; page 2: schema card fields mapped onto the tables |
| `milestone_3/workflow-cases.drawio` | overview + one page per test file, with the real values from run 3 |
| `milestone_3/schema_matching_demo.ipynb` | earlier 86-entry, Kamus-to-Kamus design (level filter, top-5 shortlist, `source_alias`, issue detection). Tested only with stand-in models; its judge uses Ollama `format` and **will fail with real Gemma**. |
| `milestone_3/CLAUDE.md` | handoff notes of the earlier design, including superseded decisions |
| `milestone_2/profiling/` | data profiling notebook and findings F1–F8 |
| `schema-matching-summary.pdf` | discussion summary for the supervisor |

Dropped, do not reintroduce without asking: DataHub as catalogue; DuckDB shaped as a Data Vault; a separate vector database; the LLM as orchestrator (the LLM extracts cards and judges a shortlist; everything structured is handled by code).

## 8. Next steps (in this order unless Kahvi decides otherwise)

1. **Package the POC** (built 2–12 Nov 2026 in the flat layout; 140 tests pass with fakes on 14 Dec; the full CLI story has **not yet been run with the real models**) with the same behaviour: config, `loader` (read_sheet, norm_cell), `llm` (chat, chat_json with validation, prompts), `extract`, `catalogue` (DDL, store_card, card), `matcher`, `accept`, a CLI (`init-db`, `ingest <file>`, `match <entry>`, `accept <entry>`), and tests. Test the rules (steps 3–5, accept) with a fake LLM and fake embeddings; keep real-model runs as a separate, opt-in check. Keep `scenario_demo.ipynb` as the demo.
2. **Measure stability**: extract each test file several times; report how often key fields and verdicts change.
3. **Hard negative for the threshold**: an unrelated file, so `SIM_THRESHOLD` is actually tested.
4. **Facts by code or by LLM?** Years, level and code lengths can be measured exactly; decide with the section 8 evidence whether they move to code (with the LLM interpreting) or stay with the LLM (with code checking).
5. **Scale beyond one entry**: level filter, top-K shortlist by vector, source rule, judge in rank order (the design of `schema_matching_demo.ipynb`).
6. **Evaluation with the Kamus as ground truth**: hide the Kamus, extract cards from the sheets, compare per field; ablations (embeddings only / + rules / + LLM).
7. Messy incoming files: header not in row 1, title/footer rows, decimal comma, wide format (years as columns), multi-indicator sheets -> needs_review. Kab/Kota sheets that exceed the context window.
8. Review flow: how a reviewer sees and accepts proposals.

Open questions for the supervisor: Do producers send revised figures for published years? Should the bundle's conflicts be fixed in the Kamus or only flagged? Will future bundles usually come with or without a Kamus? Which database will the Data Vault run on (PostgreSQL or MySQL)? Who reviews proposals, and in what form?

## 9. Conventions

- Code, comments, prompts and docs in **English**; reviewer-facing proposals and LLM reasons in **Bahasa Indonesia**. Pusdatin reports use the "Konsolidasi Data" vocabulary (Kurasi, UKE, Walidata, Forum SDPP).
- Flag problems as issues; never silently fix data or the catalogue.
- Report results as measured. Do not claim a method works before it has been run with the real models and the numbers are shown; say which run a number comes from (LLM output varies between runs).
- Every LLM call: `max_tokens` set, `stop_reason` checked (`refusal` and `max_tokens` are errors), JSON output enforced by the API's structured outputs **and** validated with `jsonschema`. `claude-sonnet-5-5` rejects a non-default `temperature` and `thinking: disabled`, so the old rule "temperature 0, `think: false`" no longer applies; `EFFORT` in `llm.py` is the setting that remains.

## 10. How Kahvi works

- One step at a time; understanding before code. He is learning data engineering through this project and wants to understand every line. He reads fast and wants precision, not simplification.
- Explain from the concrete data (sheet 8, the stunting entries), not from theory he hasn't seen; he does not know Data Vault yet. Motivation before formula; official documentation over paraphrase.
- Detailed paragraphs over terse ones, no concept jumps between sentences.
- **Write the plan first; do not implement until he explicitly says go.**
- Diagrams in **draw.io**, not ASCII.
