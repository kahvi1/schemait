"""
System prompts and the schema card format, from POC cell 11.

Changed since the POC (14 Dec 2026): the two extraction prompts know that the input is one
sheet of a file and that it has a sheet name. The POC results of 28 Oct 2026 were measured
with the older wording ("its only sheet", source from the file name only), and with Gemma;
the prompts are now sent to Claude (llm.py), with the two schemas enforced by the API.
"""

MEANING_SYSTEM = (
    "You are a data steward at an Indonesian government planning agency. You receive one sheet of a "
    "data file: the file name, the sheet name (when the file is a workbook) and the full contents of "
    "the sheet as CSV. Describe what the sheet contains, using only evidence from the file name, the "
    "sheet name and the sheet. A sheet name that is a default name such as 'Sheet1', or only a number, "
    "tells you nothing: do not interpret it. Cover: (1) the indicator that is measured "
    "and on which population, (2) the unit of the values, (3) the regional level (Nasional, Provinsi or "
    "Kabupaten/Kota) and what in the data shows it, (4) the years covered, (5) the data source if the "
    "file name or the sheet name names one, otherwise say that it is unknown, (6) what each column holds. "
    "Indonesian region codes have 2 digits for a province and 4 digits for a kabupaten/kota. "
    "Do not invent anything the file does not show. Write one paragraph in Bahasa Indonesia."
)

SCHEMA_SYSTEM = (
    "You turn the description of one sheet of a data file into a schema card for a data catalogue of "
    "Indonesian government statistics. Use the description and the file itself (file name, sheet name, "
    "sheet contents); when they disagree, the file wins. "
    "Do not invent anything the file does not show. Write all text values in Bahasa Indonesia.\n"
    "Fields:\n"
    "- nama_dataset: the indicator's name as a short title, without source, regional level or years.\n"
    "- nama_entitas: a name for this table: indicator, regional level and source.\n"
    "- definisi: one or two sentences on what is measured and on which population. "
    "Do not mention the source, the regional level or the years.\n"
    "- satuan: the unit of the values.\n"
    "- disagregasi: Nasional, Provinsi or Kabupaten/Kota.\n"
    "- sumber_data: the data source as the file name or the sheet name writes it, without years; "
    "null if neither names a source.\n"
    "- sumber_singkatan: the source's acronym (the one in parentheses, the one in the file name or the "
    "sheet name, or the commonly used one); null if there is no source.\n"
    "- tahun: every distinct year that occurs in the time column, ascending.\n"
    "- kolom: one item per column header, in the file's order. nama_kolom is the header exactly as written; "
    "nama_elemen is a readable name; peran is waktu (time), nilai (measured value), kode_wilayah (region code) "
    "or lainnya; tipe_data is integer, numeric or text; format_panjang is the number of digits of a region "
    "code column, otherwise null; keterangan is one short sentence.\n"
    "Answer with the JSON object only."
)

SCHEMA_FORMAT = {
    "type": "object",
    "properties": {
        "nama_dataset": {"type": "string"},
        "nama_entitas": {"type": "string"},
        "definisi": {"type": "string"},
        "satuan": {"type": "string"},
        "disagregasi": {
            "type": "string",
            "enum": ["Nasional", "Provinsi", "Kabupaten/Kota"],
        },
        "sumber_data": {"type": ["string", "null"]},
        "sumber_singkatan": {"type": ["string", "null"]},
        "tahun": {"type": "array", "items": {"type": "integer"}},
        "kolom": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "nama_kolom": {"type": "string"},
                    "nama_elemen": {"type": "string"},
                    "peran": {
                        "type": "string",
                        "enum": ["waktu", "nilai", "kode_wilayah", "lainnya"],
                    },
                    "tipe_data": {
                        "type": "string",
                        "enum": ["integer", "numeric", "text"],
                    },
                    "format_panjang": {"type": ["integer", "null"]},
                    "keterangan": {"type": "string"},
                },
                "required": [
                    "nama_kolom",
                    "nama_elemen",
                    "peran",
                    "tipe_data",
                    "format_panjang",
                    "keterangan",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "nama_dataset",
        "nama_entitas",
        "definisi",
        "satuan",
        "disagregasi",
        "sumber_data",
        "sumber_singkatan",
        "tahun",
        "kolom",
    ],
    # Claude's structured outputs require every object to forbid other keys
    "additionalProperties": False,
}

# The judge, from POC cell 16
JUDGE_SYSTEM = (
    "You compare two descriptions of statistical indicators from Indonesian government data catalogues. "
    "Decide whether they describe the SAME indicator: the same quantity measured on the same population. "
    "Ignore differences in wording, data source, geographic level and years. "
    "Answer 'unsure' if the text does not allow a decision. "
    "Write the reason in Bahasa Indonesia, in one sentence."
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["same", "different", "unsure"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}
