import os
from pathlib import Path

import pytest
import requests

import extract
import llm
from test_input_loader import two_sheet_workbook

DUMMY_DATA_DIR = Path(__file__).parent / "data_dummy"


def chat_model_available():
    """True if Ollama answers and has CHAT_MODEL installed."""
    try:
        r = requests.get(f"{llm.OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.exceptions.RequestException:
        return False
    return llm.CHAT_MODEL in {m["name"] for m in r.json()["models"]}


@pytest.fixture(scope="module")
def ext():
    """Extract the dummy file once with the real Gemma; every test below reads this result."""
    if os.environ.get("SCHEMAIT_REAL") != "1":
        pytest.skip("real-model test, run it with: SCHEMAIT_REAL=1 pytest")
    if not chat_model_available():
        pytest.skip(
            f"Ollama is not running at {llm.OLLAMA_URL} or {llm.CHAT_MODEL} is not installed"
        )
    result = extract.extract_schema(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx")
    print(result["seconds"])
    return result


def test_meaning_is_written(ext):
    assert ext["meaning"]


def test_file_name(ext):
    assert ext["file_name"] == "dummy_stunting_provinsi.xlsx"


def test_years(ext):
    assert ext["schema"]["tahun"] == [2023, 2024]


def test_level(ext):
    assert ext["schema"]["disagregasi"] == "Provinsi"


def test_no_source(ext):
    assert ext["schema"]["sumber_data"] is None
    assert ext["schema"]["sumber_singkatan"] is None


def test_columns_in_file_order(ext):
    names = [k["nama_kolom"] for k in ext["schema"]["kolom"]]
    assert names == ["periode", "kode_wil_dagri", "nilai"]


def test_column_roles(ext):
    roles = {k["nama_kolom"]: k["peran"] for k in ext["schema"]["kolom"]}
    assert roles == {
        "periode": "waktu",
        "kode_wil_dagri": "kode_wilayah",
        "nilai": "nilai",
    }


def test_region_code_length(ext):
    lengths = {k["nama_kolom"]: k["format_panjang"] for k in ext["schema"]["kolom"]}
    assert lengths["kode_wil_dagri"] == 2


# --- with a fake Gemma: what extract_schema sends and returns


def fake_gemma(monkeypatch):
    """llm.chat and llm.chat_json are recorded instead of sent; returns the list of user prompts."""
    prompts_seen = []

    def chat(system, user):
        prompts_seen.append(user)
        return "Makna."

    def chat_json(system, user, schema):
        prompts_seen.append(user)
        return {"nama_dataset": "X"}

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(llm, "chat_json", chat_json)
    return prompts_seen


def test_extract_one_sheet_of_several(tmp_path, monkeypatch):
    seen = fake_gemma(monkeypatch)
    path = two_sheet_workbook(tmp_path / "two.xlsx")
    result = extract.extract_schema(path, "11")
    assert (result["file_name"], result["sheet"]) == ("two.xlsx", "11")
    # both calls read sheet 11 and are told its name
    assert all("Sheet name: 11\n" in p and "2023,20.5" in p for p in seen)
    assert len(seen) == 2


def test_extract_names_the_only_sheet_and_no_sheet_for_csv(monkeypatch):
    fake_gemma(monkeypatch)
    xlsx = extract.extract_schema(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx")
    csv = extract.extract_schema(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv")
    assert xlsx["sheet"] is not None
    assert csv["sheet"] is None


def test_extract_several_sheets_needs_a_sheet(tmp_path, monkeypatch):
    fake_gemma(monkeypatch)
    with pytest.raises(ValueError, match="has 2 sheets"):
        extract.extract_schema(two_sheet_workbook(tmp_path / "two.xlsx"))
