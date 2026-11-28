import os
from pathlib import Path

import pytest
import requests

import extract
import llm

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
