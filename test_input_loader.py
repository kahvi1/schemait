from pathlib import Path

import openpyxl
import pandas
import pytest

import input_loader

DUMMY_DATA_DIR = Path(__file__).parent / "data_dummy"

print(input_loader.validate_inputtype(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx"))
print(input_loader.validate_inputtype(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv"))


def test_input_xlsx():
    assert (
        input_loader.validate_inputtype(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx")
        == "xlsx"
    )


def test_input_csv():
    assert (
        input_loader.validate_inputtype(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv")
        == "csv"
    )


# leave it for later
# def test_input_txt():
#     assert (
#         input_loader.validate_inputtype(DUMMY_DATA_DIR / "dummy_stunting_provinsi.txt")
#         == None
#     )


def test_read_input_xlsx():
    df = input_loader.read_input(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx")
    assert isinstance(df, pandas.DataFrame)


def test_read_input_csv():
    df = input_loader.read_input(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv")
    assert isinstance(df, pandas.DataFrame)


def test_csv_and_xlsx_give_the_same_values():
    a = input_loader.read_input(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx")
    b = input_loader.read_input(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv")
    print(a.values.tolist())
    print(b.values.tolist())
    assert a.values.tolist() == b.values.tolist()


def test_file_context():
    ctx = input_loader.file_context(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx")
    assert ctx.startswith("File name: dummy_stunting_provinsi.xlsx\n")
    assert "(CSV, 8 data rows)" in ctx
    assert "periode,kode_wil_dagri,nilai\n" in ctx
    assert "2024,13,23\n" in ctx


def two_sheet_workbook(path):
    """A workbook with sheets '8' and '11', each with a header and one row."""
    wb = openpyxl.Workbook()
    wb.remove(wb.worksheets[0])
    for name, year in (("8", 2024), ("11", 2023)):
        ws = wb.create_sheet(name)
        ws.append(["periode", "nilai"])
        ws.append([year, 20.5])
    wb.save(path)
    return path


def test_read_input_several_sheets_needs_a_sheet(tmp_path):
    path = two_sheet_workbook(tmp_path / "two.xlsx")
    with pytest.raises(ValueError, match="has 2 sheets"):
        input_loader.read_input(path)


def test_read_input_reads_the_chosen_sheet(tmp_path):
    path = two_sheet_workbook(tmp_path / "two.xlsx")
    assert input_loader.read_input(path, "11").values.tolist() == [[2023, 20.5]]
    with pytest.raises(ValueError, match="no sheet"):
        input_loader.read_input(path, "99")


def test_read_input_accepts_a_string_path():
    df = input_loader.read_input(str(DUMMY_DATA_DIR / "dummy_stunting_provinsi.xlsx"))
    assert len(df) == 8


def workbook(path, sheets):
    """A workbook built from {sheet name: list of rows}."""
    wb = openpyxl.Workbook()
    wb.remove(wb.worksheets[0])
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def test_list_sheets(tmp_path):
    path = two_sheet_workbook(tmp_path / "two.xlsx")
    assert input_loader.list_sheets(path) == ["8", "11"]
    assert input_loader.list_sheets(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv") == [
        None
    ]


def test_resolve_sheet(tmp_path):
    path = two_sheet_workbook(tmp_path / "two.xlsx")
    assert input_loader.resolve_sheet(path, "11") == "11"
    csv = DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv"
    assert input_loader.resolve_sheet(csv) is None


def test_file_context_names_the_sheet(tmp_path):
    path = two_sheet_workbook(tmp_path / "two.xlsx")
    ctx = input_loader.file_context(path, "11")
    assert ctx.startswith("File name: two.xlsx\nSheet name: 11\n\nSheet contents (CSV, 1 data rows)")
    csv = input_loader.file_context(DUMMY_DATA_DIR / "dummy_stunting_provinsi.csv")
    assert "Sheet name" not in csv


def test_file_context_refuses_an_empty_sheet(tmp_path):
    path = workbook(
        tmp_path / "gaps.xlsx",
        {"data": [["periode", "nilai"], [2024, 1.5]], "header only": [["periode"]], "blank": []},
    )
    assert "2024,1.5" in input_loader.file_context(path, "data")
    for sheet in ("header only", "blank"):
        with pytest.raises(ValueError, match="has no data rows"):
            input_loader.file_context(path, sheet)


def test_a_kamus_workbook_is_refused_whatever_sheet_is_asked(tmp_path):
    path = workbook(
        tmp_path / "kamus.xlsx",
        {"8": [["periode", "nilai"], [2024, 1.5]], "Otorisasi": [["email"], ["x@y.z"]]},
    )
    for call in (
        lambda: input_loader.list_sheets(path),
        lambda: input_loader.read_input(path, "8"),
        lambda: input_loader.file_context(path, "8"),
    ):
        with pytest.raises(ValueError, match="looks like the Kamus"):
            call()


def test_a_sheet_with_a_staff_column_is_refused(tmp_path):
    path = workbook(
        tmp_path / "staff.xlsx",
        {
            "8": [["periode", "nilai"], [2024, 1.5]],
            "pic": [["periode", "Penanggung Jawab Data Internal"], [2024, "nama"]],
        },
    )
    assert input_loader.read_input(path, "8").values.tolist() == [[2024, 1.5]]
    with pytest.raises(ValueError, match="staff-data column"):
        input_loader.read_input(path, "pic")
