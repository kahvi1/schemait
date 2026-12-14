import re
from pathlib import Path

import filetype
import pandas
from python_calamine import CalamineWorkbook

ALLOWED_FILE_EXT = {"xlsx", "xls", "csv"}

# The Kamus holds staff names, phone numbers and e-mails (CLAUDE.md, Privacy). A workbook
# with one of these sheets, or a sheet with one of these words in its first row, is refused
# before any cell below the first row is read.
PRIVATE_SHEETS = {"otorisasi", "struktur dan elemen"}
PRIVATE_COLUMNS = ("penanggung jawab", "review by pusdatin")


def has_private_sheet(names):
    """True if one of the sheet names is a Kamus sheet with staff data."""
    return any(str(n).strip().casefold() in PRIVATE_SHEETS for n in names)


def has_private_column(header):
    """True if the first row of a sheet (a list of cell values) names a staff-data column."""
    text = " ".join(str(v) for v in header).casefold()
    return any(c in text for c in PRIVATE_COLUMNS)


# validate the input file type. Here is the supported file format list:
# 1. Excel (xlsx, xls)
# 2. csv
def validate_inputtype(path):
    """
    Validate the input filetype

    Args:
        path: data file path

    Return:
        file extension of the data
    """

    kind = filetype.guess_extension(path)

    if kind is None:
        try:
            pandas.read_csv(path, nrows=5)  # only checks that it parses as CSV
            kind = "csv"
        except (
            UnicodeDecodeError,
            pandas.errors.ParserError,
            pandas.errors.EmptyDataError,
        ):
            return None

    if kind not in ALLOWED_FILE_EXT:
        return None
    return kind


def norm_cell(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else v
    s = str(v).strip()
    if not s:
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+[.,]\d+", s):
        f = float(s.replace(",", "."))
        return int(f) if f.is_integer() else f
    return s


def clean_df(df):
    """Normalize the entire data"""

    # drop columns with no header
    df = df.loc[:, [not str(c).startswith("Unnamed:") for c in df.columns]]
    # drop rows that are completely empty
    df = df.dropna(how="all").reset_index(drop=True)
    # empty cells: NaN -> None, which norm_cell expects
    df = df.astype(object).where(df.notna(), None)
    # dtype=object stops pandas turning 20 into 20.0
    return pandas.DataFrame(
        {
            c: pandas.Series([norm_cell(v) for v in df[c]], dtype=object)
            for c in df.columns
        }
    )


def sheet_names(path):
    """
    Every sheet name of a workbook, in the workbook's order

    Raises ValueError for a workbook that looks like the Kamus: reading "all sheets" must
    never reach its staff data.
    """
    path = Path(path)
    names = pandas.ExcelFile(path, engine="calamine").sheet_names
    if has_private_sheet(names):
        raise ValueError(
            f"{path.name} looks like the Kamus Data (it has a sheet with staff data); "
            "it is not read"
        )
    return names


def pick_sheet(path, sheet=None):
    """
    The sheet to read from a workbook

    Args:
        path: workbook path
        sheet: sheet name; may be None only if the workbook has one sheet

    Return:
        the sheet name
    """
    path = Path(path)
    names = sheet_names(path)
    if sheet is None:
        if len(names) != 1:
            raise ValueError(
                f"{path.name} has {len(names)} sheets ({', '.join(map(str, names))}); choose one"
            )
        return names[0]
    if sheet not in names:
        raise ValueError(f"{path.name} has no sheet {sheet!r}")
    return sheet


def list_sheets(path):
    """
    The parts of a file that each become one catalogue entry

    Return:
        every sheet name of a workbook; [None] for a csv, which has no sheets
    """
    path = Path(path)
    match validate_inputtype(path):
        case "xlsx" | "xls":
            return sheet_names(path)
        case "csv":
            return [None]
        case _:
            raise ValueError(f"{path.name}: file type not supported")


def resolve_sheet(path, sheet=None):
    """The sheet that read_input reads: the chosen or only sheet of a workbook, None for a csv."""
    path = Path(path)
    match validate_inputtype(path):
        case "xlsx" | "xls":
            return pick_sheet(path, sheet)
        case "csv":
            return None
        case _:
            raise ValueError(f"{path.name}: file type not supported")


def check_header(path, sheet):
    """Raise ValueError if the first row of this sheet names a staff-data column."""
    rows = CalamineWorkbook.from_path(path).get_sheet_by_name(sheet).to_python(nrows=1)
    if rows and has_private_column(rows[0]):
        raise ValueError(
            f"{Path(path).name}: sheet {sheet!r} has a staff-data column; it is not read"
        )


def read_input(path, sheet=None):
    """
    Reading the input file

    Args:
        path: data file path
        sheet: sheet name for a workbook with several sheets; ignored for csv

    return:
        pandas.DataFrame
    """
    path = Path(path)
    sheet = resolve_sheet(path, sheet)
    if sheet is None:
        return clean_df(pandas.read_csv(path, dtype=object))
    check_header(path, sheet)
    return clean_df(
        pandas.read_excel(path, sheet_name=sheet, dtype=object, engine="calamine")
    )


def file_context(path, sheet=None):
    """
    File name, sheet name and sheet contents as text, for the LLM

    The sheet name is given because in a workbook with several sheets it can be the only
    thing that tells two sheets apart. A csv has no sheet name line.
    """
    path = Path(path)
    sheet = resolve_sheet(path, sheet)
    df = read_input(path, sheet)
    where = path.name if sheet is None else f"{path.name}: sheet {sheet!r}"
    if df.empty:
        raise ValueError(f"{where} has no data rows")
    sheet_line = "" if sheet is None else f"Sheet name: {sheet}\n"
    return (
        f"File name: {path.name}\n"
        f"{sheet_line}\n"
        f"Sheet contents (CSV, {len(df)} data rows):\n"
        f"{df.to_csv(index=False)}"
    )
