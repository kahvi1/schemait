import re
from pathlib import Path

import filetype
import pandas

ALLOWED_FILE_EXT = {"xlsx", "xls", "csv"}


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


def pick_sheet(path, sheet=None):
    """
    The sheet to read from a workbook

    Args:
        path: workbook path
        sheet: sheet name; may be None only if the workbook has one sheet

    Return:
        the sheet name
    """
    names = pandas.ExcelFile(path, engine="calamine").sheet_names
    if sheet is None:
        if len(names) != 1:
            raise ValueError(
                f"{path.name} has {len(names)} sheets ({', '.join(map(str, names))}); choose one"
            )
        return names[0]
    if sheet not in names:
        raise ValueError(f"{path.name} has no sheet {sheet!r}")
    return sheet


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
    file_type = validate_inputtype(path)
    match file_type:
        case "xlsx" | "xls":
            return clean_df(
                pandas.read_excel(
                    path,
                    sheet_name=pick_sheet(path, sheet),
                    dtype=object,
                    engine="calamine",
                )
            )
        case "csv":
            return clean_df(pandas.read_csv(path, dtype=object))
        case _:
            raise ValueError(f"{path.name}: file type not supported")


def file_context(path, sheet=None):
    """File name and sheet contents as text, for the LLM"""
    path = Path(path)
    df = read_input(path, sheet)
    return (
        f"File name: {path.name}\n\n"
        f"Sheet contents (CSV, {len(df)} data rows):\n"
        f"{df.to_csv(index=False)}"
    )
