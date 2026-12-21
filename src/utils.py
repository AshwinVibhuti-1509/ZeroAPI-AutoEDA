"""Shared utility helpers for CSV export and consistent metric formatting.

EDA-M05 (`EDA-028`) — spreadsheet-safe CSV export policy (`CSV_EXPORT_POLICY_VERSION = 1`)
-----------------------------------------------------------------------------------------
`dataframe_to_csv_bytes()` is secure by default. It serialises a *separate* export frame and
never mutates the source DataFrame, its transformation history, or its fingerprints.

A text value (a data cell of a non-numeric column, or a column header) is *formula-like* when
  - its first character is TAB, CR or LF, or
  - its first character that is not whitespace / an invisible control or format character
    (Unicode categories Cc, Cf, Zs, Zl, Zp) is one of  = + - @  or a full-width variant
    (U+FF1D, U+FF0B, U+FF0D, U+FF20),
  unless the entire value is a plain decimal number literal such as "-12", "+3.5" or "-1e-3",
  which spreadsheets parse as a number rather than a formula.
Formula-like values are neutralised by prefixing one apostrophe ('), so they are stored as text.
Numeric, boolean and temporal dtypes (including genuine negative numbers) are never altered;
non-string objects in text columns are checked through their `str()` rendering, exactly as
pandas would write them. Standard RFC 4180 quoting (`csv.QUOTE_MINIMAL`, `"` doubled) is applied
afterwards, so embedded delimiters, quotes and line breaks stay inside one field; the record
terminator is always CRLF and the encoding UTF-8 (no BOM), independent of the host OS.

Limitations: this mitigates the documented formula-injection vectors for mainstream spreadsheet
applications; it does not guarantee safety for every spreadsheet engine or import mode. The
neutralising apostrophe becomes part of the exported text. `dataframe_to_csv_bytes(df,
spreadsheet_safe=False)` produces a raw fidelity-preserving export that MAY contain formula-like
strings and must only be opened in tools that do not evaluate formulas.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
import numbers
import re
import unicodedata
from typing import Any

import pandas as pd

CSV_EXPORT_POLICY_VERSION = 1
CSV_LINE_TERMINATOR = "\r\n"
CSV_ENCODING = "utf-8"
FORMULA_NEUTRALIZATION_PREFIX = "'"
FORMULA_TRIGGER_CHARS = frozenset({"=", "+", "-", "@", "＝", "＋", "－", "＠"})
LEADING_CONTROL_TRIGGERS = frozenset({"\t", "\r", "\n"})
_SKIPPABLE_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Zs", "Zl", "Zp"})
_PLAIN_NUMBER_LITERAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
RAW_CSV_EXPORT_WARNING = (
    "Raw CSV export preserves every value exactly and may contain formula-like strings "
    "(beginning with =, +, -, @, tab or carriage return) that spreadsheet applications can "
    "execute. Open it only in tools that do not evaluate formulas."
)


def _first_significant_char(text: str) -> str | None:
    for ch in text:
        if ch.isspace() or unicodedata.category(ch) in _SKIPPABLE_UNICODE_CATEGORIES:
            continue
        return ch
    return None


def is_formula_like_text(text: str) -> bool:
    """Return True if `text` would be interpreted as a formula by common spreadsheet applications."""
    if not isinstance(text, str) or not text:
        return False
    if text[0] in LEADING_CONTROL_TRIGGERS:
        return True
    first = _first_significant_char(text)
    if first is None or first not in FORMULA_TRIGGER_CHARS:
        return False
    return _PLAIN_NUMBER_LITERAL.fullmatch(text) is None


def neutralize_spreadsheet_value(value: Any) -> Any:
    """Return `value` unchanged unless its CSV text rendering is formula-like; then return "'" + text."""
    if value is None or isinstance(value, (bool, numbers.Number)):
        return value
    try:
        if pd.isna(value):
            return value
    except (TypeError, ValueError):
        pass
    text = value if isinstance(value, str) else str(value)
    if is_formula_like_text(text):
        return FORMULA_NEUTRALIZATION_PREFIX + text
    return value


@dataclass(frozen=True)
class CsvExport:
    """Serialised CSV bytes plus an auditable description of the export transformation."""

    data: bytes
    spreadsheet_safe: bool
    neutralized_cells: int
    neutralized_headers: int
    policy_version: int = CSV_EXPORT_POLICY_VERSION

    def describe(self) -> str:
        if not self.spreadsheet_safe:
            return RAW_CSV_EXPORT_WARNING
        if self.neutralized_cells == 0 and self.neutralized_headers == 0:
            return "Spreadsheet-safe CSV: no formula-like values were found; all values are written unchanged."
        return (
            f"Spreadsheet-safe CSV: {self.neutralized_cells:,} formula-like cell(s) and "
            f"{self.neutralized_headers:,} header(s) were prefixed with an apostrophe (') so that "
            "spreadsheet applications treat them as text. Your working dataset is unchanged."
        )


def _neutralize_label(label: Any) -> tuple[Any, int]:
    if isinstance(label, tuple):
        parts = [neutralize_spreadsheet_value(v) for v in label]
        changed = sum(1 for old, new in zip(label, parts) if new is not old)
        return tuple(parts), changed
    new = neutralize_spreadsheet_value(label)
    return new, int(new is not label)


def build_spreadsheet_safe_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """
    Return `(export_frame, neutralized_cells, neutralized_headers)`. The export frame is a new
    DataFrame; `df` (values, columns, dtypes, attrs) is never modified.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("build_spreadsheet_safe_frame requires a pandas DataFrame.")
    out = df.copy(deep=False)
    cells = 0
    for pos in range(df.shape[1]):
        series = df.iloc[:, pos]
        dtype = series.dtype
        if not (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            continue
        values = series.astype(object).tolist()
        new_values = [neutralize_spreadsheet_value(v) for v in values]
        changed = sum(1 for old, new in zip(values, new_values) if new is not old)
        if changed:
            cells += changed
            out.isetitem(pos, pd.Series(new_values, index=series.index, dtype=object, name=series.name))
    headers = 0
    new_labels: list[Any] = []
    for label in df.columns:
        new_label, n = _neutralize_label(label)
        headers += n
        new_labels.append(new_label)
    if headers:
        if isinstance(df.columns, pd.MultiIndex):
            out.columns = pd.MultiIndex.from_tuples(new_labels, names=df.columns.names)
        else:
            out.columns = pd.Index(new_labels, dtype=object, name=df.columns.name)
    return out, cells, headers


def dataframe_to_csv_export(df: pd.DataFrame, *, spreadsheet_safe: bool = True) -> CsvExport:
    """Serialise `df` to UTF-8 CSV (CRLF, RFC 4180 minimal quoting) under the EDA-028 policy."""
    if spreadsheet_safe:
        frame, cells, headers = build_spreadsheet_safe_frame(df)
    else:
        frame, cells, headers = df, 0, 0
    text = frame.to_csv(index=False, quoting=csv.QUOTE_MINIMAL, lineterminator=CSV_LINE_TERMINATOR)
    return CsvExport(
        data=text.encode(CSV_ENCODING),
        spreadsheet_safe=bool(spreadsheet_safe),
        neutralized_cells=cells,
        neutralized_headers=headers,
    )


def dataframe_to_csv_bytes(df: pd.DataFrame, *, spreadsheet_safe: bool = True) -> bytes:
    """Serialize a Pandas DataFrame to UTF-8 CSV bytes for download (spreadsheet-safe by default)."""
    return dataframe_to_csv_export(df, spreadsheet_safe=spreadsheet_safe).data


def format_bytes(num_bytes: int) -> str:
    """Format raw byte counts into human-readable units."""
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def format_optional_metric(
    value: float | int | None,
    fmt: str = ",.3f",
    unavailable: str = "N/A",
) -> str:
    """Consistently format optional statistical metrics, rendering None or non-finite values as 'N/A'."""
    if value is None:
        return unavailable
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return unavailable
    if not math.isfinite(fval):
        return unavailable
    return format(fval, fmt)
