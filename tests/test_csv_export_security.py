"""EDA-028 (EDA-M05): spreadsheet-safe CSV export regressions.

Formula payloads are never executed: every assertion inspects serialised bytes and an independent
`csv` module parse of those bytes.
"""

from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd
import pytest

from src.dataset_identity import compute_dataframe_fingerprint
from src.transformation_engine import TransformationSession
from src.utils import (
    CSV_EXPORT_POLICY_VERSION,
    RAW_CSV_EXPORT_WARNING,
    dataframe_to_csv_bytes,
    dataframe_to_csv_export,
    is_formula_like_text,
    neutralize_spreadsheet_value,
)


def _parse(data: bytes) -> list[list[str]]:
    assert not data.startswith(b"\xef\xbb\xbf")  # no BOM
    return list(csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("=1+1", True), ("+1+1", True), ("-1+1", True), ("@SUM(A1)", True),
        ("=HYPERLINK(\"http://x\")", True), ("\t=1", True), ("\r=1", True), ("\n=1", True),
        ("\tplain", True), ("\rplain", True), ("\nplain", True),
        ("  =1+1", True), (" =1", True), ("​=1", True), ("﻿@x", True), ("\x00=1", True),
        ("＝1+1", True), ("＋1", True), ("＠1", True),
        ("-", True), ("--", True), ("- bullet", True), ("+-5", True), ("-1,000", True),
        ("-12", False), ("+3.5", False), ("-0.25", False), ("-1e-3", False), (".5", False),
        ("hello", False), ("a=b", False), ("email@example.com", False), ("  padded", False),
        ("", False), ("   ", False), ("Zürich", False), ("日本語", False), ("1-2", False),
    ],
)
def test_formula_detection_matrix(text: str, expected: bool) -> None:
    assert is_formula_like_text(text) is expected


def test_neutralization_preserves_non_text_values() -> None:
    for v in (-5, -5.5, np.int64(-3), np.float64(-0.1), True, None, np.nan, pd.NA, pd.NaT):
        assert neutralize_spreadsheet_value(v) is v
    assert neutralize_spreadsheet_value("=1") == "'=1"
    assert neutralize_spreadsheet_value(" -x") == "' -x"


def _payload_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "=HEADER()": ["=1+1", "plain", None],
            "+h2": ["@cmd", "-12", "a,b"],
            "-h3": [-1.5, np.nan, 3.0],
            "@h4": pd.array([-7, None, 2], dtype="Int64"),
            "\th5": ['say "hi"', "line1\nline2", "\t=x"],
            "safe": ["Zürich ✓", "", "  =SUM(A1:A9)"],
            "cat": pd.Categorical(["=c", "ok", "=c"]),
        }
    )


def test_cells_headers_and_quoting_in_serialized_bytes() -> None:
    df = _payload_frame()
    export = dataframe_to_csv_export(df)
    assert export.spreadsheet_safe and export.policy_version == CSV_EXPORT_POLICY_VERSION
    data = export.data
    assert b"\r\n" in data and data.endswith(b"\r\n")
    rows = _parse(data)
    assert rows[0] == ["'=HEADER()", "'+h2", "'-h3", "'@h4", "'\th5", "safe", "cat"]
    body = rows[1:]
    assert [r[0] for r in body] == ["'=1+1", "plain", ""]
    assert [r[1] for r in body] == ["'@cmd", "-12", "a,b"]  # numeric-literal string kept; comma quoted
    assert [r[2] for r in body] == ["-1.5", "", "3.0"]  # genuine negative floats untouched
    assert [r[3] for r in body] == ["-7", "", "2"]  # nullable negative ints untouched
    assert [r[4] for r in body] == ['say "hi"', "line1\nline2", "'\t=x"]
    assert [r[5] for r in body] == ["Zürich ✓", "", "'  =SUM(A1:A9)"]
    assert [r[6] for r in body] == ["'=c", "ok", "'=c"]
    assert export.neutralized_headers == 5
    assert export.neutralized_cells == 6  # =1+1, @cmd, \t=x, "  =SUM", =c, =c
    # Raw bytes: embedded quote doubled, embedded newline and comma inside quoted fields.
    assert b'"say ""hi"""' in data and b'"line1\nline2"' in data and b'"a,b"' in data
    # No field begins with a raw formula trigger once parsed.
    for row in rows:
        for cell in row:
            assert not is_formula_like_text(cell) or cell.startswith("'")


def test_source_dataframe_and_fingerprint_unchanged() -> None:
    df = _payload_frame()
    before_fp = compute_dataframe_fingerprint(df)
    before_cols = list(df.columns)
    before_dtypes = df.dtypes.copy()
    snapshot = df.copy(deep=True)
    dataframe_to_csv_bytes(df)
    assert list(df.columns) == before_cols
    assert df.dtypes.equals(before_dtypes)
    pd.testing.assert_frame_equal(df, snapshot)
    assert compute_dataframe_fingerprint(df) == before_fp


def test_session_history_and_fingerprints_unchanged_by_export() -> None:
    df = pd.DataFrame({"id": [1, 2, 3, 3], "note": ["=evil()", "ok", None, None], "v": [-1.0, 2.0, np.nan, np.nan]})
    session = TransformationSession(df)
    session.apply_operation("drop_duplicates")
    fp_before = (session.original_fingerprint, session.current_fingerprint)
    status_before = session.get_history_status()
    dataframe_to_csv_bytes(session.current_df)
    dataframe_to_csv_bytes(session.original_df)
    assert (session.original_fingerprint, session.current_fingerprint) == fp_before
    assert session.get_history_status() == status_before


def test_raw_export_is_explicit_and_fidelity_preserving() -> None:
    df = _payload_frame()
    raw = dataframe_to_csv_export(df, spreadsheet_safe=False)
    assert not raw.spreadsheet_safe and raw.describe() == RAW_CSV_EXPORT_WARNING
    rows = _parse(raw.data)
    assert rows[0][0] == "=HEADER()" and rows[1][0] == "=1+1"
    assert "formula-like" in RAW_CSV_EXPORT_WARNING


def test_empty_missing_unicode_and_round_trip() -> None:
    df = pd.DataFrame({"a": ["", None, "naïve", "😀"], "b": [np.nan, -0.0, 1e-300, -2.5e10]})
    rows = _parse(dataframe_to_csv_bytes(df))
    assert rows == [["a", "b"], ["", ""], ["", "-0.0"], ["naïve", "1e-300"], ["😀", "-25000000000.0"]]
    empty = pd.DataFrame({"=x": pd.Series([], dtype=object)})
    assert _parse(dataframe_to_csv_bytes(empty)) == [["'=x"]]
    # Re-reading the safe export yields the original values except the documented apostrophe prefix.
    back = pd.read_csv(io.BytesIO(dataframe_to_csv_bytes(_payload_frame())), keep_default_na=False)
    assert back.iloc[0, 0] == "'=1+1" and back.iloc[1, 0] == "plain"


def test_non_string_objects_checked_via_rendering_and_duplicate_headers() -> None:
    class Weird:
        def __str__(self) -> str:
            return "=WEIRD()"

    df = pd.DataFrame([[Weird(), 1], ["x", 2]], columns=["=dup", "=dup"])
    rows = _parse(dataframe_to_csv_bytes(df))
    assert rows[0] == ["'=dup", "'=dup"]
    assert rows[1][0] == "'=WEIRD()"
    multi = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([("=top", "a"), ("ok", "@b")]))
    mrows = _parse(dataframe_to_csv_bytes(multi))
    assert mrows[0] == ["'=top", "ok"] and mrows[1] == ["a", "'@b"]
