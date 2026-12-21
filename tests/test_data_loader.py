"""Unit and regression tests for src/data_loader.py (EDA-M01-R1)."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from src.data_loader import (
    _deduplicate_column_names,
    load_sample_dataset,
    load_uploaded_file,
)
from src.validation import ValidationError


class _NamedBytesIO(io.BytesIO):
    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


def test_deduplicate_column_names_is_globally_collision_free() -> None:
    # EDA-012: ["a", " a", "a_1"] previously produced duplicate ["a", "a_1", "a_1"]
    result = _deduplicate_column_names(["a", " a", "a_1"])
    assert len(result) == len(set(result))
    assert result == ["a", "a_2", "a_1"]

    result2 = _deduplicate_column_names(["a_1", "a", "a", "a_2"])
    assert len(result2) == len(set(result2))
    assert result2 == ["a_1", "a", "a_3", "a_2"]

    result3 = _deduplicate_column_names(["", " ", "unnamed_0"])
    assert len(result3) == len(set(result3))


def test_legacy_xls_upload_raises_actionable_validation_error() -> None:
    fake_xls = _NamedBytesIO(b"dummy binary", "legacy_workbook.xls")
    with pytest.raises(ValidationError, match="Legacy .xls files are not supported"):
        load_uploaded_file(fake_xls)


def test_empty_and_corrupted_uploads_raise_validation_error() -> None:
    empty_csv = _NamedBytesIO(b"", "empty.csv")
    with pytest.raises(ValidationError, match="empty"):
        load_uploaded_file(empty_csv)

    bad_xlsx = _NamedBytesIO(b"not a real zip archive", "broken.xlsx")
    with pytest.raises(ValidationError, match="Could not read Excel"):
        load_uploaded_file(bad_xlsx)

    unsupported = _NamedBytesIO(b"{}", "data.json")
    with pytest.raises(ValidationError, match="Unsupported file format"):
        load_uploaded_file(unsupported)


def test_valid_csv_upload_with_colliding_headers_loads_uniquely() -> None:
    raw = b"a, a,a_1\n1,2,3\n4,5,6\n"
    csv_buf = _NamedBytesIO(raw, "sample.csv")
    df = load_uploaded_file(csv_buf)
    assert list(df.columns) == ["a", "a_2", "a_1"]
    assert len(df) == 2


def test_sample_datasets_preserve_deterministic_seeds_and_identifiers() -> None:
    h1 = load_sample_dataset("Metro Housing Market", seed=42)
    h2 = load_sample_dataset("Metro Housing Market", seed=42)
    pd.testing.assert_frame_equal(h1, h2)
    assert "property_id" in h1.columns
    assert len(h1) == 256

    c1 = load_sample_dataset("SaaS Customer Churn", seed=42)
    assert "account_id" in c1.columns
    assert len(c1) == 245

    b1 = load_sample_dataset("Clinical Biomarkers", seed=42)
    assert "patient_id" in b1.columns
    assert len(b1) == 224
