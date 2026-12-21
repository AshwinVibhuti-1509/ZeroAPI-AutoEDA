"""
Regression tests for SHA-256 Dataset Identity, Ownership-Safe Cloning & Canonical Fingerprinting
(EDA-M02-FINAL / EDA-022, EDA-051, EDA-053, EDA-057, EDA-058, EDA-060, EDA-061).
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import zoneinfo

import numpy as np
import pandas as pd
import pytest

from src.dataset_identity import (
    FINGERPRINT_ALGORITHM,
    FINGERPRINT_SCHEMA_VERSION,
    SAMPLE_GENERATOR_SCHEMA_VERSION,
    SUPPORTED_FINGERPRINT_DTYPE_FAMILIES,
    UNSUPPORTED_FINGERPRINT_DTYPE_FAMILIES,
    build_in_memory_identity,
    clone_dataframe_owned,
    compute_dataframe_fingerprint,
    compute_raw_bytes_fingerprint,
    load_sample_with_identity,
    load_uploaded_with_identity,
    validate_dataframe_fingerprint_types,
)
from src.transformation_engine import (
    TransformationError,
    TransformationSession,
    apply_dataset_to_state,
)
from src.validation import ValidationError


def test_identical_filename_and_size_with_different_bytes_produce_distinct_identities() -> None:
    # EDA-022: Exact same filename AND exact same byte length, but different contents
    csv_a = b"id,value\n1,10\n2,20\n"
    csv_b = b"id,value\n1,10\n2,21\n"
    assert len(csv_a) == len(csv_b)

    df_a, id_a = load_uploaded_with_identity(csv_a, "report.csv")
    df_b, id_b = load_uploaded_with_identity(csv_b, "report.csv")

    assert id_a.display_name == id_b.display_name == "report.csv"
    assert id_a.raw_byte_size == id_b.raw_byte_size == len(csv_a)
    assert id_a.raw_source_fingerprint != id_b.raw_source_fingerprint
    assert id_a.parsed_fingerprint != id_b.parsed_fingerprint
    assert id_a.session_key != id_b.session_key
    assert id_a.fingerprint_algorithm == FINGERPRINT_ALGORITHM == "sha256"
    assert id_a.fingerprint_schema_version == FINGERPRINT_SCHEMA_VERSION == 3
    assert id_a.parser_settings["file_format"] == "csv"
    assert id_a.parser_settings["encoding"] == "utf-8"
    assert not df_a.equals(df_b)


def test_identical_content_across_repeated_loads_and_renames_matches_identity() -> None:
    csv_bytes = b"a,b\n1,alpha\n2,beta\n"
    df_1, id_1 = load_uploaded_with_identity(csv_bytes, "first_name.csv")
    df_2, id_2 = load_uploaded_with_identity(csv_bytes, "renamed_copy.csv")

    pd.testing.assert_frame_equal(df_1, df_2, check_dtype=True, check_index_type=True)
    assert id_1.raw_source_fingerprint == id_2.raw_source_fingerprint
    assert id_1.parsed_fingerprint == id_2.parsed_fingerprint
    # Filename is descriptive metadata, not the identity
    assert id_1.session_key == id_2.session_key
    assert id_1.display_name == "first_name.csv"
    assert id_2.display_name == "renamed_copy.csv"


def test_dataframe_fingerprint_sensitive_to_dtype_column_order_row_order_and_index() -> None:
    base = pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]})
    fp_base = compute_dataframe_fingerprint(base)

    # Identical copy produces identical fingerprint
    assert compute_dataframe_fingerprint(base.copy(deep=True)) == fp_base

    # Dtype change (int64 -> float64, int64 -> Int64)
    as_float = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10, 20, 30]})
    as_nullable_int = pd.DataFrame({"x": pd.Series([1, 2, 3], dtype="Int64"), "y": [10, 20, 30]})
    assert compute_dataframe_fingerprint(as_float) != fp_base
    assert compute_dataframe_fingerprint(as_nullable_int) != fp_base
    assert compute_dataframe_fingerprint(as_float) != compute_dataframe_fingerprint(as_nullable_int)

    # Column order change
    reordered_cols = base[["y", "x"]].copy()
    assert compute_dataframe_fingerprint(reordered_cols) != fp_base

    # Row order change (with reset index so only row order differs)
    reordered_rows = base.iloc[[2, 1, 0]].reset_index(drop=True)
    assert compute_dataframe_fingerprint(reordered_rows) != fp_base

    # Index change (custom Index vs RangeIndex, and MultiIndex)
    custom_index = base.copy()
    custom_index.index = pd.Index([100, 200, 300], name="row_id")
    multi_index = base.copy()
    multi_index.index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 3)], names=["g", "k"])
    assert compute_dataframe_fingerprint(custom_index) != fp_base
    assert compute_dataframe_fingerprint(multi_index) != fp_base
    assert compute_dataframe_fingerprint(custom_index) != compute_dataframe_fingerprint(multi_index)


def test_dataframe_fingerprint_distinguishes_missing_values_from_literal_sentinels() -> None:
    df_missing = pd.DataFrame({"c": [None, "ok", "ok"]})
    df_nan = pd.DataFrame({"c": [np.nan, "ok", "ok"]})
    df_literal_na = pd.DataFrame({"c": ["__NA__", "ok", "ok"]})
    df_literal_none = pd.DataFrame({"c": ["None", "ok", "ok"]})
    df_literal_nan = pd.DataFrame({"c": ["NaN", "ok", "ok"]})
    df_empty_str = pd.DataFrame({"c": ["", "ok", "ok"]})

    fp_missing = compute_dataframe_fingerprint(df_missing)
    assert compute_dataframe_fingerprint(df_nan) == fp_missing
    for sentinel_df in (df_literal_na, df_literal_none, df_literal_nan, df_empty_str):
        assert compute_dataframe_fingerprint(sentinel_df) != fp_missing


def test_dataframe_fingerprint_handles_mixed_types_categoricals_nullables_and_datetimes() -> None:
    # Mixed-type object columns distinguish Python types (int 1 vs str "1" vs bool True vs float 1.0)
    df_int = pd.DataFrame({"v": pd.Series([1, "a"], dtype="object")})
    df_str = pd.DataFrame({"v": pd.Series(["1", "a"], dtype="object")})
    df_bool = pd.DataFrame({"v": pd.Series([True, "a"], dtype="object")})
    df_float = pd.DataFrame({"v": pd.Series([1.0, "a"], dtype="object")})

    fps = {
        compute_dataframe_fingerprint(df_int),
        compute_dataframe_fingerprint(df_str),
        compute_dataframe_fingerprint(df_bool),
        compute_dataframe_fingerprint(df_float),
    }
    assert len(fps) == 4

    # Typed categorical identities, ordering, and category order
    cat_mixed = pd.DataFrame({"c": pd.Categorical([1, "1", None])})
    cat_str_only = pd.DataFrame({"c": pd.Categorical(["1", "1", None])})
    cat_unordered = pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["a", "b"], ordered=False)})
    cat_ordered = pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True)})
    cat_rev_cats = pd.DataFrame({"c": pd.Categorical(["a", "b"], categories=["b", "a"], ordered=False)})
    assert compute_dataframe_fingerprint(cat_mixed) != compute_dataframe_fingerprint(cat_str_only)
    assert compute_dataframe_fingerprint(cat_unordered) != compute_dataframe_fingerprint(cat_ordered)
    assert compute_dataframe_fingerprint(cat_unordered) != compute_dataframe_fingerprint(cat_rev_cats)

    # Nullable integer, nullable boolean, nullable float, and tz-naive vs tz-aware datetime
    df_rich = pd.DataFrame({
        "i": pd.Series([1, pd.NA, 2**54 + 3], dtype="Int64"),
        "b": pd.Series([True, False, pd.NA], dtype="boolean"),
        "f": pd.Series([1.5, np.nan, -0.0], dtype="Float64"),
        "dt": pd.to_datetime(["2026-01-01", pd.NaT, "2026-01-03"]),
        "dt_utc": pd.to_datetime(["2026-01-01", pd.NaT, "2026-01-03"], utc=True),
    })
    fp_rich_1 = compute_dataframe_fingerprint(df_rich)
    fp_rich_2 = compute_dataframe_fingerprint(df_rich.copy(deep=True))
    assert fp_rich_1 == fp_rich_2

    # High-precision 64-bit integer difference beyond 2^53 is detected exactly
    df_rich_alt = df_rich.copy(deep=True)
    df_rich_alt.loc[2, "i"] = 2**54 + 4
    assert compute_dataframe_fingerprint(df_rich_alt) != fp_rich_1


def test_deterministic_sample_dataset_identity_and_seed_sensitivity() -> None:
    df_1, id_1 = load_sample_with_identity("Metro Housing Market", seed=42)
    df_2, id_2 = load_sample_with_identity("Metro Housing Market", seed=42)
    df_seed99, id_seed99 = load_sample_with_identity("Metro Housing Market", seed=99)

    pd.testing.assert_frame_equal(df_1, df_2, check_dtype=True, check_index_type=True)
    assert id_1.source_kind == "sample"
    assert id_1.sample_generator == "Metro Housing Market"
    assert id_1.sample_seed == 42
    assert id_1.sample_schema_version == SAMPLE_GENERATOR_SCHEMA_VERSION == 1
    assert id_1.parsed_fingerprint == id_2.parsed_fingerprint
    assert id_1.session_key == id_2.session_key

    assert id_seed99.sample_seed == 99
    assert id_seed99.parsed_fingerprint != id_1.parsed_fingerprint
    assert id_seed99.session_key != id_1.session_key

    with pytest.raises(ValidationError):
        load_sample_with_identity("Nonexistent Sample", seed=42)


def test_session_dataset_replacement_clears_incompatible_state_and_preserves_identical_reupload() -> None:
    state: dict = {}
    csv_a = b"x,y\n1,10\n1,10\n2,20\n"
    csv_b = b"x,y\n1,10\n1,10\n2,29\n"  # Same filename and exact same byte size as csv_a
    assert len(csv_a) == len(csv_b)

    df_a, id_a = load_uploaded_with_identity(csv_a, "dataset.csv")
    replaced_initial = apply_dataset_to_state(state, df_a, id_a)
    assert replaced_initial is True

    # Apply a transformation and attach a cached ML result
    rec = state["tx_session"].apply_operation("drop_duplicates", parameters={"subset": None})
    assert rec.outcome == "applied"
    state["last_ml_result"] = {"dataset_fingerprint": id_a.parsed_fingerprint, "metrics": {"R2": "0.9"}}

    # Re-uploading identical bytes (even under a different filename) must preserve session state
    df_a_again, id_a_again = load_uploaded_with_identity(csv_a, "dataset_copy.csv")
    replaced_same = apply_dataset_to_state(state, df_a_again, id_a_again)
    assert replaced_same is False
    assert len(state["tx_session"].active_records) == 1
    assert state["last_ml_result"] is not None

    # Uploading same filename & same byte size with different bytes MUST replace and invalidate state
    df_b, id_b = load_uploaded_with_identity(csv_b, "dataset.csv")
    replaced_diff = apply_dataset_to_state(state, df_b, id_b)
    assert replaced_diff is True
    assert state["dataset_identity"].parsed_fingerprint == id_b.parsed_fingerprint
    assert len(state["tx_session"].active_records) == 0
    assert state["last_ml_result"] is None
    pd.testing.assert_frame_equal(state["df_original"], df_b, check_dtype=True, check_index_type=True)

    # Sanity check raw bytes helper & in-memory builder
    assert compute_raw_bytes_fingerprint(csv_a) != compute_raw_bytes_fingerprint(csv_b)
    mem_id = build_in_memory_identity(df_b, "mem")
    assert mem_id.parsed_fingerprint == id_b.parsed_fingerprint


def test_eda_053_categorical_category_dtype_axis_metadata_and_temporal_fingerprints() -> None:
    # Exact EDA-AUD-007 reproduction: Categorical categories int64 vs uint64 MUST differ
    df_cat_i64 = pd.DataFrame({
        "x": pd.Categorical([1, 2], categories=pd.Index([1, 2], dtype="int64"))
    })
    df_cat_u64 = pd.DataFrame({
        "x": pd.Categorical([1, 2], categories=pd.Index([1, 2], dtype="uint64"))
    })
    assert compute_dataframe_fingerprint(df_cat_i64) != compute_dataframe_fingerprint(df_cat_u64)

    # Column-axis name change MUST alter fingerprint
    df_unnamed_cols = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    df_named_cols = df_unnamed_cols.copy(deep=True)
    df_named_cols.columns.name = "metrics"
    assert compute_dataframe_fingerprint(df_unnamed_cols) != compute_dataframe_fingerprint(df_named_cols)

    # MultiIndex column labels supported deterministically and distinguish names/levels
    df_mi_cols_a = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=pd.MultiIndex.from_tuples([("g1", "a"), ("g1", "b")], names=["grp", "col"]),
    )
    df_mi_cols_b = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=pd.MultiIndex.from_tuples([("g1", "a"), ("g1", "b")], names=["group", "col"]),
    )
    assert compute_dataframe_fingerprint(df_mi_cols_a) != compute_dataframe_fingerprint(df_mi_cols_b)

    # Documented signed-zero normalization: -0.0 and +0.0 produce identical float64 fingerprints
    df_neg_zero = pd.DataFrame({"z": pd.Series([-0.0, 1.0], dtype="float64")})
    df_pos_zero = pd.DataFrame({"z": pd.Series([0.0, 1.0], dtype="float64")})
    assert compute_dataframe_fingerprint(df_neg_zero) == compute_dataframe_fingerprint(df_pos_zero)

    # Datetime and timedelta representations (resolutions, timezones, native Python types, bytes, Decimal)
    df_dt_ns = pd.DataFrame({"t": pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02"])).astype("datetime64[ns]")})
    df_dt_us = pd.DataFrame({"t": pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02"])).astype("datetime64[us]")})
    df_dt_utc = pd.DataFrame({"t": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True)})
    assert len({
        compute_dataframe_fingerprint(df_dt_ns),
        compute_dataframe_fingerprint(df_dt_us),
        compute_dataframe_fingerprint(df_dt_utc),
    }) == 3

    df_td_ns = pd.DataFrame({"d": pd.to_timedelta(["1D", "2D"])})
    df_td_s = pd.DataFrame({"d": pd.to_timedelta(["1D", "2D"]).astype("timedelta64[s]")})
    assert compute_dataframe_fingerprint(df_td_ns) != compute_dataframe_fingerprint(df_td_s)

    df_extra = pd.DataFrame({
        "date_col": pd.Series([datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)], dtype="object"),
        "dec_col": pd.Series([Decimal("1.50"), Decimal("2.25")], dtype="object"),
        "bytes_col": pd.Series([b"abc", b"xyz"], dtype="object"),
        "py_td": pd.Series([datetime.timedelta(days=1), datetime.timedelta(seconds=5)], dtype="object"),
    })
    assert compute_dataframe_fingerprint(df_extra) == compute_dataframe_fingerprint(df_extra.copy(deep=True))


def test_eda_053_rejects_unsupported_and_mutable_object_cells_without_repr_fallback() -> None:
    class OpaqueObject:
        pass

    unsupported_frames = [
        pd.DataFrame({"x": [[1, 2], [3, 4]]}),
        pd.DataFrame({"x": [{"a": 1}, {"b": 2}]}),
        pd.DataFrame({"x": [{1, 2}, {3, 4}]}),
        pd.DataFrame({"x": [bytearray(b"a"), bytearray(b"b")]}),
        pd.DataFrame({"x": [OpaqueObject(), OpaqueObject()]}),
    ]
    for bad_df in unsupported_frames:
        with pytest.raises(ValidationError, match="Unsupported cell or label object type"):
            compute_dataframe_fingerprint(bad_df)
        with pytest.raises(TransformationError, match="Unsupported cell or label object type"):
            TransformationSession(bad_df)


def test_eda_051_dataset_identity_metadata_is_recursively_immutable() -> None:
    csv_bytes = b"id,value\n1,10\n2,20\n"
    _, identity = load_uploaded_with_identity(csv_bytes, "data.csv")

    with pytest.raises(TypeError):
        identity.dtypes["id"] = "hacked"  # type: ignore[index]
    with pytest.raises(TypeError):
        identity.parser_settings["encoding"] = "hacked"  # type: ignore[index]

    exported = identity.to_recipe_source_dict()
    exported["columns"].append("injected")
    exported["parser_settings"]["encoding"] = "mutated"
    exported["shape"][0] = 9999

    assert identity.columns == ("id", "value")
    assert identity.parser_settings["encoding"] == "utf-8"
    assert identity.shape == (2, 2)


def test_eda_057_clone_dataframe_owned_isolates_buffers_cow_attrs_and_complex_indexes() -> None:
    df = pd.DataFrame({
        "f64": np.array([1.5, 2.5, 3.5], dtype="float64"),
        "i64": pd.Series([10, pd.NA, 30], dtype="Int64"),
        "b": pd.Series([True, False, pd.NA], dtype="boolean"),
        "cat": pd.Categorical(["a", "b", "a"], categories=pd.Index(["a", "b"], dtype="object"), ordered=True),
        "dt": pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC"),
        "obj": pd.Series([1, "1", "ok"], dtype="object"),
    })
    df.attrs["nested"] = {"tags": ["original"]}
    fp_orig = compute_dataframe_fingerprint(df)

    # Works identically under Pandas Copy-on-Write mode AND standard mode
    with pd.option_context("mode.copy_on_write", True):
        cloned = clone_dataframe_owned(df)

    pd.testing.assert_frame_equal(
        cloned, df, check_dtype=True, check_index_type=True, check_categorical=True
    )
    assert compute_dataframe_fingerprint(cloned) == fp_orig

    # Zero shared backing NumPy memory buffers
    assert not np.shares_memory(df["f64"].to_numpy(copy=False), cloned["f64"].to_numpy(copy=False))
    assert not np.shares_memory(df["i64"].array._data, cloned["i64"].array._data)
    assert not np.shares_memory(df["i64"].array._mask, cloned["i64"].array._mask)
    assert not np.shares_memory(df["cat"].array.codes, cloned["cat"].array.codes)

    # Mutating source buffers in place and nested df.attrs MUST NOT corrupt clone
    src_f64_buf = df["f64"].to_numpy(copy=False)
    if src_f64_buf.flags.writeable:
        src_f64_buf[0] = 99999.0
    df.attrs["nested"]["tags"].append("mutated")

    assert cloned["f64"].iloc[0] == 1.5
    assert cloned.attrs["nested"]["tags"] == ["original"]
    assert compute_dataframe_fingerprint(cloned) == fp_orig

    # Duplicate row index and MultiIndex rows/columns clone cleanly without InvalidIndexError
    df_dup_idx = pd.DataFrame(
        [[1, 2], [3, 4], [5, 6]],
        index=pd.Index([10, 10, 20], name="dup_idx"),
        columns=pd.MultiIndex.from_tuples([("g", "a"), ("g", "b")], names=["grp", "col"]),
    )
    cloned_dup = clone_dataframe_owned(df_dup_idx)
    pd.testing.assert_frame_equal(cloned_dup, df_dup_idx, check_dtype=True, check_index_type=True)
    assert compute_dataframe_fingerprint(cloned_dup) == compute_dataframe_fingerprint(df_dup_idx)


def test_eda_058_explicit_fingerprint_type_contract_and_temporal_handling() -> None:
    assert "datetime64_tz_canonical" in SUPPORTED_FINGERPRINT_DTYPE_FAMILIES
    assert "complex" in UNSUPPORTED_FINGERPRINT_DTYPE_FAMILIES
    assert "opaque_or_host_local_tzinfo" in UNSUPPORTED_FINGERPRINT_DTYPE_FAMILIES

    # 1. Out-of-nanosecond-range pd.Timestamp & pd.Timedelta (year 1500 / 2500, 200,000 days)
    #    MUST hash deterministically without OverflowError / OutOfBoundsDatetime
    df_wide_ts = pd.DataFrame({
        "ts_s": pd.Series(
            [pd.Timestamp("1500-01-01").as_unit("s"), pd.Timestamp("2500-06-15").as_unit("s")],
            dtype="datetime64[s]",
        ),
        "td_s": pd.Series(
            np.array(
                [200000, -200000],
                dtype="timedelta64[D]",
            ).astype("timedelta64[s]")
        ),
    })
    validate_dataframe_fingerprint_types(df_wide_ts)
    fp_wide = compute_dataframe_fingerprint(df_wide_ts)
    assert fp_wide == compute_dataframe_fingerprint(clone_dataframe_owned(df_wide_ts))

    # 2. DST-ambiguous fold=0 vs fold=1 in ZoneInfo("America/New_York") MUST differ
    ny_tz = zoneinfo.ZoneInfo("America/New_York")
    df_fold0 = pd.DataFrame({
        "dt": pd.Series([datetime.datetime(2026, 11, 1, 1, 30, 0, tzinfo=ny_tz, fold=0)], dtype="object")
    })
    df_fold1 = pd.DataFrame({
        "dt": pd.Series([datetime.datetime(2026, 11, 1, 1, 30, 0, tzinfo=ny_tz, fold=1)], dtype="object")
    })
    assert compute_dataframe_fingerprint(df_fold0) != compute_dataframe_fingerprint(df_fold1)

    # 3. datetime.time naive vs tz-aware supported deterministically
    df_time_naive = pd.DataFrame({"t": pd.Series([datetime.time(9, 30, 0)], dtype="object")})
    df_time_utc = pd.DataFrame({
        "t": pd.Series([datetime.time(9, 30, 0, tzinfo=datetime.timezone.utc)], dtype="object")
    })
    assert compute_dataframe_fingerprint(df_time_naive) != compute_dataframe_fingerprint(df_time_utc)

    # 4. Opaque custom tzinfo MUST be rejected (no str()/memory-address fallback)
    class OpaqueTZ(datetime.tzinfo):
        def utcoffset(self, dt: datetime.datetime | None) -> datetime.timedelta:
            return datetime.timedelta(0)

        def dst(self, dt: datetime.datetime | None) -> datetime.timedelta:
            return datetime.timedelta(0)

        def tzname(self, dt: datetime.datetime | None) -> str:
            return "OPAQUE"

    df_opaque_tz = pd.DataFrame({
        "dt": pd.Series([datetime.datetime(2026, 1, 1, tzinfo=OpaqueTZ())], dtype="object")
    })
    with pytest.raises(ValidationError, match="Unsupported opaque or host-dependent timezone"):
        compute_dataframe_fingerprint(df_opaque_tz)

    # 5. Unsupported dtypes rejected consistently EVEN on 0-row or all-NA DataFrames
    unsupported_dtype_frames = [
        pd.DataFrame({"c": pd.Series([], dtype="complex128")}),
        pd.DataFrame({"c": pd.Series([complex(1, 2)], dtype="complex128")}),
        pd.DataFrame({"p": pd.Series([], dtype="period[D]")}),
        pd.DataFrame({"iv": pd.Series([], dtype=pd.IntervalDtype("int64"))}),
        pd.DataFrame({"sp": pd.Series([0, 1], dtype="Sparse[int64]")}),
    ]
    for bad_df in unsupported_dtype_frames:
        with pytest.raises(ValidationError, match="Unsupported dtype"):
            compute_dataframe_fingerprint(bad_df)

    # 6. Custom subclasses of primitive types and unpaired Unicode surrogates rejected cleanly
    class CustomInt(int):
        pass

    with pytest.raises(ValidationError, match="Unsupported cell or label object type"):
        compute_dataframe_fingerprint(pd.DataFrame({"x": pd.Series([CustomInt(1)], dtype="object")}))

    with pytest.raises(ValidationError, match="unpaired surrogate"):
        compute_dataframe_fingerprint(pd.DataFrame({"s": pd.Series(["\ud800"], dtype="object")}))


def test_eda_058_numpy_temporal_scalars_in_object_columns() -> None:
    def _obj_df(values: list[object]) -> pd.DataFrame:
        arr = np.empty(len(values), dtype=object)
        for idx, val in enumerate(values):
            arr[idx] = val
        return pd.DataFrame({"x": pd.Series(arr, dtype="object")})

    # Exact EDA-AUD-009 reproduction: np.timedelta64 in object column must not hit np.integer branch
    df_td_1d = _obj_df([np.timedelta64(1, "D")])
    df_td_2d = _obj_df([np.timedelta64(2, "D")])
    df_td_24h = _obj_df([np.timedelta64(24, "h")])
    fp_td_1d = compute_dataframe_fingerprint(df_td_1d)
    assert fp_td_1d == compute_dataframe_fingerprint(clone_dataframe_owned(df_td_1d))
    assert len({
        fp_td_1d,
        compute_dataframe_fingerprint(df_td_2d),
        compute_dataframe_fingerprint(df_td_24h),
    }) == 3

    # np.timedelta64 NaT and np.datetime64 NaT in object columns normalize to missing (NA).
    # EDA-M05: explicit "ns" units replace NumPy's deprecated generic unit; the scalars are still
    # NumPy NaT objects in object columns, so the original EDA-058 branch coverage is unchanged.
    df_td_nat = _obj_df([np.timedelta64("NaT", "ns")])
    df_dt_nat = _obj_df([np.datetime64("NaT", "ns")])
    df_none = _obj_df([None])
    fp_none = compute_dataframe_fingerprint(df_none)
    assert compute_dataframe_fingerprint(df_td_nat) == fp_none
    assert compute_dataframe_fingerprint(df_dt_nat) == fp_none
    assert fp_td_1d != fp_none

    # np.datetime64 values in object columns hash deterministically and distinguish values & units
    df_dt_d1 = _obj_df([np.datetime64("2026-01-01", "D")])
    df_dt_d2 = _obj_df([np.datetime64("2026-01-02", "D")])
    df_dt_s1 = _obj_df([np.datetime64("2026-01-01T00:00:00", "s")])
    fp_dt_d1 = compute_dataframe_fingerprint(df_dt_d1)
    assert fp_dt_d1 == compute_dataframe_fingerprint(clone_dataframe_owned(df_dt_d1))
    assert len({
        fp_dt_d1,
        compute_dataframe_fingerprint(df_dt_d2),
        compute_dataframe_fingerprint(df_dt_s1),
        fp_none,
    }) == 4

    # Unsupported object cell alongside supported NumPy temporal scalar raises ValidationError
    class UnsupportedTemporalLike:
        pass

    df_bad = _obj_df([np.timedelta64(1, "D"), UnsupportedTemporalLike()])
    with pytest.raises(ValidationError, match="Unsupported cell or label object type"):
        compute_dataframe_fingerprint(df_bad)


def test_eda_058_multiindex_full_level_definitions_and_codes_for_rows_and_columns() -> None:
    # Exact EDA-AUD-009 reproduction: identical visible tuple (1, "a"), distinct unused levels
    mi_a = pd.MultiIndex(levels=[[1, 2], ["a", "b"]], codes=[[0], [0]], names=["k", "v"])
    mi_b = pd.MultiIndex(levels=[[1, 3], ["a", "c"]], codes=[[0], [0]], names=["k", "v"])
    df_row_a = pd.DataFrame({"x": [10]}, index=mi_a)
    df_row_b = pd.DataFrame({"x": [10]}, index=mi_b)
    assert list(df_row_a.index) == list(df_row_b.index) == [(1, "a")]
    assert compute_dataframe_fingerprint(df_row_a) != compute_dataframe_fingerprint(df_row_b)

    # Reordered level definitions & codes with identical visible tuple MUST also differ
    mi_reordered = pd.MultiIndex(levels=[[2, 1], ["b", "a"]], codes=[[1], [1]], names=["k", "v"])
    df_row_reordered = pd.DataFrame({"x": [10]}, index=mi_reordered)
    assert list(df_row_reordered.index) == [(1, "a")]
    assert compute_dataframe_fingerprint(df_row_reordered) != compute_dataframe_fingerprint(df_row_a)

    # Column MultiIndex with identical visible tuple and distinct unused levels MUST differ
    df_col_a = pd.DataFrame([[10]], columns=mi_a)
    df_col_b = pd.DataFrame([[10]], columns=mi_b)
    assert list(df_col_a.columns) == list(df_col_b.columns) == [(1, "a")]
    assert compute_dataframe_fingerprint(df_col_a) != compute_dataframe_fingerprint(df_col_b)

    # Ownership-safe cloning preserves levels, codes, names, sortorder, and fingerprint cleanly
    with pd.option_context("mode.copy_on_write", True):
        cloned_row = clone_dataframe_owned(df_row_a)
        cloned_col = clone_dataframe_owned(df_col_a)
    assert compute_dataframe_fingerprint(cloned_row) == compute_dataframe_fingerprint(df_row_a)
    assert compute_dataframe_fingerprint(cloned_col) == compute_dataframe_fingerprint(df_col_a)
    assert [lvl.tolist() for lvl in cloned_row.index.levels] == [[1, 2], ["a", "b"]]
    assert [code.tolist() for code in cloned_row.index.codes] == [[0], [0]]
    assert cloned_row.index.sortorder == df_row_a.index.sortorder
    assert not np.shares_memory(df_row_a.index.codes[0], cloned_row.index.codes[0])
    assert not np.shares_memory(df_col_a.columns.codes[0], cloned_col.columns.codes[0])

    # Unsupported dtype or unsupported object in an unused MultiIndex level raises ValidationError
    mi_bad_dtype = pd.MultiIndex(
        levels=[pd.Index([complex(1, 2), complex(3, 4)], dtype="complex128"), ["a"]],
        codes=[[0], [0]],
    )
    with pytest.raises(ValidationError, match="Unsupported dtype"):
        compute_dataframe_fingerprint(pd.DataFrame({"x": [1]}, index=mi_bad_dtype))

    class OpaqueLevelObj:
        pass

    mi_bad_unused_obj = pd.MultiIndex(
        levels=[pd.Index(["used", OpaqueLevelObj()], dtype="object"), ["a"]],
        codes=[[0], [0]],
    )
    with pytest.raises(ValidationError, match="Unsupported cell or label object type"):
        compute_dataframe_fingerprint(pd.DataFrame({"x": [1]}, index=mi_bad_unused_obj))


def test_eda_061_owned_cloning_and_session_preserve_temporal_object_dtypes() -> None:
    def _build_temporal_object_df() -> pd.DataFrame:
        raw_columns: dict[str, object] = {
            "np_td": np.timedelta64(1, "D"),
            "np_dt": np.datetime64("2026-01-01", "D"),
            "np_td_nat": np.timedelta64("NaT", "s"),
            "np_dt_nat": np.datetime64("NaT", "D"),
            "pd_ts": pd.Timestamp("2026-01-01 12:30:00", tz="UTC"),
            # EDA-M05: identical value (2 days 03:00:00, unit "ns") built from an explicit-unit
            # NumPy scalar; pandas 2.3.x's keyword constructor emits a NumPy generic-unit
            # DeprecationWarning internally under NumPy >= 2.5.
            "pd_td": pd.Timedelta(np.timedelta64(51 * 3600 * 10**9, "ns")),
        }
        series_map: dict[str, pd.Series] = {}
        for col_name, scalar in raw_columns.items():
            arr = np.empty(1, dtype=object)
            arr[0] = scalar
            series_map[col_name] = pd.Series(arr, dtype="object")
        return pd.DataFrame(series_map)

    for cow_enabled in (False, True):
        with pd.option_context("mode.copy_on_write", cow_enabled):
            df = _build_temporal_object_df()
            expected_fp = compute_dataframe_fingerprint(df)
            supplied_identity = build_in_memory_identity(df, display_name="temporal_objects")
            assert supplied_identity.parsed_fingerprint == expected_fp

            cloned = clone_dataframe_owned(df)
            assert compute_dataframe_fingerprint(cloned) == expected_fp

            # Session with explicitly supplied DatasetIdentity MUST accept and preserve original/current state
            session = TransformationSession(df, identity=supplied_identity)
            assert session.original_fingerprint == expected_fp
            assert session.current_fingerprint == expected_fp

            orig_view = session.original_df
            curr_view = session.current_df
            assert compute_dataframe_fingerprint(orig_view) == expected_fp
            assert compute_dataframe_fingerprint(curr_view) == expected_fp

            for col_name in df.columns:
                orig_val = df[col_name].iloc[0]
                for target_df in (cloned, orig_view, curr_view):
                    assert target_df[col_name].dtype == np.dtype("object")
                    val = target_df[col_name].iloc[0]
                    assert type(val) is type(orig_val)
                    if isinstance(orig_val, (np.timedelta64, np.datetime64)):
                        assert np.datetime_data(val.dtype) == np.datetime_data(orig_val.dtype)
                        if bool(np.isnat(orig_val)):
                            assert bool(np.isnat(val))
                        else:
                            assert val == orig_val
                    else:
                        assert val == orig_val
                        assert np.datetime_data(val.asm8.dtype) == np.datetime_data(orig_val.asm8.dtype)
                        if isinstance(orig_val, pd.Timestamp):
                            assert val.tz == orig_val.tz
                    assert not np.shares_memory(df[col_name]._values, target_df[col_name]._values)

            # Mutating source DataFrame in place MUST NOT alter cloned or session copies under either CoW mode
            src_buf = df["np_td"]._values
            if src_buf.flags.writeable:
                src_buf[0] = "mutated_buffer"
            df.iloc[0, 0] = "mutated_cell"

            assert cloned["np_td"].iloc[0] == np.timedelta64(1, "D")
            assert session.original_df["np_td"].iloc[0] == np.timedelta64(1, "D")
            assert session.current_df["np_td"].iloc[0] == np.timedelta64(1, "D")
            assert compute_dataframe_fingerprint(cloned) == expected_fp
            assert session.original_fingerprint == expected_fp
            assert session.current_fingerprint == expected_fp



