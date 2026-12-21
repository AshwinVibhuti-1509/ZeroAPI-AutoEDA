"""Unit and adversarial regression tests for src/health_report.py & src/stats_core.py (EDA-M01-R4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_sample_dataset
from src.health_report import (
    apply_all_recommended_fixes,
    cap_outliers_iqr,
    compute_health_report,
    drop_duplicates,
    impute_missing_values,
    log1p_transform_skewed,
    remove_outliers_zscore,
    replace_infinite_with_nan,
    resolve_effective_protected_columns,
)
from src.stats_core import compute_iqr_outlier_mask, compute_numeric_summary
from src.validation import ValidationError


def test_health_report_undefined_semantics_for_constant_single_and_empty_columns() -> None:
    # EDA-009: Constant skewness is undefined (None/NaN), NOT 0.0;
    # single-observation std & skewness are undefined; all-null stats are undefined.
    df = pd.DataFrame({
        "record_id": np.arange(1, 25),
        "all_null": [np.nan] * 24,
        "single_val": [42.0] + [np.nan] * 23,
        "constant_col": [7.0] * 24,
        "with_inf": [10.0] * 20 + [np.inf, -np.inf, 12.0, np.nan],
        "mixed_col": [1, "two", 3.5, None] * 6,
        "high_card": [f"SKU-{i}" for i in range(24)],
        "flag_bool": [True, False] * 12,
    })

    report = compute_health_report(df, high_cardinality_threshold=10)
    assert report["total_infinite"] == 2
    assert "all_null" in report["all_null_columns"]
    assert "constant_col" in report["constant_columns"]
    assert "mixed_col" in report["mixed_type_columns"]
    assert "high_card" in report["high_cardinality_columns"]
    assert "record_id" in report["likely_identifier_columns"]

    summary = report["column_summary"].set_index("Column")
    assert summary.loc["with_inf", "Infinite"] == 2
    assert np.isfinite(summary.loc["with_inf", "Mean"])
    assert pd.isna(summary.loc["constant_col", "Skewness"])
    assert summary.loc["constant_col", "Std Dev"] == 0.0
    assert pd.isna(summary.loc["single_val", "Std Dev"])
    assert pd.isna(summary.loc["single_val", "Skewness"])
    assert pd.isna(summary.loc["all_null", "Mean"])
    assert pd.isna(summary.loc["all_null", "Median"])
    assert pd.isna(summary.loc["all_null", "Std Dev"])
    assert pd.isna(summary.loc["all_null", "Skewness"])
    assert summary.loc["mixed_col", "Type"] == "Mixed"
    assert summary.loc["flag_bool", "Type"] == "Boolean"


def test_degenerate_zero_iqr_is_flagged_and_does_not_collapse_rare_values() -> None:
    # EDA-008: [0]*9 + [100] has Q1=0, Q3=0, IQR=0; must NOT cap 100 down to 0
    df = pd.DataFrame({"sparse_events": [0.0] * 9 + [100.0]})
    report = compute_health_report(df)
    summary = report["column_summary"].set_index("Column")

    assert "sparse_events" in report["degenerate_iqr_columns"]
    assert bool(summary.loc["sparse_events", "Degenerate IQR"]) is True
    assert int(summary.loc["sparse_events", "IQR Outliers"]) == 0
    assert "Degenerate IQR" in summary.loc["sparse_events", "Health Status"]

    capped, count = cap_outliers_iqr(df)
    assert count == 0
    assert float(capped["sparse_events"].max()) == 100.0


def test_combined_outlier_count_is_true_set_union() -> None:
    # EDA-030: Construct a distribution where IQR flags values not flagged by Z and verify union
    vals = [0.0] * 40 + [1.0] * 40 + [-1.0] * 40 + [5.0, -5.0, 25.0]
    df = pd.DataFrame({"metric": vals})
    report = compute_health_report(df, iqr_multiplier=1.5, z_threshold=3.0)
    row = report["column_summary"].set_index("Column").loc["metric"]

    iqr_n = int(row["IQR Outliers"])
    z_n = int(row["Z-Score Outliers"])
    comb_n = int(row["Combined Outliers"])

    assert iqr_n >= 1
    assert z_n >= 1
    assert comb_n >= max(iqr_n, z_n)
    assert comb_n <= iqr_n + z_n
    assert report["total_combined_outliers"] == comb_n


def test_skewed_vs_log1p_eligibility_distinguishes_left_and_negative_skew() -> None:
    # EDA-017: Left-skewed and negative right-skewed columns are skewed, NOT log1p-eligible
    df = pd.DataFrame({
        "right_nonneg": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 50.0],
        "right_with_neg": [-5.0, -4.9, -4.8, -4.7, -4.6, -4.5, -4.4, -4.2, -4.0, 50.0],
        "left_skewed": [100.0, 99.9, 99.8, 99.7, 99.6, 99.5, 99.4, 99.2, 99.0, 0.0],
    })
    report = compute_health_report(df, skew_threshold=1.0)

    assert "right_nonneg" in report["skewed_columns"]
    assert "right_with_neg" in report["skewed_columns"]
    assert "left_skewed" in report["skewed_columns"]
    assert report["log1p_eligible_columns"] == ["right_nonneg"]
    assert report["log1p_eligible_count"] == 1

    transformed_df, transformed_cols = log1p_transform_skewed(df, skew_threshold=1.0)
    assert transformed_cols == ["right_nonneg"]
    pd.testing.assert_series_equal(transformed_df["right_with_neg"], df["right_with_neg"])
    pd.testing.assert_series_equal(transformed_df["left_skewed"], df["left_skewed"])


def test_nullable_int64_fractional_imputation_and_precision_guard() -> None:
    # EDA-011: Median of [1, 2, pd.NA] is 1.5 -> promotes cleanly to Float64 instead of TypeError
    df_frac = pd.DataFrame({"qty": pd.Series([1, 2, pd.NA], dtype="Int64")})
    cleaned, imputed = impute_missing_values(df_frac, numeric_strategy="median")
    assert imputed == 1
    assert str(cleaned["qty"].dtype) == "Float64"
    assert float(cleaned["qty"].iloc[2]) == 1.5

    # Exact integer median preserves nullable Int64
    df_int = pd.DataFrame({"qty": pd.Series([1, 3, pd.NA], dtype="Int64")})
    cleaned_int, imputed_int = impute_missing_values(df_int, numeric_strategy="median")
    assert imputed_int == 1
    assert str(cleaned_int["qty"].dtype) == "Int64"
    assert int(cleaned_int["qty"].iloc[2]) == 2

    # EDA-011 audit repro: [2^53 + 10, 2^53 + 11, pd.NA] has exact mathematical median
    # 9007199254741002.5 -> MUST raise ValidationError BEFORE any float64 rounding!
    big_base = 2**53 + 10
    df_big = pd.DataFrame({"big_id": pd.Series([big_base, big_base + 1, pd.NA], dtype="Int64")})
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_big, numeric_strategy="median")


def test_integer_exact_imputation_above_2_53_and_signed_unsigned_boundaries() -> None:
    # EDA-011: Exact integral median above 2^53 preserves Int64 with ZERO rounding error
    base = 2**53 + 10
    df_exact = pd.DataFrame({"big_exact": pd.Series([base, base + 2, pd.NA], dtype="Int64")})
    cleaned, imputed = impute_missing_values(df_exact, numeric_strategy="median")
    assert imputed == 1
    assert str(cleaned["big_exact"].dtype) == "Int64"
    assert int(cleaned["big_exact"].iloc[2]) == base + 1

    # Negative integers below -2^53 reject fractional promotion
    df_neg = pd.DataFrame({"neg_big": pd.Series([-base, -(base + 1), pd.NA], dtype="Int64")})
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_neg, numeric_strategy="median")

    # Signed int64 minimum (-2^63) MUST NOT overflow abs() when guarding fractional promotion
    df_min64 = pd.DataFrame({"min64": pd.Series([-(2**63), -(2**63) + 1, pd.NA], dtype="Int64")})
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_min64, numeric_strategy="median")

    # Unsigned UInt64 above 2^53 rejects fractional promotion cleanly
    df_u64 = pd.DataFrame({"u64": pd.Series([2**64 - 2, 2**64 - 1, pd.NA], dtype="UInt64")})
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_u64, numeric_strategy="median")

    # Float64 statistical summary rejects lossy >2^53 integer conversion explicitly
    df_summary_big = pd.DataFrame({"big_col": pd.Series([2**53, 2**53 + 1], dtype="Int64")})
    with pytest.raises(ValidationError, match="precision"):
        compute_health_report(df_summary_big)


def test_mixed_type_imputation_and_cardinality_preserve_distinct_types() -> None:
    # EDA-039: int 1, str "1", bool True, str "True", str "__NA__" must stay distinct
    df = pd.DataFrame({
        "mixed": pd.Series([1, "1", 1, True, "True", "__NA__", None], dtype="object"),
    })
    report = compute_health_report(df)
    summary = report["column_summary"].set_index("Column")
    assert summary.loc["mixed", "Type"] == "Mixed"
    assert int(summary.loc["mixed", "Unique"]) == 5

    # Default mixed_type_policy="reject" refuses silent string coercion
    with pytest.raises(ValidationError, match="mixed Python types"):
        impute_missing_values(df)

    # Explicit mixed_type_policy="preserve_mode" fills ONLY None using exact modal object (int 1)
    cleaned, imputed = impute_missing_values(df, mixed_type_policy="preserve_mode")
    assert imputed == 1
    vals = cleaned["mixed"].tolist()
    assert vals[0] == 1 and type(vals[0]) is int
    assert vals[1] == "1" and type(vals[1]) is str
    assert vals[3] is True and type(vals[3]) is bool
    assert vals[4] == "True" and type(vals[4]) is str
    assert vals[5] == "__NA__" and type(vals[5]) is str
    assert vals[6] == 1 and type(vals[6]) is int


def test_extreme_magnitude_overflow_handling_never_returns_inf() -> None:
    # EDA-040: Audit reproduction [1e308, 1e308, -1e308, -1e308]
    df = pd.DataFrame({"extreme": [1e308, 1e308, -1e308, -1e308]})
    report = compute_health_report(df)
    assert "extreme" in report["overflow_columns"]

    row = report["column_summary"].set_index("Column").loc["extreme"]
    assert bool(row["Numerical Overflow"]) is True
    assert "Numerical overflow" in row["Health Status"]
    assert row["Mean"] == 0.0
    assert row["Median"] == 0.0
    assert np.isfinite(row["Std Dev"])
    assert row["Skewness"] == 0.0

    summary = compute_numeric_summary(df["extreme"])
    assert summary.iqr_fences.iqr is None
    assert summary.iqr_fences.is_defined is False
    assert summary.iqr_fences.has_numerical_overflow is True
    assert summary.has_numerical_overflow is True

    # IQR capping skips overflowed IQR range without modifying data
    capped, cap_count = cap_outliers_iqr(df)
    assert cap_count == 0
    pd.testing.assert_series_equal(capped["extreme"], df["extreme"])

    # Std overflow case: [1.5e308, -1.5e308] -> std = sqrt(2)*1.5e308 > float64 max -> None, NOT inf
    df_std_ov = pd.DataFrame({"huge": [1.5e308, -1.5e308]})
    ov_summary = compute_numeric_summary(df_std_ov["huge"])
    assert ov_summary.std is None
    assert ov_summary.has_numerical_overflow is True


def test_designated_target_protection_enforced_unless_explicit_override() -> None:
    # EDA-002: Designated target remains protected even if user deselects it in protected_columns
    df = pd.DataFrame({
        "feat": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 500.0],
        "target": [0.0, 0.1, np.nan, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 50.0],
    })
    effective, is_prot = resolve_effective_protected_columns(
        df, user_protected_columns=[], designated_target="target", allow_target_modification=False
    )
    assert effective == ["target"]
    assert is_prot is True

    # Imputation leaves designated target untouched even with protected_columns=[]
    imp_df, _ = impute_missing_values(
        df, protected_columns=[], designated_target="target", allow_target_modification=False
    )
    assert int(imp_df["feat"].isna().sum()) == 0
    assert pd.isna(imp_df.loc[2, "target"])

    # Explicit override permits target modification when user also omits target from protected_columns
    imp_override, _ = impute_missing_values(
        df, protected_columns=[], designated_target="target", allow_target_modification=True
    )
    assert int(imp_override["target"].isna().sum()) == 0


def test_nullable_int64_duplicates_handled_safely_without_type_error() -> None:
    # EDA-003 / EDA-032: Dtype-safe duplicate audit & removal on nullable Int64 + NA + literal "__NA__"
    df = pd.DataFrame({
        "n": pd.Series([1, 1, pd.NA, pd.NA, 2], dtype="Int64"),
        "tag": ["x", "x", "__NA__", None, "y"],
    })
    report = compute_health_report(df)
    assert report["duplicate_rows"] == 1  # rows 0 & 1 are identical; rows 2 & 3 differ ("__NA__" vs None)

    deduped, removed = drop_duplicates(df)
    assert removed == 1
    assert len(deduped) == 4


def test_invalid_thresholds_raise_validation_error() -> None:
    # EDA-035: Reject <= 0, NaN, inf, bool thresholds
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    for bad in (0.0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            compute_health_report(df, iqr_multiplier=bad)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            cap_outliers_iqr(df, iqr_multiplier=bad)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            remove_outliers_zscore(df, threshold=bad)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            log1p_transform_skewed(df, skew_threshold=bad)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        impute_missing_values(df, numeric_strategy="mode")
    with pytest.raises(ValidationError):
        impute_missing_values(df, mixed_type_policy="coerce")  # type: ignore[arg-type]


def test_protected_columns_are_never_altered_by_column_transforms() -> None:
    df = load_sample_dataset("Metro Housing Market", seed=42)
    df.loc[0, "sale_price"] = np.nan
    df.loc[1, "lot_acres"] = np.inf
    protected = ["property_id", "sale_price"]

    orig_ids = df["property_id"].copy()
    orig_target = df["sale_price"].copy()

    step_inf, inf_count = replace_infinite_with_nan(df, protected_columns=protected)
    assert inf_count == 1
    pd.testing.assert_series_equal(step_inf["property_id"], orig_ids)
    pd.testing.assert_series_equal(step_inf["sale_price"], orig_target)

    step_imp, imp_count = impute_missing_values(step_inf, protected_columns=protected)
    assert imp_count > 0
    assert step_imp["sqft_living"].isna().sum() == 0
    assert pd.isna(step_imp.loc[0, "sale_price"])
    pd.testing.assert_series_equal(step_imp["property_id"], orig_ids)

    step_cap, cap_count = cap_outliers_iqr(step_imp, protected_columns=protected)
    assert cap_count > 0
    assert float(step_cap["sale_price"].max()) == float(orig_target.max())
    pd.testing.assert_series_equal(step_cap["property_id"], orig_ids)

    step_z, _ = remove_outliers_zscore(step_imp, threshold=3.0, protected_columns=protected)
    assert float(step_z["sale_price"].max()) == float(orig_target.max())

    step_log, transformed = log1p_transform_skewed(step_imp, skew_threshold=1.0, protected_columns=protected)
    assert "sale_price" not in transformed
    assert "property_id" not in transformed
    pd.testing.assert_series_equal(step_log["sale_price"], orig_target)


def test_conservative_apply_all_preserves_valid_extremes_by_default() -> None:
    df = load_sample_dataset("Metro Housing Market", seed=42)
    orig_max_lot = float(df["lot_acres"].max())
    orig_max_price = float(df["sale_price"].max())

    cleaned, summary = apply_all_recommended_fixes(
        df,
        protected_columns=["property_id", "sale_price"],
        cap_outliers=False,
    )

    assert int(cleaned.duplicated().sum()) == 0
    assert int(cleaned["sqft_living"].isna().sum()) == 0
    assert float(cleaned["lot_acres"].max()) == orig_max_lot
    assert float(cleaned["sale_price"].max()) == orig_max_price
    assert "column-value protection" in summary


def test_integer_column_iqr_capping_and_log1p_do_not_raise_dtype_error() -> None:
    df = pd.DataFrame({
        "counts": pd.Series([1, 2, 2, 3, 3, 3, 4, 4, 5, 100], dtype="int64"),
    })
    capped, count = cap_outliers_iqr(df)
    assert count == 1
    assert float(capped["counts"].max()) < 100.0

    logged, cols = log1p_transform_skewed(df, skew_threshold=1.0)
    assert cols == ["counts"]
    assert np.isclose(logged["counts"].iloc[-1], np.log1p(100))


def test_drop_duplicates_removes_exact_duplicates() -> None:
    df = load_sample_dataset("SaaS Customer Churn", seed=42)
    cleaned, removed = drop_duplicates(df)
    assert removed == 5
    assert int(cleaned.duplicated().sum()) == 0


def test_eda_011_fractional_imputation_float64_boundary_and_ordinary_fractions() -> None:
    # EDA-011 audit repro: [2^53 - 1, 2^53, pd.NA] has exact median 9007199254740991.5,
    # which silently rounds to integer 9007199254740992.0 in float64 -> MUST raise ValidationError
    df_boundary = pd.DataFrame({
        "x": pd.Series([2**53 - 1, 2**53, pd.NA], dtype="Int64"),
    })
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_boundary, numeric_strategy="median")

    # Negative float64 boundary: [-(2^53), -(2^53) + 1, pd.NA] -> exact median -2^53 + 0.5 collapses
    df_neg_boundary = pd.DataFrame({
        "x": pd.Series([-(2**53), -(2**53) + 1, pd.NA], dtype="Int64"),
    })
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_neg_boundary, numeric_strategy="median")

    # 2^52 half-integer boundary: ULP at 2^52 is 1.0, so 2^52 + 0.5 rounds to integer 2^52
    df_2_52 = pd.DataFrame({
        "x": pd.Series([2**52, 2**52 + 1, pd.NA], dtype="Int64"),
    })
    with pytest.raises(ValidationError, match="precision"):
        impute_missing_values(df_2_52, numeric_strategy="median")

    # Exact integral median at the boundary preserves Int64 with zero precision loss
    df_exact_boundary = pd.DataFrame({
        "x": pd.Series([2**53 - 2, 2**53, pd.NA], dtype="Int64"),
    })
    cleaned_exact, imputed_exact = impute_missing_values(df_exact_boundary, numeric_strategy="median")
    assert imputed_exact == 1
    assert str(cleaned_exact["x"].dtype) == "Int64"
    assert int(cleaned_exact["x"].iloc[2]) == 2**53 - 1

    # Ordinary non-dyadic fractional mean (4/3) continues to work cleanly via Float64 promotion
    df_third = pd.DataFrame({"x": pd.Series([1, 1, 2, pd.NA], dtype="Int64")})
    cleaned_third, imputed_third = impute_missing_values(df_third, numeric_strategy="mean")
    assert imputed_third == 1
    assert str(cleaned_third["x"].dtype) == "Float64"
    assert np.isclose(float(cleaned_third["x"].iloc[3]), 4.0 / 3.0, rtol=1e-12, atol=1e-12)


def test_eda_044_clustered_large_values_analytical_accuracy_and_invariance() -> None:
    # EDA-044 audit repro 1: [1e16, 1e16+2, 1e16+4] has exact analytical std=2.0 and skewness=0.0
    s_clustered = pd.Series([1e16, 1e16 + 2.0, 1e16 + 4.0], name="clustered")
    summary_c = compute_numeric_summary(s_clustered)
    assert summary_c.has_numerical_overflow is False
    assert summary_c.std is not None
    assert np.isclose(summary_c.std, 2.0, rtol=1e-12, atol=1e-12)
    assert summary_c.skewness is not None
    assert abs(summary_c.skewness) < 1e-12

    # EDA-044 audit repro 2: Int64([2^53 - 1, 2^53]) has exact analytical std = sqrt(0.5)
    s_int_pair = pd.Series([2**53 - 1, 2**53], dtype="Int64", name="pair_53")
    summary_p = compute_numeric_summary(s_int_pair)
    assert summary_p.std is not None
    assert np.isclose(summary_p.std, np.sqrt(0.5), rtol=1e-12, atol=1e-12)

    # Translation & positive-scaling invariance across summary statistics and Z-score filtering
    base = pd.Series([1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 30.0], name="v")
    shifted = base + 1e12
    scaled = base * 1e6

    sum_base = compute_numeric_summary(base)
    sum_shift = compute_numeric_summary(shifted)
    sum_scale = compute_numeric_summary(scaled)

    assert sum_base.std is not None and sum_shift.std is not None and sum_scale.std is not None
    assert np.isclose(sum_shift.std, sum_base.std, rtol=1e-10, atol=1e-10)
    assert np.isclose(sum_scale.std, sum_base.std * 1e6, rtol=1e-10, atol=1e-10)

    assert sum_base.skewness is not None and sum_shift.skewness is not None and sum_scale.skewness is not None
    assert np.isclose(sum_shift.skewness, sum_base.skewness, rtol=1e-10, atol=1e-10)
    assert np.isclose(sum_scale.skewness, sum_base.skewness, rtol=1e-10, atol=1e-10)

    assert sum_base.iqr_fences.iqr is not None and sum_shift.iqr_fences.iqr is not None
    assert sum_scale.iqr_fences.iqr is not None
    assert np.isclose(sum_shift.iqr_fences.iqr, sum_base.iqr_fences.iqr, rtol=1e-10, atol=1e-10)
    assert np.isclose(sum_scale.iqr_fences.iqr, sum_base.iqr_fences.iqr * 1e6, rtol=1e-10, atol=1e-10)

    assert sum_shift.iqr_outliers == sum_base.iqr_outliers
    assert sum_shift.z_outliers == sum_base.z_outliers
    assert sum_scale.iqr_outliers == sum_base.iqr_outliers
    assert sum_scale.z_outliers == sum_base.z_outliers

    # Z-score row filter removes the exact same outlier count under large translation
    _, removed_base = remove_outliers_zscore(pd.DataFrame({"v": base}), threshold=2.0)
    _, removed_shift = remove_outliers_zscore(pd.DataFrame({"v": shifted}), threshold=2.0)
    assert removed_shift == removed_base and removed_base >= 1


def test_eda_046_iqr_translation_invariance_detection_and_capping() -> None:
    # EDA-046 audit reproduction: a = [0, 2, 2, 6], b = a + 1e16 (ULP = 2.0 at 1e16)
    a = pd.Series([0.0, 2.0, 2.0, 6.0], name="val")
    b = a + 1e16

    sum_a = compute_numeric_summary(a)
    sum_b = compute_numeric_summary(b)

    assert sum_a.iqr_fences.iqr == 1.5
    assert sum_b.iqr_fences.iqr == 1.5
    assert sum_a.iqr_outliers == 1
    assert sum_b.iqr_outliers == 1
    assert sum_a.iqr_fences.lower == -0.75
    assert sum_a.iqr_fences.upper == 5.25
    assert sum_b.iqr_fences.lower == 1e16
    assert sum_b.iqr_fences.upper == 1e16 + 4.0

    rep_a = compute_health_report(pd.DataFrame({"val": a}))
    rep_b = compute_health_report(pd.DataFrame({"val": b}))
    assert rep_a["total_iqr_outliers"] == 1
    assert rep_b["total_iqr_outliers"] == 1

    # Exploratory IQR capping modifies 1 observation on BOTH a and b, and leaves 0 remaining outliers
    capped_a, mod_a = cap_outliers_iqr(pd.DataFrame({"val": a}))
    capped_b, mod_b = cap_outliers_iqr(pd.DataFrame({"val": b}))
    assert mod_a == 1
    assert mod_b == 1
    assert capped_a["val"].tolist() == [0.0, 2.0, 2.0, 5.25]
    assert capped_b["val"].tolist() == [1e16, 1e16 + 2.0, 1e16 + 2.0, 1e16 + 4.0]
    assert int(compute_iqr_outlier_mask(capped_b["val"].to_numpy(), sum_b.iqr_fences).sum()) == 0

    # Negative translation (a - 1e16), lower-tail mirror (-a + 1e16), and 2^52 / 2^53 shifts
    for shifted in (a - 1e16, -a + 1e16, a + float(2**52), a + float(2**53)):
        s_sum = compute_numeric_summary(shifted)
        assert s_sum.iqr_fences.iqr == 1.5
        assert s_sum.iqr_outliers == 1
        s_capped, s_mod = cap_outliers_iqr(pd.DataFrame({"val": shifted}))
        assert s_mod == 1
        assert int(compute_iqr_outlier_mask(s_capped["val"].to_numpy(), s_sum.iqr_fences).sum()) == 0
        # Verify the 3 in-fence observations were not altered
        changed = int((s_capped["val"].to_numpy() != shifted.to_numpy()).sum())
        assert changed == 1


