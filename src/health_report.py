"""
Automated Data Health Report & Protected Exploratory Cleaning Pipeline (EDA-M01-R4 / v0.2.4).

Key numerical & governance guarantees:
- EDA-002: `resolve_effective_protected_columns()` enforces automatic designated-target
  protection unless the caller explicitly enables `allow_target_modification=True`.
- EDA-011: Exact rational (`fractions.Fraction`) mean/median imputation on integer series
  BEFORE any float64 conversion; preserves exact integer dtypes for integral fills and
  checks BOTH original integer extrema (`|x| <= 2^53`) AND fractional survival in float64
  (`convert_exact_fraction_to_float64_checked`, rejecting boundary precision collapses such
  as `[2^53 - 1, 2^53, pd.NA] -> 9007199254740991.5 -> 9007199254740992.0`).
- EDA-039: Mixed-type columns never silently coerce distinct Python types (e.g. int 1 vs
  str '1') during cardinality reporting or missing-value imputation.
- EDA-040, EDA-044 & EDA-046: Shift-first centered/scaled arithmetic and exact inward-rounded
  shifted IQR fences preserve full precision and translation invariance on clustered large
  values (`[1e16, 1e16+2, 1e16+4]`, `[0, 2, 2, 6] + 1e16`, `[2^53-1, 2^53]`) while flagging
  extreme-magnitude float64 overflows (`±1e308`) with `None` instead of `inf`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.stats_core import (
    MAX_EXACT_FLOAT64_INT,
    canonical_cell_key,
    compute_iqr_fences,
    compute_iqr_outlier_mask,
    compute_numeric_summary,
    compute_row_keys,
    convert_exact_fraction_to_float64_checked,
    exact_integer_mean_and_median,
    extract_finite_float_array,
    integer_extrema_exact,
    is_boolean_series,
    is_constant_finite_array,
    is_integer_series,
    is_true_numeric_series,
    is_unsupported_numeric_series,
    shift_and_scale_centered_1d,
    to_float64_series,
    validate_positive_finite_float,
    validate_positive_int,
)
from src.validation import (
    ValidationError,
    detect_identifier_columns,
    is_mixed_type_series,
    validate_dataset_for_eda,
)

MixedTypeImputationPolicy = Literal["reject", "preserve_mode"]


def resolve_effective_protected_columns(
    df: pd.DataFrame,
    user_protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> tuple[list[str], bool]:
    """
    Resolve the effective protected column set for exploratory cleaning (EDA-002).

    When `designated_target` exists in `df`, it is ALWAYS protected unless the caller
    explicitly sets `allow_target_modification=True`. Returns:
      (effective_protected_columns_in_df_order, target_is_protected).
    """
    user_set = {col for col in (user_protected_columns or []) if col in df.columns}
    effective = set(user_set)

    target_present = designated_target is not None and designated_target in df.columns
    if target_present and not allow_target_modification:
        assert designated_target is not None
        effective.add(designated_target)

    ordered = [col for col in df.columns if col in effective]
    target_protected = bool(target_present and designated_target in effective)
    return ordered, target_protected


def _resolve_protected_set(
    df: pd.DataFrame,
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> set[str]:
    ordered, _ = resolve_effective_protected_columns(
        df=df,
        user_protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    return set(ordered)


def compute_health_report(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    skew_threshold: float = 1.0,
    high_cardinality_threshold: int = 50,
) -> dict[str, Any]:
    """Run a statistically rigorous, shift-first overflow-safe data health audit across all columns."""
    validate_dataset_for_eda(df)
    k = validate_positive_finite_float(iqr_multiplier, "iqr_multiplier")
    z_lim = validate_positive_finite_float(z_threshold, "z_threshold")
    skew_lim = validate_positive_finite_float(skew_threshold, "skew_threshold")
    high_card_lim = validate_positive_int(
        high_cardinality_threshold, "high_cardinality_threshold", minimum=1
    )

    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = max(row_count * col_count, 1)
    total_missing = int(df.isna().sum().sum())

    # Dtype-safe exact duplicate detection (EDA-003 / EDA-032)
    row_keys = compute_row_keys(df)
    duplicate_rows = row_count - len(set(row_keys))
    likely_ids = set(detect_identifier_columns(df))

    records: list[dict[str, Any]] = []
    total_infinite = 0
    total_iqr_outliers = 0
    total_zscore_outliers = 0
    total_combined_outliers = 0
    skewed_columns: list[str] = []
    log1p_eligible_columns: list[str] = []
    degenerate_iqr_columns: list[str] = []
    overflow_columns: list[str] = []
    constant_columns: list[str] = []
    all_null_columns: list[str] = []
    mixed_type_columns: list[str] = []
    high_cardinality_columns: list[str] = []

    for col in df.columns:
        series = df[col]
        if is_unsupported_numeric_series(series):
            raise ValidationError(
                f"Column '{col}' has unsupported complex numeric dtype '{series.dtype}'."
            )

        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / row_count * 100.0) if row_count > 0 else 0.0
        is_all_null = missing_count == row_count

        is_num = is_true_numeric_series(series)
        is_bool = is_boolean_series(series)
        is_mixed = is_mixed_type_series(series)

        if is_all_null:
            all_null_columns.append(col)
        if is_mixed:
            mixed_type_columns.append(col)

        mean_val: float | None = None
        median_val: float | None = None
        std_val: float | None = None
        iqr_outliers = 0
        z_outliers = 0
        combined_outliers = 0
        skew_val: float | None = None
        inf_count = 0
        is_degenerate_iqr = False
        is_log1p_eligible = False
        has_overflow = False
        numerical_note: str | None = None

        if is_num:
            summary = compute_numeric_summary(
                series,
                iqr_multiplier=k,
                z_threshold=z_lim,
                skew_threshold=skew_lim,
            )
            inf_count = summary.n_infinite
            unique_count = summary.n_unique_finite
            mean_val = summary.mean
            median_val = summary.median
            std_val = summary.std
            iqr_outliers = summary.iqr_outliers
            z_outliers = summary.z_outliers
            combined_outliers = summary.combined_outliers
            skew_val = summary.skewness
            is_degenerate_iqr = summary.iqr_fences.is_degenerate_zero_iqr
            is_log1p_eligible = summary.is_log1p_eligible
            has_overflow = summary.has_numerical_overflow
            numerical_note = summary.numerical_note

            if is_degenerate_iqr:
                degenerate_iqr_columns.append(col)
            if has_overflow:
                overflow_columns.append(col)
            if skew_val is not None and abs(skew_val) >= skew_lim:
                skewed_columns.append(col)
            if is_log1p_eligible:
                log1p_eligible_columns.append(col)
        else:
            # Type-preserving canonical cardinality count (EDA-039: int 1 != str "1")
            non_null_keys = {canonical_cell_key(v) for v in series.tolist()}
            non_null_keys.discard(("NA",))
            unique_count = len(non_null_keys)

        total_infinite += inf_count
        total_iqr_outliers += iqr_outliers
        total_zscore_outliers += z_outliers
        total_combined_outliers += combined_outliers

        is_constant = (not is_all_null) and (
            (unique_count <= 1 and inf_count == 0) if is_num else unique_count <= 1
        )
        if is_constant:
            constant_columns.append(col)

        is_high_card = (not is_num) and (not is_bool) and unique_count > high_card_lim
        if is_high_card:
            high_cardinality_columns.append(col)

        flags: list[str] = []
        if is_all_null:
            flags.append("All-null")
        elif is_constant:
            flags.append("Constant")
        if inf_count > 0:
            flags.append(f"{inf_count} ±inf")
        if has_overflow:
            flags.append("Numerical overflow")
        if is_mixed:
            flags.append("Mixed types")
        if col in likely_ids:
            flags.append("Likely ID")
        if is_high_card:
            flags.append(f"High cardinality ({unique_count})")
        if missing_count > 0 and not is_all_null:
            flags.append(f"{missing_count} missing")
        if is_degenerate_iqr:
            flags.append("Degenerate IQR (0)")
        if combined_outliers > 0:
            flags.append(f"{combined_outliers} outliers (union)")
        if skew_val is not None and abs(skew_val) >= skew_lim:
            if is_log1p_eligible:
                flags.append("Skewed (log1p eligible)")
            else:
                flags.append("Skewed (not log1p eligible)")

        col_type = (
            "Boolean"
            if is_bool
            else "Numeric"
            if is_num
            else "Mixed"
            if is_mixed
            else "Categorical"
        )

        def _safe_round(val: float | None) -> float | None:
            if val is None or not math.isfinite(val):
                return None
            return val if abs(val) >= 1e12 else round(val, 3)

        records.append({
            "Column": col,
            "Type": col_type,
            "Missing": missing_count,
            "Missing (%)": round(missing_pct, 2),
            "Infinite": inf_count,
            "Unique": unique_count,
            "Mean": _safe_round(mean_val),
            "Median": _safe_round(median_val),
            "Std Dev": _safe_round(std_val),
            "IQR Outliers": iqr_outliers,
            "Z-Score Outliers": z_outliers,
            "Combined Outliers": combined_outliers,
            "Degenerate IQR": is_degenerate_iqr,
            "Numerical Overflow": has_overflow,
            "Skewness": _safe_round(skew_val),
            "Log1p Eligible": is_log1p_eligible,
            "Health Status": "Healthy" if not flags else " · ".join(flags),
            "Numerical Note": numerical_note,
        })

    return {
        "row_count": row_count,
        "col_count": col_count,
        "total_missing": total_missing,
        "missing_pct": (total_missing / total_cells) * 100.0,
        "total_infinite": total_infinite,
        "duplicate_rows": duplicate_rows,
        "total_iqr_outliers": total_iqr_outliers,
        "total_zscore_outliers": total_zscore_outliers,
        "total_combined_outliers": total_combined_outliers,
        "skewed_columns": skewed_columns,
        "skewed_column_count": len(skewed_columns),
        "log1p_eligible_columns": log1p_eligible_columns,
        "log1p_eligible_count": len(log1p_eligible_columns),
        "degenerate_iqr_columns": degenerate_iqr_columns,
        "overflow_columns": overflow_columns,
        "likely_identifier_columns": sorted(likely_ids, key=lambda c: list(df.columns).index(c)),
        "constant_columns": constant_columns,
        "all_null_columns": all_null_columns,
        "mixed_type_columns": mixed_type_columns,
        "high_cardinality_columns": high_cardinality_columns,
        "column_summary": pd.DataFrame(records),
    }


def replace_infinite_with_nan(
    df: pd.DataFrame,
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Convert +inf and -inf to NaN on unprotected floating-point numeric columns."""
    validate_dataset_for_eda(df)
    protected = _resolve_protected_set(
        df,
        protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    cleaned = df.copy()
    replaced = 0

    for col in cleaned.columns:
        if (
            col in protected
            or not is_true_numeric_series(cleaned[col])
            or is_integer_series(cleaned[col])
        ):
            continue
        _, count = extract_finite_float_array(cleaned[col], context="infinite-value replacement")
        if count > 0:
            cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)
            replaced += count

    return cleaned, replaced


def drop_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """
    Drop exact duplicate rows using dtype-safe canonical row keys and return (cleaned_df, removed_count).
    Note: Row-level deduplication removes duplicate rows across the entire table (including protected columns).
    """
    validate_dataset_for_eda(df)
    target_df = df if subset is None else df[subset]
    keys = compute_row_keys(target_df)
    seen: set[Any] = set()
    keep_positions: list[int] = []
    for idx, key in enumerate(keys):
        if key not in seen:
            seen.add(key)
            keep_positions.append(idx)

    cleaned = df.iloc[keep_positions].reset_index(drop=True)
    return cleaned, len(df) - len(cleaned)


def impute_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
    mixed_type_policy: MixedTypeImputationPolicy = "reject",
) -> tuple[pd.DataFrame, int]:
    """
    Impute missing values on unprotected columns only (median/mean for numeric, mode for categorical).
    Skips protected target/identifier columns and all-null columns safely.

    Exact Integer & Fractional Boundary Contract (EDA-011):
    - Integer series (`Int8..64`, `UInt8..64`) compute mean/median using exact arbitrary-precision
      `fractions.Fraction` arithmetic BEFORE any floating-point conversion.
    - Exact integral results preserve the original integer dtype even when values exceed ±2^53.
    - Fractional results promote to Pandas nullable `Float64` ONLY when:
      (1) Every observed integer fits exact float64 integer precision (`|x| <= 2^53`), AND
      (2) The exact rational fill value survives float64 conversion without collapsing to an
          integer or exceeding `MAX_FRACTIONAL_IMPUTATION_ABS_ERROR` (`1e-6`), rejecting boundary
          collapses such as `[2^53 - 1, 2^53, pd.NA] -> 9007199254740991.5 -> 9007199254740992.0`.

    Mixed-Type Preservation Contract (EDA-039):
    - Under default `mixed_type_policy="reject"`, refuses silent string coercion on mixed-type
      columns (e.g., `[1, "1", None]`) with an actionable `ValidationError`.
    - Under explicit `mixed_type_policy="preserve_mode"`, computes mode using type-preserving
      canonical keys and fills ONLY missing cells while keeping all observed values and Python
      types strictly unchanged.
    """
    validate_dataset_for_eda(df)
    if numeric_strategy not in ("median", "mean"):
        raise ValidationError(
            f"Invalid numeric_strategy '{numeric_strategy}'. Must be 'median' or 'mean'."
        )
    if mixed_type_policy not in ("reject", "preserve_mode"):
        raise ValidationError(
            f"Invalid mixed_type_policy '{mixed_type_policy}'. Must be 'reject' or 'preserve_mode'."
        )

    protected = _resolve_protected_set(
        df,
        protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    cleaned = df.copy()
    imputed_cells = 0

    for col in cleaned.columns:
        if col in protected:
            continue
        series = cleaned[col]
        if is_unsupported_numeric_series(series):
            raise ValidationError(
                f"Column '{col}' has unsupported complex numeric dtype '{series.dtype}'."
            )

        missing = int(series.isna().sum())
        if missing == 0 or missing == len(cleaned):
            continue

        if is_integer_series(series):
            # Exact rational arithmetic BEFORE any float64 conversion (EDA-011)
            exact_stats = exact_integer_mean_and_median(series)
            if exact_stats is None:
                continue
            exact_mean, exact_median = exact_stats
            fill_frac = exact_mean if numeric_strategy == "mean" else exact_median

            if fill_frac.denominator == 1:
                cleaned[col] = series.fillna(int(fill_frac.numerator))
            else:
                extrema = integer_extrema_exact(series)
                assert extrema is not None
                min_v, max_v = extrema
                if abs(min_v) > MAX_EXACT_FLOAT64_INT or abs(max_v) > MAX_EXACT_FLOAT64_INT:
                    raise ValidationError(
                        f"Cannot impute fractional {numeric_strategy} "
                        f"({fill_frac.numerator}/{fill_frac.denominator}) "
                        f"into integer column '{col}' (dtype {series.dtype}) containing values "
                        f"outside exact float64 integer precision (±2^53 = ±{MAX_EXACT_FLOAT64_INT:,}). "
                        "Protect this column, cast explicitly, or use an integer-preserving strategy."
                    )
                checked_float = convert_exact_fraction_to_float64_checked(
                    fill_frac=fill_frac,
                    col_name=col,
                    strategy=numeric_strategy,
                )
                cleaned[col] = series.astype("Float64").fillna(checked_float)
        elif is_true_numeric_series(series):
            summary = compute_numeric_summary(series)
            fill_val = summary.mean if numeric_strategy == "mean" else summary.median
            if fill_val is None or not math.isfinite(fill_val):
                raise ValidationError(
                    f"Cannot compute a finite {numeric_strategy} for numeric column '{col}' "
                    "(all non-null values are infinite or overflowed float64 range)."
                )
            cleaned[col] = series.fillna(fill_val)
        elif is_mixed_type_series(series):
            if mixed_type_policy == "reject":
                raise ValidationError(
                    f"Column '{col}' contains mixed Python types with {missing} missing value(s). "
                    "Refusing silent string coercion that would merge distinct types (e.g., int 1 "
                    "and str '1'). Clean/cast this column explicitly, protect it, or opt into "
                    "mixed_type_policy='preserve_mode'."
                )
            raw_values = series.tolist()
            key_counts: Counter[tuple[Any, ...]] = Counter()
            key_to_value: dict[tuple[Any, ...], Any] = {}
            for v in raw_values:
                ck = canonical_cell_key(v)
                if ck == ("NA",):
                    continue
                key_counts[ck] += 1
                if ck not in key_to_value:
                    key_to_value[ck] = v
            if not key_counts:
                continue
            modal_key = min(key_counts.keys(), key=lambda k: (-key_counts[k], repr(k)))
            modal_val = key_to_value[modal_key]
            filled_values = [
                modal_val if canonical_cell_key(v) == ("NA",) else v for v in raw_values
            ]
            cleaned[col] = pd.Series(filled_values, index=series.index, name=col, dtype="object")
        elif isinstance(series.dtype, pd.CategoricalDtype):
            modes = series.mode(dropna=True)
            fill_val = modes.iloc[0] if len(modes) > 0 else "Unknown"
            if fill_val not in series.cat.categories:
                series = series.cat.add_categories([fill_val])
            cleaned[col] = series.fillna(fill_val)
        else:
            modes = series.mode(dropna=True)
            fill_val = modes.iloc[0] if len(modes) > 0 else "Unknown"
            cleaned[col] = series.fillna(fill_val)

        imputed_cells += missing

    return cleaned, imputed_cells


def cap_outliers_iqr(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> tuple[pd.DataFrame, int]:
    """
    Winsorize numeric outliers to centralized [Q1 - k*IQR, Q3 + k*IQR] fences on unprotected columns.
    Skips degenerate zero-IQR columns (EDA-008) and overflowed IQR ranges (EDA-040),
    and never modifies protected target/ID columns (EDA-002).
    """
    validate_dataset_for_eda(df)
    k = validate_positive_finite_float(iqr_multiplier, "iqr_multiplier")
    protected = _resolve_protected_set(
        df,
        protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    cleaned = df.copy()
    capped_count = 0

    for col in cleaned.columns:
        if col in protected or not is_true_numeric_series(cleaned[col]):
            continue
        finite, _ = extract_finite_float_array(cleaned[col], context="IQR outlier capping")
        fences = compute_iqr_fences(finite, multiplier=k)
        if not fences.is_defined or fences.lower is None or fences.upper is None:
            continue

        numeric_col = to_float64_series(cleaned[col], context="IQR outlier capping")
        arr = numeric_col.to_numpy(dtype=float, na_value=np.nan)
        finite_mask = np.isfinite(arr)
        out_mask = compute_iqr_outlier_mask(arr, fences)
        count = int(out_mask.sum())
        if count > 0:
            updated = numeric_col.copy()
            updated.loc[finite_mask] = numeric_col.loc[finite_mask].clip(
                lower=fences.lower, upper=fences.upper
            )
            cleaned[col] = updated
            capped_count += count

    return cleaned, capped_count


def remove_outliers_zscore(
    df: pd.DataFrame,
    threshold: float = 3.0,
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> tuple[pd.DataFrame, int]:
    """
    Remove rows containing any unprotected numeric value with |Z-score| > threshold.
    Uses centralized shift-first centered/scaled Z-scores (`shift_and_scale_centered_1d`)
    to prevent both catastrophic cancellation on clustered large values (EDA-044) and
    float64 overflow on extreme magnitudes (EDA-040).
    """
    validate_dataset_for_eda(df)
    z_lim = validate_positive_finite_float(threshold, "threshold")
    protected = _resolve_protected_set(
        df,
        protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    keep_mask = pd.Series(True, index=df.index)

    for col in df.columns:
        if col in protected or not is_true_numeric_series(df[col]):
            continue
        numeric_col = to_float64_series(df[col], context="Z-score outlier filtering")
        arr = numeric_col.to_numpy(dtype=float, na_value=np.nan)
        finite_mask = np.isfinite(arr)
        finite = arr[finite_mask]
        if len(finite) < 3 or is_constant_finite_array(finite):
            continue

        w, scale, _, _, _ = shift_and_scale_centered_1d(finite)
        if scale == 0.0:
            continue
        std_w = float(np.std(w, ddof=1))
        if std_w == 0.0 or not math.isfinite(std_w):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            z_abs_finite = np.abs(w / std_w)
        if not np.all(np.isfinite(z_abs_finite)):
            continue

        col_keep = np.ones(len(df), dtype=bool)
        col_keep[finite_mask] = z_abs_finite <= z_lim
        keep_mask &= pd.Series(col_keep, index=df.index)

    cleaned = df.loc[keep_mask].reset_index(drop=True)
    return cleaned, len(df) - len(cleaned)


def log1p_transform_skewed(
    df: pd.DataFrame,
    skew_threshold: float = 1.0,
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Apply np.log1p to strongly right-skewed non-negative unprotected numeric columns
    using the exact same `is_log1p_eligible` criterion reported by `compute_health_report()` (EDA-017).
    """
    validate_dataset_for_eda(df)
    skew_lim = validate_positive_finite_float(skew_threshold, "skew_threshold")
    protected = _resolve_protected_set(
        df,
        protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    cleaned = df.copy()
    transformed_cols: list[str] = []

    for col in cleaned.columns:
        if col in protected or not is_true_numeric_series(cleaned[col]):
            continue
        summary = compute_numeric_summary(cleaned[col], skew_threshold=skew_lim)
        if summary.is_log1p_eligible:
            numeric_col = to_float64_series(cleaned[col], context="log1p transformation")
            finite_mask = np.isfinite(numeric_col.to_numpy(dtype=float, na_value=np.nan))
            updated = numeric_col.copy()
            updated.loc[finite_mask] = np.log1p(numeric_col.loc[finite_mask])
            cleaned[col] = updated
            transformed_cols.append(col)

    return cleaned, transformed_cols


def apply_all_recommended_fixes(
    df: pd.DataFrame,
    protected_columns: Iterable[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
    cap_outliers: bool = False,
    mixed_type_policy: MixedTypeImputationPolicy = "reject",
) -> tuple[pd.DataFrame, str]:
    """
    Run conservative, target/ID-safe exploratory cleaning on the working table:
    1. Drop exact duplicate rows (row-level filter).
    2. Convert ±inf to NaN on unprotected floating-point columns.
    3. Impute missing values (exact median/mode) on unprotected columns.
    4. Optionally cap IQR outliers ONLY if `cap_outliers=True` (preserves valid extremes by default).
    """
    validate_dataset_for_eda(df)
    effective_protected, _ = resolve_effective_protected_columns(
        df=df,
        user_protected_columns=protected_columns,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    step1, dup_removed = drop_duplicates(df)
    step2, inf_replaced = replace_infinite_with_nan(
        step1,
        protected_columns=effective_protected,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
    )
    step3, imputed = impute_missing_values(
        step2,
        numeric_strategy="median",
        protected_columns=effective_protected,
        designated_target=designated_target,
        allow_target_modification=allow_target_modification,
        mixed_type_policy=mixed_type_policy,
    )

    parts = [
        f"removed {dup_removed} duplicate row(s)",
        f"replaced {inf_replaced} ±inf value(s)",
        f"imputed {imputed} missing cell(s)",
    ]

    final_df = step3
    if cap_outliers:
        final_df, capped = cap_outliers_iqr(
            step3,
            iqr_multiplier=1.5,
            protected_columns=effective_protected,
            designated_target=designated_target,
            allow_target_modification=allow_target_modification,
        )
        parts.append(f"capped {capped} IQR outlier(s)")

    if effective_protected:
        parts.append(f"column-value protection: {effective_protected}")

    summary = "Exploratory clean: " + ", ".join(parts)
    return final_df, summary
