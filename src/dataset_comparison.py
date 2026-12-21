"""
Dataset Comparison Laboratory — Pure Computational Engine (EDA-M03-R2 / v0.4.2-dev)
===================================================================================
Compares the immutable original dataset against the current working dataset of an
analytical session using accepted M01 statistical primitives (`src.stats_core`,
`src.health_report`, `src.validation`) and M02 identity/provenance contracts
(`src.dataset_identity`, `src.transformation_engine`).

Design guarantees:
- Pure Python + Pandas + NumPy + SciPy only (zero Streamlit, zero Plotly, zero network).
- Never mutates input DataFrames (under Copy-on-Write True or False), TransformationSession
  state, history cursor, or cached ML results (EDA-062).
- Precision-preserving exact rational mean/median deltas and direct empirical CDF
  Wasserstein integration avoiding lossy anchor shifts (EDA-063).
- Strictly increasing representable float64 histogram boundaries matching exported counts
  exactly, with explicit disclosure of precision-reduced bins and unavailable empty
  probability distributions (EDA-064).
- Canonical typed column identities carried end-to-end plus full CategoricalDtype
  category-index metadata comparison (EDA-065).
- Explicit unavailable states (`None`) rather than fabricated zeros for unsupported
  statistics and empty-denominator proportions, while preserving true finite counts (EDA-066).
- Complete provenance-bound cache identity and structural invariant verification (EDA-067).
- Conservative, constituent-evidence-based missingness attribution (EDA-068).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.dataset_identity import (
    FINGERPRINT_SCHEMA_VERSION,
    DatasetIdentity,
    compute_dataframe_fingerprint,
    unfreeze_value,
    validate_dataframe_fingerprint_types,
)
from src.stats_core import (
    NumericSummary,
    StatisticalValidationError,
    canonical_cell_key,
    check_integer_float64_precision,
    compute_numeric_summary,
    compute_row_keys,
    encode_typed_category_token,
    extract_finite_float_array,
    is_boolean_series,
    is_constant_finite_array,
    is_integer_series,
    is_true_numeric_series,
    is_unsupported_numeric_series,
    shift_and_scale_centered_1d,
    validate_positive_finite_float,
    validate_positive_int,
)
from src.transformation_engine import TransformationRecord
from src.validation import ValidationError, count_infinite_values

COMPARISON_SCHEMA_VERSION = 1
from src.version import APP_VERSION  # EDA-M05: single version source (was literal "0.5.2-dev")

_ALLOWLISTED_M02_OPERATIONS = frozenset({
    "drop_duplicates",
    "replace_infinite_with_nan",
    "impute_missing_values",
    "cap_outliers_iqr",
    "remove_outliers_zscore",
    "log1p_transform_skewed",
    "apply_recommended_fixes",
})


def _validate_bounded_float(
    value: Any,
    name: str,
    *,
    low: float,
    high: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number in [{low}, {high}], got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < low or fval > high:
        raise ValidationError(f"{name} must be a finite number in [{low}, {high}], got {value!r}.")
    return fval


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return fval if math.isfinite(fval) else None


def _safe_delta(before: float | None, after: float | None) -> float | None:
    b = _safe_float(before)
    a = _safe_float(after)
    if b is None or a is None:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        diff = a - b
    return diff if math.isfinite(diff) else None


def _safe_pct(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    val = (numerator / denominator) * 100.0
    return val if math.isfinite(val) else None


def _encode_column_id(col: Any) -> str:
    """Return an injective canonical typed string identifier for a column label (EDA-065)."""
    try:
        return encode_typed_category_token(col)
    except Exception as exc:
        raise ValidationError(f"Unsupported column label {col!r}: {exc}") from exc


def _format_column_display(col: Any) -> str:
    if isinstance(col, str):
        return col
    return f"{col!r} ({type(col).__name__})"


def _classify_column_role(series: pd.Series) -> str:
    if is_unsupported_numeric_series(series):
        return "unsupported_numeric"
    if is_boolean_series(series):
        return "boolean"
    if is_true_numeric_series(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(series.dtype):
        return "timedelta"
    if (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
    ):
        return "categorical"
    return "other"


def _count_finite_observations_independent(series: pd.Series) -> int:
    """Count actual finite observations independently of float64 precision guards (EDA-066)."""
    if is_integer_series(series):
        return int(series.notna().sum())
    n_non_na = int(series.notna().sum())
    n_inf = count_infinite_values(series)
    return max(0, n_non_na - n_inf)


def _exact_mean_and_median_deltas(
    orig_finite: np.ndarray,
    curr_finite: np.ndarray,
    *,
    orig_overflow: bool,
    curr_overflow: bool,
) -> tuple[float | None, float | None]:
    """
    Compute precision-preserving mean and median deltas using exact rational arithmetic
    over finite observations so large-offset shifts (e.g., [1e16, 1e16+2] vs [1e16, 1e16])
    do not collapse to 0.0 under float64 endpoint subtraction (EDA-063).
    """
    if len(orig_finite) == 0 or len(curr_finite) == 0:
        return None, None
    if orig_overflow or curr_overflow:
        return None, None

    # Exact median delta in O(1) rational ops over sorted arrays
    o_sorted = np.sort(orig_finite)
    c_sorted = np.sort(curr_finite)

    def _exact_median_frac(s: np.ndarray) -> Fraction:
        n = len(s)
        mid = n // 2
        if n % 2 == 1:
            return Fraction(float(s[mid]))
        return (Fraction(float(s[mid - 1])) + Fraction(float(s[mid]))) / 2

    try:
        med_diff_frac = _exact_median_frac(c_sorted) - _exact_median_frac(o_sorted)
        med_delta_raw = float(med_diff_frac)
        median_delta = med_delta_raw if math.isfinite(med_delta_raw) else None
    except OverflowError:
        median_delta = None

    # Exact mean delta via Fraction (exact for all IEEE-754 float64 values)
    try:
        o_mean_frac = sum((Fraction(float(v)) for v in o_sorted), Fraction(0)) / len(o_sorted)
        c_mean_frac = sum((Fraction(float(v)) for v in c_sorted), Fraction(0)) / len(c_sorted)
        mean_diff_raw = float(c_mean_frac - o_mean_frac)
        mean_delta = mean_diff_raw if math.isfinite(mean_diff_raw) else None
    except OverflowError:
        mean_delta = None

    return mean_delta, median_delta


@dataclass(frozen=True)
class ComparisonConfig:
    """Validated, deterministic configuration for dataset comparison and advisory warnings."""

    min_correlation_pairs: int = 5
    max_correlation_columns: int = 20
    selected_correlation_columns: tuple[Any, ...] | None = None
    histogram_bins: int = 20
    histogram_normalize: bool = True
    max_categorical_display_items: int = 15
    iqr_multiplier: float = 1.5
    z_threshold: float = 3.0
    skew_threshold: float = 1.0
    warn_row_removal_fraction: float = 0.10
    warn_std_reduction_fraction: float = 0.50
    warn_ks_distance: float = 0.20
    warn_categorical_tvd: float = 0.20
    warn_correlation_delta: float = 0.30
    warn_cardinality_loss_fraction: float = 0.50

    def __post_init__(self) -> None:
        min_corr = validate_positive_int(self.min_correlation_pairs, "min_correlation_pairs", minimum=3)
        max_corr = validate_positive_int(self.max_correlation_columns, "max_correlation_columns", minimum=2)
        if max_corr > 100:
            raise ValidationError(f"max_correlation_columns must be <= 100, got {max_corr}.")
        bins = validate_positive_int(self.histogram_bins, "histogram_bins", minimum=5)
        if bins > 100:
            raise ValidationError(f"histogram_bins must be <= 100, got {bins}.")
        max_cat = validate_positive_int(
            self.max_categorical_display_items, "max_categorical_display_items", minimum=1
        )
        if max_cat > 100:
            raise ValidationError(f"max_categorical_display_items must be <= 100, got {max_cat}.")
        if not isinstance(self.histogram_normalize, bool):
            raise ValidationError("histogram_normalize must be a boolean.")
        iqr_m = validate_positive_finite_float(self.iqr_multiplier, "iqr_multiplier")
        z_t = validate_positive_finite_float(self.z_threshold, "z_threshold")
        skew_t = validate_positive_finite_float(self.skew_threshold, "skew_threshold")

        w_row = _validate_bounded_float(self.warn_row_removal_fraction, "warn_row_removal_fraction", low=0.0, high=1.0)
        w_std = _validate_bounded_float(self.warn_std_reduction_fraction, "warn_std_reduction_fraction", low=0.0, high=1.0)
        w_ks = _validate_bounded_float(self.warn_ks_distance, "warn_ks_distance", low=0.0, high=1.0)
        w_tvd = _validate_bounded_float(self.warn_categorical_tvd, "warn_categorical_tvd", low=0.0, high=1.0)
        w_corr = _validate_bounded_float(self.warn_correlation_delta, "warn_correlation_delta", low=0.0, high=2.0)
        w_card = _validate_bounded_float(self.warn_cardinality_loss_fraction, "warn_cardinality_loss_fraction", low=0.0, high=1.0)

        sel_cols: tuple[Any, ...] | None
        if self.selected_correlation_columns is None:
            sel_cols = None
        else:
            if isinstance(self.selected_correlation_columns, (str, bytes, dict)) or not isinstance(
                self.selected_correlation_columns, (list, tuple)
            ):
                raise ValidationError(
                    "selected_correlation_columns must be a list/tuple of column labels or None."
                )
            seen_ids: set[str] = set()
            normalized_sel: list[Any] = []
            for col in self.selected_correlation_columns:
                if col is None or isinstance(col, (list, dict, set, bytearray, memoryview)):
                    raise ValidationError(
                        f"Unsupported column label in selected_correlation_columns: {col!r}."
                    )
                cid = _encode_column_id(col)
                if cid in seen_ids:
                    raise ValidationError(
                        f"Duplicate typed column label in selected_correlation_columns: {col!r}."
                    )
                seen_ids.add(cid)
                normalized_sel.append(col)
            sel_cols = tuple(normalized_sel)

        object.__setattr__(self, "min_correlation_pairs", min_corr)
        object.__setattr__(self, "max_correlation_columns", max_corr)
        object.__setattr__(self, "selected_correlation_columns", sel_cols)
        object.__setattr__(self, "histogram_bins", bins)
        object.__setattr__(self, "max_categorical_display_items", max_cat)
        object.__setattr__(self, "iqr_multiplier", iqr_m)
        object.__setattr__(self, "z_threshold", z_t)
        object.__setattr__(self, "skew_threshold", skew_t)
        object.__setattr__(self, "warn_row_removal_fraction", w_row)
        object.__setattr__(self, "warn_std_reduction_fraction", w_std)
        object.__setattr__(self, "warn_ks_distance", w_ks)
        object.__setattr__(self, "warn_categorical_tvd", w_tvd)
        object.__setattr__(self, "warn_correlation_delta", w_corr)
        object.__setattr__(self, "warn_cardinality_loss_fraction", w_card)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_correlation_pairs": self.min_correlation_pairs,
            "max_correlation_columns": self.max_correlation_columns,
            "selected_correlation_columns": (
                [_encode_column_id(c) for c in self.selected_correlation_columns]
                if self.selected_correlation_columns is not None
                else None
            ),
            "histogram_bins": self.histogram_bins,
            "histogram_normalize": self.histogram_normalize,
            "max_categorical_display_items": self.max_categorical_display_items,
            "iqr_multiplier": self.iqr_multiplier,
            "z_threshold": self.z_threshold,
            "skew_threshold": self.skew_threshold,
            "advisory_thresholds": {
                "warn_row_removal_fraction": self.warn_row_removal_fraction,
                "warn_std_reduction_fraction": self.warn_std_reduction_fraction,
                "warn_ks_distance": self.warn_ks_distance,
                "warn_categorical_tvd": self.warn_categorical_tvd,
                "warn_correlation_delta": self.warn_correlation_delta,
                "warn_cardinality_loss_fraction": self.warn_cardinality_loss_fraction,
            },
        }

    def config_fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DatasetLevelMetrics:
    original_rows: int
    current_rows: int
    row_delta: int
    row_retention_rate: float | None
    row_removed_fraction: float | None

    original_cols: int
    current_cols: int
    col_delta: int

    original_total_cells: int
    current_total_cells: int
    total_cells_delta: int

    original_missing_cells: int
    current_missing_cells: int
    missing_cells_delta: int
    original_missing_cell_pct: float | None
    current_missing_cell_pct: float | None
    missing_cell_pct_point_delta: float | None

    original_rows_with_missing: int
    current_rows_with_missing: int
    rows_with_missing_delta: int
    original_rows_with_missing_pct: float | None
    current_rows_with_missing_pct: float | None
    rows_with_missing_pct_point_delta: float | None

    original_duplicate_rows: int
    current_duplicate_rows: int
    duplicate_rows_delta: int
    original_duplicate_row_pct: float | None
    current_duplicate_row_pct: float | None
    duplicate_row_pct_point_delta: float | None

    original_infinite_values: int
    current_infinite_values: int
    infinite_values_delta: int

    original_numeric_cols: int
    current_numeric_cols: int
    original_categorical_cols: int
    current_categorical_cols: int
    original_boolean_cols: int
    current_boolean_cols: int
    original_other_or_unsupported_cols: int
    current_other_or_unsupported_cols: int


@dataclass(frozen=True)
class SchemaColumnDiff:
    column_id: str
    column_display: str
    column_type: str
    column_key: tuple[Any, ...]
    status: str  # "shared", "added", "removed"
    original_position: int | None
    current_position: int | None
    reordered: bool
    original_dtype: str | None
    current_dtype: str | None
    dtype_changed: bool
    original_role: str | None
    current_role: str | None
    role_changed: bool
    categorical_metadata_changed: bool
    categorical_metadata_note: str | None


@dataclass(frozen=True)
class SchemaComparison:
    shared_columns: tuple[str, ...]
    shared_column_ids: tuple[str, ...]
    added_columns: tuple[str, ...]
    added_column_ids: tuple[str, ...]
    removed_columns: tuple[str, ...]
    removed_column_ids: tuple[str, ...]
    reordered_columns: tuple[str, ...]
    dtype_changed_columns: tuple[str, ...]
    role_changed_columns: tuple[str, ...]
    categorical_metadata_changed_columns: tuple[str, ...]
    column_diffs: tuple[SchemaColumnDiff, ...]


@dataclass(frozen=True)
class MissingnessColumnComparison:
    column_id: str
    column_display: str
    status: str  # "shared", "added", "removed"
    original_missing: int | None
    current_missing: int | None
    original_missing_pct: float | None
    current_missing_pct: float | None
    missing_count_delta: int | None
    missing_pct_point_delta: float | None
    original_row_denominator: int | None
    current_row_denominator: int | None
    attribution: str
    attribution_note: str


@dataclass(frozen=True)
class HistogramComparison:
    status: str  # "available", "unavailable"
    unavailable_reason: str | None
    is_constant: bool
    normalized: bool
    requested_bin_count: int
    effective_bin_count: int
    bin_reduction_note: str | None
    bin_edges: tuple[float, ...]
    original_counts: tuple[int, ...]
    current_counts: tuple[int, ...]
    original_proportions: tuple[float, ...] | None
    current_proportions: tuple[float, ...] | None
    original_finite_count: int
    current_finite_count: int

@dataclass(frozen=True)
class HistogramPlotSpec:
    """Pure plotting-coordinate contract preserving every effective histogram bin (EDA-069)."""

    coordinate_mode: str  # "numeric_centers" or "ordinal_intervals"
    x_values: tuple[float | int, ...]
    interval_labels: tuple[str, ...]
    original_values: tuple[float | int, ...] | None
    current_values: tuple[float | int, ...] | None
    y_axis_label: str
    axis_disclosure: str | None


def _format_distinct_bin_boundaries(edges: tuple[float, ...]) -> tuple[str, ...]:
    """Format bin boundaries without rounding away distinctions between adjacent representable floats."""
    compact = tuple(f"{e:.6g}" for e in edges)
    if len(set(compact)) == len(edges):
        return compact
    return tuple(repr(float(e)) for e in edges)


def build_histogram_plot_spec(histogram: HistogramComparison) -> HistogramPlotSpec:
    """
    Build a deterministic plotting specification from a valid HistogramComparison (EDA-069).
    Detects non-finite or colliding float64 bin midpoints (e.g., near 1e16) and switches to
    unique ordinal bin coordinates with exact interval labels and explicit axis disclosure.
    """
    if histogram.status != "available" or histogram.effective_bin_count < 1 or len(histogram.bin_edges) < 2:
        raise ValidationError("Cannot build plot spec from an unavailable or empty HistogramComparison.")

    edges = histogram.bin_edges
    n_bins = histogram.effective_bin_count
    formatted_edges = _format_distinct_bin_boundaries(edges)
    interval_labels = tuple(
        f"[{formatted_edges[i]}, {formatted_edges[i + 1]}{']' if i == n_bins - 1 else ')'}"
        for i in range(n_bins)
    )

    centers: list[float] = []
    centers_valid = True
    for i in range(n_bins):
        with np.errstate(over="ignore", invalid="ignore"):
            c = edges[i] + (edges[i + 1] - edges[i]) / 2.0
        if not math.isfinite(c):
            centers_valid = False
            break
        centers.append(float(c))

    if centers_valid:
        if len(set(centers)) != n_bins:
            centers_valid = False
        elif any(centers[i] >= centers[i + 1] for i in range(n_bins - 1)):
            centers_valid = False

    if centers_valid:
        coord_mode = "numeric_centers"
        x_vals: tuple[float | int, ...] = tuple(centers)
        disclosure = None
    else:
        coord_mode = "ordinal_intervals"
        x_vals = tuple(range(n_bins))
        disclosure = (
            "Interval frequency plot (ordinal bin spacing): native float64 bin midpoints collided "
            "or were non-finite at this magnitude; x-axis displays exact bin intervals rather than "
            "continuous numeric spacing."
        )

    if histogram.normalized:
        orig_vals: tuple[float | int, ...] | None = histogram.original_proportions
        curr_vals: tuple[float | int, ...] | None = histogram.current_proportions
        y_label = "Proportion"
    else:
        orig_vals = histogram.original_counts
        curr_vals = histogram.current_counts
        y_label = "Count"

    return HistogramPlotSpec(
        coordinate_mode=coord_mode,
        x_values=x_vals,
        interval_labels=interval_labels,
        original_values=orig_vals,
        current_values=curr_vals,
        y_axis_label=y_label,
        axis_disclosure=disclosure,
    )



@dataclass(frozen=True)
class NumericColumnComparison:
    column_id: str
    column_display: str
    status: str  # "comparable", "unavailable"
    unavailable_reason: str | None
    original_finite_count: int
    current_finite_count: int
    original_missing_count: int
    current_missing_count: int
    original_infinite_count: int
    current_infinite_count: int

    original_mean: float | None
    current_mean: float | None
    mean_delta: float | None

    original_median: float | None
    current_median: float | None
    median_delta: float | None

    original_std: float | None
    current_std: float | None
    std_delta: float | None
    std_reduction_fraction: float | None

    original_min: float | None
    current_min: float | None
    min_delta: float | None

    original_max: float | None
    current_max: float | None
    max_delta: float | None

    original_iqr: float | None
    current_iqr: float | None
    iqr_delta: float | None

    original_skewness: float | None
    current_skewness: float | None
    skewness_delta: float | None

    original_iqr_outliers: int | None
    current_iqr_outliers: int | None
    original_z_outliers: int | None
    current_z_outliers: int | None
    original_combined_outliers: int | None
    current_combined_outliers: int | None

    original_degenerate_zero_iqr: bool
    current_degenerate_zero_iqr: bool
    original_numerical_overflow: bool
    current_numerical_overflow: bool
    notes: tuple[str, ...]

    ks_distance: float | None
    ks_status: str  # "available", "unavailable"
    ks_unavailable_reason: str | None

    wasserstein_distance: float | None
    wasserstein_status: str  # "available", "unavailable"
    wasserstein_unavailable_reason: str | None
    wasserstein_unit_note: str

    histogram: HistogramComparison


@dataclass(frozen=True)
class CategoryFrequencyDelta:
    category_token: str
    category_display: str
    original_count: int
    current_count: int
    original_share: float | None
    current_share: float | None
    share_delta: float | None


@dataclass(frozen=True)
class CategoricalColumnComparison:
    column_id: str
    column_display: str
    analytical_role: str
    original_nonmissing_count: int
    current_nonmissing_count: int
    original_missing_count: int
    current_missing_count: int
    original_distinct_count: int
    current_distinct_count: int
    distinct_count_delta: int
    cardinality_loss_fraction: float | None
    categories_introduced_count: int
    categories_removed_count: int
    original_top_share: float | None
    current_top_share: float | None
    top_share_delta: float | None
    tvd: float | None
    tvd_status: str  # "available", "unavailable"
    tvd_unavailable_reason: str | None
    denominator_policy: str
    top_category_changes: tuple[CategoryFrequencyDelta, ...]
    omitted_category_count: int


@dataclass(frozen=True)
class CorrelationPairComparison:
    col_a_id: str
    col_b_id: str
    col_a: str
    col_b: str
    method: str  # "pearson", "spearman"
    original_r: float | None
    current_r: float | None
    signed_delta: float | None
    abs_delta: float | None
    original_valid_pairs: int
    current_valid_pairs: int
    status: str  # "comparable", "original_unavailable", "current_unavailable", "both_unavailable"
    unavailable_reason: str | None


@dataclass(frozen=True)
class CorrelationComparison:
    analyzed_column_ids: tuple[str, ...]
    analyzed_columns: tuple[str, ...]
    excluded_columns: tuple[tuple[str, str], ...]  # (column_display_or_id, reason)
    truncated_columns: tuple[str, ...]
    truncation_note: str | None
    min_valid_pairs: int
    pearson_pairs: tuple[CorrelationPairComparison, ...]
    spearman_pairs: tuple[CorrelationPairComparison, ...]


@dataclass(frozen=True)
class TransformationStepAttribution:
    step_index: int
    operation_id: str
    operation_type: str
    input_rows: int
    output_rows: int
    removed_rows: int
    distinct_changed_retained_cells: int
    total_modification_events: int
    dtype_only_changed_columns: tuple[str, ...]
    affected_columns: tuple[str, ...]
    effective_protected_columns: tuple[str, ...]
    designated_target: str | None
    allow_target_modification: bool
    protection_scope: str
    warnings: tuple[str, ...]
    summary: str
    fitted_parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransformationImpactSummary:
    provenance_status: str  # "verified", "unavailable", "contradictory"
    provenance_note: str
    active_step_count: int
    total_removed_rows: int | None
    cumulative_modification_events: int | None
    sum_per_step_distinct_cells: int | None
    workflow_unique_changed_cells: int | None
    workflow_unique_cells_note: str
    target_override_steps: tuple[int, ...]
    steps: tuple[TransformationStepAttribution, ...]


@dataclass(frozen=True)
class AdvisoryWarning:
    code: str
    level: str  # "info", "warning", "high"
    column: str | None
    metric_name: str
    observed_value: float | int | str | None
    threshold: float | int | str | None
    message: str
    attribution: str | None = None
    column_id: str | None = None


@dataclass(frozen=True)
class DatasetComparisonResult:
    comparison_schema_version: int
    app_version: str
    status: str  # "ok", "unsupported"
    unsupported_reason: str | None
    dataset_name: str
    fingerprint_schema_version: int
    original_fingerprint: str | None
    current_fingerprint: str | None
    datasets_identical: bool
    original_shape: tuple[int, int]
    current_shape: tuple[int, int]
    config: ComparisonConfig
    dataset_metrics: DatasetLevelMetrics | None
    schema_comparison: SchemaComparison | None
    missingness_comparison: tuple[MissingnessColumnComparison, ...]
    numeric_comparisons: tuple[NumericColumnComparison, ...]
    categorical_comparisons: tuple[CategoricalColumnComparison, ...]
    correlation_comparison: CorrelationComparison | None
    transformation_impact: TransformationImpactSummary
    advisory_warnings: tuple[AdvisoryWarning, ...]
    limitations: tuple[str, ...]


def _normalize_record_for_cache(rec: TransformationRecord) -> dict[str, Any]:
    """Extract all provenance fields relevant to comparison/attribution/warnings (excluding timestamps, EDA-067)."""
    return {
        "operation_id": rec.operation_id,
        "operation_schema_version": rec.operation_schema_version,
        "operation_type": rec.operation_type,
        "parameters": unfreeze_value(rec.parameters),
        "selected_columns": [_encode_column_id(c) for c in rec.selected_columns],
        "affected_columns": [_encode_column_id(c) for c in rec.affected_columns],
        "effective_protected_columns": [_encode_column_id(c) for c in rec.effective_protected_columns],
        "designated_target": (
            _encode_column_id(rec.designated_target) if rec.designated_target is not None else None
        ),
        "allow_target_modification": bool(rec.allow_target_modification),
        "protection_scope": rec.protection_scope,
        "input_fingerprint": rec.input_fingerprint,
        "output_fingerprint": rec.output_fingerprint,
        "input_rows": rec.input_rows,
        "output_rows": rec.output_rows,
        "input_cols": rec.input_cols,
        "output_cols": rec.output_cols,
        "changed_cells": rec.changed_cells,
        "total_modification_events": rec.total_modification_events,
        "removed_rows": rec.removed_rows,
        "dtype_only_changed_columns": [_encode_column_id(c) for c in rec.dtype_only_changed_columns],
        "warnings": list(rec.warnings),
        "outcome": rec.outcome,
        "summary": rec.summary,
        "fitted_parameters": unfreeze_value(rec.fitted_parameters),
    }


def build_comparison_cache_key(
    original_fingerprint: str,
    current_fingerprint: str,
    config: ComparisonConfig,
    active_records: Sequence[TransformationRecord] | None = None,
    *,
    dataset_name: str | None = None,
    identity: DatasetIdentity | None = None,
) -> str:
    """
    Deterministic cache key binding comparison results to dataset states, normalized config,
    display/source identity, and all authoritative provenance fields (excluding incidental timestamps, EDA-067).
    """
    rec_chain = (
        None
        if active_records is None
        else [_normalize_record_for_cache(r) for r in active_records]
    )
    identity_meta = (
        {
            "display_name": identity.display_name,
            "source_kind": identity.source_kind,
            "parsed_fingerprint": identity.parsed_fingerprint,
            "raw_source_fingerprint": identity.raw_source_fingerprint,
        }
        if identity is not None
        else None
    )
    payload = json.dumps(
        {
            "comparison_schema_version": COMPARISON_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "original_fingerprint": original_fingerprint,
            "current_fingerprint": current_fingerprint,
            "dataset_name": dataset_name,
            "identity": identity_meta,
            "config_fingerprint": config.config_fingerprint(),
            "active_records": rec_chain,
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_provenance(
    original_fp: str,
    current_fp: str,
    original_shape: tuple[int, int],
    current_shape: tuple[int, int],
    identity: DatasetIdentity | None,
    active_records: Sequence[TransformationRecord] | None,
) -> tuple[str, str]:
    """
    Verify endpoint fingerprints, shape continuity, and structural count invariants (EDA-067).
    Explicitly distinguishes verified fingerprint/shape consistency from cryptographic authorship.
    """
    if identity is not None and identity.parsed_fingerprint != original_fp:
        return (
            "contradictory",
            "Supplied DatasetIdentity parsed_fingerprint does not match the original DataFrame fingerprint.",
        )

    if active_records is None:
        return (
            "unavailable",
            "Active transformation records were not supplied; transformation attribution is unavailable.",
        )

    if len(active_records) == 0:
        if original_fp == current_fp and original_shape == current_shape:
            return (
                "verified",
                "Verified endpoint fingerprint and shape match with 0 active transformation steps.",
            )
        return (
            "contradictory",
            "0 active transformation records were supplied, but original and current dataset fingerprints differ.",
        )

    first = active_records[0]
    last = active_records[-1]
    if first.input_fingerprint != original_fp:
        return (
            "contradictory",
            "First active transformation record input_fingerprint does not match the original dataset fingerprint.",
        )
    if last.output_fingerprint != current_fp:
        return (
            "contradictory",
            "Final active transformation record output_fingerprint does not match the current dataset fingerprint.",
        )
    if (first.input_rows, first.input_cols) != original_shape:
        return (
            "contradictory",
            f"First active record input shape ({first.input_rows}, {first.input_cols}) "
            f"contradicts original DataFrame shape {original_shape}.",
        )
    if (last.output_rows, last.output_cols) != current_shape:
        return (
            "contradictory",
            f"Final active record output shape ({last.output_rows}, {last.output_cols}) "
            f"contradicts current DataFrame shape {current_shape}.",
        )

    for idx, rec in enumerate(active_records):
        step_num = idx + 1
        if rec.operation_type not in _ALLOWLISTED_M02_OPERATIONS:
            return (
                "contradictory",
                f"Step {step_num} references non-allowlisted operation_type '{rec.operation_type}'.",
            )
        if (
            rec.input_rows < 0
            or rec.output_rows < 0
            or rec.input_cols < 0
            or rec.output_cols < 0
            or rec.removed_rows < 0
            or rec.changed_cells < 0
            or rec.total_modification_events < 0
        ):
            return (
                "contradictory",
                f"Step {step_num} contains negative row, column, or cell modification counts.",
            )
        if rec.removed_rows != rec.input_rows - rec.output_rows:
            return (
                "contradictory",
                f"Step {step_num} removed_rows ({rec.removed_rows}) contradicts "
                f"input_rows - output_rows ({rec.input_rows - rec.output_rows}).",
            )
        max_retained_cells = rec.output_rows * rec.output_cols
        if rec.changed_cells > max_retained_cells:
            return (
                "contradictory",
                f"Step {step_num} changed_cells ({rec.changed_cells}) exceeds "
                f"total retained cells ({max_retained_cells}).",
            )
        if rec.total_modification_events < rec.changed_cells:
            return (
                "contradictory",
                f"Step {step_num} total_modification_events ({rec.total_modification_events}) "
                f"is smaller than distinct changed_cells ({rec.changed_cells}).",
            )
        if idx + 1 < len(active_records):
            nxt = active_records[idx + 1]
            if rec.output_fingerprint != nxt.input_fingerprint:
                return (
                    "contradictory",
                    f"Broken fingerprint provenance chain between step {step_num} and step {step_num + 1}.",
                )
            if (rec.output_rows, rec.output_cols) != (nxt.input_rows, nxt.input_cols):
                return (
                    "contradictory",
                    f"Shape continuity mismatch between step {step_num} output ({rec.output_rows}, {rec.output_cols}) "
                    f"and step {step_num + 1} input ({nxt.input_rows}, {nxt.input_cols}).",
                )

    return (
        "verified",
        f"Verified contiguous SHA-256 fingerprint chain and shape/count invariants across "
        f"{len(active_records)} active step(s); step metadata relies on trusted TransformationSession "
        f"records and is not cryptographically signed by an author.",
    )


def _count_exact_duplicates(df: pd.DataFrame) -> int:
    if len(df) == 0 or len(df.columns) == 0:
        return 0
    row_keys = compute_row_keys(df)
    seen: set[tuple[tuple[Any, ...], ...]] = set()
    dups = 0
    for rk in row_keys:
        if rk in seen:
            dups += 1
        else:
            seen.add(rk)
    return dups


def _count_dataset_infinite(df: pd.DataFrame) -> int:
    total = 0
    for col in df.columns:
        series = df[col]
        if is_true_numeric_series(series):
            total += count_infinite_values(series)
    return total


def _compute_dataset_level_metrics(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
) -> DatasetLevelMetrics:
    orig_rows, orig_cols = df_orig.shape
    curr_rows, curr_cols = df_curr.shape
    orig_cells = orig_rows * orig_cols
    curr_cells = curr_rows * curr_cols

    orig_missing = int(df_orig.isna().sum().sum()) if orig_cells > 0 else 0
    curr_missing = int(df_curr.isna().sum().sum()) if curr_cells > 0 else 0
    orig_missing_pct = _safe_pct(orig_missing, orig_cells)
    curr_missing_pct = _safe_pct(curr_missing, curr_cells)

    orig_rows_missing = int(df_orig.isna().any(axis=1).sum()) if orig_cells > 0 else 0
    curr_rows_missing = int(df_curr.isna().any(axis=1).sum()) if curr_cells > 0 else 0
    orig_rows_missing_pct = _safe_pct(orig_rows_missing, orig_rows)
    curr_rows_missing_pct = _safe_pct(curr_rows_missing, curr_rows)

    orig_dups = _count_exact_duplicates(df_orig)
    curr_dups = _count_exact_duplicates(df_curr)
    orig_dup_pct = _safe_pct(orig_dups, orig_rows)
    curr_dup_pct = _safe_pct(curr_dups, curr_rows)

    orig_inf = _count_dataset_infinite(df_orig)
    curr_inf = _count_dataset_infinite(df_curr)

    def _role_counts(df: pd.DataFrame) -> tuple[int, int, int, int]:
        n_num = n_cat = n_bool = n_other = 0
        for col in df.columns:
            role = _classify_column_role(df[col])
            if role == "numeric":
                n_num += 1
            elif role == "categorical":
                n_cat += 1
            elif role == "boolean":
                n_bool += 1
            else:
                n_other += 1
        return n_num, n_cat, n_bool, n_other

    o_num, o_cat, o_bool, o_other = _role_counts(df_orig)
    c_num, c_cat, c_bool, c_other = _role_counts(df_curr)

    row_retention = (curr_rows / orig_rows) if orig_rows > 0 else None
    row_removed_frac = (
        max(0.0, (orig_rows - curr_rows) / orig_rows) if orig_rows > 0 else None
    )

    return DatasetLevelMetrics(
        original_rows=orig_rows,
        current_rows=curr_rows,
        row_delta=curr_rows - orig_rows,
        row_retention_rate=row_retention,
        row_removed_fraction=row_removed_frac,
        original_cols=orig_cols,
        current_cols=curr_cols,
        col_delta=curr_cols - orig_cols,
        original_total_cells=orig_cells,
        current_total_cells=curr_cells,
        total_cells_delta=curr_cells - orig_cells,
        original_missing_cells=orig_missing,
        current_missing_cells=curr_missing,
        missing_cells_delta=curr_missing - orig_missing,
        original_missing_cell_pct=orig_missing_pct,
        current_missing_cell_pct=curr_missing_pct,
        missing_cell_pct_point_delta=_safe_delta(orig_missing_pct, curr_missing_pct),
        original_rows_with_missing=orig_rows_missing,
        current_rows_with_missing=curr_rows_missing,
        rows_with_missing_delta=curr_rows_missing - orig_rows_missing,
        original_rows_with_missing_pct=orig_rows_missing_pct,
        current_rows_with_missing_pct=curr_rows_missing_pct,
        rows_with_missing_pct_point_delta=_safe_delta(orig_rows_missing_pct, curr_rows_missing_pct),
        original_duplicate_rows=orig_dups,
        current_duplicate_rows=curr_dups,
        duplicate_rows_delta=curr_dups - orig_dups,
        original_duplicate_row_pct=orig_dup_pct,
        current_duplicate_row_pct=curr_dup_pct,
        duplicate_row_pct_point_delta=_safe_delta(orig_dup_pct, curr_dup_pct),
        original_infinite_values=orig_inf,
        current_infinite_values=curr_inf,
        infinite_values_delta=curr_inf - orig_inf,
        original_numeric_cols=o_num,
        current_numeric_cols=c_num,
        original_categorical_cols=o_cat,
        current_categorical_cols=c_cat,
        original_boolean_cols=o_bool,
        current_boolean_cols=c_bool,
        original_other_or_unsupported_cols=o_other,
        current_other_or_unsupported_cols=c_other,
    )


def _compare_categorical_dtype_metadata(
    orig_dtype: Any,
    curr_dtype: Any,
) -> tuple[bool, str | None]:
    """Compare full CategoricalDtype metadata including ordered flag, category index dtype/name, and values (EDA-065)."""
    orig_is_cat = isinstance(orig_dtype, pd.CategoricalDtype)
    curr_is_cat = isinstance(curr_dtype, pd.CategoricalDtype)
    if not orig_is_cat and not curr_is_cat:
        return False, None
    if orig_is_cat != curr_is_cat:
        return True, f"CategoricalDtype status changed ({orig_dtype} -> {curr_dtype})."
    notes: list[str] = []
    if orig_dtype.ordered != curr_dtype.ordered:
        notes.append(f"ordered changed ({orig_dtype.ordered} -> {curr_dtype.ordered})")
    o_cat_idx = orig_dtype.categories
    c_cat_idx = curr_dtype.categories
    if str(o_cat_idx.dtype) != str(c_cat_idx.dtype):
        notes.append(f"category index dtype changed ({o_cat_idx.dtype} -> {c_cat_idx.dtype})")
    if type(o_cat_idx).__name__ != type(c_cat_idx).__name__:
        notes.append(
            f"category index type changed ({type(o_cat_idx).__name__} -> {type(c_cat_idx).__name__})"
        )
    if o_cat_idx.name != c_cat_idx.name:
        notes.append(f"category index name changed ({o_cat_idx.name!r} -> {c_cat_idx.name!r})")
    orig_cats = [canonical_cell_key(v) for v in o_cat_idx.tolist()]
    curr_cats = [canonical_cell_key(v) for v in c_cat_idx.tolist()]
    if orig_cats != curr_cats:
        if set(orig_cats) == set(curr_cats):
            notes.append("category order changed")
        else:
            added = len(set(curr_cats) - set(orig_cats))
            removed = len(set(orig_cats) - set(curr_cats))
            notes.append(f"categories changed (+{added} / -{removed})")
    if notes:
        return True, "; ".join(notes)
    return False, None


def _compute_schema_comparison(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
) -> SchemaComparison:
    orig_map: dict[tuple[Any, ...], tuple[int, Any]] = {
        canonical_cell_key(col): (idx, col) for idx, col in enumerate(df_orig.columns)
    }
    curr_map: dict[tuple[Any, ...], tuple[int, Any]] = {
        canonical_cell_key(col): (idx, col) for idx, col in enumerate(df_curr.columns)
    }

    shared_keys_in_orig_order = [k for k in orig_map if k in curr_map]
    shared_keys_in_curr_order = [k for k in curr_map if k in orig_map]
    orig_rel_rank = {k: i for i, k in enumerate(shared_keys_in_orig_order)}
    curr_rel_rank = {k: i for i, k in enumerate(shared_keys_in_curr_order)}

    shared_cols: list[str] = []
    shared_ids: list[str] = []
    added_cols: list[str] = []
    added_ids: list[str] = []
    removed_cols: list[str] = []
    removed_ids: list[str] = []
    reordered_cols: list[str] = []
    dtype_changed_cols: list[str] = []
    role_changed_cols: list[str] = []
    cat_meta_changed_cols: list[str] = []
    diffs: list[SchemaColumnDiff] = []

    for k, (o_pos, o_col) in orig_map.items():
        cid = _encode_column_id(o_col)
        disp = _format_column_display(o_col)
        o_series = df_orig[o_col]
        o_dtype = str(o_series.dtype)
        o_role = _classify_column_role(o_series)
        if k in curr_map:
            c_pos, c_col = curr_map[k]
            c_series = df_curr[c_col]
            c_dtype = str(c_series.dtype)
            c_role = _classify_column_role(c_series)
            cat_changed, cat_note = _compare_categorical_dtype_metadata(o_series.dtype, c_series.dtype)
            dtype_changed = (o_dtype != c_dtype) or cat_changed
            role_changed = o_role != c_role
            reordered = (orig_rel_rank[k] != curr_rel_rank[k]) or (o_pos != c_pos)

            shared_cols.append(disp)
            shared_ids.append(cid)
            if reordered:
                reordered_cols.append(disp)
            if dtype_changed:
                dtype_changed_cols.append(disp)
            if role_changed:
                role_changed_cols.append(disp)
            if cat_changed:
                cat_meta_changed_cols.append(disp)

            diffs.append(
                SchemaColumnDiff(
                    column_id=cid,
                    column_display=disp,
                    column_type=type(o_col).__name__,
                    column_key=k,
                    status="shared",
                    original_position=o_pos,
                    current_position=c_pos,
                    reordered=reordered,
                    original_dtype=o_dtype,
                    current_dtype=c_dtype,
                    dtype_changed=dtype_changed,
                    original_role=o_role,
                    current_role=c_role,
                    role_changed=role_changed,
                    categorical_metadata_changed=cat_changed,
                    categorical_metadata_note=cat_note,
                )
            )
        else:
            removed_cols.append(disp)
            removed_ids.append(cid)
            diffs.append(
                SchemaColumnDiff(
                    column_id=cid,
                    column_display=disp,
                    column_type=type(o_col).__name__,
                    column_key=k,
                    status="removed",
                    original_position=o_pos,
                    current_position=None,
                    reordered=False,
                    original_dtype=o_dtype,
                    current_dtype=None,
                    dtype_changed=False,
                    original_role=o_role,
                    current_role=None,
                    role_changed=False,
                    categorical_metadata_changed=False,
                    categorical_metadata_note=None,
                )
            )

    for k, (c_pos, c_col) in curr_map.items():
        if k not in orig_map:
            cid = _encode_column_id(c_col)
            disp = _format_column_display(c_col)
            c_series = df_curr[c_col]
            added_cols.append(disp)
            added_ids.append(cid)
            diffs.append(
                SchemaColumnDiff(
                    column_id=cid,
                    column_display=disp,
                    column_type=type(c_col).__name__,
                    column_key=k,
                    status="added",
                    original_position=None,
                    current_position=c_pos,
                    reordered=False,
                    original_dtype=None,
                    current_dtype=str(c_series.dtype),
                    dtype_changed=False,
                    original_role=None,
                    current_role=_classify_column_role(c_series),
                    role_changed=False,
                    categorical_metadata_changed=False,
                    categorical_metadata_note=None,
                )
            )

    return SchemaComparison(
        shared_columns=tuple(shared_cols),
        shared_column_ids=tuple(shared_ids),
        added_columns=tuple(added_cols),
        added_column_ids=tuple(added_ids),
        removed_columns=tuple(removed_cols),
        removed_column_ids=tuple(removed_ids),
        reordered_columns=tuple(reordered_cols),
        dtype_changed_columns=tuple(dtype_changed_cols),
        role_changed_columns=tuple(role_changed_cols),
        categorical_metadata_changed_columns=tuple(cat_meta_changed_cols),
        column_diffs=tuple(diffs),
    )


def _find_ambiguous_string_column_labels(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
) -> frozenset[str]:
    """Return string representations shared by >= 2 distinct typed column labels (EDA-070)."""
    str_to_keys: dict[str, set[tuple[Any, ...]]] = {}
    for col in list(df_orig.columns) + list(df_curr.columns):
        s = str(col)
        str_to_keys.setdefault(s, set()).add(canonical_cell_key(col))
    return frozenset(s for s, keys in str_to_keys.items() if len(keys) > 1)


def _extract_proven_imputation_fills(
    col_label: Any,
    active_records: Sequence[TransformationRecord],
    ambiguous_str_labels: frozenset[str],
) -> tuple[int, bool, bool, bool, bool]:
    """
    Inspect verified records and composite constituent_steps (EDA-068 / EDA-070).
    Returns: (proven_imputed_cells, row_removal_occurred, inf_to_nan_affected_col, other_op_affected_col, metadata_ambiguous).
    When distinct typed columns share the same str() representation, legacy string-keyed M02
    fitted metadata cannot disambiguate which column received fills and is flagged ambiguous.
    """
    col_key = canonical_cell_key(col_label)
    col_str = str(col_label)
    is_ambiguous_str = col_str in ambiguous_str_labels
    proven_imputed = 0
    row_removal_occurred = False
    inf_to_nan_affected = False
    other_affected = False
    metadata_ambiguous = False

    def _inspect_fitted_fills(fitted: Any) -> tuple[int, bool]:
        if not isinstance(fitted, dict):
            return 0, False
        pcf = fitted.get("per_column_fills")
        if not isinstance(pcf, dict):
            return 0, False
        filled = 0
        ambig = False
        for k, meta in pcf.items():
            if is_ambiguous_str:
                if str(k) == col_str:
                    ambig = True
                continue
            if canonical_cell_key(k) == col_key or (isinstance(k, str) and k == col_str):
                if isinstance(meta, dict) and isinstance(meta.get("filled_cells"), int):
                    filled += int(meta["filled_cells"])
        return filled, ambig

    def _matches_affected(affected_seq: Any) -> tuple[bool, bool]:
        matched = False
        ambig = False
        for c in affected_seq:
            if is_ambiguous_str and str(c) == col_str:
                ambig = True
            elif canonical_cell_key(c) == col_key:
                matched = True
        return matched, ambig

    for rec in active_records:
        fitted = unfreeze_value(rec.fitted_parameters)
        if rec.removed_rows > 0:
            row_removal_occurred = True

        if rec.operation_type == "apply_recommended_fixes" and isinstance(fitted, dict):
            c_steps = fitted.get("constituent_steps")
            if isinstance(c_steps, list):
                for cs in c_steps:
                    if not isinstance(cs, dict) or cs.get("outcome") == "no_op":
                        continue
                    op = cs.get("operation_type")
                    cs_match, cs_ambig = _matches_affected(cs.get("affected_columns", ()))
                    if cs_ambig:
                        metadata_ambiguous = True
                    if cs.get("removed_rows", 0) > 0:
                        row_removal_occurred = True
                    if op == "impute_missing_values":
                        f_cnt, f_ambig = _inspect_fitted_fills(cs.get("fitted_parameters"))
                        proven_imputed += f_cnt
                        if f_ambig:
                            metadata_ambiguous = True
                    elif op == "replace_infinite_with_nan" and cs_match:
                        inf_to_nan_affected = True
                    elif cs_match:
                        other_affected = True
                continue

        rec_match, rec_ambig = _matches_affected(rec.affected_columns)
        if rec_ambig:
            metadata_ambiguous = True
        if rec.operation_type == "impute_missing_values":
            f_cnt, f_ambig = _inspect_fitted_fills(fitted)
            proven_imputed += f_cnt
            if f_ambig:
                metadata_ambiguous = True
        elif rec.operation_type == "replace_infinite_with_nan" and rec_match:
            inf_to_nan_affected = True
        elif rec_match:
            other_affected = True

    return proven_imputed, row_removal_occurred, inf_to_nan_affected, other_affected, metadata_ambiguous


def _attribute_missingness_change(
    col_label: Any,
    orig_missing: int,
    curr_missing: int,
    provenance_status: str,
    active_records: Sequence[TransformationRecord] | None,
    ambiguous_str_labels: frozenset[str],
) -> tuple[str, str]:
    """Conservative, constituent-evidence-based missingness attribution (EDA-068 / EDA-070)."""
    if orig_missing == curr_missing:
        return "no_change", "Missing-value count is unchanged between original and current states."
    if provenance_status != "verified" or active_records is None:
        return (
            "attribution_unavailable",
            "Verified transformation provenance is unavailable; endpoint counts alone cannot distinguish row removal from imputation.",
        )

    proven_imputed, row_removal_occurred, inf_affected, other_affected, metadata_ambiguous = (
        _extract_proven_imputation_fills(col_label, active_records, ambiguous_str_labels)
    )
    if metadata_ambiguous:
        return (
            "uncertain_ambiguous_column_metadata",
            f"Per-column attribution is uncertain because distinct typed columns share the string label "
            f"{str(col_label)!r}; string-keyed transformation metadata cannot disambiguate which column "
            "received recorded imputation fills or column edits.",
        )

    if curr_missing > orig_missing:
        if inf_affected:
            return (
                "infinite_to_nan_increase",
                "Missing count increased after ±inf-to-NaN replacement affected this column.",
            )
        return (
            "increase_from_transformations",
            "Missing count increased during the active transformation sequence.",
        )

    net_reduction = orig_missing - curr_missing

    if inf_affected:
        return (
            "uncertain_multi_step",
            "Both ±inf-to-NaN replacement and missingness-reducing operations occurred; exact per-step attribution cannot be isolated from endpoints alone.",
        )

    if proven_imputed > 0 and proven_imputed == net_reduction:
        if row_removal_occurred:
            return (
                "imputation",
                f"Imputation filled {proven_imputed:,} missing cell(s) in this column, matching the entire net "
                "missingness reduction; concurrent row-removal step(s) did not reduce missing count in this column.",
            )
        return (
            "imputation",
            f"Imputation filled {proven_imputed:,} missing cell(s) in this column with no row removal.",
        )

    if proven_imputed == 0 and row_removal_occurred:
        return (
            "row_removal",
            "No imputation modified this column; fewer missing observations reflect row-removal operation(s) rather than imputation.",
        )

    if proven_imputed > 0 and row_removal_occurred and proven_imputed < net_reduction:
        return (
            "mixed_imputation_and_row_removal",
            f"Imputation filled {proven_imputed:,} cell(s) in this column while row-removal step(s) "
            f"accounted for the remaining {net_reduction - proven_imputed:,} fewer missing observation(s).",
        )

    if other_affected or proven_imputed > 0 or row_removal_occurred:
        return (
            "uncertain_multi_step",
            "Multiple transformation effects were observed; exact per-step missingness attribution cannot be proven from endpoint counts alone.",
        )

    return (
        "unattributed_change",
        "Missing count changed, but no specific imputation or row-removal evidence directly accounted for it.",
    )


def _compute_missingness_comparison(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
    schema: SchemaComparison,
    provenance_status: str,
    active_records: Sequence[TransformationRecord] | None,
    ambiguous_str_labels: frozenset[str],
) -> tuple[MissingnessColumnComparison, ...]:
    orig_rows = len(df_orig)
    curr_rows = len(df_curr)
    results: list[MissingnessColumnComparison] = []

    orig_by_key = {canonical_cell_key(c): c for c in df_orig.columns}
    curr_by_key = {canonical_cell_key(c): c for c in df_curr.columns}

    for diff in schema.column_diffs:
        if diff.status == "shared":
            o_col = orig_by_key[diff.column_key]
            c_col = curr_by_key[diff.column_key]
            o_miss = int(df_orig[o_col].isna().sum())
            c_miss = int(df_curr[c_col].isna().sum())
            o_pct = _safe_pct(o_miss, orig_rows)
            c_pct = _safe_pct(c_miss, curr_rows)
            attr, note = _attribute_missingness_change(
                o_col, o_miss, c_miss, provenance_status, active_records, ambiguous_str_labels
            )
            results.append(
                MissingnessColumnComparison(
                    column_id=diff.column_id,
                    column_display=diff.column_display,
                    status="shared",
                    original_missing=o_miss,
                    current_missing=c_miss,
                    original_missing_pct=o_pct,
                    current_missing_pct=c_pct,
                    missing_count_delta=c_miss - o_miss,
                    missing_pct_point_delta=_safe_delta(o_pct, c_pct),
                    original_row_denominator=orig_rows,
                    current_row_denominator=curr_rows,
                    attribution=attr,
                    attribution_note=note,
                )
            )
        elif diff.status == "removed":
            o_col = orig_by_key[diff.column_key]
            o_miss = int(df_orig[o_col].isna().sum())
            results.append(
                MissingnessColumnComparison(
                    column_id=diff.column_id,
                    column_display=diff.column_display,
                    status="removed",
                    original_missing=o_miss,
                    current_missing=None,
                    original_missing_pct=_safe_pct(o_miss, orig_rows),
                    current_missing_pct=None,
                    missing_count_delta=None,
                    missing_pct_point_delta=None,
                    original_row_denominator=orig_rows,
                    current_row_denominator=None,
                    attribution="column_removed",
                    attribution_note="Column was removed in the current dataset; comparison is unavailable.",
                )
            )
        else:
            c_col = curr_by_key[diff.column_key]
            c_miss = int(df_curr[c_col].isna().sum())
            results.append(
                MissingnessColumnComparison(
                    column_id=diff.column_id,
                    column_display=diff.column_display,
                    status="added",
                    original_missing=None,
                    current_missing=c_miss,
                    original_missing_pct=None,
                    current_missing_pct=_safe_pct(c_miss, curr_rows),
                    missing_count_delta=None,
                    missing_pct_point_delta=None,
                    original_row_denominator=None,
                    current_row_denominator=curr_rows,
                    attribution="column_added",
                    attribution_note="Column was added in the current dataset; original baseline is unavailable.",
                )
            )

    return tuple(results)


def _compute_comparable_histogram(
    orig_finite: np.ndarray,
    curr_finite: np.ndarray,
    *,
    n_bins: int,
    normalize: bool,
) -> HistogramComparison:
    """
    Construct strictly increasing representable float64 bin boundaries in original coordinates
    and compute counts directly against those exact exported boundaries (EDA-064).
    """
    n_orig = int(len(orig_finite))
    n_curr = int(len(curr_finite))
    if n_orig == 0 and n_curr == 0:
        return HistogramComparison(
            status="unavailable",
            unavailable_reason="Both original and current distributions have zero finite observations.",
            is_constant=False,
            normalized=normalize,
            requested_bin_count=n_bins,
            effective_bin_count=0,
            bin_reduction_note=None,
            bin_edges=(),
            original_counts=(),
            current_counts=(),
            original_proportions=None,
            current_proportions=None,
            original_finite_count=0,
            current_finite_count=0,
        )

    combined = np.concatenate([orig_finite, curr_finite])
    lo = float(np.min(combined))
    hi = float(np.max(combined))
    with np.errstate(over="ignore", invalid="ignore"):
        span = hi - lo
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(span)):
        return HistogramComparison(
            status="unavailable",
            unavailable_reason="Combined finite value span overflows float64; shared histogram bins unavailable.",
            is_constant=False,
            normalized=normalize,
            requested_bin_count=n_bins,
            effective_bin_count=0,
            bin_reduction_note=None,
            bin_edges=(),
            original_counts=(),
            current_counts=(),
            original_proportions=None,
            current_proportions=None,
            original_finite_count=n_orig,
            current_finite_count=n_curr,
        )

    if span == 0.0:
        # Constant combined distribution: single representable bin
        step = max(0.5, abs(lo) * 1e-12)
        left = lo - step
        right = hi + step
        if not (math.isfinite(left) and math.isfinite(right) and left < right):
            left = float(np.nextafter(lo, -np.inf))
            right = float(np.nextafter(hi, np.inf))
        if not (math.isfinite(left) and math.isfinite(right) and left < right):
            return HistogramComparison(
                status="unavailable",
                unavailable_reason="Constant value lies at float64 boundary; representable bin edges unavailable.",
                is_constant=True,
                normalized=normalize,
                requested_bin_count=n_bins,
                effective_bin_count=0,
                bin_reduction_note=None,
                bin_edges=(),
                original_counts=(),
                current_counts=(),
                original_proportions=None,
                current_proportions=None,
                original_finite_count=n_orig,
                current_finite_count=n_curr,
            )
        o_counts = (n_orig,)
        c_counts = (n_curr,)
        o_props = (1.0,) if n_orig > 0 else None
        c_props = (1.0,) if n_curr > 0 else None
        return HistogramComparison(
            status="available",
            unavailable_reason=None,
            is_constant=True,
            normalized=normalize,
            requested_bin_count=n_bins,
            effective_bin_count=1,
            bin_reduction_note=f"Constant combined distribution represented as 1 shared bin (requested {n_bins}).",
            bin_edges=(left, right),
            original_counts=o_counts,
            current_counts=c_counts,
            original_proportions=o_props,
            current_proportions=c_props,
            original_finite_count=n_orig,
            current_finite_count=n_curr,
        )

    # Construct candidate boundaries in original float64 space and deduplicate to strictly increasing representable edges
    shifted_edges = np.linspace(0.0, span, n_bins + 1, dtype=float)
    raw_edges = lo + shifted_edges
    raw_edges[0] = lo
    raw_edges[-1] = hi
    if not np.all(np.isfinite(raw_edges)):
        return HistogramComparison(
            status="unavailable",
            unavailable_reason="Could not construct finite representable shared bin edges.",
            is_constant=False,
            normalized=normalize,
            requested_bin_count=n_bins,
            effective_bin_count=0,
            bin_reduction_note=None,
            bin_edges=(),
            original_counts=(),
            current_counts=(),
            original_proportions=None,
            current_proportions=None,
            original_finite_count=n_orig,
            current_finite_count=n_curr,
        )

    unique_edges = np.unique(raw_edges)
    if len(unique_edges) < 2 or not np.all(np.diff(unique_edges) > 0):
        return HistogramComparison(
            status="unavailable",
            unavailable_reason="Insufficient distinct representable float64 bin edges for histogram.",
            is_constant=False,
            normalized=normalize,
            requested_bin_count=n_bins,
            effective_bin_count=0,
            bin_reduction_note=None,
            bin_edges=(),
            original_counts=(),
            current_counts=(),
            original_proportions=None,
            current_proportions=None,
            original_finite_count=n_orig,
            current_finite_count=n_curr,
        )

    effective_bins = int(len(unique_edges) - 1)
    reduction_note = (
        f"Requested {n_bins} bins collapsed to {effective_bins} strictly increasing representable "
        "float64 bins due to finite precision at this magnitude."
        if effective_bins < n_bins
        else None
    )

    # Compute counts directly on original coordinates against the EXACT exported unique_edges
    o_hist = (
        np.histogram(orig_finite, bins=unique_edges)[0]
        if n_orig > 0
        else np.zeros(effective_bins, dtype=int)
    )
    c_hist = (
        np.histogram(curr_finite, bins=unique_edges)[0]
        if n_curr > 0
        else np.zeros(effective_bins, dtype=int)
    )

    o_counts = tuple(int(x) for x in o_hist)
    c_counts = tuple(int(x) for x in c_hist)
    o_props = tuple(float(x / n_orig) for x in o_counts) if n_orig > 0 else None
    c_props = tuple(float(x / n_curr) for x in c_counts) if n_curr > 0 else None

    return HistogramComparison(
        status="available",
        unavailable_reason=None,
        is_constant=False,
        normalized=normalize,
        requested_bin_count=n_bins,
        effective_bin_count=effective_bins,
        bin_reduction_note=reduction_note,
        bin_edges=tuple(float(e) for e in unique_edges),
        original_counts=o_counts,
        current_counts=c_counts,
        original_proportions=o_props,
        current_proportions=c_props,
        original_finite_count=n_orig,
        current_finite_count=n_curr,
    )


def _compute_direct_wasserstein_1d(
    orig_sorted: np.ndarray,
    curr_sorted: np.ndarray,
) -> tuple[float | None, str, str | None]:
    """
    Direct empirical CDF integration over adjacent sorted support points (EDA-063).
    Avoids subtracting a distant common minimum, preserving precision on mixed-magnitude
    distributions such as [-1e16, 0.0] vs [-1e16, 1.0] as well as [1e16, 1e16+2, 1e16+4].
    """
    support = np.unique(np.concatenate([orig_sorted, curr_sorted]))
    if len(support) <= 1:
        return 0.0, "available", None

    n_orig = len(orig_sorted)
    n_curr = len(curr_sorted)
    left_pts = support[:-1]
    right_pts = support[1:]

    with np.errstate(over="ignore", invalid="ignore"):
        widths = right_pts - left_pts

    cdf_orig = np.searchsorted(orig_sorted, left_pts, side="right") / float(n_orig)
    cdf_curr = np.searchsorted(curr_sorted, left_pts, side="right") / float(n_curr)
    cdf_diffs = np.abs(cdf_orig - cdf_curr)

    terms: list[float] = []
    for diff_val, width_val in zip(cdf_diffs.tolist(), widths.tolist()):
        if diff_val == 0.0:
            continue
        if not math.isfinite(width_val):
            return (
                None,
                "unavailable",
                "Adjacent support interval overflows float64 where empirical CDFs differ; Wasserstein distance unavailable.",
            )
        term = diff_val * width_val
        if not math.isfinite(term):
            return (
                None,
                "unavailable",
                "Empirical CDF integral term overflows float64; Wasserstein distance unavailable.",
            )
        terms.append(term)

    try:
        total = math.fsum(terms)
    except OverflowError:
        return None, "unavailable", "Wasserstein sum overflowed float64."

    if not math.isfinite(total):
        return None, "unavailable", "Wasserstein distance overflowed to non-finite value."
    return max(0.0, float(total)), "available", None


def _compute_ks_and_wasserstein(
    orig_finite: np.ndarray,
    curr_finite: np.ndarray,
    *,
    orig_overflow: bool,
    curr_overflow: bool,
) -> tuple[float | None, str, str | None, float | None, str, str | None]:
    if len(orig_finite) == 0 or len(curr_finite) == 0:
        reason = "Empty finite sample in original and/or current distribution."
        return None, "unavailable", reason, None, "unavailable", reason

    if orig_overflow or curr_overflow:
        reason = "Numerical overflow flagged in original and/or current distribution."
        return None, "unavailable", reason, None, "unavailable", reason

    orig_sorted = np.sort(orig_finite)
    curr_sorted = np.sort(curr_finite)
    if len(orig_sorted) == len(curr_sorted) and np.array_equal(orig_sorted, curr_sorted):
        return 0.0, "available", None, 0.0, "available", None

    # KS distance (order-based; strictly descriptive D statistic, p-value intentionally omitted)
    ks_val: float | None = None
    ks_status = "unavailable"
    ks_reason: str | None = None
    try:
        ks_res = stats.ks_2samp(
            orig_sorted,
            curr_sorted,
            method="exact" if max(len(orig_sorted), len(curr_sorted)) <= 10000 else "asymp",
        )
        d_stat = float(ks_res.statistic)
        if math.isfinite(d_stat):
            ks_val = max(0.0, min(1.0, d_stat))
            ks_status = "available"
        else:
            ks_reason = "KS statistic was non-finite."
    except Exception as exc:
        ks_reason = f"KS distance unavailable: {exc}"

    w_val, w_status, w_reason = _compute_direct_wasserstein_1d(orig_sorted, curr_sorted)
    return ks_val, ks_status, ks_reason, w_val, w_status, w_reason


def _compute_numeric_comparisons(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
    schema: SchemaComparison,
    config: ComparisonConfig,
) -> tuple[NumericColumnComparison, ...]:
    orig_by_key = {canonical_cell_key(c): c for c in df_orig.columns}
    curr_by_key = {canonical_cell_key(c): c for c in df_curr.columns}
    results: list[NumericColumnComparison] = []

    unit_note = "Expressed in the original feature's units; do not aggregate across incompatible features."

    for diff in schema.column_diffs:
        if diff.status != "shared":
            continue
        if diff.original_role != "numeric" or diff.current_role != "numeric":
            continue

        o_series = df_orig[orig_by_key[diff.column_key]]
        c_series = df_curr[curr_by_key[diff.column_key]]

        try:
            o_sum: NumericSummary = compute_numeric_summary(
                o_series,
                iqr_multiplier=config.iqr_multiplier,
                z_threshold=config.z_threshold,
                skew_threshold=config.skew_threshold,
            )
            c_sum: NumericSummary = compute_numeric_summary(
                c_series,
                iqr_multiplier=config.iqr_multiplier,
                z_threshold=config.z_threshold,
                skew_threshold=config.skew_threshold,
            )
            o_finite, _ = extract_finite_float_array(o_series, context="numeric comparison (original)")
            c_finite, _ = extract_finite_float_array(c_series, context="numeric comparison (current)")
        except (StatisticalValidationError, ValidationError) as exc:
            # EDA-066: Preserve true finite observation counts independently of float64 precision guards
            o_true_finite = _count_finite_observations_independent(o_series)
            c_true_finite = _count_finite_observations_independent(c_series)
            empty_hist = HistogramComparison(
                status="unavailable",
                unavailable_reason=str(exc),
                is_constant=False,
                normalized=config.histogram_normalize,
                requested_bin_count=config.histogram_bins,
                effective_bin_count=0,
                bin_reduction_note=None,
                bin_edges=(),
                original_counts=(),
                current_counts=(),
                original_proportions=None,
                current_proportions=None,
                original_finite_count=o_true_finite,
                current_finite_count=c_true_finite,
            )
            results.append(
                NumericColumnComparison(
                    column_id=diff.column_id,
                    column_display=diff.column_display,
                    status="unavailable",
                    unavailable_reason=str(exc),
                    original_finite_count=o_true_finite,
                    current_finite_count=c_true_finite,
                    original_missing_count=int(o_series.isna().sum()),
                    current_missing_count=int(c_series.isna().sum()),
                    original_infinite_count=count_infinite_values(o_series),
                    current_infinite_count=count_infinite_values(c_series),
                    original_mean=None,
                    current_mean=None,
                    mean_delta=None,
                    original_median=None,
                    current_median=None,
                    median_delta=None,
                    original_std=None,
                    current_std=None,
                    std_delta=None,
                    std_reduction_fraction=None,
                    original_min=None,
                    current_min=None,
                    min_delta=None,
                    original_max=None,
                    current_max=None,
                    max_delta=None,
                    original_iqr=None,
                    current_iqr=None,
                    iqr_delta=None,
                    original_skewness=None,
                    current_skewness=None,
                    skewness_delta=None,
                    original_iqr_outliers=None,
                    current_iqr_outliers=None,
                    original_z_outliers=None,
                    current_z_outliers=None,
                    original_combined_outliers=None,
                    current_combined_outliers=None,
                    original_degenerate_zero_iqr=False,
                    current_degenerate_zero_iqr=False,
                    original_numerical_overflow=False,
                    current_numerical_overflow=False,
                    notes=(str(exc),),
                    ks_distance=None,
                    ks_status="unavailable",
                    ks_unavailable_reason=str(exc),
                    wasserstein_distance=None,
                    wasserstein_status="unavailable",
                    wasserstein_unavailable_reason=str(exc),
                    wasserstein_unit_note=unit_note,
                    histogram=empty_hist,
                )
            )
            continue

        o_iqr = _safe_float(o_sum.iqr_fences.iqr) if o_sum.iqr_fences.is_defined else None
        c_iqr = _safe_float(c_sum.iqr_fences.iqr) if c_sum.iqr_fences.is_defined else None

        o_std = _safe_float(o_sum.std)
        c_std = _safe_float(c_sum.std)
        std_red: float | None = None
        if o_std is not None and c_std is not None and o_std > 0.0:
            raw_red = (o_std - c_std) / o_std
            if math.isfinite(raw_red):
                std_red = raw_red

        # EDA-063: Precision-preserving exact rational mean & median deltas
        exact_mean_delta, exact_median_delta = _exact_mean_and_median_deltas(
            o_finite,
            c_finite,
            orig_overflow=o_sum.has_numerical_overflow,
            curr_overflow=c_sum.has_numerical_overflow,
        )

        notes: list[str] = []
        for tag, s in (("Original", o_sum), ("Current", c_sum)):
            if s.numerical_note:
                notes.append(f"{tag}: {s.numerical_note}")
            if s.skewness_note:
                notes.append(f"{tag} skewness: {s.skewness_note}")
            if s.iqr_fences.is_degenerate_zero_iqr:
                notes.append(f"{tag}: degenerate zero-IQR distribution (Q1 == Q3).")

        ks_val, ks_status, ks_reason, w_val, w_status, w_reason = _compute_ks_and_wasserstein(
            o_finite,
            c_finite,
            orig_overflow=o_sum.has_numerical_overflow,
            curr_overflow=c_sum.has_numerical_overflow,
        )

        hist = _compute_comparable_histogram(
            o_finite,
            c_finite,
            n_bins=config.histogram_bins,
            normalize=config.histogram_normalize,
        )
        if hist.bin_reduction_note:
            notes.append(hist.bin_reduction_note)

        results.append(
            NumericColumnComparison(
                column_id=diff.column_id,
                column_display=diff.column_display,
                status="comparable",
                unavailable_reason=None,
                original_finite_count=o_sum.n_finite,
                current_finite_count=c_sum.n_finite,
                original_missing_count=o_sum.n_missing,
                current_missing_count=c_sum.n_missing,
                original_infinite_count=o_sum.n_infinite,
                current_infinite_count=c_sum.n_infinite,
                original_mean=_safe_float(o_sum.mean),
                current_mean=_safe_float(c_sum.mean),
                mean_delta=exact_mean_delta,
                original_median=_safe_float(o_sum.median),
                current_median=_safe_float(c_sum.median),
                median_delta=exact_median_delta,
                original_std=o_std,
                current_std=c_std,
                std_delta=_safe_delta(o_std, c_std),
                std_reduction_fraction=std_red,
                original_min=_safe_float(o_sum.min_val),
                current_min=_safe_float(c_sum.min_val),
                min_delta=_safe_delta(o_sum.min_val, c_sum.min_val),
                original_max=_safe_float(o_sum.max_val),
                current_max=_safe_float(c_sum.max_val),
                max_delta=_safe_delta(o_sum.max_val, c_sum.max_val),
                original_iqr=o_iqr,
                current_iqr=c_iqr,
                iqr_delta=_safe_delta(o_iqr, c_iqr),
                original_skewness=_safe_float(o_sum.skewness),
                current_skewness=_safe_float(c_sum.skewness),
                skewness_delta=_safe_delta(o_sum.skewness, c_sum.skewness),
                original_iqr_outliers=o_sum.iqr_outliers,
                current_iqr_outliers=c_sum.iqr_outliers,
                original_z_outliers=o_sum.z_outliers,
                current_z_outliers=c_sum.z_outliers,
                original_combined_outliers=o_sum.combined_outliers,
                current_combined_outliers=c_sum.combined_outliers,
                original_degenerate_zero_iqr=o_sum.iqr_fences.is_degenerate_zero_iqr,
                current_degenerate_zero_iqr=c_sum.iqr_fences.is_degenerate_zero_iqr,
                original_numerical_overflow=o_sum.has_numerical_overflow,
                current_numerical_overflow=c_sum.has_numerical_overflow,
                notes=tuple(notes),
                ks_distance=ks_val,
                ks_status=ks_status,
                ks_unavailable_reason=ks_reason,
                wasserstein_distance=w_val,
                wasserstein_status=w_status,
                wasserstein_unavailable_reason=w_reason,
                wasserstein_unit_note=unit_note,
                histogram=hist,
            )
        )

    return tuple(results)


def _count_typed_categories(series: pd.Series) -> tuple[dict[str, int], dict[str, str], int, int]:
    """Count non-missing values using accepted typed category tokens (never merging 1, '1', True)."""
    counts: dict[str, int] = {}
    displays: dict[str, str] = {}
    n_nonmissing = 0
    n_missing = 0

    for val in series.tolist():
        if val is None or val is pd.NA or val is pd.NaT:
            n_missing += 1
            continue
        try:
            if pd.isna(val):
                n_missing += 1
                continue
        except (TypeError, ValueError):
            pass

        tok = encode_typed_category_token(val)
        counts[tok] = counts.get(tok, 0) + 1
        if tok not in displays:
            displays[tok] = f"{val!r} ({type(val).__name__})" if not isinstance(val, str) else val
        n_nonmissing += 1

    return counts, displays, n_nonmissing, n_missing


def _compute_categorical_comparisons(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
    schema: SchemaComparison,
    config: ComparisonConfig,
) -> tuple[CategoricalColumnComparison, ...]:
    orig_by_key = {canonical_cell_key(c): c for c in df_orig.columns}
    curr_by_key = {canonical_cell_key(c): c for c in df_curr.columns}
    results: list[CategoricalColumnComparison] = []
    denom_policy = "Calculated over non-missing typed observations; missing values reported separately."

    for diff in schema.column_diffs:
        if diff.status != "shared":
            continue
        if diff.role_changed or diff.original_role not in ("categorical", "boolean"):
            continue

        o_series = df_orig[orig_by_key[diff.column_key]]
        c_series = df_curr[curr_by_key[diff.column_key]]

        o_counts, o_disp, o_nonmiss, o_miss = _count_typed_categories(o_series)
        c_counts, c_disp, c_nonmiss, c_miss = _count_typed_categories(c_series)

        o_keys = set(o_counts.keys())
        c_keys = set(c_counts.keys())
        union_keys = sorted(o_keys | c_keys)

        introduced = len(c_keys - o_keys)
        removed = len(o_keys - c_keys)
        o_distinct = len(o_keys)
        c_distinct = len(c_keys)

        card_loss: float | None = None
        if o_distinct > 0:
            card_loss = (o_distinct - c_distinct) / o_distinct

        o_top_share = (max(o_counts.values()) / o_nonmiss) if o_nonmiss > 0 and o_counts else None
        c_top_share = (max(c_counts.values()) / c_nonmiss) if c_nonmiss > 0 and c_counts else None

        tvd_val: float | None = None
        tvd_status = "unavailable"
        tvd_reason: str | None = None
        all_changes: list[CategoryFrequencyDelta] = []

        if o_nonmiss > 0 and c_nonmiss > 0:
            l1_sum = 0.0
            for tok in union_keys:
                oc = o_counts.get(tok, 0)
                cc = c_counts.get(tok, 0)
                p = oc / o_nonmiss
                q = cc / c_nonmiss
                l1_sum += abs(p - q)
                all_changes.append(
                    CategoryFrequencyDelta(
                        category_token=tok,
                        category_display=o_disp.get(tok) or c_disp.get(tok) or tok,
                        original_count=oc,
                        current_count=cc,
                        original_share=p,
                        current_share=q,
                        share_delta=q - p,
                    )
                )
            tvd_val = max(0.0, min(1.0, 0.5 * l1_sum))
            tvd_status = "available"
        else:
            # EDA-066: Empty denominator yields None (unavailable) for shares and share deltas, never 0.0
            tvd_reason = "Original and/or current non-missing categorical distribution is empty."
            for tok in union_keys:
                oc = o_counts.get(tok, 0)
                cc = c_counts.get(tok, 0)
                p_opt = (oc / o_nonmiss) if o_nonmiss > 0 else None
                q_opt = (cc / c_nonmiss) if c_nonmiss > 0 else None
                all_changes.append(
                    CategoryFrequencyDelta(
                        category_token=tok,
                        category_display=o_disp.get(tok) or c_disp.get(tok) or tok,
                        original_count=oc,
                        current_count=cc,
                        original_share=p_opt,
                        current_share=q_opt,
                        share_delta=None,
                    )
                )

        all_changes.sort(
            key=lambda item: (
                -(abs(item.share_delta) if item.share_delta is not None else -1.0),
                -max(
                    item.original_share if item.original_share is not None else -1.0,
                    item.current_share if item.current_share is not None else -1.0,
                ),
                -(item.original_count + item.current_count),
                item.category_token,
            )
        )
        limit = config.max_categorical_display_items
        displayed = tuple(all_changes[:limit])
        omitted = max(0, len(all_changes) - limit)

        results.append(
            CategoricalColumnComparison(
                column_id=diff.column_id,
                column_display=diff.column_display,
                analytical_role=diff.original_role,
                original_nonmissing_count=o_nonmiss,
                current_nonmissing_count=c_nonmiss,
                original_missing_count=o_miss,
                current_missing_count=c_miss,
                original_distinct_count=o_distinct,
                current_distinct_count=c_distinct,
                distinct_count_delta=c_distinct - o_distinct,
                cardinality_loss_fraction=card_loss,
                categories_introduced_count=introduced,
                categories_removed_count=removed,
                original_top_share=o_top_share,
                current_top_share=c_top_share,
                top_share_delta=_safe_delta(o_top_share, c_top_share),
                tvd=tvd_val,
                tvd_status=tvd_status,
                tvd_unavailable_reason=tvd_reason,
                denominator_policy=denom_policy,
                top_category_changes=displayed,
                omitted_category_count=omitted,
            )
        )

    return tuple(results)


def _compute_single_pair_correlation(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    *,
    method: str,
    min_pairs: int,
) -> tuple[float | None, int, str | None]:
    pair_mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    n_valid = int(pair_mask.sum())
    if n_valid < min_pairs:
        return None, n_valid, f"Insufficient valid finite pairs ({n_valid} < {min_pairs})."
    a = arr_a[pair_mask]
    b = arr_b[pair_mask]
    if is_constant_finite_array(a) or is_constant_finite_array(b):
        return None, n_valid, "Constant finite input within valid pairs."

    if method == "spearman":
        a = stats.rankdata(a, method="average")
        b = stats.rankdata(b, method="average")
        if is_constant_finite_array(a) or is_constant_finite_array(b):
            return None, n_valid, "Constant rank input within valid pairs."

    wa, sa, _, _, _ = shift_and_scale_centered_1d(a)
    wb, sb, _, _, _ = shift_and_scale_centered_1d(b)
    if sa == 0.0 or sb == 0.0:
        return None, n_valid, "Zero scale after shift-first centering."

    with np.errstate(over="ignore", invalid="ignore"):
        norm_a = float(np.linalg.norm(wa))
        norm_b = float(np.linalg.norm(wb))
        denom = norm_a * norm_b
        if denom <= 0.0 or not math.isfinite(denom):
            return None, n_valid, "Numerical overflow in correlation denominator."
        r = float(np.dot(wa, wb) / denom)

    if not math.isfinite(r):
        return None, n_valid, "Non-finite correlation coefficient."
    return max(-1.0, min(1.0, r)), n_valid, None


def _compute_correlation_comparison(
    df_orig: pd.DataFrame,
    df_curr: pd.DataFrame,
    schema: SchemaComparison,
    config: ComparisonConfig,
) -> CorrelationComparison:
    orig_by_key = {canonical_cell_key(c): c for c in df_orig.columns}
    curr_by_key = {canonical_cell_key(c): c for c in df_curr.columns}

    # Key strictly by canonical typed column_id (EDA-065) — never by display string!
    eligible_items: list[tuple[str, str, tuple[Any, ...]]] = []
    excluded: list[tuple[str, str]] = []

    for diff in schema.column_diffs:
        if diff.status != "shared":
            continue
        if diff.original_role != "numeric" or diff.current_role != "numeric":
            continue
        o_series = df_orig[orig_by_key[diff.column_key]]
        c_series = df_curr[curr_by_key[diff.column_key]]
        try:
            check_integer_float64_precision(o_series, context="correlation comparison (original)")
            check_integer_float64_precision(c_series, context="correlation comparison (current)")
        except (StatisticalValidationError, ValidationError) as exc:
            excluded.append((diff.column_display, str(exc)))
            continue
        eligible_items.append((diff.column_id, diff.column_display, diff.column_key))

    eligible_by_id = {cid: (disp, key) for cid, disp, key in eligible_items}
    truncated: list[str] = []
    trunc_note: str | None = None

    if config.selected_correlation_columns is not None:
        selected_ids = [_encode_column_id(c) for c in config.selected_correlation_columns]
        selected_items: list[tuple[str, str, tuple[Any, ...]]] = []
        for raw_col, cid in zip(config.selected_correlation_columns, selected_ids):
            if cid in eligible_by_id:
                disp, key = eligible_by_id[cid]
                selected_items.append((cid, disp, key))
            else:
                excluded.append(
                    (
                        f"{_format_column_display(raw_col)} [{cid}]",
                        "Selected column is not an eligible shared numeric column.",
                    )
                )
        if len(selected_items) > config.max_correlation_columns:
            truncated = [d for _, d, _ in selected_items[config.max_correlation_columns :]]
            analyzed_items = selected_items[: config.max_correlation_columns]
            trunc_note = (
                f"Explicit correlation selection exceeded max_correlation_columns={config.max_correlation_columns}; "
                f"analyzed first {len(analyzed_items)} columns and omitted {len(truncated)}."
            )
        else:
            analyzed_items = selected_items
    else:
        if len(eligible_items) > config.max_correlation_columns:
            truncated = [d for _, d, _ in eligible_items[config.max_correlation_columns :]]
            analyzed_items = eligible_items[: config.max_correlation_columns]
            trunc_note = (
                f"Dataset has {len(eligible_items)} comparable numeric columns, exceeding "
                f"max_correlation_columns={config.max_correlation_columns}; analyzed first {len(analyzed_items)} "
                f"in schema order and omitted {len(truncated)}."
            )
        else:
            analyzed_items = eligible_items

    def _to_float_array(series: pd.Series) -> np.ndarray:
        # EDA-062: Always return an owned copy with zero in-place mutation of source buffers (CoW-safe)
        return np.array(
            pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan, copy=True),
            dtype=float,
            copy=True,
        )

    orig_arrs = {cid: _to_float_array(df_orig[orig_by_key[key]]) for cid, _, key in analyzed_items}
    curr_arrs = {cid: _to_float_array(df_curr[curr_by_key[key]]) for cid, _, key in analyzed_items}

    pearson_pairs: list[CorrelationPairComparison] = []
    spearman_pairs: list[CorrelationPairComparison] = []

    for method, target_list in (("pearson", pearson_pairs), ("spearman", spearman_pairs)):
        for i in range(len(analyzed_items)):
            for j in range(i + 1, len(analyzed_items)):
                cid_a, disp_a, _ = analyzed_items[i]
                cid_b, disp_b, _ = analyzed_items[j]
                o_r, o_n, o_reason = _compute_single_pair_correlation(
                    orig_arrs[cid_a],
                    orig_arrs[cid_b],
                    method=method,
                    min_pairs=config.min_correlation_pairs,
                )
                c_r, c_n, c_reason = _compute_single_pair_correlation(
                    curr_arrs[cid_a],
                    curr_arrs[cid_b],
                    method=method,
                    min_pairs=config.min_correlation_pairs,
                )
                if o_r is not None and c_r is not None:
                    s_delta = _safe_delta(o_r, c_r)
                    a_delta = abs(s_delta) if s_delta is not None else None
                    status = "comparable"
                    reason = None
                elif o_r is None and c_r is None:
                    s_delta = None
                    a_delta = None
                    status = "both_unavailable"
                    reason = f"Original: {o_reason} | Current: {c_reason}"
                elif o_r is None:
                    s_delta = None
                    a_delta = None
                    status = "original_unavailable"
                    reason = f"Original: {o_reason}"
                else:
                    s_delta = None
                    a_delta = None
                    status = "current_unavailable"
                    reason = f"Current: {c_reason}"

                target_list.append(
                    CorrelationPairComparison(
                        col_a_id=cid_a,
                        col_b_id=cid_b,
                        col_a=disp_a,
                        col_b=disp_b,
                        method=method,
                        original_r=o_r,
                        current_r=c_r,
                        signed_delta=s_delta,
                        abs_delta=a_delta,
                        original_valid_pairs=o_n,
                        current_valid_pairs=c_n,
                        status=status,
                        unavailable_reason=reason,
                    )
                )

    return CorrelationComparison(
        analyzed_column_ids=tuple(cid for cid, _, _ in analyzed_items),
        analyzed_columns=tuple(disp for _, disp, _ in analyzed_items),
        excluded_columns=tuple(excluded),
        truncated_columns=tuple(truncated),
        truncation_note=trunc_note,
        min_valid_pairs=config.min_correlation_pairs,
        pearson_pairs=tuple(pearson_pairs),
        spearman_pairs=tuple(spearman_pairs),
    )


def _build_transformation_impact(
    provenance_status: str,
    provenance_note: str,
    active_records: Sequence[TransformationRecord] | None,
) -> TransformationImpactSummary:
    if provenance_status != "verified" or active_records is None:
        return TransformationImpactSummary(
            provenance_status=provenance_status,
            provenance_note=provenance_note,
            active_step_count=0,
            total_removed_rows=None,
            cumulative_modification_events=None,
            sum_per_step_distinct_cells=None,
            workflow_unique_changed_cells=None,
            workflow_unique_cells_note="Transformation attribution unavailable because provenance is not verified.",
            target_override_steps=(),
            steps=(),
        )

    steps: list[TransformationStepAttribution] = []
    override_steps: list[int] = []
    total_removed = 0
    total_events = 0
    sum_step_distinct = 0

    for idx, rec in enumerate(active_records, start=1):
        total_removed += int(rec.removed_rows)
        total_events += int(rec.total_modification_events)
        sum_step_distinct += int(rec.changed_cells)
        if rec.allow_target_modification:
            override_steps.append(idx)
        audit = rec.to_audit_dict()
        steps.append(
            TransformationStepAttribution(
                step_index=idx,
                operation_id=rec.operation_id,
                operation_type=rec.operation_type,
                input_rows=rec.input_rows,
                output_rows=rec.output_rows,
                removed_rows=rec.removed_rows,
                distinct_changed_retained_cells=rec.changed_cells,
                total_modification_events=rec.total_modification_events,
                dtype_only_changed_columns=tuple(str(c) for c in rec.dtype_only_changed_columns),
                affected_columns=tuple(str(c) for c in rec.affected_columns),
                effective_protected_columns=tuple(str(c) for c in rec.effective_protected_columns),
                designated_target=rec.designated_target,
                allow_target_modification=bool(rec.allow_target_modification),
                protection_scope=rec.protection_scope,
                warnings=tuple(rec.warnings),
                summary=rec.summary,
                fitted_parameters=audit.get("fitted_parameters", {}),
            )
        )

    if len(steps) == 0:
        wf_unique: int | None = 0
        wf_note = "Zero active transformations; 0 workflow-wide cells changed."
    elif len(steps) == 1:
        wf_unique = steps[0].distinct_changed_retained_cells
        wf_note = "Single-step workflow; step distinct retained changed cells equals workflow-wide unique changed cells."
    else:
        wf_unique = None
        wf_note = (
            "Workflow-wide unique changed cell count is not reported across multi-step pipelines "
            "because the same cell may be modified repeatedly across steps. See per-step distinct "
            "retained cells and cumulative modification events separately."
        )

    return TransformationImpactSummary(
        provenance_status="verified",
        provenance_note=provenance_note,
        active_step_count=len(steps),
        total_removed_rows=total_removed,
        cumulative_modification_events=total_events,
        sum_per_step_distinct_cells=sum_step_distinct,
        workflow_unique_changed_cells=wf_unique,
        workflow_unique_cells_note=wf_note,
        target_override_steps=tuple(override_steps),
        steps=tuple(steps),
    )


def _column_attribution_hint(
    col_display: str,
    col_raw_str: str,
    impact: TransformationImpactSummary,
    ambiguous_str_labels: frozenset[str],
) -> str | None:
    if impact.provenance_status != "verified" or not impact.steps:
        return None
    if col_raw_str in ambiguous_str_labels:
        row_ops = [f"Step {s.step_index} ({s.operation_type})" for s in impact.steps if s.removed_rows > 0]
        note = "Column-level attribution ambiguous (shared string label)"
        return f"{note}; row-removal: {', '.join(row_ops)}" if row_ops else note
    ops = [
        f"Step {s.step_index} ({s.operation_type})"
        for s in impact.steps
        if col_raw_str in s.affected_columns or col_display in s.affected_columns or s.removed_rows > 0
    ]
    return ", ".join(ops) if ops else None


def _build_advisory_warnings(
    metrics: DatasetLevelMetrics,
    numeric_comparisons: tuple[NumericColumnComparison, ...],
    categorical_comparisons: tuple[CategoricalColumnComparison, ...],
    correlation_comparison: CorrelationComparison,
    impact: TransformationImpactSummary,
    config: ComparisonConfig,
    ambiguous_str_labels: frozenset[str],
    raw_str_by_col_id: dict[str, str],
) -> tuple[AdvisoryWarning, ...]:
    warnings_list: list[AdvisoryWarning] = []

    if impact.provenance_status == "contradictory":
        warnings_list.append(
            AdvisoryWarning(
                code="PROVENANCE_CONTRADICTORY",
                level="high",
                column=None,
                metric_name="provenance_status",
                observed_value="contradictory",
                threshold="verified",
                message=impact.provenance_note,
                attribution=None,
            )
        )

    if impact.target_override_steps:
        steps_str = ", ".join(str(s) for s in impact.target_override_steps)
        warnings_list.append(
            AdvisoryWarning(
                code="TARGET_MODIFICATION_OVERRIDE",
                level="high",
                column=None,
                metric_name="allow_target_modification",
                observed_value=len(impact.target_override_steps),
                threshold=0,
                message=(
                    f"Explicit target modification override was active in step(s) {steps_str}. "
                    "Verify that exploratory target edits are intended; validated ML evaluation remains isolated on the original dataset."
                ),
                attribution=f"Step(s) {steps_str}",
            )
        )

    if (
        metrics.row_removed_fraction is not None
        and metrics.row_removed_fraction >= config.warn_row_removal_fraction
        and metrics.original_rows > metrics.current_rows
    ):
        row_ops = (
            ", ".join(
                f"Step {s.step_index} ({s.operation_type}: -{s.removed_rows})"
                for s in impact.steps
                if s.removed_rows > 0
            )
            if impact.provenance_status == "verified"
            else None
        )
        warnings_list.append(
            AdvisoryWarning(
                code="ROW_REMOVAL_HIGH",
                level="warning",
                column=None,
                metric_name="row_removed_fraction",
                observed_value=round(metrics.row_removed_fraction, 6),
                threshold=config.warn_row_removal_fraction,
                message=(
                    f"Observed {metrics.row_removed_fraction:.1%} row removal "
                    f"({metrics.original_rows - metrics.current_rows:,} of {metrics.original_rows:,} rows), "
                    f"meeting or exceeding the {config.warn_row_removal_fraction:.1%} advisory threshold. "
                    "Review whether dropped observations carry domain-relevant signal."
                ),
                attribution=row_ops,
            )
        )

    for nc in numeric_comparisons:
        if nc.status != "comparable":
            continue
        attr = _column_attribution_hint(nc.column_display, raw_str_by_col_id.get(nc.column_id, nc.column_display), impact, ambiguous_str_labels)

        if (
            nc.original_std is not None
            and nc.original_std > 0.0
            and nc.current_std is not None
            and nc.current_std == 0.0
        ):
            warnings_list.append(
                AdvisoryWarning(
                    code="NUMERIC_NEWLY_CONSTANT",
                    level="high",
                    column=nc.column_display,
                    column_id=nc.column_id,
                    metric_name="current_std",
                    observed_value=0.0,
                    threshold="> 0",
                    message=(
                        f"Column '{nc.column_display}' became constant (std = 0) after previously having "
                        f"positive spread (original std = {nc.original_std:.4g}). This may eliminate predictive variance."
                    ),
                    attribution=attr,
                )
            )
        elif (
            nc.std_reduction_fraction is not None
            and nc.std_reduction_fraction >= config.warn_std_reduction_fraction
        ):
            warnings_list.append(
                AdvisoryWarning(
                    code="NUMERIC_STD_REDUCTION",
                    level="warning",
                    column=nc.column_display,
                    column_id=nc.column_id,
                    metric_name="std_reduction_fraction",
                    observed_value=round(nc.std_reduction_fraction, 6),
                    threshold=config.warn_std_reduction_fraction,
                    message=(
                        f"Column '{nc.column_display}' standard deviation decreased by "
                        f"{nc.std_reduction_fraction:.1%} (advisory threshold: {config.warn_std_reduction_fraction:.1%}). "
                        "Inspect whether capping, imputation, or row filtering compressed legitimate dispersion."
                    ),
                    attribution=attr,
                )
            )

        if nc.ks_distance is not None and nc.ks_distance >= config.warn_ks_distance:
            warnings_list.append(
                AdvisoryWarning(
                    code="NUMERIC_KS_SHIFT",
                    level="warning",
                    column=nc.column_display,
                    column_id=nc.column_id,
                    metric_name="ks_distance",
                    observed_value=round(nc.ks_distance, 6),
                    threshold=config.warn_ks_distance,
                    message=(
                        f"Column '{nc.column_display}' shows a descriptive KS distance of {nc.ks_distance:.3f} "
                        f"(advisory threshold: {config.warn_ks_distance:.2f}). This describes empirical distribution "
                        "change and is not a statistical significance test."
                    ),
                    attribution=attr,
                )
            )

    for cc in categorical_comparisons:
        attr = _column_attribution_hint(cc.column_display, raw_str_by_col_id.get(cc.column_id, cc.column_display), impact, ambiguous_str_labels)
        if cc.tvd is not None and cc.tvd >= config.warn_categorical_tvd:
            warnings_list.append(
                AdvisoryWarning(
                    code="CATEGORICAL_TVD_SHIFT",
                    level="warning",
                    column=cc.column_display,
                    column_id=cc.column_id,
                    metric_name="tvd",
                    observed_value=round(cc.tvd, 6),
                    threshold=config.warn_categorical_tvd,
                    message=(
                        f"Column '{cc.column_display}' shows a descriptive Total Variation Distance of {cc.tvd:.3f} "
                        f"(advisory threshold: {config.warn_categorical_tvd:.2f}) over non-missing categories."
                    ),
                    attribution=attr,
                )
            )
        if (
            cc.cardinality_loss_fraction is not None
            and cc.cardinality_loss_fraction >= config.warn_cardinality_loss_fraction
            and cc.original_distinct_count > cc.current_distinct_count
        ):
            warnings_list.append(
                AdvisoryWarning(
                    code="CATEGORICAL_CARDINALITY_LOSS",
                    level="warning",
                    column=cc.column_display,
                    column_id=cc.column_id,
                    metric_name="cardinality_loss_fraction",
                    observed_value=round(cc.cardinality_loss_fraction, 6),
                    threshold=config.warn_cardinality_loss_fraction,
                    message=(
                        f"Column '{cc.column_display}' distinct category count fell by "
                        f"{cc.cardinality_loss_fraction:.1%} ({cc.original_distinct_count} -> {cc.current_distinct_count}), "
                        f"meeting or exceeding the {config.warn_cardinality_loss_fraction:.1%} advisory threshold."
                    ),
                    attribution=attr,
                )
            )

    for pair in correlation_comparison.pearson_pairs + correlation_comparison.spearman_pairs:
        if pair.abs_delta is not None and pair.abs_delta >= config.warn_correlation_delta:
            warnings_list.append(
                AdvisoryWarning(
                    code="CORRELATION_SHIFT",
                    level="warning",
                    column=f"{pair.col_a} vs {pair.col_b}",
                    column_id=f"{pair.col_a_id}|{pair.col_b_id}",
                    metric_name=f"{pair.method}_abs_delta",
                    observed_value=round(pair.abs_delta, 6),
                    threshold=config.warn_correlation_delta,
                    message=(
                        f"{pair.method.title()} correlation between '{pair.col_a}' and '{pair.col_b}' changed by "
                        f"{pair.signed_delta:+.3f} ({pair.original_r:.3f} -> {pair.current_r:.3f}; "
                        f"advisory threshold: {config.warn_correlation_delta:.2f})."
                    ),
                    attribution=None,
                )
            )

    return tuple(warnings_list)


def compare_datasets(
    original_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    identity: DatasetIdentity | None = None,
    active_records: Sequence[TransformationRecord] | None = None,
    config: ComparisonConfig | None = None,
    dataset_name: str | None = None,
) -> DatasetComparisonResult:
    """
    Compare immutable original dataset against current working dataset deterministically.

    Never mutates inputs (under Copy-on-Write True or False) or session state. Returns an
    explicit unsupported result if either DataFrame violates the supported comparison axis
    contract (duplicate column labels, MultiIndex columns, or unsupported fingerprint types).
    """
    if not isinstance(original_df, pd.DataFrame) or not isinstance(current_df, pd.DataFrame):
        raise ValidationError("Both original_df and current_df must be pandas DataFrames.")

    cfg = config if config is not None else ComparisonConfig()
    resolved_name = (
        dataset_name
        if dataset_name is not None
        else (identity.display_name if identity is not None else "In-memory dataset")
    )

    standard_limitations = (
        "Comparisons are purely descriptive over dependent original and transformed samples; no hypothesis tests, p-values, or causal claims are reported.",
        "Advisory warning thresholds are configurable application defaults, not universal statistical standards.",
        "No single composite quality score is computed; dataset quality changes are multidimensional.",
        "Wasserstein distances are expressed in each feature's native units and must not be aggregated across incompatible features.",
    )

    axis_issues: list[str] = []
    if isinstance(original_df.columns, pd.MultiIndex) or isinstance(current_df.columns, pd.MultiIndex):
        axis_issues.append("MultiIndex column axes are not supported for dataset comparison; supply single-level columns.")
    if not original_df.columns.is_unique or not current_df.columns.is_unique:
        axis_issues.append("Duplicate column labels detected; column-level comparison requires unique column labels.")

    if axis_issues:
        reason = " ".join(axis_issues)
        unsupported_impact = TransformationImpactSummary(
            provenance_status="unavailable",
            provenance_note="Comparison skipped because dataset schema violates the supported axis contract.",
            active_step_count=0,
            total_removed_rows=None,
            cumulative_modification_events=None,
            sum_per_step_distinct_cells=None,
            workflow_unique_changed_cells=None,
            workflow_unique_cells_note="Unavailable for unsupported schema.",
            target_override_steps=(),
            steps=(),
        )
        return DatasetComparisonResult(
            comparison_schema_version=COMPARISON_SCHEMA_VERSION,
            app_version=APP_VERSION,
            status="unsupported",
            unsupported_reason=reason,
            dataset_name=resolved_name,
            fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
            original_fingerprint=None,
            current_fingerprint=None,
            datasets_identical=False,
            original_shape=original_df.shape,
            current_shape=current_df.shape,
            config=cfg,
            dataset_metrics=None,
            schema_comparison=None,
            missingness_comparison=(),
            numeric_comparisons=(),
            categorical_comparisons=(),
            correlation_comparison=None,
            transformation_impact=unsupported_impact,
            advisory_warnings=(
                AdvisoryWarning(
                    code="SCHEMA_UNSUPPORTED",
                    level="high",
                    column=None,
                    metric_name="schema_contract",
                    observed_value="unsupported",
                    threshold="unique single-level columns",
                    message=reason,
                ),
            ),
            limitations=standard_limitations,
        )

    try:
        validate_dataframe_fingerprint_types(original_df)
        validate_dataframe_fingerprint_types(current_df)
        original_fp = compute_dataframe_fingerprint(original_df)
        current_fp = compute_dataframe_fingerprint(current_df)
    except ValidationError as exc:
        reason = f"Unsupported dataset dtype or value contract for comparison: {exc}"
        unsupported_impact = TransformationImpactSummary(
            provenance_status="unavailable",
            provenance_note="Comparison skipped because dataset contains unsupported fingerprint types.",
            active_step_count=0,
            total_removed_rows=None,
            cumulative_modification_events=None,
            sum_per_step_distinct_cells=None,
            workflow_unique_changed_cells=None,
            workflow_unique_cells_note="Unavailable for unsupported dtype contract.",
            target_override_steps=(),
            steps=(),
        )
        return DatasetComparisonResult(
            comparison_schema_version=COMPARISON_SCHEMA_VERSION,
            app_version=APP_VERSION,
            status="unsupported",
            unsupported_reason=reason,
            dataset_name=resolved_name,
            fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
            original_fingerprint=None,
            current_fingerprint=None,
            datasets_identical=False,
            original_shape=original_df.shape,
            current_shape=current_df.shape,
            config=cfg,
            dataset_metrics=None,
            schema_comparison=None,
            missingness_comparison=(),
            numeric_comparisons=(),
            categorical_comparisons=(),
            correlation_comparison=None,
            transformation_impact=unsupported_impact,
            advisory_warnings=(
                AdvisoryWarning(
                    code="SCHEMA_UNSUPPORTED",
                    level="high",
                    column=None,
                    metric_name="fingerprint_type_contract",
                    observed_value="unsupported",
                    threshold="supported_fingerprint_dtypes",
                    message=reason,
                ),
            ),
            limitations=standard_limitations,
        )

    provenance_status, provenance_note = _verify_provenance(
        original_fp,
        current_fp,
        original_df.shape,
        current_df.shape,
        identity,
        active_records,
    )

    ambiguous_str_labels = _find_ambiguous_string_column_labels(original_df, current_df)
    raw_str_by_col_id = {
        _encode_column_id(c): str(c) for c in list(original_df.columns) + list(current_df.columns)
    }
    metrics = _compute_dataset_level_metrics(original_df, current_df)
    schema = _compute_schema_comparison(original_df, current_df)
    missingness = _compute_missingness_comparison(
        original_df, current_df, schema, provenance_status, active_records, ambiguous_str_labels
    )
    numeric_comps = _compute_numeric_comparisons(original_df, current_df, schema, cfg)
    categorical_comps = _compute_categorical_comparisons(original_df, current_df, schema, cfg)
    corr_comp = _compute_correlation_comparison(original_df, current_df, schema, cfg)
    impact = _build_transformation_impact(provenance_status, provenance_note, active_records)
    warnings_tuple = _build_advisory_warnings(
        metrics, numeric_comps, categorical_comps, corr_comp, impact, cfg, ambiguous_str_labels, raw_str_by_col_id
    )

    return DatasetComparisonResult(
        comparison_schema_version=COMPARISON_SCHEMA_VERSION,
        app_version=APP_VERSION,
        status="ok",
        unsupported_reason=None,
        dataset_name=resolved_name,
        fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
        original_fingerprint=original_fp,
        current_fingerprint=current_fp,
        datasets_identical=(original_fp == current_fp),
        original_shape=original_df.shape,
        current_shape=current_df.shape,
        config=cfg,
        dataset_metrics=metrics,
        schema_comparison=schema,
        missingness_comparison=missingness,
        numeric_comparisons=numeric_comps,
        categorical_comparisons=categorical_comps,
        correlation_comparison=corr_comp,
        transformation_impact=impact,
        advisory_warnings=warnings_tuple,
        limitations=standard_limitations,
    )
