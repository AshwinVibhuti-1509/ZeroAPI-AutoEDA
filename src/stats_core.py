"""
Centralized finite-value extraction, exact integer & fractional precision guards,
shift-first centered/scaled overflow-safe statistical summary semantics, IQR fence
computation, reversible typed category encoding, and dtype-safe row equivalence keys
for ZeroAPI AutoEDA (EDA-M01-R4 / v0.2.4).

Guarantees identical statistical and numerical definitions across Health Report,
Visual Studio, Validation, and leakage-safe ML transformers.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

MAX_EXACT_FLOAT64_INT: int = 2**53  # 9,007,199,254,740,992
MAX_SAFE_QUADRATIC_FLOAT: float = 1e150  # (1e150)^2 = 1e300 < 1.797e308 (float64 max)
# Maximum permissible absolute rounding error when converting an exact rational
# fractional imputation value (from integer mean/median) to IEEE-754 float64 (EDA-011).
# Allows ordinary non-dyadic fractions (e.g., 1/3 ~ 7.4e-17 error, 10^9 + 1/3 ~ 6e-8)
# while rejecting large-magnitude boundary collapses (e.g., 2^53 - 0.5 -> 2^53, err = 0.5).
MAX_FRACTIONAL_IMPUTATION_ABS_ERROR: Fraction = Fraction(1, 10**6)


class StatisticalValidationError(ValueError):
    """Base error raised when statistical preconditions, thresholds, or numerical limits fail."""


@dataclass(frozen=True)
class IQRFences:
    """Centralized IQR fence specification with explicit shifted offsets, zero-IQR, and overflow detection."""

    q1: float | None
    q3: float | None
    iqr: float | None
    lower: float | None
    upper: float | None
    is_defined: bool
    is_degenerate_zero_iqr: bool
    has_numerical_overflow: bool = False
    note: str | None = None
    anchor: float | None = None
    lower_offset: float | None = None
    upper_offset: float | None = None


@dataclass(frozen=True)
class NumericSummary:
    """Consistent finite-sample summary statistics with explicit undefined & overflow semantics."""

    n_total: int
    n_missing: int
    n_infinite: int
    n_finite: int
    n_unique_finite: int
    mean: float | None
    median: float | None
    std: float | None
    min_val: float | None
    max_val: float | None
    iqr_fences: IQRFences
    skewness: float | None
    skewness_note: str | None
    iqr_outliers: int
    z_outliers: int
    combined_outliers: int
    is_log1p_eligible: bool
    has_numerical_overflow: bool = False
    numerical_note: str | None = None


def validate_positive_finite_float(value: float, name: str) -> float:
    """Reject booleans, NaN, ±inf, zero, or negative values for positive statistical thresholds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise StatisticalValidationError(f"Parameter '{name}' must be a positive finite number.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise StatisticalValidationError(
            f"Parameter '{name}' must be finite and strictly > 0 (got {value!r})."
        )
    return fval


def validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Reject booleans, floats, or integers below minimum."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise StatisticalValidationError(f"Parameter '{name}' must be an integer >= {minimum}.")
    ival = int(value)
    if ival < minimum:
        raise StatisticalValidationError(
            f"Parameter '{name}' must be >= {minimum} (got {ival})."
        )
    return ival


def is_boolean_series(series: pd.Series) -> bool:
    """Return True for standard bool or Pandas nullable boolean extension dtype."""
    return bool(pd.api.types.is_bool_dtype(series))


def is_unsupported_numeric_series(series: pd.Series) -> bool:
    """Return True for numeric dtypes that are not real-valued scalars (e.g., complex)."""
    return bool(pd.api.types.is_complex_dtype(series))


def is_integer_series(series: pd.Series) -> bool:
    """Return True for signed/unsigned standard or nullable integer series (excluding bool)."""
    if is_boolean_series(series):
        return False
    return bool(pd.api.types.is_integer_dtype(series))


def is_true_numeric_series(series: pd.Series) -> bool:
    """Return True for real-valued numeric series (int/uint/float/Int64/UInt64/Float64), excluding bool & complex."""
    if is_boolean_series(series) or is_unsupported_numeric_series(series):
        return False
    return bool(pd.api.types.is_numeric_dtype(series))


def is_constant_finite_array(arr: np.ndarray) -> bool:
    """
    Determine exact value constancy directly from array elements (EDA-031).
    Avoids floating-point mean rounding artifacts on constant decimals like [0.1, 0.1, 0.1].
    """
    if len(arr) == 0:
        return True
    return bool(np.all(arr == arr[0]))


def integer_extrema_exact(series: pd.Series) -> tuple[int, int] | None:
    """
    Return exact Python (min_int, max_int) for an integer series without signed/unsigned
    overflow (safe for -2^63 in Int64/int64 and 2^64-1 in UInt64/uint64).
    """
    non_null = series.dropna()
    if non_null.empty:
        return None
    min_val = int(non_null.min())
    max_val = int(non_null.max())
    return min_val, max_val


def check_integer_float64_precision(
    series: pd.Series,
    context: str = "float64 computation",
) -> None:
    """
    Enforce the safe integer-to-float64 conversion contract BEFORE converting to float64 (EDA-011).
    Rejects signed or unsigned integers whose magnitude exceeds 2^53 (9,007,199,254,740,992),
    handling -2^63 and UInt64 without overflow via Python arbitrary-precision int.
    """
    if not is_integer_series(series):
        return
    extrema = integer_extrema_exact(series)
    if extrema is None:
        return
    min_val, max_val = extrema
    if abs(min_val) > MAX_EXACT_FLOAT64_INT or abs(max_val) > MAX_EXACT_FLOAT64_INT:
        worst = max_val if abs(max_val) >= abs(min_val) else min_val
        raise StatisticalValidationError(
            f"Integer column '{series.name}' contains value {worst} (dtype {series.dtype}) "
            f"exceeding exact IEEE-754 float64 integer precision limit (±2^53 = "
            f"±{MAX_EXACT_FLOAT64_INT:,}). Refusing lossy conversion during {context}. "
            "Treat high-precision 64-bit integers as identifiers/categoricals or rescale explicitly."
        )


def exact_integer_mean_and_median(series: pd.Series) -> tuple[Fraction, Fraction] | None:
    """
    Compute exact arbitrary-precision rational (mean, median) directly on integer series
    using `fractions.Fraction`, avoiding IEEE-754 float64 rounding errors (EDA-011).
    """
    non_null = series.dropna()
    if non_null.empty:
        return None
    ints = [int(v) for v in non_null.tolist()]
    n = len(ints)
    exact_mean = Fraction(sum(ints), n)
    ints.sort()
    mid = n // 2
    if n % 2 == 1:
        exact_median = Fraction(ints[mid], 1)
    else:
        exact_median = Fraction(ints[mid - 1] + ints[mid], 2)
    return exact_mean, exact_median


def convert_exact_fraction_to_float64_checked(
    fill_frac: Fraction,
    col_name: Any,
    strategy: str,
    max_abs_error: Fraction = MAX_FRACTIONAL_IMPUTATION_ABS_ERROR,
) -> float:
    """
    Convert a non-integer exact `Fraction` to `float64` ONLY if meaningful fractional precision
    survives conversion (EDA-011 boundary contract).

    Rejects conversion with an actionable `StatisticalValidationError` if:
    1. The float64 conversion overflows to non-finite.
    2. A strictly non-integer rational (`fill_frac.denominator != 1`) collapses to an integer
       in float64 (e.g., `2^53 - 0.5 -> 2^53`, `2^52 + 0.5 -> 2^52`), destroying the fractional part.
    3. The exact absolute rounding error `|Fraction(float_val) - fill_frac|` exceeds
       `max_abs_error` (default `1e-6`), while allowing ordinary non-dyadic fractions such as
       `1/3` (`err ~ 7.4e-17`) or `10^9 + 1/3` (`err ~ 6e-8`).
    """
    try:
        float_val = float(fill_frac)
    except OverflowError as exc:
        raise StatisticalValidationError(
            f"Exact fractional {strategy} ({fill_frac.numerator}/{fill_frac.denominator}) for "
            f"column '{col_name}' overflows IEEE-754 float64."
        ) from exc

    if not math.isfinite(float_val):
        raise StatisticalValidationError(
            f"Exact fractional {strategy} ({fill_frac.numerator}/{fill_frac.denominator}) for "
            f"column '{col_name}' is not finite in IEEE-754 float64."
        )

    exact_round_error = abs(Fraction(float_val) - fill_frac)
    if fill_frac.denominator != 1 and (
        float_val.is_integer() or exact_round_error > max_abs_error
    ):
        raise StatisticalValidationError(
            f"Cannot impute fractional {strategy} ({fill_frac.numerator}/{fill_frac.denominator}) "
            f"into integer column '{col_name}' without losing meaningful fractional precision in "
            f"IEEE-754 float64 (rounded to {float_val!r}, absolute error {float(exact_round_error):.3e} "
            f"> tolerance {float(max_abs_error):.1e}). Protect this column, rescale explicitly, or "
            "use an integer-preserving strategy."
        )
    return float_val


def check_float_quadratic_overflow_risk(
    series: pd.Series,
    context: str = "model fitting",
) -> None:
    """
    Reject finite numeric columns whose extreme magnitudes (|x| > 1e150) would overflow
    float64 variance, scaling, or squared-error computations (EDA-040).
    """
    finite, _ = extract_finite_float_array(series, context=context)
    if len(finite) == 0:
        return
    max_abs = float(np.max(np.abs(finite)))
    if not math.isfinite(max_abs) or max_abs > MAX_SAFE_QUADRATIC_FLOAT:
        raise StatisticalValidationError(
            f"Column '{series.name}' contains extreme finite magnitude ({max_abs:.3e}) exceeding "
            f"safe float64 quadratic range (<= {MAX_SAFE_QUADRATIC_FLOAT:.0e}) during {context}. "
            "Rescale the column explicitly (e.g., unit conversion) before modeling."
        )


def to_float64_series(
    series: pd.Series,
    context: str = "float64 conversion",
) -> pd.Series:
    """
    Safely convert any real numeric series (including nullable Int64/UInt64/Float64) to float64,
    enforcing exact integer precision checks BEFORE conversion (EDA-011).
    """
    if is_unsupported_numeric_series(series):
        raise StatisticalValidationError(
            f"Column '{series.name}' has unsupported complex numeric dtype '{series.dtype}'."
        )
    check_integer_float64_precision(series, context=context)
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(arr, index=series.index, name=series.name, dtype=float)


def extract_finite_float_array(
    series: pd.Series,
    context: str = "numeric extraction",
) -> tuple[np.ndarray, int]:
    """
    Safely extract finite float64 values from any real numeric series (including Pandas
    nullable Int64/UInt64/Float64 extension dtypes), checking integer precision BEFORE
    float64 conversion, and return (finite_1d_array, infinite_count).
    """
    if is_unsupported_numeric_series(series):
        raise StatisticalValidationError(
            f"Column '{series.name}' has unsupported complex numeric dtype '{series.dtype}'."
        )
    if not is_true_numeric_series(series):
        return np.array([], dtype=float), 0

    check_integer_float64_precision(series, context=context)
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    inf_mask = np.isinf(arr)
    finite_mask = np.isfinite(arr)
    return arr[finite_mask], int(inf_mask.sum())


def shift_and_scale_centered_1d(
    finite: np.ndarray,
) -> tuple[np.ndarray, float, float, float, bool]:
    """
    Numerically stable shift-first centered & scaled representation of a non-empty finite
    1D float64 array (EDA-044 & EDA-040).

    Returns `(w, scale, anchor, shift_mean, used_shifted_path)` such that:
    - When shifted deviations `d = finite - anchor` (using exact observed median element
      `anchor`) stay finite (covering ordinary arrays AND clustered large values such as
      `[1e16, 1e16+2, 1e16+4]` and `[2^53-1, 2^53]`):
        - `d` preserves full 53-bit spacing with ZERO catastrophic cancellation!
        - `shift_mean = mean(d)` (exact), `centered = d - shift_mean`.
        - `scale = max(|centered|)` (or `1.0` if constant), `w = centered / scale` in `[-1, 1]`.
        - Sample std is `std(w, ddof=1) * scale`; skewness is `skew(w, bias=False)`;
          Z-scores are `|w / std(w, ddof=1)|`.
        - `used_shifted_path = True`.
    - When `finite - anchor` overflows float64 (only possible when values span opposite
      extremes > float64 max, e.g., `[1e308, 1e308, -1e308, -1e308]`):
        - Falls back to `scale = max(|finite|)`, `u = finite / scale`, `shift_mean = mean(u)`,
          `w = u - shift_mean` (zero cancellation because data spans full magnitude).
        - `anchor = 0.0`, `used_shifted_path = False`.
    """
    n = len(finite)
    if n == 0:
        return np.array([], dtype=float), 0.0, 0.0, 0.0, True

    if is_constant_finite_array(finite):
        return np.zeros(n, dtype=float), 0.0, float(finite[0]), 0.0, True

    sorted_vals = np.sort(finite)
    anchor = float(sorted_vals[n // 2])

    with np.errstate(over="ignore", invalid="ignore"):
        d = finite - anchor

    if np.all(np.isfinite(d)):
        # Shift-first path: eliminates catastrophic cancellation on clustered large values (EDA-044)
        mean_d = float(np.mean(d))
        if math.isfinite(mean_d):
            centered = d - mean_d
            if np.all(np.isfinite(centered)):
                spread_scale = float(np.max(np.abs(centered)))
                if spread_scale == 0.0:
                    return np.zeros(n, dtype=float), 0.0, anchor, mean_d, True
                w = centered / spread_scale
                return w, spread_scale, anchor, mean_d, True

    # Wide-range extreme-magnitude fallback (e.g., [1e308, 1e308, -1e308, -1e308], EDA-040)
    abs_scale = float(np.max(np.abs(finite)))
    if abs_scale == 0.0:
        return np.zeros(n, dtype=float), 0.0, 0.0, 0.0, False
    u = finite / abs_scale
    mean_u = float(np.mean(u))
    w = u - mean_u
    return w, abs_scale, 0.0, mean_u, False


def _inward_float64_fence_bounds(
    anchor: float,
    lower_offset: float,
    upper_offset: float,
) -> tuple[float, float] | None:
    """
    Compute exact inward-rounded IEEE-754 float64 IQR fence bounds (EDA-046):
        lo_in = min { f in float64 : f >= anchor + lower_offset }
        hi_in = max { f in float64 : f <= anchor + upper_offset }

    Because exact rational arithmetic (`Fraction`) is used for `anchor + offset`:
    1. For EVERY representable float64 observation `x`:
         `x < anchor + lower_offset`  <=>  `x < lo_in`
         `x > anchor + upper_offset`  <=>  `x > hi_in`
       eliminating catastrophic rounding of large-magnitude fences (e.g., `1e16 + 5.25`
       rounding outward to `1e16 + 6.0` and hiding the true outlier `1e16 + 6.0`).
    2. Capping any outlier `x` to `[lo_in, hi_in]` strictly modifies `x` and lands
       strictly inside the exact mathematical interval `[anchor + lower_offset, anchor + upper_offset]`.
    3. Whenever `anchor + offset` is already exactly representable in float64 (ordinary
       magnitudes), `lo_in` and `hi_in` equal the exact unrounded fences identically.
    4. Returns `None` if either exact fence exceeds float64 finite range (preserving EDA-040).
    """
    exact_lower = Fraction(anchor) + Fraction(lower_offset)
    exact_upper = Fraction(anchor) + Fraction(upper_offset)

    try:
        lo_f = float(exact_lower)
        hi_f = float(exact_upper)
    except OverflowError:
        return None

    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        return None

    # Round lower fence inward (ceiling in float64: smallest float64 >= exact_lower)
    if Fraction(lo_f) < exact_lower:
        lo_f = math.nextafter(lo_f, math.inf)
        if not math.isfinite(lo_f):
            return None
    while True:
        prev_lo = math.nextafter(lo_f, -math.inf)
        if not math.isfinite(prev_lo) or Fraction(prev_lo) < exact_lower:
            break
        lo_f = prev_lo

    # Round upper fence inward (floor in float64: largest float64 <= exact_upper)
    if Fraction(hi_f) > exact_upper:
        hi_f = math.nextafter(hi_f, -math.inf)
        if not math.isfinite(hi_f):
            return None
    while True:
        next_hi = math.nextafter(hi_f, math.inf)
        if not math.isfinite(next_hi) or Fraction(next_hi) > exact_upper:
            break
        hi_f = next_hi

    if lo_f > hi_f:
        return None
    return float(lo_f), float(hi_f)


def compute_iqr_outlier_mask(
    values: np.ndarray,
    fences: IQRFences,
) -> np.ndarray:
    """
    Centralized IQR outlier boolean mask used identically across Health Report,
    exploratory IQR capping, and train-only ML IQR winsorization (EDA-008, EDA-046).
    Non-finite values (`NaN`, `±inf`) always evaluate to `False`.
    """
    arr = np.asarray(values, dtype=float)
    if not fences.is_defined or fences.lower is None or fences.upper is None:
        return np.zeros(arr.shape, dtype=bool)
    finite_mask = np.isfinite(arr)
    return finite_mask & ((arr < fences.lower) | (arr > fences.upper))


def compute_iqr_fences(
    finite_values: np.ndarray,
    multiplier: float = 1.5,
) -> IQRFences:
    """
    Centralized, shift-first translation-invariant and overflow-safe IQR fence computation
    used identically by Health Report, exploratory IQR capping, and train-only ML IQR
    winsorization (EDA-008, EDA-040, EDA-044, EDA-046).

    - Computes `q1_d`, `q3_d`, `iqr = q3_d - q1_d`, `lower_offset = q1_d - k*iqr`, and
      `upper_offset = q3_d + k*iqr` strictly in exact-anchor shifted coordinates (`d = arr - anchor`)
      whenever finite, then converts `anchor + offset` via exact rational inward float64 rounding
      (`_inward_float64_fence_bounds`) so translation by large offsets (e.g., `a + 1e16`) preserves
      exact IQR outlier detection and capping parity.
    - Falls back to scale-normalized quantiles when `arr - anchor` overflows float64,
      explicitly flagging `has_numerical_overflow=True` instead of returning `inf` fences.
    - Explicitly detects degenerate zero-IQR (`Q1 == Q3`) and leaves fences undefined so valid
      rare observations (e.g., `[0]*9 + [100]`) are never collapsed to zero.
    """
    k = validate_positive_finite_float(multiplier, "iqr_multiplier")
    arr = np.asarray(finite_values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        return IQRFences(
            q1=None,
            q3=None,
            iqr=None,
            lower=None,
            upper=None,
            is_defined=False,
            is_degenerate_zero_iqr=False,
            has_numerical_overflow=False,
            note="Undefined (no finite observations).",
        )

    used_shifted = False
    anchor_val: float | None = None
    q1_d_val: float | None = None
    q3_d_val: float | None = None

    if is_constant_finite_array(arr):
        val = float(arr[0])
        q1_f: float | None = val
        q3_f: float | None = val
        iqr_f: float | None = 0.0
    else:
        sorted_arr = np.sort(arr)
        anchor = float(sorted_arr[len(sorted_arr) // 2])
        with np.errstate(over="ignore", invalid="ignore"):
            d = sorted_arr - anchor
        if np.all(np.isfinite(d)):
            used_shifted = True
            anchor_val = anchor
            q1_d, q3_d = np.percentile(d, [25.0, 75.0])
            q1_d_val = float(q1_d)
            q3_d_val = float(q3_d)
            with np.errstate(over="ignore", invalid="ignore"):
                q1_cand = anchor + q1_d_val
                q3_cand = anchor + q3_d_val
                iqr_cand = q3_d_val - q1_d_val
            q1_f = float(q1_cand) if math.isfinite(q1_cand) else None
            q3_f = float(q3_cand) if math.isfinite(q3_cand) else None
            iqr_f = float(iqr_cand) if math.isfinite(iqr_cand) else None
        else:
            scale = float(np.max(np.abs(arr)))
            u = arr / scale
            q1_u, q3_u = np.percentile(u, [25.0, 75.0])
            with np.errstate(over="ignore", invalid="ignore"):
                q1_cand = float(q1_u) * scale
                q3_cand = float(q3_u) * scale
                iqr_cand = float(q3_u - q1_u) * scale
            q1_f = float(q1_cand) if math.isfinite(q1_cand) else None
            q3_f = float(q3_cand) if math.isfinite(q3_cand) else None
            iqr_f = float(iqr_cand) if math.isfinite(iqr_cand) else None

    if iqr_f is None or q1_f is None or q3_f is None:
        return IQRFences(
            q1=q1_f,
            q3=q3_f,
            iqr=None,
            lower=None,
            upper=None,
            is_defined=False,
            is_degenerate_zero_iqr=False,
            has_numerical_overflow=True,
            note="Unavailable due to float64 numerical overflow in IQR range (Q3 - Q1 exceeds float64 max).",
        )

    if len(arr) < 4:
        return IQRFences(
            q1=q1_f,
            q3=q3_f,
            iqr=iqr_f,
            lower=None,
            upper=None,
            is_defined=False,
            is_degenerate_zero_iqr=False,
            has_numerical_overflow=False,
            note="IQR outlier fences require at least 4 finite observations.",
        )

    if iqr_f == 0.0:
        return IQRFences(
            q1=q1_f,
            q3=q3_f,
            iqr=0.0,
            lower=None,
            upper=None,
            is_defined=False,
            is_degenerate_zero_iqr=True,
            has_numerical_overflow=False,
            note=(
                "Degenerate IQR (IQR = 0; Q1 == Q3). IQR outlier flagging/capping is "
                "disabled to avoid collapsing valid rare values."
            ),
        )

    lower_offset_val: float | None = None
    upper_offset_val: float | None = None

    if used_shifted and anchor_val is not None and q1_d_val is not None and q3_d_val is not None:
        # Compute fence offsets strictly in shifted d-space BEFORE adding anchor (EDA-046)
        with np.errstate(over="ignore", invalid="ignore"):
            lower_offset_val = float(q1_d_val - k * iqr_f)
            upper_offset_val = float(q3_d_val + k * iqr_f)
        if not (math.isfinite(lower_offset_val) and math.isfinite(upper_offset_val)):
            return IQRFences(
                q1=q1_f,
                q3=q3_f,
                iqr=iqr_f,
                lower=None,
                upper=None,
                is_defined=False,
                is_degenerate_zero_iqr=False,
                has_numerical_overflow=True,
                note="Unavailable due to float64 numerical overflow in IQR fence bounds.",
            )
        bounds = _inward_float64_fence_bounds(anchor_val, lower_offset_val, upper_offset_val)
        if bounds is None:
            return IQRFences(
                q1=q1_f,
                q3=q3_f,
                iqr=iqr_f,
                lower=None,
                upper=None,
                is_defined=False,
                is_degenerate_zero_iqr=False,
                has_numerical_overflow=True,
                note="Unavailable due to float64 numerical overflow in IQR fence bounds.",
            )
        lower, upper = bounds
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            lower = q1_f - k * iqr_f
            upper = q3_f + k * iqr_f
        if not (math.isfinite(lower) and math.isfinite(upper)):
            return IQRFences(
                q1=q1_f,
                q3=q3_f,
                iqr=iqr_f,
                lower=None,
                upper=None,
                is_defined=False,
                is_degenerate_zero_iqr=False,
                has_numerical_overflow=True,
                note="Unavailable due to float64 numerical overflow in IQR fence bounds.",
            )

    return IQRFences(
        q1=q1_f,
        q3=q3_f,
        iqr=iqr_f,
        lower=float(lower),
        upper=float(upper),
        is_defined=True,
        is_degenerate_zero_iqr=False,
        has_numerical_overflow=False,
        note=None,
        anchor=anchor_val,
        lower_offset=lower_offset_val,
        upper_offset=upper_offset_val,
    )


def compute_numeric_summary(
    series: pd.Series,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    skew_threshold: float = 1.0,
) -> NumericSummary:
    """
    Compute finite-sample summary statistics with strict mathematical undefined semantics
    (EDA-009), exact integer precision checks (EDA-011), shift-first centered/scaled
    accuracy for clustered large values (EDA-044), and overflow protection (EDA-040).
    Never returns `inf` or `nan` as a valid finite summary statistic.
    """
    k = validate_positive_finite_float(iqr_multiplier, "iqr_multiplier")
    z_lim = validate_positive_finite_float(z_threshold, "z_threshold")
    skew_lim = validate_positive_finite_float(skew_threshold, "skew_threshold")

    n_total = int(len(series))
    n_missing = int(series.isna().sum())
    finite, n_infinite = extract_finite_float_array(series, context="statistical summary")
    n_finite = int(len(finite))
    n_unique_finite = int(len(np.unique(finite))) if n_finite > 0 else 0

    fences = compute_iqr_fences(finite, multiplier=k)
    overflow_reasons: list[str] = []
    if fences.has_numerical_overflow and fences.note:
        overflow_reasons.append(fences.note)

    if n_finite == 0:
        return NumericSummary(
            n_total=n_total,
            n_missing=n_missing,
            n_infinite=n_infinite,
            n_finite=0,
            n_unique_finite=0,
            mean=None,
            median=None,
            std=None,
            min_val=None,
            max_val=None,
            iqr_fences=fences,
            skewness=None,
            skewness_note="Undefined (no finite observations).",
            iqr_outliers=0,
            z_outliers=0,
            combined_outliers=0,
            is_log1p_eligible=False,
            has_numerical_overflow=False,
            numerical_note=None,
        )

    min_val = float(np.min(finite))
    max_val = float(np.max(finite))

    # Shift-first centered & scaled representation (EDA-044 + EDA-040)
    w, scale, anchor, shift_mean, used_shifted = shift_and_scale_centered_1d(finite)

    # Mean and Median
    if is_constant_finite_array(finite):
        mean_val: float | None = float(finite[0])
        median_val: float | None = float(finite[0])
    elif used_shifted:
        with np.errstate(over="ignore", invalid="ignore"):
            mean_cand = anchor + shift_mean
            d_med = float(np.median(finite - anchor))
            median_cand = anchor + d_med
        mean_val = float(mean_cand) if math.isfinite(mean_cand) else None
        median_val = float(median_cand) if math.isfinite(median_cand) else None
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            mean_cand = shift_mean * scale
            median_cand = float(np.median(finite / scale)) * scale if scale > 0.0 else 0.0
        mean_val = float(mean_cand) if math.isfinite(mean_cand) else None
        median_val = float(median_cand) if math.isfinite(median_cand) else None

    if mean_val is None:
        overflow_reasons.append("Mean overflowed float64 range.")
    if median_val is None:
        overflow_reasons.append("Median overflowed float64 range.")

    # Standard deviation on centered-and-scaled `w` (zero cancellation, zero spurious overflow)
    if n_finite < 2:
        std_w: float | None = None
        std_val: float | None = None
    elif is_constant_finite_array(finite) or scale == 0.0:
        std_w = 0.0
        std_val = 0.0
    else:
        std_w = float(np.std(w, ddof=1))
        with np.errstate(over="ignore", invalid="ignore"):
            std_cand = std_w * scale
        if math.isfinite(std_cand):
            std_val = float(std_cand)
        else:
            std_val = None
            overflow_reasons.append("Standard deviation overflowed float64 range.")

    # Skewness is strictly shift- and scale-invariant: compute on centered-scaled `w` (EDA-044)
    skew_val: float | None = None
    skew_note: str | None = None
    if n_finite < 3:
        skew_note = "Undefined (adjusted skewness requires >= 3 finite observations)."
    elif is_constant_finite_array(finite) or std_w is None or std_w == 0.0:
        skew_note = "Undefined (zero variance / constant distribution)."
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            computed_skew = float(stats.skew(w, bias=False))
        if math.isfinite(computed_skew):
            # Eliminate signed -0.0 artifacts on exact symmetric distributions
            skew_val = 0.0 if computed_skew == 0.0 else computed_skew
        else:
            skew_note = "Unavailable (non-finite skewness)."
            overflow_reasons.append("Skewness produced a non-finite result.")

    # Outlier masks on finite values for exact set union (EDA-030, EDA-046)
    iqr_mask = compute_iqr_outlier_mask(finite, fences)

    # Z-scores are strictly shift- and scale-invariant: `w` is already centered (mean 0) and scaled
    z_mask = np.zeros(n_finite, dtype=bool)
    if n_finite >= 3 and std_w is not None and std_w > 0.0 and math.isfinite(std_w):
        with np.errstate(over="ignore", invalid="ignore"):
            z_scores = np.abs(w / std_w)
        if np.all(np.isfinite(z_scores)):
            z_mask = z_scores > z_lim
        else:
            overflow_reasons.append("Z-score computation produced non-finite values.")

    iqr_outliers = int(iqr_mask.sum())
    z_outliers = int(z_mask.sum())
    combined_outliers = int((iqr_mask | z_mask).sum())

    is_log1p_eligible = bool(
        skew_val is not None and skew_val >= skew_lim and min_val >= 0.0
    )

    has_overflow = len(overflow_reasons) > 0
    numerical_note = " ".join(overflow_reasons) if has_overflow else None

    return NumericSummary(
        n_total=n_total,
        n_missing=n_missing,
        n_infinite=n_infinite,
        n_finite=n_finite,
        n_unique_finite=n_unique_finite,
        mean=mean_val,
        median=median_val,
        std=std_val,
        min_val=min_val,
        max_val=max_val,
        iqr_fences=fences,
        skewness=skew_val,
        skewness_note=skew_note,
        iqr_outliers=iqr_outliers,
        z_outliers=z_outliers,
        combined_outliers=combined_outliers,
        is_log1p_eligible=is_log1p_eligible,
        has_numerical_overflow=has_overflow,
        numerical_note=numerical_note,
    )


def canonical_cell_key(val: Any) -> tuple[Any, ...]:
    """
    Dtype-safe canonical key for a single tabular cell (EDA-032, EDA-039).
    - Works seamlessly on Pandas nullable Int64, UInt64, Float64, boolean, category, string, and mixed object dtypes.
    - Never conflates missing values with literal sentinel strings (e.g. "__NA__").
    - Never silently merges distinct types (e.g., int 1 vs str "1" vs bool True).
    """
    if val is None or val is pd.NA:
        return ("NA",)
    if isinstance(val, (bool, np.bool_)):
        return ("bool", bool(val))
    if isinstance(val, (int, np.integer)):
        return ("int", int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isnan(fval):
            return ("NA",)
        if math.isinf(fval):
            return ("inf", 1 if fval > 0 else -1)
        if fval == 0.0:
            fval = 0.0
        return ("float", fval)
    if isinstance(val, str):
        return ("str", val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        if pd.isna(val):
            return ("NA",)
        return ("datetime", pd.Timestamp(val).value)
    try:
        if bool(pd.isna(val)):
            return ("NA",)
    except (TypeError, ValueError):
        pass
    return (type(val).__name__, repr(val))


TYPED_CATEGORY_PREFIXES: tuple[str, ...] = (
    "str:",
    "int:",
    "bool:",
    "float:",
    "inf:",
    "datetime:",
    "other:",
)


def encode_typed_category_token(val: Any) -> str:
    """
    Injective, reversible typed string encoding for non-null categorical values (EDA-021 / EDA-039 / EDA-043).

    Guarantees distinct Python types and literal sentinel strings never collide:
    - int 1           -> "int:1"
    - str "1"         -> "str:1"
    - bool True       -> "bool:True"
    - str "True"      -> "str:True"
    - str "int:1"     -> "str:int:1"
    - str "__OTHER__" -> "str:__OTHER__"
    """
    key = canonical_cell_key(val)
    tag = key[0]
    if tag == "NA":
        raise StatisticalValidationError("Missing values must remain NA, not encoded as category tokens.")
    if tag == "str":
        return f"str:{key[1]}"
    if tag == "int":
        return f"int:{key[1]}"
    if tag == "bool":
        return f"bool:{key[1]}"
    if tag == "float":
        return f"float:{repr(key[1])}"
    if tag == "inf":
        return "inf:+inf" if key[1] > 0 else "inf:-inf"
    if tag == "datetime":
        return f"datetime:{key[1]}"
    return f"other:{tag}:{key[1]}"


def decode_typed_category_token(token: str) -> Any:
    """Reverse `encode_typed_category_token()` for standard scalar category types."""
    if token.startswith("str:"):
        return token[4:]
    if token.startswith("int:"):
        return int(token[4:])
    if token.startswith("bool:"):
        return token[5:] == "True"
    if token.startswith("float:"):
        return float(token[6:])
    if token == "inf:+inf":
        return float("inf")
    if token == "inf:-inf":
        return float("-inf")
    if token.startswith("datetime:"):
        return pd.Timestamp(int(token[9:]))
    return token


def compute_row_keys(df: pd.DataFrame) -> list[tuple[tuple[Any, ...], ...]]:
    """
    Compute exact, dtype-safe, hashable equivalence keys for every row in a DataFrame.
    Safe across nullable Int64/UInt64/Float64/boolean, categorical, mixed-type, and missing-value columns.
    """
    if df.empty:
        return []
    col_arrays = [df[col].tolist() for col in df.columns]
    n_rows = len(df)
    n_cols = len(col_arrays)
    return [
        tuple(canonical_cell_key(col_arrays[c][r]) for c in range(n_cols))
        for r in range(n_rows)
    ]
