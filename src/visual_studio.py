"""
Interactive Plotly Visual Studio (EDA-M01-R3 / v0.2.3).
Uses centralized finite-value statistical definitions (`src.stats_core`), enforces exact
integer precision guards (`EDA-011`), minimum valid pair counts on correlation ranking
(`EDA-018`), shift-first centered/scaled Pearson correlation and OLS trendlines that preserve
full precision on clustered large values (`EDA-044`) while preventing overflow on extreme
magnitudes (`EDA-040`), and guards exploratory OLS scatter trendlines against self-regression
(`EDA-029`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from src.stats_core import (
    compute_numeric_summary,
    extract_finite_float_array,
    is_constant_finite_array,
    is_true_numeric_series,
    is_unsupported_numeric_series,
    shift_and_scale_centered_1d,
    to_float64_series,
    validate_positive_int,
)
from src.validation import ValidationError, validate_dataset_for_eda

_OLS_DISCLAIMER = (
    "Exploratory OLS fit assumes linearity, independent observations, and homoscedastic "
    "residuals; correlation does not imply causation."
)


def _finite_numeric_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return real numeric-only DataFrame (excluding booleans) with ±inf replaced by NaN."""
    validate_dataset_for_eda(df)
    cols: list[str] = []
    for col in df.columns:
        if is_unsupported_numeric_series(df[col]):
            raise ValidationError(
                f"Column '{col}' has unsupported complex numeric dtype '{df[col].dtype}'."
            )
        if is_true_numeric_series(df[col]):
            cols.append(col)
    if not cols:
        return pd.DataFrame(index=df.index)
    out = pd.DataFrame(
        {col: to_float64_series(df[col], context="visual studio numeric analysis") for col in cols},
        index=df.index,
    )
    return out.replace([np.inf, -np.inf], np.nan)


def _compute_pearson_corr_matrix(numeric_df: pd.DataFrame, min_pairs: int) -> pd.DataFrame:
    """
    Compute pairwise Pearson correlation matrix using centralized shift-first centering and
    scaling (`shift_and_scale_centered_1d`, EDA-044 / EDA-040).

    - Shifting by an exact observed anchor before scaling eliminates catastrophic cancellation
      on clustered large distributions (e.g., `[1e16, 1e16+2, 1e16+4, ...]`).
    - Wide-range fallback scaling prevents float64 covariance overflow on extreme magnitudes
      (e.g., `±1e308`).
    """
    cols = numeric_df.columns.tolist()
    m = len(cols)
    mat = np.full((m, m), np.nan, dtype=float)
    arrs = [numeric_df[col].to_numpy(dtype=float, na_value=np.nan) for col in cols]
    finite_masks = [np.isfinite(arr) for arr in arrs]

    for i in range(m):
        valid_i = arrs[i][finite_masks[i]]
        if len(valid_i) >= min_pairs and not is_constant_finite_array(valid_i):
            mat[i, i] = 1.0
        for j in range(i + 1, m):
            pair_mask = finite_masks[i] & finite_masks[j]
            if int(pair_mask.sum()) < min_pairs:
                continue
            a = arrs[i][pair_mask]
            b = arrs[j][pair_mask]
            if is_constant_finite_array(a) or is_constant_finite_array(b):
                continue
            wa, sa, _, _, _ = shift_and_scale_centered_1d(a)
            wb, sb, _, _, _ = shift_and_scale_centered_1d(b)
            if sa == 0.0 or sb == 0.0:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                norm_a = float(np.linalg.norm(wa))
                norm_b = float(np.linalg.norm(wb))
                denom = norm_a * norm_b
                if denom <= 0.0 or not math.isfinite(denom):
                    continue
                r = float(np.dot(wa, wb) / denom)
            if math.isfinite(r):
                r_clamped = max(-1.0, min(1.0, r))
                mat[i, j] = r_clamped
                mat[j, i] = r_clamped

    return pd.DataFrame(mat, index=cols, columns=cols)


def build_correlation_heatmap(
    df: pd.DataFrame,
    method: str = "pearson",
    min_pairs: int = 5,
) -> go.Figure:
    """Create an annotated interactive Plotly correlation matrix heatmap with min_pairs guard."""
    if method not in ("pearson", "spearman"):
        raise ValidationError(
            f"Unsupported correlation method '{method}'. Use 'pearson' or 'spearman'."
        )
    min_p = validate_positive_int(min_pairs, "min_pairs", minimum=3)

    numeric_df = _finite_numeric_dataframe(df)
    if method == "pearson":
        corr = _compute_pearson_corr_matrix(numeric_df, min_pairs=min_p).round(3)
    else:
        corr = numeric_df.corr(method="spearman", min_periods=min_p).round(3)

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale=[[0.0, "#B91C1C"], [0.5, "#F8FAFC"], [1.0, "#1D4ED8"]],
        zmin=-1.0,
        zmax=1.0,
        aspect="auto",
        title=f"{method.title()} Correlation Heatmap (min valid pairs n ≥ {min_p})",
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=40, t=55, b=40),
        coloraxis_colorbar=dict(title="r"),
        height=500,
    )
    return fig


def get_top_correlations(
    df: pd.DataFrame,
    method: str = "pearson",
    top_n: int = 8,
    min_pairs: int = 5,
) -> pd.DataFrame:
    """
    Return top unique feature pairs ordered by absolute correlation strength (EDA-018).
    Reports exact valid finite pair counts (`Valid Pairs (n)`) and excludes pairs with
    fewer than `min_pairs` valid observations so tiny-sample artifacts (e.g., n=2 -> r=1.0)
    are never ranked or labeled 'Strong'. Uses shift-first centered/scaled Pearson correlation
    to eliminate clustered-large-value cancellation and float64 overflow (EDA-044, EDA-040).
    """
    if method not in ("pearson", "spearman"):
        raise ValidationError(
            f"Unsupported correlation method '{method}'. Use 'pearson' or 'spearman'."
        )
    top_k = validate_positive_int(top_n, "top_n", minimum=1)
    min_p = validate_positive_int(min_pairs, "min_pairs", minimum=3)

    columns = ["Feature A", "Feature B", "Correlation", "Valid Pairs (n)", "Strength"]
    numeric_df = _finite_numeric_dataframe(df)
    if numeric_df.shape[1] < 2:
        return pd.DataFrame(columns=columns)

    if method == "pearson":
        corr = _compute_pearson_corr_matrix(numeric_df, min_pairs=min_p)
    else:
        corr = numeric_df.corr(method="spearman", min_periods=min_p)
    rows: list[dict[str, Any]] = []
    cols = corr.columns.tolist()

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            col_a, col_b = cols[i], cols[j]
            n_pairs = int((numeric_df[col_a].notna() & numeric_df[col_b].notna()).sum())
            if n_pairs < min_p:
                continue
            val = corr.iloc[i, j]
            if pd.isna(val) or not math.isfinite(float(val)):
                continue
            fval = float(val)
            abs_val = abs(fval)
            strength = (
                "Strong" if abs_val >= 0.7 else "Moderate" if abs_val >= 0.4 else "Weak"
            )
            rows.append({
                "Feature A": col_a,
                "Feature B": col_b,
                "Correlation": round(fval, 4),
                "Valid Pairs (n)": n_pairs,
                "Strength": strength,
            })

    if not rows:
        return pd.DataFrame(columns=columns)

    pairs_df = pd.DataFrame(rows)
    pairs_df["abs_corr"] = pairs_df["Correlation"].abs()
    pairs_df = pairs_df.sort_values(
        ["abs_corr", "Valid Pairs (n)"], ascending=[False, False]
    ).drop(columns=["abs_corr"])
    return pairs_df.head(top_k).reset_index(drop=True)


def build_distribution_histogram(
    df: pd.DataFrame,
    column: str,
    nbins: int = 24,
    show_box: bool = True,
) -> tuple[go.Figure, dict[str, Any]]:
    """
    Build a Plotly histogram with optional box marginal and mean/median lines.
    Uses centralized `compute_numeric_summary()` so undefined or overflowed statistics
    return `None` rather than `0.0` or `inf` (EDA-009, EDA-040).
    """
    validate_dataset_for_eda(df)
    if column not in df.columns:
        raise ValidationError(f"Column '{column}' does not exist in the dataset.")
    bins = validate_positive_int(nbins, "nbins", minimum=2)

    summary = compute_numeric_summary(df[column])
    finite, _ = extract_finite_float_array(df[column], context="distribution histogram")

    plot_df = pd.DataFrame({column: finite})
    fig = px.histogram(
        plot_df,
        x=column,
        nbins=bins,
        marginal="box" if show_box and len(finite) > 0 else None,
        color_discrete_sequence=["#1D4ED8"],
        opacity=0.85,
        title=f"Distribution of {column} (n = {summary.n_finite:,} finite)",
    )
    if summary.mean is not None and summary.median is not None:
        fig.add_vline(
            x=summary.mean,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Mean: {summary.mean:,.2f}",
            annotation_position="top right",
        )
        fig.add_vline(
            x=summary.median,
            line_dash="dot",
            line_color="#0F766E",
            annotation_text=f"Median: {summary.median:,.2f}",
            annotation_position="top left",
        )
    fig.update_layout(
        template="plotly_white",
        bargap=0.05,
        margin=dict(l=40, r=40, t=55, b=40),
        height=460,
    )

    stats_dict: dict[str, Any] = {
        "n_finite": summary.n_finite,
        "mean": summary.mean,
        "median": summary.median,
        "std": summary.std,
        "skewness": summary.skewness,
        "skewness_note": summary.skewness_note,
        "iqr": summary.iqr_fences.iqr,
        "is_degenerate_zero_iqr": summary.iqr_fences.is_degenerate_zero_iqr,
        "has_numerical_overflow": summary.has_numerical_overflow,
        "numerical_note": summary.numerical_note,
    }
    return fig, stats_dict


def build_scatter_with_trendline(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
) -> tuple[go.Figure, dict[str, Any] | None]:
    """
    Build an interactive Plotly scatter plot overlaid with an overflow-safe exploratory
    SciPy OLS linear trendline (EDA-029, EDA-040).
    - Omits trivial self-regression when `x_col == y_col`.
    - Omits OLS when fewer than 3 valid finite pairs exist, either axis is constant, or
      rescaled regression outputs are non-finite.
    - Reports valid pair count (`n_valid`) and an explicit OLS assumption/causality disclaimer.
    """
    validate_dataset_for_eda(df)
    if x_col not in df.columns or y_col not in df.columns:
        raise ValidationError(
            f"Selected scatter columns ({x_col!r}, {y_col!r}) must exist in dataset."
        )
    if is_unsupported_numeric_series(df[x_col]) or is_unsupported_numeric_series(df[y_col]):
        raise ValidationError("Complex numeric columns are not supported for scatter plots.")

    x_num = to_float64_series(df[x_col], context="scatter plot X axis")
    y_num = to_float64_series(df[y_col], context="scatter plot Y axis")
    valid_mask = np.isfinite(x_num.to_numpy(dtype=float, na_value=np.nan)) & np.isfinite(
        y_num.to_numpy(dtype=float, na_value=np.nan)
    )

    is_self_plot = x_col == y_col
    if is_self_plot:
        subset = pd.DataFrame({"__x": x_num.loc[valid_mask], "__y": y_num.loc[valid_mask]})
        x_plot_key, y_plot_key = "__x", "__y"
    else:
        subset = pd.DataFrame({x_col: x_num.loc[valid_mask], y_col: y_num.loc[valid_mask]})
        x_plot_key, y_plot_key = x_col, y_col

    if color_col and color_col in df.columns and color_col not in (x_plot_key, y_plot_key):
        subset[color_col] = df.loc[valid_mask, color_col].map(
            lambda v: "Missing" if pd.isna(v) else str(v)
        )

    n_valid = int(len(subset))
    title = (
        f"{y_col} vs. {x_col} (Self-Comparison — OLS Trendline Omitted, n = {n_valid:,})"
        if is_self_plot
        else f"{y_col} vs. {x_col} (Exploratory Scatter & OLS Fit, n = {n_valid:,})"
    )

    fig = px.scatter(
        subset,
        x=x_plot_key,
        y=y_plot_key,
        color=color_col if (color_col and color_col in subset.columns) else None,
        opacity=0.78,
        title=title,
        labels={x_plot_key: x_col, y_plot_key: y_col},
        color_discrete_sequence=["#1D4ED8", "#0F766E", "#D97706", "#7C3AED", "#DC2626"],
    )

    reg_stats: dict[str, Any] | None = None
    if not is_self_plot and n_valid >= 3:
        x_vals = subset[x_plot_key].to_numpy(dtype=float)
        y_vals = subset[y_plot_key].to_numpy(dtype=float)

        if not is_constant_finite_array(x_vals) and not is_constant_finite_array(y_vals):
            # Shift-first centered & scaled OLS eliminates catastrophic cancellation on
            # clustered large values (EDA-044) and prevents overflow on 1e308 scales (EDA-040).
            wx, sx, x_anchor, x_shift_mean, x_shifted = shift_and_scale_centered_1d(x_vals)
            wy, sy, y_anchor, y_shift_mean, y_shifted = shift_and_scale_centered_1d(y_vals)

            if sx > 0.0 and sy > 0.0:
                with np.errstate(over="ignore", invalid="ignore"):
                    lr = stats.linregress(wx, wy)
                    lr_slope = float(lr.slope)
                    lr_intercept = float(lr.intercept)
                    slope = lr_slope * (sy / sx)
                    x_mean = (x_anchor + x_shift_mean) if x_shifted else (x_shift_mean * sx)
                    y_mean = (y_anchor + y_shift_mean) if y_shifted else (y_shift_mean * sy)
                    intercept = y_mean - slope * x_mean
                    r_value = float(lr.rvalue)
                    r_squared = float(lr.rvalue ** 2)
                    p_value = float(lr.pvalue)
                    wx_line = np.linspace(float(wx.min()), float(wx.max()), 100)
                    wy_line = lr_slope * wx_line + lr_intercept
                    if x_shifted:
                        x_line = x_anchor + (x_shift_mean + sx * wx_line)
                    else:
                        x_line = (x_shift_mean + wx_line) * sx
                    if y_shifted:
                        y_line = y_anchor + (y_shift_mean + sy * wy_line)
                    else:
                        y_line = (y_shift_mean + wy_line) * sy

                if (
                    math.isfinite(slope)
                    and math.isfinite(intercept)
                    and math.isfinite(r_value)
                    and math.isfinite(r_squared)
                    and math.isfinite(p_value)
                    and np.all(np.isfinite(x_line))
                    and np.all(np.isfinite(y_line))
                ):
                    fig.add_trace(
                        go.Scatter(
                            x=x_line,
                            y=y_line,
                            mode="lines",
                            name=f"Exploratory OLS Fit (R² = {r_squared:.3f})",
                            line=dict(color="#0F172A", width=2.5, dash="solid"),
                        )
                    )
                    reg_stats = {
                        "n_valid": n_valid,
                        "slope": slope,
                        "intercept": intercept,
                        "r_value": r_value,
                        "r_squared": r_squared,
                        "p_value": p_value,
                        "disclaimer": _OLS_DISCLAIMER,
                    }

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=40, t=55, b=40),
        height=480,
    )
    return fig, reg_stats
