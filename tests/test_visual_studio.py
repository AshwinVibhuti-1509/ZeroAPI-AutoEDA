"""Unit and regression tests for src/visual_studio.py (EDA-M01-R3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.visual_studio import (
    build_correlation_heatmap,
    build_distribution_histogram,
    build_scatter_with_trendline,
    get_top_correlations,
)
from src.validation import ValidationError


def test_two_observation_correlation_is_excluded_and_valid_pairs_reported() -> None:
    # EDA-018: 2-observation overlap produces trivial r=1.0 and MUST NOT be ranked as Strong
    df = pd.DataFrame({
        "sparse_a": [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "sparse_b": [10.0, 20.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "dense_x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "dense_y": [2.0, 4.1, 5.9, 8.2, 9.8, 12.1, 14.0, 16.2],
    })

    top = get_top_correlations(df, method="pearson", top_n=8, min_pairs=5)
    assert "Valid Pairs (n)" in top.columns
    assert len(top) == 1
    assert set([top.loc[0, "Feature A"], top.loc[0, "Feature B"]]) == {"dense_x", "dense_y"}
    assert int(top.loc[0, "Valid Pairs (n)"]) == 8

    # Heatmap also respects min_pairs
    fig = build_correlation_heatmap(df, method="pearson", min_pairs=5)
    assert fig is not None


def test_histogram_stats_use_centralized_undefined_semantics() -> None:
    # EDA-009: Constant -> skewness None; Single -> std/skewness None; Empty -> all None
    df = pd.DataFrame({
        "const_col": [5.0, 5.0, 5.0, 5.0, 5.0],
        "single_col": [10.0, np.nan, np.nan, np.nan, np.nan],
        "empty_col": [np.nan, np.nan, np.nan, np.nan, np.nan],
    })

    _, const_stats = build_distribution_histogram(df, "const_col")
    assert const_stats["std"] == 0.0
    assert const_stats["skewness"] is None

    _, single_stats = build_distribution_histogram(df, "single_col")
    assert single_stats["mean"] == 10.0
    assert single_stats["std"] is None
    assert single_stats["skewness"] is None

    _, empty_stats = build_distribution_histogram(df, "empty_col")
    assert empty_stats["mean"] is None
    assert empty_stats["median"] is None
    assert empty_stats["std"] is None
    assert empty_stats["skewness"] is None
    assert empty_stats["iqr"] is None


def test_scatter_self_comparison_omits_trivial_ols_trendline() -> None:
    # EDA-029: x_col == y_col must NOT fit trivial R²=1.0 self-regression
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 4.0, 5.0, 8.0, 10.0]})
    fig, reg_stats = build_scatter_with_trendline(df, x_col="a", y_col="a")
    assert fig is not None
    assert reg_stats is None


def test_scatter_valid_ols_reports_n_valid_and_assumption_disclaimer() -> None:
    # EDA-029: Valid scatter OLS returns n_valid and explicit assumption/causality disclaimer
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
        "y": [2.1, 3.9, 6.2, 8.0, 9.9, 12.0],
    })
    fig, reg_stats = build_scatter_with_trendline(df, x_col="x", y_col="y")
    assert fig is not None
    assert reg_stats is not None
    assert reg_stats["n_valid"] == 5
    assert "causation" in reg_stats["disclaimer"].lower()
    assert reg_stats["r_squared"] > 0.98


def test_scatter_constant_axis_omits_ols_trendline() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y_const": [7.0, 7.0, 7.0, 7.0]})
    _, reg_stats = build_scatter_with_trendline(df, x_col="x", y_col="y_const")
    assert reg_stats is None


def test_correlation_and_scatter_handle_extreme_magnitudes_without_overflow() -> None:
    # EDA-040: 1e308-scale columns compute finite correlation and finite rescaled OLS fit
    df = pd.DataFrame({
        "x_big": [1e308, 0.5e308, 0.0, -0.5e308, -1e308],
        "y_big": [0.8e308, 0.4e308, 0.0, -0.4e308, -0.8e308],
    })
    top = get_top_correlations(df, method="pearson", top_n=5, min_pairs=5)
    assert len(top) == 1
    assert np.isclose(top.loc[0, "Correlation"], 1.0)

    _, reg_stats = build_scatter_with_trendline(df, x_col="x_big", y_col="y_big")
    assert reg_stats is not None
    assert np.isclose(reg_stats["r_squared"], 1.0)
    assert np.isclose(reg_stats["slope"], 0.8)
    assert np.isfinite(reg_stats["intercept"])


def test_visual_studio_rejects_high_precision_int64_lossy_conversion() -> None:
    # EDA-011: > 2^53 Int64 rejected cleanly rather than silently rounded
    df = pd.DataFrame({
        "big_a": pd.Series([2**53 + 10, 2**53 + 11, 2**53 + 12, 2**53 + 13, 2**53 + 14], dtype="Int64"),
        "big_b": pd.Series([1, 2, 3, 4, 5], dtype="Int64"),
    })
    with pytest.raises(ValidationError, match="precision"):
        get_top_correlations(df, method="pearson", min_pairs=5)


def test_visual_studio_rejects_invalid_method_and_min_pairs() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 3.0, 4.0, 5.0, 6.0]})
    with pytest.raises(ValidationError):
        get_top_correlations(df, method="kendall")
    with pytest.raises(ValidationError):
        get_top_correlations(df, min_pairs=2)


def test_eda_044_pearson_and_scatter_ols_accuracy_on_clustered_large_values() -> None:
    # EDA-044: Clustered large values near 1e16 must preserve exact correlation and OLS slope
    df = pd.DataFrame({
        "x_large": [1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0, 1e16 + 8.0],
        "y_lin": [10.0, 14.0, 18.0, 22.0, 26.0],
    })
    top = get_top_correlations(df, method="pearson", top_n=5, min_pairs=5)
    assert len(top) == 1
    assert np.isclose(top.loc[0, "Correlation"], 1.0, rtol=1e-12, atol=1e-12)

    _, reg_stats = build_scatter_with_trendline(df, x_col="x_large", y_col="y_lin")
    assert reg_stats is not None
    assert np.isclose(reg_stats["r_value"], 1.0, rtol=1e-12, atol=1e-12)
    assert np.isclose(reg_stats["r_squared"], 1.0, rtol=1e-12, atol=1e-12)
    assert np.isclose(reg_stats["slope"], 2.0, rtol=1e-12, atol=1e-12)
    assert np.isfinite(reg_stats["intercept"])

    # Translation invariance check
    df_base = pd.DataFrame({
        "x": [0.0, 2.0, 4.0, 6.0, 8.0],
        "y": [10.0, 14.0, 18.0, 22.0, 26.0],
    })
    _, base_stats = build_scatter_with_trendline(df_base, x_col="x", y_col="y")
    assert base_stats is not None
    assert np.isclose(reg_stats["slope"], base_stats["slope"], rtol=1e-12, atol=1e-12)
    assert np.isclose(reg_stats["r_squared"], base_stats["r_squared"], rtol=1e-12, atol=1e-12)

