"""
AutoEDA Studio 2.0 (Amethyst Edition) UI, Theme, Runtime-Policy, and Chart-Adapter Tests.

Covers:
- Workspace navigation across all six workspaces
- Dataset replacement & session-state preservation
- Dark and light appearance transitions without triggering ML training
- Explicit, fail-safe Local vs. Hosted Demo runtime disclosure and upload restrictions
- Chart-theme adapter data preservation (bin boundaries, arrays, hovertemplates)
- Report/CSV export behavior without unexpected model training
- Zero remote assets and zero fragile generated Streamlit CSS class selectors
"""

from __future__ import annotations

from pathlib import Path
import re
from unittest import mock

import numpy as np
import pytest

from src.data_loader import load_sample_dataset
from src.visual_studio import (
    build_correlation_heatmap,
    build_distribution_histogram,
    build_scatter_with_trendline,
)
from studio.charts import style_plotly_figure
from studio.runtime import (
    HOSTED_DEFAULT_MEMORY_BUDGET_MIB,
    RUNTIME_ENV_VAR,
    is_upload_permitted,
    resolve_runtime_policy,
)
from studio.theme import (
    DARK_TOKENS,
    FAVICON_SVG_PATH,
    LIGHT_TOKENS,
    LOGO_SVG_PATH,
    STUDIO_CSS_PATH,
    build_theme_css,
    get_theme_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(REPO_ROOT / "app.py")

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def test_runtime_policy_explicit_and_fail_safe() -> None:
    # Unset or empty defaults fail-safely to Hosted Demo Mode
    p_default = resolve_runtime_policy({})
    assert p_default.is_hosted and not p_default.is_local
    assert p_default.badge_label == "HOSTED DEMO"
    assert not is_upload_permitted(p_default, "dataset")
    assert not is_upload_permitted(p_default, "recipe")
    assert "remote hosting server" in p_default.privacy_disclosure.lower()
    assert "not on your local device" in p_default.privacy_disclosure.lower()
    assert p_default.recommended_budget_mib == HOSTED_DEFAULT_MEMORY_BUDGET_MIB

    # Explicit hosted
    p_hosted = resolve_runtime_policy({RUNTIME_ENV_VAR: "hosted"})
    assert p_hosted.is_hosted and p_hosted.config_warning is None

    # Invalid value falls back fail-safely to hosted with warning
    p_invalid = resolve_runtime_policy({RUNTIME_ENV_VAR: "unknown-mode"})
    assert p_invalid.is_hosted
    assert p_invalid.config_warning is not None
    assert not is_upload_permitted(p_invalid, "dataset")

    # Explicit local
    p_local = resolve_runtime_policy({RUNTIME_ENV_VAR: "LOCAL"})
    assert p_local.is_local and not p_local.is_hosted
    assert p_local.badge_label == "LOCAL MODE"
    assert is_upload_permitted(p_local, "dataset")
    assert is_upload_permitted(p_local, "recipe")
    assert "local python application" in p_local.privacy_disclosure.lower()
    assert p_local.recommended_budget_mib is None


def test_theme_tokens_assets_and_zero_remote_urls() -> None:
    assert DARK_TOKENS.bg_primary == "#100E17"
    assert DARK_TOKENS.bg_surface == "#211B30"
    assert DARK_TOKENS.bg_elevated == "#302641"
    assert DARK_TOKENS.accent == "#B794F6"
    assert LIGHT_TOKENS.bg_primary == "#F5F2F8"
    assert LIGHT_TOKENS.bg_surface == "#FFFFFF"
    assert LIGHT_TOKENS.bg_elevated == "#EAE3F2"
    assert LIGHT_TOKENS.accent == "#7543B5"
    assert get_theme_tokens("light").mode == "light"
    assert get_theme_tokens("dark").mode == "dark"

    for asset in (LOGO_SVG_PATH, FAVICON_SVG_PATH, STUDIO_CSS_PATH):
        assert asset.is_file(), f"Missing asset: {asset}"
        text = asset.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in text and "https://" not in text, f"Remote URL in {asset.name}"
        assert "@import" not in text

    css_text = STUDIO_CSS_PATH.read_text(encoding="utf-8")
    assert not re.search(r"\.st-emotion-cache", css_text), "Fragile Emotion CSS class selector found"
    assert "prefers-reduced-motion" in css_text

    dark_css = build_theme_css("dark")
    light_css = build_theme_css("light")
    assert "#100E17" in dark_css and "#B794F6" in dark_css
    assert "#F5F2F8" in light_css and "#7543B5" in light_css


def test_chart_theme_adapter_preserves_underlying_data_and_hover() -> None:
    df = load_sample_dataset("Metro Housing Market", seed=42)

    raw_corr = build_correlation_heatmap(df, method="pearson", min_pairs=5)
    dark_corr = style_plotly_figure(raw_corr, "dark", "correlation_heatmap")
    light_corr = style_plotly_figure(raw_corr, "light", "correlation_heatmap")
    assert np.array_equal(raw_corr.data[0].z, dark_corr.data[0].z, equal_nan=True)
    assert np.array_equal(raw_corr.data[0].z, light_corr.data[0].z, equal_nan=True)
    assert list(raw_corr.data[0].x) == list(dark_corr.data[0].x)
    assert dark_corr.layout.paper_bgcolor == DARK_TOKENS.bg_surface
    assert light_corr.layout.paper_bgcolor == LIGHT_TOKENS.bg_surface

    raw_hist, _ = build_distribution_histogram(df, "sqft_living", nbins=20, show_box=True)
    styled_hist = style_plotly_figure(raw_hist, "dark", "distribution_histogram")
    assert len(raw_hist.data) == len(styled_hist.data)
    for orig_tr, new_tr in zip(raw_hist.data, styled_hist.data):
        assert np.array_equal(orig_tr.x, new_tr.x, equal_nan=True)

    raw_scatter, reg = build_scatter_with_trendline(df, "sqft_living", "sale_price", color_col="district")
    assert reg is not None
    styled_scatter = style_plotly_figure(raw_scatter, "light", "scatter_trendline")
    assert len(raw_scatter.data) == len(styled_scatter.data)
    for orig_tr, new_tr in zip(raw_scatter.data, styled_scatter.data):
        assert np.array_equal(orig_tr.x, new_tr.x, equal_nan=True)
        assert np.array_equal(orig_tr.y, new_tr.y, equal_nan=True)


def test_navigation_all_six_workspaces_and_theme_toggle_without_training(monkeypatch) -> None:
    monkeypatch.setenv(RUNTIME_ENV_VAR, "hosted")
    with (
        mock.patch("src.model_evaluation._fit_and_predict_single_split") as cv_fit,
        mock.patch("src.ml_sandbox.train_baseline_model") as base_train,
    ):
        at = streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=120)
        at.run()
        assert not at.exception, at.exception

        workspaces = [
            "Data Health Report",
            "Transformation History",
            "Dataset Comparison & Reports",
            "Interactive Visual Studio",
            "Baseline ML Sandbox",
            "Model Evaluation Laboratory",
        ]
        for ws in workspaces:
            at.sidebar.radio[0].set_value(ws).run()
            assert not at.exception, f"Exception in workspace {ws}: {at.exception}"

        # Toggle Appearance from dark to light and back without training
        at.sidebar.selectbox[1].set_value("light").run()
        assert not at.exception, at.exception
        assert at.session_state["studio_theme"] == "light"

        at.sidebar.selectbox[1].set_value("dark").run()
        assert not at.exception, at.exception
        assert at.session_state["studio_theme"] == "dark"

        cv_fit.assert_not_called()
        base_train.assert_not_called()


def test_hosted_vs_local_upload_restrictions_and_disclosures(monkeypatch) -> None:
    # Hosted mode: uploads disabled, remote-server disclosure present, never claims 100% local
    monkeypatch.setenv(RUNTIME_ENV_VAR, "hosted")
    at_hosted = streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=120)
    at_hosted.run()
    assert not at_hosted.exception, at_hosted.exception
    hosted_sidebar_text = " ".join(c.value for c in at_hosted.sidebar.caption) + " ".join(
        m.value for m in at_hosted.sidebar.markdown
    )
    assert "HOSTED DEMO" in hosted_sidebar_text
    assert "100% Local" not in hosted_sidebar_text
    assert "remote hosting server" in hosted_sidebar_text.lower()
    assert len(at_hosted.sidebar.get("file_uploader")) == 0

    at_hosted.sidebar.radio[0].set_value("Transformation History").run()
    assert not at_hosted.exception, at_hosted.exception
    assert len(at_hosted.get("file_uploader")) == 0

    # Local mode: uploads enabled, local workstation disclosure present
    monkeypatch.setenv(RUNTIME_ENV_VAR, "local")
    at_local = streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=120)
    at_local.run()
    assert not at_local.exception, at_local.exception
    local_sidebar_text = " ".join(c.value for c in at_local.sidebar.caption) + " ".join(
        m.value for m in at_local.sidebar.markdown
    )
    assert "LOCAL MODE" in local_sidebar_text
    assert len(at_local.sidebar.get("file_uploader")) == 1

    at_local.sidebar.radio[0].set_value("Transformation History").run()
    assert not at_local.exception, at_local.exception
    assert len(at_local.sidebar.get("file_uploader")) == 1
    assert len(at_local.main.get("file_uploader")) == 1


def test_cleaning_session_preservation_and_exports_without_training(monkeypatch) -> None:
    monkeypatch.setenv(RUNTIME_ENV_VAR, "hosted")
    with (
        mock.patch("src.model_evaluation._fit_and_predict_single_split") as cv_fit,
        mock.patch("src.ml_sandbox.train_baseline_model") as base_train,
    ):
        at = streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=120)
        at.run()
        assert not at.exception, at.exception

        # Run Safe Exploratory Clean on Metro Housing Market
        safe_btn = next(b for b in at.button if b.label == "Run Safe Exploratory Clean")
        safe_btn.click().run()
        assert not at.exception, at.exception
        assert len(at.session_state["tx_session"].active_records) == 1
        fp_after_clean = at.session_state["tx_session"].current_fingerprint

        # Navigate to Comparison & Reports — state preserved, download buttons present
        at.sidebar.radio[0].set_value("Dataset Comparison & Reports").run()
        assert not at.exception, at.exception
        assert at.session_state["tx_session"].current_fingerprint == fp_after_clean
        assert len(at.get("download_button")) >= 2

        # Switch dataset to SaaS Customer Churn
        at.sidebar.selectbox[0].set_value("SaaS Customer Churn")
        at.sidebar.button[0].click().run()
        assert not at.exception, at.exception
        assert at.session_state["dataset_name"] == "SaaS Customer Churn (Sample)"
        assert len(at.session_state["tx_session"].active_records) == 0

        cv_fit.assert_not_called()
        base_train.assert_not_called()
