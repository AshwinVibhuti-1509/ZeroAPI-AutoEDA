"""
Plotly chart-theme adapter for ZeroAPI AutoEDA Studio 2.0 (Obsidian & Amethyst).

Applies presentation-only dark/light theme styling, typography, gridlines, legends,
and curated analytical palettes WITHOUT altering underlying trace data, bin boundaries,
axis tick labels, hover values, or statistical computations in `src/`.
"""

from __future__ import annotations

from typing import Literal

import plotly.graph_objects as go

from studio.theme import get_theme_tokens

ChartRole = Literal[
    "default",
    "correlation_heatmap",
    "distribution_histogram",
    "scatter_trendline",
    "comparison_histogram",
    "feature_importance",
    "confusion_matrix",
    "cv_folds",
    "oof_actual_pred",
    "oof_residuals",
]

# Legacy literal colors emitted by src/visual_studio.py and src/ml_sandbox.py
_LEGACY_PRIMARY_BLUE = "#1D4ED8"
_LEGACY_DARK_LINE = "#0F172A"
_LEGACY_MEAN_RED = "#DC2626"
_LEGACY_MEDIAN_TEAL = "#0F766E"


def style_plotly_figure(
    fig: go.Figure,
    theme_mode: str = "dark",
    role: ChartRole = "default",
    *,
    height: int | None = None,
) -> go.Figure:
    """
    Adapt a Plotly Figure on a fresh `go.Figure` wrapper for Obsidian Dark or
    Alabaster Light without modifying cached figures, underlying trace data arrays,
    or hover payloads.
    """
    fig = go.Figure(fig)
    t = get_theme_tokens(theme_mode)
    template_name = "plotly_dark" if t.mode == "dark" else "plotly_white"
    font_family = "Inter, Segoe UI, system-ui, sans-serif"

    # Preserve existing axis overrides (e.g., ordinal_intervals tickmode/tickvals/ticktext)
    existing_xaxis = fig.layout.xaxis.to_plotly_json() if fig.layout.xaxis else {}
    existing_yaxis = fig.layout.yaxis.to_plotly_json() if fig.layout.yaxis else {}

    xaxis_update = {
        **existing_xaxis,
        "gridcolor": t.grid_line,
        "zerolinecolor": t.border,
        "linecolor": t.border,
        "tickfont": {"color": t.text_secondary, "size": 11, "family": "JetBrains Mono, Consolas, monospace"},
        "title_font": {"color": t.text_primary, "size": 12, "family": font_family},
    }
    yaxis_update = {
        **existing_yaxis,
        "gridcolor": t.grid_line,
        "zerolinecolor": t.border,
        "linecolor": t.border,
        "tickfont": {"color": t.text_secondary, "size": 11, "family": "JetBrains Mono, Consolas, monospace"},
        "title_font": {"color": t.text_primary, "size": 12, "family": font_family},
    }

    existing_margin = fig.layout.margin.to_plotly_json() if fig.layout.margin else {}
    margin_update = {
        "l": existing_margin.get("l", 44),
        "r": existing_margin.get("r", 32),
        "t": max(48, existing_margin.get("t", 52)),
        "b": existing_margin.get("b", 40),
    }

    layout_kwargs = {
        "template": template_name,
        "paper_bgcolor": t.bg_surface,
        "plot_bgcolor": t.bg_primary,
        "colorway": list(t.categorical_palette),
        "font": {"color": t.text_primary, "family": font_family, "size": 12},
        "title_font": {"color": t.text_primary, "family": "Manrope, Segoe UI, sans-serif", "size": 14},
        "xaxis": xaxis_update,
        "yaxis": yaxis_update,
        "margin": margin_update,
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": t.border,
            "borderwidth": 0,
            "font": {"color": t.text_secondary, "size": 11},
        },
        "hoverlabel": {
            "bgcolor": t.bg_elevated,
            "bordercolor": t.accent_muted,
            "font": {"color": t.text_primary, "family": "JetBrains Mono, Consolas, monospace", "size": 11},
        },
    }
    if height is not None:
        layout_kwargs["height"] = height

    fig.update_layout(**layout_kwargs)

    # Role-specific restrained palette adaptation (purely visual; data arrays untouched)
    if role == "correlation_heatmap":
        fig.update_layout(
            coloraxis={
                "colorscale": [list(stop) for stop in t.heatmap_scale],
                "colorbar": {
                    "title": {"text": "r", "font": {"color": t.text_primary}},
                    "tickfont": {"color": t.text_secondary, "size": 11},
                },
            }
        )
    elif role == "confusion_matrix":
        fig.update_layout(
            coloraxis={
                "colorscale": [list(stop) for stop in t.sequential_scale],
                "colorbar": {
                    "tickfont": {"color": t.text_secondary, "size": 11},
                },
            }
        )
    elif role == "distribution_histogram":
        for trace in fig.data:
            if getattr(trace, "type", None) in ("histogram", "box"):
                trace.marker.color = t.accent
                if hasattr(trace, "line") and trace.type == "box":
                    trace.line.color = t.accent
        for shape in fig.layout.shapes or ():
            if getattr(shape, "line", None) is not None:
                c = getattr(shape.line, "color", None)
                if c == _LEGACY_MEAN_RED:
                    shape.line.color = t.rose
                elif c == _LEGACY_MEDIAN_TEAL:
                    shape.line.color = t.champagne
        for ann in fig.layout.annotations or ():
            text = str(getattr(ann, "text", ""))
            if text.startswith("Mean:"):
                ann.font = {"color": t.rose, "size": 11}
            elif text.startswith("Median:"):
                ann.font = {"color": t.champagne, "size": 11}
    elif role == "scatter_trendline":
        cat_idx = 0
        for trace in fig.data:
            mode = getattr(trace, "mode", "") or ""
            name = str(getattr(trace, "name", "") or "")
            if mode == "lines" and "OLS" in name:
                trace.line.color = t.champagne if t.mode == "dark" else t.text_primary
                trace.line.width = 2.5
            else:
                color = t.categorical_palette[cat_idx % len(t.categorical_palette)]
                trace.marker.color = color
                cat_idx += 1
    elif role == "feature_importance":
        for trace in fig.data:
            if getattr(trace, "type", None) == "bar":
                trace.marker.color = t.accent
    elif role == "oof_actual_pred":
        for trace in fig.data:
            mode = getattr(trace, "mode", "") or ""
            if mode == "lines":
                trace.line.color = t.champagne if t.mode == "dark" else t.text_primary
            else:
                trace.marker.color = t.accent
    elif role == "oof_residuals":
        for trace in fig.data:
            trace.marker.color = t.rose
    elif role == "cv_folds":
        for idx, trace in enumerate(fig.data):
            name = str(getattr(trace, "name", "") or "")
            if name.startswith("Dummy"):
                trace.line.color = t.chart_neutral
                trace.line.dash = "dot"
                trace.line.width = 2
            else:
                trace.line.color = t.categorical_palette[idx % len(t.categorical_palette)]
                trace.line.width = 2.4

    return fig
