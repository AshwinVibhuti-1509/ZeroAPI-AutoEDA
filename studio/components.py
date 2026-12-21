"""
Reusable HTML/Markdown workstation UI components for AutoEDA Studio 2.0.

All dynamic strings are HTML-escaped via `html.escape(..., quote=True)` before
rendering so arbitrary dataset column names or values cannot inject markup.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
from typing import Sequence

import streamlit as st


@dataclass(frozen=True)
class KPICardSpec:
    label: str
    value: str
    subtitle: str | None = None
    tone: str = "neutral"  # neutral | accent | rose | champagne


def esc(value: object) -> str:
    """Escape any value for safe HTML rendering."""
    return html.escape(str(value), quote=True)


def render_workspace_header(
    *,
    eyebrow: str,
    title: str,
    description: str,
    dataset_name: str,
    rows: int,
    cols: int,
    fingerprint_abbr: str,
    extra_chips: Sequence[tuple[str, str]] = (),
) -> None:
    """Render compact top workstation header with dataset identity and dimension pills."""
    chips_html = [
        f'<span class="za-chip za-chip-accent">{esc(dataset_name)}</span>',
        f'<span class="za-chip">{rows:,} rows &times; {cols:,} cols</span>',
        f'<span class="za-chip za-chip-muted">FP {esc(fingerprint_abbr)}</span>',
    ]
    for label, tone in extra_chips:
        cls = f"za-chip za-chip-{esc(tone)}" if tone != "neutral" else "za-chip za-chip-muted"
        chips_html.append(f'<span class="{cls}">{esc(label)}</span>')

    markup = (
        '<div class="za-ws-header">'
        '<div>'
        f'<div class="za-ws-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="za-ws-title">{esc(title)}</div>'
        f'<div class="za-ws-desc">{esc(description)}</div>'
        '</div>'
        f'<div class="za-ws-chips">{"".join(chips_html)}</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render a compact, consistent analytical section divider."""
    sub_html = f'<div class="za-sec-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="za-sec-head"><div class="za-sec-title">{esc(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: Sequence[KPICardSpec]) -> None:
    """Render a responsive analytical KPI card grid."""
    items = []
    for card in cards:
        sub_html = f'<div class="za-kpi-sub">{esc(card.subtitle)}</div>' if card.subtitle else ""
        items.append(
            f'<div class="za-kpi-card" data-tone="{esc(card.tone)}">'
            f'<div class="za-kpi-label">{esc(card.label)}</div>'
            f'<div class="za-kpi-value">{esc(card.value)}</div>'
            f'{sub_html}'
            '</div>'
        )
    st.markdown(f'<div class="za-kpi-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def render_status_banner(title: str, body: str, *, tone: str = "neutral") -> None:
    """Render a restrained semantic banner (neutral | warning | rose | holdout)."""
    st.markdown(
        f'<div class="za-banner" data-tone="{esc(tone)}">'
        f'<strong>{esc(title)}:</strong> {esc(body)}'
        '</div>',
        unsafe_allow_html=True,
    )


def render_compact_bar_panel(
    title: str,
    rows: Sequence[tuple[str, float, str]],
    *,
    tone: str = "accent",
    empty_message: str = "No non-zero items.",
) -> None:
    """
    Render compact horizontal proportion bars derived strictly from existing computed metrics.
    Each item in `rows` is `(label, pct_0_to_100, display_value)`.
    """
    if not rows:
        st.markdown(
            f'<div class="za-mini-panel"><div class="za-mini-panel-title">{esc(title)}</div>'
            f'<div class="za-kpi-sub">{esc(empty_message)}</div></div>',
            unsafe_allow_html=True,
        )
        return

    bar_items = []
    for label, pct, val_label in rows:
        clamped = max(0.0, min(100.0, float(pct)))
        bar_items.append(
            '<div class="za-bar-row">'
            f'<div class="za-bar-name" title="{esc(label)}">{esc(label)}</div>'
            f'<div class="za-bar-track"><div class="za-bar-fill" data-tone="{esc(tone)}" '
            f'style="width: {clamped:.1f}%"></div></div>'
            f'<div class="za-bar-val">{esc(val_label)}</div>'
            '</div>'
        )
    st.markdown(
        f'<div class="za-mini-panel"><div class="za-mini-panel-title">{esc(title)}</div>'
        f'{"".join(bar_items)}</div>',
        unsafe_allow_html=True,
    )


def render_timeline_cards(
    items: Sequence[dict[str, str | int | bool]],
) -> None:
    """Render structured transformation provenance timeline cards."""
    cards = []
    for it in items:
        active_attr = "true" if it.get("active", True) else "false"
        cards.append(
            f'<div class="za-tl-item" data-active="{active_attr}">'
            f'<div class="za-tl-step">STEP {esc(it["step"])}</div>'
            '<div class="za-tl-main">'
            f'<div class="za-tl-op">{esc(it["operation"])} &middot; {esc(it["status"])}</div>'
            f'<div class="za-tl-meta">{esc(it["detail"])}</div>'
            '</div>'
            f'<div class="za-tl-fp">{esc(it["fp_transition"])}</div>'
            '</div>'
        )
    st.markdown(f'<div class="za-timeline">{"".join(cards)}</div>', unsafe_allow_html=True)
