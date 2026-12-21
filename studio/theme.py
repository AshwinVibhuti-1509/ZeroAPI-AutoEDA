"""
Obsidian & Amethyst design tokens and local CSS injection for AutoEDA Studio 2.0.

Zero external font imports, zero remote assets, and zero reliance on generated
Streamlit Emotion class names.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ThemeMode = Literal["dark", "light"]

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SVG_PATH = ASSETS_DIR / "logo.svg"
FAVICON_SVG_PATH = ASSETS_DIR / "favicon.svg"
STUDIO_CSS_PATH = ASSETS_DIR / "studio.css"


@dataclass(frozen=True)
class ThemeTokens:
    mode: ThemeMode
    label: str
    bg_primary: str
    bg_surface: str
    bg_elevated: str
    accent: str
    accent_muted: str
    text_primary: str
    text_secondary: str
    border: str
    rose: str
    champagne: str
    platinum: str
    success: str
    warning: str
    error: str
    grid_line: str
    chart_neutral: str
    categorical_palette: tuple[str, ...]
    heatmap_scale: tuple[tuple[float, str], ...]
    sequential_scale: tuple[tuple[float, str], ...]


DARK_TOKENS = ThemeTokens(
    mode="dark",
    label="Obsidian Dark",
    bg_primary="#100E17",
    bg_surface="#211B30",
    bg_elevated="#302641",
    accent="#B794F6",
    accent_muted="#78629B",
    text_primary="#F4F0FA",
    text_secondary="#A89BB8",
    border="#3B304B",
    rose="#E8A0BF",
    champagne="#D6BE91",
    platinum="#D4D4D8",
    success="#7BC4A6",
    warning="#D6BE91",
    error="#E87C99",
    grid_line="rgba(168, 155, 184, 0.14)",
    chart_neutral="#8E82A6",
    categorical_palette=("#B794F6", "#D6BE91", "#E8A0BF", "#7BC4A6", "#9AA5CE"),
    heatmap_scale=(
        (0.0, "#C95B7B"),
        (0.5, "#211B30"),
        (1.0, "#9F7AEA"),
    ),
    sequential_scale=(
        (0.0, "#1A1527"),
        (0.5, "#78629B"),
        (1.0, "#B794F6"),
    ),
)

LIGHT_TOKENS = ThemeTokens(
    mode="light",
    label="Alabaster Light",
    bg_primary="#F5F2F8",
    bg_surface="#FFFFFF",
    bg_elevated="#EAE3F2",
    accent="#7543B5",
    accent_muted="#906DC4",
    text_primary="#21182D",
    text_secondary="#71647F",
    border="#DCD3E7",
    rose="#B54878",
    champagne="#9A742D",
    platinum="#524863",
    success="#287558",
    warning="#9A6B1E",
    error="#B4234D",
    grid_line="rgba(113, 100, 127, 0.18)",
    chart_neutral="#71647F",
    categorical_palette=("#7543B5", "#9A742D", "#B54878", "#287558", "#4A5587"),
    heatmap_scale=(
        (0.0, "#B54878"),
        (0.5, "#F5F2F8"),
        (1.0, "#7543B5"),
    ),
    sequential_scale=(
        (0.0, "#F5F2F8"),
        (0.5, "#B794F6"),
        (1.0, "#5B3293"),
    ),
)


def get_theme_tokens(mode: str | None = "dark") -> ThemeTokens:
    """Return validated ThemeTokens for `'dark'` or `'light'` (defaults to dark)."""
    if isinstance(mode, str) and mode.strip().lower() == "light":
        return LIGHT_TOKENS
    return DARK_TOKENS


def read_svg_asset(path: Path) -> str:
    """Read a local SVG asset safely as UTF-8 text."""
    return path.read_text(encoding="utf-8").strip()


def build_theme_css(mode: str | None = "dark") -> str:
    """
    Build the complete Obsidian & Amethyst stylesheet for the requested mode.
    Sets `:root` CSS custom properties and appends the local `studio.css` layout rules.
    """
    t = get_theme_tokens(mode)
    color_scheme = "dark" if t.mode == "dark" else "light"
    vars_block = f"""
:root {{
  color-scheme: {color_scheme};
  --za-bg-primary: {t.bg_primary};
  --za-bg-surface: {t.bg_surface};
  --za-bg-elevated: {t.bg_elevated};
  --za-accent: {t.accent};
  --za-accent-muted: {t.accent_muted};
  --za-text-primary: {t.text_primary};
  --za-text-secondary: {t.text_secondary};
  --za-border: {t.border};
  --za-rose: {t.rose};
  --za-champagne: {t.champagne};
  --za-platinum: {t.platinum};
  --za-success: {t.success};
  --za-warning: {t.warning};
  --za-error: {t.error};
  --za-font-heading: 'Manrope', 'Bahnschrift', 'Segoe UI', system-ui, -apple-system, sans-serif;
  --za-font-sans: 'Inter', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  --za-font-mono: 'JetBrains Mono', 'Cascadia Mono', 'SFMono-Regular', Consolas, monospace;
  --primary-color: {t.accent};
  --background-color: {t.bg_primary};
  --secondary-background-color: {t.bg_surface};
  --text-color: {t.text_primary};
}}
"""
    base_css = STUDIO_CSS_PATH.read_text(encoding="utf-8")
    return f"<style>\n{vars_block}\n{base_css}\n</style>"
