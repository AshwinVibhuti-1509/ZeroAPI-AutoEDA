# ZeroAPI AutoEDA Studio 2.0 (Amethyst Edition) — Operator & Deployment Guide

Presentation edition: **AutoEDA Studio 2.0 RC1**  
Application version: **1.0.0-rc.1** (`src/version.py`, unchanged)  
Transformation engine: **0.3.4-dev** (`src/transformation_recipe.py`, unchanged)

## 1. Visual & Architecture Overview

Studio 2.0 transforms the presentation layer while keeping every computational module under `src/` byte-for-byte identical to the accepted `1.0.0-rc.1` baseline.

- **Palette**: Obsidian & Amethyst (60–30–10 hierarchy) with coordinated **Obsidian Dark** (default) and **Alabaster Light** themes via CSS custom properties in `studio/theme.py` and `studio/assets/studio.css`.
- **Assets**: Local minimalist geometric SVG logo (`studio/assets/logo.svg`) and favicon (`studio/assets/favicon.svg`), plus local sans-serif/monospace font stacks with `tabular-nums`. Zero external font or CDN requests.
- **Chart Adapter**: `studio/charts.py` applies theme-aware layouts and sequential/diverging/categorical palettes without altering trace data, bin boundaries, or statistical outputs.

## 2. Explicit Runtime Mode Policy (`ZEROAPI_AUTOEDA_RUNTIME_MODE`)

Runtime presentation and upload permissions are controlled explicitly by `ZEROAPI_AUTOEDA_RUNTIME_MODE` (defined in `studio/runtime.py`) — never by hostname guessing.

| Setting | Mode | Data & Recipe Uploads | Execution Disclosure | Config Profile |
|---|---|---|---|---|
| `local` | Local Workstation | Enabled (`.csv`, `.xlsx`, `.json`) | Local Python app on `127.0.0.1` | `.streamlit/config.local.toml` / `run_app.ps1` / `run_app.sh` |
| `hosted` (or unset) | Hosted Demo | Disabled | Remote hosting server (synthetic datasets only) | `.streamlit/config.toml` |

- Unset or unrecognized values fail safe to **Hosted Demo Mode** so a public deployment never falsely claims local visitor-device execution or accepts arbitrary file uploads.
- In Hosted Demo Mode, if `ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB` is not explicitly configured, the application sets a conservative default ceiling of **512 MiB** for `ResourceBudget` preflight checks without altering any scientific algorithm.

## 3. Running Locally vs. Hosted Deployment

### Local Workstation Mode
Use the provided launchers (which bind `127.0.0.1`, disable Streamlit telemetry, and set `ZEROAPI_AUTOEDA_RUNTIME_MODE=local`):
- Windows PowerShell: `.\run_app.ps1`
- POSIX shell: `./run_app.sh`

Or copy `.streamlit/config.local.toml` over `.streamlit/config.toml` and launch with:
```sh
ZEROAPI_AUTOEDA_RUNTIME_MODE=local streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

### Hosted Demo Mode (Streamlit Community Cloud)
Deploy from the `studio-v2` (or `cloud-demo`) branch directly:
- `.streamlit/config.toml` keeps `gatherUsageStats = false`, `headless = true`, and omits `server.address` so the container proxy can bind cleanly.
- `ZEROAPI_AUTOEDA_RUNTIME_MODE` defaults fail-safely to `hosted`.

## 4. Workspaces

- **ANALYTICS**: Data Health, Transformation History, Dataset Comparison, Visual Studio
- **MACHINE LEARNING**: Baseline Sandbox, Evaluation Laboratory (strictly isolated on immutable `df_original`)
- **DATA MANAGEMENT**: Built-in synthetic dataset selector, upload controls (local mode only), working CSV exports
- **SYSTEM**: Appearance (`Obsidian Dark` / `Alabaster Light`), Runtime information, Documentation
