# ZeroAPI AutoEDA Studio 2.0 RC1 (Amethyst Edition) — Release & Verification Report

## 1. Release Summary & Branch Provenance

- **Target Presentation Edition**: `AutoEDA Studio 2.0 RC1`
- **Application Version**: `1.0.0-rc.1` (`src/version.py`, unchanged)
- **Transformation Engine / Protocol Versions**: Engine `0.3.4-dev`, Fingerprint Schema `v3`, Recipe Schema `v2`, Operation Schema `v2`, Comparison Schema `v1`, Quality Report Schema `v1`, Evaluation Protocol `v1`, Experiment Report Schema `v1` (all unchanged).
- **Authoritative Baseline Checkpoints**:
  - `main`: `3f00bf5` (*Publish ZeroAPI AutoEDA 1.0.0 RC1*, preserved unmodified)
  - `cloud-demo`: `3ab2d88` (*Prepare Streamlit Cloud deployment*, preserved unmodified)
  - `studio-v2`: Branched from `cloud-demo` (`3ab2d88`) with sequential checkpoints for ST-M01, ST-M02, and ST-M03.

## 2. Changed-File Inventory (vs. `cloud-demo` `3ab2d88`)

### Modified Files
- `app.py` — Workstation layout, grouped sidebar (`ANALYTICS`, `MACHINE LEARNING`, `DATA MANAGEMENT`, `SYSTEM`), Obsidian & Amethyst theme injection, runtime-mode gating, and complete redesign of all six workspaces.
- `.streamlit/config.toml` — Hosted/cloud-demo configuration updated with Obsidian Dark `[theme]` defaults, `gatherUsageStats = false`, `headless = true`, and no `address` pin for container binding.
- `run_app.ps1` / `run_app.sh` — Local launchers explicitly setting `ZEROAPI_AUTOEDA_RUNTIME_MODE=local` while preserving `--server.address 127.0.0.1` and `--browser.gatherUsageStats false`.
- `tests/test_zero_api_compliance.py` — Extended source compliance checks to `studio/*.py` and separated strict localhost validation (`.streamlit/config.local.toml`) from hosted-profile validation (`.streamlit/config.toml`).
- `tests/test_release_engineering.py` — Preserved local launcher and `.streamlit/config.local.toml` localhost assertions while adding explicit hosted-profile checks for `.streamlit/config.toml`.

### New Files
- `.streamlit/config.local.toml` — Local workstation profile enforcing `server.address = "127.0.0.1"` and `browser.gatherUsageStats = false`.
- `studio/__init__.py` — Studio edition and theme identifiers.
- `studio/runtime.py` — Explicit, fail-safe `ZEROAPI_AUTOEDA_RUNTIME_MODE` policy (`local` vs. `hosted`, defaulting fail-safely to `hosted` when unset or invalid).
- `studio/theme.py` — Obsidian Dark (`#100E17` / `#211B30` / `#302641` / `#B794F6`) and Alabaster Light (`#F5F2F8` / `#FFFFFF` / `#EAE3F2` / `#7543B5`) tokens and stylesheet builder.
- `studio/assets/studio.css` — Local semantic-attribute CSS stylesheet (zero external URLs, zero generated Emotion class selectors, `prefers-reduced-motion` support, `:focus-visible` keyboard outlines).
- `studio/assets/logo.svg` / `studio/assets/favicon.svg` — Original minimalist geometric SVG brand assets.
- `studio/charts.py` — Non-mutating Plotly chart-theme adapter (`style_plotly_figure`) preserving all underlying data arrays, bins, and hover payloads.
- `studio/components.py` — HTML-escaped (`html.escape`) workstation headers, analytical KPI grids, compact bar panels, status banners, and provenance timeline cards.
- `tests/test_studio_ui.py` — Focused UI/runtime/theme/chart-preservation regression suite (6 test functions).
- `docs/STUDIO-GUIDE.md` — Local and hosted deployment & runtime-policy guide.
- `docs/STUDIO-2.0-RELEASE-REPORT.md` — This release report.
- `docs/studio-screenshots/*.png` — 16 genuine Chromium verification screenshots across all six workspaces, dark/light modes, viewports, and runtime modes.

## 3. Scientific Preservation Evidence (`src/` Byte-for-Byte Identical)

`git diff --stat main -- src/` returned empty (zero modified bytes in `src/`, including `src/visual_studio.py`).

| File | SHA-256 |
|---|---|
| `src/__init__.py` | `48c9084d9a8c0f0cf3deca26b1bcb991cf9d55a5275958a55a172548e12c77fb` |
| `src/data_loader.py` | `0657969ef90fbf292cbbfb42f747cac6619a7d52f1bb9551da82cd0ee1c682de` |
| `src/dataset_comparison.py` | `dfbf931e2e5ae1347e81c09f60b9cb6689021f8c03ac5b0a18f1282e4073b69b` |
| `src/dataset_identity.py` | `5fbf0fc9b83ebb96c9f7e94cd491e1bab2a96c207f7646f77d3987279cf03702` |
| `src/evaluation_metrics.py` | `cf391ce74f879f32d2fe3b14bb2fa7b144f3800f09a3b8d1e50da889e9981bf2` |
| `src/evaluation_plan.py` | `dbee7c7835a8b5780b2831c85b557e3f116a1af223283ea5894dc7c1c73ca60b` |
| `src/experiment_report.py` | `6e5712fe53c80aba62f59fde2a2a520b4c12e3d73d2d007a7f8f5889476b144b` |
| `src/experiment_tracker.py` | `9aa23e578954a2e5ab69a547cf5dfd74a2b304f556e2adff51c85269b507650` |
| `src/health_report.py` | `e49be5dafa8216bc99d6b2a70f0b9fe2a71668a834556bc77c49dbc52990957f` |
| `src/ml_sandbox.py` | `490bc8b8e563718ce2d48d3f4c286b0810a2b579f2b3fa1c51c6a5921869fc75` |
| `src/model_evaluation.py` | `5757f1c434e99bbaac4461a2a1ea2e67b79c6d5ca9198fbf53798b5ce5764f8f` |
| `src/quality_report.py` | `0833587100446fdf23cc1198cba12fdce0689d1904d47892e40007300c38c52f` |
| `src/resource_budget.py` | `f3e6e0ece56ebc0410f0c658e77df934bce1e44fd2ac9343bf877ae87598a943` |
| `src/stats_core.py` | `a91e26040ed4d1d8363ee710d099257ac1507eafb55dd90758b388965ea9230b` |
| `src/transformation_engine.py` | `3c3e3d7a50c0acb9fa9f4a9d8711d9f3c1d95c051dd3d6fdb1b36fe3af84c33` |
| `src/transformation_recipe.py` | `ebde9518e8e3a2235b65b49324e7d0d1ec87f7556ea3a49ee1c12ef5231e2134` |
| `src/transformers.py` | `b72d1997c1b66afabfa0e3ef605642c879643af3696a7557a47b96b769c301aa` |
| `src/ui_state.py` | `35ed9b76fa943f2149435be7907923afd4cfc37f36b9a3be1fe23d54b2dfc4f5` |
| `src/utils.py` | `6db83a7434d938c3e4ca97917d5b5b900ca43d5f14d0f6be77bfe65a16f9992b` |
| `src/validation.py` | `7146aeac2dcdececda275880047a5adeedf67e2566c6d4f804d987927bbc0302` |
| `src/version.py` | `e30dfaae215db2f5a55554a4d3f887c03636d4a42c099314e7863906f5bcac90` |
| `src/visual_studio.py` | `0bc21eda82dcf8ad03ec131c5f55d4c4db3966d2e418cb31baeaeaa5f743fdf5` |

## 4. Automated Verification Results (`tools/verify.py`)

Executed after the final code/CSS edits in `.venv` (Python 3.12.10 on Windows 11):

- **Compile (`app.py`, `src/`, `tests/`, `tools/` + `studio/*.py`)**: `PASS` (54 + 5 files, 0 syntax errors)
- **`pip check`**: `PASS` (`No broken requirements found.`)
- **Lock check (`requirements/dev.lock.txt`)**: `PASS` (`49 pins, 0 differ`)
- **Full `pytest` suite**: `PASS` — **322 passed, 1 skipped** (316 historical + 6 new `tests/test_studio_ui.py` tests passed; 1 historical skip preserved)
- **ZeroAPI Compliance (`tests/test_zero_api_compliance.py`)**: `PASS` (`7 passed`)
- **Scientific Smoke (`tools/scientific_smoke.py`)**: `PASS` (`checks=244 exact=244 within_tolerance=0 failed=0`)

## 5. Real Browser Verification (Headless Chromium via CDP)

Launched the live Streamlit server on `127.0.0.1` and exercised both **Hosted Demo Mode** and **Local Mode**:

- **Zero external network requests**: `0` external requests out of `166` total browser requests.
- **Zero console errors / JS exceptions**: `[]` / `[]`.
- **Six workspaces verified**: Data Health Report, Transformation History, Dataset Comparison & Reports, Interactive Visual Studio (Heatmap, Distribution & Box Plot, Scatter & Trendline), Baseline ML Sandbox (training & metrics/charts), and Model Evaluation Laboratory (Regression CV + Reserved Holdout + Dataset switch to Clinical Biomarkers + Classification CV + Confusion Matrix + Experiment History).
- **Interactions verified**: Cleaning (`Run Safe Exploratory Clean`), `Undo`, `Redo`, Dataset switch (`Metro Housing Market` → `Clinical Biomarkers`), Sidebar collapse at `1366×768` (`laptop_1366_no_horiz_overflow=true`), and `390×844` mobile layout.
- **Dark & Light Appearance verified** (`dark_bg_rgb = rgb(16, 14, 23)`, `light_bg_rgb = rgb(245, 242, 248)`):
  - **Documented Streamlit platform constraint**: In Alabaster Light mode (switched dynamically at runtime while `.streamlit/config.toml` specifies server-boot `base = "dark"`), the application background (`#F5F2F8`), surfaces (`#FFFFFF`), cards, text (`#21182D`), buttons (`#7543B5`), sidebar navigation, and all Plotly charts transition cleanly to Light Mode; however, Streamlit's canvas-rendered `st.dataframe` (`glide-data-grid`) and inner BaseWeb selectbox wrappers retain dark inner surfaces from the server-boot theme (remaining high-contrast and legible).
- **Screenshots** (`docs/studio-screenshots/`):
  - `01_data_health_dark_1920.png`, `01b_data_health_cleaned.png`
  - `02_transformation_history_dark.png`
  - `03_dataset_comparison_dark.png`
  - `04_visual_studio_heatmap_dark.png`, `04b_visual_studio_dist_dark.png`, `04c_visual_studio_scatter_dark.png`
  - `05_baseline_ml_sandbox_dark.png`
  - `06_eval_lab_regression_dark.png`, `06b_eval_lab_classification_dark.png`
  - `07_eval_lab_light_1920.png`, `07b_data_health_light_1920.png`
  - `08_laptop_1366x768.png`, `09_sidebar_collapsed_1366.png`, `10_mobile_390x844.png`
  - `local_mode_data_health_dark.png`
