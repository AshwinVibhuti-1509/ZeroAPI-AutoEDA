# EDA-M05 Architecture — Professional Release Engineering (`1.0.0-rc.1`)

EDA-M05 adds no analytical capability. It hardens the accepted M04-R2 scientific baseline
(`eda-m04-r2-accepted`, commit `d9917b4`, content tree `85aa2b1c…8e0688`) for a private release
candidate: memory safeguards, dependency locks, spreadsheet-safe exports, interface corrections,
portable integrity tooling, verification automation and packaging.

## 1. Invariants preserved

| Contract | Value | Guard |
|---|---|---|
| Fingerprint schema | 3 | `tests/test_release_engineering.py::test_schema_and_engine_versions_unchanged_by_release` |
| Recipe schema / operation schema / engine | 2 / 2 / `0.3.4-dev` (only supported engine) | same test; bundled recipe replay test |
| Comparison / quality report / experiment report schema | 1 / 1 / 1 | same test |
| Evaluation protocol | 1 | same test |
| Plan fingerprints | exclude the application version | `tools/scientific_smoke.py`: 3/3 plan fingerprints identical to EDA-CC-01 |
| Statistical results | unchanged | 244/244 recorded CC-01 values reproduced bit-for-bit |

Recipes stay valid because the recipe contract keys on `ENGINE_VERSION` (`0.3.4-dev`), not on the
application version. Reports and the comparison cache key embed the application version
(`1.0.0-rc.1`), so their bytes differ from earlier releases by design.

## 2. Version source

`src/version.py` defines `APP_VERSION = "1.0.0-rc.1"` (SemVer pre-release). `pyproject.toml` carries
the PEP 440 spelling `1.0.0rc1`; a test asserts `Version(APP_VERSION) == Version(pyproject)`.
`src/evaluation_plan.py`, `src/dataset_comparison.py` and `app.py` import the constant.

## 3. Memory budget (EDA-026) — `src/resource_budget.py`

A pure, dependency-free projection of the dominant array allocations, evaluated **before** any
estimator or `ColumnTransformer` is fitted.

* **Budget**: `ResourceBudget(max_projected_bytes, safety_margin, source)`; default 2048 MiB, margin
  1.25, bounds 16 MiB – 1 TiB. Override with the environment variable
  `ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB` (invalid values are rejected, never silently ignored).
* **Encoded width**: `project_encoded_width(X, max_categories)` counts numeric columns and, per
  categorical column, `min(distinct, max_categories + 1)` (kept categories plus the rare bucket; columns a
  fit would drop are still counted, keeping the bound conservative), measures token bytes per
  cell from deep memory usage, and mirrors scikit-learn's `sparse_threshold=0.3` rule to predict a
  dense or CSR representation.
* **Phases** (calibrated with `tracemalloc`): fitting holds up to 8 live float64 copies of the
  numeric block, transforming up to 4; categorical pointer arrays and one-hot codes are added; CSR
  stacking is doubled.
* **Estimators**: linear (solver work vectors), logistic (per-class coefficients and work
  vectors), random forest (trees × nodes bounded by depth and rows, plus per-worker builders using
  the resolved parallelism).
* **Decision**: `projected_peak = ceil(raw_peak × margin)`; above the budget, a
  `ValidationError` explains the projection, the components, the budget, the override variable,
  and that no rows or predictors were dropped. The estimate is labelled "not an exact measurement".

Integration points (rejection happens before any fitting, so no partial result or record exists):

| Caller | Check |
|---|---|
| `LeakageSafePreprocessor.fit` / `.transform` (`src/transformers.py`) | phase-specific projection on post-drop columns / fitted widths |
| `train_baseline_model` (`src/ml_sandbox.py`) | estimator-inclusive preflight before the pipeline is built; result carries `resource_estimate` |
| `run_cross_validation_experiment` (`src/model_evaluation.py`) | `preflight_resource_budget` on the largest fold, every non-baseline spec |
| `run_final_holdout_evaluation` | preflight on development/holdout sizes; raises, so no holdout record is created or counted |

`app.py` shows the active budget next to the train / run buttons and reports rejections as errors.

## 4. Spreadsheet-safe CSV (EDA-028) — `src/utils.py`

`dataframe_to_csv_export(df, spreadsheet_safe=True)` returns a `CsvExport` (bytes plus counts of
neutralised cells and headers). A text cell is neutralised with a leading apostrophe when, after
skipping leading control/format/space characters (Unicode categories Cc, Cf, Zs, Zl, Zp), it starts
with `=`, `+`, `-`, `@`, their full-width forms, or a leading TAB/CR/LF. Plain numeric literals
(`-5`, `+3.2e4`) and real numbers, booleans and missing values pass through unchanged. Headers,
including MultiIndex levels, are treated the same way. Output is UTF-8 without BOM, CRLF line
endings, RFC 4180 minimal quoting. The raw export remains available only in an expander behind an
explicit warning and a filename ending `_RAW_UNPROTECTED.csv`.

## 5. Interface corrections

* **EDA-079** — `src/ui_state.py::reconcile_lab_widget_state(state, dataset_session_key)` runs before
  the laboratory widgets are created. When the dataset key changes it deletes dataset-bound keys
  (target, task, features, models, baseline, diagnostics, holdout and history selections) and plan
  keys (folds, holdout fraction, duplicate policy, deviation, seed); estimator preferences
  (forest size/depth, category cap, IQR) persist. The first binding resets nothing. Dataset-bound
  and plan widgets use dataset-scoped keys (`lab_widget_key(base, session_key)` →
  `base@<sha256(session_key)[:12]>`), so a replacement creates *new* widgets. Native browser
  verification showed this is required: with key deletion alone, the server reset but the browser
  kept displaying the previous dataset's selections. `AppTest` cannot observe that frontend state.
* **EDA-080** — the holdout panel renders `get_metrics_copy()` with `st.json` and shows
  `error_message` for failed records (previously `mappingproxy(...)` text).
* **EDA-081** — the consultation caption is an `st.empty()` placeholder filled after the new
  evaluation is attached; a `ValidationError` from evaluation or attachment is shown and not counted.
* **Deprecations** — 46 `use_container_width=True` arguments replaced with `width="stretch"`
  (identical rendering in Streamlit 1.68); NumPy generic-unit `NaT` / Timedelta warnings removed by
  correcting test fixtures (the warnings originated in fixtures and pandas internals, not in
  application code). No warning filters were added.

## 6. Integrity, locks and verification tooling

| Component | Purpose |
|---|---|
| `tools/content_tree.py` (EDA-082) | canonical content-tree SHA-256: UTF-8 byte ordering, documented exclusions, symlink and unsafe-path rejection, ZIP root stripping, `--git-tracked`, `--expect` |
| `.gitattributes` (`* -text`) | Git never rewrites line endings, so hashes are checkout-independent |
| `requirements/*.in` → `*.lock.txt` (EDA-027) | pip-compile 7.7.0 `--generate-hashes` output constrained to the verified environment; installs with `--require-hashes` |
| `tools/verify.py`, `verify.ps1`, `verify.sh` | one-command local verification with per-step logs and `summary.json` |
| `tools/scientific_smoke.py` + `tools/reference/cc01_scientific_reference.json` | reproduces the accepted three-dataset workflow and compares 244 recorded values |
| `tools/benchmark.py` | bounded synthetic benchmark (1k/10k/50k rows), fresh subprocess per size |
| `tools/offline_check.py` | process-scoped network guard for the test suite and the Streamlit server |
| `tools/build_release_archive.py` | deterministic release ZIP from the bytes Git stores at a commit (byte-identical rebuilds) |
| `run_app.ps1`, `run_app.sh` | launchers bound to 127.0.0.1 with missing-dependency guidance |
| `.github/workflows/ci.yml` | Windows + Ubuntu workflow for future use; **not executed** |

## 7. Frozen-module changes

See `docs/EDA-M05-DEFECT-RESOLUTION.md` §2 for the justification of every change to a previously
accepted module. Summary: authorized exceptions `src/transformers.py`, `src/utils.py`,
`src/ml_sandbox.py`; necessary changes to `src/model_evaluation.py` (budget preflight before any
fold fit) and one-line version imports in `src/evaluation_plan.py` and `src/dataset_comparison.py`.
Every other `src/` module is byte-identical to the accepted baseline.
