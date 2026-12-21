# ZeroAPI AutoEDA — EDA-M03 Architecture & Contracts (`v0.4.0-dev`)

## 1. Module Ownership & Dependency DAG

`EDA-M03` layers two pure-Python modules above the frozen `EDA-M01` statistical core (8 byte-identical modules) and the accepted `EDA-M02` reproducibility layer (3 byte-identical modules):

```text
app.py (Streamlit UI shell — 5 workspaces, cached comparison, Plotly histogram view, ML isolation)
  ├── src/dataset_comparison.py      (Pure Pandas/NumPy/SciPy comparison engine; zero Streamlit/Plotly)
  │     ├── src/dataset_identity.py  (accepted M02, byte-identical)
  │     ├── src/transformation_engine.py (accepted M02, byte-identical)
  │     ├── src/health_report.py     (frozen M01, byte-identical)
  │     ├── src/stats_core.py        (frozen M01, byte-identical)
  │     └── src/validation.py        (frozen M01, byte-identical)
  └── src/quality_report.py          (Stdlib strict JSON & escaped Markdown exporters)
        └── src/dataset_comparison.py
```

## 2. Version & Schema Compatibility Policy

- **Application Release Version**: `0.4.0-dev` (`pyproject.toml`).
- **Preserved M02 Schemas & Engine Compatibility**:
  - `FINGERPRINT_SCHEMA_VERSION = 3` (unchanged).
  - `RECIPE_SCHEMA_VERSION = 2` (unchanged).
  - `OPERATION_SCHEMA_VERSION = 2` (unchanged).
  - `ENGINE_VERSION = "0.3.4-dev"` / `SUPPORTED_ENGINE_VERSIONS = frozenset({"0.3.4-dev"})` in `src/transformation_recipe.py` (untouched; all valid `0.3.4-dev` recipes including `examples/example_cleaning_recipe.json` remain fully compatible).
- **New M03 Schemas**:
  - `COMPARISON_SCHEMA_VERSION = 1` (`src/dataset_comparison.py`).
  - `QUALITY_REPORT_SCHEMA_VERSION = 1` (`src/quality_report.py`).

## 3. Comparison Engine Contracts (`src/dataset_comparison.py`)

- **Scope & Immutability**: Compares the immutable original dataset (`original_df`) against the active working dataset (`current_df`) of the same analytical session. Never mutates input DataFrames, `TransformationSession` state, history cursor, or cached ML results.
- **Axis & Type Contract**: Requires unique single-level column labels and M02-supported fingerprint dtypes. Duplicate column labels, `MultiIndex` columns, or unsupported dtypes return a structured `DatasetComparisonResult(status="unsupported", unsupported_reason=...)` without altering the session. Column matching uses `canonical_cell_key()` so distinct typed labels (e.g., `1`, `"1"`, `True`) are never merged.
- **Provenance Verification**: Verifies `DatasetIdentity.parsed_fingerprint == original_fingerprint` and contiguous `input_fingerprint -> output_fingerprint` chaining across `active_records`. Contradictory records are flagged (`provenance_status="contradictory"`, `PROVENANCE_CONTRADICTORY` advisory) and never used for causal attribution; absent records are marked `"unavailable"`.
- **Multidimensional Quality Metrics**: Reports original, current, and absolute/percentage-point deltas for rows, retention rate (`current_rows / original_rows`, `None` when `original_rows == 0`), columns, total cells, missing cells, rows with missing values, exact duplicate rows (`compute_row_keys`), infinite numeric values, and column role counts. No subjective single-number overall quality score is computed.
- **Numerical Distribution Comparison**: Reuses `compute_numeric_summary()` and `extract_finite_float_array()` from `src/stats_core.py`, preserving `±2^53` integer precision guards and float64 overflow safety. Computes descriptive two-sample KS distance (`D in [0, 1]`, no p-values) and shift-first translation-invariant first Wasserstein distance (`W1 >= 0`, native feature units, never aggregated across features), plus shared-bin comparable histograms (counts and normalized proportions).
- **Categorical Distribution Comparison**: Encodes non-missing observations with `encode_typed_category_token()` (never merging `1`, `"1"`, `True`), computes Total Variation Distance (`TVD = 0.5 * sum(|p_i - q_i|)`) over the full union of typed categories (non-missing denominator; missingness reported separately), and bounds display tables via `max_categorical_display_items` with explicit omitted-category counts.
- **Correlation Comparison**: Computes unique-pair Pearson (shift-first centered/scaled via `shift_and_scale_centered_1d`) and Spearman (`scipy.stats.rankdata` + shift-first scaling) before/after coefficients over comparable shared numeric columns with `min_correlation_pairs` (default 5, min 3) and `max_correlation_columns` (default 20, explicit truncation disclosure). Constant inputs and insufficient pairs return explicit unavailable states; no p-values or significance claims are reported.
- **Transformation Impact Attribution**: Distinguishes per-step `distinct_changed_retained_cells`, `total_modification_events`, and workflow-wide unique changed cells (reported as `None` with explicit explanation on multi-step pipelines rather than summing per-step distinct counts).
- **Configurable Advisory Warnings**: `ComparisonConfig` validates heuristic advisory thresholds (`ROW_REMOVAL_HIGH`, `NUMERIC_STD_REDUCTION`, `NUMERIC_NEWLY_CONSTANT`, `NUMERIC_KS_SHIFT`, `CATEGORICAL_TVD_SHIFT`, `CATEGORICAL_CARDINALITY_LOSS`, `CORRELATION_SHIFT`, `TARGET_MODIFICATION_OVERRIDE`, `PROVENANCE_CONTRADICTORY`, `SCHEMA_UNSUPPORTED`).

## 4. Quality Report Exporter Contracts (`src/quality_report.py`)

- **Strict JSON (`export_quality_report_json`)**: Deterministic (`sort_keys=True`), `allow_nan=False`, explicit `null` for unavailable values, zero nondeterministic timestamps.
- **Escaped Markdown (`export_quality_report_markdown`)**: Deterministic, offline-only (zero remote images/assets), escapes user-controlled text against HTML/script/table-pipe/heading/link injection.
- **Privacy Defaults**: Excludes raw dataset rows, row-level identifiers, and snapshots. Default exports omit detailed category labels and fitted parameters (`include_category_labels=False`, `include_fitted_parameters=False`) with an honest disclosure that reports are not guaranteed anonymous; opting in adds an explicit sensitivity disclosure.

## 5. Streamlit Integration & Cache Invalidation (`app.py`)

- Adds the fifth workspace `"Dataset Comparison & Reports"` (`render_comparison_report_page()`).
- Caches `DatasetComparisonResult` via `build_comparison_cache_key(original_fingerprint, current_fingerprint, config, active_records)`, preventing stale results across undo, redo, reset, new operations, config updates, or dataset replacement.
- Updates the existing `Transformation History` expander label to derive the fingerprint schema number dynamically from `FINGERPRINT_SCHEMA_VERSION` (`v3`).
- Preserves `render_ml_sandbox_page()` strictly on `st.session_state.df_original`.
