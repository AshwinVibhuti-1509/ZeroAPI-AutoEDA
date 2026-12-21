# ZeroAPI AutoEDA — EDA-M01-R1 Corrective Hardening Report (`v0.2.1`, Historical ID Alignment Corrected in `v0.2.4`)

> **Traceability Erratum (`EDA-042`)**: The initial `v0.2.1` text of this report carried forward several swapped historical defect IDs from the initial R1 matrix (e.g., `EDA-008` vs `EDA-011`, `EDA-014` vs `EDA-008`, `EDA-017` vs `EDA-029`, `EDA-020` vs `EDA-033`, `EDA-033` vs `EDA-035`). Per `EDA-042` closure, all defect IDs below align strictly with the canonical external defect register **without renumbering** any historical ID. See [`docs/DEFECT-REGISTER.md`](./DEFECT-REGISTER.md) for the single authoritative cumulative ledger (`EDA-001` through `EDA-049`).

## 1. Executive Summary

Following independent external audit **EDA-AUD-001** (which executed all 22 `v0.2.0` pytest tests in Python 3.13.5—all passed—but returned verdict **FAIL** due to critical adversarial statistical defects), milestone **EDA-M01-R1 (`v0.2.1`)** performs targeted corrective hardening on the canonical Python Streamlit repository without rebuilding the application or starting EDA-M02.

All P0, P1, and P2 defects identified in `EDA-AUD-001` (`EDA-001` through `EDA-036`) have been addressed in code, accompanied by an expanded 53-test regression and compliance suite and a complete defect-by-defect ledger in `docs/EDA-M01-R1-DEFECT-RESOLUTION.md`.

---

## 2. Architectural & Statistical Changes

### 2.1 Centralized Statistical Engine (`src/stats_core.py`)
Introduced a single source of truth shared across Health Report, Visual Studio, Validation, and ML Transformers:
- **Undefined Semantics (`EDA-009`)**: `compute_numeric_summary()` returns `None` (rendered consistently as `N/A` via `src/utils.py:format_optional_metric`) whenever a statistic is mathematically undefined (`n_finite == 0`, `std` for `n_finite < 2`, `skewness` for `n_finite < 3` or constant `std == 0`).
- **Centralized Degenerate Zero-IQR Policy (`EDA-008`)**: `compute_iqr_fences()` detects `Q1 == Q3` (`IQR == 0`), flags `is_degenerate_zero_iqr = True`, and leaves lower/upper fences undefined so rare valid values (e.g., `[0]*9 + [100]`) are never collapsed to zero in either Health Report or `TrainOnlyIQRWinsorizer`.
- **True Union Outliers (`EDA-030`)**: Computes `combined_outliers = int((iqr_mask | z_mask).sum())` instead of `max(iqr_outliers, z_outliers)`.
- **Log1p Eligibility Separation (`EDA-017`)**: Separates `skewed_columns` (`|skew| >= threshold`) from `log1p_eligible_columns` (`skew >= threshold` and `min >= 0`).
- **Dtype-Safe Canonical Row Equivalence (`EDA-003`, `EDA-032`)**: `compute_row_keys()` produces exact hashable row keys across Pandas nullable `Int64`/`Float64`/`boolean`, `category`, and mixed `object` columns without crashing on `pd.NA` or conflating missing values with literal `"__NA__"`.
- **Strict Parameter Validation (`EDA-035`)**: Rejects `bool`, `NaN`, `±inf`, zero, and negative values on all positive statistical thresholds and hyperparameters.

### 2.2 Classification Evaluation Correctness (`src/validation.py`, `src/ml_sandbox.py`, `app.py`)
Resolved **EDA-004** (including both independent reproductions):
- Removed silent non-stratified fallback from validated classification evaluation.
- `validate_classification_split_feasibility()` rejects any dataset with `< 2` observations per class (repro 1: `19 A / 1 B`) or undersized train/test splits (`n_test < n_classes` or `n_train < n_classes`) with actionable `ValidationError` messages.
- `_allocate_class_test_counts()` implements deterministic class-aware Hamilton allocation guaranteeing `1 <= test_count_c <= count_c - 1` for every class (repro 2: `98 A / 2 B` at `test_size=0.2` allocates `79 A / 1 B` to train and `19 A / 1 B` to holdout instead of sklearn rounding `2 * 0.2 = 0.4` to `0`).
- Post-split hard invariants reject any partition missing a global class in either train or holdout; ordinary classification metrics are never returned for incomplete partitions.
- All macro metrics (`precision_score`, `recall_score`, `f1_score`) and `confusion_matrix` receive the single explicit `labels=global_class_labels` scope.
- Returns and displays per-class `Train Support`, `Test Support`, and `Total Support` in Streamlit.

### 2.3 Duplicate-Aware Partitioning (`src/ml_sandbox.py`)
Resolved **EDA-003** and **EDA-032** (including Metro Housing Market without `property_id`):
- Exposed deterministic `duplicate_policy: Literal["group", "deduplicate"] = "group"`.
- Default `"group"` policy keeps identical selected predictor records in the same partition without deleting potentially legitimate repeated observations, guaranteeing `train_test_predictor_overlap == 0`.
- Optional `"deduplicate"` policy drops exact duplicate predictor rows (keeping first occurrence) before splitting and documents the implication in warnings.
- For classification, group-aware splitting verifies that every global class appears in at least 2 distinct predictor groups and validates full class coverage post-split.

### 2.4 Leakage Isolation & Column Protection (`app.py`, `src/health_report.py`)
Resolved **EDA-001** and **EDA-002**:
- Removed the globally cleaned working table (`df_current`) from validated ML evaluation in `app.py`; `render_ml_sandbox_page()` always evaluates on immutable `df_original`.
- Auto-protected the designated ML target alongside detected identifiers in Data Health and explicitly distinguished column-value protection from row-level filters (`Remove Duplicates (Row)`, `Filter Z-Score > 3 (Row)`).

### 2.5 Additional Hardening (`EDA-011`, `EDA-012`, `EDA-015`, `EDA-018`, `EDA-020`, `EDA-026`, `EDA-029`, `EDA-031`, `EDA-033`, `EDA-034`, `EDA-036`)
- **Nullable `Int64` Imputation (`EDA-011`)**: Fractional median/mean promotes nullable integer columns cleanly to Pandas `"Float64"` when values fit exact float64 precision (`<= 2^53`), preserves integer dtype when fill value is integer, and raises `ValidationError` when `> 2^53` precision loss would occur.
- **Collision-Free Column Headers & Legacy Format Removal (`EDA-012`, `EDA-020`)**: Pre-reserves raw stripped headers (`["a", " a", "a_1"]` -> `["a", "a_2", "a_1"]`). Removed legacy `.xls` support.
- **Localhost Binding (`EDA-015`)**: `.streamlit/config.toml` sets `[server] address = "127.0.0.1"` alongside `[browser] gatherUsageStats = false`.
- **Visual Studio Guards (`EDA-018`, `EDA-029`)**: Correlation tables report `"Valid Pairs (n)"` and enforce `min_pairs=5`; scatter plots omit trivial self-regression (`x_col == y_col`) and display `n_valid` with an explicit OLS assumption/causality disclaimer.
- **Label Collisions (`EDA-033`)**: `canonicalize_classification_target()` rejects mixed-type collisions (`1` vs `"1"`), heterogeneous Python types (`int` + `str`), and whitespace collisions (`"A"` vs `" A "`).
- **Sentinel Collisions (`EDA-026`)**: `RareCategoryGrouper` picks a unique per-column sentinel when literal `"__OTHER__"` exists in `X_train`.
- **Constant Holdout $R^2$ (`EDA-031`)**: Explicitly checks `ss_tot == 0.0`, returning `None` / `"N/A (constant holdout target)"` with warning, while preserving negative $R^2$ via `r2_score(..., force_finite=False)`.
- **Duplicate Features & Pre-Task / Early Encoding Ceiling (`EDA-034`, `EDA-036`)**: Rejects missing target before task inference, rejects duplicate selected features, and rejects projected encoded widths exceeding `max_encoded_features` prior to fitting `OneHotEncoder`.

---

## 3. Verification Status (Honest Execution Ledger)

### What WAS executed in this build environment (Python 3.11.2, stdlib only)
1. **Syntax verification**: `python3 -m py_compile app.py src/*.py tests/*.py` — **PASSED** (all 16 Python files compile cleanly).
2. **Stdlib Compliance Suite**: `python3 tests/test_zero_api_compliance.py` — **PASSED (5/5 checks)**:
   - Zero external AI/LLM/network imports across `app.py` and `src/*.py`.
   - Zero external AI dependencies in `requirements.txt` and `pyproject.toml`.
   - Parsed TOML (`tomllib`) check confirming `browser.gatherUsageStats is False` and `server.address == "127.0.0.1"`.
   - AST check confirming `render_ml_sandbox_page()` uses `df_original` and never references `df_current`, and `.xls` is absent from `app.py`.
   - `pyproject.toml` version confirmed as `"0.2.1"`.
3. **AST Cross-Module Symbol Integrity Check**: Verified all internal `from src.* import ...` symbols resolve to actual definitions across all modules and all 53 test functions parse cleanly.

### What was NOT executed in this build environment
- **Full `pytest` scientific suite (48 tests requiring `pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`, `openpyxl`, `pytest`)**: **NOT EXECUTED** in this container because third-party Python scientific wheels are not installed in the container image.
- `py_compile` and AST checks do **not** substitute for runtime execution of the scientific `pytest` suite. Independent execution in a Python 3.10–3.13 environment with `requirements.txt` installed is required to confirm runtime pass status.

### Exact Reproducible Local Verification Commands
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python tests/test_zero_api_compliance.py
```

---

## 4. Next Step

EDA-M01-R1 (`v0.2.1`) is complete and paused awaiting the next independent external audit. EDA-M02 has not been started.
