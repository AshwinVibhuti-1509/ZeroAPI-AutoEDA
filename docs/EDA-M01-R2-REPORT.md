# ZeroAPI AutoEDA — EDA-M01-R2 Implementation Report (`v0.2.2`)

## 1. Executive Summary

Milestone **EDA-M01-R2 (`v0.2.2`)** executes targeted numerical correctness and regression hardening on the canonical Python Streamlit repository (`zeroapi_autoeda/`) following independent audit **EDA-AUD-002** of `v0.2.1` (archive SHA-256 `e24d2aad8bb1e62446e96f203767bb4a525fe835329f01969642623da3b7de89`, where 51/53 supplied `pytest` tests passed, 2 failed, all 5 ZeroAPI compliance checks passed, and all 3 built-in datasets trained with 0 exact predictor-row overlap).

All valid `v0.2.1` architecture, synthetic datasets, deterministic seeds, UI structure, and test coverage are preserved. **EDA-M02 has not been started.**

---

## 2. Summary of Corrective Changes (`v0.2.2`)

### 2.1 Safe Integer Precision Contract (`EDA-011`)
- **Root Cause**: `extract_finite_float_array()` cast nullable `Int64` arrays to `float64` *before* checking the `±2^53` precision ceiling. For `[2**53 + 10, 2**53 + 11, pd.NA]`, float64 rounded `2**53 + 11` (`9007199254741003`) to `9007199254741004.0`, producing an apparently integral median (`9007199254741004.0`) instead of `9007199254741002.5` and bypassing the fractional promotion guard. Additionally, calling `.abs()` on signed `-2^63` in NumPy/Pandas int64 could overflow.
- **Fix (`src/stats_core.py`, `src/health_report.py`, `src/validation.py`, `src/transformers.py`, `src/visual_studio.py`)**:
  - Added `integer_extrema_exact()` (returns exact arbitrary-precision Python `int` `(min_val, max_val)` without signed/unsigned overflow).
  - Added `check_integer_float64_precision()` invoked inside `to_float64_series()`, `extract_finite_float_array()`, `validate_ml_inputs()`, and `InfinityToNaNTransformer` **prior** to any float64 conversion.
  - Added `exact_integer_mean_and_median()` using `fractions.Fraction` inside `impute_missing_values()`. Exact integral means/medians preserve the integer extension dtype even above `2^53` with zero rounding; fractional results reject lossy float64 promotion whenever `abs(min_val) > 2^53` or `abs(max_val) > 2^53`.

### 2.2 Constant Decimal Holdout $R^2$ & Non-Finite Metric Guards (`EDA-031`, `EDA-040`)
- **Root Cause**: `np.sum((y_test - np.mean(y_test)) ** 2) == 0.0` failed for constant non-dyadic decimal arrays such as `[0.1, 0.1, 0.1]` because `np.mean([0.1, 0.1, 0.1]) != 0.1` in binary float64, producing `ss_tot ≈ 2.3e-34` and `R² ≈ -2.79e35`.
- **Fix (`src/stats_core.py`, `src/ml_sandbox.py`)**:
  - Added `is_constant_finite_array(arr)` using direct element equality (`np.all(arr == arr[0])`) before computing `ss_tot`.
  - Guarded `ss_tot`, `ss_res`, `r2`, `rmse`, and `mae` with `np.errstate(over="ignore", invalid="ignore")` and `math.isfinite()`, marking undefined or overflowed regression metrics as `None` / `"N/A (...)"` with explicit warnings while preserving authentic negative $R^2$ (`force_finite=False`).

### 2.3 Deterministic Analytical Negative $R^2$ Test Fixture (`EDA-037`)
- **Root Cause**: The `v0.2.1` test `test_negative_regression_r2_is_preserved` used alternating `+100/-100` points that yielded `R² = +0.002279` at `random_state=42`.
- **Fix (`tests/test_ml_sandbox.py`)**:
  - Replaced with a 5-group, 10-row analytical fixture (`x = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]`, `y = [0, 2, 100, 102, 0, 2, 100, 102, 0, 2]`). Under `test_size=0.2` and `duplicate_policy="group"`, any single held-out group has exact closed-form OLS $R^2 \in \{-10000.0, -360000/49, -2500.0\} \le -2500.0$ regardless of seed. Verified against closed-form values within `rtol=1e-6, atol=1e-6`.

### 2.4 Grouped Split Fraction Deviation Policy (`EDA-038`)
- **Root Cause**: On 4 predictor groups of 50 rows (`2` classes) with `test_size=0.05`, grouped splitting silently returned a `50%` holdout (`100` rows, `45%` deviation).
- **Fix (`src/ml_sandbox.py`, `app.py`)**:
  - Added validated `max_split_deviation: float = 0.10` (range `(0.0, 0.5]`).
  - Returned and displayed `requested_test_size`, `actual_test_size`, `requested_n_test`, `actual_n_test`, `test_size_deviation`, and `max_split_deviation`.
  - For `n_groups <= 20`, executes exact deterministic branch-and-bound optimal search minimizing `abs(actual_test_size - test_size)` under zero overlap, `n_train >= 4`, `n_test >= 2`, and full class coverage — raising `ValidationError` explicitly reporting **mathematically proven infeasibility** when even the exact optimum exceeds `max_split_deviation`.
  - For `n_groups > 20`, checks sound mathematical lower bounds first (raising proven infeasibility when violated), then executes an 8-start deterministic greedy search; if no candidate meets `max_split_deviation`, raises `ValidationError` explicitly noting that `> 20` groups reflects a **heuristic search limitation** rather than proven mathematical infeasibility.
  - Emits an explicit warning whenever `actual_n_test != requested_n_test` within tolerance.

### 2.5 Mixed-Type Preservation Across Exploratory & ML Pipelines (`EDA-021`, `EDA-039`)
- **Fix (`src/stats_core.py`, `src/health_report.py`, `src/transformers.py`)**:
  - Added injective, reversible `encode_typed_category_token()` (`int:1`, `str:1`, `bool:True`, `str:True`, `str:int:1`, `str:__OTHER__`) used by `SafeTypeNormalizer`, `RareCategoryGrouper`, and `LeakageSafePreprocessor` while keeping missing cells as `np.nan`.
  - Updated `compute_health_report()` to count non-numeric `Unique` cardinality via `canonical_cell_key()` so `[1, "1", True, "True"]` reports `Unique == 4`.
  - Added `mixed_type_policy: Literal["reject", "preserve_mode"] = "reject"` to `impute_missing_values()`. Default `"reject"` refuses silent string coercion; explicit `"preserve_mode"` fills ONLY missing cells with the original modal Python object without altering observed values or types.

### 2.6 Extreme-Magnitude Numerical Overflow Protection (`EDA-040`)
- **Fix (`src/stats_core.py`, `src/health_report.py`, `src/visual_studio.py`, `src/validation.py`, `src/transformers.py`, `app.py`)**:
  - Scale-normalized (`u = x / max(|x|)`) calculations in `compute_iqr_fences()`, `compute_numeric_summary()`, `remove_outliers_zscore()`, Pearson correlation, and scatter OLS so extreme finite arrays like `[1e308, 1e308, -1e308, -1e308]` yield finite `mean=0.0`, `median=0.0`, `std=1.1547e308`, `skewness=0.0`, and finite Pearson `r`, while explicitly marking overflowed `iqr` (`2e308`) or `std` (`[1.5e308, -1.5e308]`) as `None` with `has_numerical_overflow = True` (never returning `inf`).
  - Enforced `check_float_quadratic_overflow_risk()` (`|x| <= 1e150`) before ML fitting so quadratic variance/scaling/squared-error steps cannot silently overflow.

### 2.7 Conflicting Targets During Deduplication (`EDA-041`)
- **Fix (`src/ml_sandbox.py`, `app.py`)**:
  - Added `_detect_duplicate_target_conflicts()` and returned `duplicate_target_conflicts`.
  - `duplicate_policy="deduplicate"` now **rejects** datasets containing duplicate predictor rows with conflicting target values via `ValidationError` reporting conflicting group count and affected row count (never silently keeping first, averaging, or majority-voting).
  - Default `duplicate_policy="group"` preserves all observations intact inside the same partition with an informational notice.

### 2.8 Enforced Designated Target Protection (`EDA-002`)
- **Fix (`src/health_report.py`, `app.py`)**:
  - Added `resolve_effective_protected_columns(df, user_protected_columns, designated_target, allow_target_modification=False)` enforced by every column-value exploratory cleaning transform.
  - Added an explicit advanced opt-in override checkbox (`allow_target_modification`, default `False`) in Streamlit's Data Health Report so designated targets cannot be accidentally unprotected via multiselect removal.

### 2.9 Historical Traceability & Development Preview Security Note (`EDA-042`)
- Restored exact historical defect ID alignment in `docs/EDA-M01-R1-DEFECT-RESOLUTION.md` without renumbering and added `docs/EDA-M01-R2-DEFECT-RESOLUTION.md`.
- **Vite Preview Host-Header Note**: The secondary AI Studio web preview (`/vite.config.ts`) sets `server.allowedHosts: true` strictly as a **development-only preview setting** required to pass AI Studio's dynamic Cloud Run proxy host headers inside the sandbox iframe. It is **not** part of the canonical Python Streamlit repository (`zeroapi_autoeda/`) and must **not** be treated as a production server configuration. The canonical Streamlit application binds exclusively to loopback `127.0.0.1` in `.streamlit/config.toml`.

---

## 3. Dependency Specification (`requirements.txt` & `pyproject.toml`)

Exact pinned major-version dependency bounds (zero external AI/LLM SDKs):

```text
streamlit>=1.39.0,<2.0.0
pandas>=2.2.2,<3.0.0
numpy>=1.26.4,<3.0.0
scipy>=1.13.1,<2.0.0
plotly>=5.24.0,<6.0.0
scikit-learn>=1.5.2,<2.0.0
openpyxl>=3.1.5,<4.0.0
pytest>=8.3.0,<9.0.0
```

---

## 4. Honest Verification Ledger

> **Container Environment Constraint**: This build container provides **Python 3.11.2 (standard library only)** and does **not** have `pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`, `streamlit`, `openpyxl`, or `pytest` wheels installed. Consequently, the 59 scientific `pytest` tests were **NOT executed** inside this container. Zero execution results are fabricated.

### Executed & Passed in Container (Python 3.11.2 Stdlib)
1. **Bytecode Compilation**: `python3 -m py_compile zeroapi_autoeda/app.py zeroapi_autoeda/src/*.py zeroapi_autoeda/tests/*.py` — **PASSED (exit 0)**.
2. **Zero-API, Privacy, Loopback & Architecture Compliance**: `python3 zeroapi_autoeda/tests/test_zero_api_compliance.py` — **PASSED (5/5 stdlib checks)**:
   - Zero banned external AI/LLM or network imports across `app.py` and `src/*.py`.
   - Zero banned external AI packages in `requirements.txt` and `pyproject.toml`.
   - `.streamlit/config.toml` parsed via `tomllib`: `browser.gatherUsageStats is False` and `server.address == "127.0.0.1"`.
   - `app.py` AST verified: `render_ml_sandbox_page` reads `df_original` (never `df_current`), `render_health_report_page` invokes `resolve_effective_protected_columns`, and `.xls` is absent.
   - `pyproject.toml` version equals `"0.2.2"`.
3. **AST Cross-Module Import & Symbol Audit**: Verified every `from src.<module> import <symbol>` across `app.py`, `src/*.py`, and `tests/*.py` resolves to an existing symbol — **PASSED**.
4. **Pure-Python Algorithmic Checks**: Extracted and executed `_exact_classification_group_search` (verified 4×50 audit repro optimal holdout = 100 rows = 50%, 45% deviation > 10%), `_exact_regression_group_search` (verified 10×2 feasible split = 4 rows = 20%), `fractions.Fraction` exact integer medians (`[2^53+10, 2^53+11]` -> fractional, `[2^53+10, 2^53+12]` -> exact integral `2^53+11`), and closed-form analytical OLS $R^2$ across all 5 holdout splits of the `EDA-037` fixture (`<= -2500.0`) — **PASSED**.

### Pending Independent Execution in Local Python Environment (64 Total `pytest` Tests)
- `tests/test_data_loader.py` (5 tests)
- `tests/test_health_report.py` (15 tests)
- `tests/test_ml_sandbox.py` (23 tests)
- `tests/test_validation.py` (8 tests)
- `tests/test_visual_studio.py` (8 tests)
- `tests/test_zero_api_compliance.py` (5 tests — already executed standalone via stdlib)

### Reproducible Local Verification Commands

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m py_compile app.py src/*.py tests/*.py
python tests/test_zero_api_compliance.py
pytest -v
```
