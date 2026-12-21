# ZeroAPI AutoEDA — EDA-M01-R3 Targeted Acceptance Closure Report (`v0.2.3`)

- **Release Target**: `v0.2.3` (`EDA-M01-R3`)
- **Preceding Audited Artifact**: `v0.2.2` (`EDA-M01-R2`, SHA-256 `96f437fcdf9a921857edc4440e7063f883be82c8f8b4629ca221fac6e5c3a4b5`; independent audit `EDA-AUD-003`: 64 tests collected, 63 passed, 1 failed; 5/5 ZeroAPI compliance checks passed; 3/3 built-in datasets trained with 0 exact predictor overlap)
- **Scope**: Targeted acceptance closure of 4 focused defects (`EDA-043 / EDA-039 / EDA-021`, `EDA-011` float64 boundary, `EDA-044 / EDA-040` clustered large-value numerical accuracy, and `EDA-045 / EDA-038` unified split deviation enforcement) without rebuilding, redesigning, or starting `EDA-M02`.

---

## 1. Focused Engineering Resolutions

### 1.1 `EDA-043 / EDA-039 / EDA-021` — Explicit Categorical Encoding Contract (`src/transformers.py`, `src/stats_core.py`)
- **Root Cause in `v0.2.2`**: `RareCategoryGrouper` treated raw Python `str` values differently from non-string values (`str(v) if isinstance(v, str) else encode_typed_category_token(v)`). This created both an assertion mismatch in `test_rare_category_grouper_avoids_literal_other_sentinel_collision` (expected `"str:__OTHER__"`, actual `"__OTHER__"`) and a genuine standalone mixed-type collision where `[1, "int:1", True, "bool:True"]` collapsed to `["int:1", "int:1", "bool:True", "bool:True"]`.
- **Resolution in `v0.2.3`**:
  - Defined an explicit, unambiguous `input_mode: Literal["raw", "encoded"] = "raw"` parameter on `RareCategoryGrouper` (no prefix-based guessing from string contents):
    - `input_mode="raw"` (standalone default): unconditionally encodes every non-null value with `encode_typed_category_token()`, mapping `[1, "int:1", True, "bool:True"]` to `["int:1", "str:int:1", "bool:True", "str:bool:True"]` and literal `"__OTHER__"` to `"str:__OTHER__"`.
    - `input_mode="encoded"` (pipeline mode): accepts strictly pre-encoded string tokens (plus NA) emitted by `SafeTypeNormalizer(always_typed=True)` and raises `ValidationError` on raw non-string objects, preventing double encoding (`"str:str:..."`).
  - Upgraded `_select_collision_free_sentinel()` using exported `TYPED_CATEGORY_PREFIXES` (`src/stats_core.py`) so rare/unseen bucket sentinels use the disjoint `rare:` namespace (`rare:{base}__RARE_GROUP_{suffix}`) whenever any collision or typed-prefix overlap occurs.
  - Updated `LeakageSafePreprocessor` to chain `SafeTypeNormalizer(always_typed=True)` -> `RareCategoryGrouper(max_categories=..., input_mode="encoded")`.

### 1.2 `EDA-011` — Fractional Imputation Precision at the IEEE-754 `float64` Boundary (`src/stats_core.py`, `src/health_report.py`)
- **Root Cause in `v0.2.2`**: `check_integer_float64_precision()` checked `abs(val) <= 2**53`, which holds for `[2**53 - 1, 2**53, pd.NA]`, yet their exact rational median `9007199254740991.5` cannot be represented in IEEE-754 float64 (ULP at `2**52..2**53` is `1.0`) and silently rounded to the integer `9007199254740992.0`.
- **Resolution in `v0.2.3`**:
  - Added `MAX_FRACTIONAL_IMPUTATION_ABS_ERROR = Fraction(1, 10**6)` and `convert_exact_fraction_to_float64_checked()` in `src/stats_core.py`, wired into `impute_missing_values()` in `src/health_report.py`.
  - Exact rational `fractions.Fraction` arithmetic is preserved for integer mean/median computation:
    - Exact integral results (`fill_frac.denominator == 1`) preserve integer dtypes cleanly (even above `2**53`).
    - Non-integer results (`fill_frac.denominator != 1`) are rejected with an actionable `ValidationError` if float64 conversion is non-finite, collapses to an integer (`float_val.is_integer()`, catching `[2**53-1, 2**53]`, `[-(2**53), -(2**53)+1]`, `[2**52, 2**52+1]`), or exceeds `|Fraction(float_val) - fill_frac| > 1e-6`.
    - Ordinary fractional imputations (`1.5`, `4/3`, `10^9 + 1/3`) continue to succeed cleanly via `Float64` promotion.

### 1.3 `EDA-044 / EDA-040` — Shift-First Centered/Scaled Numerical Accuracy (`src/stats_core.py`, `src/health_report.py`, `src/visual_studio.py`)
- **Root Cause in `v0.2.2`**: Premature scale-first division (`u = finite / max(|finite|)`) before centering introduced catastrophic cancellation on clustered large values: `[1e16, 1e16+2, 1e16+4]` produced `std ≈ 2.097` and `skewness ≈ -0.606` instead of exact `std = 2.0` and `skewness = 0.0`, while `Int64([2**53-1, 2**53])` produced `std = 1.0` instead of `sqrt(0.5) ≈ 0.7071067811865476`.
- **Resolution in `v0.2.3`**:
  - Implemented centralized `shift_and_scale_centered_1d(finite)` in `src/stats_core.py`:
    1. Selects an exact observed order statistic anchor `anchor = sorted[n // 2]` and computes shifted deviations `d = finite - anchor`.
    2. Whenever `d` is all-finite (covering ordinary arrays AND clustered large values near `1e16` or `2**53`), centers `centered = d - mean(d)` and scales by `spread_scale = max(|centered|)` into `w = centered / spread_scale` in `[-1, 1]`. This yields exact `std = 2.0`, `skewness = 0.0` for `[1e16, 1e16+2, 1e16+4]` and exact `std = sqrt(0.5)` for `[2**53-1, 2**53]`.
    3. Falls back to wide-range magnitude scaling `u = finite / max(|finite|)` **only** when `finite - anchor` overflows float64 (e.g., `[1e308, 1e308, -1e308, -1e308]`), preserving `EDA-040` overflow protection without spurious `inf`.
  - Applied shift-first computation consistently across `compute_numeric_summary()`, `compute_iqr_fences()`, `remove_outliers_zscore()`, pairwise Pearson correlation (`_compute_pearson_corr_matrix()`), and scatter OLS (`build_scatter_with_trendline()`).

### 1.4 `EDA-045 / EDA-038` — Unified Split-Deviation Policy Across All Split Paths (`src/ml_sandbox.py`, `app.py`)
- **Root Cause in `v0.2.2`**: The unique-predictor fast paths bypassed `max_split_deviation` checks, and deviation warnings triggered only when `actual_n_test != requested_n_test`. On small unique datasets (`n = 6, test_size = 0.20, max_split_deviation = 0.01`), actual holdout `2/6 = 33.33%` (deviation `13.33%`) silently succeeded with zero warnings despite violating `max_split_deviation = 0.01`.
- **Resolution in `v0.2.3`**:
  - Added `_select_optimal_integer_test_count()` computing the closest valid integer holdout count and exact `unavoidable_integer_deviation = abs(optimal_k / n - test_size)`.
  - Added a single shared post-split validation gate `_validate_split_invariants()` executed unconditionally across **all** split paths (unique-row, grouped, deduplicated; classification & regression) before `pipeline.fit(X_train, y_train)`:
    - Enforces `n_train >= 4`, `n_test >= 2`, zero exact predictor overlap, full global class coverage in train & test, and `test_size_deviation <= max_split_deviation` (never silently relaxing caller tolerance).
  - Returned explicit split-deviation decomposition metadata: `optimal_integer_n_test`, `unavoidable_integer_deviation`, and `group_induced_deviation = max(0.0, test_size_deviation - unavoidable_integer_deviation)`.
  - Emitted explicit warnings for meaningful unavoidable integer deviations (`>= 1%`) as well as any group-induced deviation, and surfaced the breakdown in Streamlit (`app.py`).

---

## 2. Honest Verification Ledger (In-Container vs. Pending Independent Local Execution)

This workspace environment provides **Python 3.11.2 standard library only** (`pandas`, `numpy`, `scipy`, `plotly`, `scikit-learn`, `streamlit`, and `pytest` wheels are not installed in this container). **No scientific `pytest` results are fabricated.**

### Executed & Passed Directly in Container (`Python 3.11.2`)
1. `python3 -m py_compile app.py src/*.py tests/*.py` — **PASSED** (0 syntax/bytecode errors across all Python modules and test files).
2. `python3 tests/test_zero_api_compliance.py` — **PASSED (5/5 stdlib compliance checks)**:
   - Zero banned external AI/LLM/network imports across `app.py` and `src/*.py`.
   - Zero banned AI packages in `requirements.txt` and `pyproject.toml`.
   - `.streamlit/config.toml` verified via `tomllib`: `browser.gatherUsageStats is False`, `server.address == "127.0.0.1"`.
   - `app.py` AST verified: ML sandbox reads `df_original` only, Health Report calls `resolve_effective_protected_columns`, legacy `.xls` absent.
   - `pyproject.toml` version verified as `"0.2.3"`.
3. Cross-module AST symbol import audit across `app.py`, `src/*.py`, and `tests/*.py` — **PASSED** (0 unresolved internal imports, 70 collected `def test_*` functions across 6 test modules).
4. Pure-Python algorithmic verification extracted directly from `src/stats_core.py`, `src/transformers.py`, and `src/ml_sandbox.py` — **PASSED** on exact audit reproductions:
   - `EDA-011`: `convert_exact_fraction_to_float64_checked` rejects `[2**53-1, 2**53]`, `[-(2**53), -(2**53)+1]`, `[2**52, 2**52+1]`, preserves exact integral `2**53 - 1`, and allows `1.5` and `4/3`.
   - `EDA-044`: shift-first math on `[1e16, 1e16+2, 1e16+4]` yields `std = 2.0`, `skewness = 0.0`; `[2**53-1, 2**53]` yields `std = sqrt(0.5) = 0.7071067811865476`; `[1e308, 1e308, -1e308, -1e308]` falls back cleanly without `inf`.
   - `EDA-043`: `encode_typed_category_token` on `[1, "int:1", True, "bool:True", "__OTHER__"]` yields 5 distinct tokens `["int:1", "str:int:1", "bool:True", "str:bool:True", "str:__OTHER__"]` with collision-free `rare:` bucket sentinel.
   - `EDA-045`: `_select_optimal_integer_test_count` + `_validate_split_invariants` rejects `n=6, test_size=0.20, max_split_deviation=0.01` (`actual=33.33%`, `unavoidable=13.33%`, `group_induced=0.0%`), accepts at `max_split_deviation=0.15`, and decomposes `5×4` grouped `test_size=0.25` into `unavoidable=0.0%`, `group_induced=5.0%`.
5. Export archive `ZeroAPI-AutoEDA-EDA-M01-R3.zip` integrity — **PASSED** (`zipfile.ZipFile.testzip() is None`, exact 29-file match with disk repository, verified SHA-256 fingerprint).

### Pending Independent Local Execution (Requires Scientific Wheels)
- Full `pytest -v` execution across all **70 tests** (`tests/test_data_loader.py` [5], `tests/test_health_report.py` [17], `tests/test_ml_sandbox.py` [25], `tests/test_validation.py` [9], `tests/test_visual_studio.py` [9], `tests/test_zero_api_compliance.py` [5]) and `streamlit run app.py` end-to-end execution remain to be run in an environment with `pip install -r requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m py_compile app.py src/*.py tests/*.py
python tests/test_zero_api_compliance.py
pytest -v
```
