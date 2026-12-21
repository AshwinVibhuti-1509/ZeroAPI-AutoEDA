# ZeroAPI AutoEDA — EDA-M01-R4 Final Acceptance Micro-Patch Report (`v0.2.4`)

> **Historical Evidence & Erratum (`v0.2.5`)**: Retained as historical `v0.2.4` audit evidence. For the single authoritative cumulative defect ledger (`EDA-001` through `EDA-049`) with complete historical severities and deferred milestone assignments, see **`docs/DEFECT-REGISTER.md`**. Clarifying erratum on `EDA-046`: the zero-remaining-outliers guarantee applies strictly relative to the **original fitted fences**, not after recomputing fresh quartiles on the post-capped distribution.

- **Release Target**: `v0.2.4` (`EDA-M01-R4`)
- **Preceding Audited Artifact**: `v0.2.3` (`EDA-M01-R3`, SHA-256 `0d74de8497a20d2de8594457d3c4f573aad4182e8ab8bdac08ac33a86b3373f6`; independent audit `EDA-AUD-004`: **70/70 pytest tests passed**, 5/5 ZeroAPI compliance checks passed, 3/3 built-in datasets trained with 0 exact predictor overlap, verdict **CONDITIONAL PASS** with accepted architecture)
- **Scope**: Strictly limited to the two conditional-pass acceptance items (`EDA-046` IQR translation invariance and `EDA-042` historical defect register traceability closure). No rebuild, redesign, unrelated refactoring, or `EDA-M02` features were introduced.

---

## 1. Narrowly Scoped Micro-Patch Resolutions

### 1.1 `EDA-046` — IQR Translation Invariance Across Detection & Capping (`src/stats_core.py`, `src/health_report.py`, `src/transformers.py`)
- **Independent Audit Reproduction**:
  ```python
  a = pd.Series([0.0, 2.0, 2.0, 6.0])
  b = a + 1e16
  ```
- **Root Cause in `v0.2.3`**:
  In `compute_iqr_fences()`, although `d = sorted_arr - anchor` accurately computed `q1_d = -0.5`, `q3_d = 1.0`, and `iqr = 1.5`, the fences were reconstructed from the already-rounded `q1_f = anchor + q1_d` and `q3_f = anchor + q3_d` (`upper = q3_f + k * iqr`). At `1e16` (IEEE-754 float64 ULP = `2.0`), `(1e16 + 2.0) + 1.0` rounded to `1e16 + 4.0`, and adding `2.25` rounded to `1e16 + 6.0` (and even single-step `anchor + 3.25 = 1e16 + 5.25` rounds outward to `1e16 + 6.0`). Consequently, comparing `b > 1e16 + 6.0` missed the true outlier `1e16 + 6.0` (`0` outliers instead of `1`), and both `cap_outliers_iqr` and `TrainOnlyIQRWinsorizer` left `b` unmodified while capping `a`.
- **Resolution in `v0.2.4`**:
  - Extended `IQRFences` with optional shifted metadata (`anchor`, `lower_offset`, `upper_offset`) while keeping full backward compatibility with all existing fields.
  - Computed `lower_offset = q1_d - k * iqr` and `upper_offset = q3_d + k * iqr` strictly in **anchor-shifted `d`-space** before re-anchoring.
  - Added `_inward_float64_fence_bounds(anchor, lower_offset, upper_offset)` using exact rational arithmetic (`fractions.Fraction`) and `math.nextafter` to compute exact inward-rounded float64 bounds:
    - `lo_in = min { f in float64 : f >= anchor + lower_offset }`
    - `hi_in = max { f in float64 : f <= anchor + upper_offset }`
  - **Mathematical Guarantee**: For every representable float64 observation `x`:
    - `x < anchor + lower_offset` holds **if and only if** `x < lo_in`, and `x > anchor + upper_offset` holds **if and only if** `x > hi_in`.
    - Clipping any outlier `x` to `[lo_in, hi_in]` strictly modifies `x` and moves it strictly inside the exact mathematical interval `[anchor + lower_offset, anchor + upper_offset]`, leaving all in-fence observations untouched and `0` remaining outliers relative to the original fitted fences.
    - On ordinary scales where `anchor + offset` is already exactly representable (e.g., `a = [0, 2, 2, 6]` -> `[-0.75, 5.25]`), `lo_in` and `hi_in` are unchanged; on `b = a + 1e16`, `[lo_in, hi_in] = [1e16, 1e16 + 4.0]`, flagging and capping `1e16 + 6.0 -> 1e16 + 4.0` (1 outlier, 1 modified observation).
    - Float64 range overflow continues to return `None` with `has_numerical_overflow = True` (`EDA-040`), and zero-IQR distributions remain uncapped (`EDA-008`).
  - Added centralized `compute_iqr_outlier_mask()` wired identically across `compute_numeric_summary()` (`src/stats_core.py`) and `cap_outliers_iqr()` (`src/health_report.py`), with `TrainOnlyIQRWinsorizer` (`src/transformers.py`) inheriting the exact inward-rounded bounds directly from `compute_iqr_fences()`.
  - Added dedicated regression tests in `tests/test_health_report.py` (`test_eda_046_iqr_translation_invariance_detection_and_capping`) and `tests/test_ml_sandbox.py` (`test_eda_046_train_only_iqr_winsorizer_translation_invariance`).

### 1.2 `EDA-042` — Historical Defect Register Traceability Closure (`docs/EDA-M01-R1-REPORT.md`, `tests/test_validation.py`, `docs/EDA-M01-R4-DEFECT-RESOLUTION.md`, `tests/test_zero_api_compliance.py`)
- **Root Cause in `v0.2.3`**:
  While `docs/EDA-M01-R1-DEFECT-RESOLUTION.md`, `docs/EDA-M01-R2-DEFECT-RESOLUTION.md`, and `docs/EDA-M01-R3-DEFECT-RESOLUTION.md` aligned with the external defect register, residual historical `v0.2.1` swapped ID references persisted inside `docs/EDA-M01-R1-REPORT.md` (e.g., `EDA-014` for zero-IQR instead of `EDA-008`, `EDA-029` for `log1p` instead of `EDA-017`, `EDA-033` for threshold validation instead of `EDA-035`, `EDA-008` for nullable `Int64` instead of `EDA-011`, `EDA-020` for label collisions instead of `EDA-033`) and in 5 comments inside `tests/test_validation.py`.
- **Resolution in `v0.2.4`**:
  - Corrected every residual swapped historical defect ID citation in `docs/EDA-M01-R1-REPORT.md` (with an explicit `EDA-042` erratum banner) and `tests/test_validation.py` without renumbering any historical ID.
  - Published the complete canonical cumulative defect register (`EDA-001` through `EDA-046`, unaltered original severities) in `docs/EDA-M01-R4-DEFECT-RESOLUTION.md`.
  - Added automated stdlib compliance check `test_defect_register_traceability_and_r4_docs()` in `tests/test_zero_api_compliance.py` ensuring all tracked defect IDs (`EDA-001`..`EDA-046`) remain present and none of the stale swapped phrases recur.

---

## 2. Honest Verification Ledger (In-Container vs. Pending Independent Local Execution)

This container provides **Python 3.11.2 standard library only** (`pandas`, `numpy`, `scipy`, `plotly`, `scikit-learn`, `streamlit`, and `pytest` wheels are not installed here). **No scientific `pytest` results are fabricated.**

### Executed & Passed Directly in Container (`Python 3.11.2`)
1. `python3 -m py_compile app.py src/*.py tests/*.py` — **PASSED** (0 syntax/bytecode errors across all Python modules and test files).
2. `python3 tests/test_zero_api_compliance.py` — **PASSED (6/6 stdlib compliance checks)**:
   - Zero banned external AI/LLM/network imports across `app.py` and `src/*.py`.
   - Zero banned AI packages in `requirements.txt` and `pyproject.toml`.
   - `.streamlit/config.toml` verified via `tomllib`: `browser.gatherUsageStats is False`, `server.address == "127.0.0.1"`.
   - `app.py` AST verified: ML sandbox reads `df_original` only, Health Report calls `resolve_effective_protected_columns`, legacy `.xls` absent.
   - `pyproject.toml` version verified as `"0.2.4"`.
   - Historical defect register traceability (`EDA-042`) verified across `docs/EDA-M01-R4-DEFECT-RESOLUTION.md`, `docs/EDA-M01-R4-REPORT.md`, and `docs/EDA-M01-R1-REPORT.md`.
3. Cross-module AST symbol import audit across `app.py`, `src/*.py`, and `tests/*.py` — **PASSED** (0 unresolved internal imports, **73** collected `def test_*` functions across 6 test modules).
4. Pure-Python algorithmic verification of `_inward_float64_fence_bounds` and shifted IQR logic extracted directly from `src/stats_core.py` — **PASSED** across `a = [0, 2, 2, 6]`, `a + 1e16`, `a - 1e16`, `-a + 1e16`, `a + 2**52`, `a + 2**53`, and `±1e308` overflow bounds (exact parity: `IQR = 1.5`, `1` outlier detected, `1` observation capped, `0` outliers remaining relative to the original fitted fences, `0` false modifications of in-fence values).
5. Export archive `ZeroAPI-AutoEDA-EDA-M01-R4.zip` integrity — **PASSED** (`zipfile.ZipFile.testzip() is None`, exact 31-file match with disk repository, verified SHA-256 fingerprint).

### Pending Independent Local Execution (Requires Scientific Wheels)
- Full `pytest -v` execution across all **73 tests** (`tests/test_data_loader.py` [5], `tests/test_health_report.py` [18], `tests/test_ml_sandbox.py` [26], `tests/test_validation.py` [9], `tests/test_visual_studio.py` [9], `tests/test_zero_api_compliance.py` [6]) and `streamlit run app.py` await independent local verification:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m py_compile app.py src/*.py tests/*.py
python tests/test_zero_api_compliance.py
pytest -v
```
