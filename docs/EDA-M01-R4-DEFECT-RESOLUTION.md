# EDA-M01-R4 Cumulative Defect Resolution Matrix (`v0.2.4`)

> **Historical Evidence & Erratum (`v0.2.5`, `EDA-042`)**: Retained as historical `v0.2.4` audit evidence. This `v0.2.4` matrix omitted 13 historical defect IDs (`EDA-005..007`, `010`, `013`, `016`, `019`, `022..025`, `027..028`), duplicated `EDA-042`, and contained several severity discrepancies relative to the external register. See **`docs/DEFECT-REGISTER.md`** as the **single authoritative cumulative ledger (`EDA-001` through `EDA-049`)** with exact historical severities and deferred milestone assignments.

This canonical ledger preserves **all historical external defect IDs (`EDA-001` through `EDA-045`) and their original severity classifications** without renumbering, closes the residual traceability erratum under `EDA-042`, and appends `EDA-046` identified by independent audit `EDA-AUD-004` (`CONDITIONAL PASS`).

> **Verification Status Legend**
> - **Independently Verified (`EDA-AUD-004`)**: Verified by external auditor execution of `v0.2.3` (SHA-256 `0d74de8497a20d2de8594457d3c4f573aad4182e8ab8bdac08ac33a86b3373f6`, **70/70 pytest tests passed in 10s**, 5/5 ZeroAPI compliance checks passed, 3/3 sample datasets trained with 0 exact predictor overlap) and preserved in `v0.2.4`.
> - **Executed (Stdlib)**: Directly executed and passed in container Python 3.11.2 (`py_compile`, `tests/test_zero_api_compliance.py` 6/6, AST symbol audit, and extracted pure-Python algorithmic checks).
> - **Implemented — Pending Independent Local `pytest`**: Implemented and verified via syntax, AST audit, and extracted pure-Python algorithmic checks; full Pandas/NumPy/SciPy/Scikit-Learn `pytest` execution requires an environment with `requirements.txt` installed.
> - **Deferred**: Explicitly deferred to a subsequent roadmap milestone (`EDA-M02`+).

## Part 1 — Final Acceptance Micro-Patch Items Addressed in `EDA-M01-R4` (`v0.2.4`)

| Defect ID | Severity | Affected Files | Root Cause in `v0.2.3` | Corrective Resolution in `v0.2.4` | Targeted Regression Test(s) | Verification Status |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **EDA-046** *(related: EDA-044, EDA-008, EDA-040)* | P1 | `src/stats_core.py`, `src/health_report.py`, `src/transformers.py`, `tests/test_health_report.py`, `tests/test_ml_sandbox.py` | `compute_iqr_fences()` re-anchored `q1_f = anchor + q1_d` and `q3_f = anchor + q3_d` before computing `lower`/`upper`, and float64 rounding of `1e16 + 5.25` rounded outward to `1e16 + 6.0`. For `a = [0, 2, 2, 6]` vs `b = a + 1e16`, both reported `IQR = 1.5`, yet `b` reported `0` IQR outliers and `0` capped observations instead of `1`. | Computed `lower_offset = q1_d - k * iqr` and `upper_offset = q3_d + k * iqr` strictly in anchor-shifted `d`-space, then converted `anchor + offset` via exact rational inward float64 rounding (`_inward_float64_fence_bounds`: `lo_in = min{f >= anchor + lower_offset}`, `hi_in = max{f <= anchor + upper_offset}`). Added centralized `compute_iqr_outlier_mask()` used identically across `compute_numeric_summary()`, `cap_outliers_iqr()`, and `TrainOnlyIQRWinsorizer`. Preserves exact ordinary fences (`[-0.75, 5.25]`), flags & caps `1e16 + 6.0 -> 1e16 + 4.0` with `0` remaining outliers relative to the original fitted fences, and retains `EDA-040` overflow & `EDA-008` zero-IQR guards. | `tests/test_health_report.py::test_eda_046_iqr_translation_invariance_detection_and_capping`, `tests/test_ml_sandbox.py::test_eda_046_train_only_iqr_winsorizer_translation_invariance` | Implemented — Pending Independent Local `pytest` (Exact `Fraction`/`nextafter` inward-fence checks executed in Python 3.11.2 across `a`, `a ± 1e16`, `-a + 1e16`, `a + 2^52`, `a + 2^53`) |
| **EDA-042** *(historical traceability closure)* | P2 | `docs/EDA-M01-R1-REPORT.md`, `tests/test_validation.py`, `docs/EDA-M01-R4-DEFECT-RESOLUTION.md`, `docs/EDA-M01-R4-REPORT.md`, `tests/test_zero_api_compliance.py` | Residual swapped historical defect IDs from `v0.2.1` remained in `docs/EDA-M01-R1-REPORT.md` (lines 15–20, 43–51) and 5 comments in `tests/test_validation.py`. | Restored exact canonical external defect register alignment across `docs/EDA-M01-R1-REPORT.md` (with explicit erratum banner) and `tests/test_validation.py` without renumbering any historical ID; published complete canonical `EDA-001`..`EDA-046` register and added automated stdlib compliance verification (`test_defect_register_traceability_and_r4_docs`). | `tests/test_zero_api_compliance.py::test_defect_register_traceability_and_r4_docs` | **Executed (Stdlib — PASSED 6/6 in Python 3.11.2)** |

## Part 2 — Preserved Historical Defects (`EDA-001` through `EDA-045`, Unaltered Severities)

| Defect ID | Original Severity | Summary | Verification Status |
| :--- | :---: | :--- | :--- |
| **EDA-001** | P0 | Validated ML isolated strictly to immutable `df_original` | Independently Verified (`EDA-AUD-004`) & Executed (Stdlib) |
| **EDA-002** | P1 | Enforced automatic designated-target protection unless explicit override | Independently Verified (`EDA-AUD-004`) & Executed (Stdlib) |
| **EDA-003** | P0 | Zero exact predictor-row overlap via duplicate-aware partitioning | Independently Verified (`EDA-AUD-004`, 0 overlap on all 3 sample datasets) |
| **EDA-004** | P0 | Rare-class coverage, no silent non-stratified fallback, global label scope, per-class support | Independently Verified (`EDA-AUD-004`) |
| **EDA-008** | P1 | Degenerate zero-IQR detection without collapsing valid rare values | Independently Verified (`EDA-AUD-004`) |
| **EDA-009** | P1 | Centralized undefined-statistic semantics (`None` / `"N/A"`) | Independently Verified (`EDA-AUD-004`) |
| **EDA-011** | P0 | Exact integer precision contract (`±2^53` pre-conversion check, `Fraction` exact imputation, float64 boundary guard) | Independently Verified (`EDA-AUD-004`) |
| **EDA-012** | P1 | Collision-free column header deduplication | Independently Verified (`EDA-AUD-004`) |
| **EDA-014** | P1 | Safe rejection/train-only dropping of invalid, constant, and all-missing predictors | Independently Verified (`EDA-AUD-004`) |
| **EDA-015** | P1 | Loopback `127.0.0.1` binding & telemetry disabled (`gatherUsageStats = false`) | Independently Verified (`EDA-AUD-004`) & Executed (Stdlib) |
| **EDA-017** | P2 | Separate tracking of general skewness vs `log1p` eligibility | Independently Verified (`EDA-AUD-004`) |
| **EDA-018** | P1 | Correlation `min_pairs` guard and `"Valid Pairs (n)"` reporting | Independently Verified (`EDA-AUD-004`) |
| **EDA-020** | P1 | Removal of unsupported legacy `.xls` format | Independently Verified (`EDA-AUD-004`) & Executed (Stdlib) |
| **EDA-021** | P1 | Mixed-type categorical preservation without silent coercion (completed with `EDA-043`) | Independently Verified (`EDA-AUD-004`) |
| **EDA-026** | P1 | Dynamic collision-free sentinel for literal `"__OTHER__"` (`rare:` namespace) | Independently Verified (`EDA-AUD-004`) |
| **EDA-029** | P1 | Exploratory OLS self-regression guard, `n_valid`, and assumption disclaimer | Independently Verified (`EDA-AUD-004`) |
| **EDA-030** | P2 | Exact row-level set union (`IQR \| Z-score`) for combined outliers | Independently Verified (`EDA-AUD-004`) |
| **EDA-031** | P0 | Constant-decimal holdout $R^2$ guard (`[0.1, 0.1, 0.1]` -> `None`, not `-2.79e35`) | Independently Verified (`EDA-AUD-004`) |
| **EDA-032** | P1 | Dtype-safe row equivalence across Pandas nullable `Int64`/`Float64`/`boolean` | Independently Verified (`EDA-AUD-004`) |
| **EDA-033** | P1 | Mixed-type and whitespace classification target label collision rejection | Independently Verified (`EDA-AUD-004`) |
| **EDA-034** | P2 | Duplicate selected feature rejection | Independently Verified (`EDA-AUD-004`) |
| **EDA-035** | P1 | Strict positive-finite threshold and hyperparameter validation | Independently Verified (`EDA-AUD-004`) |
| **EDA-036** | P1 | Pre-fit target existence validation and early `max_encoded_features` ceiling | Independently Verified (`EDA-AUD-004`) |
| **EDA-037** | P0 | Deterministic analytical negative-$R^2$ regression test fixture | Independently Verified (`EDA-AUD-004`) |
| **EDA-038** | P0 | Grouped split deviation bounds (`max_split_deviation`, unified with `EDA-045`) | Independently Verified (`EDA-AUD-004`) |
| **EDA-039** | P1 | Mixed-type cardinality, imputation policy, and typed tokens (completed with `EDA-043`) | Independently Verified (`EDA-AUD-004`) |
| **EDA-040** | P1 | Extreme-magnitude overflow protection (`±1e308`) preserved under shift-first arithmetic | Independently Verified (`EDA-AUD-004`) |
| **EDA-041** | P1 | Conflicting target rejection under `duplicate_policy="deduplicate"` | Independently Verified (`EDA-AUD-004`) |
| **EDA-042** | P2 | Historical defect ID traceability across all docs/tests & `vite.config.ts` dev-only note | Closed & Executed (Stdlib in `v0.2.4`) |
| **EDA-043** | P0 | Explicit `RareCategoryGrouper` `input_mode` (`"raw"` / `"encoded"`) categorical encoding contract | Independently Verified (`EDA-AUD-004`) |
| **EDA-044** | P1 | Shift-first centered/scaled numerical accuracy on clustered large values (`[1e16, 1e16+2, 1e16+4]`, `[2^53-1, 2^53]`) | Independently Verified (`EDA-AUD-004`) |
| **EDA-045** | P1 | Unified `max_split_deviation` enforcement & unavoidable vs. group-induced decomposition across all split paths | Independently Verified (`EDA-AUD-004`) |
| **EDA-M02+** | — | Reproducible cleaning pipeline export/replay, dataset comparison, cross-validation | **Deferred** (out of scope for EDA-M01-R4) |
