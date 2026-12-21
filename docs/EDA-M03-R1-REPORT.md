# ZeroAPI AutoEDA — EDA-M03-R1 Corrective Hardening Report (`v0.4.1-dev`)

## 1. Executive Summary

`EDA-M03-R1` (`v0.4.1-dev`) resolves all seven independently reproduced defects (`EDA-062` through `EDA-068`) identified in audit `EDA-AUD-012` of `v0.4.0-dev` without modifying any of the **11 accepted M01 and M02 production modules** (all verified byte-identical to their frozen baselines).

**Acceptance Status:** Implemented — Pending Independent Supervisor Audit (`EDA-AUD-013`) & Local `pytest` / Streamlit Browser Verification.

## 2. Summary of Defect Fixes (`EDA-062`–`EDA-068`)

1. **`EDA-062` (P0 — Input Mutation & Copy-on-Write Crash)**: Replaced potentially shared NumPy views and in-place `np.nan` assignment inside `_compute_correlation_comparison()` with owned `copy=True` array extraction and finite-mask filtering. Verified zero input mutation under both `mode.copy_on_write = False` and `mode.copy_on_write = True`.
2. **`EDA-063` (P1 — Lossy Numerical Distribution Differences)**: Replaced float64 endpoint subtraction for mean/median deltas with exact rational (`fractions.Fraction`) difference calculation (`_exact_mean_and_median_deltas`) and replaced min-shifted Wasserstein with direct empirical CDF integration over adjacent sorted support points (`_compute_direct_wasserstein_1d`), preserving exact accuracy on both `[1e16, 1e16+2]` vs `[1e16, 1e16]` (`-1.0`) and mixed-magnitude `[-1e16, 0]` vs `[-1e16, 1]` (`W1 = 0.5`).
3. **`EDA-064` (P1 — Histogram Boundaries Disagree with Counts)**: Deduplicated original-coordinate representable float64 edges (`np.unique`), computed histogram counts directly against those exact exported boundaries, disclosed precision-reduced `effective_bin_count` vs `requested_bin_count`, returned `None` proportions for empty distributions, and used overflow-safe midpoints (`edges[i] + (edges[i+1] - edges[i]) / 2.0`) in `app.py`.
4. **`EDA-065` (P1 — Typed Column Identity & Categorical Metadata Omissions)**: Carried injective canonical typed `column_id` (`encode_typed_category_token`) throughout schema, missingness, numeric, categorical, correlation, `ComparisonConfig.config_fingerprint()`, JSON/Markdown reports, and Streamlit selectors; expanded `_compare_categorical_dtype_metadata()` to detect category index dtype (`int64` vs `uint64`), type, and name changes.
5. **`EDA-066` (P2 — Undefined Statistics Represented as Zero)**: Preserved true finite observation counts independently of float64 precision guards (`> 2^53`) via `_count_finite_observations_independent()` and represented empty-denominator categorical shares and share deltas as `None` / `null` / `N/A` rather than `0.0`.
6. **`EDA-067` (P1 — Incomplete Provenance & Cache Identity)**: Bound `build_comparison_cache_key()` to all normalized provenance fields (excluding timestamps) plus dataset identity/name, and enforced endpoint shape, intermediate shape continuity, non-negative/coherent counts, `removed_rows`, and allowlisted operation invariants in `_verify_provenance()`.
7. **`EDA-068` (P2 — Overstated Missingness Attribution)**: Inspected verified `per_column_fills` and composite `constituent_steps` rather than assuming every row-removal operation dropped missing observations, distinguishing proven imputation from row removal, mixed effects, and uncertain multi-step attribution.

## 3. Standalone Synthetic Sample Reports Included

The repository now includes actual deterministic synthetic sample reports generated from `"Metro Housing Market"` (`seed=42`, `apply_recommended_fixes(cap_outliers=True)`, default privacy settings):
- `examples/sample_quality_report.json`
- `examples/sample_quality_report.md`

## 4. Verification Summary

- `python3 -m unittest discover -s tests -p "test_dataset_comparison.py" -v`: **27/27 passed** (20 M03 + 7 R1 regressions).
- `python3 -m unittest discover -s tests -p "test_quality_report.py" -v`: **7/7 passed** (6 M03 + 1 R1 regression).
- `python3 tests/test_zero_api_compliance.py`: **7/7 passed** (verifying `0.4.1-dev` and exact cumulative `EDA-001`..`EDA-068` register coverage).
- `python3 -m compileall -q app.py src tests`: **Exit code 0**.
- All 3 synthetic dataset end-to-end workflows verified under both Copy-on-Write modes with byte-identical JSON/Markdown exports and verified input immutability.
- Full 145-test `pytest` run and live Streamlit browser testing remain pending local execution.
