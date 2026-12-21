# EDA-M01 Implementation Report: Statistical Correctness & ML Reliability

**Milestone:** EDA-M01 (`v0.2.0`)  
**Scope:** Harden statistical auditing, data cleaning safety, target/task validation, leakage-free ML pipelines, high-cardinality memory safety, telemetry privacy, and regression test coverage.

---

## 1. Defect Audit & Resolution Matrix

| # | Preliminary Finding | Root Cause in `v0.1.0` | Implemented Fix in `v0.2.0` (EDA-M01) | Regression Test(s) |
| :- | :--- | :--- | :--- | :--- |
| 1 | **Small multiclass datasets fail during stratified splitting** | `stratify=y` only checked `min_class_count >= 2`, ignoring Scikit-Learn's requirement that `n_test >= n_classes` and `n_train >= n_classes`. | Added `resolve_stratification()` in `src/validation.py` checking `min_class_count >= 2`, `ceil(n * test_size) >= n_classes`, and `n_train >= n_classes`. Gracefully falls back to non-stratified split with explicit warning. | `test_resolve_stratification_handles_small_multiclass_and_rare_classes`, `test_small_multiclass_dataset_does_not_crash_during_splitting`, `test_rare_class_with_single_sample_falls_back_gracefully` |
| 2 | **Whole-dataset cleaning before model evaluation introduces data leakage** | `app.py` passed globally imputed/capped `df_current` directly to `train_baseline_model`, leaking holdout medians, means, Q1/Q3 bounds, and category frequencies into training. | Defaulted ML Sandbox in `app.py` to `df_original` with explicit leakage warning if working table is chosen. Built `LeakageSafePreprocessor` (`src/transformers.py`) fitting all-null/constant drops, `±inf` handling, optional `TrainOnlyIQRWinsorizer`, `SimpleImputer`, `StandardScaler`, and `RareCategoryGrouper` strictly inside `fit(X_train)`. Added train/test duplicate overlap detection. | `test_leakage_safe_preprocessor_fits_strictly_on_train_split` |
| 3 | **Numeric targets with few unique values misclassified as classification** | `detect_task_type()` forced `nunique <= 10` numeric columns (e.g., counts like `bedrooms` or 1–5 ratings) into `"classification"`. | Added explicit user-controlled `task_type: Literal["regression", "classification"]` in `train_baseline_model()` and `app.py`. Refactored `suggest_task_type()` to treat low-cardinality numeric counts as `"regression"` with an `ambiguous=True` advisory notice, plus strict pre-fit task/target compatibility checks. | `test_low_cardinality_numeric_target_suggests_regression_with_ambiguity`, `test_explicit_regression_vs_classification_on_discrete_numeric_target`, `test_validate_ml_inputs_rejects_invalid_configurations`, `test_incompatible_model_and_task_raises_validation_error` |
| 4 | **Automated cleaning alters target columns, identifiers, and valid extremes** | Cleaning routines blindly transformed every column (`df.columns` / all numeric columns), mutating target values and ID keys and unconditionally capping IQR extremes in `apply_all_recommended_fixes`. | Added `detect_identifier_columns()` in `src/validation.py` and `protected_columns` parameter across every cleaning function in `src/health_report.py`. Added UI Protected Columns multiselect in `app.py`, excluded identifiers from ML features by default, and changed `apply_all_recommended_fixes(..., cap_outliers=False)` to preserve valid extremes unless opted in. | `test_detect_identifier_columns_flags_ids_without_false_positives`, `test_protected_columns_are_never_altered_by_any_cleaning_operation`, `test_conservative_apply_all_preserves_valid_extremes_by_default` |
| 5 | **High-cardinality categorical data causes excessive memory usage** | `OneHotEncoder(sparse_output=False)` allocated dense `(N, K)` float64 arrays without bounding category cardinality. | Built train-only `RareCategoryGrouper(max_categories=20)` in `src/transformers.py`, switched `OneHotEncoder` to `sparse_output=True`, added a hard `max_encoded_features=500` ceiling, and flagged high-cardinality columns in `compute_health_report()`. | `test_high_cardinality_categorical_is_memory_bounded` |
| 6 | **Edge cases (`±inf`, constant, all-null, mixed types) & insufficient tests** | Only 3 basic tests existed; `±inf`, all-null, constant zero-variance, and mixed `int`/`str` columns could cause `NaN` metrics, `TypeError`, or Pandas 2.2+ dtype errors. | Hardened `health_report.py`, `visual_studio.py`, `transformers.py`, and `validation.py` for all edge cases (including float64 casting before IQR/log1p assignment on `int64` columns). Replaced the 3-test file with 4 modular test suites (22 tests total). | `test_health_report_handles_inf_all_null_constant_and_mixed_types`, `test_integer_column_iqr_capping_and_log1p_do_not_raise_dtype_error`, `test_pipeline_handles_inf_all_null_constant_and_mixed_type_features` |

---

## 2. Privacy, Telemetry & Zero-API Verification

- **Streamlit Telemetry Disabled**: `.streamlit/config.toml` explicitly defines:
  ```toml
  [browser]
  gatherUsageStats = false
  ```
- **Zero External AI Dependencies**: `tests/test_zero_api_compliance.py` parses the AST of `app.py` and all modules in `src/` and inspects `requirements.txt` and `pyproject.toml` to verify zero imports or references to LLM SDKs (`openai`, `google-genai`, `anthropic`, `langchain`, etc.) or external HTTP clients.

---

## 3. Verification Execution Notes

In the build container (`Python 3.11.2`), third-party scientific wheels (`pandas`, `numpy`, `scipy`, `scikit-learn`, `plotly`, `streamlit`, `pytest`) are not pre-installed. Therefore:
- **Executed directly in container**:
  1. `python3 -m py_compile app.py src/*.py tests/*.py` — verified syntax across all 12 Python files.
  2. `python3 tests/test_zero_api_compliance.py` — executed directly using stdlib AST & config checks (3/3 compliance checks passed).
- **Reproducible local verification (with dependencies installed)**:
  ```bash
  pip install -r requirements.txt
  pytest -v
  ```

---

## 4. Scope Boundary

This report covers **EDA-M01 only**. Pipeline serialization/export (`EDA-M02`), dataset diffing (`EDA-M03`), cross-validation/calibration (`EDA-M04`), and packaging/release (`EDA-M05`) are intentionally deferred pending independent audit of EDA-M01.
