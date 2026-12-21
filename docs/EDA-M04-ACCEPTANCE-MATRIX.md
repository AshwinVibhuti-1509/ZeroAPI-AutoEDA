# ZeroAPI AutoEDA — EDA-M04 Acceptance Traceability Matrix (`v0.5.0-dev`)

| Requirement | Implementation Location | Verification Coverage | Status |
| :--- | :--- | :--- | :--- |
| 11 Frozen M01/M02 modules byte-identical | `src/data_loader.py`..`src/transformation_recipe.py` | SHA-256 byte-identity check vs frozen baselines | Verified in sandbox |
| M03 computational logic preserved (metadata-only version bump) | `src/dataset_comparison.py`, `src/quality_report.py` | `test_dataset_comparison.py` (29/29), `test_quality_report.py` (8/8) | Verified in sandbox |
| Immutable duplicate-aware evaluation plan (holdout + K folds, positional index safety) | `src/evaluation_plan.py` | `tests/test_evaluation_plan.py` (6/6 incl. 3 synthetic datasets) | Verified in sandbox |
| Regression & classification metrics (negative R², constant-target R²=None, global CM, fold vs pooled, baseline deltas) | `src/evaluation_metrics.py` | `tests/test_evaluation_metrics.py` (6/6) | Verified in sandbox |
| Bounded immutable session-local experiment ledger & stale/invalidated detection | `src/experiment_tracker.py` | `tests/test_experiment_tracker.py` (3/3) | Verified in sandbox |
| Deterministic strict JSON & escaped Markdown experiment reports with privacy defaults | `src/experiment_report.py` | `tests/test_experiment_report.py` (2/2) | Verified in sandbox |
| Scikit-Learn CV, dummy baselines (`EDA-025`), fresh fold pipelines, explicit holdout & repeat warning | `src/model_evaluation.py` | `test_model_evaluation.py` (1 unavailability test passed in sandbox; 2 live estimator tests pending local env) | Local `pytest` pending |
| 6th Streamlit workspace (`Model Evaluation Laboratory`) isolated on `df_original` | `app.py` (`render_model_evaluation_lab_page`) | `compileall` + AST check in `test_zero_api_compliance.py` | Local UI test pending |
| Cumulative defect register `EDA-001`..`EDA-070` (`EDA-025` implemented pending audit; `026..028` M05) | `docs/DEFECT-REGISTER.md`, `tests/test_zero_api_compliance.py` | `test_zero_api_compliance.py` (7/7) | Verified in sandbox |
