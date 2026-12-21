# ZeroAPI AutoEDA — EDA-M04 Architecture & Contracts (`v0.5.0-dev`)

## 1. Module Ownership & Dependency DAG

`EDA-M04` adds five focused modules for reproducible machine-learning evaluation without modifying any of the **11 frozen M01/M02 production modules** (all byte-identical to their accepted baselines):

```text
app.py (Streamlit UI — 6 workspaces incl. Model Evaluation Laboratory; df_original isolation)
  ├── src/evaluation_plan.py       (Pure Pandas/NumPy/SciPy: duplicate-aware holdout + K-fold planner)
  │     ├── src/dataset_identity.py (accepted M02, byte-identical)
  │     ├── src/stats_core.py       (frozen M01, byte-identical)
  │     └── src/validation.py       (frozen M01, byte-identical)
  ├── src/evaluation_metrics.py    (Pure NumPy/SciPy: regression/classification metrics, fold vs pooled, baseline deltas)
  │     ├── src/stats_core.py       (frozen M01, byte-identical)
  │     └── src/validation.py       (frozen M01, byte-identical)
  ├── src/experiment_tracker.py    (Pure stdlib: immutable ExperimentRecord, HoldoutEvaluationRecord, bounded ExperimentLedger)
  ├── src/experiment_report.py     (Pure stdlib: deterministic strict JSON & escaped Markdown report exporters, schema v1)
  └── src/model_evaluation.py      (Scikit-Learn CV & reserved-holdout runner with graceful unavailability contract)
        ├── src/evaluation_plan.py
        ├── src/evaluation_metrics.py
        ├── src/experiment_tracker.py
        └── src/transformers.py     (frozen M01 LeakageSafePreprocessor, byte-identical)
```

## 2. Schema & Version Preservation

- **Application Release Version**: `0.5.0-dev` (`pyproject.toml`).
- **Preserved Schemas**: Fingerprint `v3`, Recipe `v2`, Operation `v2`, Transformation Engine `0.3.4-dev`, Comparison `v1`, Quality Report `v1`.
- **New M04 Schemas**: `EVALUATION_PROTOCOL_VERSION = 1`, `EXPERIMENT_LEDGER_VERSION = 1`, `EXPERIMENT_REPORT_SCHEMA_VERSION = 1`.

## 3. Core Contracts

- **Immutable Original-Dataset Isolation**: Both `Baseline ML Sandbox` and `Model Evaluation Laboratory` operate exclusively on `st.session_state.df_original` (enforced via AST check in `tests/test_zero_api_compliance.py`). Exploratory cleaning never leaks into validation or holdout splits.
- **Duplicate-Aware Partitioning (`src/evaluation_plan.py`)**: Uses 0-based positional indices (immune to duplicate DataFrame `.index` labels) and M01 `compute_row_keys()` to keep identical predictor rows atomically together across both `dev`/`holdout` and every fold's `train`/`val` boundary. Under `duplicate_policy="group"`, conflicting-target duplicate groups are preserved atomically without majority voting; under `"deduplicate"`, conflicting targets are rejected. Never silently reduces requested `n_splits` (`2..10`, default `5`).
- **Fold-Local Preprocessing & Dummy Baselines (`src/model_evaluation.py`)**: Instantiates a fresh `LeakageSafePreprocessor` and fresh `scikit-learn` estimator per `(model, fold)`. Dummy baselines (`DummyRegressor` mean/median; `DummyClassifier` most_frequent/prior) fit strictly on each fold's training targets (`preprocessing_mode="target_only_baseline"`). Failed folds are recorded explicitly (`failed`/`partially_failed`) rather than omitted.
- **Metrics & Fair Comparison (`src/evaluation_metrics.py`)**: Reports fold averages (`mean ± std`) separately from pooled out-of-fold metrics, preserves authentic negative `R²`, marks constant-target `R²` as `None`, fixes global confusion-matrix label ordering, documents `zero_division=0.0` warnings, and computes direction-aware baseline deltas without dividing by zero or reporting percentages on `R²`.
- **Reserved Holdout & Local Tracking (`src/experiment_tracker.py`, `src/experiment_report.py`)**: Requires explicit user action to fit on full `dev` and evaluate on `holdout`, preserving prior holdout records and warning on repeated holdout consultation. Reports exclude raw rows, individual predictions, partition membership lists, fitted estimators, learned categories, and fitted preprocessing values.
- **Scope Limitations**: Identical-predictor grouping prevents exact feature-vector leakage but does not guarantee independence for time-series, longitudinal, or repeated-subject datasets.
