# ZeroAPI AutoEDA — EDA-M04 Local Windows Verification Guide (`v0.5.2-dev` — `EDA-M04-R2`)

Follow these exact Windows PowerShell steps to independently verify `ZeroAPI-AutoEDA-EDA-M04-R2.zip` (`v0.5.2-dev` — `EDA-M04-R2`), execute all `180` automated tests (including live `scikit-learn` estimator fitting), and verify the Streamlit `Model Evaluation Laboratory` workspace.

## 1. Extract Archive & Verify Integrity

```powershell
# Verify archive SHA-256
Get-FileHash .\ZeroAPI-AutoEDA-EDA-M04-R2.zip -Algorithm SHA256

# Extract to a clean working folder
Expand-Archive -Path .\ZeroAPI-AutoEDA-EDA-M04-R2.zip -DestinationPath .\m04_verify -Force
Set-Location .\m04_verify\zeroapi_autoeda
```

## 2. Create Isolated Python Environment & Install Dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Record exact Python & dependency versions
python --version
python -m pip list
```

## 3. Execute Full 180-Test Suite & Compliance Verification

```powershell
python -m compileall -q app.py src tests
python tests\test_zero_api_compliance.py
python -m pytest -v
```

Confirm:
- `test_zero_api_compliance.py` reports `ZERO_API_COMPLIANCE_PASSED (7/7 stdlib checks)`.
- `pytest -v` collects `180` tests and reports `179 passed, 1 skipped, 0 failed` when `scikit-learn` is installed (the single intentional skip is `test_unavailable_sklearn_returns_honest_unavailable_status`, which only runs when `scikit-learn` is absent).

## 4. Run Three Synthetic End-to-End ML Workflows

```powershell
python -c "
from src.data_loader import load_sample_dataset
from src.evaluation_plan import EvaluationPlanConfig, build_evaluation_plan
from src.experiment_tracker import ExperimentLedger, ModelSpec
from src.model_evaluation import run_cross_validation_experiment, run_final_holdout_evaluation
from src.experiment_report import export_experiment_report_json, export_experiment_report_markdown

cases = [
    ('Metro Housing Market', 'sale_price', 'property_id', 'regression', 'Dummy Regressor (Mean)', ['Dummy Regressor (Mean)', 'Dummy Regressor (Median)', 'Linear Regression', 'Random Forest Regressor']),
    ('SaaS Customer Churn', 'churned', 'account_id', 'classification', 'Dummy Classifier (Most Frequent)', ['Dummy Classifier (Most Frequent)', 'Dummy Classifier (Prior)', 'Logistic Regression', 'Random Forest Classifier']),
    ('Clinical Biomarkers', 'risk_group', 'patient_id', 'classification', 'Dummy Classifier (Most Frequent)', ['Dummy Classifier (Most Frequent)', 'Dummy Classifier (Prior)', 'Logistic Regression', 'Random Forest Classifier']),
]
for name, target, id_col, task, base, models in cases:
    df = load_sample_dataset(name, seed=42)
    feats = tuple(c for c in df.columns if c not in (target, id_col))
    plan = build_evaluation_plan(df, EvaluationPlanConfig(target_col=target, feature_cols=feats, task_type=task, n_splits=5, random_state=42))
    specs = tuple(ModelSpec(model_name=m, task_type=task, random_state=42) for m in models)
    ledger = ExperimentLedger()
    rec = run_cross_validation_experiment(df, plan, specs, designated_baseline=base, dataset_name=name, ledger=ledger)
    ho = run_final_holdout_evaluation(df, plan, specs[-1], prior_holdout_count=0)
    rec = ledger.attach_holdout_evaluation(rec.experiment_id, ho)
    assert export_experiment_report_json(rec) == export_experiment_report_json(rec)
    assert export_experiment_report_markdown(rec) == export_experiment_report_markdown(rec)
    print(f'{name}: CV={rec.status}, Holdout={ho.status}, DevOverlap={plan.dev_holdout_predictor_overlap}, FoldOverlap={plan.max_fold_predictor_overlap}')
"
```

## 5. Launch Streamlit & Verify Live UI Behavior

```powershell
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501` and verify:
1. **Original-dataset isolation**: Apply exploratory cleaning on `Data Health Report`, switch to `Model Evaluation Laboratory`, and confirm the isolation notice states evaluation runs strictly on `df_original`.
2. **Duplicate-aware CV & Dummy Baselines**: Confirm `property_id` / `account_id` / `patient_id` are excluded by default, preview fold sizes and zero predictor overlap, and click **Run Cross-Validation**.
3. **Fair Model Comparison**: Inspect mean ± std, pooled out-of-fold metrics, baseline improvement deltas, and the fold performance chart.
4. **Explicit Reserved Holdout**: Click **Evaluate Selected Model on Reserved Holdout**, verify holdout metrics appear separately from CV, and click a second time to verify the repeated-holdout independence warning.
5. **Stale-Result Disclosure**: Change `CV Folds (K)` or `Split Seed` and confirm the stale-result warning appears without auto-retraining.
6. **Local Report Exports**: Download both JSON and Markdown experiment reports and confirm zero raw dataset rows or individual predictions are present.
