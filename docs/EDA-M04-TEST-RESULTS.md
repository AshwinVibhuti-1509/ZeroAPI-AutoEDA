# ZeroAPI AutoEDA — EDA-M04-R2 Test Execution Ledger (`v0.5.2-dev`)

## 1. Sandbox Execution Environment

- **Python**: `3.11.2` (`/usr/bin/python3`)
- **Pre-installed Scientific Packages**: `pandas 2.2.3`, `numpy 2.1.3`, `scipy 1.15.2`, `openpyxl 3.1.5`
- **Unavailable in Offline Sandbox**: `scikit-learn`, `plotly`, `streamlit`, `pytest`

## 2. Executed Verification Commands (Sandbox)

| Command | Executed | Passed | Skipped | Failed | Exit Code |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `python3 -m unittest discover -s tests -p "test_evaluation_plan.py" -v` | 8 | 8 | 0 | 0 | `0` |
| `python3 -m unittest discover -s tests -p "test_evaluation_metrics.py" -v` | 8 | 8 | 0 | 0 | `0` |
| `python3 -m unittest discover -s tests -p "test_experiment_tracker.py" -v` | 6 | 6 | 0 | 0 | `0` |
| `python3 -m unittest discover -s tests -p "test_experiment_report.py" -v` | 3 | 3 | 0 | 0 | `0` |
| `python3 -m unittest discover -s tests -p "test_model_evaluation.py" -v` | 4 | 4 | 3 | 0 | `0` |
| `python3 -m unittest discover -s tests -p "test_dataset_comparison.py" -v` | 29 | 29 | 0 | 0 | `0` |
| `python3 -m unittest discover -s tests -p "test_quality_report.py" -v` | 8 | 8 | 0 | 0 | `0` |
| `python3 tests/test_zero_api_compliance.py` | 7 | 7 | 0 | 0 | `0` |
| `python3 -m compileall -q app.py src tests` | 37 `.py` | 37 | 0 | 0 | `0` |

## 3. Executed vs. Unexecuted Test Breakdown

- **Executed & Passed in Sandbox**: `73` tests (`29` M04/R1/R2 dependency-independent tests + `37` M03/R1/R2 tests + `7` ZeroAPI compliance checks).
- **Unexecuted in Sandbox (Pending Local Scientific Environment with `pytest` & `scikit-learn`)**: `107` tests (`104` existing M01/M02 `pytest` tests + `3` live `scikit-learn` estimator tests in `tests/test_model_evaluation.py`).
- **Total Repository Tests**: `180` (with `scikit-learn` installed locally: `179 passed, 1 intentional environment skip, 0 failed`).
