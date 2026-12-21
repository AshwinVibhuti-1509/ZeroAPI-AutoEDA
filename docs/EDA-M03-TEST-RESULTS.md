# ZeroAPI AutoEDA — EDA-M03 Test Verification Ledger (`v0.4.2-dev` — `EDA-M03-R2`)

## 1. Sandbox Execution Environment

- **Python**: `3.11.2` (`/usr/bin/python3`)
- **Installed Scientific Dependencies**: `pandas 2.2.3`, `numpy 2.1.3`, `scipy 1.15.2`, `openpyxl 3.1.5`
- **Unavailable in Sandbox (No Outbound Network / No `pip install`)**: `pytest`, `streamlit`, `plotly`, `scikit-learn`

## 2. Executed Commands & Observed Results (Sandbox)

| Command | Tests Collected / Run | Passed | Failed | Exit Code | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `python3 -m unittest discover -s tests -p "test_dataset_comparison.py" -v` | 29 | 29 | 0 | `0` | Analytical assertions for comparison engine |
| `python3 -m unittest discover -s tests -p "test_quality_report.py" -v` | 8 | 8 | 0 | `0` | Determinism, strict JSON, privacy defaults, Markdown escaping |
| `python3 tests/test_zero_api_compliance.py` | 7 | 7 | 0 | `0` | Zero-API, privacy config, ML isolation, `0.4.0-dev`, 61-ID register, pure M03 imports |
| `python3 -m compileall -q app.py src tests` | 27 `.py` files | 27 | 0 | `0` | Clean syntax compilation |

## 3. End-to-End Synthetic Smoke Tests (Executed in Sandbox)

All three built-in synthetic datasets (`seed=42`) were executed through `load_sample_with_identity` → `TransformationSession` → `apply_recommended_fixes(cap_outliers=True)` → `compare_datasets` → `export_quality_report_json` & `export_quality_report_markdown` (twice each for determinism) with original dataset SHA-256 immutability verified:

| Synthetic Dataset | Rows (Orig → Curr) | Retention | Missing (Orig → Curr) | Duplicates (Orig → Curr) | Advisories | JSON / MD Bytes | Deterministic & Immutable |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Metro Housing Market | 256 → 250 | 97.7% | 13 → 0 | 6 → 0 | 2 | 48,135 / 10,580 | Verified |
| SaaS Customer Churn | 245 → 240 | 98.0% | 10 → 0 | 5 → 0 | 1 | 29,945 / 7,277 | Verified |
| Clinical Biomarkers | 224 → 220 | 98.2% | 7 → 0 | 4 → 0 | 1 | 39,759 / 8,806 | Verified |

## 4. Pending Local Verification Commands (Windows PowerShell)

Full 148-test `pytest` execution (111 preserved M01/M02 tests + 37 M03/R1/R2 `unittest` tests) and live Streamlit browser verification must be run locally:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m compileall -q app.py src tests
python tests\test_zero_api_compliance.py
python -m pytest -v
python -m streamlit run app.py
```
