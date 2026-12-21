# EDA-M05 Acceptance Matrix (`1.0.0-rc.1`)

"Implementer result" means verified by the implementer. Independent acceptance is pending for
every row.

| # | Requirement | Implementation | Verification | Implementer result |
|---|---|---|---|---|
| 1 | Baseline verified, tag unmoved, historical archives untouched | — | archive SHA-256 `ae9bdc6d…`, CC-01 `6398b8ca…`, tree `85aa2b1c…` (80 files); tag `eda-m04-r2-accepted` → `d9917b4` | PASS |
| 2 | Schema and engine versions unchanged; recipes valid | `src/version.py` (app version only) | `test_release_engineering`, recipe replay test | PASS |
| 3 | Statistical semantics preserved | no algorithm changes | scientific smoke 244/244 bit-identical | PASS |
| 4 | Frozen-module changes limited and justified | see `EDA-M05-DEFECT-RESOLUTION.md` §2 | diff against the tag; other `src/` modules byte-identical | PASS (explained) |
| 5 | EDA-026 memory budget | `src/resource_budget.py`, preflight in preprocessor, sandbox, CV, holdout | 26 tests; browser rejection checks 13–14; benchmarks §2 | PASS, with documented scope limitation |
| 6 | EDA-027 dependency locks | pip-compile hashed locks, `requirements/*.in` | clean-venv `--require-hashes` install, pip check, full suite (Windows) | PASS (Windows); Linux not executed |
| 7 | EDA-028 spreadsheet-safe CSV | `src/utils.py`, `app.py` | 45 tests; browser check 12 (served bytes) | PASS |
| 8 | EDA-079 lab reset on dataset replacement | `src/ui_state.py` scoped keys, `app.py` | 7 tests; browser checks 10 (FAIL before fix) and 11 (PASS) | PASS after fix |
| 9 | EDA-080 holdout metrics rendering | `app.py` | AppTest; browser check 8 | PASS |
| 10 | EDA-081 consultation counter | `app.py` | AppTest; browser check 9 | PASS |
| 11 | EDA-082 portable hashing | `tools/content_tree.py`, `.gitattributes`, README | 46 tests including baseline reproduction | PASS |
| 12 | Streamlit and NumPy deprecations fixed without filters | `app.py`, test fixtures | 0 warnings in the full suite | PASS |
| 13 | Benchmarks 1k / 10k / 50k | `tools/benchmark.py` | `EDA-M05-BENCHMARKS.md` | PASS (measured) |
| 14 | Offline runtime verification | `tools/offline_check.py` | suite and 3 server sessions: 0 outbound | PASS (process-scoped; not a certification) |
| 15 | Verification entry point and CI config | `tools/verify.py`, `verify.ps1/.sh`, `ci.yml` | verify PASS locally; CI **not executed** | PASS (local) |
| 16 | Packaging and launchers | `run_app.ps1/.sh`, deterministic ZIP | launcher logic tested; archive integrity recorded in the evidence | PASS |
| 17 | README rewrite | `README.md` | review | PASS |
| 18 | Defect register `EDA-001`..`082` | `docs/DEFECT-REGISTER.md` | compliance test (82 IDs, severities, no deferrals) | PASS |
| 19 | Native browser verification | — | 16 checks, `BROWSER-VERIFICATION.md` | PASS (after the EDA-079 fix) |
| 20 | No publication, deployment, final tag or licence | — | no remote; only tag is `eda-m04-r2-accepted`; nothing deployed; no licence file | PASS |
