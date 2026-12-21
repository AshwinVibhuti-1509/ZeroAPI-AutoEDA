# EDA-M05 Test Results (`1.0.0-rc.1`)

All results below were executed on 2026-12-19 on Windows 11 (10.0.26300), CPython 3.12.10. No
hosted CI was run. Logs are in the review evidence archive (folder names in brackets).

## 1. Final verification gate

`python tools/verify.py --strict-lock` at commit `7e2a8ee` (the release commit differs only in documentation,
`tools/build_release_archive.py` and one assertion in `test_release_engineering.py`) [`final-gate-dev-venv/`]:

| Step | Result |
|---|---|
| compile (app, src, tests, tools) | 52 files, 0 syntax errors |
| pip check | No broken requirements found |
| lock check (`requirements/dev.lock.txt`) | 49 pins, 0 differences |
| pytest | **317 collected: 316 passed, 1 skipped, 0 failed, 0 warnings** |
| compliance (`tests/test_zero_api_compliance.py`) | 7 passed |
| scientific smoke (EDA-CC-01 reference) | 244 checks, 244 bit-identical, 0 failed |

The single skip is intentional: `tests/test_model_evaluation.py:29` exercises the
scikit-learn-unavailable branch, which applies only when scikit-learn is absent.

The release commit is re-verified the same way in the development environment and, from the
extracted release archive, in the clean environment;
those results are recorded in the review
evidence (`final-gate-*`) and summarised in `FINAL-RELEASE-RECORD.md` there, because an archive
cannot contain its own hash.

## 2. Suite composition

| File | Tests | Milestone |
|---|---|---|
| test_content_tree.py | 46 | **M05** (EDA-082) |
| test_csv_export_security.py | 45 | **M05** (EDA-028) |
| test_resource_budget.py | 26 | **M05** (EDA-026) |
| test_release_engineering.py | 8 | **M05** (EDA-027, version, scripts) |
| test_ui_state.py | 7 | **M05** (EDA-079/080/081) |
| test_offline_guard.py | 3 | **M05** (offline guard) |
| test_scientific_smoke.py | 2 | **M05** (scientific preservation) |
| 16 baseline files (M01–M04) | 180 | accepted baseline; 3 expected literals updated (app version `1.0.0-rc.1` in two report tests; `1.0.0rc1` in the pyproject compliance test) and the register test extended to `EDA-082` |
| **Total** | **317** | |

## 3. Other executed verification

| Verification | Result | Evidence |
|---|---|---|
| Clean environment (fresh venv, `--require-hashes` install from `dev.lock.txt`, at `4424325`) | install exit 0; pip check clean; freeze identical to the verified set; suite 302 passed, 1 skipped, 0 failed | [`clean-env/`] |
| Offline: full suite under the process-scoped network guard (at `57a7af9`) | 315 passed, 1 skipped; 0 blocked outbound attempts; binds only on loopback | [`offline/`] |
| Offline: Streamlit server under the guard, 3 browser sessions | 0 outbound attempts; binds only `127.0.0.1:8765` and `127.0.0.1:0` | [`browser/server-guard-*`] |
| Native browser verification (16 checks) | 15 passed. EDA-079 failed on the first implementation, was fixed, and passed on re-test | [`browser/BROWSER-VERIFICATION.md`] |
| Benchmarks (1k / 10k / 50k) | completed; the projection exceeds the traced fold-scope allocation in every case (2.97–10.45×); whole-stage limitation documented | [`benchmark/`], `docs/EDA-M05-BENCHMARKS.md` |
| Content-tree reproduction of the accepted baseline | `85aa2b1c…8e0688`, 80 files, from the M04-R2 archive | `test_reproduces_accepted_baseline_fingerprint` |

## 4. Not executed

* Linux and macOS installation and tests; the hosted CI workflow.
* Opening exported CSV files in a spreadsheet application (deliberately not done).
* Exhausting machine memory to demonstrate rejection (deliberately not done; rejection was shown
  with a 16 MiB budget).
