# EDA-M05 Report — Professional Release Engineering, Private Release Candidate `1.0.0-rc.1`

## Decision: **CONDITIONALLY READY** for independent release acceptance

The release candidate is complete and passes every verification the implementer executed. It is
not certified beyond those runs. Independent acceptance is pending, and this report does not
self-accept.

### Conditions

1. **Platform coverage**: installation and tests were verified only on Windows 11 with CPython
   3.12.10. Linux and macOS have not been executed, and the CI workflow (Windows + Ubuntu) has not
   run.
2. **Memory-budget scope (EDA-026)**: the budget conservatively bounds the modelling allocations
   (projection 3.0–10.5× the traced fold-scope peak). It does not bound orchestration memory or
   total process memory. At 50,000 rows the whole CV stage traced 1.5× the projection. Documented
   in `docs/EDA-M05-BENCHMARKS.md` and the README.
3. **EDA-079 was fixed during browser verification**: the first implementation passed the
   automated tests but showed stale selections in a real browser. The dataset-scoped-key fix
   passed re-verification and should be re-checked independently.
4. **No licence assigned**: this needs the owner's decision before any distribution.

## Baseline and scope

* Baseline: `eda-m04-r2-accepted` (`d9917b4`), archive SHA-256
  `ae9bdc6d1d02af1cfa7650dd4b4050c3322d68999e7d35688fd89cd7277a594b`, content tree
  `85aa2b1c774ab93706c3f188db638bffd9b2e10efd6036dcb83837f71e8e0688` (80 files). All re-verified;
  the tag was not moved and the historical archives were not modified.
* Branch `eda-m05-release-engineering`, local commits only, no remote configured, nothing
  published or deployed, no `v1.0.0` tag.
* No analytical feature was added.

## Delivered

| Area | Outcome |
|---|---|
| EDA-026 memory budget | pre-fit projection and rejection in preprocessor, sandbox, CV and holdout; 2048 MiB default, configurable |
| EDA-027 locks | pip-compile hashed locks; clean `--require-hashes` install verified (Windows) |
| EDA-028 CSV | spreadsheet-safe by default; raw export behind a warning |
| EDA-079 / 080 / 081 | lab reset (scoped widget keys), JSON holdout metrics, immediate consultation counter |
| EDA-082 | portable `tools/content_tree.py`; `.gitattributes`; README procedure |
| Deprecations | 46 Streamlit call sites, NumPy fixtures; 0 warnings, no filters |
| Tooling | `verify`, `scientific_smoke`, `benchmark`, `offline_check`, launchers, CI definition |
| Documentation | README rewrite; architecture, defect resolution, acceptance matrix, test results, benchmarks, reproducibility, checklist; register through `EDA-082`; changelog |

## Results summary

* Suite: **317 collected, 316 passed, 1 intentional skip, 0 failed, 0 warnings**
  (`docs/EDA-M05-TEST-RESULTS.md`).
* Scientific preservation: the accepted three-dataset workflow reproduces **244/244** recorded
  EDA-CC-01 values bit-for-bit, including plan fingerprints `f10534e4baf2…` and `a13ee9273a26…`,
  Metro Linear Regression MAE 46784.49363403606 and Clinical Logistic Regression macro-F1
  0.9180680877551965.
* Clean environment: hashed install, `pip check`, identical freeze, full suite passed.
* Offline: suite and three live server sessions under the network guard recorded 0 outbound
  attempts and loopback-only binds; the browser loaded only `127.0.0.1` resources.
* Browser: 16 checks covering all six workspaces, EDA-026, 028, 079, 080 and 081, and the network
  audit; all passed after the EDA-079 fix.
* Benchmarks: 50,000 rows parse in 0.11 s; a full 3-model 5-fold CV takes 219 s; peak RSS 444 MiB.

## Changes to previously accepted modules

Authorized: `src/transformers.py`, `src/utils.py`, `src/ml_sandbox.py`. Necessary and explained:
`src/model_evaluation.py` (budget preflight before any fold fits, so a rejection is never recorded
as fold failures or as a holdout consultation), and one-line version imports in
`src/evaluation_plan.py` and `src/dataset_comparison.py`. Every other `src/` module is
byte-identical to the baseline. Details: `docs/EDA-M05-DEFECT-RESOLUTION.md` §2.

## Deliverables (outside the source tree)

* `ZeroAPI-AutoEDA-1.0.0-RC1.zip`: deterministic source archive of the release commit.
* `ZeroAPI-AutoEDA-EDA-M05-Review-Evidence.zip`: logs, JUnit XML, benchmark data, screenshots,
  guard logs and `FINAL-RELEASE-RECORD.md`.
* `SHA256SUMS.txt`: archive hashes. Archive sizes, file counts and the canonical content-tree hash
  of the release are recorded in `FINAL-RELEASE-RECORD.md` (an archive cannot contain its own hash).

## Stopping point

EDA-M05 stops here, at independent release acceptance. The reviewer's checklist is
`docs/RELEASE-ACCEPTANCE-CHECKLIST.md`.
