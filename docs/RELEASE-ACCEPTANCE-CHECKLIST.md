# Release Acceptance Checklist — ZeroAPI AutoEDA `1.0.0-rc.1`

For the **independent reviewer**. The implementer's own results are in
`docs/EDA-M05-TEST-RESULTS.md`. They are evidence to check, not acceptance. Tick each item only
after reproducing it yourself.

## A. Archive integrity

- [ ] `SHA256SUMS.txt` matches both archives (`Get-FileHash -Algorithm SHA256 <zip>` / `sha256sum -c`).
- [ ] The release ZIP CRCs pass and the archive has the single root `zeroapi_autoeda/`.
- [ ] `python tools/content_tree.py ZeroAPI-AutoEDA-1.0.0-RC1.zip --expect <recorded tree hash>` → `MATCH`.
- [ ] After extraction, `python tools/content_tree.py zeroapi_autoeda --expect <same hash>` → `MATCH`.
- [ ] The archive contains no `.git`, `.venv`, caches, personal datasets, credentials or `M05-RESUME.md`.
- [ ] The accepted baseline is unaltered: `ZeroAPI-AutoEDA-EDA-M04-R2.zip` SHA-256 `ae9bdc6d…7a594b`, content tree `85aa2b1c…8e0688` (80 files).

## B. Environment (EDA-027)

- [ ] Fresh venv: `python -m pip install --require-hashes -r requirements/dev.lock.txt` succeeds.
- [ ] `python -m pip check` reports no broken requirements.
- [ ] `python tools/verify.py --strict-lock` → `OVERALL PASS`.
- [ ] Optional, if available: the same on Linux (not executed by the implementer).

## C. Scientific preservation

- [ ] `python tools/scientific_smoke.py` → `failed=0` (244 checks against the recorded EDA-CC-01 values).
- [ ] Schema and engine versions unchanged (fingerprint 3, recipe 2, operation 2, engine `0.3.4-dev`, comparison / quality / experiment report 1, protocol 1).
- [ ] `examples/example_cleaning_recipe.json` replays (test `test_bundled_example_cleaning_recipe_replays_deterministically_with_exact_fingerprints`).
- [ ] Review the diff of the frozen-module changes against `eda-m04-r2-accepted` (`docs/EDA-M05-DEFECT-RESOLUTION.md` §2).

## D. Defects

- [ ] EDA-026: with `ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB=16` and a large input, training is refused before fitting with an explanation; with the default budget, results are unchanged.
- [ ] EDA-028: download the default CSV from a dataset containing `=1+1`, `@SUM(A1)`, `-2+3`, `+cmd`; inspect it **in a text editor** (do not open it in a spreadsheet application). Formula-like cells start with `'`; numbers such as `-5` are unchanged.
- [ ] EDA-079: load sample A, configure the laboratory, load sample B; the dataset-bound selections reset and an info message appears.
- [ ] EDA-080: after a reserved-holdout run the metrics appear as JSON, not `mappingproxy(...)`.
- [ ] EDA-081: the consultation caption shows `1 attempted` right after the first run and `2 attempted` after the second.
- [ ] EDA-082: the content-tree hash is identical on Windows and on a POSIX host for the same archive.
- [ ] `docs/DEFECT-REGISTER.md` lists `EDA-001` to `EDA-082` exactly once with unchanged historical severities.

## E. Runtime, privacy, offline

- [ ] `run_app.ps1` / `run_app.sh` starts the app on `127.0.0.1` only; `.streamlit/config.toml` has `gatherUsageStats = false`.
- [ ] Optional: `python tools/offline_check.py pytest -q` then `python tools/offline_check.py report offline-guard.jsonl` → `PASS`.
- [ ] No external API clients (`tests/test_zero_api_compliance.py`).

## F. Documentation and honesty

- [ ] The README describes installation, launch, budget, CSV safety, verification and hashing accurately.
- [ ] No claim of hosted CI execution, Linux/macOS compatibility, offline certification or final `1.0.0` status.
- [ ] No licence has been assigned without the owner's authorisation.

## Decision

| Reviewer | Date | Decision (ACCEPT / ACCEPT WITH CONDITIONS / REJECT) | Notes |
|---|---|---|---|
| | | | |
