# ZeroAPI AutoEDA — EDA-M02 Implementation Report (`v0.3.0-dev`)

## 1. Executive Summary

Following independent acceptance audit **EDA-AUD-006** of the `v0.2.5` baseline (`ZeroAPI-AutoEDA-EDA-M01-FINAL.zip`, 73/73 pytest tests passed, M01 statistical core accepted), milestone **EDA-M02 (`v0.3.0-dev`)** introduces a pure-Python, deterministic transformation engine, cryptographic SHA-256 dataset identity, bounded undo/redo history, and versioned local JSON recipe export and replay—while keeping every accepted M01 statistical and ML module under `src/` **100% byte-identical** to `v0.2.5`.

### Resolved Deferred M02 Defects (Pending Independent Audit)
- **EDA-022 (P2 — Upload identity collision)**: Replaced fragile `f"{uploaded.name}:{uploaded.size}"` keys with schema-versioned SHA-256 identity (`src/dataset_identity.py`) separating raw uploaded bytes SHA-256, canonical parsed DataFrame SHA-256, and deterministic sample identity.
- **EDA-023 (P1 — Missing transformation provenance)**: Implemented structured, allowlisted transformation records (`src/transformation_engine.py`) and strict versioned local JSON recipe export, validation, and atomic replay (`src/transformation_recipe.py`).
- **EDA-024 (P2 — Unbounded undo history)**: Replaced unbounded `st.session_state.history` DataFrame snapshots with bounded `TransformationSession` undo/redo management enforcing both snapshot count (`default=20`) and approximate pandas snapshot memory budget (`default=128 MiB`), with seamless replay-based reconstruction of evicted intermediate states.

### Historical Defect Register Corrections (`docs/DEFECT-REGISTER.md`)
Without renumbering any ID, modifying any severity, or altering accepted M01 statistical code, exact original external defect descriptions were restored for `EDA-005`, `EDA-006`, `EDA-007`, `EDA-010`, `EDA-013`, `EDA-016`, and `EDA-019`. `EDA-022`, `EDA-023`, and `EDA-024` are marked **Implemented — Pending Independent Audit (`v0.3.0-dev`)**; `EDA-M04` (`EDA-025`) and `EDA-M05` (`EDA-026`, `EDA-027`, `EDA-028`) deferrals remain unchanged.

---

## 2. Preserved M01 Baseline & Non-Negotiable Constraints

- **Byte-Identical M01 Core**: `src/stats_core.py`, `src/health_report.py`, `src/validation.py`, `src/transformers.py`, `src/visual_studio.py`, `src/ml_sandbox.py`, `src/data_loader.py`, and `src/utils.py` are completely unmodified from accepted `v0.2.5`.
- **Validated ML Isolation (`EDA-001`)**: `app.py::render_ml_sandbox_page()` continues evaluating exclusively on `st.session_state.df_original`.
- **Zero External APIs & Loopback Privacy**: Zero external LLM/AI/network packages or imports; `.streamlit/config.toml` retains `browser.gatherUsageStats = false` and `server.address = "127.0.0.1"`.
- **Zero Dynamic Code Execution**: New stdlib compliance check (`test_no_unsafe_dynamic_code_execution_or_pickle_in_sources`) verifies absence of `eval()`, `exec()`, `pickle`, `marshal`, `shelve`, `dill`, and `cloudpickle` across all Python sources.
- **Out-of-Scope Work Excluded**: No EDA-M03 dataset comparison, no EDA-M04 cross-validation or additional estimators, and no EDA-M05 release automation were added.

---

## 3. Summary of Changes

### Newly Added Files
- `src/dataset_identity.py` — SHA-256 raw-bytes, canonical parsed-DataFrame (`schema_version = 1`), and deterministic sample identity constructors.
- `src/transformation_engine.py` — Allowlisted 7-operation engine reusing `src/health_report.py`, atomic execution, explicit no-op policy, structured provenance records, bounded `TransformationSession` undo/redo controller, and Streamlit-independent `apply_dataset_to_state()` / `sync_session_views()` state transitions.
- `src/transformation_recipe.py` — Strict RFC-8259 JSON recipe export (`allow_nan=False`), schema/size/allowlist/code-injection validation, and atomic fingerprint-verified deterministic replay.
- `examples/example_cleaning_recipe.json` — Small non-personal synthetic inventory recipe with verified schema-v1 intermediate and final SHA-256 fingerprints.
- `tests/test_dataset_identity.py` (7 tests), `tests/test_transformation_engine.py` (7 tests), `tests/test_transformation_recipe.py` (6 tests).
- `docs/EDA-M02-REPORT.md`, `docs/EDA-M02-ARCHITECTURE.md`, `docs/EDA-M02-ACCEPTANCE-MATRIX.md`, `docs/EDA-M02-TEST-RESULTS.md`.

### Modified Files
- `app.py` — Integrated SHA-256 upload identity, transactional cleaning buttons, bounded Undo/Redo/Reset, and dedicated **Transformation History** workspace with explicit user-triggered recipe import/replay.
- `pyproject.toml` — Version bumped to `0.3.0-dev`.
- `docs/DEFECT-REGISTER.md` — Restored exact historical descriptions (`EDA-005`, `006`, `007`, `010`, `013`, `016`, `019`), closed `EDA-047`–`049` per `EDA-AUD-006`, and marked `EDA-022`–`024` as `Implemented — Pending Independent Audit`.
- `tests/test_zero_api_compliance.py` — Updated release version target (`0.3.0-dev`), added SHA-256 upload identity and restored-register assertions, and added 7th stdlib compliance test forbidding `eval`/`exec`/`pickle`.
- `README.md` & `CHANGELOG.md` — Updated for `v0.3.0-dev` (EDA-M02).

---

## 4. Remaining Limitations & Known Boundaries

1. **Same-Dataset Replay Scope**: EDA-M02 recipes replay strictly against a verified identical original dataset (`source_dataset.fingerprint` and `shape` must match). Cross-dataset recipe transfer and generalized fitted-transform reuse are explicitly out of EDA-M02 scope.
2. **Cross-Version Fingerprint Stability**: Parsed DataFrame fingerprints (`FINGERPRINT_SCHEMA_VERSION = 1`) are deterministic within the pinned Python/Pandas 2.x environment; future Pandas major versions that alter default dtype representations would require a schema version bump.
3. **Approximate Snapshot Memory Accounting**: `snapshot_memory_budget_bytes` relies on `DataFrame.memory_usage(deep=True)` over cached undo/redo snapshots (excluding `_original_df`, `_current_df`, and temporary working copies) and is an engineering eviction heuristic rather than a hard OS-level process RSS ceiling.
4. **Local Recipe Metadata Sensitivity**: While raw dataset rows are excluded from exported JSON recipes, column names, designated targets, and fitted parameters (such as per-column fill values or IQR fences) can still reflect sensitive dataset characteristics; recipes must remain strictly local.
5. **Scientific Runtime & Browser Verification Pending**: The build container supplies Python 3.11 standard library only (no `pandas`, `numpy`, `scipy`, `plotly`, `scikit-learn`, `streamlit`, or `pytest` wheels). Full 94-test `pytest -v` execution and interactive Streamlit browser/network-isolated smoke verification remain pending independent local execution.
