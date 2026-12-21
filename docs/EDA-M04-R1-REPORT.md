# ZeroAPI AutoEDA — EDA-M04-R1 Corrective Hardening Report (`v0.5.1-dev`)

## 1. Executive Summary

`EDA-M04-R1` (`v0.5.1-dev`) resolves all seven findings (`EDA-071` through `EDA-077`) identified in independent audit `EDA-AUD-015` of `v0.5.0-dev` while preserving all **11 accepted M01 and M02 production modules byte-for-byte** and preserving all M03 computational algorithms.

**Acceptance Status:** Implemented — Pending Independent Supervisor Audit & Local `scikit-learn` / `pytest` / Streamlit Verification.

## 2. Summary of Defect Fixes (`EDA-071`–`EDA-077`)

1. **`EDA-071` (P0 — Evaluation-Plan Validation Bypass)**: Hardened `validate_plan_against_dataset()` to reconstruct the canonical deterministic `EvaluationPlan` and compare every authoritative field (protocol, fingerprints, cohort mapping, dev/holdout/fold memberships, sizes, group counts, class supports, and verified zero-overlap invariants) using explicit `ValidationError` checks before any estimator runs.
2. **`EDA-072` (P1 — Experiment Record Ownership & Incompatible Holdout Attachment)**: Recursively froze `ExperimentRecord` and `HoldoutEvaluationRecord` via `freeze_value()`/`MappingProxyType`, enforced deep-copied public accessors, rejected duplicate experiment IDs, and enforced atomic plan/model/size/overlap/status validation on `attach_holdout_evaluation()`.
3. **`EDA-073` (P1 — Fair Baseline Comparisons)**: Enforced dummy-only `designated_baseline`, withheld full-plan baseline improvements for failed/partially failed or unequal-support models with explicit unavailability reasons, and configured `connectgaps=False` on fold performance charts in `app.py`.
4. **`EDA-074` (P1 — Numerical Metric & Global Classification Scope)**: Implemented overflow-safe scaled reductions (`_scaled_mean`, `_scaled_median`, `_scaled_std`, `_scaled_percentile`) across regression metrics and fold aggregation (preserving exact `1e308` reductions and flagging overflow warnings whenever overflow occurs), and marked global macro/balanced classification metrics `None` with explicit warnings when any global class has 0 true support.
5. **`EDA-075` (P1 — Holdout Consultation Tracking & Stale Evaluation)**: Added `holdout_membership_fingerprint` on `EvaluationPlan` and cross-experiment consultation accounting in `ExperimentLedger` surviving experiment changes and FIFO eviction, treated missing current plan/config as `stale`, and blocked stale-configuration holdout runs in `app.py`.
6. **`EDA-076` (P2 — Diagnostics & Experiment-History UI)**: Added bounded deterministic regression diagnostic payloads (`<= 500` points: actual-vs-predicted & residual histogram), OOF classification confusion matrix & per-class support displays, and a retained historical experiment browser/exporter in `app.py`.
7. **`EDA-077` (P2 — Complete Markdown Reports & Verification Guide)**: Expanded `export_experiment_report_markdown()` with fold-level details/failures, baseline deltas/reasons, aggregate residual & per-class diagnostics, and actual reserved-holdout metrics while stripping bounded plotting samples from default exports; updated `docs/EDA-M04-LOCAL-VERIFICATION.md` for accurate `176`-test / 1-intentional-skip expectations.
