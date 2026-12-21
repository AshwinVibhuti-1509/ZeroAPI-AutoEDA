"""
Local Scikit-Learn Cross-Validation & Reserved-Holdout Runner (EDA-M04-R2 / v0.5.2-dev)
=======================================================================================
Executes duplicate-aware cross-validation and explicit final reserved-holdout evaluation
using accepted M01 `LeakageSafePreprocessor` and actual `scikit-learn` estimators.

Design guarantees:
- Pure Python + Pandas + NumPy + SciPy + optional Scikit-Learn (zero Plotly, zero Streamlit).
- Strictly validates externally supplied `EvaluationPlan` before any estimator runs (EDA-071).
- Enforces dummy-only `designated_baseline` and complete-support baseline eligibility (EDA-073).
- Builds bounded deterministic OOF & holdout regression diagnostic payloads (`<= 500` points)
  kept strictly out of default JSON/Markdown exports (EDA-076 / EDA-077).
- If `scikit-learn` is unavailable, returns an honest `status="unavailable"` limitation
  rather than fabricating or mocking model scores.
- EDA-M05 (`EDA-026`): a row-aware `ResourceBudget` preflight runs for every non-baseline model
  BEFORE any fold or holdout fit. Unsafe configurations raise `ValidationError` without creating
  an experiment or holdout record; the evaluation plan and model settings are never altered.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import math
import platform
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.dataset_comparison import (
    _compute_comparable_histogram,
    build_histogram_plot_spec,
)
from src.evaluation_metrics import (
    aggregate_fold_metrics,
    compare_metric_to_baseline,
    compute_classification_metrics,
    compute_regression_metrics,
)
from src.evaluation_plan import (
    APP_VERSION,
    EVALUATION_PROTOCOL_VERSION,
    EvaluationPlan,
    validate_plan_against_dataset,
)
from src.experiment_tracker import (
    BASELINE_MODEL_NAMES,
    ExperimentLedger,
    ExperimentRecord,
    HoldoutEvaluationRecord,
    ModelSpec,
    build_experiment_config_identity,
)
from src.resource_budget import (
    AllocationEstimate,
    ResourceBudget,
    enforce_allocation_budget,
    estimate_fit_allocation,
    project_encoded_width,
    resolve_budget,
)
from src.validation import ValidationError

MAX_DIAGNOSTIC_PLOT_POINTS = 500

try:
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from src.transformers import LeakageSafePreprocessor

    SKLEARN_AVAILABLE = True
    _SKLEARN_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - environment-dependent
    SKLEARN_AVAILABLE = False
    _SKLEARN_IMPORT_ERROR = str(_exc)


def collect_runtime_dependency_versions() -> dict[str, str | None]:
    """Collect installed local dependency versions for experiment provenance."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("pandas", "numpy", "scipy", "scikit-learn", "plotly", "streamlit"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def build_regression_diagnostic_payload(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    scope: str,
    max_points: int = MAX_DIAGNOSTIC_PLOT_POINTS,
    n_bins: int = 20,
) -> dict[str, Any]:
    """
    Build a deterministic, bounded diagnostic payload for Streamlit regression plotting
    (actual-vs-predicted + residual histogram, EDA-076). Never exported in default reports.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n_total = int(len(yt))
    if n_total == 0 or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return {
            "scope": scope,
            "total_points": n_total,
            "sampled_points": 0,
            "is_sampled": False,
            "actual_sample": [],
            "predicted_sample": [],
            "residual_histogram": None,
        }

    with np.errstate(over="ignore", invalid="ignore"):
        residuals = yt - yp

    # Deterministic evenly-spaced index sampling when n_total > max_points
    if n_total > max_points:
        idx = np.linspace(0, n_total - 1, num=max_points, dtype=int)
        is_sampled = True
    else:
        idx = np.arange(n_total, dtype=int)
        is_sampled = False

    hist_payload: dict[str, Any] | None = None
    if np.all(np.isfinite(residuals)):
        hist = _compute_comparable_histogram(residuals, residuals, n_bins=n_bins, normalize=False)
        if hist.status == "available":
            plot_spec = build_histogram_plot_spec(hist)
            hist_payload = {
                "status": "available",
                "unavailable_reason": None,
                "is_constant": hist.is_constant,
                "requested_bin_count": hist.requested_bin_count,
                "effective_bin_count": hist.effective_bin_count,
                "bin_reduction_note": hist.bin_reduction_note,
                "bin_edges": list(hist.bin_edges),
                "counts": list(hist.original_counts),
                "total_counted": int(sum(hist.original_counts)),
                "coordinate_mode": plot_spec.coordinate_mode,
                "x_values": list(plot_spec.x_values),
                "interval_labels": list(plot_spec.interval_labels),
                "axis_disclosure": plot_spec.axis_disclosure,
            }
        else:
            hist_payload = {
                "status": "unavailable",
                "unavailable_reason": hist.unavailable_reason,
                "is_constant": hist.is_constant,
                "requested_bin_count": hist.requested_bin_count,
                "effective_bin_count": 0,
                "bin_reduction_note": None,
                "bin_edges": [],
                "counts": [],
                "total_counted": 0,
                "coordinate_mode": None,
                "x_values": [],
                "interval_labels": [],
                "axis_disclosure": None,
            }

    return {
        "scope": scope,
        "total_points": n_total,
        "sampled_points": int(len(idx)),
        "is_sampled": is_sampled,
        "actual_sample": [float(v) for v in yt[idx]],
        "predicted_sample": [float(v) for v in yp[idx]],
        "residual_histogram": hist_payload,
    }


def _instantiate_estimator(spec: ModelSpec) -> Any:
    if not SKLEARN_AVAILABLE:
        raise RuntimeError(
            f"scikit-learn is unavailable in this environment ({_SKLEARN_IMPORT_ERROR})."
        )

    if spec.model_name == "Dummy Regressor (Mean)":
        return DummyRegressor(strategy="mean")
    if spec.model_name == "Dummy Regressor (Median)":
        return DummyRegressor(strategy="median")
    if spec.model_name == "Linear Regression":
        return LinearRegression()
    if spec.model_name == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=int(spec.n_estimators or 80),
            max_depth=int(spec.max_depth or 8),
            random_state=spec.random_state,
            n_jobs=1,
        )
    if spec.model_name == "Dummy Classifier (Most Frequent)":
        return DummyClassifier(strategy="most_frequent")
    if spec.model_name == "Dummy Classifier (Prior)":
        return DummyClassifier(strategy="prior")
    if spec.model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=spec.random_state)
    if spec.model_name == "Random Forest Classifier":
        return RandomForestClassifier(
            n_estimators=int(spec.n_estimators or 80),
            max_depth=int(spec.max_depth or 8),
            random_state=spec.random_state,
            n_jobs=1,
        )
    raise ValidationError(f"Unsupported estimator '{spec.model_name}'.")


def preflight_resource_budget(
    X_cohort: pd.DataFrame,
    plan: EvaluationPlan,
    specs: Sequence[ModelSpec],
    *,
    n_train: int,
    n_eval: int,
    budget: ResourceBudget | None = None,
    context: str,
) -> tuple[AllocationEstimate, ...]:
    """
    EDA-026: project the allocation of each non-baseline spec on the largest train/eval partition
    sizes and raise `ValidationError` before any estimator is fitted. Encoded width is bounded on the
    full validated cohort (a superset of every training partition), which never informs any model.
    """
    b = resolve_budget(budget)
    n_classes = len(plan.global_class_labels) if plan.global_class_labels else 1
    widths: dict[int, Any] = {}
    estimates: list[AllocationEstimate] = []
    for sp in specs:
        if sp.is_baseline:
            continue
        if sp.max_categories not in widths:
            widths[sp.max_categories] = project_encoded_width(X_cohort, int(sp.max_categories))
        estimates.append(
            enforce_allocation_budget(
                estimate_fit_allocation(
                    sp.model_name,
                    n_train,
                    n_eval,
                    widths[sp.max_categories],
                    n_estimators=sp.n_estimators,
                    max_depth=sp.max_depth,
                    n_classes=n_classes,
                    n_jobs=1,
                    budget=b,
                    context=f"{context}: {sp.model_name}",
                )
            )
        )
    return tuple(estimates)


def _fit_and_predict_single_split(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    spec: ModelSpec,
    resource_budget: ResourceBudget | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    estimator = _instantiate_estimator(spec)

    if spec.is_baseline:
        x_tr_stub = np.zeros((len(y_train), 1), dtype=float)
        x_ev_stub = np.zeros((len(X_eval), 1), dtype=float)
        estimator.fit(x_tr_stub, y_train.to_numpy())
        preds = np.asarray(estimator.predict(x_ev_stub))
        diag = {
            "preprocessing_mode": "target_only_baseline",
            "encoded_feature_count": 0,
            "dropped_constant_or_null_count": 0,
        }
        return preds, diag

    preprocessor = LeakageSafePreprocessor(
        max_categories=spec.max_categories,
        winsorize_iqr=spec.winsorize_iqr_in_fold,
        max_encoded_features=500,
        resource_budget=resource_budget,
    )
    X_tr_enc = preprocessor.fit_transform(X_train)
    X_ev_enc = preprocessor.transform(X_eval)
    estimator.fit(X_tr_enc, y_train.to_numpy())
    preds = np.asarray(estimator.predict(X_ev_enc))

    dropped_cnt = len(getattr(preprocessor, "dropped_columns_", []))
    enc_count = int(X_tr_enc.shape[1]) if hasattr(X_tr_enc, "shape") and len(X_tr_enc.shape) == 2 else 0
    diag = {
        "preprocessing_mode": "train_only_leakage_safe_preprocessor",
        "encoded_feature_count": enc_count,
        "dropped_constant_or_null_count": dropped_cnt,
    }
    return preds, diag


def _evaluate_single_model_cv(
    X_cohort: pd.DataFrame,
    y_cohort: pd.Series,
    plan: EvaluationPlan,
    spec: ModelSpec,
    resource_budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    fold_results: list[dict[str, Any]] = []
    oof_true: list[Any] = []
    oof_pred: list[Any] = []
    model_warnings: list[str] = []
    failed_folds = 0

    for fold in plan.folds:
        X_tr = X_cohort.iloc[list(fold.train_positions)]
        y_tr = y_cohort.iloc[list(fold.train_positions)]
        X_va = X_cohort.iloc[list(fold.val_positions)]
        y_va = y_cohort.iloc[list(fold.val_positions)]

        try:
            preds, diag = _fit_and_predict_single_split(X_tr, y_tr, X_va, spec, resource_budget)
            if plan.config.task_type == "regression":
                m_res = compute_regression_metrics(y_va.to_numpy(dtype=float), np.asarray(preds, dtype=float))
                metrics_dict = m_res.to_dict()
                fold_warns = list(m_res.warnings)
            else:
                assert plan.global_class_labels is not None
                m_res = compute_classification_metrics(
                    y_va.tolist(), preds.tolist(), plan.global_class_labels
                )
                metrics_dict = m_res.to_dict()
                fold_warns = list(m_res.warnings)

            oof_true.extend(y_va.tolist())
            oof_pred.extend(preds.tolist())
            fold_results.append({
                "fold_index": fold.fold_index,
                "status": "completed",
                "train_size": fold.train_size,
                "val_size": fold.val_size,
                "preprocessing_diagnostics": diag,
                "metrics": metrics_dict,
                "warnings": fold_warns,
                "error_message": None,
            })
        except Exception as exc:
            failed_folds += 1
            model_warnings.append(f"Fold {fold.fold_index} failed: {exc}")
            fold_results.append({
                "fold_index": fold.fold_index,
                "status": "failed",
                "train_size": fold.train_size,
                "val_size": fold.val_size,
                "preprocessing_diagnostics": None,
                "metrics": None,
                "warnings": [],
                "error_message": str(exc),
            })

    total_folds = len(plan.folds)
    if failed_folds == 0:
        model_status = "completed"
    elif failed_folds < total_folds:
        model_status = "partially_failed"
    else:
        model_status = "failed"

    if plan.config.task_type == "regression":
        metric_names = ("mae", "rmse", "r2")
    else:
        metric_names = ("accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall")

    fold_aggregates: dict[str, Any] = {}
    for m_name in metric_names:
        vals = [
            fr["metrics"].get(m_name) if (fr["status"] == "completed" and fr["metrics"] is not None) else None
            for fr in fold_results
        ]
        fold_aggregates[m_name] = aggregate_fold_metrics(m_name, vals).to_dict()

    pooled_metrics: dict[str, Any] | None = None
    diag_payload: dict[str, Any] | None = None
    if model_status == "completed" and oof_true:
        if plan.config.task_type == "regression":
            yt_oof = np.asarray(oof_true, dtype=float)
            yp_oof = np.asarray(oof_pred, dtype=float)
            pooled_metrics = compute_regression_metrics(yt_oof, yp_oof).to_dict()
            diag_payload = build_regression_diagnostic_payload(
                yt_oof, yp_oof, scope="development_out_of_fold"
            )
        else:
            assert plan.global_class_labels is not None
            pooled_metrics = compute_classification_metrics(
                oof_true, oof_pred, plan.global_class_labels
            ).to_dict()
    elif model_status == "partially_failed":
        model_warnings.append(
            "Partial fold results preserved for diagnostics only: pooled out-of-fold metrics and "
            "full-plan baseline comparisons are withheld because incomplete fold support is not "
            "comparable to complete models."
        )

    return {
        "model_name": spec.model_name,
        "model_spec": spec.to_dict(),
        "model_spec_fingerprint": spec.spec_fingerprint(),
        "is_baseline": spec.is_baseline,
        "status": model_status,
        "completed_fold_count": total_folds - failed_folds,
        "failed_fold_count": failed_folds,
        "fold_results": fold_results,
        "fold_aggregates": fold_aggregates,
        "pooled_metrics": pooled_metrics,
        "diagnostic_payload": diag_payload,
        "baseline_comparison": None,
        "warnings": model_warnings,
    }


def _attach_fair_baseline_comparisons(
    results_list: list[dict[str, Any]],
    designated_baseline: str,
) -> None:
    """
    Attach fair baseline comparisons enforcing complete, matching fold support (EDA-073).
    Partially failed or failed candidates receive explicit unavailable entries rather than
    misleading improvements over different validation supports.
    """
    baseline_entry = next((r for r in results_list if r["model_name"] == designated_baseline), None)
    base_complete = baseline_entry is not None and baseline_entry["status"] == "completed"
    base_aggs = baseline_entry["fold_aggregates"] if baseline_entry is not None else {}

    for mr in results_list:
        comp_map: dict[str, Any] = {}
        cand_complete = mr["status"] == "completed"
        for m_name, agg in mr["fold_aggregates"].items():
            base_agg = base_aggs.get(m_name, {})
            base_mean = base_agg.get("mean")
            cand_mean = agg.get("mean")
            if not base_complete:
                comp_map[m_name] = compare_metric_to_baseline(
                    m_name,
                    cand_mean,
                    base_mean,
                    eligible=False,
                    ineligible_reason=(
                        f"Designated baseline '{designated_baseline}' did not complete all folds; "
                        "full-plan baseline comparison is unavailable."
                    ),
                ).to_dict()
            elif not cand_complete:
                comp_map[m_name] = compare_metric_to_baseline(
                    m_name,
                    cand_mean,
                    base_mean,
                    eligible=False,
                    ineligible_reason=(
                        f"Candidate model '{mr['model_name']}' has status '{mr['status']}' "
                        f"({mr['completed_fold_count']}/{mr['completed_fold_count'] + mr['failed_fold_count']} folds); "
                        "partial fold support cannot be fairly compared against the full-plan baseline."
                    ),
                ).to_dict()
            else:
                def _valid_fold_ids(entry: dict[str, Any], metric_key: str) -> tuple[int, ...]:
                    ids: list[int] = []
                    for fr in entry.get("fold_results") or []:
                        if fr.get("status") == "completed" and isinstance(fr.get("metrics"), dict):
                            v = fr["metrics"].get(metric_key)
                            if v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                                ids.append(int(fr["fold_index"]))
                    return tuple(sorted(ids))

                cand_ids = _valid_fold_ids(mr, m_name)
                base_ids = _valid_fold_ids(baseline_entry, m_name) if baseline_entry is not None else ()
                if cand_ids != base_ids:
                    comp_map[m_name] = compare_metric_to_baseline(
                        m_name,
                        cand_mean,
                        base_mean,
                        eligible=False,
                        ineligible_reason=(
                            f"Different valid fold support for '{m_name}' "
                            f"(candidate folds {list(cand_ids)} vs baseline folds {list(base_ids)}); "
                            "comparison unavailable."
                        ),
                    ).to_dict()
                else:
                    comp_map[m_name] = compare_metric_to_baseline(
                        m_name, cand_mean, base_mean, eligible=True
                    ).to_dict()
        mr["baseline_comparison"] = comp_map


def run_cross_validation_experiment(
    df_original: pd.DataFrame,
    plan: EvaluationPlan,
    model_specs: Sequence[ModelSpec],
    *,
    designated_baseline: str,
    dataset_name: str = "In-memory dataset",
    ledger: ExperimentLedger | None = None,
    resource_budget: ResourceBudget | None = None,
) -> ExperimentRecord:
    """
    Execute fair duplicate-aware cross-validation across all compatible `model_specs` on `plan`.
    Validates `plan` integrity strictly (EDA-071) and requires `designated_baseline` to be a
    supported Dummy estimator (EDA-073).
    """
    X_cohort, y_cohort = validate_plan_against_dataset(plan, df_original)
    specs = tuple(model_specs)
    if not specs:
        raise ValidationError("Select at least one model or baseline to evaluate.")
    for sp in specs:
        if sp.task_type != plan.config.task_type:
            raise ValidationError(
                f"Model '{sp.model_name}' task_type '{sp.task_type}' does not match plan task '{plan.config.task_type}'."
            )
    spec_names = [sp.model_name for sp in specs]
    if len(set(spec_names)) != len(spec_names):
        raise ValidationError("Duplicate model names in model_specs are not permitted.")
    if designated_baseline not in BASELINE_MODEL_NAMES:
        raise ValidationError(
            f"Designated baseline '{designated_baseline}' must be an actual supported Dummy estimator "
            f"(not a trained model)."
        )
    if designated_baseline not in spec_names:
        raise ValidationError(
            f"Designated baseline '{designated_baseline}' must be included in model_specs."
        )
    budget = resolve_budget(resource_budget)
    if SKLEARN_AVAILABLE and plan.folds:
        preflight_resource_budget(
            X_cohort,
            plan,
            specs,
            n_train=max(f.train_size for f in plan.folds),
            n_eval=max(f.val_size for f in plan.folds),
            budget=budget,
            context="Model Evaluation Laboratory cross-validation",
        )

    cfg_id_fp = build_experiment_config_identity(
        plan.original_dataset_fingerprint,
        plan.plan_fingerprint,
        specs,
        designated_baseline,
    )
    exp_id = ledger.next_experiment_id() if ledger is not None else "exp_0001"
    dep_versions = collect_runtime_dependency_versions()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not SKLEARN_AVAILABLE:
        rec = ExperimentRecord(
            experiment_id=exp_id,
            config_identity_fingerprint=cfg_id_fp,
            original_dataset_fingerprint=plan.original_dataset_fingerprint,
            plan_fingerprint=plan.plan_fingerprint,
            protocol_version=EVALUATION_PROTOCOL_VERSION,
            app_version=APP_VERSION,
            dataset_name=dataset_name,
            target_col=plan.config.target_col,
            feature_cols=plan.config.feature_cols,
            task_type=plan.config.task_type,
            status="unavailable",
            designated_baseline=designated_baseline,
            plan_summary=plan.summary_dict(),
            model_specs=specs,
            model_results=(),
            holdout_evaluations=(),
            warnings=(
                f"scikit-learn is not installed in this environment ({_SKLEARN_IMPORT_ERROR}); "
                "estimator fitting is unavailable. Install requirements.txt locally to execute models.",
            ),
            dependency_versions=dep_versions,
            recorded_at_utc=now_utc,
        )
        return ledger.record_experiment(rec) if ledger is not None else rec

    results_list = [_evaluate_single_model_cv(X_cohort, y_cohort, plan, sp, budget) for sp in specs]
    _attach_fair_baseline_comparisons(results_list, designated_baseline)

    statuses = {r["status"] for r in results_list}
    if statuses == {"completed"}:
        overall_status = "completed"
    elif statuses == {"failed"}:
        overall_status = "failed"
    else:
        overall_status = "partially_failed"

    exp_warnings = list(plan.warnings)
    if overall_status != "completed":
        exp_warnings.append(
            f"Experiment finished with status '{overall_status}'; partially failed models cannot "
            "be ranked as complete experiments."
        )

    rec = ExperimentRecord(
        experiment_id=exp_id,
        config_identity_fingerprint=cfg_id_fp,
        original_dataset_fingerprint=plan.original_dataset_fingerprint,
        plan_fingerprint=plan.plan_fingerprint,
        protocol_version=EVALUATION_PROTOCOL_VERSION,
        app_version=APP_VERSION,
        dataset_name=dataset_name,
        target_col=plan.config.target_col,
        feature_cols=plan.config.feature_cols,
        task_type=plan.config.task_type,
        status=overall_status,  # type: ignore[arg-type]
        designated_baseline=designated_baseline,
        plan_summary=plan.summary_dict(),
        model_specs=specs,
        model_results=tuple(results_list),
        holdout_evaluations=(),
        warnings=tuple(exp_warnings),
        dependency_versions=dep_versions,
        recorded_at_utc=now_utc,
    )
    return ledger.record_experiment(rec) if ledger is not None else rec


def run_final_holdout_evaluation(
    df_original: pd.DataFrame,
    plan: EvaluationPlan,
    model_spec: ModelSpec,
    *,
    prior_holdout_count: int = 0,
    resource_budget: ResourceBudget | None = None,
) -> HoldoutEvaluationRecord:
    """
    Explicitly fit a fresh pipeline & estimator on the complete development cohort and evaluate
    strictly on the reserved holdout partition (EDA-071 / EDA-075 / EDA-076).
    """
    X_cohort, y_cohort = validate_plan_against_dataset(plan, df_original)
    if model_spec.task_type != plan.config.task_type:
        raise ValidationError("model_spec.task_type does not match plan.config.task_type.")

    eval_idx = prior_holdout_count + 1
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    warns: list[str] = []
    if prior_holdout_count >= 1:
        warns.append(
            f"Reserved holdout has been consulted {eval_idx} time(s) in this session; repeatedly "
            "consulting the same holdout during model selection undermines its independence and "
            "can bias final performance estimates."
        )

    if not SKLEARN_AVAILABLE:
        warns.append(
            f"scikit-learn is unavailable in this environment ({_SKLEARN_IMPORT_ERROR}); "
            "final holdout evaluation could not execute."
        )
        return HoldoutEvaluationRecord(
            evaluation_index=eval_idx,
            status="unavailable",
            model_name=model_spec.model_name,
            model_spec_fingerprint=model_spec.spec_fingerprint(),
            plan_fingerprint=plan.plan_fingerprint,
            dev_size=len(plan.dev_positions),
            holdout_size=len(plan.holdout_positions),
            dev_holdout_predictor_overlap=plan.dev_holdout_predictor_overlap,
            holdout_class_counts=plan.holdout_class_counts,
            metrics=None,
            warnings=tuple(warns),
            error_message=f"scikit-learn unavailable: {_SKLEARN_IMPORT_ERROR}",
            recorded_at_utc=now_utc,
            diagnostic_payload=None,
        )

    # EDA-026: reject before fitting; raises ValidationError so no holdout record is created.
    budget = resolve_budget(resource_budget)
    preflight_resource_budget(
        X_cohort,
        plan,
        (model_spec,),
        n_train=len(plan.dev_positions),
        n_eval=len(plan.holdout_positions),
        budget=budget,
        context="Model Evaluation Laboratory reserved holdout",
    )

    X_dev = X_cohort.iloc[list(plan.dev_positions)]
    y_dev = y_cohort.iloc[list(plan.dev_positions)]
    X_ho = X_cohort.iloc[list(plan.holdout_positions)]
    y_ho = y_cohort.iloc[list(plan.holdout_positions)]

    try:
        preds, diag = _fit_and_predict_single_split(X_dev, y_dev, X_ho, model_spec, budget)
        diag_payload: dict[str, Any] | None = None
        if plan.config.task_type == "regression":
            yt_ho = y_ho.to_numpy(dtype=float)
            yp_ho = np.asarray(preds, dtype=float)
            m_res = compute_regression_metrics(yt_ho, yp_ho)
            metrics_dict = m_res.to_dict()
            warns.extend(m_res.warnings)
            diag_payload = build_regression_diagnostic_payload(
                yt_ho, yp_ho, scope="reserved_holdout"
            )
        else:
            assert plan.global_class_labels is not None
            m_res = compute_classification_metrics(
                y_ho.tolist(), preds.tolist(), plan.global_class_labels
            )
            metrics_dict = m_res.to_dict()
            warns.extend(m_res.warnings)
        metrics_dict["preprocessing_diagnostics"] = diag
        return HoldoutEvaluationRecord(
            evaluation_index=eval_idx,
            status="completed",
            model_name=model_spec.model_name,
            model_spec_fingerprint=model_spec.spec_fingerprint(),
            plan_fingerprint=plan.plan_fingerprint,
            dev_size=len(plan.dev_positions),
            holdout_size=len(plan.holdout_positions),
            dev_holdout_predictor_overlap=plan.dev_holdout_predictor_overlap,
            holdout_class_counts=plan.holdout_class_counts,
            metrics=metrics_dict,
            warnings=tuple(warns),
            error_message=None,
            recorded_at_utc=now_utc,
            diagnostic_payload=diag_payload,
        )
    except Exception as exc:
        return HoldoutEvaluationRecord(
            evaluation_index=eval_idx,
            status="failed",
            model_name=model_spec.model_name,
            model_spec_fingerprint=model_spec.spec_fingerprint(),
            plan_fingerprint=plan.plan_fingerprint,
            dev_size=len(plan.dev_positions),
            holdout_size=len(plan.holdout_positions),
            dev_holdout_predictor_overlap=plan.dev_holdout_predictor_overlap,
            holdout_class_counts=plan.holdout_class_counts,
            metrics=None,
            warnings=tuple(warns),
            error_message=str(exc),
            recorded_at_utc=now_utc,
            diagnostic_payload=None,
        )
