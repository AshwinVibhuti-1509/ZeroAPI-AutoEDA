"""
Deterministic Local Experiment Report Exporters — Strict JSON & Escaped Markdown (EDA-M04-R2 / v0.5.2-dev)
==========================================================================================================
Pure Python stdlib report exporter (zero scikit-learn, Plotly, Streamlit, or network).

Design guarantees:
- Independent schema version: `EXPERIMENT_REPORT_SCHEMA_VERSION = 1`.
- Byte-identical repeated exports for identical `ExperimentRecord` inputs (excludes `recorded_at_utc`).
- Strict finite JSON (`allow_nan=False`) with explicit `null` for unavailable values.
- Strips any internal bounded plotting samples (`diagnostic_payload`) so individual predictions
  are NEVER exported in default JSON or Markdown reports (EDA-077).
- Complete Markdown report including fold-level results & failures, baseline deltas or
  unavailable reasons, pooled metrics, aggregate diagnostics (residual summaries / confusion
  matrices / per-class metrics), actual reserved-holdout metrics, and warnings (EDA-077).
- Escaped Markdown neutralizing raw HTML, script tags, table pipes, newlines, and link/image syntax.
"""

from __future__ import annotations

import html
import json
import math
import re
from typing import Any

from src.evaluation_plan import APP_VERSION
from src.experiment_tracker import ExperimentRecord

EXPERIMENT_REPORT_SCHEMA_VERSION = 1

EXPERIMENT_PRIVACY_NOTICE = (
    "This local experiment report contains dataset fingerprints, evaluation protocol summaries, "
    "aggregate cross-validation and holdout metrics, and diagnostic summaries. It excludes raw "
    "dataset rows, individual predictions, row-level identifiers, partition membership lists, "
    "fitted estimator states, learned category labels, and fitted preprocessing values. "
    "Column names, aggregate metrics, and metadata may still carry sensitive information; "
    "this report is NOT guaranteed anonymous or privacy-preserving."
)


def _sanitize_json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    return str(value)


def _escape_md(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = html.escape(text, quote=True)
    for ch in ("\\", "|", "`", "[", "]", "*", "_", "#", "~"):
        text = text.replace(ch, f"\\{ch}")
    return text


def _fmt_num(val: float | int | None, fmt: str = ".4f") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}"
    if isinstance(val, float):
        return format(val, fmt) if math.isfinite(val) else "N/A"
    return _escape_md(val)


def _strip_plot_samples_from_model_results(model_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure bounded plotting samples (`diagnostic_payload`) never leak into default reports (EDA-077)."""
    cleaned: list[dict[str, Any]] = []
    for mr in model_results:
        item = dict(mr)
        item.pop("diagnostic_payload", None)
        cleaned.append(item)
    return cleaned


def build_experiment_report_dict(record: ExperimentRecord) -> dict[str, Any]:
    """Build a deterministic, strictly JSON-finite experiment report dictionary."""
    if not isinstance(record, ExperimentRecord):
        raise TypeError("record must be an ExperimentRecord instance.")

    holdout_status = (
        record.holdout_evaluations[-1].status if record.holdout_evaluations else "not_run"
    )

    payload = {
        "experiment_report_schema_version": EXPERIMENT_REPORT_SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "protocol_version": record.protocol_version,
        "privacy_and_scope": {
            "privacy_notice": EXPERIMENT_PRIVACY_NOTICE,
            "raw_rows_included": False,
            "individual_predictions_included": False,
            "partition_membership_included": False,
            "fitted_estimator_state_included": False,
            "learned_category_labels_included": False,
            "fitted_preprocessing_values_included": False,
            "deterministic_payload": True,
        },
        "experiment_identity": {
            "experiment_id": record.experiment_id,
            "config_identity_fingerprint": record.config_identity_fingerprint,
            "original_dataset_fingerprint": record.original_dataset_fingerprint,
            "plan_fingerprint": record.plan_fingerprint,
            "dataset_name": record.dataset_name,
            "target_col": record.target_col,
            "feature_cols": list(record.feature_cols),
            "task_type": record.task_type,
            "status": record.status,
            "designated_baseline": record.designated_baseline,
        },
        "partition_protocol": record.get_plan_summary_copy(),
        "model_configurations": [m.to_dict() for m in record.model_specs],
        "cross_validation_results": _strip_plot_samples_from_model_results(record.get_model_results_copy()),
        "holdout_evaluation": {
            "latest_status": holdout_status,
            "evaluation_count": len(record.holdout_evaluations),
            "evaluations": [h.to_public_dict() for h in record.holdout_evaluations],
        },
        "warnings": list(record.warnings),
        "dependency_versions": record.get_dependency_versions_copy(),
        "limitations": list(record.plan_summary.get("limitations", [])),
    }
    return _sanitize_json(payload)


def export_experiment_report_json(record: ExperimentRecord) -> str:
    """Serialize a deterministic, strict finite JSON experiment report (`allow_nan=False`)."""
    payload = build_experiment_report_dict(record)
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def export_experiment_report_markdown(record: ExperimentRecord) -> str:
    """Serialize a complete, deterministic, HTML/Markdown-escaped local experiment report (EDA-077)."""
    if not isinstance(record, ExperimentRecord):
        raise TypeError("record must be an ExperimentRecord instance.")

    ps = record.get_plan_summary_copy()
    model_results = _strip_plot_samples_from_model_results(record.get_model_results_copy())

    lines: list[str] = []
    lines.append("# ZeroAPI AutoEDA — Machine Learning Evaluation Laboratory Report")
    lines.append("")
    lines.append(f"- **Experiment Report Schema Version:** `{EXPERIMENT_REPORT_SCHEMA_VERSION}`")
    lines.append(f"- **Application Version:** `{_escape_md(record.app_version)}`")
    lines.append(f"- **Evaluation Protocol Version:** `{record.protocol_version}`")
    lines.append(f"- **Experiment ID:** `{_escape_md(record.experiment_id)}`")
    lines.append(f"- **Execution Status:** `{_escape_md(record.status)}`")
    lines.append(f"- **Dataset:** {_escape_md(record.dataset_name)}")
    lines.append(f"- **Original Dataset Fingerprint:** `{_escape_md(record.original_dataset_fingerprint)}`")
    lines.append(f"- **Evaluation Plan Fingerprint:** `{_escape_md(record.plan_fingerprint)}`")
    lines.append(f"- **Task / Target:** `{_escape_md(record.task_type)}` / {_escape_md(record.target_col)}")
    lines.append(
        f"- **Predictors ({len(record.feature_cols)}):** "
        + ", ".join(_escape_md(c) for c in record.feature_cols)
    )
    lines.append(f"- **Designated Dummy Baseline:** {_escape_md(record.designated_baseline)}")
    lines.append("")
    lines.append("## Privacy & Scope Notice")
    lines.append("")
    lines.append(f"> {_escape_md(EXPERIMENT_PRIVACY_NOTICE)}")
    lines.append("")

    lines.append("## 1. Partition Protocol Summary")
    lines.append("")
    lines.append(f"- **Original Rows → Validated Cohort Rows:** `{ps.get('original_row_count', 0):,}` → `{ps.get('cohort_row_count', 0):,}`")
    lines.append(f"- **Development / Reserved Holdout Rows:** `{ps.get('dev_row_count', 0):,}` / `{ps.get('holdout_row_count', 0):,}`")
    lines.append(
        f"- **Requested / Achieved Holdout Fraction:** `{_fmt_num(ps.get('requested_holdout_size'), '.3f')}` / "
        f"`{_fmt_num(ps.get('achieved_holdout_size'), '.3f')}`"
    )
    lines.append(f"- **Duplicate Policy:** `{_escape_md(ps.get('config', {}).get('duplicate_policy', 'N/A'))}`")
    lines.append(f"- **Cross-Validation Folds (K):** `{ps.get('config', {}).get('n_splits', 'N/A')}`")
    lines.append(f"- **Dev/Holdout Predictor Overlap:** `{ps.get('dev_holdout_predictor_overlap', 'N/A')}`")
    lines.append(f"- **Max Fold Predictor Overlap:** `{ps.get('max_fold_predictor_overlap', 'N/A')}`")
    lines.append("")

    lines.append("## 2. Cross-Validation Model Comparison & Baseline Deltas")
    lines.append("")
    if not model_results:
        lines.append("No cross-validation model results recorded.")
        lines.append("")
    elif record.task_type == "regression":
        lines.append("| Model | Status | Mean MAE ± Std | Pooled MAE | Mean RMSE ± Std | Pooled RMSE | Mean R² ± Std | Pooled R² | MAE Impr vs Baseline |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mr in model_results:
            fa = mr.get("fold_aggregates") or {}
            po = mr.get("pooled_metrics") or {}
            bc = mr.get("baseline_comparison") or {}
            mae_a = fa.get("mae") or {}
            rmse_a = fa.get("rmse") or {}
            r2_a = fa.get("r2") or {}
            mae_bc = bc.get("mae") or {}
            impr_str = (
                f"{_fmt_num(mae_bc.get('improvement_delta'), '+.4f')}"
                if mae_bc.get("improvement_delta") is not None
                else f"N/A ({_escape_md(mae_bc.get('relative_unavailable_reason') or 'Unavailable')})"
            )
            lines.append(
                f"| {_escape_md(mr.get('model_name'))} | `{_escape_md(mr.get('status'))}` | "
                f"{_fmt_num(mae_a.get('mean'))} ± {_fmt_num(mae_a.get('std'))} | {_fmt_num(po.get('mae'))} | "
                f"{_fmt_num(rmse_a.get('mean'))} ± {_fmt_num(rmse_a.get('std'))} | {_fmt_num(po.get('rmse'))} | "
                f"{_fmt_num(r2_a.get('mean'))} ± {_fmt_num(r2_a.get('std'))} | {_fmt_num(po.get('r2'))} | {impr_str} |"
            )
        lines.append("")
    else:
        lines.append("| Model | Status | Mean Accuracy ± Std | Pooled Accuracy | Mean Macro F1 ± Std | Pooled Macro F1 | Mean Balanced Acc ± Std | Macro F1 Impr vs Baseline |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mr in model_results:
            fa = mr.get("fold_aggregates") or {}
            po = mr.get("pooled_metrics") or {}
            bc = mr.get("baseline_comparison") or {}
            acc_a = fa.get("accuracy") or {}
            f1_a = fa.get("macro_f1") or {}
            bal_a = fa.get("balanced_accuracy") or {}
            f1_bc = bc.get("macro_f1") or {}
            impr_str = (
                f"{_fmt_num(f1_bc.get('improvement_delta'), '+.4f')}"
                if f1_bc.get("improvement_delta") is not None
                else f"N/A ({_escape_md(f1_bc.get('relative_unavailable_reason') or 'Unavailable')})"
            )
            lines.append(
                f"| {_escape_md(mr.get('model_name'))} | `{_escape_md(mr.get('status'))}` | "
                f"{_fmt_num(acc_a.get('mean'))} ± {_fmt_num(acc_a.get('std'))} | {_fmt_num(po.get('accuracy'))} | "
                f"{_fmt_num(f1_a.get('mean'))} ± {_fmt_num(f1_a.get('std'))} | {_fmt_num(po.get('macro_f1'))} | "
                f"{_fmt_num(bal_a.get('mean'))} ± {_fmt_num(bal_a.get('std'))} | {impr_str} |"
            )
        lines.append("")

    # Detailed fold-level results & aggregate OOF diagnostics (EDA-077)
    if model_results:
        lines.append("## 3. Fold-Level Details & Aggregate Out-of-Fold Diagnostics")
        lines.append("")
        for mr in model_results:
            lines.append(f"### {_escape_md(mr.get('model_name'))} (`{_escape_md(mr.get('status'))}`)")
            lines.append("")
            fold_res = mr.get("fold_results") or []
            if fold_res:
                if record.task_type == "regression":
                    lines.append("| Fold | Status | Train / Val | MAE | RMSE | R² | Error |")
                    lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | :--- |")
                    for fr in fold_res:
                        fm = fr.get("metrics") or {}
                        lines.append(
                            f"| {fr.get('fold_index')} | `{_escape_md(fr.get('status'))}` | "
                            f"{fr.get('train_size', 0):,} / {fr.get('val_size', 0):,} | "
                            f"{_fmt_num(fm.get('mae'))} | {_fmt_num(fm.get('rmse'))} | {_fmt_num(fm.get('r2'))} | "
                            f"{_escape_md(fr.get('error_message') or 'None')} |"
                        )
                else:
                    lines.append("| Fold | Status | Train / Val | Accuracy | Macro F1 | Balanced Acc | Error |")
                    lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | :--- |")
                    for fr in fold_res:
                        fm = fr.get("metrics") or {}
                        lines.append(
                            f"| {fr.get('fold_index')} | `{_escape_md(fr.get('status'))}` | "
                            f"{fr.get('train_size', 0):,} / {fr.get('val_size', 0):,} | "
                            f"{_fmt_num(fm.get('accuracy'))} | {_fmt_num(fm.get('macro_f1'))} | "
                            f"{_fmt_num(fm.get('balanced_accuracy'))} | "
                            f"{_escape_md(fr.get('error_message') or 'None')} |"
                        )
                lines.append("")

            po = mr.get("pooled_metrics") or {}
            if record.task_type == "regression" and po.get("residual_summary"):
                rs = po["residual_summary"]
                lines.append(
                    f"- **Pooled OOF Residual Summary (n={rs.get('n_evaluated', 0):,}):** "
                    f"Mean={_fmt_num(rs.get('mean_residual'))}, Median={_fmt_num(rs.get('median_residual'))}, "
                    f"Std={_fmt_num(rs.get('std_residual'))}, Q25={_fmt_num(rs.get('q25_residual'))}, "
                    f"Q75={_fmt_num(rs.get('q75_residual'))}, MaxAbsErr={_fmt_num(rs.get('max_abs_error'))}"
                )
                lines.append("")
            elif record.task_type == "classification" and po.get("per_class"):
                lines.append("| Class | Support | Predicted | Precision | Recall | F1 |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
                for pc in po["per_class"]:
                    lines.append(
                        f"| {_escape_md(pc.get('label'))} | {pc.get('support', 0):,} | {pc.get('predicted_count', 0):,} | "
                        f"{_fmt_num(pc.get('precision'))} | {_fmt_num(pc.get('recall'))} | {_fmt_num(pc.get('f1'))} |"
                    )
                lines.append("")

            for mw in mr.get("warnings") or []:
                lines.append(f"- *Model Warning:* {_escape_md(mw)}")
            if mr.get("warnings"):
                lines.append("")

    lines.append("## 4. Reserved Holdout Evaluation Results")
    lines.append("")
    if not record.holdout_evaluations:
        lines.append("Reserved holdout evaluation has **not been executed** for this experiment.")
        lines.append("")
    else:
        for h in record.holdout_evaluations:
            hm = h.get_metrics_copy() or {}
            lines.append(
                f"### Holdout Evaluation #{h.evaluation_index} — {_escape_md(h.model_name)} (`{_escape_md(h.status)}`)"
            )
            lines.append("")
            lines.append(
                f"- **Dev / Holdout Sizes:** `{h.dev_size:,}` / `{h.holdout_size:,}` · "
                f"**Dev/Holdout Predictor Overlap:** `{h.dev_holdout_predictor_overlap}`"
            )
            if h.status == "completed" and hm:
                if record.task_type == "regression":
                    lines.append(
                        f"- **Holdout Metrics:** MAE=`{_fmt_num(hm.get('mae'))}`, "
                        f"RMSE=`{_fmt_num(hm.get('rmse'))}`, R²=`{_fmt_num(hm.get('r2'))}`"
                    )
                    if hm.get("residual_summary"):
                        hrs = hm["residual_summary"]
                        lines.append(
                            f"- **Holdout Residual Summary (n={hrs.get('n_evaluated', 0):,}):** "
                            f"Mean={_fmt_num(hrs.get('mean_residual'))}, Median={_fmt_num(hrs.get('median_residual'))}, "
                            f"Std={_fmt_num(hrs.get('std_residual'))}, MaxAbsErr={_fmt_num(hrs.get('max_abs_error'))}"
                        )
                else:
                    lines.append(
                        f"- **Holdout Metrics:** Accuracy=`{_fmt_num(hm.get('accuracy'))}`, "
                        f"Balanced Accuracy=`{_fmt_num(hm.get('balanced_accuracy'))}`, "
                        f"Macro F1=`{_fmt_num(hm.get('macro_f1'))}`, "
                        f"Macro Precision=`{_fmt_num(hm.get('macro_precision'))}`, "
                        f"Macro Recall=`{_fmt_num(hm.get('macro_recall'))}`"
                    )
            if h.error_message:
                lines.append(f"- **Error:** {_escape_md(h.error_message)}")
            for hw in h.warnings:
                lines.append(f"- **Warning:** {_escape_md(hw)}")
            lines.append("")

    lines.append("## 5. Warnings & Limitations")
    lines.append("")
    if record.warnings:
        for w in record.warnings:
            lines.append(f"- **Warning:** {_escape_md(w)}")
    for lim in ps.get("limitations", []):
        lines.append(f"- **Limitation:** {_escape_md(lim)}")
    lines.append("")

    return "\n".join(lines)
