"""
Local Quality Report Exporters — Strict JSON & Escaped Markdown (EDA-M04-R2 / v0.5.2-dev)
=========================================================================================
Generates deterministic, offline-only quality comparison reports from a
`DatasetComparisonResult` in strict JSON (`allow_nan=False`) and sanitized Markdown.

Design guarantees:
- Pure Python stdlib + `src.dataset_comparison` only (zero network, zero remote assets).
- Byte-identical repeated exports for identical comparison results (no nondeterministic timestamps).
- Preserves canonical typed column identities (`column_id`) in JSON and disambiguates
  colliding display names in Markdown (EDA-065).
- Represents unavailable probabilities and statistics explicitly as `null` / `N/A` (EDA-066).
- Never includes raw dataset rows, row-level identifiers, or transformation snapshots.
- Default exports omit detailed category labels and fitted parameter values that could expose
  sensitive individual information; opting in adds an explicit sensitivity disclosure.
- Never claims reports are anonymous or guaranteed privacy-preserving.
"""

from __future__ import annotations

import html
import json
import math
import re
from typing import Any

from src.dataset_comparison import (
    APP_VERSION,
    DatasetComparisonResult,
)

QUALITY_REPORT_SCHEMA_VERSION = 1

PRIVACY_NOTICE_DEFAULT = (
    "This local report contains dataset fingerprints, column names, aggregate statistics, "
    "and transformation metadata. It omits raw dataset rows, detailed category labels, and "
    "fitted parameter values by default. Column names, aggregate summaries, and metadata can "
    "still carry sensitive information; this report is NOT guaranteed anonymous or privacy-preserving."
)

PRIVACY_NOTICE_WITH_DETAILS = (
    "SENSITIVITY DISCLOSURE: This local report was explicitly configured to include detailed "
    "category labels and/or fitted transformation parameters, which may expose sensitive "
    "individual or rare-group values. Raw dataset rows are excluded, but this report is NOT "
    "anonymous or privacy-preserving."
)


def _sanitize_json_value(value: Any) -> Any:
    """Recursively ensure strict JSON-finite plain Python primitives (no NaN/Inf)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    return str(value)


def _escape_md_text(value: Any) -> str:
    """
    Escape user-controlled text for safe Markdown and table-cell rendering.
    Neutralizes raw HTML tags, newlines, table pipes, backticks, and Markdown link/image syntax.
    """
    text = str(value)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = html.escape(text, quote=True)
    for ch in ("\\", "|", "`", "[", "]", "*", "_", "#", "~"):
        text = text.replace(ch, f"\\{ch}")
    return text


def _fmt_num(value: float | int | None, fmt: str = ".4f") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "N/A"
        return format(value, fmt)
    return _escape_md_text(value)


def _fmt_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.2f}%"


def _fmt_ratio_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value * 100.0:.2f}%"


def _disambiguated_col_label(display: str, column_id: str, colliding_displays: set[str]) -> str:
    if display in colliding_displays:
        return f"{display} [{column_id}]"
    return display


def build_quality_report_dict(
    comparison: DatasetComparisonResult,
    *,
    include_category_labels: bool = False,
    include_fitted_parameters: bool = False,
) -> dict[str, Any]:
    """Build a deterministic, strictly JSON-serializable quality report dictionary."""
    if not isinstance(comparison, DatasetComparisonResult):
        raise TypeError("comparison must be a DatasetComparisonResult instance.")

    includes_sensitive_details = bool(include_category_labels or include_fitted_parameters)
    privacy_notice = PRIVACY_NOTICE_WITH_DETAILS if includes_sensitive_details else PRIVACY_NOTICE_DEFAULT

    metrics_dict: dict[str, Any] | None = None
    if comparison.dataset_metrics is not None:
        m = comparison.dataset_metrics
        metrics_dict = {
            "rows": {
                "original": m.original_rows,
                "current": m.current_rows,
                "delta": m.row_delta,
                "retention_rate": m.row_retention_rate,
                "removed_fraction": m.row_removed_fraction,
            },
            "columns": {
                "original": m.original_cols,
                "current": m.current_cols,
                "delta": m.col_delta,
                "roles": {
                    "numeric": {"original": m.original_numeric_cols, "current": m.current_numeric_cols},
                    "categorical": {"original": m.original_categorical_cols, "current": m.current_categorical_cols},
                    "boolean": {"original": m.original_boolean_cols, "current": m.current_boolean_cols},
                    "other_or_unsupported": {
                        "original": m.original_other_or_unsupported_cols,
                        "current": m.current_other_or_unsupported_cols,
                    },
                },
            },
            "cells": {
                "original": m.original_total_cells,
                "current": m.current_total_cells,
                "delta": m.total_cells_delta,
            },
            "missing_cells": {
                "original": m.original_missing_cells,
                "current": m.current_missing_cells,
                "delta": m.missing_cells_delta,
                "original_pct": m.original_missing_cell_pct,
                "current_pct": m.current_missing_cell_pct,
                "pct_point_delta": m.missing_cell_pct_point_delta,
            },
            "rows_with_missing": {
                "original": m.original_rows_with_missing,
                "current": m.current_rows_with_missing,
                "delta": m.rows_with_missing_delta,
                "original_pct": m.original_rows_with_missing_pct,
                "current_pct": m.current_rows_with_missing_pct,
                "pct_point_delta": m.rows_with_missing_pct_point_delta,
            },
            "duplicate_rows": {
                "original": m.original_duplicate_rows,
                "current": m.current_duplicate_rows,
                "delta": m.duplicate_rows_delta,
                "original_pct": m.original_duplicate_row_pct,
                "current_pct": m.current_duplicate_row_pct,
                "pct_point_delta": m.duplicate_row_pct_point_delta,
            },
            "infinite_values": {
                "original": m.original_infinite_values,
                "current": m.current_infinite_values,
                "delta": m.infinite_values_delta,
            },
        }

    schema_dict: dict[str, Any] | None = None
    if comparison.schema_comparison is not None:
        sc = comparison.schema_comparison
        schema_dict = {
            "shared_columns": list(sc.shared_columns),
            "shared_column_ids": list(sc.shared_column_ids),
            "added_columns": list(sc.added_columns),
            "added_column_ids": list(sc.added_column_ids),
            "removed_columns": list(sc.removed_columns),
            "removed_column_ids": list(sc.removed_column_ids),
            "reordered_columns": list(sc.reordered_columns),
            "dtype_changed_columns": list(sc.dtype_changed_columns),
            "role_changed_columns": list(sc.role_changed_columns),
            "categorical_metadata_changed_columns": list(sc.categorical_metadata_changed_columns),
            "column_details": [
                {
                    "column_id": d.column_id,
                    "column": d.column_display,
                    "column_type": d.column_type,
                    "status": d.status,
                    "original_position": d.original_position,
                    "current_position": d.current_position,
                    "reordered": d.reordered,
                    "original_dtype": d.original_dtype,
                    "current_dtype": d.current_dtype,
                    "dtype_changed": d.dtype_changed,
                    "original_role": d.original_role,
                    "current_role": d.current_role,
                    "role_changed": d.role_changed,
                    "categorical_metadata_changed": d.categorical_metadata_changed,
                    "categorical_metadata_note": d.categorical_metadata_note,
                }
                for d in sc.column_diffs
            ],
        }

    missingness_list = [
        {
            "column_id": mc.column_id,
            "column": mc.column_display,
            "status": mc.status,
            "original_missing": mc.original_missing,
            "current_missing": mc.current_missing,
            "original_missing_pct": mc.original_missing_pct,
            "current_missing_pct": mc.current_missing_pct,
            "missing_count_delta": mc.missing_count_delta,
            "missing_pct_point_delta": mc.missing_pct_point_delta,
            "original_row_denominator": mc.original_row_denominator,
            "current_row_denominator": mc.current_row_denominator,
            "attribution": mc.attribution,
            "attribution_note": mc.attribution_note,
        }
        for mc in comparison.missingness_comparison
    ]

    numeric_list = [
        {
            "column_id": nc.column_id,
            "column": nc.column_display,
            "status": nc.status,
            "unavailable_reason": nc.unavailable_reason,
            "finite_counts": {"original": nc.original_finite_count, "current": nc.current_finite_count},
            "missing_counts": {"original": nc.original_missing_count, "current": nc.current_missing_count},
            "infinite_counts": {"original": nc.original_infinite_count, "current": nc.current_infinite_count},
            "mean": {"original": nc.original_mean, "current": nc.current_mean, "delta": nc.mean_delta},
            "median": {"original": nc.original_median, "current": nc.current_median, "delta": nc.median_delta},
            "std": {
                "original": nc.original_std,
                "current": nc.current_std,
                "delta": nc.std_delta,
                "reduction_fraction": nc.std_reduction_fraction,
            },
            "min": {"original": nc.original_min, "current": nc.current_min, "delta": nc.min_delta},
            "max": {"original": nc.original_max, "current": nc.current_max, "delta": nc.max_delta},
            "iqr": {"original": nc.original_iqr, "current": nc.current_iqr, "delta": nc.iqr_delta},
            "skewness": {
                "original": nc.original_skewness,
                "current": nc.current_skewness,
                "delta": nc.skewness_delta,
            },
            "outliers": {
                "iqr": {"original": nc.original_iqr_outliers, "current": nc.current_iqr_outliers},
                "zscore": {"original": nc.original_z_outliers, "current": nc.current_z_outliers},
                "combined": {"original": nc.original_combined_outliers, "current": nc.current_combined_outliers},
            },
            "degenerate_zero_iqr": {
                "original": nc.original_degenerate_zero_iqr,
                "current": nc.current_degenerate_zero_iqr,
            },
            "numerical_overflow": {
                "original": nc.original_numerical_overflow,
                "current": nc.current_numerical_overflow,
            },
            "ks_distance": {
                "value": nc.ks_distance,
                "status": nc.ks_status,
                "unavailable_reason": nc.ks_unavailable_reason,
            },
            "wasserstein_distance": {
                "value": nc.wasserstein_distance,
                "status": nc.wasserstein_status,
                "unavailable_reason": nc.wasserstein_unavailable_reason,
                "unit_note": nc.wasserstein_unit_note,
            },
            "histogram": {
                "status": nc.histogram.status,
                "unavailable_reason": nc.histogram.unavailable_reason,
                "is_constant": nc.histogram.is_constant,
                "normalized": nc.histogram.normalized,
                "requested_bin_count": nc.histogram.requested_bin_count,
                "effective_bin_count": nc.histogram.effective_bin_count,
                "bin_reduction_note": nc.histogram.bin_reduction_note,
            },
            "notes": list(nc.notes),
        }
        for nc in comparison.numeric_comparisons
    ]

    categorical_list = []
    for cc in comparison.categorical_comparisons:
        entry: dict[str, Any] = {
            "column_id": cc.column_id,
            "column": cc.column_display,
            "analytical_role": cc.analytical_role,
            "nonmissing_counts": {
                "original": cc.original_nonmissing_count,
                "current": cc.current_nonmissing_count,
            },
            "missing_counts": {
                "original": cc.original_missing_count,
                "current": cc.current_missing_count,
            },
            "distinct_counts": {
                "original": cc.original_distinct_count,
                "current": cc.current_distinct_count,
                "delta": cc.distinct_count_delta,
                "cardinality_loss_fraction": cc.cardinality_loss_fraction,
            },
            "categories_introduced_count": cc.categories_introduced_count,
            "categories_removed_count": cc.categories_removed_count,
            "top_category_share": {
                "original": cc.original_top_share,
                "current": cc.current_top_share,
                "delta": cc.top_share_delta,
            },
            "tvd": {
                "value": cc.tvd,
                "status": cc.tvd_status,
                "unavailable_reason": cc.tvd_unavailable_reason,
            },
            "denominator_policy": cc.denominator_policy,
            "category_labels_included": bool(include_category_labels),
        }
        if include_category_labels:
            entry["top_category_changes"] = [
                {
                    "category_token": ch.category_token,
                    "category_display": ch.category_display,
                    "original_count": ch.original_count,
                    "current_count": ch.current_count,
                    "original_share": ch.original_share,
                    "current_share": ch.current_share,
                    "share_delta": ch.share_delta,
                }
                for ch in cc.top_category_changes
            ]
            entry["omitted_category_count"] = cc.omitted_category_count
        categorical_list.append(entry)

    corr_dict: dict[str, Any] | None = None
    if comparison.correlation_comparison is not None:
        corr = comparison.correlation_comparison

        def _serialize_pairs(pairs: tuple[Any, ...]) -> list[dict[str, Any]]:
            return [
                {
                    "col_a_id": p.col_a_id,
                    "col_b_id": p.col_b_id,
                    "col_a": p.col_a,
                    "col_b": p.col_b,
                    "method": p.method,
                    "original_r": p.original_r,
                    "current_r": p.current_r,
                    "signed_delta": p.signed_delta,
                    "abs_delta": p.abs_delta,
                    "original_valid_pairs": p.original_valid_pairs,
                    "current_valid_pairs": p.current_valid_pairs,
                    "status": p.status,
                    "unavailable_reason": p.unavailable_reason,
                }
                for p in pairs
            ]

        corr_dict = {
            "analyzed_column_ids": list(corr.analyzed_column_ids),
            "analyzed_columns": list(corr.analyzed_columns),
            "excluded_columns": [{"column": c, "reason": r} for c, r in corr.excluded_columns],
            "truncated_columns": list(corr.truncated_columns),
            "truncation_note": corr.truncation_note,
            "min_valid_pairs": corr.min_valid_pairs,
            "pearson_pairs": _serialize_pairs(corr.pearson_pairs),
            "spearman_pairs": _serialize_pairs(corr.spearman_pairs),
        }

    imp = comparison.transformation_impact
    steps_serialized = []
    for s in imp.steps:
        step_obj: dict[str, Any] = {
            "step_index": s.step_index,
            "operation_id": s.operation_id,
            "operation_type": s.operation_type,
            "input_rows": s.input_rows,
            "output_rows": s.output_rows,
            "removed_rows": s.removed_rows,
            "distinct_changed_retained_cells": s.distinct_changed_retained_cells,
            "total_modification_events": s.total_modification_events,
            "dtype_only_changed_columns": list(s.dtype_only_changed_columns),
            "affected_columns": list(s.affected_columns),
            "effective_protected_columns": list(s.effective_protected_columns),
            "designated_target": s.designated_target,
            "allow_target_modification": s.allow_target_modification,
            "protection_scope": s.protection_scope,
            "warnings": list(s.warnings),
            "summary": s.summary,
        }
        if include_fitted_parameters:
            step_obj["fitted_parameters"] = _sanitize_json_value(s.fitted_parameters)
        steps_serialized.append(step_obj)

    impact_dict = {
        "provenance_status": imp.provenance_status,
        "provenance_note": imp.provenance_note,
        "active_step_count": imp.active_step_count,
        "total_removed_rows": imp.total_removed_rows,
        "cumulative_modification_events": imp.cumulative_modification_events,
        "sum_per_step_distinct_cells": imp.sum_per_step_distinct_cells,
        "workflow_unique_changed_cells": imp.workflow_unique_changed_cells,
        "workflow_unique_cells_note": imp.workflow_unique_cells_note,
        "target_override_steps": list(imp.target_override_steps),
        "fitted_parameters_included": bool(include_fitted_parameters),
        "steps": steps_serialized,
    }

    warnings_list = [
        {
            "code": w.code,
            "level": w.level,
            "column": w.column,
            "column_id": w.column_id,
            "metric_name": w.metric_name,
            "observed_value": w.observed_value,
            "threshold": w.threshold,
            "message": w.message,
            "attribution": w.attribution,
        }
        for w in comparison.advisory_warnings
    ]

    report = {
        "report_schema_version": QUALITY_REPORT_SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "comparison_schema_version": comparison.comparison_schema_version,
        "status": comparison.status,
        "unsupported_reason": comparison.unsupported_reason,
        "privacy_and_scope": {
            "privacy_notice": privacy_notice,
            "raw_rows_included": False,
            "category_labels_included": bool(include_category_labels),
            "fitted_parameters_included": bool(include_fitted_parameters),
            "deterministic_payload": True,
        },
        "dataset_identity": {
            "dataset_name": comparison.dataset_name,
            "fingerprint_schema_version": comparison.fingerprint_schema_version,
            "original_fingerprint": comparison.original_fingerprint,
            "current_fingerprint": comparison.current_fingerprint,
            "datasets_identical": comparison.datasets_identical,
            "original_shape": list(comparison.original_shape),
            "current_shape": list(comparison.current_shape),
        },
        "comparison_config": comparison.config.to_dict(),
        "quality_metrics": metrics_dict,
        "schema_differences": schema_dict,
        "missingness_comparison": missingness_list,
        "numerical_distributions": numeric_list,
        "categorical_summaries": categorical_list,
        "correlation_changes": corr_dict,
        "transformation_impact": impact_dict,
        "advisory_warnings": warnings_list,
        "limitations": list(comparison.limitations),
    }

    return _sanitize_json_value(report)


def export_quality_report_json(
    comparison: DatasetComparisonResult,
    *,
    include_category_labels: bool = False,
    include_fitted_parameters: bool = False,
) -> str:
    """Serialize a deterministic, strict finite JSON quality report (`allow_nan=False`)."""
    payload = build_quality_report_dict(
        comparison,
        include_category_labels=include_category_labels,
        include_fitted_parameters=include_fitted_parameters,
    )
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def export_quality_report_markdown(
    comparison: DatasetComparisonResult,
    *,
    include_category_labels: bool = False,
    include_fitted_parameters: bool = False,
) -> str:
    """Serialize a deterministic, escaped, offline-only Markdown quality report."""
    if not isinstance(comparison, DatasetComparisonResult):
        raise TypeError("comparison must be a DatasetComparisonResult instance.")

    includes_sensitive_details = bool(include_category_labels or include_fitted_parameters)
    privacy_notice = PRIVACY_NOTICE_WITH_DETAILS if includes_sensitive_details else PRIVACY_NOTICE_DEFAULT

    # Detect colliding display names so distinct typed columns remain distinguishable in Markdown (EDA-065)
    colliding_displays: set[str] = set()
    if comparison.schema_comparison is not None:
        counts: dict[str, int] = {}
        for d in comparison.schema_comparison.column_diffs:
            counts[d.column_display] = counts.get(d.column_display, 0) + 1
        colliding_displays = {disp for disp, cnt in counts.items() if cnt > 1}

    lines: list[str] = []
    lines.append("# ZeroAPI AutoEDA — Dataset Comparison & Quality Report")
    lines.append("")
    lines.append(f"- **Report Schema Version:** `{QUALITY_REPORT_SCHEMA_VERSION}`")
    lines.append(f"- **Application Version:** `{_escape_md_text(comparison.app_version)}`")
    lines.append(f"- **Dataset:** {_escape_md_text(comparison.dataset_name)}")
    lines.append(f"- **Comparison Status:** `{_escape_md_text(comparison.status)}`")
    lines.append(f"- **Fingerprint Schema Version:** `{comparison.fingerprint_schema_version}`")
    lines.append(f"- **Original Fingerprint:** `{comparison.original_fingerprint or 'N/A'}`")
    lines.append(f"- **Current Fingerprint:** `{comparison.current_fingerprint or 'N/A'}`")
    lines.append(f"- **Datasets Identical:** `{'Yes' if comparison.datasets_identical else 'No'}`")
    lines.append(
        f"- **Shapes (Original → Current):** `{comparison.original_shape[0]:,} × {comparison.original_shape[1]:,}` → "
        f"`{comparison.current_shape[0]:,} × {comparison.current_shape[1]:,}`"
    )
    lines.append("")
    lines.append("## Privacy & Scope Notice")
    lines.append("")
    lines.append(f"> {_escape_md_text(privacy_notice)}")
    lines.append("")

    if comparison.status != "ok":
        lines.append("## Unsupported Comparison State")
        lines.append("")
        lines.append(_escape_md_text(comparison.unsupported_reason or "Dataset schema is not supported."))
        lines.append("")
    else:
        assert comparison.dataset_metrics is not None
        assert comparison.schema_comparison is not None
        assert comparison.correlation_comparison is not None
        m = comparison.dataset_metrics
        sc = comparison.schema_comparison
        corr = comparison.correlation_comparison

        lines.append("## 1. Dataset-Level Quality Metrics")
        lines.append("")
        lines.append("| Metric | Original | Current | Change |")
        lines.append("| :--- | ---: | ---: | ---: |")
        lines.append(
            f"| Rows | {m.original_rows:,} | {m.current_rows:,} | {m.row_delta:+,} (Retention: {_fmt_ratio_pct(m.row_retention_rate)}) |"
        )
        lines.append(f"| Columns | {m.original_cols:,} | {m.current_cols:,} | {m.col_delta:+,} |")
        lines.append(f"| Total Cells | {m.original_total_cells:,} | {m.current_total_cells:,} | {m.total_cells_delta:+,} |")
        lines.append(
            f"| Missing Cells | {m.original_missing_cells:,} ({_fmt_pct(m.original_missing_cell_pct)}) | "
            f"{m.current_missing_cells:,} ({_fmt_pct(m.current_missing_cell_pct)}) | "
            f"{m.missing_cells_delta:+,} ({_fmt_num(m.missing_cell_pct_point_delta, '+.2f')} pp) |"
        )
        lines.append(
            f"| Rows with Missing | {m.original_rows_with_missing:,} ({_fmt_pct(m.original_rows_with_missing_pct)}) | "
            f"{m.current_rows_with_missing:,} ({_fmt_pct(m.current_rows_with_missing_pct)}) | "
            f"{m.rows_with_missing_delta:+,} ({_fmt_num(m.rows_with_missing_pct_point_delta, '+.2f')} pp) |"
        )
        lines.append(
            f"| Exact Duplicate Rows | {m.original_duplicate_rows:,} ({_fmt_pct(m.original_duplicate_row_pct)}) | "
            f"{m.current_duplicate_rows:,} ({_fmt_pct(m.current_duplicate_row_pct)}) | "
            f"{m.duplicate_rows_delta:+,} ({_fmt_num(m.duplicate_row_pct_point_delta, '+.2f')} pp) |"
        )
        lines.append(
            f"| Infinite Numeric Values | {m.original_infinite_values:,} | {m.current_infinite_values:,} | {m.infinite_values_delta:+,} |"
        )
        lines.append(
            f"| Numeric / Categorical / Boolean / Other Cols | "
            f"{m.original_numeric_cols} / {m.original_categorical_cols} / {m.original_boolean_cols} / {m.original_other_or_unsupported_cols} | "
            f"{m.current_numeric_cols} / {m.current_categorical_cols} / {m.current_boolean_cols} / {m.current_other_or_unsupported_cols} | N/A |"
        )
        lines.append("")

        lines.append("## 2. Schema Differences")
        lines.append("")
        lines.append(f"- **Shared Columns:** {len(sc.shared_columns)}")
        lines.append(f"- **Added Columns:** {len(sc.added_columns)}")
        lines.append(f"- **Removed Columns:** {len(sc.removed_columns)}")
        lines.append(f"- **Reordered Columns:** {len(sc.reordered_columns)}")
        lines.append(f"- **Dtype-Changed Columns:** {len(sc.dtype_changed_columns)}")
        lines.append(f"- **Role-Changed Columns:** {len(sc.role_changed_columns)}")
        lines.append("")
        if sc.column_diffs:
            lines.append("| Column | Status | Original Dtype | Current Dtype | Original Role | Current Role | Reordered |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
            for d in sc.column_diffs:
                lbl = _disambiguated_col_label(d.column_display, d.column_id, colliding_displays)
                lines.append(
                    f"| {_escape_md_text(lbl)} | {d.status} | "
                    f"{_escape_md_text(d.original_dtype or 'N/A')} | {_escape_md_text(d.current_dtype or 'N/A')} | "
                    f"{_escape_md_text(d.original_role or 'N/A')} | {_escape_md_text(d.current_role or 'N/A')} | "
                    f"{'Yes' if d.reordered else 'No'} |"
                )
            lines.append("")

        lines.append("## 3. Missingness Comparison")
        lines.append("")
        if comparison.missingness_comparison:
            lines.append("| Column | Status | Orig Missing | Curr Missing | Delta | Attribution |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | :--- |")
            for mc in comparison.missingness_comparison:
                lbl = _disambiguated_col_label(mc.column_display, mc.column_id, colliding_displays)
                o_str = f"{mc.original_missing:,} ({_fmt_pct(mc.original_missing_pct)})" if mc.original_missing is not None else "N/A"
                c_str = f"{mc.current_missing:,} ({_fmt_pct(mc.current_missing_pct)})" if mc.current_missing is not None else "N/A"
                d_str = f"{mc.missing_count_delta:+,}" if mc.missing_count_delta is not None else "N/A"
                lines.append(
                    f"| {_escape_md_text(lbl)} | {mc.status} | {o_str} | {c_str} | {d_str} | {_escape_md_text(mc.attribution)} |"
                )
            lines.append("")

        lines.append("## 4. Numerical Distribution Comparisons")
        lines.append("")
        if not comparison.numeric_comparisons:
            lines.append("No comparable shared numeric columns.")
            lines.append("")
        else:
            lines.append("| Column | Status | Finite (Orig → Curr) | Mean (Orig → Curr) | Std (Orig → Curr) | KS Distance | Wasserstein (Native Units) |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
            for nc in comparison.numeric_comparisons:
                lbl = _disambiguated_col_label(nc.column_display, nc.column_id, colliding_displays)
                lines.append(
                    f"| {_escape_md_text(lbl)} | {nc.status} | "
                    f"{nc.original_finite_count:,} → {nc.current_finite_count:,} | "
                    f"{_fmt_num(nc.original_mean, '.3f')} → {_fmt_num(nc.current_mean, '.3f')} | "
                    f"{_fmt_num(nc.original_std, '.3f')} → {_fmt_num(nc.current_std, '.3f')} | "
                    f"{_fmt_num(nc.ks_distance, '.4f')} | {_fmt_num(nc.wasserstein_distance, '.4f')} |"
                )
            lines.append("")

        lines.append("## 5. Categorical Distribution Summaries")
        lines.append("")
        if not comparison.categorical_comparisons:
            lines.append("No comparable shared categorical or boolean columns.")
            lines.append("")
        else:
            lines.append("| Column | Role | Non-Missing (Orig → Curr) | Distinct (Orig → Curr) | +Added / -Removed | Top Share (Orig → Curr) | TVD |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
            for cc in comparison.categorical_comparisons:
                lbl = _disambiguated_col_label(cc.column_display, cc.column_id, colliding_displays)
                lines.append(
                    f"| {_escape_md_text(lbl)} | {cc.analytical_role} | "
                    f"{cc.original_nonmissing_count:,} → {cc.current_nonmissing_count:,} | "
                    f"{cc.original_distinct_count:,} → {cc.current_distinct_count:,} | "
                    f"+{cc.categories_introduced_count} / -{cc.categories_removed_count} | "
                    f"{_fmt_ratio_pct(cc.original_top_share)} → {_fmt_ratio_pct(cc.current_top_share)} | "
                    f"{_fmt_num(cc.tvd, '.4f')} |"
                )
            lines.append("")
            if include_category_labels:
                lines.append("### Detailed Category Frequency Shifts (Explicitly Enabled)")
                lines.append("")
                for cc in comparison.categorical_comparisons:
                    if not cc.top_category_changes:
                        continue
                    lbl = _disambiguated_col_label(cc.column_display, cc.column_id, colliding_displays)
                    lines.append(f"#### {_escape_md_text(lbl)}")
                    lines.append("")
                    lines.append("| Category | Orig Count | Curr Count | Orig Share | Curr Share | Share Delta |")
                    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
                    for ch in cc.top_category_changes:
                        delta_str = (
                            f"{_fmt_num(ch.share_delta * 100.0, '+.2f')} pp"
                            if ch.share_delta is not None
                            else "N/A"
                        )
                        lines.append(
                            f"| {_escape_md_text(ch.category_display)} | {ch.original_count:,} | {ch.current_count:,} | "
                            f"{_fmt_ratio_pct(ch.original_share)} | {_fmt_ratio_pct(ch.current_share)} | "
                            f"{delta_str} |"
                        )
                    if cc.omitted_category_count > 0:
                        lines.append("")
                        lines.append(f"*{cc.omitted_category_count:,} additional category/categories omitted from display.*")
                    lines.append("")

        lines.append("## 6. Correlation Changes")
        lines.append("")
        analyzed_labels = [
            _disambiguated_col_label(d, cid, colliding_displays)
            for d, cid in zip(corr.analyzed_columns, corr.analyzed_column_ids)
        ]
        lines.append(
            f"- **Analyzed Numeric Columns ({len(analyzed_labels)}):** "
            + (", ".join(_escape_md_text(c) for c in analyzed_labels) or "None")
        )
        lines.append(f"- **Minimum Valid Pairs:** `{corr.min_valid_pairs}`")
        if corr.truncation_note:
            lines.append(f"- **Column Limit Disclosure:** {_escape_md_text(corr.truncation_note)}")
        if corr.excluded_columns:
            lines.append(
                "- **Excluded Columns:** "
                + "; ".join(f"{_escape_md_text(c)} ({_escape_md_text(r)})" for c, r in corr.excluded_columns)
            )
        lines.append("")
        all_pairs = list(corr.pearson_pairs) + list(corr.spearman_pairs)
        if not all_pairs:
            lines.append("No comparable numeric column pairs.")
            lines.append("")
        else:
            lines.append("| Method | Pair | Original r | Current r | Signed Delta | Valid Pairs (Orig → Curr) | Status |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
            for p in all_pairs:
                la = _disambiguated_col_label(p.col_a, p.col_a_id, colliding_displays)
                lb = _disambiguated_col_label(p.col_b, p.col_b_id, colliding_displays)
                lines.append(
                    f"| {p.method} | {_escape_md_text(la)} vs {_escape_md_text(lb)} | "
                    f"{_fmt_num(p.original_r, '.4f')} | {_fmt_num(p.current_r, '.4f')} | "
                    f"{_fmt_num(p.signed_delta, '+.4f')} | {p.original_valid_pairs:,} → {p.current_valid_pairs:,} | {p.status} |"
                )
            lines.append("")

    imp = comparison.transformation_impact
    lines.append("## 7. Transformation Impact Attribution")
    lines.append("")
    lines.append(f"- **Provenance Status:** `{imp.provenance_status}`")
    lines.append(f"- **Provenance Note:** {_escape_md_text(imp.provenance_note)}")
    lines.append(f"- **Active Steps:** `{imp.active_step_count}`")
    lines.append(f"- **Total Removed Rows:** `{_fmt_num(imp.total_removed_rows)}`")
    lines.append(f"- **Cumulative Modification Events:** `{_fmt_num(imp.cumulative_modification_events)}`")
    lines.append(f"- **Workflow-Wide Unique Changed Cells:** `{_fmt_num(imp.workflow_unique_changed_cells)}` ({_escape_md_text(imp.workflow_unique_cells_note)})")
    lines.append("")
    if imp.steps:
        lines.append("| Step | Operation | Rows (In → Out) | Removed | Step Distinct Changed Cells | Mod Events | Target Override |")
        lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | :--- |")
        for s in imp.steps:
            lines.append(
                f"| {s.step_index} | {_escape_md_text(s.operation_type)} | "
                f"{s.input_rows:,} → {s.output_rows:,} | {s.removed_rows:,} | "
                f"{s.distinct_changed_retained_cells:,} | {s.total_modification_events:,} | "
                f"{'Yes' if s.allow_target_modification else 'No'} |"
            )
        lines.append("")

    lines.append("## 8. Information-Loss & Analytical Advisories")
    lines.append("")
    if not comparison.advisory_warnings:
        lines.append("No advisory thresholds were triggered.")
        lines.append("")
    else:
        lines.append("| Code | Level | Column / Scope | Observed | Threshold | Explanation |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :--- |")
        for w in comparison.advisory_warnings:
            lines.append(
                f"| `{_escape_md_text(w.code)}` | `{_escape_md_text(w.level)}` | "
                f"{_escape_md_text(w.column or 'Dataset')} | {_escape_md_text(w.observed_value)} | "
                f"{_escape_md_text(w.threshold)} | {_escape_md_text(w.message)} |"
            )
        lines.append("")

    lines.append("## 9. Numerical & Interpretation Limitations")
    lines.append("")
    for lim in comparison.limitations:
        lines.append(f"- {_escape_md_text(lim)}")
    lines.append("")

    return "\n".join(lines)
