"""
ZeroAPI AutoEDA — Local Statistical Data Science Web Application (EDA-M05 / v1.0.0-rc.1)
==========================================================================================
Runs 100% locally using Streamlit, Pandas, NumPy, SciPy, Plotly, and Scikit-Learn.
Zero external LLM APIs, zero cloud inference calls, telemetry disabled, localhost-bound.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import SAMPLE_DATASETS
from src.dataset_comparison import (
    ComparisonConfig,
    DatasetComparisonResult,
    build_comparison_cache_key,
    build_histogram_plot_spec,
    compare_datasets,
)
from src.dataset_identity import (
    FINGERPRINT_SCHEMA_VERSION,
    DatasetIdentity,
    compute_raw_bytes_fingerprint,
    load_sample_with_identity,
    load_uploaded_with_identity,
    unfreeze_value,
)
from src.quality_report import (
    PRIVACY_NOTICE_DEFAULT,
    PRIVACY_NOTICE_WITH_DETAILS,
    export_quality_report_json,
    export_quality_report_markdown,
)
from src.health_report import (
    compute_health_report,
    resolve_effective_protected_columns,
)
from src.evaluation_plan import (
    DEFAULT_CV_FOLDS,
    MAX_CV_FOLDS,
    MIN_CV_FOLDS,
    EvaluationPlanConfig,
    build_evaluation_plan,
)
from src.experiment_report import (
    EXPERIMENT_PRIVACY_NOTICE,
    export_experiment_report_json,
    export_experiment_report_markdown,
)
from src.experiment_tracker import (
    SUPPORTED_CLASSIFICATION_MODELS,
    SUPPORTED_REGRESSION_MODELS,
    ExperimentLedger,
    ModelSpec,
    build_experiment_config_identity,
)
from src.ml_sandbox import train_baseline_model
from src.model_evaluation import (
    SKLEARN_AVAILABLE,
    run_cross_validation_experiment,
    run_final_holdout_evaluation,
)
from src.transformation_engine import (
    TransformationSession,
    apply_dataset_to_state,
    build_ml_evaluation_config,
    cache_ml_result,
    resolve_cached_ml_result,
    sync_session_views,
)
from src.transformation_recipe import (
    RECIPE_PRIVACY_NOTICE,
    export_session_recipe_json,
    replay_recipe_json_on_session,
)
from src.utils import (
    RAW_CSV_EXPORT_WARNING,
    dataframe_to_csv_bytes,
    dataframe_to_csv_export,
    format_bytes,
    format_optional_metric,
)
from src.resource_budget import BUDGET_ENV_VAR, ResourceBudget
from src.ui_state import lab_widget_key, reconcile_lab_widget_state
from src.version import APP_VERSION
from src.validation import (
    ValidationError,
    detect_identifier_columns,
    is_true_numeric_series,
    suggest_task_type,
)
from src.visual_studio import (
    build_correlation_heatmap,
    build_distribution_histogram,
    build_scatter_with_trendline,
    get_top_correlations,
)

st.set_page_config(
    page_title="ZeroAPI AutoEDA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_session() -> TransformationSession:
    return st.session_state.tx_session


def _init_session_state() -> None:
    """Initialize immutable original dataset, content identity, and bounded transformation session."""
    if "tx_session" not in st.session_state:
        default_df, default_identity = load_sample_with_identity("Metro Housing Market", seed=42)
        apply_dataset_to_state(
            st.session_state,
            default_df,
            default_identity,
            default_protected_columns=detect_identifier_columns(default_df),
        )
        st.session_state.last_uploaded_raw_fp = None


def _apply_exploratory_operation(
    operation_type: str,
    parameters: dict[str, Any] | None = None,
    protected_columns: list[str] | None = None,
    designated_target: str | None = None,
    allow_target_modification: bool = False,
) -> None:
    """Execute a single allowlisted exploratory operation atomically and sync session views."""
    session = _get_session()
    try:
        record = session.apply_operation(
            operation_type=operation_type,
            parameters=parameters,
            protected_columns=protected_columns,
            designated_target=designated_target,
            allow_target_modification=allow_target_modification,
        )
    except ValidationError as exc:
        st.session_state.last_op_notice = ("error", str(exc))
        return

    sync_session_views(st.session_state, session)
    if record.outcome == "no_op":
        st.session_state.last_op_notice = ("info", record.summary)
    else:
        st.session_state.last_op_notice = ("success", record.summary)
        st.rerun()


def _format_source_identity_caption(identity: DatasetIdentity) -> str:
    if identity.source_kind == "upload":
        raw_abbr = identity.abbreviated_raw_fingerprint() or "N/A"
        fmt = identity.parser_settings.get("file_format", "file")
        enc = identity.parser_settings.get("encoding")
        enc_part = f", {enc}" if enc else ""
        size_part = (
            f", {format_bytes(identity.raw_byte_size)}"
            if identity.raw_byte_size is not None
            else ""
        )
        return f"Upload ({fmt}{enc_part}{size_part}) · Raw SHA-256: `{raw_abbr}`"
    if identity.source_kind == "sample":
        return (
            f"Sample ({identity.sample_generator}, seed={identity.sample_seed}, "
            f"v{identity.sample_schema_version})"
        )
    return "In-memory dataset"


def render_sidebar() -> str:
    """Render sidebar dataset controls, SHA-256 identity summary, and workspace navigation."""
    with st.sidebar:
        st.title("ZeroAPI AutoEDA")
        st.caption(f"v{APP_VERSION} · 100% Local Statistical Engine · Zero External APIs")
        st.divider()

        st.subheader("1. Dataset Input")
        uploaded = st.file_uploader(
            "Drag & drop CSV or Excel (.xlsx)",
            type=["csv", "xlsx"],
            help="Supports .csv and .xlsx files locally in memory. Identified by SHA-256 content hash.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            raw_fp = compute_raw_bytes_fingerprint(raw_bytes)
            if st.session_state.get("last_uploaded_raw_fp") != raw_fp:
                try:
                    loaded_df, identity = load_uploaded_with_identity(raw_bytes, uploaded.name)
                    replaced = apply_dataset_to_state(
                        st.session_state,
                        loaded_df,
                        identity,
                        default_protected_columns=detect_identifier_columns(loaded_df),
                    )
                    st.session_state.last_uploaded_raw_fp = raw_fp
                    if replaced:
                        st.success(
                            f"Loaded {uploaded.name} ({len(loaded_df):,} rows · "
                            f"FP {identity.abbreviated_fingerprint()})"
                        )
                    else:
                        st.info(
                            f"Identical dataset content detected (FP {identity.abbreviated_fingerprint()}); "
                            "preserved current session state."
                        )
                except Exception as exc:
                    st.error(f"Could not read file: {exc}")

        sample_choice = st.selectbox(
            "Or load a sample dataset",
            options=list(SAMPLE_DATASETS.keys()),
            index=0,
        )
        if st.button("Load Sample Dataset", width="stretch"):
            sample_df, sample_identity = load_sample_with_identity(sample_choice, seed=42)
            replaced = apply_dataset_to_state(
                st.session_state,
                sample_df,
                sample_identity,
                default_protected_columns=detect_identifier_columns(sample_df),
            )
            st.session_state.last_uploaded_raw_fp = None
            if replaced:
                st.rerun()
            else:
                st.info("Sample dataset already loaded; preserved current session state.")

        st.divider()
        st.subheader("2. Workspace")
        workspace = st.radio(
            "Select module",
            options=[
                "Data Health Report",
                "Transformation History",
                "Dataset Comparison & Reports",
                "Interactive Visual Studio",
                "Baseline ML Sandbox",
                "Model Evaluation Laboratory",
            ],
            label_visibility="collapsed",
        )

        session = _get_session()
        status = session.get_history_status()
        df = st.session_state.df_current
        st.divider()
        st.caption("Active Exploratory Working Dataset")
        st.markdown(f"**{st.session_state.dataset_name}**")
        st.caption(_format_source_identity_caption(session.identity))
        st.caption(
            f"Current FP: `{session.current_fingerprint[:12]}` · "
            f"Steps: {status['active_step_count']} (Redo: {status['redo_step_count']})"
        )
        col1, col2 = st.columns(2)
        col1.metric("Rows", f"{len(df):,}")
        col2.metric("Columns", f"{len(df.columns):,}")
        st.caption(f"Working Copy Memory (est.): {format_bytes(int(df.memory_usage(deep=True).sum()))}")

        csv_export = dataframe_to_csv_export(df, spreadsheet_safe=True)
        st.download_button(
            label="Download Exploratory CSV (spreadsheet-safe)",
            data=csv_export.data,
            file_name="zeroapi_cleaned_dataset.csv",
            mime="text/csv",
            width="stretch",
            type="primary",
            help=(
                "Formula-like text (starting with =, +, -, @, tab or carriage return) is prefixed with an "
                "apostrophe so spreadsheet applications treat it as text. Numbers are unchanged."
            ),
        )
        st.caption(csv_export.describe())
        with st.expander("Raw CSV export (unprotected)"):
            st.warning(RAW_CSV_EXPORT_WARNING)
            st.download_button(
                label="Download Raw CSV (may contain formula-like strings)",
                data=dataframe_to_csv_bytes(df, spreadsheet_safe=False),
                file_name="zeroapi_cleaned_dataset_RAW_UNPROTECTED.csv",
                mime="text/csv",
                width="stretch",
                key="sidebar_raw_csv_download",
            )

    return workspace


def render_health_report_page(df: pd.DataFrame) -> None:
    """Render Automated Data Health Report with enforced target/identifier protection and transactional cleaning."""
    session = _get_session()
    status = session.get_history_status()

    st.header("Automated Data Health Report")
    st.caption(
        "Pure Pandas, NumPy, and SciPy audit for missing values, ±inf values, dtype-safe duplicates, "
        "constant/all-null/mixed-type columns, identifiers, centralized overflow-safe IQR & Z-score "
        "outliers (union), degenerate zero-IQR distributions, and Fisher-Pearson skewness."
    )

    notice = st.session_state.get("last_op_notice")
    if notice is not None:
        level, msg = notice
        if level == "error":
            st.error(msg)
        elif level == "info":
            st.info(msg)
        else:
            st.success(msg)
        st.session_state.last_op_notice = None

    try:
        report = compute_health_report(df)
    except ValidationError as exc:
        st.error(f"Dataset validation error: {exc}")
        return

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Rows", f"{report['row_count']:,}")
    k2.metric("Missing Cells", f"{report['total_missing']:,}", f"{report['missing_pct']:.1f}%")
    k3.metric("±Inf Values", f"{report['total_infinite']:,}")
    k4.metric("Duplicate Rows", f"{report['duplicate_rows']:,}")
    k5.metric("Outliers (Union)", f"{report['total_combined_outliers']:,}")
    k6.metric(
        "Skewed / Log1p",
        f"{report['skewed_column_count']} / {report['log1p_eligible_count']}",
    )

    if report["overflow_columns"]:
        st.warning(
            "Numerical overflow detected in column(s): "
            f"{', '.join(report['overflow_columns'])}. Overflowed statistics are marked N/A."
        )

    # Enforced column-value protection for designated ML target + user-selected IDs (EDA-002)
    st.subheader("Protected Columns (Column-Value Protection)")
    current_target = st.session_state.get("ml_target_col")
    default_protected = [
        c for c in st.session_state.get("protected_columns", []) if c in df.columns
    ]
    if current_target in df.columns and current_target not in default_protected:
        default_protected.append(current_target)

    user_protected_cols = st.multiselect(
        "Additional protected columns (identifiers / read-only columns)",
        options=df.columns.tolist(),
        default=default_protected,
        help=(
            "Column-value protection prevents imputation, ±inf replacement, IQR capping, Z-score "
            "evaluation, and log1p transforms from modifying protected columns. Row-level filters "
            "(Remove Duplicates, Filter Z-Score > 3) still drop entire matching rows."
        ),
    )
    st.session_state.protected_columns = user_protected_cols

    allow_target_mod = st.checkbox(
        f"Advanced override: allow exploratory column transforms to modify designated target '{current_target}'",
        value=bool(st.session_state.get("allow_target_modification", False)),
        disabled=current_target not in df.columns,
        help=(
            "Disabled by default (EDA-002). Enabling this permits exploratory column transforms "
            "on the working copy to alter the designated target column if deselected above. "
            "Validated ML Sandbox evaluation always uses the immutable original dataset."
        ),
    )
    st.session_state.allow_target_modification = allow_target_mod

    effective_protected, target_is_protected = resolve_effective_protected_columns(
        df=df,
        user_protected_columns=user_protected_cols,
        designated_target=current_target,
        allow_target_modification=allow_target_mod,
    )

    meta_notes: list[str] = [
        f"Dataset FP: {session.current_fingerprint[:12]}",
        f"History position: {status['cursor']}/{status['total_timeline_steps']}",
    ]
    if effective_protected:
        meta_notes.append(f"Effective protected columns: {', '.join(effective_protected)}")
    if current_target in df.columns:
        if target_is_protected:
            meta_notes.append(f"Designated ML target '{current_target}' is locked against column edits")
        else:
            meta_notes.append(
                f"Override active: designated target '{current_target}' may be modified in working table"
            )
    if report["likely_identifier_columns"]:
        meta_notes.append(
            f"Auto-detected likely identifier(s): {', '.join(report['likely_identifier_columns'])}"
        )
    if report["degenerate_iqr_columns"]:
        meta_notes.append(
            f"Degenerate zero-IQR columns (IQR capping disabled): {', '.join(report['degenerate_iqr_columns'])}"
        )
    st.caption(" · ".join(meta_notes))

    st.subheader("Exploratory Cleaning (Transactional & Isolated from Validated ML)")
    st.caption(
        "Every operation executes atomically on an isolated copy with structured provenance and "
        "bounded undo/redo. Column-value transforms skip effective protected columns; row-level "
        "filters drop full rows. The Baseline ML Sandbox always evaluates on the untouched original dataset."
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        if st.button(
            "Remove Duplicates (Row)",
            width="stretch",
            disabled=report["duplicate_rows"] == 0,
        ):
            _apply_exploratory_operation(
                "drop_duplicates",
                parameters={"subset": None},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )

    with c2:
        if st.button(
            "Replace ±Inf → NaN",
            width="stretch",
            disabled=report["total_infinite"] == 0,
        ):
            _apply_exploratory_operation(
                "replace_infinite_with_nan",
                parameters={},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )

    with c3:
        if st.button(
            "Impute Missing",
            width="stretch",
            disabled=report["total_missing"] == 0,
        ):
            _apply_exploratory_operation(
                "impute_missing_values",
                parameters={"numeric_strategy": "median", "mixed_type_policy": "reject"},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )

    with c4:
        if st.button(
            "Cap Outliers (IQR)",
            width="stretch",
            disabled=report["total_iqr_outliers"] == 0,
        ):
            _apply_exploratory_operation(
                "cap_outliers_iqr",
                parameters={"iqr_multiplier": 1.5},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )

    with c5:
        if st.button(
            "Filter Z-Score > 3 (Row)",
            width="stretch",
            disabled=report["total_zscore_outliers"] == 0,
        ):
            _apply_exploratory_operation(
                "remove_outliers_zscore",
                parameters={"threshold": 3.0},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )

    with c6:
        if st.button(
            f"Log1p Eligible ({report['log1p_eligible_count']})",
            width="stretch",
            disabled=report["log1p_eligible_count"] == 0,
            help="Applies log1p only to right-skewed (skew >= 1.0), non-negative unprotected columns.",
        ):
            _apply_exploratory_operation(
                "log1p_transform_skewed",
                parameters={"skew_threshold": 1.0},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )

    cap_opt = st.checkbox(
        "Include IQR outlier capping in 'Run Safe Exploratory Clean' (off by default to preserve valid extremes)",
        value=False,
    )
    a1, a2, a3, a4, a5 = st.columns([2, 1, 1, 1, 2])
    with a1:
        if st.button("Run Safe Exploratory Clean", type="primary", width="stretch"):
            _apply_exploratory_operation(
                "apply_recommended_fixes",
                parameters={"cap_outliers": cap_opt, "mixed_type_policy": "reject"},
                protected_columns=user_protected_cols,
                designated_target=current_target,
                allow_target_modification=allow_target_mod,
            )
    with a2:
        if st.button("Undo", width="stretch", disabled=not status["can_undo"]):
            session.undo()
            sync_session_views(st.session_state, session)
            st.rerun()
    with a3:
        if st.button("Redo", width="stretch", disabled=not status["can_redo"]):
            session.redo()
            sync_session_views(st.session_state, session)
            st.rerun()
    with a4:
        if st.button(
            "Reset Original",
            width="stretch",
            disabled=not (status["can_undo"] or status["can_redo"]),
        ):
            session.reset_original()
            sync_session_views(st.session_state, session)
            st.rerun()
    with a5:
        st.download_button(
            "Download Exploratory CSV (spreadsheet-safe)",
            data=dataframe_to_csv_bytes(df),
            file_name="zeroapi_cleaned_dataset.csv",
            mime="text/csv",
            width="stretch",
            help="Spreadsheet-safe export (EDA-028): formula-like text is prefixed with an apostrophe.",
        )

    if session.active_records:
        st.info(
            "Active exploratory pipeline: "
            + " → ".join(rec.summary for rec in session.active_records)
        )

    st.subheader("Column-Level Statistical Audit")
    display_df = report["column_summary"].drop(columns=["Numerical Note"], errors="ignore").copy()
    for stat_col in ("Mean", "Median", "Std Dev", "Skewness"):
        display_df[stat_col] = display_df[stat_col].map(
            lambda v: format_optional_metric(v, fmt=",.3f")
        )
    st.dataframe(display_df, width="stretch", hide_index=True)

    with st.expander("Preview Exploratory Working Dataset (First 50 Rows)", expanded=False):
        st.dataframe(df.head(50), width="stretch")


def render_transformation_history_page() -> None:
    """Render Transformation Provenance, Bounded Undo/Redo Controls, and JSON Recipe Export/Replay."""
    session = _get_session()
    identity = session.identity
    status = session.get_history_status()

    st.header("Transformation History & Reproducible Recipes")
    st.caption(
        "Cryptographic SHA-256 dataset identity (EDA-022), structured operation provenance "
        "(EDA-023), bounded snapshot undo/redo (EDA-024), and verified local JSON recipe replay."
    )

    notice = st.session_state.get("last_op_notice")
    if notice is not None:
        level, msg = notice
        if level == "error":
            st.error(msg)
        elif level == "info":
            st.info(msg)
        else:
            st.success(msg)
        st.session_state.last_op_notice = None

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Current Fingerprint", session.current_fingerprint[:12])
    m2.metric("History Position", f"{status['cursor']} / {status['total_timeline_steps']}")
    m3.metric("Undo / Redo", f"{'Yes' if status['can_undo'] else 'No'} / {'Yes' if status['can_redo'] else 'No'}")
    m4.metric(
        "Retained Snapshots",
        f"{status['retained_snapshot_count']} / {status['max_undo_snapshots']}",
    )
    m5.metric(
        "Snapshot Cache (est.)",
        f"{format_bytes(status['retained_snapshot_bytes'])} / {format_bytes(status['snapshot_memory_budget_bytes'])}",
    )

    st.caption(
        f"Source Identity: {_format_source_identity_caption(identity)} · "
        f"Original FP: `{identity.abbreviated_fingerprint()}` · "
        f"Evicted snapshots (recoverable via replay): {status['evicted_snapshot_count']}. "
        "Snapshot cache budget uses pandas deep memory estimates for cached undo/redo snapshots "
        "(excluding original and active working copies) and is not a hard OS process-wide RSS cap."
    )

    with st.expander(f"Full Dataset Identity Metadata (SHA-256 Schema v{FINGERPRINT_SCHEMA_VERSION})", expanded=False):
        st.json(identity.to_recipe_source_dict())

    b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
    with b1:
        if st.button("Undo Step", width="stretch", disabled=not status["can_undo"]):
            undone = session.undo()
            sync_session_views(st.session_state, session)
            if undone is not None:
                st.session_state.last_op_notice = ("info", f"Undid: {undone.summary}")
            st.rerun()
    with b2:
        if st.button("Redo Step", width="stretch", disabled=not status["can_redo"]):
            redone = session.redo()
            sync_session_views(st.session_state, session)
            if redone is not None:
                st.session_state.last_op_notice = ("info", f"Redid: {redone.summary}")
            st.rerun()
    with b3:
        if st.button(
            "Reset Original",
            key="tx_history_reset_btn",
            width="stretch",
            disabled=not (status["can_undo"] or status["can_redo"]),
        ):
            session.reset_original()
            sync_session_views(st.session_state, session)
            st.session_state.last_op_notice = ("info", "Restored immutable original dataset.")
            st.rerun()
    with b4:
        recipe_json = export_session_recipe_json(session)
        st.download_button(
            label="Export JSON Recipe (Active Chain Only)",
            data=recipe_json.encode("utf-8"),
            file_name="zeroapi_transformation_recipe.json",
            mime="application/json",
            width="stretch",
            type="primary",
        )

    st.caption(RECIPE_PRIVACY_NOTICE)

    if status["redo_step_count"] > 0:
        st.info(
            f"{status['redo_step_count']} step(s) are currently on the Redo branch. "
            "Applying a new transformation will abandon that branch; exported JSON recipes "
            "include only the currently active operation sequence."
        )

    st.subheader("Active Transformation Sequence")
    if not session.active_records:
        st.info(
            "Working dataset matches the immutable original dataset (0 active exploratory transformations)."
        )
    else:
        rows = []
        for idx, rec in enumerate(session.active_records, start=1):
            rows.append({
                "Step": idx,
                "Operation": rec.operation_type,
                "Parameters": json.dumps(unfreeze_value(rec.parameters), sort_keys=True),
                "Protection Scope": rec.protection_scope,
                "Effective Protected": ", ".join(rec.effective_protected_columns) or "None",
                "Rows (Before → After)": f"{rec.input_rows:,} → {rec.output_rows:,}",
                "Cols (Before → After)": f"{rec.input_cols:,} → {rec.output_cols:,}",
                "Distinct Changed Cells": rec.changed_cells,
                "Mod Events": rec.total_modification_events,
                "Removed Rows": rec.removed_rows,
                "Warnings": " | ".join(rec.warnings) if rec.warnings else "None",
                "Output FP": rec.output_fingerprint[:12],
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with st.expander("Inspect Structured Audit Records & Fitted Parameters", expanded=False):
            st.json([rec.to_audit_dict() for rec in session.active_records])

    st.divider()
    st.subheader("Import & Replay JSON Recipe")
    st.caption(
        "Upload a local ZeroAPI JSON recipe and click 'Validate & Replay Recipe' to deterministically "
        "recompute from the immutable original dataset and verify every intermediate and final SHA-256 "
        "fingerprint. Uploading a file alone never alters your dataset."
    )

    recipe_upload = st.file_uploader(
        "Select JSON recipe (.json)",
        type=["json"],
        key="recipe_json_uploader",
        help="Recipes are validated strictly (schema v2, allowlisted ops only, <= 1 MiB, zero code execution).",
    )
    if st.button(
        "Validate & Replay Recipe",
        type="primary",
        disabled=recipe_upload is None,
    ):
        assert recipe_upload is not None
        try:
            replay_recipe_json_on_session(session, recipe_upload.getvalue(), commit=True)
            sync_session_views(st.session_state, session)
            st.session_state.last_op_notice = (
                "success",
                f"Verified and replayed {len(session.active_records)} step(s) "
                f"(Final FP: {session.current_fingerprint[:12]}).",
            )
            st.rerun()
        except ValidationError as exc:
            st.error(f"Recipe replay aborted (previous state preserved): {exc}")



def _get_cached_comparison(
    session: TransformationSession,
    config: ComparisonConfig,
) -> DatasetComparisonResult:
    """Compute or return cached DatasetComparisonResult keyed by original/current FPs, config, and active records."""
    cache_key = build_comparison_cache_key(
        original_fingerprint=session.original_fingerprint,
        current_fingerprint=session.current_fingerprint,
        config=config,
        active_records=session.active_records,
        dataset_name=st.session_state.get("dataset_name"),
        identity=session.identity,
    )
    cached_entry = st.session_state.get("m03_comparison_cache")
    if isinstance(cached_entry, tuple) and len(cached_entry) == 2 and cached_entry[0] == cache_key:
        return cached_entry[1]

    result = compare_datasets(
        original_df=session.get_original_df_copy(),
        current_df=session.get_current_df_copy(),
        identity=session.identity,
        active_records=session.active_records,
        config=config,
        dataset_name=st.session_state.get("dataset_name"),
    )
    st.session_state.m03_comparison_cache = (cache_key, result)
    return result


def render_comparison_report_page() -> None:
    """Render Dataset Comparison Laboratory & Local Quality Report Exporter (EDA-M03)."""
    session = _get_session()
    status = session.get_history_status()

    st.header("Dataset Comparison & Quality Reports")
    st.caption(
        "Descriptive before/after comparison of the immutable original dataset against the active "
        "working dataset. Purely local; never mutates session state or contaminates validated ML evaluation."
    )

    st.caption(
        f"Dataset: **{st.session_state.dataset_name}** · "
        f"Original FP: `{session.original_fingerprint[:12]}` → Current FP: `{session.current_fingerprint[:12]}` "
        f"(Schema v{FINGERPRINT_SCHEMA_VERSION}) · "
        f"History position: {status['cursor']}/{status['total_timeline_steps']} "
        f"(Redo branch: {status['redo_step_count']})"
    )

    with st.expander("Comparison & Advisory Threshold Settings", expanded=False):
        cfg1, cfg2, cfg3, cfg4 = st.columns(4)
        with cfg1:
            hist_bins = int(st.slider("Shared Histogram Bins", 5, 60, 20, step=5))
            hist_norm = st.checkbox("Normalize Histograms (Proportions)", value=True)
        with cfg2:
            min_corr_pairs = int(st.number_input("Min Correlation Valid Pairs", min_value=3, max_value=500, value=5, step=1))
            max_corr_cols = int(st.number_input("Max Correlation Columns", min_value=2, max_value=100, value=20, step=1))
        with cfg3:
            warn_row = float(st.slider("Row Removal Advisory (%)", 0, 100, 10, step=5)) / 100.0
            warn_std = float(st.slider("Std Dev Reduction Advisory (%)", 0, 100, 50, step=5)) / 100.0
        with cfg4:
            warn_ks = float(st.slider("KS / TVD Shift Advisory", 0.05, 1.00, 0.20, step=0.05))
            warn_corr = float(st.slider("Correlation |Δr| Advisory", 0.05, 1.00, 0.30, step=0.05))

    config = ComparisonConfig(
        min_correlation_pairs=min_corr_pairs,
        max_correlation_columns=max_corr_cols,
        histogram_bins=hist_bins,
        histogram_normalize=hist_norm,
        warn_row_removal_fraction=warn_row,
        warn_std_reduction_fraction=warn_std,
        warn_ks_distance=warn_ks,
        warn_categorical_tvd=warn_ks,
        warn_correlation_delta=warn_corr,
    )

    comp = _get_cached_comparison(session, config)

    if comp.status != "ok":
        st.error(f"Dataset comparison unavailable: {comp.unsupported_reason}")
        return

    assert comp.dataset_metrics is not None
    assert comp.schema_comparison is not None
    assert comp.correlation_comparison is not None
    m = comp.dataset_metrics
    sc = comp.schema_comparison
    corr = comp.correlation_comparison

    if comp.datasets_identical:
        st.info("Current working dataset is byte-for-byte identical to the immutable original dataset (0 active changes).")

    # B. KPI comparison
    k1, k2, k3, k4 = st.columns(4)
    ret_str = f"{m.row_retention_rate * 100:.1f}% retained" if m.row_retention_rate is not None else "N/A"
    k1.metric("Rows (Orig → Curr)", f"{m.original_rows:,} → {m.current_rows:,}", ret_str)
    k2.metric("Missing Cells", f"{m.current_missing_cells:,}", f"{m.missing_cells_delta:+,}")
    k3.metric("Duplicate Rows", f"{m.current_duplicate_rows:,}", f"{m.duplicate_rows_delta:+,}")
    k4.metric("±Inf Values", f"{m.current_infinite_values:,}", f"{m.infinite_values_delta:+,}")

    # I. Information-loss advisories (surface prominently near top)
    st.subheader("Information-Loss & Analytical Advisories")
    if not comp.advisory_warnings:
        st.success("No configured advisory thresholds were triggered.")
    else:
        for w in comp.advisory_warnings:
            label = f"[{w.code}] {w.message}"
            if w.attribution:
                label += f" (Attribution: {w.attribution})"
            if w.level == "high":
                st.error(label)
            elif w.level == "warning":
                st.warning(label)
            else:
                st.info(label)

    # C. Schema comparison
    st.subheader("Schema Comparison")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Shared", len(sc.shared_columns))
    s2.metric("Added", len(sc.added_columns))
    s3.metric("Removed", len(sc.removed_columns))
    s4.metric("Dtype Changed", len(sc.dtype_changed_columns))
    s5.metric("Role Changed", len(sc.role_changed_columns))

    schema_rows = [
        {
            "Column": d.column_display,
            "Status": d.status,
            "Original Dtype": d.original_dtype or "N/A",
            "Current Dtype": d.current_dtype or "N/A",
            "Original Role": d.original_role or "N/A",
            "Current Role": d.current_role or "N/A",
            "Reordered": "Yes" if d.reordered else "No",
            "Cat Metadata Note": d.categorical_metadata_note or "None",
        }
        for d in sc.column_diffs
    ]
    st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    # D. Missingness comparison
    st.subheader("Missingness Comparison & Attribution")
    miss_rows = [
        {
            "Column": mc.column_display,
            "Status": mc.status,
            "Orig Missing": mc.original_missing if mc.original_missing is not None else "N/A",
            "Curr Missing": mc.current_missing if mc.current_missing is not None else "N/A",
            "Count Delta": mc.missing_count_delta if mc.missing_count_delta is not None else "N/A",
            "Pct-Point Delta": format_optional_metric(mc.missing_pct_point_delta, "+.2f"),
            "Attribution": mc.attribution,
            "Note": mc.attribution_note,
        }
        for mc in comp.missingness_comparison
    ]
    st.dataframe(pd.DataFrame(miss_rows), width="stretch", hide_index=True)

    # E. Numerical distribution explorer
    st.subheader("Numerical Distribution Explorer")
    if not comp.numeric_comparisons:
        st.info("No comparable shared numeric columns.")
    else:
        num_disp_counts: dict[str, int] = {}
        for _nc in comp.numeric_comparisons:
            num_disp_counts[_nc.column_display] = num_disp_counts.get(_nc.column_display, 0) + 1
        num_by_id = {nc.column_id: nc for nc in comp.numeric_comparisons}
        selected_num_id = st.selectbox(
            "Select Numeric Column to Compare",
            options=list(num_by_id.keys()),
            format_func=lambda cid: (
                f"{num_by_id[cid].column_display} [{cid}]"
                if num_disp_counts[num_by_id[cid].column_display] > 1
                else num_by_id[cid].column_display
            ),
        )
        nc = num_by_id[selected_num_id]

        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Finite Obs (Orig → Curr)", f"{nc.original_finite_count:,} → {nc.current_finite_count:,}")
        n2.metric("KS Distance (Descriptive)", format_optional_metric(nc.ks_distance, ".4f"))
        n3.metric("Wasserstein Distance", format_optional_metric(nc.wasserstein_distance, ".4f"))
        n4.metric("Std Dev Delta", format_optional_metric(nc.std_delta, "+,.3f"))
        st.caption(
            f"KS and Wasserstein distances are purely descriptive (no significance p-values). {nc.wasserstein_unit_note}"
        )

        if nc.histogram.status == "available":
            plot_spec = build_histogram_plot_spec(nc.histogram)
            fig = go.Figure()
            if plot_spec.original_values is not None:
                fig.add_trace(
                    go.Bar(
                        x=list(plot_spec.x_values),
                        y=list(plot_spec.original_values),
                        customdata=list(plot_spec.interval_labels),
                        hovertemplate="Bin: %{customdata}<br>Original: %{y}<extra></extra>",
                        name="Original",
                        opacity=0.6,
                        marker_color="#64748B",
                    )
                )
            if plot_spec.current_values is not None:
                fig.add_trace(
                    go.Bar(
                        x=list(plot_spec.x_values),
                        y=list(plot_spec.current_values),
                        customdata=list(plot_spec.interval_labels),
                        hovertemplate="Bin: %{customdata}<br>Current: %{y}<extra></extra>",
                        name="Current",
                        opacity=0.6,
                        marker_color="#1D4ED8",
                    )
                )
            layout_kwargs: dict[str, Any] = {
                "barmode": "overlay",
                "title": f"Comparable Distribution: {nc.column_display} ({nc.histogram.effective_bin_count} Shared Bins)",
                "xaxis_title": nc.column_display if plot_spec.coordinate_mode == "numeric_centers" else f"{nc.column_display} (Exact Bin Intervals)",
                "yaxis_title": plot_spec.y_axis_label,
                "template": "plotly_white",
                "height": 380,
            }
            if plot_spec.coordinate_mode == "ordinal_intervals":
                layout_kwargs["xaxis"] = {
                    "tickmode": "array",
                    "tickvals": list(plot_spec.x_values),
                    "ticktext": list(plot_spec.interval_labels),
                }
            fig.update_layout(**layout_kwargs)
            st.plotly_chart(fig, width="stretch")
            if plot_spec.axis_disclosure:
                st.caption(plot_spec.axis_disclosure)
            if nc.histogram.bin_reduction_note:
                st.caption(nc.histogram.bin_reduction_note)
        else:
            st.info(f"Comparable histogram unavailable: {nc.histogram.unavailable_reason}")

        num_summary_rows = [
            {"Statistic": "Mean", "Original": format_optional_metric(nc.original_mean, ",.4f"), "Current": format_optional_metric(nc.current_mean, ",.4f"), "Delta": format_optional_metric(nc.mean_delta, "+,.4f")},
            {"Statistic": "Median", "Original": format_optional_metric(nc.original_median, ",.4f"), "Current": format_optional_metric(nc.current_median, ",.4f"), "Delta": format_optional_metric(nc.median_delta, "+,.4f")},
            {"Statistic": "Std Dev", "Original": format_optional_metric(nc.original_std, ",.4f"), "Current": format_optional_metric(nc.current_std, ",.4f"), "Delta": format_optional_metric(nc.std_delta, "+,.4f")},
            {"Statistic": "IQR", "Original": format_optional_metric(nc.original_iqr, ",.4f"), "Current": format_optional_metric(nc.current_iqr, ",.4f"), "Delta": format_optional_metric(nc.iqr_delta, "+,.4f")},
            {"Statistic": "Skewness", "Original": format_optional_metric(nc.original_skewness, ".4f"), "Current": format_optional_metric(nc.current_skewness, ".4f"), "Delta": format_optional_metric(nc.skewness_delta, "+.4f")},
            {"Statistic": "Min", "Original": format_optional_metric(nc.original_min, ",.4f"), "Current": format_optional_metric(nc.current_min, ",.4f"), "Delta": format_optional_metric(nc.min_delta, "+,.4f")},
            {"Statistic": "Max", "Original": format_optional_metric(nc.original_max, ",.4f"), "Current": format_optional_metric(nc.current_max, ",.4f"), "Delta": format_optional_metric(nc.max_delta, "+,.4f")},
        ]
        st.dataframe(pd.DataFrame(num_summary_rows), width="stretch", hide_index=True)

    # F. Categorical distribution explorer
    st.subheader("Categorical Distribution Explorer")
    if not comp.categorical_comparisons:
        st.info("No comparable shared categorical or boolean columns.")
    else:
        cat_disp_counts: dict[str, int] = {}
        for _cc in comp.categorical_comparisons:
            cat_disp_counts[_cc.column_display] = cat_disp_counts.get(_cc.column_display, 0) + 1
        cat_by_id = {cc.column_id: cc for cc in comp.categorical_comparisons}
        selected_cat_id = st.selectbox(
            "Select Categorical/Boolean Column",
            options=list(cat_by_id.keys()),
            format_func=lambda cid: (
                f"{cat_by_id[cid].column_display} [{cid}]"
                if cat_disp_counts[cat_by_id[cid].column_display] > 1
                else cat_by_id[cid].column_display
            ),
        )
        cc = cat_by_id[selected_cat_id]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Distinct Categories", f"{cc.original_distinct_count:,} → {cc.current_distinct_count:,}", f"{cc.distinct_count_delta:+,}")
        c2.metric("Added / Removed", f"+{cc.categories_introduced_count} / -{cc.categories_removed_count}")
        c3.metric("TVD (Non-Missing)", format_optional_metric(cc.tvd, ".4f"))
        c4.metric("Non-Missing Obs", f"{cc.original_nonmissing_count:,} → {cc.current_nonmissing_count:,}")
        st.caption(cc.denominator_policy)
        if cc.top_category_changes:
            cat_rows = [
                {
                    "Category (Typed)": ch.category_display,
                    "Orig Count": ch.original_count,
                    "Curr Count": ch.current_count,
                    "Orig Share (%)": format_optional_metric(ch.original_share * 100.0 if ch.original_share is not None else None, ".2f"),
                    "Curr Share (%)": format_optional_metric(ch.current_share * 100.0 if ch.current_share is not None else None, ".2f"),
                    "Share Delta (pp)": format_optional_metric(ch.share_delta * 100.0 if ch.share_delta is not None else None, "+.2f"),
                }
                for ch in cc.top_category_changes
            ]
            st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)
            if cc.omitted_category_count > 0:
                st.caption(f"{cc.omitted_category_count:,} additional category/categories omitted from table display (full union used for TVD).")

    # G. Correlation changes
    st.subheader("Correlation Changes (Descriptive)")
    if corr.truncation_note:
        st.info(corr.truncation_note)
    corr_method = st.radio("Correlation Method", options=["pearson", "spearman"], horizontal=True, key="m03_corr_method")
    pairs = corr.pearson_pairs if corr_method == "pearson" else corr.spearman_pairs
    if not pairs:
        st.info("No comparable numeric column pairs.")
    else:
        corr_rows = [
            {
                "Pair": f"{p.col_a} vs {p.col_b}",
                "Original r": format_optional_metric(p.original_r, ".4f"),
                "Current r": format_optional_metric(p.current_r, ".4f"),
                "Signed Delta": format_optional_metric(p.signed_delta, "+.4f"),
                "Valid Pairs (Orig → Curr)": f"{p.original_valid_pairs:,} → {p.current_valid_pairs:,}",
                "Exceeds Advisory": "Yes" if (p.abs_delta is not None and p.abs_delta >= config.warn_correlation_delta) else "No",
                "Status": p.status,
            }
            for p in pairs
        ]
        st.dataframe(pd.DataFrame(corr_rows), width="stretch", hide_index=True)

    # H. Transformation impact timeline
    st.subheader("Transformation Impact Timeline")
    imp = comp.transformation_impact
    st.caption(
        f"Provenance: `{imp.provenance_status}` · {imp.provenance_note} · "
        f"{imp.workflow_unique_cells_note}"
    )
    if imp.steps:
        step_rows = [
            {
                "Step": s.step_index,
                "Operation": s.operation_type,
                "Rows (In → Out)": f"{s.input_rows:,} → {s.output_rows:,}",
                "Removed Rows": s.removed_rows,
                "Step Distinct Changed Cells": s.distinct_changed_retained_cells,
                "Mod Events": s.total_modification_events,
                "Target Override": "Yes" if s.allow_target_modification else "No",
            }
            for s in imp.steps
        ]
        st.dataframe(pd.DataFrame(step_rows), width="stretch", hide_index=True)
    else:
        st.info("No active transformation steps recorded.")

    # J. Local quality report downloads
    st.divider()
    st.subheader("Export Local Quality Reports")
    opt_a, opt_b = st.columns(2)
    with opt_a:
        inc_cat = st.checkbox(
            "Include detailed category labels in exported report (off by default for sensitivity)",
            value=False,
        )
    with opt_b:
        inc_fit = st.checkbox(
            "Include fitted transformation parameters in exported report (off by default)",
            value=False,
        )
    st.caption(PRIVACY_NOTICE_WITH_DETAILS if (inc_cat or inc_fit) else PRIVACY_NOTICE_DEFAULT)

    dl1, dl2 = st.columns(2)
    with dl1:
        json_report = export_quality_report_json(
            comp, include_category_labels=inc_cat, include_fitted_parameters=inc_fit
        )
        st.download_button(
            "Download Strict JSON Report",
            data=json_report.encode("utf-8"),
            file_name="zeroapi_quality_report.json",
            mime="application/json",
            width="stretch",
            type="primary",
        )
    with dl2:
        md_report = export_quality_report_markdown(
            comp, include_category_labels=inc_cat, include_fitted_parameters=inc_fit
        )
        st.download_button(
            "Download Markdown Report",
            data=md_report.encode("utf-8"),
            file_name="zeroapi_quality_report.md",
            mime="text/markdown",
            width="stretch",
        )


def render_visual_studio_page(df: pd.DataFrame) -> None:
    """Render Interactive Plotly Visual Studio."""
    st.header("Interactive Visual Studio")
    st.caption(
        "Auto-generated Plotly figures computed locally from finite, overflow-safe Pandas, NumPy, and SciPy statistics."
    )

    numeric_cols = [c for c in df.columns if is_true_numeric_series(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    if not numeric_cols:
        st.warning("No numeric columns detected in this dataset.")
        return

    tab_corr, tab_dist, tab_scatter = st.tabs(
        ["Correlation Heatmap", "Distribution Histogram", "Scatter & Trendline"]
    )

    with tab_corr:
        if len(numeric_cols) < 2:
            st.info("Need at least 2 numeric columns to compute a correlation matrix.")
        else:
            c1, c2 = st.columns([2, 1])
            with c1:
                method = st.radio(
                    "Correlation Method",
                    options=["pearson", "spearman"],
                    horizontal=True,
                    format_func=lambda m: (
                        "Pearson (Linear)" if m == "pearson" else "Spearman (Rank Monotonic)"
                    ),
                )
            with c2:
                min_pairs = st.number_input(
                    "Min Valid Pairs (n)",
                    min_value=3,
                    max_value=500,
                    value=5,
                    step=1,
                    help="Pairs with fewer than this many finite observations are excluded from ranking.",
                )

            try:
                fig = build_correlation_heatmap(df, method=method, min_pairs=int(min_pairs))
                st.plotly_chart(fig, width="stretch")

                top_pairs = get_top_correlations(
                    df, method=method, top_n=8, min_pairs=int(min_pairs)
                )
                if not top_pairs.empty:
                    st.subheader("Strongest Feature Pairs")
                    st.dataframe(top_pairs, width="stretch", hide_index=True)
                else:
                    st.info(
                        f"No numeric feature pairs have at least {int(min_pairs)} valid finite observations."
                    )
            except ValidationError as exc:
                st.error(str(exc))

    with tab_dist:
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            selected_col = st.selectbox("Select Numeric Column", options=numeric_cols)
        with c2:
            nbins = st.slider("Histogram Bins", min_value=10, max_value=60, value=24)
        with c3:
            show_box = st.checkbox("Show Marginal Box Plot", value=True)

        try:
            fig, stats_dict = build_distribution_histogram(
                df, selected_col, nbins=nbins, show_box=show_box
            )
            st.plotly_chart(fig, width="stretch")

            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Mean", format_optional_metric(stats_dict["mean"], ",.3f"))
            s2.metric("Median", format_optional_metric(stats_dict["median"], ",.3f"))
            s3.metric("Std Dev", format_optional_metric(stats_dict["std"], ",.3f"))
            s4.metric("Skewness", format_optional_metric(stats_dict["skewness"], ".3f"))
            s5.metric("IQR", format_optional_metric(stats_dict["iqr"], ",.3f"))
            if stats_dict.get("skewness_note"):
                st.caption(f"Skewness note: {stats_dict['skewness_note']}")
            if stats_dict.get("is_degenerate_zero_iqr"):
                st.caption(
                    "Degenerate zero-IQR distribution (Q1 == Q3): IQR outlier capping is disabled."
                )
            if stats_dict.get("has_numerical_overflow") and stats_dict.get("numerical_note"):
                st.warning(f"Numerical overflow notice: {stats_dict['numerical_note']}")
        except ValidationError as exc:
            st.error(str(exc))

    with tab_scatter:
        if len(numeric_cols) < 2:
            st.info("Need at least 2 numeric columns for a scatter plot.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                x_col = st.selectbox("X Axis", options=numeric_cols, index=0)
            with c2:
                y_col = st.selectbox(
                    "Y Axis", options=numeric_cols, index=min(1, len(numeric_cols) - 1)
                )
            with c3:
                color_col = st.selectbox(
                    "Color Grouping (Optional)", options=["None"] + categorical_cols
                )

            try:
                fig, reg_stats = build_scatter_with_trendline(
                    df,
                    x_col=x_col,
                    y_col=y_col,
                    color_col=None if color_col == "None" else color_col,
                )
                st.plotly_chart(fig, width="stretch")

                if reg_stats is not None:
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Valid Pairs (n)", f"{reg_stats['n_valid']:,}")
                    m2.metric("OLS R-Squared", f"{reg_stats['r_squared']:.4f}")
                    m3.metric("Pearson r", f"{reg_stats['r_value']:.4f}")
                    m4.metric("Slope", f"{reg_stats['slope']:.4f}")
                    m5.metric("p-value", f"{reg_stats['p_value']:.4e}")
                    st.caption(reg_stats["disclaimer"])
                elif x_col == y_col:
                    st.info("Self-comparison selected (X == Y): exploratory OLS trendline omitted.")
                else:
                    st.info(
                        "Exploratory OLS trendline omitted (requires >= 3 non-constant finite pairs)."
                    )
            except ValidationError as exc:
                st.error(str(exc))


def render_ml_sandbox_page() -> None:
    """Render Leakage-Safe Local Scikit-Learn Baseline ML Sandbox."""
    st.header("Baseline ML Sandbox (Validated Leakage-Safe Holdout)")
    st.caption(
        "Validated holdout evaluation ALWAYS runs on the immutable original dataset to prevent "
        "pre-split leakage from exploratory cleaning. All imputation, scaling, rare-category "
        "grouping, constant/all-null dropping, and optional IQR capping fit strictly on X_train."
    )

    df_ml = st.session_state.df_original
    if st.session_state.get("cleaning_log"):
        st.info(
            "Exploratory cleaning edits on the working table are isolated from this validated "
            "ML evaluation to guarantee zero pre-split data leakage."
        )

    all_cols = df_ml.columns.tolist()
    if len(all_cols) < 2:
        st.warning("Dataset needs at least 2 columns (1 feature + 1 target) to train a model.")
        return

    default_target_idx = (
        all_cols.index(st.session_state.ml_target_col)
        if st.session_state.get("ml_target_col") in all_cols
        else len(all_cols) - 1
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        target_col = st.selectbox("Target Column", options=all_cols, index=default_target_idx)
        st.session_state.ml_target_col = target_col
        if target_col not in st.session_state.protected_columns:
            st.session_state.protected_columns = list(st.session_state.protected_columns) + [
                target_col
            ]

    suggestion = suggest_task_type(df_ml[target_col])
    with c2:
        task_choice = st.radio(
            "Task Type (Explicit Selection)",
            options=["regression", "classification"],
            index=0 if suggestion.suggested == "regression" else 1,
            horizontal=True,
            format_func=lambda t: t.title(),
            help=suggestion.reason,
        )

    if suggestion.ambiguous:
        st.info(f"Task advisory: {suggestion.reason}")

    with c3:
        model_options = (
            ["Random Forest Regressor", "Linear Regression"]
            if task_choice == "regression"
            else ["Random Forest Classifier", "Logistic Regression"]
        )
        model_name = st.selectbox("Model Algorithm", options=model_options)

    likely_ids = set(detect_identifier_columns(df_ml))
    feature_candidates = [col for col in all_cols if col != target_col]
    default_features = [col for col in feature_candidates if col not in likely_ids] or feature_candidates

    selected_features = st.multiselect(
        "Feature Columns (Identifiers excluded by default)",
        options=feature_candidates,
        default=default_features,
    )

    hp1, hp2, hp3, hp4 = st.columns(4)
    with hp1:
        test_size = st.slider(
            "Test Split Fraction", min_value=0.10, max_value=0.40, value=0.20, step=0.05
        )
    with hp2:
        n_estimators = st.slider(
            "RF Trees (n_estimators)",
            20,
            200,
            80,
            step=10,
            disabled="Random Forest" not in model_name,
        )
    with hp3:
        max_depth = st.slider(
            "RF Max Depth",
            2,
            20,
            8,
            step=1,
            disabled="Random Forest" not in model_name,
        )
    with hp4:
        max_categories = st.slider(
            "Max Categories / Column",
            5,
            50,
            20,
            step=5,
            help="Bounds OneHotEncoder width by grouping rare training categories using a collision-free sentinel.",
        )

    opt1, opt2, opt3, opt4 = st.columns(4)
    with opt1:
        duplicate_policy = st.selectbox(
            "Duplicate Predictor Policy",
            options=["group", "deduplicate"],
            index=0,
            format_func=lambda p: (
                "Group identical rows (preserve observations)"
                if p == "group"
                else "Deduplicate predictors before split"
            ),
            help=(
                "'group' keeps identical selected predictor records in the same partition without "
                "deleting observations; 'deduplicate' removes repeated predictor rows first and "
                "rejects conflicting target values across duplicate predictors."
            ),
        )
    with opt2:
        max_split_deviation = st.slider(
            "Max Split Deviation",
            min_value=0.02,
            max_value=0.30,
            value=0.10,
            step=0.02,
            help=(
                "Maximum permitted absolute difference between requested and achieved holdout "
                "fraction across all split paths (unavoidable integer discretization + "
                "group-induced deviation, EDA-038 / EDA-045)."
            ),
        )
    with opt3:
        winsorize_in_fold = st.checkbox(
            "Cap numeric IQR outliers inside training fold only",
            value=False,
        )
    with opt4:
        random_state = int(
            st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
        )

    original_fp = st.session_state.dataset_identity.parsed_fingerprint
    current_ml_config = build_ml_evaluation_config(
        dataset_fingerprint=original_fp,
        target_col=target_col,
        feature_cols=selected_features,
        model_name=model_name,
        task_type=task_choice,
        test_size=test_size,
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_categories=max_categories,
        winsorize_iqr_in_fold=winsorize_in_fold,
        duplicate_policy=duplicate_policy,
        max_split_deviation=max_split_deviation,
        random_state=random_state,
    )

    _render_resource_budget_caption()
    if st.button("Train Baseline Model", type="primary"):
        with st.spinner("Validating inputs and fitting leakage-safe local Scikit-Learn pipeline..."):
            try:
                result = train_baseline_model(
                    df=df_ml,
                    target_col=target_col,
                    feature_cols=selected_features,
                    model_name=model_name,
                    task_type=task_choice,
                    test_size=test_size,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    max_categories=max_categories,
                    winsorize_iqr_in_fold=winsorize_in_fold,
                    duplicate_policy=duplicate_policy,
                    max_split_deviation=max_split_deviation,
                    random_state=random_state,
                )
                cache_ml_result(st.session_state, current_ml_config, result)
            except ValidationError as exc:
                st.error(f"Validation error: {exc}")
                return
            except Exception as exc:
                st.error(f"Model training failed: {exc}")
                return

    cached_view = resolve_cached_ml_result(st.session_state, original_fp, current_ml_config)
    if cached_view["status"] in ("fresh", "stale") and cached_view["result"] is not None:
        result = cached_view["result"]
        cached_config = cached_view["cached_config"]
        if cached_view["status"] == "stale":
            st.warning(
                "Stale cached model result (EDA-056): evaluation controls have changed since this "
                f"model was trained ({'; '.join(cached_view['differences'])}). "
                "Click 'Train Baseline Model' to re-evaluate with your current configuration. "
                f"Displayed metrics below belong to the previous run: {cached_config.format_summary()}."
            )
        else:
            st.caption(
                f"Verified evaluation configuration ({cached_config.config_fingerprint[:12]}): "
                f"{cached_config.format_summary()}"
            )

        st.success(
            f"Trained {result['model_name']} ({result['task_type'].title()}) on "
            f"{result['n_train']:,} train rows / {result['n_test']:,} test rows "
            f"(Requested holdout: {result['requested_test_size']:.1%} [{result['requested_n_test']:,}] · "
            f"Achieved: {result['actual_test_size']:.1%} [{result['actual_n_test']:,}] · "
            f"Deviation: {result['test_size_deviation']:.1%} "
            f"[unavoidable: {result['unavoidable_integer_deviation']:.1%}, "
            f"group-induced: {result['group_induced_deviation']:.1%}] · "
            f"{result['encoded_feature_count']} encoded features · "
            f"Duplicate policy: {result['duplicate_policy']} · "
            f"Train/Test predictor overlap: {result['train_test_predictor_overlap']})."
        )

        for msg in result["warnings"]:
            st.warning(msg)

        metric_cols = st.columns(len(result["metrics"]))
        for idx, (label, val) in enumerate(result["metrics"].items()):
            metric_cols[idx].metric(label, val)

        if result["class_support"] is not None:
            st.subheader("Per-Class Partition Support")
            st.dataframe(result["class_support"], width="stretch", hide_index=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.plotly_chart(result["importance_fig"], width="stretch")
        with col_right:
            st.plotly_chart(result["evaluation_fig"], width="stretch")



def _render_resource_budget_caption() -> None:
    """Disclose the active EDA-026 preflight memory budget (never trains or allocates)."""
    try:
        budget = ResourceBudget.from_environment()
    except ValidationError as exc:
        st.error(f"Invalid resource budget configuration: {exc}")
        return
    st.caption(
        f"Memory safeguard (EDA-026): each model fit is preflighted against a projected-allocation budget of "
        f"{budget.max_projected_bytes / (1024 * 1024):,.0f} MiB ({budget.source}; safety margin "
        f"{budget.safety_margin:g}x; override with `{BUDGET_ENV_VAR}`). Configurations projected to exceed it "
        "are rejected before training; rows and predictors are never silently dropped. The projection is a "
        "conservative estimate, not a guarantee of exact process memory."
    )


def _get_experiment_ledger() -> ExperimentLedger:
    if "m04_experiment_ledger" not in st.session_state:
        st.session_state.m04_experiment_ledger = ExperimentLedger()
    return st.session_state.m04_experiment_ledger


def render_model_evaluation_lab_page() -> None:
    """Render Reproducible Machine Learning Evaluation Laboratory (EDA-M04 / v0.5.0-dev)."""
    st.header("Model Evaluation Laboratory (Duplicate-Aware CV & Reserved Holdout)")
    st.caption(
        "Validated evaluation ALWAYS operates on the immutable original dataset (`df_original`). "
        "Separates duplicate-aware development cross-validation from explicit final reserved-holdout evaluation."
    )

    df_ml = st.session_state.df_original
    original_fp = st.session_state.dataset_identity.parsed_fingerprint
    # EDA-079: reset dataset-bound laboratory widget state when the original dataset is replaced.
    reset_keys = reconcile_lab_widget_state(st.session_state, st.session_state.dataset_identity.session_key)
    _dataset_key = st.session_state.dataset_identity.session_key

    def _lk(base: str) -> str:
        # EDA-079: dataset-scoped widget identity so a real browser renders fresh widgets on replacement.
        return lab_widget_key(base, _dataset_key)

    if reset_keys:
        st.info(
            "A different dataset was loaded: laboratory selections (target, task type, predictors, models, "
            "baseline) and evaluation-plan settings were reset to defaults derived from the new dataset. "
            "Model hyperparameter preferences were kept. Nothing was trained."
        )
    if st.session_state.get("cleaning_log"):
        st.info(
            "Exploratory cleaning edits on the working dataset are isolated from this evaluation "
            "laboratory to guarantee zero pre-split data leakage."
        )
    if not SKLEARN_AVAILABLE:
        st.error(
            "scikit-learn is not installed in this environment; partition planning works locally, "
            "but estimator fitting is unavailable until requirements.txt is installed."
        )

    all_cols = df_ml.columns.tolist()
    if len(all_cols) < 2:
        st.warning("Dataset needs at least 2 columns (1 feature + 1 target) for evaluation.")
        return

    default_target_idx = (
        all_cols.index(st.session_state.ml_target_col)
        if st.session_state.get("ml_target_col") in all_cols
        else len(all_cols) - 1
    )
    c1, c2 = st.columns(2)
    with c1:
        target_col = st.selectbox("Target Column", options=all_cols, index=default_target_idx, key=_lk("m04_target"))
    suggestion = suggest_task_type(df_ml[target_col])
    with c2:
        task_choice = st.radio(
            "Task Type (Explicit Selection)",
            options=["regression", "classification"],
            index=0 if suggestion.suggested == "regression" else 1,
            horizontal=True,
            format_func=lambda t: t.title(),
            help=suggestion.reason,
            key=_lk("m04_task"),
        )

    likely_ids = set(detect_identifier_columns(df_ml))
    feature_candidates = [col for col in all_cols if col != target_col]
    default_features = [col for col in feature_candidates if col not in likely_ids] or feature_candidates
    selected_features = st.multiselect(
        "Predictor Columns (Identifiers excluded by default)",
        options=feature_candidates,
        default=default_features,
        key=_lk("m04_features"),
    )

    st.subheader("1. Duplicate-Aware Evaluation Plan")
    p1, p2, p3, p4, p5 = st.columns(5)
    with p1:
        n_splits = int(st.slider("CV Folds (K)", MIN_CV_FOLDS, MAX_CV_FOLDS, DEFAULT_CV_FOLDS, step=1, key=_lk("m04_k")))
    with p2:
        holdout_size = float(st.slider("Reserved Holdout", 0.10, 0.40, 0.20, step=0.05, key=_lk("m04_holdout")))
    with p3:
        dup_policy = st.selectbox("Duplicate Policy", options=["group", "deduplicate"], index=0, key=_lk("m04_dup"))
    with p4:
        max_dev = float(st.slider("Max Split Deviation", 0.02, 0.30, 0.10, step=0.02, key=_lk("m04_dev")))
    with p5:
        seed = int(st.number_input("Split Seed", min_value=0, max_value=9999, value=42, step=1, key=_lk("m04_seed")))

    if not selected_features:
        st.warning("Select at least one predictor column to build an evaluation plan.")
        return

    try:
        plan_cfg = EvaluationPlanConfig(
            target_col=target_col,
            feature_cols=tuple(selected_features),
            task_type=task_choice,
            n_splits=n_splits,
            holdout_size=holdout_size,
            duplicate_policy=dup_policy,
            max_split_deviation=max_dev,
            random_state=seed,
        )
        plan = build_evaluation_plan(df_ml, plan_cfg)
    except ValidationError as exc:
        st.error(f"Evaluation plan infeasible: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Validated Cohort", f"{plan.cohort_row_count:,}")
    m2.metric("Dev / Holdout", f"{len(plan.dev_positions):,} / {len(plan.holdout_positions):,}")
    m3.metric("Unique Predictor Groups", f"{plan.unique_group_count:,}")
    m4.metric("Dev/Holdout Overlap", f"{plan.dev_holdout_predictor_overlap}")
    st.caption(
        f"Plan FP: `{plan.plan_fingerprint[:12]}` · Achieved Holdout: {plan.achieved_holdout_size:.1%} "
        f"(Deviation: {plan.holdout_size_deviation:.1%}) · Max Fold Overlap: {plan.max_fold_predictor_overlap}"
    )
    for w in plan.warnings:
        st.warning(w)

    with st.expander("Preview Fold Sizes & Class Supports", expanded=False):
        fold_rows = [
            {
                "Fold": f.fold_index,
                "Train Rows": f.train_size,
                "Val Rows": f.val_size,
                "Train Groups": f.train_group_count,
                "Val Groups": f.val_group_count,
                "Val Class Support": (
                    ", ".join(f"{k}: {v}" for k, v in f.val_class_counts)
                    if f.val_class_counts is not None
                    else "Regression"
                ),
            }
            for f in plan.folds
        ]
        st.dataframe(pd.DataFrame(fold_rows), width="stretch", hide_index=True)

    st.subheader("2. Candidate Models & Dummy Baselines")
    model_catalog = (
        list(SUPPORTED_REGRESSION_MODELS)
        if task_choice == "regression"
        else list(SUPPORTED_CLASSIFICATION_MODELS)
    )
    selected_models = st.multiselect(
        "Models to compare on identical folds",
        options=model_catalog,
        default=model_catalog,
        key=_lk("m04_models"),
    )
    baseline_options = [m for m in selected_models if m.startswith("Dummy")]
    if not baseline_options:
        st.warning("Include at least one Dummy baseline model for fair comparison (EDA-025).")
        return
    designated_baseline = st.selectbox("Designated Baseline for Delta Comparison", options=baseline_options, key=_lk("m04_base"))

    h1, h2, h3, h4 = st.columns(4)
    with h1:
        rf_trees = int(st.slider("RF n_estimators", 20, 200, 80, step=10, key="m04_rf_n"))
    with h2:
        rf_depth = int(st.slider("RF max_depth", 2, 20, 8, step=1, key="m04_rf_d"))
    with h3:
        max_cats = int(st.slider("Max Categories / Col", 5, 50, 20, step=5, key="m04_cats"))
    with h4:
        win_iqr = st.checkbox("Train-only IQR capping", value=False, key="m04_iqr")

    model_specs = tuple(
        ModelSpec(
            model_name=name,
            task_type=task_choice,
            n_estimators=rf_trees if "Random Forest" in name else None,
            max_depth=rf_depth if "Random Forest" in name else None,
            max_categories=max_cats,
            winsorize_iqr_in_fold=win_iqr,
            random_state=seed,
        )
        for name in selected_models
    )
    current_cfg_id = build_experiment_config_identity(
        original_fp, plan.plan_fingerprint, model_specs, designated_baseline
    )

    ledger = _get_experiment_ledger()

    _render_resource_budget_caption()
    if st.button("Run Cross-Validation", type="primary", key="m04_run_cv"):
        with st.spinner("Running duplicate-aware cross-validation with fresh fold-local pipelines..."):
            try:
                run_cross_validation_experiment(
                    df_original=df_ml,
                    plan=plan,
                    model_specs=model_specs,
                    designated_baseline=designated_baseline,
                    dataset_name=st.session_state.dataset_name,
                    ledger=ledger,
                )
            except ValidationError as exc:
                st.error(f"Cross-validation was not started: {exc}")

    active_state = ledger.resolve_active_state(
        current_original_dataset_fingerprint=original_fp,
        current_plan_fingerprint=plan.plan_fingerprint,
        current_config_identity_fingerprint=current_cfg_id,
    )
    active_rec = active_state["record"]
    if active_state["status"] == "stale" and active_rec is not None:
        st.warning(
            "Stale cross-validation results: "
            + " ".join(active_state["differences"])
            + " Click 'Run Cross-Validation' to evaluate your updated configuration."
        )
    elif active_state["status"] == "invalidated":
        st.info("Previous laboratory results were invalidated after replacing the dataset.")

    if active_rec is not None:
        st.subheader(f"3. Cross-Validation Leaderboard ({active_rec.experiment_id} · Status: {active_rec.status})")
        for ew in active_rec.warnings:
            st.warning(ew)

        if active_rec.model_results:
            rows = []
            for mr in active_rec.model_results:
                fa = mr.get("fold_aggregates") or {}
                po = mr.get("pooled_metrics") or {}
                bc = mr.get("baseline_comparison") or {}
                if active_rec.task_type == "regression":
                    rows.append({
                        "Model": mr["model_name"],
                        "Status": mr["status"],
                        "Mean MAE": format_optional_metric((fa.get("mae") or {}).get("mean"), ",.4f"),
                        "MAE Std": format_optional_metric((fa.get("mae") or {}).get("std"), ",.4f"),
                        "Pooled MAE": format_optional_metric(po.get("mae"), ",.4f"),
                        "Mean RMSE": format_optional_metric((fa.get("rmse") or {}).get("mean"), ",.4f"),
                        "Mean R²": format_optional_metric((fa.get("r2") or {}).get("mean"), ".4f"),
                        "Pooled R²": format_optional_metric(po.get("r2"), ".4f"),
                        "MAE Impr vs Base": format_optional_metric((bc.get("mae") or {}).get("improvement_delta"), "+,.4f"),
                    })
                else:
                    rows.append({
                        "Model": mr["model_name"],
                        "Status": mr["status"],
                        "Mean Acc": format_optional_metric((fa.get("accuracy") or {}).get("mean"), ".4f"),
                        "Pooled Acc": format_optional_metric(po.get("accuracy"), ".4f"),
                        "Mean Macro F1": format_optional_metric((fa.get("macro_f1") or {}).get("mean"), ".4f"),
                        "F1 Std": format_optional_metric((fa.get("macro_f1") or {}).get("std"), ".4f"),
                        "Pooled Macro F1": format_optional_metric(po.get("macro_f1"), ".4f"),
                        "Mean Bal Acc": format_optional_metric((fa.get("balanced_accuracy") or {}).get("mean"), ".4f"),
                        "F1 Impr vs Base": format_optional_metric((bc.get("macro_f1") or {}).get("improvement_delta"), "+.4f"),
                    })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            # Fold performance chart (Plotly)
            primary_metric = "rmse" if active_rec.task_type == "regression" else "macro_f1"
            fig_folds = go.Figure()
            for mr in active_rec.model_results:
                xs = [fr["fold_index"] for fr in mr["fold_results"]]
                ys = [
                    fr["metrics"].get(primary_metric)
                    if (fr["status"] == "completed" and fr["metrics"] is not None)
                    else None
                    for fr in mr["fold_results"]
                ]
                if any(v is not None for v in ys):
                    fig_folds.add_trace(
                        go.Scatter(x=xs, y=ys, mode="lines+markers", connectgaps=False, name=mr["model_name"])
                    )
            fig_folds.update_layout(
                title=f"Development Fold Performance ({primary_metric.upper()}) — Out-of-Fold Validation",
                xaxis_title="Fold Index",
                yaxis_title=primary_metric.upper(),
                template="plotly_white",
                height=340,
            )
            st.plotly_chart(fig_folds, width="stretch")

            # I. Out-of-fold diagnostics (EDA-076)
            st.subheader("Out-of-Fold Validation Diagnostics (Development Cohort)")
            completed_models = [mr for mr in active_rec.model_results if mr["status"] == "completed"]
            if not completed_models:
                st.info("No completed models available for out-of-fold diagnostics.")
            else:
                diag_names = [mr["model_name"] for mr in completed_models]
                diag_choice = st.selectbox("Select Completed Model for OOF Diagnostics", options=diag_names, key=_lk("m04_diag_model"))
                chosen_mr = next(mr for mr in completed_models if mr["model_name"] == diag_choice)
                po = chosen_mr.get("pooled_metrics") or {}
                if active_rec.task_type == "regression":
                    dp = chosen_mr.get("diagnostic_payload") or {}
                    if dp.get("actual_sample"):
                        if dp.get("is_sampled"):
                            st.caption(
                                f"Showing deterministic sample of {dp['sampled_points']:,} / {dp['total_points']:,} "
                                "development out-of-fold observations (excluded from default exported reports)."
                            )
                        d_left, d_right = st.columns(2)
                        with d_left:
                            fig_ap = go.Figure()
                            fig_ap.add_trace(go.Scatter(x=dp["actual_sample"], y=dp["predicted_sample"], mode="markers", name="OOF Predictions", opacity=0.7))
                            lo_v = min(min(dp["actual_sample"]), min(dp["predicted_sample"]))
                            hi_v = max(max(dp["actual_sample"]), max(dp["predicted_sample"]))
                            fig_ap.add_trace(go.Scatter(x=[lo_v, hi_v], y=[lo_v, hi_v], mode="lines", name="Ideal y=x", line={"dash": "dash"}))
                            fig_ap.update_layout(title="Development OOF: Actual vs. Predicted", xaxis_title="Actual", yaxis_title="Predicted", template="plotly_white", height=320)
                            st.plotly_chart(fig_ap, width="stretch")
                        with d_right:
                            rh = dp.get("residual_histogram")
                            if rh and rh.get("status") == "available" and rh.get("x_values"):
                                fig_rh = go.Figure(
                                    go.Bar(
                                        x=rh["x_values"],
                                        y=rh["counts"],
                                        customdata=rh["interval_labels"],
                                        hovertemplate="Bin: %{customdata}<br>Count: %{y}<extra></extra>",
                                        name="Residuals",
                                    )
                                )
                                rh_layout: dict[str, Any] = {
                                    "title": f"Development OOF: Residual Distribution ({rh['effective_bin_count']} Bins, n={rh['total_counted']:,})",
                                    "xaxis_title": "Residual (Actual - Predicted)" if rh.get("coordinate_mode") == "numeric_centers" else "Residual Bin Intervals",
                                    "yaxis_title": "Count",
                                    "template": "plotly_white",
                                    "height": 320,
                                }
                                if rh.get("coordinate_mode") == "ordinal_intervals":
                                    rh_layout["xaxis"] = {
                                        "tickmode": "array",
                                        "tickvals": rh["x_values"],
                                        "ticktext": rh["interval_labels"],
                                    }
                                fig_rh.update_layout(**rh_layout)
                                st.plotly_chart(fig_rh, width="stretch")
                                if rh.get("axis_disclosure"):
                                    st.caption(rh["axis_disclosure"])
                            elif rh and rh.get("unavailable_reason"):
                                st.info(f"Residual histogram unavailable: {rh['unavailable_reason']}")
                else:
                    cm = po.get("confusion_matrix")
                    labels = po.get("global_labels") or []
                    if cm and labels:
                        c_left, c_right = st.columns(2)
                        with c_left:
                            cm_df = pd.DataFrame(cm, index=[f"True: {l}" for l in labels], columns=[f"Pred: {l}" for l in labels])
                            st.caption("Development OOF Confusion Matrix (Global Label Order)")
                            st.dataframe(cm_df, width="stretch")
                        with c_right:
                            pc = po.get("per_class") or []
                            st.caption("Development OOF Per-Class Support & Metrics")
                            st.dataframe(pd.DataFrame(pc), width="stretch", hide_index=True)
                    for pw in po.get("warnings") or []:
                        st.warning(pw)

            st.subheader("4. Explicit Final Reserved-Holdout Evaluation")
            st.caption(
                "Fits a fresh preprocessing pipeline and estimator on the complete development cohort "
                "and evaluates strictly on the reserved holdout. Avoid repeatedly consulting the holdout during model selection."
            )
            spec_by_name = {sp.model_name: sp for sp in active_rec.model_specs}
            chosen_holdout_model = st.selectbox(
                "Select model for final reserved-holdout evaluation",
                options=list(spec_by_name.keys()),
                key=_lk("m04_holdout_model"),
            )
            consult_caption = st.empty()
            if st.button("Evaluate Selected Model on Reserved Holdout", key="m04_run_holdout"):
                if active_state["status"] != "fresh":
                    st.error(
                        "Cannot evaluate reserved holdout on stale or mismatched configuration; "
                        "re-run Cross-Validation for the current configuration first."
                    )
                else:
                    prior = ledger.get_holdout_consultation_summary(
                        original_fp, plan.holdout_membership_fingerprint
                    )
                    try:
                        ho_rec = run_final_holdout_evaluation(
                            df_original=df_ml,
                            plan=plan,
                            model_spec=spec_by_name[chosen_holdout_model],
                            prior_holdout_count=prior["attempted"],
                        )
                        active_rec = ledger.attach_holdout_evaluation(active_rec.experiment_id, ho_rec)
                    except ValidationError as exc:
                        # Rejected before fitting or not attachable: no consultation is recorded.
                        st.error(f"Reserved-holdout evaluation was not recorded: {exc}")
            # EDA-081: summarise AFTER any attachment so the count reflects this run's consultation.
            ho_consult = ledger.get_holdout_consultation_summary(original_fp, plan.holdout_membership_fingerprint)
            consult_caption.caption(
                f"Session consultations of this reserved holdout across all experiments: "
                f"{ho_consult['attempted']} attempted ({ho_consult['completed']} completed, {ho_consult['failed']} failed)."
            )

            if active_rec.holdout_evaluations:
                for h in active_rec.holdout_evaluations:
                    st.markdown(
                        f"**Holdout Evaluation #{h.evaluation_index} — {h.model_name}** "
                        f"(`{h.status}` · Dev: {h.dev_size:,} · Holdout: {h.holdout_size:,} · Overlap: {h.dev_holdout_predictor_overlap})"
                    )
                    for hw in h.warnings:
                        st.warning(hw)
                    if h.error_message:
                        st.error(f"Holdout evaluation error: {h.error_message}")
                    # EDA-080: render a serializable defensive copy; the frozen record is never mutated.
                    metrics_copy = h.get_metrics_copy()
                    if metrics_copy:
                        st.json(metrics_copy)

        st.divider()
        st.subheader("5. Retained Experiment History & Local Report Downloads")
        history_records = ledger.list_experiments()
        if history_records:
            hist_rows = [
                {
                    "Experiment ID": r.experiment_id,
                    "Dataset": r.dataset_name,
                    "Task / Target": f"{r.task_type} / {r.target_col}",
                    "Status": r.status,
                    "Plan FP": r.plan_fingerprint[:12],
                    "Holdout Evals": len(r.holdout_evaluations),
                }
                for r in history_records
            ]
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
            hist_ids = [r.experiment_id for r in history_records]
            selected_exp_id = st.selectbox(
                "Select experiment record to inspect & export (no retraining triggered)",
                options=hist_ids,
                index=len(hist_ids) - 1,
                key=_lk("m04_hist_select"),
            )
            export_rec = ledger.get_experiment(selected_exp_id) or active_rec
        else:
            export_rec = active_rec

        st.caption(EXPERIMENT_PRIVACY_NOTICE)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                f"Download JSON Report ({export_rec.experiment_id})",
                data=export_experiment_report_json(export_rec).encode("utf-8"),
                file_name=f"zeroapi_{export_rec.experiment_id}_report.json",
                mime="application/json",
                width="stretch",
                type="primary",
            )
        with d2:
            st.download_button(
                f"Download Markdown Report ({export_rec.experiment_id})",
                data=export_experiment_report_markdown(export_rec).encode("utf-8"),
                file_name=f"zeroapi_{export_rec.experiment_id}_report.md",
                mime="text/markdown",
                width="stretch",
            )


def main() -> None:
    _init_session_state()
    workspace = render_sidebar()
    df = st.session_state.df_current

    if workspace == "Data Health Report":
        render_health_report_page(df)
    elif workspace == "Transformation History":
        render_transformation_history_page()
    elif workspace == "Dataset Comparison & Reports":
        render_comparison_report_page()
    elif workspace == "Interactive Visual Studio":
        render_visual_studio_page(df)
    elif workspace == "Baseline ML Sandbox":
        render_ml_sandbox_page()
    else:
        render_model_evaluation_lab_page()


if __name__ == "__main__":
    main()
