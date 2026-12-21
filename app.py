"""
ZeroAPI AutoEDA Studio 2.0 — Obsidian & Amethyst Analytical Workstation
=====================================================================
Runs locally on 127.0.0.1 in Local Workstation Mode, or on a remote hosting server
with synthetic datasets in Hosted Demo Mode. Zero external LLM APIs, zero remote assets.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from studio import STUDIO_EDITION, STUDIO_THEME_NAME
from studio.charts import style_plotly_figure
from studio.components import (
    KPICardSpec,
    esc,
    render_compact_bar_panel,
    render_kpi_grid,
    render_section_header,
    render_status_banner,
    render_timeline_cards,
    render_workspace_header,
)
from studio.runtime import (
    RUNTIME_ENV_VAR,
    RuntimePolicy,
    is_upload_permitted,
    resolve_runtime_policy,
)
from studio.theme import (
    FAVICON_SVG_PATH,
    LOGO_SVG_PATH,
    build_theme_css,
    get_theme_tokens,
    read_svg_asset,
)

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
    ENGINE_VERSION,
    RECIPE_PRIVACY_NOTICE,
    RECIPE_SCHEMA_VERSION,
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
    page_title="ZeroAPI AutoEDA Studio",
    page_icon=str(FAVICON_SVG_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)

_WORKSPACE_LABELS = {
    "Data Health Report": "Data Health",
    "Transformation History": "Transformation History",
    "Dataset Comparison & Reports": "Dataset Comparison",
    "Interactive Visual Studio": "Visual Studio",
    "Baseline ML Sandbox": "Baseline Sandbox",
    "Model Evaluation Laboratory": "Evaluation Laboratory",
}


def _get_session() -> TransformationSession:
    return st.session_state.tx_session


def _get_theme_mode() -> str:
    mode = st.session_state.get("studio_theme", "dark")
    return "light" if mode == "light" else "dark"


def _init_session_state(policy: RuntimePolicy | None = None) -> None:
    """Initialize immutable original dataset, content identity, theme, and bounded session."""
    if "studio_theme" not in st.session_state:
        st.session_state.studio_theme = "dark"
    if policy is not None and policy.is_hosted and policy.recommended_budget_mib is not None:
        os.environ.setdefault(BUDGET_ENV_VAR, str(policy.recommended_budget_mib))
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


def render_sidebar(policy: RuntimePolicy | None = None) -> str:
    """Render sidebar branding, grouped navigation, data management, and system controls."""
    active_policy = policy if policy is not None else resolve_runtime_policy()
    logo_svg = read_svg_asset(LOGO_SVG_PATH)

    with st.sidebar:
        st.markdown(
            f'<div class="za-brand">'
            f'<div class="za-brand-logo">{logo_svg}</div>'
            '<div class="za-brand-meta">'
            '<div class="za-brand-title">ZeroAPI AutoEDA</div>'
            '<div class="za-brand-sub">'
            f'<span>{esc(STUDIO_EDITION)}</span>'
            f'<span class="za-mono">v{esc(APP_VERSION)}</span>'
            f'<span class="za-runtime-pill" data-mode="{esc(active_policy.mode)}">'
            f'{esc(active_policy.badge_label)}</span>'
            '</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="za-nav-section">Analytics</div>', unsafe_allow_html=True)
        workspace = st.radio(
            "Select module",
            options=list(_WORKSPACE_LABELS.keys()),
            format_func=lambda name: _WORKSPACE_LABELS.get(name, name),
            label_visibility="collapsed",
        )

        st.markdown('<div class="za-nav-section">Data Management</div>', unsafe_allow_html=True)
        sample_choice = st.selectbox(
            "Synthetic sample dataset",
            options=list(SAMPLE_DATASETS.keys()),
            index=0,
            help=SAMPLE_DATASETS.get(st.session_state.get("dataset_name", "Metro Housing Market"), ""),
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

        if is_upload_permitted(active_policy, "dataset"):
            uploaded = st.file_uploader(
                "Import CSV or Excel (.xlsx)",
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
        else:
            st.caption(
                "Dataset upload disabled in Hosted Demo Mode. Explore the built-in synthetic "
                "datasets above, or run the `main` branch locally for private CSV/XLSX import."
            )

        session = _get_session()
        status = session.get_history_status()
        df = st.session_state.df_current
        mem_est = format_bytes(int(df.memory_usage(deep=True).sum()))
        st.markdown(
            '<div class="za-side-dataset">'
            f'<div class="za-side-dataset-name">{esc(st.session_state.dataset_name)}</div>'
            '<div class="za-side-dataset-meta">'
            f'{len(df):,} rows &times; {len(df.columns):,} cols &middot; {esc(mem_est)}<br/>'
            f'FP {esc(session.current_fingerprint[:12])} &middot; '
            f'Steps {status["active_step_count"]} (Redo {status["redo_step_count"]})'
            '</div></div>',
            unsafe_allow_html=True,
        )
        st.caption(_format_source_identity_caption(session.identity))

        csv_export = dataframe_to_csv_export(df, spreadsheet_safe=True)
        export_label = (
            "Export Working CSV (Safe)"
            if active_policy.is_local
            else "Export Synthetic CSV (Safe)"
        )
        st.download_button(
            label=export_label,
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
        with st.expander("Raw CSV export (unprotected)"):
            st.caption(csv_export.describe())
            st.warning(RAW_CSV_EXPORT_WARNING)
            st.download_button(
                label="Download Raw CSV (may contain formula-like strings)",
                data=dataframe_to_csv_bytes(df, spreadsheet_safe=False),
                file_name="zeroapi_cleaned_dataset_RAW_UNPROTECTED.csv",
                mime="text/csv",
                width="stretch",
                key="sidebar_raw_csv_download",
            )

        st.markdown('<div class="za-nav-section">System</div>', unsafe_allow_html=True)
        selected_theme = st.selectbox(
            "Appearance",
            options=["dark", "light"],
            index=0 if _get_theme_mode() == "dark" else 1,
            format_func=lambda m: "Obsidian Dark" if m == "dark" else "Alabaster Light",
            key="studio_appearance_select",
            help="Switch between Obsidian Dark (default) and Alabaster Light without altering session state or triggering model runs.",
        )
        if selected_theme != st.session_state.get("studio_theme"):
            st.session_state.studio_theme = selected_theme
            st.rerun()

        with st.expander("Runtime information"):
            st.markdown(f"**Mode:** {active_policy.badge_label} (`{active_policy.source}`)")
            st.caption(active_policy.privacy_disclosure)
            if active_policy.config_warning:
                st.warning(active_policy.config_warning)
            try:
                budget = ResourceBudget.from_environment()
                budget_text = f"{budget.max_projected_bytes / (1024 * 1024):,.0f} MiB ({budget.source})"
            except ValidationError as exc:
                budget_text = f"Invalid ({exc})"
            st.caption(
                f"Presentation: {STUDIO_EDITION} · App: v{APP_VERSION} · Engine: {ENGINE_VERSION} · "
                f"Recipe v{RECIPE_SCHEMA_VERSION} · FP v{FINGERPRINT_SCHEMA_VERSION} · "
                f"Memory cap: {budget_text}"
            )

        with st.expander("Documentation"):
            st.caption(
                "ANALYTICS inspects quality, provenance, original-vs-current diffs, and distributions. "
                "MACHINE LEARNING trains exclusively on the immutable original dataset (`df_original`) "
                "with leakage-safe in-fold preprocessing."
            )
            st.caption(
                f"Set `{RUNTIME_ENV_VAR}=local` (or launch `run_app.ps1` / `run_app.sh`) for local "
                "127.0.0.1 execution with CSV/XLSX and recipe uploads enabled."
            )

    return workspace


def render_health_report_page(df: pd.DataFrame) -> None:
    """Render Automated Data Health Report with enforced target/identifier protection and transactional cleaning."""
    session = _get_session()
    status = session.get_history_status()

    render_workspace_header(
        eyebrow="Analytics · Workspace 01",
        title="Data Health Report",
        description=(
            "Overflow-safe audit for missingness, ±inf values, dtype-safe duplicates, "
            "constant/mixed-type columns, identifiers, IQR & Z-score outliers, and Fisher-Pearson skewness."
        ),
        dataset_name=st.session_state.dataset_name,
        rows=len(df),
        cols=len(df.columns),
        fingerprint_abbr=session.current_fingerprint[:12],
        extra_chips=[(f"Step {status['cursor']}/{status['total_timeline_steps']}", "neutral")],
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

    render_kpi_grid([
        KPICardSpec("Row Count", f"{report['row_count']:,}", f"{report['col_count']:,} columns", tone="accent"),
        KPICardSpec(
            "Missing Cells",
            f"{report['total_missing']:,}",
            f"{report['missing_pct']:.1f}% of cells",
            tone="rose" if report["total_missing"] > 0 else "neutral",
        ),
        KPICardSpec(
            "Duplicate Rows",
            f"{report['duplicate_rows']:,}",
            "Dtype-safe exact match",
            tone="champagne" if report["duplicate_rows"] > 0 else "neutral",
        ),
        KPICardSpec(
            "±Infinite Values",
            f"{report['total_infinite']:,}",
            "Non-finite floats",
            tone="rose" if report["total_infinite"] > 0 else "neutral",
        ),
        KPICardSpec(
            "Outliers (Union)",
            f"{report['total_combined_outliers']:,}",
            f"IQR {report['total_iqr_outliers']:,} · Z>3 {report['total_zscore_outliers']:,}",
            tone="champagne" if report["total_combined_outliers"] > 0 else "neutral",
        ),
        KPICardSpec(
            "Skewed / Log1p",
            f"{report['skewed_column_count']} / {report['log1p_eligible_count']}",
            "|skew| >= 1.0 / eligible",
            tone="accent" if report["log1p_eligible_count"] > 0 else "neutral",
        ),
    ])

    col_summary: pd.DataFrame = report["column_summary"]
    miss_rows_df = col_summary[col_summary["Missing"] > 0].sort_values("Missing (%)", ascending=False).head(6)
    miss_bars = [
        (str(r["Column"]), float(r["Missing (%)"]), f"{int(r['Missing']):,} ({float(r['Missing (%)']):.1f}%)")
        for _, r in miss_rows_df.iterrows()
    ]
    out_rows_df = col_summary[
        (col_summary["Combined Outliers"] > 0) | (col_summary["Log1p Eligible"] == True)  # noqa: E712
    ].sort_values("Combined Outliers", ascending=False).head(6)
    row_denom = max(int(report["row_count"]), 1)
    out_bars = []
    for _, r in out_rows_df.iterrows():
        cnt = int(r["Combined Outliers"])
        pct = (cnt / row_denom) * 100.0
        skew_v = r["Skewness"]
        skew_tag = f" · skew {float(skew_v):.2f}" if skew_v is not None and pd.notna(skew_v) else ""
        out_bars.append((str(r["Column"]), max(pct, 4.0 if r["Log1p Eligible"] else 0.0), f"{cnt:,} out{skew_tag}"))

    v_left, v_right = st.columns(2)
    with v_left:
        render_compact_bar_panel(
            "Missingness Distribution by Column",
            miss_bars,
            tone="rose",
            empty_message="Zero missing cells across all columns.",
        )
    with v_right:
        render_compact_bar_panel(
            "Outlier & Skewness Indicators",
            out_bars,
            tone="champagne",
            empty_message="No combined IQR/Z-score outliers or log1p-eligible columns detected.",
        )

    if report["overflow_columns"]:
        st.warning(
            "Numerical overflow detected in column(s): "
            f"{', '.join(report['overflow_columns'])}. Overflowed statistics are marked N/A."
        )
    structural_notes: list[str] = []
    if report["all_null_columns"]:
        structural_notes.append(f"All-null: {', '.join(map(str, report['all_null_columns']))}")
    if report["constant_columns"]:
        structural_notes.append(f"Constant: {', '.join(map(str, report['constant_columns']))}")
    if report["mixed_type_columns"]:
        structural_notes.append(f"Mixed Python types: {', '.join(map(str, report['mixed_type_columns']))}")
    if report["high_cardinality_columns"]:
        structural_notes.append(f"High cardinality: {', '.join(map(str, report['high_cardinality_columns']))}")
    if structural_notes:
        render_status_banner("Structural Advisories", " · ".join(structural_notes), tone="warning")

    # Enforced column-value protection for designated ML target + user-selected IDs (EDA-002)
    render_section_header(
        "Protected Columns & Governance",
        "Column-value transforms skip protected columns; row filters drop matching rows.",
    )
    current_target = st.session_state.get("ml_target_col")
    default_protected = [
        c for c in st.session_state.get("protected_columns", []) if c in df.columns
    ]
    if current_target in df.columns and current_target not in default_protected:
        default_protected.append(current_target)

    p_left, p_right = st.columns([3, 2])
    with p_left:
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
    with p_right:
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
        f"Effective protected: {', '.join(effective_protected) if effective_protected else 'None'}",
    ]
    if current_target in df.columns:
        if target_is_protected:
            meta_notes.append(f"Target '{current_target}' locked")
        else:
            meta_notes.append(f"Override active on target '{current_target}'")
    if report["likely_identifier_columns"]:
        meta_notes.append(f"Likely IDs: {', '.join(report['likely_identifier_columns'])}")
    if report["degenerate_iqr_columns"]:
        meta_notes.append(f"Zero-IQR (capping disabled): {', '.join(report['degenerate_iqr_columns'])}")
    render_status_banner("Protection Policy", " · ".join(meta_notes), tone="neutral")

    render_section_header(
        "Exploratory Cleaning Actions",
        "Atomic operations on working copy only; Baseline ML Sandbox & Evaluation Lab always use df_original.",
    )

    grp1, grp2 = st.columns(2)
    with grp1:
        st.caption("Row Hygiene & Non-Finite Sanitation")
        r1, r2, r3 = st.columns(3)
        with r1:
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
        with r2:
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
        with r3:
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

    with grp2:
        st.caption("Value Imputation & Scale Transforms")
        v1, v2, v3 = st.columns(3)
        with v1:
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
        with v2:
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
        with v3:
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
        render_status_banner(
            "Active Exploratory Pipeline",
            " → ".join(rec.summary for rec in session.active_records),
            tone="neutral",
        )

    render_section_header("Column-Level Statistical Audit")
    display_df = report["column_summary"].drop(columns=["Numerical Note"], errors="ignore").copy()
    for stat_col in ("Mean", "Median", "Std Dev", "Skewness"):
        display_df[stat_col] = display_df[stat_col].map(
            lambda v: format_optional_metric(v, fmt=",.3f")
        )
    st.dataframe(display_df, width="stretch", hide_index=True)

    with st.expander("Preview Exploratory Working Dataset (First 50 Rows)", expanded=False):
        st.dataframe(df.head(50), width="stretch")


def render_transformation_history_page(policy: RuntimePolicy | None = None) -> None:
    """Render Transformation Provenance, Bounded Undo/Redo Controls, and JSON Recipe Export/Replay."""
    active_policy = policy if policy is not None else resolve_runtime_policy()
    session = _get_session()
    identity = session.identity
    status = session.get_history_status()
    df_curr = st.session_state.df_current

    render_workspace_header(
        eyebrow="Analytics · Workspace 02",
        title="Transformation History & Provenance",
        description=(
            "Cryptographic SHA-256 dataset identity, atomic operation provenance, "
            "bounded snapshot undo/redo, and schema-v2 JSON recipe export/replay."
        ),
        dataset_name=st.session_state.dataset_name,
        rows=len(df_curr),
        cols=len(df_curr.columns),
        fingerprint_abbr=session.current_fingerprint[:12],
        extra_chips=[(f"Cursor {status['cursor']}/{status['total_timeline_steps']}", "accent")],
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

    render_kpi_grid([
        KPICardSpec(
            "Current Fingerprint",
            session.current_fingerprint[:12],
            f"Orig {identity.abbreviated_fingerprint()}",
            tone="accent",
        ),
        KPICardSpec(
            "History Position",
            f"{status['cursor']} / {status['total_timeline_steps']}",
            f"Active steps: {status['active_step_count']}",
            tone="neutral",
        ),
        KPICardSpec(
            "Undo / Redo",
            f"{'Yes' if status['can_undo'] else 'No'} / {'Yes' if status['can_redo'] else 'No'}",
            f"Redo branch: {status['redo_step_count']}",
            tone="champagne" if status["redo_step_count"] > 0 else "neutral",
        ),
        KPICardSpec(
            "Retained Snapshots",
            f"{status['retained_snapshot_count']} / {status['max_undo_snapshots']}",
            f"Evicted (replayable): {status['evicted_snapshot_count']}",
            tone="neutral",
        ),
        KPICardSpec(
            "Snapshot Cache (est.)",
            format_bytes(status["retained_snapshot_bytes"]),
            f"Budget {format_bytes(status['snapshot_memory_budget_bytes'])}",
            tone="neutral",
        ),
    ])

    render_status_banner(
        "Provenance Metadata",
        f"{_format_source_identity_caption(identity)} · Snapshot budget uses pandas deep memory estimates "
        "(excluding original and active working copies).",
        tone="neutral",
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

    render_section_header("Analytical Transformation Timeline", f"{len(session.active_records)} active step(s)")
    if not session.active_records:
        st.info(
            "Working dataset matches the immutable original dataset (0 active exploratory transformations)."
        )
    else:
        tl_items = []
        rows = []
        for idx, rec in enumerate(session.active_records, start=1):
            protected_str = ", ".join(rec.effective_protected_columns) or "None"
            tl_items.append({
                "step": idx,
                "operation": rec.operation_type,
                "status": rec.outcome,
                "active": idx == len(session.active_records),
                "detail": (
                    f"Rows {rec.input_rows:,} → {rec.output_rows:,} · "
                    f"Changed cells: {rec.changed_cells:,} · Removed rows: {rec.removed_rows:,} · "
                    f"Protected: {protected_str}"
                ),
                "fp_transition": f"{rec.input_fingerprint[:8]} → {rec.output_fingerprint[:8]}",
            })
            rows.append({
                "Step": idx,
                "Operation": rec.operation_type,
                "Status": rec.outcome,
                "Parameters": json.dumps(unfreeze_value(rec.parameters), sort_keys=True),
                "Protection Scope": rec.protection_scope,
                "Effective Protected": protected_str,
                "Rows (Before → After)": f"{rec.input_rows:,} → {rec.output_rows:,}",
                "Cols (Before → After)": f"{rec.input_cols:,} → {rec.output_cols:,}",
                "Distinct Changed Cells": rec.changed_cells,
                "Mod Events": rec.total_modification_events,
                "Removed Rows": rec.removed_rows,
                "Warnings": " | ".join(rec.warnings) if rec.warnings else "None",
                "Input FP": rec.input_fingerprint[:12],
                "Output FP": rec.output_fingerprint[:12],
            })
        render_timeline_cards(tl_items)

        with st.expander("Detailed Provenance Table & Structured Audit Records", expanded=False):
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.json([rec.to_audit_dict() for rec in session.active_records])

    render_section_header("Import & Replay JSON Recipe", "Schema v2 · Allowlisted operations · Zero code execution")
    if is_upload_permitted(active_policy, "recipe"):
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
    else:
        render_status_banner(
            "Hosted Demo Policy",
            "JSON recipe uploads are disabled in Hosted Demo Mode. You can still export the active "
            "synthetic-dataset recipe above, or run the main branch locally to replay custom recipes.",
            tone="warning",
        )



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
    df_curr = st.session_state.df_current

    render_workspace_header(
        eyebrow="Analytics · Workspace 03",
        title="Dataset Comparison & Quality Reports",
        description=(
            "Descriptive before-versus-after audit comparing the immutable original dataset against "
            "the active working dataset. Highlights information loss and distributional shifts neutrally."
        ),
        dataset_name=st.session_state.dataset_name,
        rows=len(df_curr),
        cols=len(df_curr.columns),
        fingerprint_abbr=session.current_fingerprint[:12],
        extra_chips=[
            (f"Orig {session.original_fingerprint[:8]} → Curr {session.current_fingerprint[:8]}", "champagne"),
            (f"Step {status['cursor']}/{status['total_timeline_steps']}", "neutral"),
        ],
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

    ret_str = f"{m.row_retention_rate * 100:.1f}% retained" if m.row_retention_rate is not None else "N/A"
    render_kpi_grid([
        KPICardSpec("Rows (Orig → Curr)", f"{m.original_rows:,} → {m.current_rows:,}", ret_str, tone="accent"),
        KPICardSpec(
            "Missing Cells (Orig → Curr)",
            f"{m.original_missing_cells:,} → {m.current_missing_cells:,}",
            f"Delta: {m.missing_cells_delta:+,}",
            tone="champagne" if m.missing_cells_delta != 0 else "neutral",
        ),
        KPICardSpec(
            "Duplicate Rows (Orig → Curr)",
            f"{m.original_duplicate_rows:,} → {m.current_duplicate_rows:,}",
            f"Delta: {m.duplicate_rows_delta:+,}",
            tone="champagne" if m.duplicate_rows_delta != 0 else "neutral",
        ),
        KPICardSpec(
            "±Inf Values (Orig → Curr)",
            f"{m.original_infinite_values:,} → {m.current_infinite_values:,}",
            f"Delta: {m.infinite_values_delta:+,}",
            tone="rose" if m.infinite_values_delta != 0 else "neutral",
        ),
    ])

    render_section_header("Information-Loss & Analytical Advisories")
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

    tab_dist, tab_schema, tab_export = st.tabs(
        ["Distributions & Correlations", "Schema & Missingness", "Impact Timeline & Exports"]
    )

    with tab_dist:
        render_section_header("Numerical Distribution Explorer", "Champagne (Original) vs. Amethyst (Current)")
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

            render_kpi_grid([
                KPICardSpec("Finite Obs (Orig → Curr)", f"{nc.original_finite_count:,} → {nc.current_finite_count:,}", tone="neutral"),
                KPICardSpec("KS Distance (Descriptive)", format_optional_metric(nc.ks_distance, ".4f"), "No p-values", tone="accent"),
                KPICardSpec("Wasserstein Distance", format_optional_metric(nc.wasserstein_distance, ".4f"), tone="champagne"),
                KPICardSpec("Std Dev Delta", format_optional_metric(nc.std_delta, "+,.3f"), tone="rose"),
            ])
            st.caption(
                f"KS and Wasserstein distances are purely descriptive (no significance p-values). {nc.wasserstein_unit_note}"
            )

            col_plot, col_stats = st.columns([3, 2])
            with col_plot:
                if nc.histogram.status == "available":
                    tokens = get_theme_tokens(_get_theme_mode())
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
                                opacity=0.58,
                                marker_color=tokens.champagne,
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
                                opacity=0.68,
                                marker_color=tokens.accent,
                            )
                        )
                    layout_kwargs: dict[str, Any] = {
                        "barmode": "overlay",
                        "title": f"Comparable Distribution: {nc.column_display} ({nc.histogram.effective_bin_count} Shared Bins)",
                        "xaxis_title": nc.column_display if plot_spec.coordinate_mode == "numeric_centers" else f"{nc.column_display} (Exact Bin Intervals)",
                        "yaxis_title": plot_spec.y_axis_label,
                        "height": 360,
                    }
                    if plot_spec.coordinate_mode == "ordinal_intervals":
                        layout_kwargs["xaxis"] = {
                            "tickmode": "array",
                            "tickvals": list(plot_spec.x_values),
                            "ticktext": list(plot_spec.interval_labels),
                        }
                    fig.update_layout(**layout_kwargs)
                    fig = style_plotly_figure(fig, _get_theme_mode(), "comparison_histogram", height=360)
                    st.plotly_chart(fig, width="stretch", theme=None)
                    if plot_spec.axis_disclosure:
                        st.caption(plot_spec.axis_disclosure)
                    if nc.histogram.bin_reduction_note:
                        st.caption(nc.histogram.bin_reduction_note)
                else:
                    st.info(f"Comparable histogram unavailable: {nc.histogram.unavailable_reason}")
            with col_stats:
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

        render_section_header("Categorical Distribution Summary")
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
            render_kpi_grid([
                KPICardSpec("Distinct Categories", f"{cc.original_distinct_count:,} → {cc.current_distinct_count:,}", f"Delta: {cc.distinct_count_delta:+,}", tone="accent"),
                KPICardSpec("Added / Removed", f"+{cc.categories_introduced_count} / -{cc.categories_removed_count}", tone="champagne"),
                KPICardSpec("TVD (Non-Missing)", format_optional_metric(cc.tvd, ".4f"), tone="rose"),
                KPICardSpec("Non-Missing Obs", f"{cc.original_nonmissing_count:,} → {cc.current_nonmissing_count:,}", tone="neutral"),
            ])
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

        render_section_header("Correlation Changes (Descriptive)")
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

    with tab_schema:
        render_section_header("Schema Comparison")
        render_kpi_grid([
            KPICardSpec("Shared", str(len(sc.shared_columns)), tone="accent"),
            KPICardSpec("Added", str(len(sc.added_columns)), tone="champagne"),
            KPICardSpec("Removed", str(len(sc.removed_columns)), tone="rose"),
            KPICardSpec("Dtype Changed", str(len(sc.dtype_changed_columns)), tone="neutral"),
            KPICardSpec("Role Changed", str(len(sc.role_changed_columns)), tone="neutral"),
        ])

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

        render_section_header("Missingness Comparison & Attribution")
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

    with tab_export:
        render_section_header("Transformation Impact Timeline")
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

        render_section_header("Export Quality Reports", "Strict JSON (allow_nan=False) & Sanitized Markdown")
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
    session = _get_session()
    render_workspace_header(
        eyebrow="Analytics · Workspace 04",
        title="Interactive Visual Studio",
        description=(
            "Interactive Plotly charts computed from finite, overflow-safe Pandas, NumPy, and SciPy "
            "statistics with exact data preservation and adaptive Obsidian/Amethyst styling."
        ),
        dataset_name=st.session_state.dataset_name,
        rows=len(df),
        cols=len(df.columns),
        fingerprint_abbr=session.current_fingerprint[:12],
    )

    numeric_cols = [c for c in df.columns if is_true_numeric_series(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    if not numeric_cols and not categorical_cols:
        st.warning("No columns detected in this dataset.")
        return

    tab_corr, tab_dist, tab_scatter, tab_cat = st.tabs(
        ["Correlation Heatmap", "Distribution & Box Plot", "Scatter & Trendline", "Categorical Breakdown"]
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
                fig = style_plotly_figure(fig, _get_theme_mode(), "correlation_heatmap")
                st.plotly_chart(fig, width="stretch", theme=None)

                top_pairs = get_top_correlations(
                    df, method=method, top_n=8, min_pairs=int(min_pairs)
                )
                if not top_pairs.empty:
                    render_section_header("Strongest Feature Pairs")
                    st.dataframe(top_pairs, width="stretch", hide_index=True)
                else:
                    st.info(
                        f"No numeric feature pairs have at least {int(min_pairs)} valid finite observations."
                    )
            except ValidationError as exc:
                st.error(str(exc))

    with tab_dist:
        if not numeric_cols:
            st.info("No numeric columns available for distribution histograms.")
        else:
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
                fig = style_plotly_figure(fig, _get_theme_mode(), "distribution_histogram")
                st.plotly_chart(fig, width="stretch", theme=None)

                render_kpi_grid([
                    KPICardSpec("Mean", format_optional_metric(stats_dict["mean"], ",.3f"), tone="rose"),
                    KPICardSpec("Median", format_optional_metric(stats_dict["median"], ",.3f"), tone="champagne"),
                    KPICardSpec("Std Dev", format_optional_metric(stats_dict["std"], ",.3f"), tone="neutral"),
                    KPICardSpec("Skewness", format_optional_metric(stats_dict["skewness"], ".3f"), tone="accent"),
                    KPICardSpec("IQR", format_optional_metric(stats_dict["iqr"], ",.3f"), tone="neutral"),
                ])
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
                fig = style_plotly_figure(fig, _get_theme_mode(), "scatter_trendline")
                st.plotly_chart(fig, width="stretch", theme=None)

                if reg_stats is not None:
                    render_kpi_grid([
                        KPICardSpec("Valid Pairs (n)", f"{reg_stats['n_valid']:,}", tone="neutral"),
                        KPICardSpec("OLS R-Squared", f"{reg_stats['r_squared']:.4f}", tone="accent"),
                        KPICardSpec("Pearson r", f"{reg_stats['r_value']:.4f}", tone="champagne"),
                        KPICardSpec("Slope", f"{reg_stats['slope']:.4f}", tone="rose"),
                        KPICardSpec("p-value", f"{reg_stats['p_value']:.4e}", tone="neutral"),
                    ])
                    st.caption(reg_stats["disclaimer"])
                elif x_col == y_col:
                    st.info("Self-comparison selected (X == Y): exploratory OLS trendline omitted.")
                else:
                    st.info(
                        "Exploratory OLS trendline omitted (requires >= 3 non-constant finite pairs)."
                    )
            except ValidationError as exc:
                st.error(str(exc))

    with tab_cat:
        if not categorical_cols:
            st.info("No categorical or boolean columns detected in this dataset.")
        else:
            cat_col = st.selectbox("Select Categorical / Non-Numeric Column", options=categorical_cols)
            series = df[cat_col]
            total_n = int(len(series))
            missing_n = int(series.isna().sum())
            non_missing = series.dropna().astype(str)
            counts_df = (
                non_missing.value_counts()
                .head(15)
                .rename_axis("Category")
                .reset_index(name="Count")
            )
            render_kpi_grid([
                KPICardSpec("Observed Rows", f"{total_n:,}", tone="neutral"),
                KPICardSpec("Non-Missing", f"{total_n - missing_n:,}", tone="accent"),
                KPICardSpec("Missing", f"{missing_n:,}", tone="rose" if missing_n > 0 else "neutral"),
                KPICardSpec("Distinct Non-Missing", f"{int(non_missing.nunique()):,}", tone="champagne"),
            ])
            if counts_df.empty:
                st.info("Selected column has no non-missing values to chart.")
            else:
                ordered = counts_df.iloc[::-1]
                fig_cat = go.Figure(
                    go.Bar(
                        x=ordered["Count"].tolist(),
                        y=ordered["Category"].tolist(),
                        orientation="h",
                        name=str(cat_col),
                    )
                )
                fig_cat.update_layout(
                    title=f"Top Category Frequencies: {cat_col}",
                    xaxis_title="Count",
                    yaxis_title=str(cat_col),
                    height=380,
                )
                fig_cat = style_plotly_figure(fig_cat, _get_theme_mode(), "feature_importance", height=380)
                st.plotly_chart(fig_cat, width="stretch", theme=None)
                st.dataframe(counts_df, width="stretch", hide_index=True)


def render_ml_sandbox_page() -> None:
    """Render Leakage-Safe Local Scikit-Learn Baseline ML Sandbox."""
    df_ml = st.session_state.df_original
    original_fp = st.session_state.dataset_identity.parsed_fingerprint

    render_workspace_header(
        eyebrow="Machine Learning · Workspace 05",
        title="Baseline ML Sandbox",
        description=(
            "Leakage-safe single-holdout Scikit-Learn baseline modeling. Always trains on the "
            "immutable original dataset with all preprocessing fitted strictly on X_train."
        ),
        dataset_name=st.session_state.dataset_name,
        rows=len(df_ml),
        cols=len(df_ml.columns),
        fingerprint_abbr=original_fp[:12],
        extra_chips=[("Cohort: Immutable Original", "accent")],
    )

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

    render_section_header("1. Target, Task & Predictors")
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

    with c3:
        model_options = (
            ["Random Forest Regressor", "Linear Regression"]
            if task_choice == "regression"
            else ["Random Forest Classifier", "Logistic Regression"]
        )
        model_name = st.selectbox("Model Algorithm", options=model_options)

    if suggestion.ambiguous:
        st.info(f"Task advisory: {suggestion.reason}")

    likely_ids = set(detect_identifier_columns(df_ml))
    feature_candidates = [col for col in all_cols if col != target_col]
    default_features = [col for col in feature_candidates if col not in likely_ids] or feature_candidates

    selected_features = st.multiselect(
        "Feature Columns (Identifiers excluded by default)",
        options=feature_candidates,
        default=default_features,
    )

    render_section_header("2. Split, Preprocessing & Hyperparameters")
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

    render_section_header("3. Resource Budget & Explicit Execution")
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
        render_section_header("4. Holdout Metrics & Diagnostic Visualizations")
        if cached_view["status"] == "stale":
            st.warning(
                "Stale cached model result (EDA-056): evaluation controls have changed since this "
                f"model was trained ({'; '.join(cached_view['differences'])}). "
                "Click 'Train Baseline Model' to re-evaluate with your current configuration. "
                f"Displayed metrics below belong to the previous run: {cached_config.format_summary()}."
            )
        else:
            render_status_banner(
                f"Verified Run ({cached_config.config_fingerprint[:12]})",
                cached_config.format_summary(),
                tone="neutral",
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

        metric_cards = [
            KPICardSpec(label, str(val), tone="accent" if idx == 0 else "neutral")
            for idx, (label, val) in enumerate(result["metrics"].items())
        ]
        render_kpi_grid(metric_cards)

        if result["class_support"] is not None:
            with st.expander("Per-Class Partition Support", expanded=True):
                st.dataframe(result["class_support"], width="stretch", hide_index=True)

        col_left, col_right = st.columns(2)
        with col_left:
            imp_fig = style_plotly_figure(result["importance_fig"], _get_theme_mode(), "feature_importance")
            st.plotly_chart(imp_fig, width="stretch", theme=None)
        with col_right:
            eval_role = "oof_actual_pred" if result["task_type"] == "regression" else "confusion_matrix"
            eval_fig = style_plotly_figure(result["evaluation_fig"], _get_theme_mode(), eval_role)
            st.plotly_chart(eval_fig, width="stretch", theme=None)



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
    df_ml = st.session_state.df_original
    original_fp = st.session_state.dataset_identity.parsed_fingerprint
    # EDA-079: reset dataset-bound laboratory widget state when the original dataset is replaced.
    reset_keys = reconcile_lab_widget_state(st.session_state, st.session_state.dataset_identity.session_key)
    _dataset_key = st.session_state.dataset_identity.session_key

    def _lk(base: str) -> str:
        # EDA-079: dataset-scoped widget identity so a real browser renders fresh widgets on replacement.
        return lab_widget_key(base, _dataset_key)

    render_workspace_header(
        eyebrow="Machine Learning · Workspace 06 · Flagship",
        title="Model Evaluation Laboratory",
        description=(
            "Leakage-safe duplicate-aware development cross-validation separated from an explicit "
            "reserved-holdout audit. Operates strictly on the immutable original dataset."
        ),
        dataset_name=st.session_state.dataset_name,
        rows=len(df_ml),
        cols=len(df_ml.columns),
        fingerprint_abbr=original_fp[:12],
        extra_chips=[("Protocol v1", "accent"), ("Reserved Holdout Guard", "rose")],
    )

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

    render_section_header("1. Configuration & Evaluation Protocol", "Define target, task, predictors, partition protocol, and models")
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

    render_section_header("2. Partition & Fold Preview", f"Plan FP {plan.plan_fingerprint[:12]} · Dev vs. Reserved Holdout")
    render_kpi_grid([
        KPICardSpec("Validated Cohort", f"{plan.cohort_row_count:,}", f"{len(selected_features)} predictors", tone="neutral"),
        KPICardSpec(
            "Dev / Reserved Holdout",
            f"{len(plan.dev_positions):,} / {len(plan.holdout_positions):,}",
            f"Achieved {plan.achieved_holdout_size:.1%} (Δ {plan.holdout_size_deviation:.1%})",
            tone="accent",
        ),
        KPICardSpec("Unique Predictor Groups", f"{plan.unique_group_count:,}", f"Policy: {dup_policy}", tone="champagne"),
        KPICardSpec(
            "Dev/Holdout Overlap",
            f"{plan.dev_holdout_predictor_overlap}",
            f"Max Fold Overlap: {plan.max_fold_predictor_overlap}",
            tone="neutral" if plan.dev_holdout_predictor_overlap == 0 else "rose",
        ),
    ])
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

    render_section_header("Candidate Models, Dummy Baselines & Execution")
    model_catalog = (
        list(SUPPORTED_REGRESSION_MODELS)
        if task_choice == "regression"
        else list(SUPPORTED_CLASSIFICATION_MODELS)
    )
    m_left, m_right = st.columns([2, 1])
    with m_left:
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
    with m_right:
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
        render_section_header(
            f"3. Development Results & Leaderboard ({active_rec.experiment_id})",
            f"Status: {active_rec.status} · Baseline: {active_rec.designated_baseline}",
        )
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
                height=340,
            )
            fig_folds = style_plotly_figure(fig_folds, _get_theme_mode(), "cv_folds", height=340)
            st.plotly_chart(fig_folds, width="stretch", theme=None)

            render_section_header("Out-of-Fold Validation Diagnostics (Development Cohort)")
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
                            fig_ap.update_layout(title="Development OOF: Actual vs. Predicted", xaxis_title="Actual", yaxis_title="Predicted", height=320)
                            fig_ap = style_plotly_figure(fig_ap, _get_theme_mode(), "oof_actual_pred", height=320)
                            st.plotly_chart(fig_ap, width="stretch", theme=None)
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
                                    "height": 320,
                                }
                                if rh.get("coordinate_mode") == "ordinal_intervals":
                                    rh_layout["xaxis"] = {
                                        "tickmode": "array",
                                        "tickvals": rh["x_values"],
                                        "ticktext": rh["interval_labels"],
                                    }
                                fig_rh.update_layout(**rh_layout)
                                fig_rh = style_plotly_figure(fig_rh, _get_theme_mode(), "oof_residuals", height=320)
                                st.plotly_chart(fig_rh, width="stretch", theme=None)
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
                            fig_cm = go.Figure(
                                go.Heatmap(
                                    z=cm,
                                    x=[f"Pred: {l}" for l in labels],
                                    y=[f"True: {l}" for l in labels],
                                    text=cm,
                                    texttemplate="%{text}",
                                    coloraxis="coloraxis",
                                )
                            )
                            fig_cm.update_layout(
                                title="Development OOF Confusion Matrix (Global Scope)",
                                yaxis={"autorange": "reversed"},
                                height=320,
                            )
                            fig_cm = style_plotly_figure(fig_cm, _get_theme_mode(), "confusion_matrix", height=320)
                            st.plotly_chart(fig_cm, width="stretch", theme=None)
                        with c_right:
                            pc = po.get("per_class") or []
                            st.caption("Development OOF Per-Class Support & Metrics")
                            st.dataframe(pd.DataFrame(pc), width="stretch", hide_index=True)
                    for pw in po.get("warnings") or []:
                        st.warning(pw)

            render_section_header("4. Reserved-Holdout Evaluation (Isolated Final Test)", "Consult sparingly after model selection")
            render_status_banner(
                "Reserved Holdout Boundary",
                "Fits a fresh preprocessing pipeline and estimator on the complete development cohort "
                "and evaluates strictly on the reserved holdout. Repeated consultations risk selection overfitting.",
                tone="holdout",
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

        render_section_header("5. Retained Experiment History & Report Exports")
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
    policy = resolve_runtime_policy()
    _init_session_state(policy)
    st.markdown(build_theme_css(_get_theme_mode()), unsafe_allow_html=True)
    workspace = render_sidebar(policy)
    df = st.session_state.df_current

    if workspace == "Data Health Report":
        render_health_report_page(df)
    elif workspace == "Transformation History":
        render_transformation_history_page(policy)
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
