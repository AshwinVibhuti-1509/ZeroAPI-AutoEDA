"""
Reproducible Transformation Engine, Provenance Ledger, Bounded Undo/Redo Controller,
and Pure-Python Cached ML Result Attribution (EDA-M02-R1 / EDA-023, EDA-024, EDA-050,
EDA-051, EDA-054, EDA-055, EDA-056).

Architecture guarantees:
- Reuses the accepted M01 cleaning functions in `src/health_report.py` without
  duplicating or altering their statistical algorithms.
- Enforces an explicit allowlist (`SUPPORTED_OPERATIONS`) with strict parameter validation
  and clean exception translation (`StatisticalValidationError` / `ValidationError` ->
  `TransformationError` with chaining, EDA-050); zero dynamic evaluation (`eval`/`exec`/`pickle`).
- Makes all authoritative provenance records (`TransformationRecord`) recursively immutable
  via `MappingProxyType` and `tuple`, and returns completely independent deep copies from
  `to_recipe_operation_dict()` / `to_audit_dict()` (EDA-051).
- Protects designated targets and protected columns during subset deduplication by rejecting
  conflicting-value duplicate groups by default unless `allow_conflicting_protected_values=True`
  is explicitly supplied and disclosed (EDA-054).
- Separates distinct retained cells changed (`changed_cells`) from cumulative constituent
  modification events (`total_modification_events`), removed rows (`removed_rows`), and
  dtype-only column changes (`dtype_only_changed_columns`), propagating constituent warnings
  into composite parent records (EDA-055).
- Executes every operation on an isolated deep copy; validates the resulting DataFrame
  before committing so failed operations leave original data, working data, history,
  cursor, and valid redo branches completely untouched.
- Defines explicit no-op behavior: operations whose output fingerprint equals their
  input fingerprint return `outcome="no_op"` without mutating state, creating redundant
  undo snapshots, or invalidating valid redo history.
- Enforces bounded snapshot retention (`max_undo_snapshots` and approximate pandas
  `snapshot_memory_budget_bytes`) over cached undo/redo snapshots (excluding the immutable
  original dataset and current working dataset). Evicted snapshots never erase the active
  transformation recipe; undo/redo transparently recovers evicted states via deterministic
  replay from `_original_df` with fingerprint verification.
- Associates cached ML evaluation results with a normalized `MLEvaluationConfig` so stale
  results are detected whenever dataset, target, features, task, estimator, split, seed, or
  hyperparameters change while preserving valid results across exploratory cleaning (EDA-056).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.dataset_identity import (
    DatasetIdentity,
    _encode_dtype_bytes,
    build_in_memory_identity,
    clone_dataframe_owned,
    compute_dataframe_fingerprint,
    freeze_value,
    unfreeze_value,
)
from src.health_report import (
    cap_outliers_iqr,
    drop_duplicates,
    impute_missing_values,
    log1p_transform_skewed,
    remove_outliers_zscore,
    replace_infinite_with_nan,
    resolve_effective_protected_columns,
)
from src.stats_core import (
    StatisticalValidationError,
    canonical_cell_key,
    compute_iqr_fences,
    compute_numeric_summary,
    compute_row_keys,
    exact_integer_mean_and_median,
    extract_finite_float_array,
    is_integer_series,
    is_true_numeric_series,
    validate_positive_finite_float,
    validate_positive_int,
)
from src.validation import (
    ValidationError,
    is_mixed_type_series,
    validate_dataset_for_eda,
)

OPERATION_SCHEMA_VERSION: int = 2
DEFAULT_MAX_UNDO_SNAPSHOTS: int = 20
DEFAULT_SNAPSHOT_MEMORY_BUDGET_BYTES: int = 128 * 1024 * 1024  # 128 MiB approximate pandas estimate

OperationOutcome = Literal["applied", "no_op", "failed"]
ProtectionScope = Literal["column_values", "row_removal", "mixed"]

SUPPORTED_OPERATIONS: frozenset[str] = frozenset({
    "replace_infinite_with_nan",
    "drop_duplicates",
    "impute_missing_values",
    "cap_outliers_iqr",
    "remove_outliers_zscore",
    "log1p_transform_skewed",
    "apply_recommended_fixes",
})

ROW_REMOVAL_OPERATIONS: frozenset[str] = frozenset({
    "drop_duplicates",
    "remove_outliers_zscore",
})

OPERATION_PROTECTION_SCOPES: Mapping[str, ProtectionScope] = MappingProxyType({
    "replace_infinite_with_nan": "column_values",
    "drop_duplicates": "row_removal",
    "impute_missing_values": "column_values",
    "cap_outliers_iqr": "column_values",
    "remove_outliers_zscore": "row_removal",
    "log1p_transform_skewed": "column_values",
    "apply_recommended_fixes": "mixed",
})

RECOMMENDED_FIXES_BASE_SEQUENCE: tuple[str, ...] = (
    "drop_duplicates",
    "replace_infinite_with_nan",
    "impute_missing_values",
)

_ALLOWED_PARAM_KEYS: dict[str, frozenset[str]] = {
    "replace_infinite_with_nan": frozenset(),
    "drop_duplicates": frozenset({"subset", "allow_conflicting_protected_values"}),
    "impute_missing_values": frozenset({"numeric_strategy", "mixed_type_policy"}),
    "cap_outliers_iqr": frozenset({"iqr_multiplier"}),
    "remove_outliers_zscore": frozenset({"threshold"}),
    "log1p_transform_skewed": frozenset({"skew_threshold"}),
    "apply_recommended_fixes": frozenset({"cap_outliers", "mixed_type_policy"}),
}


class TransformationError(ValidationError):
    """Raised when an operation type, parameter, precondition, or replay invariant fails."""


def _json_safe_scalar(val: Any) -> Any:
    """Convert a scalar value into a strict JSON-safe representation (no NaN/Infinity)."""
    if val is None or val is pd.NA or val is pd.NaT:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return {
                "_special_float": (
                    "NaN" if math.isnan(fval) else ("+Infinity" if fval > 0 else "-Infinity")
                )
            }
        return 0.0 if fval == 0.0 else fval
    if isinstance(val, str):
        return val
    return str(val)


def _estimate_dataframe_bytes(df: pd.DataFrame) -> int:
    """
    Approximate memory usage of a pandas DataFrame in bytes via `memory_usage(deep=True)`.
    Note: This is an engineering estimate for bounded snapshot eviction, not a hard
    process-wide RSS memory guarantee.
    """
    return int(df.memory_usage(deep=True).sum())


def _normalize_column_list(
    raw_cols: Any,
    param_name: str,
    allow_sets: bool = False,
) -> list[str] | None:
    """
    Strictly validate and deduplicate a column-name sequence.
    Rejects scalars (`int`, `float`, `bool`), strings, bytes, dictionaries, and invalid entries
    with `TransformationError` (EDA-050).
    """
    if raw_cols is None:
        return None
    if isinstance(raw_cols, (str, bytes, Mapping)):
        raise TransformationError(
            f"Parameter '{param_name}' must be a list or tuple of column names, "
            f"not {type(raw_cols).__name__}."
        )
    allowed_types: tuple[type, ...] = (
        (list, tuple, set, frozenset, pd.Index) if allow_sets else (list, tuple)
    )
    if not isinstance(raw_cols, allowed_types):
        raise TransformationError(
            f"Parameter '{param_name}' must be a list or tuple of column names "
            f"(got {type(raw_cols).__name__})."
        )
    cols: list[str] = []
    seen: set[str] = set()
    for item in raw_cols:
        if not isinstance(item, str) or not item:
            raise TransformationError(
                f"Parameter '{param_name}' entries must be non-empty strings (got {item!r})."
            )
        if item not in seen:
            cols.append(item)
            seen.add(item)
    return cols


def _validate_positive_finite_param(value: Any, name: str) -> float:
    """Translate M01 `StatisticalValidationError` into `TransformationError` with chaining (EDA-050)."""
    try:
        return float(validate_positive_finite_float(value, name))
    except StatisticalValidationError as exc:
        raise TransformationError(str(exc)) from exc


def validate_operation_parameters(
    operation_type: str,
    parameters: Mapping[str, Any] | None = None,
    df_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """
    Validate an operation type against `SUPPORTED_OPERATIONS` and return a normalized,
    strict JSON-safe parameter dictionary with explicit defaults.
    All invalid inputs raise `TransformationError` (EDA-050).
    """
    if not isinstance(operation_type, str) or operation_type not in SUPPORTED_OPERATIONS:
        raise TransformationError(
            f"Unsupported transformation operation {operation_type!r}. "
            f"Allowed operations: {sorted(SUPPORTED_OPERATIONS)}."
        )

    raw_params = {} if parameters is None else parameters
    if not isinstance(raw_params, Mapping):
        raise TransformationError(
            f"Operation parameters must be a dictionary (got {type(raw_params).__name__})."
        )

    non_str_keys = [k for k in raw_params.keys() if not isinstance(k, str)]
    if non_str_keys:
        raise TransformationError(
            f"Operation parameter keys must be strings (got non-string key(s): {non_str_keys!r})."
        )

    allowed_keys = _ALLOWED_PARAM_KEYS[operation_type]
    unknown_keys = sorted(set(raw_params.keys()) - allowed_keys)
    if unknown_keys:
        raise TransformationError(
            f"Unknown parameter(s) for operation '{operation_type}': {unknown_keys}. "
            f"Allowed parameters: {sorted(allowed_keys)}."
        )

    col_set = set(df_columns) if df_columns is not None else None

    if operation_type == "replace_infinite_with_nan":
        return {}

    if operation_type == "drop_duplicates":
        subset = _normalize_column_list(raw_params.get("subset"), "subset", allow_sets=False)
        if subset is not None:
            if len(subset) == 0:
                raise TransformationError("Parameter 'subset' for drop_duplicates cannot be empty.")
            if col_set is not None:
                missing = [c for c in subset if c not in col_set]
                if missing:
                    raise TransformationError(
                        f"drop_duplicates subset contains unknown column(s): {missing}."
                    )
        allow_conflicts = raw_params.get("allow_conflicting_protected_values", False)
        if type(allow_conflicts) is not bool:
            raise TransformationError(
                "Parameter 'allow_conflicting_protected_values' must be a boolean "
                f"(got {allow_conflicts!r})."
            )
        return {
            "subset": subset,
            "allow_conflicting_protected_values": allow_conflicts,
        }

    if operation_type == "impute_missing_values":
        strategy = raw_params.get("numeric_strategy", "median")
        if not isinstance(strategy, str) or strategy not in ("median", "mean"):
            raise TransformationError(
                f"Invalid numeric_strategy {strategy!r}. Must be 'median' or 'mean'."
            )
        mixed_policy = raw_params.get("mixed_type_policy", "reject")
        if not isinstance(mixed_policy, str) or mixed_policy not in ("reject", "preserve_mode"):
            raise TransformationError(
                f"Invalid mixed_type_policy {mixed_policy!r}. Must be 'reject' or 'preserve_mode'."
            )
        return {
            "numeric_strategy": strategy,
            "mixed_type_policy": mixed_policy,
        }

    if operation_type == "cap_outliers_iqr":
        mult = _validate_positive_finite_param(
            raw_params.get("iqr_multiplier", 1.5), "iqr_multiplier"
        )
        return {"iqr_multiplier": mult}

    if operation_type == "remove_outliers_zscore":
        thresh = _validate_positive_finite_param(
            raw_params.get("threshold", 3.0), "threshold"
        )
        return {"threshold": thresh}

    if operation_type == "log1p_transform_skewed":
        skew_thresh = _validate_positive_finite_param(
            raw_params.get("skew_threshold", 1.0), "skew_threshold"
        )
        return {"skew_threshold": skew_thresh}

    if operation_type == "apply_recommended_fixes":
        cap_opt = raw_params.get("cap_outliers", False)
        if type(cap_opt) is not bool:
            raise TransformationError(
                f"Parameter 'cap_outliers' must be a boolean (got {cap_opt!r})."
            )
        mixed_policy = raw_params.get("mixed_type_policy", "reject")
        if not isinstance(mixed_policy, str) or mixed_policy not in ("reject", "preserve_mode"):
            raise TransformationError(
                f"Invalid mixed_type_policy {mixed_policy!r}. Must be 'reject' or 'preserve_mode'."
            )
        return {
            "cap_outliers": cap_opt,
            "mixed_type_policy": mixed_policy,
        }

    raise TransformationError(f"Unhandled operation type: {operation_type!r}.")


def _detect_modified_columns_same_shape(
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> tuple[list[str], int, list[str]]:
    """
    Compare two same-shape, row-aligned DataFrames cell-by-cell and return:
    - `affected_columns`: columns with >= 1 changed cell OR dtype change
    - `distinct_changed_cells`: exact count of distinct (row, col) cells whose canonical value changed
    - `dtype_only_changed_columns`: columns whose dtype changed with 0 canonical cell-value changes
    (EDA-055).
    """
    affected: list[str] = []
    dtype_only: list[str] = []
    changed_cells = 0
    for idx, col in enumerate(before.columns):
        s_before = before.iloc[:, idx]
        s_after = after.iloc[:, idx]
        b_list = s_before.tolist()
        a_list = s_after.tolist()
        col_changed = 0
        for bv, av in zip(b_list, a_list):
            if canonical_cell_key(bv) != canonical_cell_key(av):
                col_changed += 1
        dtype_changed = _encode_dtype_bytes(s_before.dtype) != _encode_dtype_bytes(s_after.dtype)
        if col_changed > 0:
            affected.append(str(col))
            changed_cells += col_changed
        elif dtype_changed:
            affected.append(str(col))
            dtype_only.append(str(col))
    return affected, changed_cells, dtype_only


def _detect_subset_deduplication_conflicts(
    df: pd.DataFrame,
    subset: list[str],
    protected_cols_to_check: list[str],
) -> tuple[list[str], int, int]:
    """
    Inspect duplicate groups defined by `subset` for conflicting values in any
    protected column or designated target outside `subset` (EDA-054).

    Returns:
    - `conflicting_columns`: ordered list of protected/target columns with conflicts
    - `conflicting_groups`: count of duplicate subset groups having >= 1 conflict
    - `conflicting_rows_discarded`: total rows dropped from conflicting duplicate groups
    """
    if not protected_cols_to_check:
        return [], 0, 0

    subset_keys = compute_row_keys(df[subset])
    groups: dict[tuple[Any, ...], list[int]] = {}
    for row_idx, key in enumerate(subset_keys):
        groups.setdefault(key, []).append(row_idx)

    conflicting_col_set: set[str] = set()
    conflicting_groups = 0
    conflicting_rows_discarded = 0

    col_values = {col: df[col].tolist() for col in protected_cols_to_check}

    for row_indices in groups.values():
        if len(row_indices) <= 1:
            continue
        group_has_conflict = False
        for col in protected_cols_to_check:
            vals = col_values[col]
            first_key = canonical_cell_key(vals[row_indices[0]])
            for r_idx in row_indices[1:]:
                if canonical_cell_key(vals[r_idx]) != first_key:
                    conflicting_col_set.add(col)
                    group_has_conflict = True
                    break
        if group_has_conflict:
            conflicting_groups += 1
            conflicting_rows_discarded += len(row_indices) - 1

    conflicting_columns = [c for c in protected_cols_to_check if c in conflicting_col_set]
    return conflicting_columns, conflicting_groups, conflicting_rows_discarded


def _collect_imputation_fitted_params(
    before: pd.DataFrame,
    after: pd.DataFrame,
    affected_columns: list[str],
    numeric_strategy: str,
) -> dict[str, Any]:
    """Record reproducible per-column imputation metadata without raw row exports."""
    per_column: dict[str, Any] = {}
    for col in affected_columns:
        s_before = before[col]
        s_after = after[col]
        missing_mask = s_before.isna()
        if not bool(missing_mask.any()):
            continue
        first_filled = s_after.loc[missing_mask].iloc[0]
        entry: dict[str, Any] = {
            "filled_cells": int(missing_mask.sum()),
            "fill_value": _json_safe_scalar(first_filled),
            "output_dtype": str(s_after.dtype),
        }
        if is_integer_series(s_before):
            exact_stats = exact_integer_mean_and_median(s_before)
            if exact_stats is not None:
                frac = exact_stats[0] if numeric_strategy == "mean" else exact_stats[1]
                entry["exact_rational"] = f"{frac.numerator}/{frac.denominator}"
        elif is_mixed_type_series(s_before):
            entry["fill_value_type"] = type(first_filled).__name__
        per_column[col] = entry
    return {"per_column_fills": per_column}


def _collect_iqr_fitted_params(
    before: pd.DataFrame,
    affected_columns: list[str],
    iqr_multiplier: float,
) -> dict[str, Any]:
    """Record exact fitted inward-rounded IQR fences for modified columns."""
    fences_map: dict[str, Any] = {}
    for col in affected_columns:
        finite, _ = extract_finite_float_array(before[col], context="IQR fence recording")
        fences = compute_iqr_fences(finite, multiplier=iqr_multiplier)
        if fences.is_defined:
            fences_map[col] = {
                "lower": _json_safe_scalar(fences.lower),
                "upper": _json_safe_scalar(fences.upper),
                "iqr": _json_safe_scalar(fences.iqr),
            }
    return {"fences": fences_map}


def _collect_log1p_fitted_params(
    before: pd.DataFrame,
    transformed_cols: list[str],
    skew_threshold: float,
) -> dict[str, Any]:
    """Record pre-transform skewness and min values for log1p-eligible columns."""
    meta: dict[str, Any] = {}
    for col in transformed_cols:
        summary = compute_numeric_summary(before[col], skew_threshold=skew_threshold)
        meta[col] = {
            "pre_skewness": _json_safe_scalar(summary.skewness),
            "pre_min": _json_safe_scalar(summary.min_val),
        }
    return {"transformed_columns": meta}


@dataclass(frozen=True)
class TransformationRecord:
    """
    Recursively immutable provenance record separating deterministic transformation
    specification from incidental audit metadata (`operation_id`, `recorded_at_utc`).

    All nested mappings (`parameters`, `fitted_parameters`) are frozen via `MappingProxyType`
    and nested sequences via `tuple` so external callers cannot mutate authoritative history
    (EDA-051). Export helpers (`to_recipe_operation_dict`, `to_audit_dict`) return fresh
    deep-copied plain Python dictionaries and lists.

    Change-count semantics (EDA-055):
    - `changed_cells`: exact distinct retained cells whose canonical value changed between
      the aligned input/retained-row frame and output frame (NEVER cumulative modification events).
    - `total_modification_events`: sum of cell-modification events across constituent steps
      (equals `changed_cells` for single-step column operations; may exceed `changed_cells`
      for composite operations such as `apply_recommended_fixes` when the same cell is
      modified by multiple constituent steps).
    - `removed_rows`: count of rows removed.
    - `dtype_only_changed_columns`: columns whose dtype changed with 0 canonical value changes.
    """

    operation_id: str
    operation_schema_version: int
    operation_type: str
    parameters: Mapping[str, Any]
    selected_columns: tuple[str, ...]
    affected_columns: tuple[str, ...]
    effective_protected_columns: tuple[str, ...]
    designated_target: str | None
    allow_target_modification: bool
    protection_scope: ProtectionScope
    input_fingerprint: str
    output_fingerprint: str
    input_rows: int
    output_rows: int
    input_cols: int
    output_cols: int
    changed_cells: int
    removed_rows: int
    warnings: tuple[str, ...]
    outcome: OperationOutcome
    fitted_parameters: Mapping[str, Any]
    summary: str
    total_modification_events: int = 0
    dtype_only_changed_columns: tuple[str, ...] = ()
    recorded_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def __post_init__(self) -> None:
        # Recursively freeze nested dictionaries and lists so internal records are immutable (EDA-051)
        object.__setattr__(self, "parameters", freeze_value(dict(self.parameters)))
        object.__setattr__(self, "fitted_parameters", freeze_value(dict(self.fitted_parameters)))
        object.__setattr__(self, "selected_columns", tuple(str(c) for c in self.selected_columns))
        object.__setattr__(self, "affected_columns", tuple(str(c) for c in self.affected_columns))
        object.__setattr__(
            self,
            "effective_protected_columns",
            tuple(str(c) for c in self.effective_protected_columns),
        )
        object.__setattr__(
            self,
            "dtype_only_changed_columns",
            tuple(str(c) for c in self.dtype_only_changed_columns),
        )
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))

    def to_recipe_operation_dict(self) -> dict[str, Any]:
        """
        Export a fresh, independent deterministic recipe specification for this operation.
        Intentionally omits incidental audit timestamps (`recorded_at_utc`) and session-local
        IDs so identical operation sequences serialize deterministically (EDA-051).
        """
        return {
            "operation_schema_version": int(self.operation_schema_version),
            "operation_type": self.operation_type,
            "parameters": unfreeze_value(self.parameters),
            "selected_columns": list(self.selected_columns),
            "affected_columns": list(self.affected_columns),
            "effective_protected_columns": list(self.effective_protected_columns),
            "designated_target": self.designated_target,
            "allow_target_modification": bool(self.allow_target_modification),
            "protection_scope": self.protection_scope,
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "expected_input_shape": [int(self.input_rows), int(self.input_cols)],
            "expected_output_shape": [int(self.output_rows), int(self.output_cols)],
            "changed_cells": int(self.changed_cells),
            "total_modification_events": int(self.total_modification_events),
            "removed_rows": int(self.removed_rows),
            "dtype_only_changed_columns": list(self.dtype_only_changed_columns),
            "warnings": list(self.warnings),
            "fitted_parameters": unfreeze_value(self.fitted_parameters),
        }

    def to_audit_dict(self) -> dict[str, Any]:
        """Return a fresh, independent audit view including incidental metadata for UI inspection."""
        data = self.to_recipe_operation_dict()
        data["operation_id"] = self.operation_id
        data["outcome"] = self.outcome
        data["summary"] = self.summary
        data["recorded_at_utc"] = self.recorded_at_utc
        return data


def _execute_single_operation_isolated(
    df: pd.DataFrame,
    operation_type: str,
    validated_params: Mapping[str, Any],
    protected_columns: Iterable[str] | None,
    designated_target: str | None,
    allow_target_modification: bool,
    operation_id: str,
    input_fingerprint: str | None = None,
) -> tuple[pd.DataFrame, TransformationRecord]:
    """
    Execute an allowlisted transformation on an isolated deep copy of `df` using the
    accepted M01 functions in `src/health_report.py`. Never mutates `df`.
    Translates all M01 statistical/validation failures into `TransformationError` with
    exception chaining (EDA-050).
    """
    try:
        validate_dataset_for_eda(df)
    except (StatisticalValidationError, ValidationError) as exc:
        if isinstance(exc, TransformationError):
            raise
        raise TransformationError(str(exc)) from exc

    if type(allow_target_modification) is not bool:
        raise TransformationError(
            f"Parameter 'allow_target_modification' must be a boolean (got {allow_target_modification!r})."
        )
    if designated_target is not None and not isinstance(designated_target, str):
        raise TransformationError(
            f"Parameter 'designated_target' must be a string or None (got {designated_target!r})."
        )

    user_protected = _normalize_column_list(
        protected_columns, "protected_columns", allow_sets=True
    ) or []
    try:
        effective_protected, _ = resolve_effective_protected_columns(
            df=df,
            user_protected_columns=user_protected,
            designated_target=designated_target,
            allow_target_modification=allow_target_modification,
        )
        in_fp = (
            input_fingerprint
            if input_fingerprint is not None
            else compute_dataframe_fingerprint(df)
        )
    except (StatisticalValidationError, ValidationError) as exc:
        if isinstance(exc, TransformationError):
            raise
        raise TransformationError(str(exc)) from exc

    in_rows, in_cols = int(df.shape[0]), int(df.shape[1])
    working = clone_dataframe_owned(df)
    warnings: list[str] = []

    if designated_target is not None and designated_target in df.columns and allow_target_modification:
        if designated_target not in effective_protected:
            warnings.append(
                f"Explicit override active: designated target '{designated_target}' is unprotected "
                "for this exploratory operation."
            )

    selected_columns: list[str] = []
    affected_columns: list[str] = []
    dtype_only_columns: list[str] = []
    changed_cells = 0
    total_modification_events = 0
    removed_rows = 0
    fitted_params: dict[str, Any] = {}
    protection_scope: ProtectionScope = OPERATION_PROTECTION_SCOPES[operation_type]
    summary = ""

    try:
        if operation_type == "replace_infinite_with_nan":
            selected_columns = [
                str(c)
                for c in working.columns
                if c not in effective_protected
                and is_true_numeric_series(working[c])
                and not is_integer_series(working[c])
            ]
            result_df, replaced = replace_infinite_with_nan(
                working,
                protected_columns=effective_protected,
                designated_target=designated_target,
                allow_target_modification=allow_target_modification,
            )
            affected_columns, measured_changed, dtype_only_columns = _detect_modified_columns_same_shape(
                working, result_df
            )
            changed_cells = int(measured_changed)
            total_modification_events = max(int(replaced), int(measured_changed))
            fitted_params = {"replaced_infinite_values": int(replaced)}
            summary = (
                f"Replaced {replaced} ±inf value(s) with NaN"
                if replaced > 0
                else "No ±inf values replaced (no-op)"
            )

        elif operation_type == "drop_duplicates":
            subset_param = validated_params.get("subset")
            subset = list(subset_param) if subset_param is not None else None
            allow_conflicts = bool(validated_params.get("allow_conflicting_protected_values", False))

            is_full_row = subset is None or set(subset) == set(working.columns)
            selected_columns = list(subset) if subset is not None else [str(c) for c in working.columns]

            if is_full_row:
                if effective_protected:
                    warnings.append(
                        "Row-removal operation (full-row deduplication): protected columns do not "
                        "prevent dropping exact full-row duplicates."
                    )
                result_df, removed = drop_duplicates(working, subset=subset)
                removed_rows = int(removed)
                if removed_rows == 0:
                    result_df = working
                fitted_params = {
                    "deduplication_mode": "full_row",
                    "removed_duplicate_rows": removed_rows,
                }
                summary = (
                    f"Removed {removed_rows} exact duplicate row(s)"
                    if removed_rows > 0
                    else "No exact duplicate rows found (no-op)"
                )
            else:
                assert subset is not None
                subset_set = set(subset)
                protected_to_check = [
                    str(c)
                    for c in working.columns
                    if (c in effective_protected or c == designated_target) and c not in subset_set
                ]
                conflicting_cols, conflicting_groups, conflicting_rows = (
                    _detect_subset_deduplication_conflicts(
                        working,
                        subset=subset,
                        protected_cols_to_check=protected_to_check,
                    )
                )
                if conflicting_cols and not allow_conflicts:
                    raise TransformationError(
                        f"Subset deduplication on {subset} rejected (EDA-054): found "
                        f"{conflicting_groups} duplicate group(s) ({conflicting_rows} row(s) would "
                        f"be discarded) with conflicting values in protected/target column(s): "
                        f"{conflicting_cols}. Provide allow_conflicting_protected_values=True "
                        "only if you explicitly intend to discard conflicting rows."
                    )
                if conflicting_cols and allow_conflicts:
                    warnings.append(
                        f"Explicit override active (allow_conflicting_protected_values=True): "
                        f"subset deduplication on {subset} discarded {conflicting_rows} row(s) "
                        f"across {conflicting_groups} duplicate group(s) with conflicting values "
                        f"in protected/target column(s): {conflicting_cols}."
                    )
                elif protected_to_check:
                    warnings.append(
                        f"Row-removal operation (subset deduplication on {subset}): verified zero "
                        f"conflicting values in protected/target column(s): {protected_to_check}."
                    )
                result_df, removed = drop_duplicates(working, subset=subset)
                removed_rows = int(removed)
                if removed_rows == 0:
                    result_df = working
                fitted_params = {
                    "deduplication_mode": "subset",
                    "removed_duplicate_rows": removed_rows,
                    "conflicting_protected_columns": conflicting_cols,
                    "conflicting_groups": int(conflicting_groups),
                    "conflicting_rows_discarded": int(conflicting_rows),
                }
                summary = (
                    f"Removed {removed_rows} subset-duplicate row(s) on {subset}"
                    if removed_rows > 0
                    else f"No subset-duplicate rows found on {subset} (no-op)"
                )

        elif operation_type == "impute_missing_values":
            strategy = validated_params["numeric_strategy"]
            mixed_policy = validated_params["mixed_type_policy"]
            selected_columns = [str(c) for c in working.columns if c not in effective_protected]
            result_df, imputed = impute_missing_values(
                working,
                numeric_strategy=strategy,
                protected_columns=effective_protected,
                designated_target=designated_target,
                allow_target_modification=allow_target_modification,
                mixed_type_policy=mixed_policy,
            )
            affected_columns, measured_changed, dtype_only_columns = _detect_modified_columns_same_shape(
                working, result_df
            )
            changed_cells = int(measured_changed)
            total_modification_events = max(int(imputed), int(measured_changed))
            fitted_params = _collect_imputation_fitted_params(
                working, result_df, affected_columns, numeric_strategy=strategy
            )
            summary = (
                f"Imputed {imputed} missing cell(s) ({strategy}/mode) on {len(affected_columns)} column(s)"
                if imputed > 0
                else "No eligible missing cells imputed (no-op)"
            )

        elif operation_type == "cap_outliers_iqr":
            mult = validated_params["iqr_multiplier"]
            selected_columns = [
                str(c)
                for c in working.columns
                if c not in effective_protected and is_true_numeric_series(working[c])
            ]
            result_df, capped = cap_outliers_iqr(
                working,
                iqr_multiplier=mult,
                protected_columns=effective_protected,
                designated_target=designated_target,
                allow_target_modification=allow_target_modification,
            )
            affected_columns, measured_changed, dtype_only_columns = _detect_modified_columns_same_shape(
                working, result_df
            )
            changed_cells = int(measured_changed)
            total_modification_events = max(int(capped), int(measured_changed))
            fitted_params = _collect_iqr_fitted_params(working, affected_columns, iqr_multiplier=mult)
            summary = (
                f"Winsorized {capped} IQR outlier(s) (k={mult:g}) on {len(affected_columns)} column(s)"
                if capped > 0
                else "No eligible IQR outliers capped (no-op)"
            )

        elif operation_type == "remove_outliers_zscore":
            thresh = validated_params["threshold"]
            selected_columns = [
                str(c)
                for c in working.columns
                if c not in effective_protected and is_true_numeric_series(working[c])
            ]
            if effective_protected:
                warnings.append(
                    "Row-removal operation: protected columns are excluded from Z-score evaluation, "
                    "but rows flagged on unprotected numeric columns are removed entirely."
                )
            result_df, removed = remove_outliers_zscore(
                working,
                threshold=thresh,
                protected_columns=effective_protected,
                designated_target=designated_target,
                allow_target_modification=allow_target_modification,
            )
            removed_rows = int(removed)
            if removed_rows == 0:
                result_df = working
            fitted_params = {"removed_zscore_rows": removed_rows}
            summary = (
                f"Removed {removed_rows} row(s) with |z| > {thresh:g} on unprotected numeric columns"
                if removed_rows > 0
                else f"No rows exceeded |z| > {thresh:g} (no-op)"
            )

        elif operation_type == "log1p_transform_skewed":
            skew_thresh = validated_params["skew_threshold"]
            selected_columns = [
                str(c)
                for c in working.columns
                if c not in effective_protected and is_true_numeric_series(working[c])
            ]
            result_df, transformed_cols = log1p_transform_skewed(
                working,
                skew_threshold=skew_thresh,
                protected_columns=effective_protected,
                designated_target=designated_target,
                allow_target_modification=allow_target_modification,
            )
            _, measured_changed, dtype_only_columns = _detect_modified_columns_same_shape(
                working, result_df
            )
            affected_columns = list(transformed_cols)
            changed_cells = int(measured_changed)
            total_modification_events = int(measured_changed)
            fitted_params = _collect_log1p_fitted_params(
                working, transformed_cols, skew_threshold=skew_thresh
            )
            summary = (
                f"Applied log1p transform to {len(transformed_cols)} eligible column(s): {', '.join(transformed_cols)}"
                if transformed_cols
                else f"No unprotected columns eligible for log1p (skew >= {skew_thresh:g}, min >= 0) (no-op)"
            )

        elif operation_type == "apply_recommended_fixes":
            # Atomic, documented deterministic constituent sequence matching health_report.apply_all_recommended_fixes:
            # 1. drop_duplicates -> 2. replace_infinite_with_nan -> 3. impute_missing_values -> (optional 4. cap_outliers_iqr)
            cap_opt = validated_params["cap_outliers"]
            mixed_policy = validated_params["mixed_type_policy"]
            selected_columns = [str(c) for c in working.columns if c not in effective_protected]

            constituent_sequence: list[tuple[str, dict[str, Any]]] = [
                ("drop_duplicates", {"subset": None, "allow_conflicting_protected_values": False}),
                ("replace_infinite_with_nan", {}),
                (
                    "impute_missing_values",
                    {"numeric_strategy": "median", "mixed_type_policy": mixed_policy},
                ),
            ]
            if cap_opt:
                constituent_sequence.append(("cap_outliers_iqr", {"iqr_multiplier": 1.5}))

            staged_df = working
            staged_fp = in_fp
            post_row_removal_baseline_df: pd.DataFrame | None = None
            constituent_summaries: list[dict[str, Any]] = []
            sum_modification_events = 0
            total_removed_rows = 0

            for sub_idx, (sub_op, sub_params) in enumerate(constituent_sequence, start=1):
                staged_df, sub_rec = _execute_single_operation_isolated(
                    df=staged_df,
                    operation_type=sub_op,
                    validated_params=sub_params,
                    protected_columns=effective_protected,
                    designated_target=designated_target,
                    allow_target_modification=allow_target_modification,
                    operation_id=f"{operation_id}.step{sub_idx}",
                    input_fingerprint=staged_fp,
                )
                if sub_idx == 1:
                    # Step 1 is the sole row-removal step; comparing post-step-1 retained rows
                    # against the final output yields exact distinct retained cells changed (EDA-055).
                    post_row_removal_baseline_df = clone_dataframe_owned(staged_df)
                staged_fp = sub_rec.output_fingerprint
                sum_modification_events += sub_rec.total_modification_events
                total_removed_rows += sub_rec.removed_rows

                # Propagate non-noop constituent warnings into parent record (EDA-055)
                for w in sub_rec.warnings:
                    if w.startswith("No-op:"):
                        continue
                    if w not in warnings:
                        warnings.append(w)

                constituent_summaries.append({
                    "operation_type": sub_op,
                    "parameters": unfreeze_value(sub_rec.parameters),
                    "outcome": sub_rec.outcome,
                    "input_fingerprint": sub_rec.input_fingerprint,
                    "output_fingerprint": sub_rec.output_fingerprint,
                    "removed_rows": sub_rec.removed_rows,
                    "changed_cells": sub_rec.changed_cells,
                    "total_modification_events": sub_rec.total_modification_events,
                    "dtype_only_changed_columns": list(sub_rec.dtype_only_changed_columns),
                    "affected_columns": list(sub_rec.affected_columns),
                    "warnings": list(sub_rec.warnings),
                    "fitted_parameters": unfreeze_value(sub_rec.fitted_parameters),
                })

            result_df = staged_df
            assert post_row_removal_baseline_df is not None
            affected_columns, distinct_changed, dtype_only_columns = _detect_modified_columns_same_shape(
                post_row_removal_baseline_df, result_df
            )
            changed_cells = int(distinct_changed)
            total_modification_events = int(sum_modification_events)
            removed_rows = int(total_removed_rows)
            cell_comparison_scope = (
                "retained_rows_post_row_removal" if removed_rows > 0 else "full_input_vs_output"
            )
            fitted_params = {
                "sequence": [step[0] for step in constituent_sequence],
                "cell_comparison_scope": cell_comparison_scope,
                "distinct_changed_cells": changed_cells,
                "total_modification_events": total_modification_events,
                "dtype_only_changed_columns": list(dtype_only_columns),
                "constituent_steps": constituent_summaries,
            }
            parts = [
                f"{changed_cells} distinct retained cell(s) changed ({total_modification_events} modification event(s))",
                f"removed {constituent_summaries[0]['removed_rows']} duplicate row(s)",
                f"replaced {constituent_summaries[1]['changed_cells']} ±inf value(s)",
                f"imputed {constituent_summaries[2]['changed_cells']} missing cell(s)",
            ]
            if cap_opt:
                parts.append(f"capped {constituent_summaries[3]['changed_cells']} IQR outlier(s)")
            summary = "Recommended fixes: " + ", ".join(parts)

        else:
            raise TransformationError(f"Unsupported operation: {operation_type!r}.")

        # Validate output before returning/committing
        validate_dataset_for_eda(result_df)
        out_fp = compute_dataframe_fingerprint(result_df)
    except (StatisticalValidationError, ValidationError) as exc:
        if isinstance(exc, TransformationError):
            raise
        raise TransformationError(str(exc)) from exc

    out_rows, out_cols = int(result_df.shape[0]), int(result_df.shape[1])

    is_no_op = out_fp == in_fp
    outcome: OperationOutcome = "no_op" if is_no_op else "applied"
    if is_no_op:
        changed_cells = 0
        total_modification_events = 0
        removed_rows = 0
        affected_columns = []
        dtype_only_columns = []
        warnings.append(
            f"No-op: '{operation_type}' produced an identical dataset (fingerprint {in_fp[:12]}); "
            "no history step or undo snapshot was recorded."
        )
        if not summary.endswith("(no-op)"):
            summary = f"{summary} (no-op)"

    record = TransformationRecord(
        operation_id=operation_id,
        operation_schema_version=OPERATION_SCHEMA_VERSION,
        operation_type=operation_type,
        parameters=unfreeze_value(validated_params),
        selected_columns=tuple(selected_columns),
        affected_columns=tuple(affected_columns),
        effective_protected_columns=tuple(effective_protected),
        designated_target=designated_target if designated_target in df.columns else None,
        allow_target_modification=bool(allow_target_modification),
        protection_scope=protection_scope,
        input_fingerprint=in_fp,
        output_fingerprint=out_fp,
        input_rows=in_rows,
        output_rows=out_rows,
        input_cols=in_cols,
        output_cols=out_cols,
        changed_cells=int(changed_cells),
        total_modification_events=int(total_modification_events),
        removed_rows=int(removed_rows),
        dtype_only_changed_columns=tuple(dtype_only_columns),
        warnings=tuple(warnings),
        outcome=outcome,
        fitted_parameters=fitted_params,
        summary=summary,
    )
    return result_df, record


class TransformationSession:
    """
    Stateful, Streamlit-independent controller for immutable original dataset preservation,
    transactional exploratory transformations, active-branch provenance, and bounded undo/redo
    (EDA-022, EDA-023, EDA-024, EDA-050, EDA-051, EDA-054, EDA-055).

    Memory Budget Accounting Policy:
    - `_original_df` (state 0) and `_current_df` (state `cursor`) are ALWAYS retained and
      are excluded from the cached snapshot eviction pool.
    - Cached intermediate undo/redo snapshots (`_snapshots`) are bounded by BOTH:
      1. `max_undo_snapshots` (default 20), AND
      2. `snapshot_memory_budget_bytes` (default 128 MiB approximate pandas `memory_usage(deep=True)`).
    - When either limit is exceeded, cached snapshots farthest from `cursor` (oldest first on ties)
      are evicted from `_snapshots`, while `_records` preserves the complete transformation recipe.
    - Undo/redo transparently reconstructs any evicted intermediate state by replaying from the
      nearest retained prior snapshot (or `_original_df`) and verifying its SHA-256 fingerprint.
    """

    def __init__(
        self,
        original_df: pd.DataFrame,
        identity: DatasetIdentity | None = None,
        max_undo_snapshots: int = DEFAULT_MAX_UNDO_SNAPSHOTS,
        snapshot_memory_budget_bytes: int = DEFAULT_SNAPSHOT_MEMORY_BUDGET_BYTES,
    ) -> None:
        try:
            validate_dataset_for_eda(original_df)
            validate_positive_int(max_undo_snapshots, "max_undo_snapshots", minimum=0)
            validate_positive_int(
                snapshot_memory_budget_bytes, "snapshot_memory_budget_bytes", minimum=0
            )
            self._original_df: pd.DataFrame = clone_dataframe_owned(original_df)
            computed_fp = compute_dataframe_fingerprint(self._original_df)
        except (StatisticalValidationError, ValidationError) as exc:
            if isinstance(exc, TransformationError):
                raise
            raise TransformationError(str(exc)) from exc

        if identity is None:
            self._identity = build_in_memory_identity(self._original_df)
        else:
            if not isinstance(identity, DatasetIdentity):
                raise TransformationError("identity must be a DatasetIdentity instance or None.")
            if identity.parsed_fingerprint != computed_fp:
                raise TransformationError(
                    "Provided DatasetIdentity parsed_fingerprint does not match original_df."
                )
            self._identity = identity

        self._current_df: pd.DataFrame = clone_dataframe_owned(self._original_df)
        self._current_fingerprint: str = computed_fp
        self._records: list[TransformationRecord] = []
        self._cursor: int = 0
        self._snapshots: dict[int, pd.DataFrame] = {}
        self._snapshot_bytes: dict[int, int] = {}
        self._max_undo_snapshots: int = int(max_undo_snapshots)
        self._snapshot_memory_budget_bytes: int = int(snapshot_memory_budget_bytes)
        self._evicted_snapshot_count: int = 0
        self._op_counter: int = 0

    @property
    def identity(self) -> DatasetIdentity:
        return self._identity

    @property
    def original_fingerprint(self) -> str:
        return self._identity.parsed_fingerprint

    @property
    def current_fingerprint(self) -> str:
        return self._current_fingerprint

    @property
    def original_df(self) -> pd.DataFrame:
        """Return an ownership-safe deep clone so callers cannot mutate the immutable original dataset."""
        return clone_dataframe_owned(self._original_df)

    @property
    def current_df(self) -> pd.DataFrame:
        """Return an ownership-safe deep clone of the current working dataset."""
        return clone_dataframe_owned(self._current_df)

    def get_original_df_copy(self) -> pd.DataFrame:
        return clone_dataframe_owned(self._original_df)

    def get_current_df_copy(self) -> pd.DataFrame:
        return clone_dataframe_owned(self._current_df)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def active_records(self) -> tuple[TransformationRecord, ...]:
        """Currently active recursively immutable transformation chain from original state to cursor."""
        return tuple(self._records[: self._cursor])

    @property
    def redo_records(self) -> tuple[TransformationRecord, ...]:
        """Recursively immutable operations currently available for redo."""
        return tuple(self._records[self._cursor :])

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return self._cursor < len(self._records)

    @property
    def max_undo_snapshots(self) -> int:
        return self._max_undo_snapshots

    @property
    def snapshot_memory_budget_bytes(self) -> int:
        return self._snapshot_memory_budget_bytes

    @property
    def retained_snapshot_count(self) -> int:
        return len(self._snapshots)

    @property
    def retained_snapshot_bytes(self) -> int:
        return sum(self._snapshot_bytes.values())

    @property
    def evicted_snapshot_count(self) -> int:
        return self._evicted_snapshot_count

    def _cache_snapshot(self, state_pos: int, df: pd.DataFrame) -> None:
        """Cache a recoverable intermediate snapshot at `state_pos` and enforce bounds."""
        if state_pos <= 0:
            return
        if self._max_undo_snapshots == 0 or self._snapshot_memory_budget_bytes == 0:
            self._evicted_snapshot_count += 1
            return

        snap_copy = clone_dataframe_owned(df)
        est_bytes = _estimate_dataframe_bytes(snap_copy)

        if est_bytes > self._snapshot_memory_budget_bytes:
            self._evicted_snapshot_count += 1
            self._enforce_snapshot_bounds()
            return

        self._snapshots[state_pos] = snap_copy
        self._snapshot_bytes[state_pos] = est_bytes
        self._enforce_snapshot_bounds()

    def _enforce_snapshot_bounds(self) -> None:
        """Evict cached snapshots farthest from `cursor` (oldest first on tie) until within bounds."""
        while self._snapshots and (
            len(self._snapshots) > self._max_undo_snapshots
            or sum(self._snapshot_bytes.values()) > self._snapshot_memory_budget_bytes
        ):
            victim_pos = max(
                self._snapshots.keys(),
                key=lambda pos: (abs(pos - self._cursor), -pos),
            )
            del self._snapshots[victim_pos]
            del self._snapshot_bytes[victim_pos]
            self._evicted_snapshot_count += 1

    def _materialize_state(self, target_pos: int) -> pd.DataFrame:
        """
        Restore the exact DataFrame at `target_pos` (`0 <= target_pos <= len(_records)`).
        Uses cached snapshots when available, or transparently replays from the nearest
        retained earlier snapshot (or `_original_df`) and verifies the SHA-256 fingerprint.
        """
        if target_pos < 0 or target_pos > len(self._records):
            raise TransformationError(f"Invalid history state position {target_pos}.")
        if target_pos == 0:
            return clone_dataframe_owned(self._original_df)
        if target_pos in self._snapshots:
            return clone_dataframe_owned(self._snapshots[target_pos])

        prior_positions = [p for p in self._snapshots.keys() if 0 < p < target_pos]
        if prior_positions:
            start_pos = max(prior_positions)
            working = clone_dataframe_owned(self._snapshots[start_pos])
            working_fp = self._records[start_pos - 1].output_fingerprint
        else:
            start_pos = 0
            working = clone_dataframe_owned(self._original_df)
            working_fp = self.original_fingerprint

        for step_idx in range(start_pos, target_pos):
            rec = self._records[step_idx]
            working, replayed = _execute_single_operation_isolated(
                df=working,
                operation_type=rec.operation_type,
                validated_params=unfreeze_value(rec.parameters),
                protected_columns=rec.effective_protected_columns,
                designated_target=rec.designated_target,
                allow_target_modification=rec.allow_target_modification,
                operation_id=rec.operation_id,
                input_fingerprint=working_fp,
            )
            if replayed.output_fingerprint != rec.output_fingerprint:
                raise TransformationError(
                    f"Deterministic state reconstruction mismatch at step {step_idx + 1} "
                    f"('{rec.operation_type}'): expected {rec.output_fingerprint[:12]}, "
                    f"got {replayed.output_fingerprint[:12]}."
                )
            working_fp = replayed.output_fingerprint

        return working

    def apply_operation(
        self,
        operation_type: str,
        parameters: Mapping[str, Any] | None = None,
        protected_columns: Iterable[str] | None = None,
        designated_target: str | None = None,
        allow_target_modification: bool = False,
    ) -> TransformationRecord:
        """
        Validate and execute an allowlisted transformation atomically on an isolated copy.

        - On failure: raises `TransformationError`; original dataset, working dataset,
          active history, cursor, snapshots, and redo branch remain 100% unchanged.
        - On no-op: returns `TransformationRecord(outcome="no_op")` without mutating state,
          creating an undo snapshot, or invalidating redo history.
        - On success: invalidates abandoned redo branch (if any), caches previous state
          within bounds, commits the new working dataset and record, and advances cursor.
        """
        validated_params = validate_operation_parameters(
            operation_type=operation_type,
            parameters=parameters,
            df_columns=self._current_df.columns,
        )
        next_op_id = f"op_{self._op_counter + 1:04d}"

        result_df, record = _execute_single_operation_isolated(
            df=self._current_df,
            operation_type=operation_type,
            validated_params=validated_params,
            protected_columns=protected_columns,
            designated_target=designated_target,
            allow_target_modification=allow_target_modification,
            operation_id=next_op_id,
            input_fingerprint=self._current_fingerprint,
        )

        if record.outcome == "no_op":
            return record

        previous_pos = self._cursor
        previous_df = self._current_df

        if self._cursor < len(self._records):
            del self._records[self._cursor :]
            for pos in [p for p in list(self._snapshots.keys()) if p > self._cursor]:
                del self._snapshots[pos]
                del self._snapshot_bytes[pos]

        self._op_counter += 1
        self._records.append(record)
        self._cursor += 1
        self._current_df = clone_dataframe_owned(result_df)
        self._current_fingerprint = record.output_fingerprint

        if previous_pos > 0:
            self._cache_snapshot(previous_pos, previous_df)

        if self._cursor in self._snapshots:
            del self._snapshots[self._cursor]
            del self._snapshot_bytes[self._cursor]

        self._enforce_snapshot_bounds()
        return record

    def undo(self) -> TransformationRecord | None:
        """
        Step backward one operation, restoring the exact previous accepted dataset state.
        Returns the undone immutable `TransformationRecord`, or `None` if already at original state.
        """
        if not self.can_undo:
            return None

        target_pos = self._cursor - 1
        restored_df = self._materialize_state(target_pos)
        undone_record = self._records[target_pos]

        old_pos = self._cursor
        old_df = self._current_df

        self._cursor = target_pos
        self._current_df = restored_df
        self._current_fingerprint = (
            self.original_fingerprint
            if target_pos == 0
            else self._records[target_pos - 1].output_fingerprint
        )

        if target_pos in self._snapshots:
            del self._snapshots[target_pos]
            del self._snapshot_bytes[target_pos]

        self._cache_snapshot(old_pos, old_df)
        return undone_record

    def redo(self) -> TransformationRecord | None:
        """
        Step forward one operation along the redo branch, restoring the exact subsequent state.
        Returns the redone immutable `TransformationRecord`, or `None` if no redo step exists.
        """
        if not self.can_redo:
            return None

        target_pos = self._cursor + 1
        redone_record = self._records[self._cursor]

        if target_pos in self._snapshots:
            restored_df = clone_dataframe_owned(self._snapshots[target_pos])
        else:
            restored_df, replayed = _execute_single_operation_isolated(
                df=self._current_df,
                operation_type=redone_record.operation_type,
                validated_params=unfreeze_value(redone_record.parameters),
                protected_columns=redone_record.effective_protected_columns,
                designated_target=redone_record.designated_target,
                allow_target_modification=redone_record.allow_target_modification,
                operation_id=redone_record.operation_id,
                input_fingerprint=self._current_fingerprint,
            )
            if replayed.output_fingerprint != redone_record.output_fingerprint:
                raise TransformationError(
                    f"Redo fingerprint verification failed at step {target_pos} "
                    f"('{redone_record.operation_type}')."
                )

        old_pos = self._cursor
        old_df = self._current_df

        self._cursor = target_pos
        self._current_df = restored_df
        self._current_fingerprint = redone_record.output_fingerprint

        if target_pos in self._snapshots:
            del self._snapshots[target_pos]
            del self._snapshot_bytes[target_pos]

        if old_pos > 0:
            self._cache_snapshot(old_pos, old_df)

        self._enforce_snapshot_bounds()
        return redone_record

    def reset_original(self) -> None:
        """Restore the immutable original dataset and clear active/redo transformation history."""
        self._current_df = clone_dataframe_owned(self._original_df)
        self._current_fingerprint = self.original_fingerprint
        self._records.clear()
        self._snapshots.clear()
        self._snapshot_bytes.clear()
        self._cursor = 0

    def adopt_verified_session(self, staged: TransformationSession) -> None:
        """
        Atomically commit a verified replayed `TransformationSession` into this session
        only after confirming identical original dataset identity.
        """
        if staged.original_fingerprint != self.original_fingerprint:
            raise TransformationError(
                "Cannot adopt replayed session with a different original dataset fingerprint."
            )
        self._current_df = clone_dataframe_owned(staged._current_df)
        self._current_fingerprint = staged._current_fingerprint
        self._records = list(staged._records)
        self._cursor = staged._cursor
        self._snapshots = {k: clone_dataframe_owned(v) for k, v in staged._snapshots.items()}
        self._snapshot_bytes = dict(staged._snapshot_bytes)
        self._evicted_snapshot_count = staged._evicted_snapshot_count
        self._op_counter = staged._op_counter

    def get_history_status(self) -> dict[str, Any]:
        """Return structured status metadata for UI inspection and testing."""
        return {
            "cursor": self._cursor,
            "active_step_count": self._cursor,
            "redo_step_count": len(self._records) - self._cursor,
            "total_timeline_steps": len(self._records),
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "retained_snapshot_count": self.retained_snapshot_count,
            "max_undo_snapshots": self._max_undo_snapshots,
            "retained_snapshot_bytes": self.retained_snapshot_bytes,
            "snapshot_memory_budget_bytes": self._snapshot_memory_budget_bytes,
            "evicted_snapshot_count": self._evicted_snapshot_count,
            "original_fingerprint": self.original_fingerprint,
            "current_fingerprint": self.current_fingerprint,
        }


@dataclass(frozen=True)
class MLEvaluationConfig:
    """
    Normalized, immutable evaluation configuration bound to cached Baseline ML Sandbox
    results so stale results are reliably detected whenever target, features, task,
    estimator, split configuration, seed, or effective hyperparameters change (EDA-056).
    """

    dataset_fingerprint: str
    target_col: str
    feature_cols: tuple[str, ...]
    model_name: str
    task_type: str
    test_size: float
    n_estimators: int | None
    max_depth: int | None
    max_categories: int
    winsorize_iqr_in_fold: bool
    duplicate_policy: str
    max_split_deviation: float
    random_state: int

    def to_normalized_dict(self) -> dict[str, Any]:
        return {
            "dataset_fingerprint": self.dataset_fingerprint,
            "target_col": self.target_col,
            "feature_cols": list(self.feature_cols),
            "model_name": self.model_name,
            "task_type": self.task_type,
            "test_size": self.test_size,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "max_categories": self.max_categories,
            "winsorize_iqr_in_fold": self.winsorize_iqr_in_fold,
            "duplicate_policy": self.duplicate_policy,
            "max_split_deviation": self.max_split_deviation,
            "random_state": self.random_state,
        }

    @property
    def config_fingerprint(self) -> str:
        payload = json.dumps(
            self.to_normalized_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def describe_differences(self, current: MLEvaluationConfig) -> tuple[str, ...]:
        diffs: list[str] = []
        fields = (
            ("dataset_fingerprint", "Dataset"),
            ("target_col", "Target"),
            ("feature_cols", "Features"),
            ("task_type", "Task"),
            ("model_name", "Model"),
            ("test_size", "Test Split"),
            ("n_estimators", "RF Trees"),
            ("max_depth", "RF Max Depth"),
            ("max_categories", "Max Categories"),
            ("winsorize_iqr_in_fold", "In-Fold IQR Capping"),
            ("duplicate_policy", "Duplicate Policy"),
            ("max_split_deviation", "Max Split Deviation"),
            ("random_state", "Random Seed"),
        )
        for attr, label in fields:
            old_val = getattr(self, attr)
            new_val = getattr(current, attr)
            if old_val != new_val:
                if attr == "dataset_fingerprint":
                    diffs.append(f"{label}: {str(old_val)[:12]} -> {str(new_val)[:12]}")
                elif attr == "feature_cols":
                    diffs.append(f"{label}: {list(old_val)} -> {list(new_val)}")
                else:
                    diffs.append(f"{label}: {old_val!r} -> {new_val!r}")
        return tuple(diffs)

    def format_summary(self) -> str:
        rf_part = (
            f", trees={self.n_estimators}, max_depth={self.max_depth}"
            if self.n_estimators is not None
            else ""
        )
        return (
            f"Target='{self.target_col}', Task={self.task_type}, Model='{self.model_name}', "
            f"Features={len(self.feature_cols)} ({', '.join(self.feature_cols)}), "
            f"test_size={self.test_size:.2f}, duplicate_policy='{self.duplicate_policy}', "
            f"max_split_deviation={self.max_split_deviation:.2f}, "
            f"max_categories={self.max_categories}, winsorize_in_fold={self.winsorize_iqr_in_fold}"
            f"{rf_part}, seed={self.random_state}"
        )


def build_ml_evaluation_config(
    dataset_fingerprint: str,
    target_col: str,
    feature_cols: Iterable[str],
    model_name: str,
    task_type: str,
    test_size: float,
    n_estimators: int,
    max_depth: int,
    max_categories: int,
    winsorize_iqr_in_fold: bool,
    duplicate_policy: str,
    max_split_deviation: float,
    random_state: int,
) -> MLEvaluationConfig:
    """Construct a normalized, immutable `MLEvaluationConfig` for cached result attribution (EDA-056)."""
    is_rf = "Random Forest" in str(model_name)
    return MLEvaluationConfig(
        dataset_fingerprint=str(dataset_fingerprint),
        target_col=str(target_col),
        feature_cols=tuple(str(c) for c in feature_cols),
        model_name=str(model_name),
        task_type=str(task_type),
        test_size=round(float(test_size), 10),
        n_estimators=int(n_estimators) if is_rf else None,
        max_depth=int(max_depth) if is_rf else None,
        max_categories=int(max_categories),
        winsorize_iqr_in_fold=bool(winsorize_iqr_in_fold),
        duplicate_policy=str(duplicate_policy),
        max_split_deviation=round(float(max_split_deviation), 10),
        random_state=int(random_state),
    )


def cache_ml_result(
    state: Any,
    config: MLEvaluationConfig,
    result: dict[str, Any],
) -> None:
    """Store an ML evaluation result together with its normalized immutable `MLEvaluationConfig`."""
    state["last_ml_result"] = {
        "dataset_fingerprint": config.dataset_fingerprint,
        "config": config,
        "config_fingerprint": config.config_fingerprint,
        "result": result,
    }


def resolve_cached_ml_result(
    state: Any,
    dataset_fingerprint: str,
    current_config: MLEvaluationConfig,
) -> dict[str, Any]:
    """
    Classify cached ML result state against the current original dataset fingerprint and
    evaluation configuration (EDA-056):
    - `"missing"`: no cached ML result exists
    - `"invalidated"`: cached result belongs to a different original dataset (must not be displayed)
    - `"fresh"`: exact match on original dataset fingerprint and all evaluation parameters
    - `"stale"`: same original dataset fingerprint, but evaluation controls changed; returns the
      original `cached_config` and human-readable `differences` so the UI discloses staleness.
    """
    cached = state.get("last_ml_result")
    if not isinstance(cached, Mapping):
        return {"status": "missing", "result": None, "cached_config": None, "differences": ()}

    cached_config = cached.get("config")
    cached_fp = (
        cached_config.dataset_fingerprint
        if isinstance(cached_config, MLEvaluationConfig)
        else cached.get("dataset_fingerprint")
    )
    if cached_fp != dataset_fingerprint or not isinstance(cached_config, MLEvaluationConfig):
        return {
            "status": "invalidated",
            "result": None,
            "cached_config": None,
            "differences": ("Dataset changed",),
        }

    if cached_config == current_config:
        return {
            "status": "fresh",
            "result": cached.get("result"),
            "cached_config": cached_config,
            "differences": (),
        }

    return {
        "status": "stale",
        "result": cached.get("result"),
        "cached_config": cached_config,
        "differences": cached_config.describe_differences(current_config),
    }


def sync_session_views(state: Any, session: TransformationSession) -> None:
    """
    Synchronize convenience view keys (`df_original`, `df_current`, `dataset_identity`,
    `dataset_name`, `cleaning_log`) in a session mapping from the authoritative `TransformationSession`.
    Preserves valid `last_ml_result` when only exploratory transformations change because
    validated ML always evaluates on immutable `df_original` (EDA-001 / EDA-056).
    """
    state["tx_session"] = session
    state["dataset_identity"] = session.identity
    state["dataset_name"] = session.identity.display_name
    state["df_original"] = session.get_original_df_copy()
    state["df_current"] = session.get_current_df_copy()
    state["cleaning_log"] = [rec.summary for rec in session.active_records]


def apply_dataset_to_state(
    state: Any,
    df: pd.DataFrame,
    identity: DatasetIdentity,
    default_protected_columns: Iterable[str] | None = None,
    max_undo_snapshots: int = DEFAULT_MAX_UNDO_SNAPSHOTS,
    snapshot_memory_budget_bytes: int = DEFAULT_SNAPSHOT_MEMORY_BUDGET_BYTES,
) -> bool:
    """
    Install a dataset into `state` ONLY if its content-based `identity.session_key`
    differs from the currently loaded dataset (EDA-022).

    - Identical dataset re-upload/rerun: preserves existing transformation history,
      undo/redo stack, and valid ML results; returns `False`.
    - Different dataset (including identical filename & size with different bytes):
      creates a fresh `TransformationSession`, invalidates incompatible transformation
      history and cached `last_ml_result`, resets protection defaults, and returns `True`.
    """
    existing_session = state.get("tx_session")
    if (
        isinstance(existing_session, TransformationSession)
        and existing_session.identity.session_key == identity.session_key
    ):
        return False

    session = TransformationSession(
        original_df=df,
        identity=identity,
        max_undo_snapshots=max_undo_snapshots,
        snapshot_memory_budget_bytes=snapshot_memory_budget_bytes,
    )
    sync_session_views(state, session)

    default_target = df.columns[-1] if len(df.columns) > 0 else None
    state["ml_target_col"] = default_target
    state["allow_target_modification"] = False

    protected = list(default_protected_columns or [])
    if default_target is not None and default_target not in protected:
        protected.append(default_target)
    state["protected_columns"] = [c for c in protected if c in df.columns]

    # Invalidate incompatible cached ML results and transient notices on dataset switch (EDA-056)
    state["last_ml_result"] = None
    state["last_op_notice"] = None
    return True
