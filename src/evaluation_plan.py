"""
Immutable Duplicate-Aware Evaluation Plan & Cross-Validation Partitioner (EDA-M04-R2 / v0.5.2-dev)
===============================================================================================
Pure Pandas + NumPy + SciPy partition planner (zero scikit-learn, Plotly, or Streamlit).

Design guarantees:
- Operates strictly on the immutable original dataset; never mutates inputs.
- Separates 0-based row-position identity from DataFrame `.index` labels (duplicate-index safe).
- Reuses accepted M01 `validate_ml_inputs()`, `compute_row_keys()`, `canonical_cell_key()`,
  and M02 `compute_dataframe_fingerprint()`.
- Enforces atomic duplicate-predictor grouping across BOTH development/holdout and every
  cross-validation train/validation boundary (zero predictor-group overlap).
- Preserves conflicting-target observations inside the same predictor group under
  `duplicate_policy="group"`, and rejects conflicting targets under `duplicate_policy="deduplicate"`.
- Never silently reduces requested `n_splits` (K); raises actionable `ValidationError` with
  recommended feasible K when group or class constraints cannot satisfy requested K.
- Explicitly discloses that identical-predictor grouping does not guarantee temporal or
  subject-level independence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from src.dataset_identity import (
    FINGERPRINT_SCHEMA_VERSION,
    compute_dataframe_fingerprint,
    validate_dataframe_fingerprint_types,
)
from src.stats_core import (
    canonical_cell_key,
    compute_row_keys,
    validate_positive_finite_float,
    validate_positive_int,
)
from src.validation import (
    ValidationError,
    detect_identifier_columns,
    validate_dataset_for_eda,
    validate_ml_inputs,
)

EVALUATION_PROTOCOL_VERSION = 1
from src.version import APP_VERSION  # EDA-M05: single version source (was literal "0.5.2-dev")
MIN_CV_FOLDS = 2
MAX_CV_FOLDS = 10
DEFAULT_CV_FOLDS = 5

TaskType = Literal["regression", "classification"]
DuplicatePolicy = Literal["group", "deduplicate"]

_PROTOCOL_LIMITATIONS = (
    "Identical-predictor grouping prevents exact feature-vector leakage across splits, "
    "but does not establish independence for time-series, longitudinal, or repeated-subject datasets.",
    "Fold standard deviation summarizes dispersion across finite folds and is not a formal confidence interval.",
    "Cross-validation metrics guide model comparison; final holdout evaluation must be reserved and not repeatedly consulted during selection.",
)


@dataclass(frozen=True)
class EvaluationPlanConfig:
    """Validated, immutable configuration for reserved-holdout + grouped CV evaluation planning."""

    target_col: str
    feature_cols: tuple[str, ...]
    task_type: TaskType
    n_splits: int = DEFAULT_CV_FOLDS
    holdout_size: float = 0.20
    duplicate_policy: DuplicatePolicy = "group"
    max_split_deviation: float = 0.10
    random_state: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.target_col, str) or not self.target_col:
            raise ValidationError("target_col must be a non-empty string.")
        if isinstance(self.feature_cols, (str, bytes, dict)) or not isinstance(
            self.feature_cols, (list, tuple)
        ):
            raise ValidationError("feature_cols must be a sequence of column names.")
        norm_feats = tuple(self.feature_cols)
        if not norm_feats:
            raise ValidationError("Select at least one feature column.")
        if len(set(norm_feats)) != len(norm_feats):
            raise ValidationError("Duplicate feature columns are not permitted.")
        if self.target_col in norm_feats:
            raise ValidationError("target_col cannot also be included in feature_cols.")
        if self.task_type not in ("regression", "classification"):
            raise ValidationError(f"Unsupported task_type '{self.task_type}'.")
        n_sp = validate_positive_int(self.n_splits, "n_splits", minimum=MIN_CV_FOLDS)
        if n_sp > MAX_CV_FOLDS:
            raise ValidationError(
                f"n_splits must be between {MIN_CV_FOLDS} and {MAX_CV_FOLDS}, got {n_sp}."
            )
        h_size = validate_positive_finite_float(self.holdout_size, "holdout_size")
        if h_size < 0.10 or h_size > 0.40:
            raise ValidationError(
                f"holdout_size must be between 0.10 and 0.40, got {h_size}."
            )
        if self.duplicate_policy not in ("group", "deduplicate"):
            raise ValidationError(
                f"Unsupported duplicate_policy '{self.duplicate_policy}'. Use 'group' or 'deduplicate'."
            )
        max_dev = validate_positive_finite_float(self.max_split_deviation, "max_split_deviation")
        if max_dev > 0.50:
            raise ValidationError(f"max_split_deviation must be <= 0.50, got {max_dev}.")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int) or self.random_state < 0:
            raise ValidationError(f"random_state must be a non-negative integer, got {self.random_state!r}.")

        object.__setattr__(self, "feature_cols", norm_feats)
        object.__setattr__(self, "n_splits", n_sp)
        object.__setattr__(self, "holdout_size", h_size)
        object.__setattr__(self, "max_split_deviation", max_dev)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_col": self.target_col,
            "feature_cols": list(self.feature_cols),
            "task_type": self.task_type,
            "n_splits": self.n_splits,
            "holdout_size": self.holdout_size,
            "duplicate_policy": self.duplicate_policy,
            "max_split_deviation": self.max_split_deviation,
            "random_state": self.random_state,
        }

    def config_fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FoldSpec:
    """Immutable specification of a single development cross-validation fold."""

    fold_index: int  # 1-based (1..K)
    train_positions: tuple[int, ...]  # 0-based positions into validated cohort
    val_positions: tuple[int, ...]
    train_size: int
    val_size: int
    train_group_count: int
    val_group_count: int
    train_class_counts: tuple[tuple[str, int], ...] | None
    val_class_counts: tuple[tuple[str, int], ...] | None


@dataclass(frozen=True)
class EvaluationPlan:
    """Immutable, verifiable evaluation plan binding dataset, cohort, reserved holdout, and K folds."""

    protocol_version: int
    app_version: str
    fingerprint_schema_version: int
    original_dataset_fingerprint: str
    cohort_fingerprint: str
    config: EvaluationPlanConfig
    config_fingerprint: str
    plan_fingerprint: str
    holdout_membership_fingerprint: str

    original_row_count: int
    dropped_target_rows: int
    deduplicated_rows: int
    cohort_row_count: int
    cohort_original_positions: tuple[int, ...]  # 0-based positional indices into original_df

    requested_holdout_size: float
    achieved_holdout_size: float
    holdout_size_deviation: float

    dev_positions: tuple[int, ...]  # 0-based positions into validated cohort
    holdout_positions: tuple[int, ...]
    folds: tuple[FoldSpec, ...]

    group_ids: tuple[int, ...]  # per-cohort-row atomic predictor group ID
    unique_group_count: int
    conflicting_target_group_count: int

    global_class_labels: tuple[str, ...] | None
    cohort_class_counts: tuple[tuple[str, int], ...] | None
    dev_class_counts: tuple[tuple[str, int], ...] | None
    holdout_class_counts: tuple[tuple[str, int], ...] | None

    dev_holdout_predictor_overlap: int
    max_fold_predictor_overlap: int
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]

    def summary_dict(self) -> dict[str, Any]:
        """Privacy-safe summary without raw row-level membership lists."""
        return {
            "protocol_version": self.protocol_version,
            "app_version": self.app_version,
            "fingerprint_schema_version": self.fingerprint_schema_version,
            "original_dataset_fingerprint": self.original_dataset_fingerprint,
            "cohort_fingerprint": self.cohort_fingerprint,
            "config_fingerprint": self.config_fingerprint,
            "plan_fingerprint": self.plan_fingerprint,
            "holdout_membership_fingerprint": self.holdout_membership_fingerprint,
            "config": self.config.to_dict(),
            "original_row_count": self.original_row_count,
            "dropped_target_rows": self.dropped_target_rows,
            "deduplicated_rows": self.deduplicated_rows,
            "cohort_row_count": self.cohort_row_count,
            "dev_row_count": len(self.dev_positions),
            "holdout_row_count": len(self.holdout_positions),
            "requested_holdout_size": self.requested_holdout_size,
            "achieved_holdout_size": self.achieved_holdout_size,
            "holdout_size_deviation": self.holdout_size_deviation,
            "unique_group_count": self.unique_group_count,
            "conflicting_target_group_count": self.conflicting_target_group_count,
            "global_class_labels": list(self.global_class_labels) if self.global_class_labels is not None else None,
            "cohort_class_counts": dict(self.cohort_class_counts) if self.cohort_class_counts is not None else None,
            "dev_class_counts": dict(self.dev_class_counts) if self.dev_class_counts is not None else None,
            "holdout_class_counts": dict(self.holdout_class_counts) if self.holdout_class_counts is not None else None,
            "dev_holdout_predictor_overlap": self.dev_holdout_predictor_overlap,
            "max_fold_predictor_overlap": self.max_fold_predictor_overlap,
            "fold_summaries": [
                {
                    "fold_index": f.fold_index,
                    "train_size": f.train_size,
                    "val_size": f.val_size,
                    "train_group_count": f.train_group_count,
                    "val_group_count": f.val_group_count,
                    "train_class_counts": dict(f.train_class_counts) if f.train_class_counts is not None else None,
                    "val_class_counts": dict(f.val_class_counts) if f.val_class_counts is not None else None,
                }
                for f in self.folds
            ],
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
        }


def _count_labels_ordered(
    y_values: Sequence[Any],
    positions: Sequence[int],
    global_labels: tuple[str, ...],
) -> tuple[tuple[str, int], ...]:
    counts = {lbl: 0 for lbl in global_labels}
    for pos in positions:
        lbl = str(y_values[pos])
        if lbl in counts:
            counts[lbl] += 1
    return tuple((lbl, counts[lbl]) for lbl in global_labels)


def _assign_dev_holdout_groups(
    group_rows: list[list[int]],
    y_values: list[Any],
    *,
    task_type: TaskType,
    holdout_size: float,
    max_split_deviation: float,
    n_splits: int,
    global_labels: tuple[str, ...] | None,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """
    Deterministically partition atomic predictor groups into (dev_group_ids, holdout_group_ids).

    Algorithm:
    - Generates a deterministic random permutation of group indices via `rng`.
    - For classification: verifies every global class spans at least `n_splits + 1` distinct
      groups (1 for reserved holdout + `n_splits` for development CV folds) and greedily seeds
      holdout with 1 group per class (rarest classes first) while preserving >= `n_splits`
      groups per class in dev, then adds remaining groups closest to target holdout size.
    - For regression: keeps at least `n_splits` groups in dev and greedily adds shuffled groups
      closest to target holdout row count.
    - Enforces `abs(achieved - requested) <= max_split_deviation` strictly.
    """
    n_groups = len(group_rows)
    n_total = sum(len(g) for g in group_rows)
    if n_groups < n_splits + 1:
        raise ValidationError(
            f"Insufficient distinct predictor groups ({n_groups}) for reserved holdout plus "
            f"{n_splits}-fold cross-validation (need at least {n_splits + 1} distinct groups)."
        )

    target_holdout_rows = max(1, int(round(n_total * holdout_size)))
    perm = rng.permutation(n_groups).tolist()
    rank = {g: r for r, g in enumerate(perm)}

    if task_type == "classification":
        assert global_labels is not None
        group_classes: list[set[str]] = [
            {str(y_values[pos]) for pos in rows} for rows in group_rows
        ]
        groups_per_class: dict[str, list[int]] = {
            lbl: [g for g in range(n_groups) if lbl in group_classes[g]]
            for lbl in global_labels
        }
        min_groups_needed = n_splits + 1
        limiting = [
            (lbl, len(gs)) for lbl, gs in groups_per_class.items() if len(gs) < min_groups_needed
        ]
        if limiting:
            min_g = min(cnt for _, cnt in limiting)
            rec_k = max(0, min_g - 1)
            details = ", ".join(f"'{lbl}': {cnt} group(s)" for lbl, cnt in limiting)
            rec_msg = (
                f" Recommend reducing n_splits to at most {rec_k}."
                if rec_k >= MIN_CV_FOLDS
                else " Dataset has too few distinct predictor groups per minority class for grouped holdout + CV."
            )
            raise ValidationError(
                f"Infeasible grouped classification split for n_splits={n_splits} + reserved holdout: "
                f"every class requires at least {min_groups_needed} distinct predictor groups ({details}).{rec_msg}"
            )

        holdout_set: set[int] = set()
        dev_class_group_counts = {lbl: len(gs) for lbl, gs in groups_per_class.items()}
        holdout_class_counts = {lbl: 0 for lbl in global_labels}

        def _can_move_to_holdout(g: int) -> bool:
            if g in holdout_set:
                return False
            if (n_groups - len(holdout_set) - 1) < n_splits:
                return False
            for lbl in group_classes[g]:
                if dev_class_group_counts[lbl] - 1 < n_splits:
                    return False
            return True

        def _move_to_holdout(g: int) -> None:
            holdout_set.add(g)
            for lbl in group_classes[g]:
                dev_class_group_counts[lbl] -= 1
                holdout_class_counts[lbl] += 1

        # Seed holdout so every global class is covered (rarest classes first, smallest feasible group, deterministic tie-break)
        classes_by_rarity = sorted(global_labels, key=lambda l: (len(groups_per_class[l]), l))
        for lbl in classes_by_rarity:
            if holdout_class_counts[lbl] > 0:
                continue
            candidates = [g for g in groups_per_class[lbl] if _can_move_to_holdout(g)]
            if not candidates:
                raise ValidationError(
                    f"Could not allocate class '{lbl}' to reserved holdout while keeping "
                    f">= {n_splits} groups in development."
                )
            candidates.sort(key=lambda g: (len(group_rows[g]), rank[g]))
            _move_to_holdout(candidates[0])

        # Greedily add remaining feasible groups to approach target_holdout_rows
        current_holdout_rows = sum(len(group_rows[g]) for g in holdout_set)
        remaining = [g for g in perm if g not in holdout_set]
        for g in remaining:
            if not _can_move_to_holdout(g):
                continue
            sz = len(group_rows[g])
            if abs((current_holdout_rows + sz) - target_holdout_rows) < abs(
                current_holdout_rows - target_holdout_rows
            ):
                _move_to_holdout(g)
                current_holdout_rows += sz
    else:
        # Regression: greedy group assignment matching target_holdout_rows while keeping >= n_splits dev groups
        holdout_set = set()
        current_holdout_rows = 0
        # Ensure holdout has at least 1 group (prefer smallest if needed)
        ordered = list(perm)
        for g in ordered:
            if (n_groups - len(holdout_set) - 1) < n_splits:
                break
            sz = len(group_rows[g])
            if not holdout_set or abs((current_holdout_rows + sz) - target_holdout_rows) < abs(
                current_holdout_rows - target_holdout_rows
            ):
                holdout_set.add(g)
                current_holdout_rows += sz
        if not holdout_set:
            raise ValidationError("Could not allocate a non-empty reserved holdout partition.")

    achieved = sum(len(group_rows[g]) for g in holdout_set) / float(n_total)
    deviation = abs(achieved - holdout_size)
    if deviation > max_split_deviation + 1e-12:
        raise ValidationError(
            f"Grouped reserved-holdout fraction ({achieved:.3f}) deviates from requested "
            f"{holdout_size:.3f} by {deviation:.3f}, exceeding max_split_deviation={max_split_deviation:.3f}. "
            "Increase max_split_deviation or adjust holdout_size."
        )

    dev_groups = sorted(g for g in range(n_groups) if g not in holdout_set)
    holdout_groups = sorted(holdout_set)
    return dev_groups, holdout_groups


def _assign_dev_groups_to_folds(
    dev_group_ids: list[int],
    group_rows: list[list[int]],
    y_values: list[Any],
    *,
    task_type: TaskType,
    n_splits: int,
    global_labels: tuple[str, ...] | None,
    rng: np.random.Generator,
) -> list[list[int]]:
    """
    Deterministically assign atomic development predictor groups into K validation folds.
    Every dev group is assigned to exactly one fold.
    """
    if len(dev_group_ids) < n_splits:
        raise ValidationError(
            f"Development cohort has only {len(dev_group_ids)} distinct predictor group(s); "
            f"cannot construct n_splits={n_splits} folds. Recommend n_splits <= {len(dev_group_ids)}."
        )

    perm_order = rng.permutation(len(dev_group_ids)).tolist()
    tie_rank = {dev_group_ids[i]: perm_order[i] for i in range(len(dev_group_ids))}

    fold_groups: list[list[int]] = [[] for _ in range(n_splits)]
    fold_row_counts = [0] * n_splits

    if task_type == "classification":
        assert global_labels is not None
        group_class_counts: dict[int, dict[str, int]] = {}
        dev_groups_per_class: dict[str, int] = {lbl: 0 for lbl in global_labels}
        for g in dev_group_ids:
            cc: dict[str, int] = {}
            for pos in group_rows[g]:
                lbl = str(y_values[pos])
                cc[lbl] = cc.get(lbl, 0) + 1
            group_class_counts[g] = cc
            for lbl in cc:
                dev_groups_per_class[lbl] += 1

        limiting = [(lbl, cnt) for lbl, cnt in dev_groups_per_class.items() if cnt < n_splits]
        if limiting:
            min_g = min(cnt for _, cnt in limiting)
            details = ", ".join(f"'{lbl}': {cnt} dev group(s)" for lbl, cnt in limiting)
            rec = f" Recommend reducing n_splits to at most {min_g}." if min_g >= MIN_CV_FOLDS else ""
            raise ValidationError(
                f"Infeasible {n_splits}-fold grouped classification CV: {details} (need >= {n_splits} dev groups per class).{rec}"
            )

        fold_class_counts: list[dict[str, int]] = [
            {lbl: 0 for lbl in global_labels} for _ in range(n_splits)
        ]

        # Order groups: groups containing rarest classes first, then larger groups, then deterministic tie_rank
        def _group_priority(g: int) -> tuple[int, int, int]:
            rarest = min(dev_groups_per_class[lbl] for lbl in group_class_counts[g])
            return (rarest, -len(group_rows[g]), tie_rank[g])

        ordered_groups = sorted(dev_group_ids, key=_group_priority)
        for g in ordered_groups:
            g_cc = group_class_counts[g]
            # Pick fold minimizing: (already has rarest class in g, count of classes in g already present, fold_row_count, fold_index)
            rarest_lbl = min(g_cc.keys(), key=lambda l: (dev_groups_per_class[l], l))
            best_fold = min(
                range(n_splits),
                key=lambda k: (
                    fold_class_counts[k][rarest_lbl],
                    sum(1 for l in g_cc if fold_class_counts[k][l] > 0),
                    fold_row_counts[k],
                    k,
                ),
            )
            fold_groups[best_fold].append(g)
            fold_row_counts[best_fold] += len(group_rows[g])
            for lbl, cnt in g_cc.items():
                fold_class_counts[best_fold][lbl] += cnt
    else:
        # Regression: largest-group-first balanced bin-packing with deterministic tie-break
        ordered_groups = sorted(dev_group_ids, key=lambda g: (-len(group_rows[g]), tie_rank[g]))
        for g in ordered_groups:
            best_fold = min(range(n_splits), key=lambda k: (fold_row_counts[k], k))
            fold_groups[best_fold].append(g)
            fold_row_counts[best_fold] += len(group_rows[g])

    return fold_groups


def _prepare_validated_cohort(
    df_original: pd.DataFrame,
    config: EvaluationPlanConfig,
) -> tuple[pd.DataFrame, pd.Series, tuple[int, ...], int, int, tuple[str, ...] | None, list[str]]:
    """
    Validate df_original using accepted M01 `validate_ml_inputs` on a positional-index view so
    duplicate DataFrame index labels never corrupt row-position tracking.
    """
    validate_dataset_for_eda(df_original)
    if not df_original.columns.is_unique:
        raise ValidationError("Dataset has duplicate column labels; evaluation requires unique columns.")

    # Positional-index shallow view for exact 0-based row-position tracking (never mutates df_original)
    df_pos = df_original.reset_index(drop=True)
    validated = validate_ml_inputs(
        df=df_pos,
        target_col=config.target_col,
        feature_cols=list(config.feature_cols),
        task_type=config.task_type,
        test_size=config.holdout_size,
        duplicate_policy=config.duplicate_policy,
    )

    X_val = validated.X
    y_val = validated.y
    orig_positions = [int(idx) for idx in X_val.index.tolist()]
    warnings_list = list(validated.warnings)

    # Check if any identifier column was selected as predictor
    detected_ids = set(detect_identifier_columns(df_pos))
    used_ids = [c for c in config.feature_cols if c in detected_ids]
    if used_ids:
        warnings_list.append(
            f"Likely identifier column(s) included as predictors: {', '.join(used_ids)}. "
            "Verify whether excluding identifiers is more appropriate."
        )

    dedup_removed = 0
    if config.duplicate_policy == "deduplicate":
        row_keys = compute_row_keys(X_val)
        seen_key_to_target: dict[tuple[tuple[Any, ...], ...], tuple[Any, ...]] = {}
        keep_mask: list[bool] = []
        y_list = y_val.tolist()
        for rk, yv in zip(row_keys, y_list):
            tk = canonical_cell_key(yv)
            if rk in seen_key_to_target:
                if seen_key_to_target[rk] != tk:
                    raise ValidationError(
                        "duplicate_policy='deduplicate' rejected dataset because identical predictor "
                        "rows have conflicting target values. Use duplicate_policy='group' instead."
                    )
                keep_mask.append(False)
                dedup_removed += 1
            else:
                seen_key_to_target[rk] = tk
                keep_mask.append(True)

        if dedup_removed > 0:
            X_val = X_val.iloc[[i for i, keep in enumerate(keep_mask) if keep]].copy()
            y_val = y_val.iloc[[i for i, keep in enumerate(keep_mask) if keep]].copy()
            orig_positions = [pos for pos, keep in zip(orig_positions, keep_mask) if keep]
            warnings_list.append(
                f"Removed {dedup_removed:,} exact duplicate predictor row(s) under duplicate_policy='deduplicate'."
            )

    X_cohort = X_val.reset_index(drop=True)
    y_cohort = y_val.reset_index(drop=True)
    global_labels = tuple(validated.global_class_labels) if validated.global_class_labels is not None else None
    return (
        X_cohort,
        y_cohort,
        tuple(orig_positions),
        int(validated.dropped_target_rows),
        dedup_removed,
        global_labels,
        warnings_list,
    )


def build_evaluation_plan(
    df_original: pd.DataFrame,
    config: EvaluationPlanConfig,
) -> EvaluationPlan:
    """
    Build and verify an immutable duplicate-aware EvaluationPlan from the immutable original dataset.
    """
    if not isinstance(df_original, pd.DataFrame):
        raise ValidationError("df_original must be a pandas DataFrame.")
    validate_dataframe_fingerprint_types(df_original)
    original_fp = compute_dataframe_fingerprint(df_original)

    (
        X_cohort,
        y_cohort,
        cohort_orig_positions,
        dropped_target_rows,
        dedup_removed,
        global_labels,
        warnings_list,
    ) = _prepare_validated_cohort(df_original, config)

    # Cohort fingerprint over validated predictors + target + positional mapping
    cohort_frame = X_cohort.copy()
    cohort_frame["__zeroapi_target__"] = y_cohort.values
    cohort_frame["__zeroapi_orig_pos__"] = list(cohort_orig_positions)
    cohort_fp = compute_dataframe_fingerprint(cohort_frame)

    n_cohort = len(X_cohort)
    row_keys = compute_row_keys(X_cohort)
    y_values = y_cohort.tolist()

    # Map identical predictor rows to atomic group IDs
    key_to_gid: dict[tuple[tuple[Any, ...], ...], int] = {}
    group_rows: list[list[int]] = []
    per_row_gid: list[int] = []
    for pos, rk in enumerate(row_keys):
        if rk not in key_to_gid:
            key_to_gid[rk] = len(group_rows)
            group_rows.append([])
        gid = key_to_gid[rk]
        group_rows[gid].append(pos)
        per_row_gid.append(gid)

    # Count conflicting-target groups (preserved atomically under duplicate_policy="group")
    conflicting_groups = 0
    for rows in group_rows:
        if len(rows) > 1:
            target_keys = {canonical_cell_key(y_values[pos]) for pos in rows}
            if len(target_keys) > 1:
                conflicting_groups += 1
    if conflicting_groups > 0:
        warnings_list.append(
            f"Detected {conflicting_groups:,} duplicate-predictor group(s) with conflicting target values; "
            "kept atomically within the same partition without majority-voting."
        )

    rng = np.random.default_rng(config.random_state)

    dev_group_ids, holdout_group_ids = _assign_dev_holdout_groups(
        group_rows,
        y_values,
        task_type=config.task_type,
        holdout_size=config.holdout_size,
        max_split_deviation=config.max_split_deviation,
        n_splits=config.n_splits,
        global_labels=global_labels,
        rng=rng,
    )

    fold_group_lists = _assign_dev_groups_to_folds(
        dev_group_ids,
        group_rows,
        y_values,
        task_type=config.task_type,
        n_splits=config.n_splits,
        global_labels=global_labels,
        rng=rng,
    )

    dev_positions = tuple(sorted(pos for g in dev_group_ids for pos in group_rows[g]))
    holdout_positions = tuple(sorted(pos for g in holdout_group_ids for pos in group_rows[g]))

    # Construct FoldSpecs and strictly verify all partition invariants
    dev_pos_set = set(dev_positions)
    holdout_pos_set = set(holdout_positions)
    assert dev_pos_set.isdisjoint(holdout_pos_set), "Internal error: dev/holdout row overlap."
    assert len(dev_pos_set) + len(holdout_pos_set) == n_cohort, "Internal error: cohort coverage gap."

    dev_key_set = {row_keys[p] for p in dev_positions}
    holdout_key_set = {row_keys[p] for p in holdout_positions}
    dev_holdout_overlap = len(dev_key_set & holdout_key_set)
    if dev_holdout_overlap != 0:
        raise ValidationError("Invariant violation: duplicate predictor overlap between dev and holdout.")

    folds: list[FoldSpec] = []
    seen_val_positions: list[int] = []
    max_fold_overlap = 0

    for fold_idx, val_gids in enumerate(fold_group_lists, start=1):
        val_gid_set = set(val_gids)
        train_gids = [g for g in dev_group_ids if g not in val_gid_set]
        val_pos = tuple(sorted(pos for g in val_gids for pos in group_rows[g]))
        train_pos = tuple(sorted(pos for g in train_gids for pos in group_rows[g]))

        if not train_pos or not val_pos:
            raise ValidationError(
                f"Fold {fold_idx} produced an empty train or validation partition for n_splits={config.n_splits}."
            )
        if not set(train_pos).isdisjoint(val_pos):
            raise ValidationError(f"Invariant violation: train/val row overlap in fold {fold_idx}.")
        if not holdout_pos_set.isdisjoint(val_pos) or not holdout_pos_set.isdisjoint(train_pos):
            raise ValidationError(f"Invariant violation: holdout leakage into fold {fold_idx}.")

        tr_keys = {row_keys[p] for p in train_pos}
        va_keys = {row_keys[p] for p in val_pos}
        overlap = len(tr_keys & va_keys)
        max_fold_overlap = max(max_fold_overlap, overlap)
        if overlap != 0:
            raise ValidationError(f"Invariant violation: duplicate predictor overlap in fold {fold_idx}.")

        train_cc: tuple[tuple[str, int], ...] | None = None
        val_cc: tuple[tuple[str, int], ...] | None = None
        if config.task_type == "classification":
            assert global_labels is not None
            train_cc = _count_labels_ordered(y_values, train_pos, global_labels)
            val_cc = _count_labels_ordered(y_values, val_pos, global_labels)
            missing_tr = [lbl for lbl, cnt in train_cc if cnt == 0]
            missing_va = [lbl for lbl, cnt in val_cc if cnt == 0]
            if missing_tr or missing_va:
                raise ValidationError(
                    f"Grouped classification fold {fold_idx} cannot cover all global classes "
                    f"(missing in train: {missing_tr}, missing in val: {missing_va}) for n_splits={config.n_splits}. "
                    "Recommend reducing n_splits."
                )

        seen_val_positions.extend(val_pos)
        folds.append(
            FoldSpec(
                fold_index=fold_idx,
                train_positions=train_pos,
                val_positions=val_pos,
                train_size=len(train_pos),
                val_size=len(val_pos),
                train_group_count=len(train_gids),
                val_group_count=len(val_gids),
                train_class_counts=train_cc,
                val_class_counts=val_cc,
            )
        )

    if len(seen_val_positions) != len(dev_positions) or set(seen_val_positions) != dev_pos_set:
        raise ValidationError("Invariant violation: development rows were not covered exactly once across folds.")

    achieved_holdout = len(holdout_positions) / float(n_cohort)
    holdout_dev = abs(achieved_holdout - config.holdout_size)
    if holdout_dev >= 0.01:
        warnings_list.append(
            f"Achieved reserved holdout fraction ({achieved_holdout:.1%}) differs from requested "
            f"({config.holdout_size:.1%}) by {holdout_dev:.1%} due to discrete/group constraints."
        )

    cohort_cc = (
        _count_labels_ordered(y_values, range(n_cohort), global_labels)
        if global_labels is not None
        else None
    )
    dev_cc = (
        _count_labels_ordered(y_values, dev_positions, global_labels)
        if global_labels is not None
        else None
    )
    holdout_cc = (
        _count_labels_ordered(y_values, holdout_positions, global_labels)
        if global_labels is not None
        else None
    )

    cfg_fp = config.config_fingerprint()
    plan_fp_payload = json.dumps(
        {
            "protocol_version": EVALUATION_PROTOCOL_VERSION,
            "original_dataset_fingerprint": original_fp,
            "cohort_fingerprint": cohort_fp,
            "config_fingerprint": cfg_fp,
            "dev_positions": list(dev_positions),
            "holdout_positions": list(holdout_positions),
            "folds": [
                {"i": f.fold_index, "tr": list(f.train_positions), "va": list(f.val_positions)}
                for f in folds
            ],
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    plan_fp = hashlib.sha256(plan_fp_payload.encode("utf-8")).hexdigest()
    holdout_orig_pos = sorted(cohort_orig_positions[p] for p in holdout_positions)
    holdout_fp_payload = json.dumps(
        {
            "protocol_version": EVALUATION_PROTOCOL_VERSION,
            "original_dataset_fingerprint": original_fp,
            "holdout_original_positions": holdout_orig_pos,
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    holdout_fp = hashlib.sha256(holdout_fp_payload.encode("utf-8")).hexdigest()

    return EvaluationPlan(
        protocol_version=EVALUATION_PROTOCOL_VERSION,
        app_version=APP_VERSION,
        fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
        original_dataset_fingerprint=original_fp,
        cohort_fingerprint=cohort_fp,
        config=config,
        config_fingerprint=cfg_fp,
        plan_fingerprint=plan_fp,
        holdout_membership_fingerprint=holdout_fp,
        original_row_count=len(df_original),
        dropped_target_rows=dropped_target_rows,
        deduplicated_rows=dedup_removed,
        cohort_row_count=n_cohort,
        cohort_original_positions=cohort_orig_positions,
        requested_holdout_size=config.holdout_size,
        achieved_holdout_size=achieved_holdout,
        holdout_size_deviation=holdout_dev,
        dev_positions=dev_positions,
        holdout_positions=holdout_positions,
        folds=tuple(folds),
        group_ids=tuple(per_row_gid),
        unique_group_count=len(group_rows),
        conflicting_target_group_count=conflicting_groups,
        global_class_labels=global_labels,
        cohort_class_counts=cohort_cc,
        dev_class_counts=dev_cc,
        holdout_class_counts=holdout_cc,
        dev_holdout_predictor_overlap=dev_holdout_overlap,
        max_fold_predictor_overlap=max_fold_overlap,
        warnings=tuple(warnings_list),
        limitations=_PROTOCOL_LIMITATIONS,
    )


def validate_plan_against_dataset(
    plan: EvaluationPlan,
    df_original: pd.DataFrame,
    config: EvaluationPlanConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Strictly verify an externally supplied EvaluationPlan against df_original and (optionally)
    config before any estimator or metric runs (EDA-071).

    Reconstructs the canonical deterministic EvaluationPlan from (df_original, plan.config)
    and compares every authoritative field (protocol, fingerprints, cohort mapping, dev/holdout
    membership, every fold's train/val positions, sizes, group counts, class supports, and
    verified zero-overlap invariants). Never relies on `assert` or stored summary claims alone.
    """
    if not isinstance(plan, EvaluationPlan):
        raise ValidationError("plan must be an EvaluationPlan instance.")
    if not isinstance(plan.config, EvaluationPlanConfig):
        raise ValidationError("plan.config must be an EvaluationPlanConfig instance.")
    if plan.protocol_version != EVALUATION_PROTOCOL_VERSION:
        raise ValidationError(
            f"Incompatible evaluation protocol version {plan.protocol_version}; expected {EVALUATION_PROTOCOL_VERSION}."
        )
    if plan.fingerprint_schema_version != FINGERPRINT_SCHEMA_VERSION:
        raise ValidationError(
            f"Incompatible fingerprint schema version {plan.fingerprint_schema_version}; expected {FINGERPRINT_SCHEMA_VERSION}."
        )
    if plan.config.config_fingerprint() != plan.config_fingerprint:
        raise ValidationError("EvaluationPlan config_fingerprint does not match plan.config.")
    if config is not None and config.config_fingerprint() != plan.config_fingerprint:
        raise ValidationError(
            "EvaluationPlan cannot be reused with an incompatible EvaluationPlanConfig."
        )

    expected = build_evaluation_plan(df_original, plan.config)

    authoritative_checks = (
        ("original_dataset_fingerprint", plan.original_dataset_fingerprint, expected.original_dataset_fingerprint),
        ("cohort_fingerprint", plan.cohort_fingerprint, expected.cohort_fingerprint),
        ("config_fingerprint", plan.config_fingerprint, expected.config_fingerprint),
        ("plan_fingerprint", plan.plan_fingerprint, expected.plan_fingerprint),
        ("holdout_membership_fingerprint", plan.holdout_membership_fingerprint, expected.holdout_membership_fingerprint),
        ("original_row_count", plan.original_row_count, expected.original_row_count),
        ("dropped_target_rows", plan.dropped_target_rows, expected.dropped_target_rows),
        ("deduplicated_rows", plan.deduplicated_rows, expected.deduplicated_rows),
        ("cohort_row_count", plan.cohort_row_count, expected.cohort_row_count),
        ("cohort_original_positions", plan.cohort_original_positions, expected.cohort_original_positions),
        ("dev_positions", plan.dev_positions, expected.dev_positions),
        ("holdout_positions", plan.holdout_positions, expected.holdout_positions),
        ("group_ids", plan.group_ids, expected.group_ids),
        ("unique_group_count", plan.unique_group_count, expected.unique_group_count),
        ("conflicting_target_group_count", plan.conflicting_target_group_count, expected.conflicting_target_group_count),
        ("global_class_labels", plan.global_class_labels, expected.global_class_labels),
        ("cohort_class_counts", plan.cohort_class_counts, expected.cohort_class_counts),
        ("dev_class_counts", plan.dev_class_counts, expected.dev_class_counts),
        ("holdout_class_counts", plan.holdout_class_counts, expected.holdout_class_counts),
        ("dev_holdout_predictor_overlap", plan.dev_holdout_predictor_overlap, expected.dev_holdout_predictor_overlap),
        ("max_fold_predictor_overlap", plan.max_fold_predictor_overlap, expected.max_fold_predictor_overlap),
    )
    for field_name, actual_val, expected_val in authoritative_checks:
        if actual_val != expected_val:
            raise ValidationError(
                f"EvaluationPlan integrity violation: authoritative field '{field_name}' does not match "
                "canonical dataset partition."
            )

    if len(plan.folds) != len(expected.folds):
        raise ValidationError(
            f"EvaluationPlan integrity violation: expected {len(expected.folds)} folds, got {len(plan.folds)}."
        )
    for idx, (act_f, exp_f) in enumerate(zip(plan.folds, expected.folds), start=1):
        if act_f != exp_f:
            raise ValidationError(
                f"EvaluationPlan integrity violation: fold {idx} membership, size, group count, or class "
                "support does not match canonical partition."
            )

    # Full canonical dataclass comparison covers requested/achieved holdout sizes, deviation, warnings,
    # limitations, and version attribution (EDA-071)
    if plan != expected:
        raise ValidationError(
            "EvaluationPlan integrity violation: authoritative plan metadata (holdout size/deviation, "
            "warnings, limitations, or version attribution) does not match canonical dataset partition."
        )

    X_cohort, y_cohort, _, _, _, _, _ = _prepare_validated_cohort(df_original, plan.config)
    return X_cohort, y_cohort
