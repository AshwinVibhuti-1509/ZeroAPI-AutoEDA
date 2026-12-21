"""
Baseline ML Sandbox using leakage-safe local Scikit-Learn pipelines (EDA-M01-R3 / v0.2.3).

Key statistical & numerical guarantees:
- Target existence validated BEFORE task suggestion (`EDA-036`).
- Explicit user-controlled task selection ('regression' vs 'classification').
- Zero silent non-stratified fallback for classification; deterministic class-aware
  allocation guarantees every global class appears in BOTH train and test partitions,
  with explicit global `labels` passed to confusion matrix and macro metrics (`EDA-004`).
- Per-class train/test/total support returned for all classification runs (`EDA-004`).
- Deterministic duplicate-aware splitting (`duplicate_policy="group"` default or
  `"deduplicate"`) guarantees zero exact predictor-row overlap between train and holdout
  across all dtypes including Pandas nullable Int64 (`EDA-003`, `EDA-032`).
- Unified split-fraction deviation policy (`max_split_deviation`, default `0.10`) enforced
  consistently across ALL split paths (unique-row, grouped, deduplicated; classification and
  regression) via a shared post-split validation invariant, distinguishing unavoidable
  integer discretization deviation from group-induced deviation (`EDA-038`, `EDA-045`).
- Conflicting target values across duplicate predictor rows are explicitly rejected under
  `duplicate_policy="deduplicate"` rather than silently kept/dropped (`EDA-041`).
- Constant holdout regression targets (including constant decimals like `[0.1, 0.1, 0.1]`)
  and non-finite regression metrics explicitly report `None` / "N/A" rather than silent
  `-2.79e35` or `0.0000`, while preserving valid negative R² (`EDA-031`, `EDA-040`).
- Train-only fitting of all imputers, scalers, winsorizers, constant/all-null droppers,
  injective typed normalizers, and collision-free rare-category groupers inside `Pipeline`.
- EDA-M05 (`EDA-026`): a row-aware `ResourceBudget` preflight projects the full
  preprocess + fit + predict allocation BEFORE `Pipeline.fit` and rejects unsafe configurations
  with an actionable `ValidationError`; accepted configurations train exactly as before.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from src.stats_core import (
    canonical_cell_key,
    compute_row_keys,
    is_constant_finite_array,
    validate_positive_finite_float,
    validate_positive_int,
)
from src.resource_budget import (
    ResourceBudget,
    enforce_allocation_budget,
    estimate_fit_allocation,
    project_encoded_width,
    resolve_budget,
)
from src.transformers import LeakageSafePreprocessor
from src.validation import (
    DuplicatePolicy,
    TaskType,
    ValidationError,
    suggest_task_type,
    validate_classification_split_feasibility,
    validate_dataset_for_eda,
    validate_ml_inputs,
)

_EXACT_GROUP_SEARCH_LIMIT: int = 20
_DEVIATION_EPS: float = 1e-12
_MEANINGFUL_UNAVOIDABLE_DEVIATION_WARN: float = 0.01


def _select_optimal_integer_test_count(
    n_rows: int,
    test_size: float,
    min_n_test: int,
    max_n_test: int,
) -> tuple[int, float]:
    """
    Compute the mathematically closest valid integer holdout row count `k` in
    `[min_n_test, max_n_test]` minimizing `abs(k / n_rows - test_size)` (breaking exact
    ties toward the larger integer for scikit-learn parity), along with the exact
    `unavoidable_integer_deviation = abs(k / n_rows - test_size)` (EDA-045).
    """
    if min_n_test > max_n_test or n_rows <= 0:
        raise ValidationError(
            f"No valid integer holdout count exists for n={n_rows} within "
            f"[{min_n_test}, {max_n_test}]."
        )
    raw_target = n_rows * float(test_size)
    floor_k = max(min_n_test, min(max_n_test, int(math.floor(raw_target))))
    ceil_k = max(min_n_test, min(max_n_test, int(math.ceil(round(raw_target, 10)))))
    dev_floor = abs((floor_k / n_rows) - float(test_size))
    dev_ceil = abs((ceil_k / n_rows) - float(test_size))
    if dev_floor < dev_ceil - _DEVIATION_EPS:
        return floor_k, dev_floor
    return ceil_k, dev_ceil


def _validate_split_invariants(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    resolved_task: TaskType,
    global_labels: list[str],
    requested_test_size: float,
    actual_test_size: float,
    actual_n_test: int,
    n_total_work: int,
    test_size_deviation: float,
    unavoidable_integer_deviation: float,
    group_induced_deviation: float,
    max_split_deviation: float,
) -> tuple[int, pd.DataFrame | None, dict[str, dict[str, int]]]:
    """
    Shared post-split validation gate executed unconditionally across ALL split paths
    (unique-row, grouped, deduplicated; classification and regression) BEFORE fitting
    any model (EDA-003, EDA-004, EDA-032, EDA-038, EDA-045).

    Enforces:
    1. Minimum partition sizes (`n_train >= 4`, `n_test >= 2`).
    2. Zero exact predictor-row overlap between train and holdout.
    3. Full global class coverage in BOTH train and test for classification.
    4. `test_size_deviation <= max_split_deviation` (never silently relaxes caller tolerance).
    """
    if len(X_train) < 4 or len(X_test) < 2:
        raise ValidationError(
            f"Invalid split size: {len(X_train)} train and {len(X_test)} test rows; "
            "at least 4 train and 2 test rows are required."
        )

    overlap_rows = _count_duplicate_overlap(X_train, X_test)
    if overlap_rows > 0:
        raise ValidationError(
            f"Internal split invariant violated: {overlap_rows} holdout row(s) overlap with training predictors."
        )

    class_support_df: pd.DataFrame | None = None
    class_support_map: dict[str, dict[str, int]] = {}
    if resolved_task == "classification":
        train_counts = Counter(str(v) for v in y_train.tolist())
        test_counts = Counter(str(v) for v in y_test.tolist())
        missing_in_train = [lbl for lbl in global_labels if train_counts.get(lbl, 0) == 0]
        missing_in_test = [lbl for lbl in global_labels if test_counts.get(lbl, 0) == 0]
        if missing_in_train or missing_in_test:
            raise ValidationError(
                "Invalid classification partition: required class(es) absent from split "
                f"(missing in train: {missing_in_train}, missing in test: {missing_in_test}). "
                "Adjust test_size or provide more observations per class."
            )

        support_rows = []
        for lbl in global_labels:
            tr_n = int(train_counts[lbl])
            te_n = int(test_counts[lbl])
            class_support_map[lbl] = {"train": tr_n, "test": te_n, "total": tr_n + te_n}
            support_rows.append({
                "Class": lbl,
                "Train Support": tr_n,
                "Test Support": te_n,
                "Total Support": tr_n + te_n,
            })
        class_support_df = pd.DataFrame(support_rows)

    if test_size_deviation > max_split_deviation + _DEVIATION_EPS:
        cause = (
            "unavoidable integer discretization on small n"
            if group_induced_deviation <= _DEVIATION_EPS
            else "grouped predictor constraints plus integer discretization"
        )
        raise ValidationError(
            f"Split fraction deviation exceeds max_split_deviation={max_split_deviation:.1%} "
            f"({cause}): requested test_size={requested_test_size:.1%}, achieved "
            f"{actual_test_size:.1%} ({actual_n_test}/{n_total_work} rows, total deviation "
            f"{test_size_deviation:.1%}: unavoidable integer deviation "
            f"{unavoidable_integer_deviation:.1%}, group-induced deviation "
            f"{group_induced_deviation:.1%}). Adjust test_size, increase max_split_deviation, "
            "or provide more observations."
        )

    return overlap_rows, class_support_df, class_support_map


def detect_task_type(target_series: pd.Series) -> TaskType:
    """
    Backward-compatible advisory helper returning the suggested task type.
    Prefer `suggest_task_type()` and explicit user selection in callers.
    """
    return suggest_task_type(target_series).suggested


def _count_duplicate_overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> int:
    """
    Count exact feature rows from X_test that also appear identically in X_train
    using dtype-safe canonical row keys (safe on nullable Int64, Float64, boolean, mixed).
    """
    train_keys = set(compute_row_keys(X_train))
    test_keys = compute_row_keys(X_test)
    return sum(1 for key in test_keys if key in train_keys)


def _group_predictor_indices(X: pd.DataFrame) -> list[list[int]]:
    """Group positional row indices [0..len(X)-1] by exact canonical predictor row key."""
    row_keys = compute_row_keys(X)
    key_to_positions: dict[Any, list[int]] = {}
    for pos, key in enumerate(row_keys):
        key_to_positions.setdefault(key, []).append(pos)
    return list(key_to_positions.values())


def _detect_duplicate_target_conflicts(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[int, int]:
    """
    Count duplicate predictor groups that carry > 1 distinct target value (EDA-041).
    Returns (conflicting_group_count, total_affected_observations).
    """
    groups = _group_predictor_indices(X)
    y_vals = y.tolist()
    conflicting_groups = 0
    affected_rows = 0
    for positions in groups:
        if len(positions) <= 1:
            continue
        distinct_targets = {canonical_cell_key(y_vals[p]) for p in positions}
        if len(distinct_targets) > 1:
            conflicting_groups += 1
            affected_rows += len(positions)
    return conflicting_groups, affected_rows


def _allocate_class_test_counts(
    class_counts: dict[str, int],
    target_n_test: int,
) -> dict[str, int]:
    """
    Deterministic class-aware allocation guaranteeing `1 <= alloc[c] <= count[c] - 1`
    for every class `c` (EDA-004).

    Uses Hamilton largest-remainder allocation after reserving 1 test sample and 1 train
    sample per class, preventing sklearn's `round(2 * 0.2) == 0` holdout omission defect.
    """
    labels = sorted(class_counts.keys())
    n_classes = len(labels)
    total_n = sum(class_counts.values())

    if target_n_test < n_classes or (total_n - target_n_test) < n_classes:
        raise ValidationError(
            f"Cannot allocate {target_n_test} holdout rows across {n_classes} classes "
            f"(total {total_n} rows) while ensuring every class appears in both train and test."
        )

    alloc = {c: 1 for c in labels}
    cap = {c: class_counts[c] - 2 for c in labels}
    remaining = target_n_test - n_classes

    if remaining == 0:
        return alloc

    while remaining > 0:
        active = [c for c in labels if (alloc[c] - 1) < cap[c]]
        if not active:
            break
        active_weight = sum(class_counts[c] for c in active)
        raw_shares = {c: remaining * (class_counts[c] / active_weight) for c in active}

        added_this_round = 0
        remainders: list[tuple[float, str]] = []
        for c in active:
            room = cap[c] - (alloc[c] - 1)
            whole = min(int(math.floor(raw_shares[c])), room)
            alloc[c] += whole
            added_this_round += whole
            if (alloc[c] - 1) < cap[c]:
                remainders.append((raw_shares[c] - math.floor(raw_shares[c]), c))

        remaining -= added_this_round
        if remaining <= 0:
            break

        remainders.sort(key=lambda item: (-item[0], item[1]))
        progressed = False
        for _, c in remainders:
            if remaining <= 0:
                break
            if (alloc[c] - 1) < cap[c]:
                alloc[c] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    return alloc


def _exact_regression_group_search(
    group_sizes: list[int],
    n_rows: int,
    test_size: float,
    tie_order: list[int],
) -> tuple[list[int], int] | None:
    """
    Exact branch-and-bound search over <= 20 predictor groups finding the overlap-free
    holdout subset minimizing `abs(test_rows / n_rows - test_size)` subject to
    `test_rows >= 2` and `n_rows - test_rows >= 4` (EDA-038).
    """
    n_groups = len(group_sizes)
    ordered_groups = list(tie_order)
    ordered_sizes = [group_sizes[g] for g in ordered_groups]
    suffix_sum = [0] * (n_groups + 1)
    for i in range(n_groups - 1, -1, -1):
        suffix_sum[i] = suffix_sum[i + 1] + ordered_sizes[i]

    max_test_rows = n_rows - 4
    exact_target = n_rows * test_size
    best_dev = float("inf")
    best_subset: list[int] | None = None
    best_rows = 0
    current: list[int] = []

    def _dfs(idx: int, cur_rows: int) -> None:
        nonlocal best_dev, best_subset, best_rows
        if cur_rows > max_test_rows:
            return
        if cur_rows + suffix_sum[idx] < 2:
            return
        # Lower bound on distance to exact_target if already above exact_target
        if cur_rows >= exact_target:
            dev_here = (cur_rows / n_rows) - test_size
            if dev_here >= best_dev - _DEVIATION_EPS:
                return
            if cur_rows >= 2:
                best_dev = dev_here
                best_subset = list(current)
                best_rows = cur_rows
            return
        # Even taking all remaining groups cannot get closer than best_dev
        if cur_rows + suffix_sum[idx] < exact_target:
            max_reachable = min(max_test_rows, cur_rows + suffix_sum[idx])
            if (test_size - max_reachable / n_rows) >= best_dev - _DEVIATION_EPS:
                return

        if idx == n_groups:
            if cur_rows >= 2:
                dev = abs((cur_rows / n_rows) - test_size)
                if dev < best_dev - _DEVIATION_EPS:
                    best_dev = dev
                    best_subset = list(current)
                    best_rows = cur_rows
            return

        # Branch 1: include ordered_groups[idx] in test
        current.append(ordered_groups[idx])
        _dfs(idx + 1, cur_rows + ordered_sizes[idx])
        current.pop()
        # Branch 2: exclude ordered_groups[idx] (place in train)
        _dfs(idx + 1, cur_rows)

    _dfs(0, 0)
    if best_subset is None:
        return None
    return best_subset, best_rows


def _split_regression_grouped(
    X: pd.DataFrame,
    test_size: float,
    random_state: int,
    max_split_deviation: float = 0.10,
) -> tuple[list[int], list[int], int]:
    """
    Deterministically partition regression rows into train/test keeping identical predictor
    records in the same partition (zero predictor overlap, EDA-003 / EDA-032) and enforcing
    `max_split_deviation` (EDA-038).
    """
    groups = _group_predictor_indices(X)
    n_rows = len(X)
    n_groups = len(groups)
    duplicate_predictor_rows = n_rows - n_groups

    if n_groups < 2:
        raise ValidationError(
            "All observations share identical predictor values; cannot construct an overlap-free "
            "train/test partition. Provide distinct predictor observations."
        )

    target_n_test, _ = _select_optimal_integer_test_count(
        n_rows=n_rows,
        test_size=test_size,
        min_n_test=2,
        max_n_test=n_rows - 4,
    )
    rng = np.random.default_rng(random_state)
    base_order = rng.permutation(n_groups).tolist()

    if duplicate_predictor_rows == 0:
        test_pos = [groups[g][0] for g in base_order[:target_n_test]]
        train_pos = [groups[g][0] for g in base_order[target_n_test:]]
        return sorted(train_pos), sorted(test_pos), 0

    group_sizes = [len(g) for g in groups]

    # Exact optimality check when group count <= 20 (EDA-038)
    if n_groups <= _EXACT_GROUP_SEARCH_LIMIT:
        exact_res = _exact_regression_group_search(
            group_sizes=group_sizes,
            n_rows=n_rows,
            test_size=test_size,
            tie_order=base_order,
        )
        if exact_res is None:
            raise ValidationError(
                "Grouped regression split is mathematically infeasible: no overlap-free partition "
                f"across {n_groups} unique predictor groups satisfies >= 4 train and >= 2 test rows. "
                "Adjust test_size or switch duplicate_policy='deduplicate'."
            )
        best_test_groups, best_rows = exact_res
        best_frac = best_rows / n_rows
        best_dev = abs(best_frac - test_size)
        if best_dev > max_split_deviation + _DEVIATION_EPS:
            raise ValidationError(
                f"Grouped regression split is mathematically infeasible within "
                f"max_split_deviation={max_split_deviation:.1%}: requested test_size="
                f"{test_size:.1%} ({target_n_test} rows), but the closest achievable overlap-free "
                f"partition across {n_groups} predictor groups yields {best_frac:.1%} "
                f"({best_rows} rows, deviation {best_dev:.1%}). Adjust test_size, increase "
                "max_split_deviation, or switch duplicate_policy='deduplicate'."
            )
        test_set = set(best_test_groups)
        train_pos = [pos for g in range(n_groups) if g not in test_set for pos in groups[g]]
        test_pos = [pos for g in range(n_groups) if g in test_set for pos in groups[g]]
        return sorted(train_pos), sorted(test_pos), duplicate_predictor_rows

    # Provable lower-bound check for > 20 groups
    min_group_size = min(group_sizes)
    min_possible_test = max(2, min_group_size)
    if min_possible_test > n_rows - 4:
        raise ValidationError(
            "Grouped regression split is mathematically infeasible: smallest predictor group "
            f"has {min_group_size} rows, leaving fewer than 4 training rows. "
            "Switch duplicate_policy='deduplicate' or provide distinct observations."
        )
    if (min_possible_test / n_rows) - test_size > max_split_deviation + _DEVIATION_EPS:
        min_frac = min_possible_test / n_rows
        raise ValidationError(
            f"Grouped regression split is mathematically infeasible within "
            f"max_split_deviation={max_split_deviation:.1%}: even placing only the smallest "
            f"predictor group ({min_possible_test} rows = {min_frac:.1%}) in holdout exceeds "
            f"requested test_size={test_size:.1%} by {min_frac - test_size:.1%}. "
            "Adjust test_size, increase max_split_deviation, or switch duplicate_policy='deduplicate'."
        )

    # Multi-start deterministic greedy search across 8 orderings for > 20 groups
    candidate_orders: list[list[int]] = [
        base_order,
        sorted(range(n_groups), key=lambda g: (group_sizes[g], base_order.index(g))),
        sorted(range(n_groups), key=lambda g: (-group_sizes[g], base_order.index(g))),
        sorted(
            range(n_groups),
            key=lambda g: (abs(group_sizes[g] - target_n_test), base_order.index(g)),
        ),
    ]
    for extra in range(4):
        candidate_orders.append(
            np.random.default_rng(random_state + 1009 * (extra + 1)).permutation(n_groups).tolist()
        )

    best_candidate: tuple[float, list[int], list[int]] | None = None
    for order in candidate_orders:
        test_groups: list[int] = []
        train_groups: list[int] = []
        test_count = 0
        for g in order:
            g_size = group_sizes[g]
            rem_after = n_rows - (test_count + g_size)
            if test_count < target_n_test and rem_after >= 4:
                if (
                    test_count < 2
                    or abs((test_count + g_size) - target_n_test) <= abs(test_count - target_n_test)
                ):
                    test_groups.append(g)
                    test_count += g_size
                    continue
            train_groups.append(g)

        if test_count < 2:
            for g in sorted(train_groups, key=lambda idx: group_sizes[idx]):
                g_size = group_sizes[g]
                if (n_rows - (test_count + g_size)) >= 4:
                    train_groups.remove(g)
                    test_groups.append(g)
                    test_count += g_size
                    if test_count >= 2:
                        break

        if test_count >= 2 and (n_rows - test_count) >= 4:
            dev = abs((test_count / n_rows) - test_size)
            if best_candidate is None or dev < best_candidate[0] - _DEVIATION_EPS:
                best_candidate = (dev, train_groups, test_groups)

    if best_candidate is None:
        raise ValidationError(
            f"Heuristic duplicate-aware group search across {n_groups} predictor groups could not "
            "construct a valid split with >= 4 train and >= 2 test rows (note: for >20 groups "
            "this reflects heuristic search bounds rather than proven mathematical infeasibility). "
            "Adjust test_size, random_state, or switch duplicate_policy='deduplicate'."
        )

    best_dev, best_train_groups, best_test_groups = best_candidate
    best_test_rows = sum(group_sizes[g] for g in best_test_groups)
    best_frac = best_test_rows / n_rows
    if best_dev > max_split_deviation + _DEVIATION_EPS:
        raise ValidationError(
            f"Heuristic duplicate-aware group search across {n_groups} predictor groups did not "
            f"find a split within max_split_deviation={max_split_deviation:.1%} (requested "
            f"{test_size:.1%}, best candidate achieved {best_frac:.1%} [{best_test_rows} rows], "
            f"deviation {best_dev:.1%}). Note: for >20 groups this reflects a heuristic search "
            "limit rather than proven mathematical infeasibility; adjust test_size, "
            "max_split_deviation, random_state, or use duplicate_policy='deduplicate'."
        )

    train_pos = [pos for g in best_train_groups for pos in groups[g]]
    test_pos = [pos for g in best_test_groups for pos in groups[g]]
    return sorted(train_pos), sorted(test_pos), duplicate_predictor_rows


def _exact_classification_group_search(
    group_sizes: list[int],
    group_masks: list[int],
    group_label_counts: list[Counter[str]],
    global_labels: list[str],
    target_class_test: dict[str, int],
    n_rows: int,
    test_size: float,
    tie_order: list[int],
) -> tuple[list[int], int] | None:
    """
    Exact branch-and-bound search over <= 20 predictor groups finding the overlap-free
    holdout subset that guarantees full global class coverage in BOTH train and test
    (`EDA-004`), satisfies `n_train >= 4` and `n_test >= 2`, and minimizes
    `abs(test_rows / n_rows - test_size)` (breaking ties by class-proportion L1 error)
    (`EDA-038`).
    """
    n_groups = len(group_sizes)
    full_mask = (1 << len(global_labels)) - 1
    ordered_groups = list(tie_order)
    ordered_sizes = [group_sizes[g] for g in ordered_groups]
    ordered_masks = [group_masks[g] for g in ordered_groups]

    suffix_mask = [0] * (n_groups + 1)
    suffix_sum = [0] * (n_groups + 1)
    for i in range(n_groups - 1, -1, -1):
        suffix_mask[i] = suffix_mask[i + 1] | ordered_masks[i]
        suffix_sum[i] = suffix_sum[i + 1] + ordered_sizes[i]

    max_test_rows = n_rows - 4
    exact_target = n_rows * test_size

    best_key: tuple[float, int] | None = None
    best_subset: list[int] | None = None
    best_rows = 0
    current: list[int] = []

    def _evaluate_l1(subset_groups: list[int]) -> int:
        te_counts: Counter[str] = Counter()
        for g in subset_groups:
            te_counts.update(group_label_counts[g])
        return sum(abs(te_counts[lbl] - target_class_test[lbl]) for lbl in global_labels)

    def _dfs(idx: int, cur_rows: int, te_mask: int, tr_mask: int) -> None:
        nonlocal best_key, best_subset, best_rows
        if cur_rows > max_test_rows:
            return
        if cur_rows + suffix_sum[idx] < 2:
            return
        if (te_mask | suffix_mask[idx]) != full_mask:
            return
        if (tr_mask | suffix_mask[idx]) != full_mask:
            return

        # Bound when cur_rows already exceeds exact_target
        if best_key is not None and cur_rows >= exact_target:
            min_dev = (cur_rows / n_rows) - test_size
            if min_dev > best_key[0] + _DEVIATION_EPS:
                return

        if idx == n_groups:
            if cur_rows >= 2 and te_mask == full_mask and tr_mask == full_mask:
                dev = abs((cur_rows / n_rows) - test_size)
                l1_err = _evaluate_l1(current)
                cand_key = (dev, l1_err)
                if (
                    best_key is None
                    or dev < best_key[0] - _DEVIATION_EPS
                    or (abs(dev - best_key[0]) <= _DEVIATION_EPS and l1_err < best_key[1])
                ):
                    best_key = cand_key
                    best_subset = list(current)
                    best_rows = cur_rows
            return

        g_id = ordered_groups[idx]
        g_size = ordered_sizes[idx]
        g_mask = ordered_masks[idx]

        # Branch 1: place group in test
        current.append(g_id)
        _dfs(idx + 1, cur_rows + g_size, te_mask | g_mask, tr_mask)
        current.pop()

        # Branch 2: place group in train
        _dfs(idx + 1, cur_rows, te_mask, tr_mask | g_mask)

    _dfs(0, 0, 0, 0)
    if best_subset is None:
        return None
    return best_subset, best_rows


def _greedy_classification_group_candidate(
    groups: list[list[int]],
    group_label_counts: list[Counter[str]],
    class_to_groups: dict[str, list[int]],
    global_labels: list[str],
    target_class_test: dict[str, int],
    target_n_test: int,
    n_rows: int,
    group_priority: dict[int, float],
    prefer_smallest: bool = True,
) -> tuple[list[int], list[int]] | None:
    """Single deterministic greedy candidate for > 20 groups classification splitting."""
    n_groups = len(groups)
    assignment: dict[int, str] = {}
    train_counts: Counter[str] = Counter()
    test_counts: Counter[str] = Counter()
    train_rows = 0
    test_rows = 0

    def _assign(g_idx: int, side: str) -> None:
        nonlocal train_rows, test_rows
        assignment[g_idx] = side
        g_size = len(groups[g_idx])
        if side == "test":
            test_rows += g_size
            test_counts.update(group_label_counts[g_idx])
        else:
            train_rows += g_size
            train_counts.update(group_label_counts[g_idx])

    classes_by_rarity = sorted(global_labels, key=lambda lbl: (len(class_to_groups[lbl]), lbl))
    for lbl in classes_by_rarity:
        candidates = [g for g in class_to_groups[lbl] if g not in assignment]
        if prefer_smallest:
            candidates.sort(key=lambda g: (len(groups[g]), group_priority[g]))
        else:
            candidates.sort(key=lambda g: group_priority[g])

        if test_counts[lbl] == 0:
            if not candidates:
                return None
            _assign(candidates.pop(0), "test")

        if train_counts[lbl] == 0:
            if not candidates:
                return None
            _assign(candidates.pop(0), "train")

    unassigned = [g for g in range(n_groups) if g not in assignment]
    unassigned.sort(key=lambda g: group_priority[g])

    for g_idx in unassigned:
        g_size = len(groups[g_idx])
        g_counts = group_label_counts[g_idx]
        remaining_total_for_train = n_rows - (test_rows + g_size)
        if remaining_total_for_train < 4:
            _assign(g_idx, "train")
            continue

        current_deficit = sum(
            max(0, target_class_test[lbl] - test_counts[lbl]) for lbl in g_counts
        )
        new_overshoot = sum(
            max(0, (test_counts[lbl] + g_counts[lbl]) - target_class_test[lbl])
            for lbl in g_counts
        )
        if (
            test_rows < target_n_test
            and current_deficit > 0
            and new_overshoot <= current_deficit
            and abs((test_rows + g_size) - target_n_test) <= abs(test_rows - target_n_test)
        ):
            _assign(g_idx, "test")
        else:
            _assign(g_idx, "train")

    if train_rows < 4 or test_rows < 2:
        return None
    if any(train_counts[lbl] == 0 or test_counts[lbl] == 0 for lbl in global_labels):
        return None

    train_pos = [pos for g, side in assignment.items() if side == "train" for pos in groups[g]]
    test_pos = [pos for g, side in assignment.items() if side == "test" for pos in groups[g]]
    return sorted(train_pos), sorted(test_pos)


def _split_classification_grouped(
    X: pd.DataFrame,
    y: pd.Series,
    global_labels: list[str],
    test_size: float,
    random_state: int,
    max_split_deviation: float = 0.10,
) -> tuple[list[int], list[int], int]:
    """
    Deterministically partition classification rows with THREE simultaneous guarantees:
    1. Zero exact predictor-row overlap between train and test (`EDA-003`, `EDA-032`).
    2. Every global class appears in BOTH train and test (`EDA-004`).
    3. Achieved holdout fraction stays within `max_split_deviation` of `test_size`,
       distinguishing proven mathematical infeasibility from >20-group heuristic limits (`EDA-038`).
    """
    groups = _group_predictor_indices(X)
    n_rows = len(X)
    n_groups = len(groups)
    duplicate_predictor_rows = n_rows - n_groups
    n_classes = len(global_labels)
    target_n_test, _ = _select_optimal_integer_test_count(
        n_rows=n_rows,
        test_size=test_size,
        min_n_test=max(2, n_classes),
        max_n_test=min(n_rows - 4, n_rows - n_classes),
    )
    rng = np.random.default_rng(random_state)

    # Fast exact class-aware stratified path when all predictor rows are unique
    if duplicate_predictor_rows == 0:
        class_to_positions: dict[str, list[int]] = {lbl: [] for lbl in global_labels}
        for pos, lbl in enumerate(y.tolist()):
            class_to_positions[str(lbl)].append(pos)

        class_counts = {lbl: len(positions) for lbl, positions in class_to_positions.items()}
        test_alloc = _allocate_class_test_counts(class_counts, target_n_test)

        train_pos: list[int] = []
        test_pos: list[int] = []
        for lbl in global_labels:
            positions = np.array(class_to_positions[lbl], dtype=int)
            shuffled = rng.permutation(positions).tolist()
            n_te = test_alloc[lbl]
            test_pos.extend(shuffled[:n_te])
            train_pos.extend(shuffled[n_te:])

        return sorted(train_pos), sorted(test_pos), 0

    # Group-aware classification split (identical predictor rows stay together)
    label_to_bit = {lbl: (1 << idx) for idx, lbl in enumerate(global_labels)}
    group_label_counts: list[Counter[str]] = []
    group_masks: list[int] = []
    group_sizes: list[int] = []
    class_to_groups: dict[str, list[int]] = {lbl: [] for lbl in global_labels}

    for g_idx, positions in enumerate(groups):
        c_counts: Counter[str] = Counter(str(y.iloc[p]) for p in positions)
        group_label_counts.append(c_counts)
        group_sizes.append(len(positions))
        mask = 0
        for lbl in c_counts:
            mask |= label_to_bit[lbl]
            class_to_groups[lbl].append(g_idx)
        group_masks.append(mask)

    # Every class must appear in at least 2 distinct predictor groups to be in both train & test
    single_group_classes = {
        lbl: len(g_list) for lbl, g_list in class_to_groups.items() if len(g_list) < 2
    }
    if single_group_classes:
        raise ValidationError(
            "Duplicate-aware group splitting is mathematically infeasible: class(es) "
            f"{single_group_classes} appear in fewer than 2 distinct predictor groups, so they "
            "cannot appear in both train and holdout without predictor overlap. Collect distinct "
            "observations, adjust selected features, or use duplicate_policy='deduplicate'."
        )

    total_class_counts = Counter(str(v) for v in y.tolist())
    target_class_test = _allocate_class_test_counts(dict(total_class_counts), target_n_test)

    # Exact branch-and-bound optimality for <= 20 groups (EDA-038)
    if n_groups <= _EXACT_GROUP_SEARCH_LIMIT:
        tie_order = rng.permutation(n_groups).tolist()
        exact_res = _exact_classification_group_search(
            group_sizes=group_sizes,
            group_masks=group_masks,
            group_label_counts=group_label_counts,
            global_labels=global_labels,
            target_class_test=target_class_test,
            n_rows=n_rows,
            test_size=test_size,
            tie_order=tie_order,
        )
        if exact_res is None:
            raise ValidationError(
                "Grouped classification split is mathematically infeasible: no overlap-free "
                f"partition across {n_groups} predictor groups places all {len(global_labels)} "
                "classes in both train (>= 4 rows) and test (>= 2 rows). Adjust test_size or "
                "switch duplicate_policy='deduplicate'."
            )
        best_test_groups, best_rows = exact_res
        best_frac = best_rows / n_rows
        best_dev = abs(best_frac - test_size)
        if best_dev > max_split_deviation + _DEVIATION_EPS:
            raise ValidationError(
                f"Grouped classification split is mathematically infeasible within "
                f"max_split_deviation={max_split_deviation:.1%}: requested test_size="
                f"{test_size:.1%} ({target_n_test} rows), but the closest achievable overlap-free "
                f"class-covering partition across {n_groups} predictor groups requires "
                f"{best_frac:.1%} ({best_rows} rows, deviation {best_dev:.1%}). Adjust test_size, "
                "increase max_split_deviation, or switch duplicate_policy='deduplicate'."
            )
        test_set = set(best_test_groups)
        train_pos = [pos for g in range(n_groups) if g not in test_set for pos in groups[g]]
        test_pos = [pos for g in range(n_groups) if g in test_set for pos in groups[g]]
        return sorted(train_pos), sorted(test_pos), duplicate_predictor_rows

    # Provable lower-bound check for > 20 groups: sum of min group sizes across pure-only classes
    pure_only_min_sum = 0
    max_single_class_min = 0
    for lbl in global_labels:
        lbl_groups = class_to_groups[lbl]
        min_lbl_size = min(group_sizes[g] for g in lbl_groups)
        max_single_class_min = max(max_single_class_min, min_lbl_size)
        if all(len(group_label_counts[g]) == 1 for g in lbl_groups):
            pure_only_min_sum += min_lbl_size
    min_test_lower_bound = max(2, len(global_labels), pure_only_min_sum, max_single_class_min)

    if min_test_lower_bound > n_rows - 4:
        raise ValidationError(
            "Grouped classification split is mathematically infeasible: covering all "
            f"{len(global_labels)} classes in holdout requires at least {min_test_lower_bound} "
            f"rows, leaving fewer than 4 training rows. Switch duplicate_policy='deduplicate'."
        )
    if (min_test_lower_bound / n_rows) - test_size > max_split_deviation + _DEVIATION_EPS:
        min_frac = min_test_lower_bound / n_rows
        raise ValidationError(
            f"Grouped classification split is mathematically infeasible within "
            f"max_split_deviation={max_split_deviation:.1%}: covering every class in holdout "
            f"requires at least {min_test_lower_bound} rows ({min_frac:.1%}), exceeding requested "
            f"test_size={test_size:.1%} by {min_frac - test_size:.1%}. Adjust test_size, increase "
            "max_split_deviation, or switch duplicate_policy='deduplicate'."
        )

    # Multi-start deterministic greedy search across 8 priority orderings for > 20 groups
    best_candidate: tuple[float, list[int], list[int]] | None = None
    for attempt in range(8):
        attempt_rng = np.random.default_rng(random_state + 1013 * attempt)
        if attempt == 0:
            priority = {g: float(attempt_rng.random()) for g in range(n_groups)}
            prefer_smallest = True
        elif attempt == 1:
            priority = {g: float(group_sizes[g]) + 1e-6 * float(attempt_rng.random()) for g in range(n_groups)}
            prefer_smallest = True
        elif attempt == 2:
            priority = {g: -float(group_sizes[g]) + 1e-6 * float(attempt_rng.random()) for g in range(n_groups)}
            prefer_smallest = False
        else:
            priority = {g: float(attempt_rng.random()) for g in range(n_groups)}
            prefer_smallest = (attempt % 2 == 0)

        cand = _greedy_classification_group_candidate(
            groups=groups,
            group_label_counts=group_label_counts,
            class_to_groups=class_to_groups,
            global_labels=global_labels,
            target_class_test=target_class_test,
            target_n_test=target_n_test,
            n_rows=n_rows,
            group_priority=priority,
            prefer_smallest=prefer_smallest,
        )
        if cand is not None:
            tr_pos, te_pos = cand
            dev = abs((len(te_pos) / n_rows) - test_size)
            if best_candidate is None or dev < best_candidate[0] - _DEVIATION_EPS:
                best_candidate = (dev, tr_pos, te_pos)

    if best_candidate is None:
        raise ValidationError(
            f"Heuristic duplicate-aware group search across {n_groups} predictor groups could not "
            "place every class in both train (>= 4 rows) and test (>= 2 rows). Note: for >20 "
            "groups this reflects a heuristic search limit rather than proven mathematical "
            "infeasibility; adjust test_size, random_state, or use duplicate_policy='deduplicate'."
        )

    best_dev, best_tr_pos, best_te_pos = best_candidate
    best_frac = len(best_te_pos) / n_rows
    if best_dev > max_split_deviation + _DEVIATION_EPS:
        raise ValidationError(
            f"Heuristic duplicate-aware group search across {n_groups} predictor groups did not "
            f"find a class-covering split within max_split_deviation={max_split_deviation:.1%} "
            f"(requested {test_size:.1%}, best candidate achieved {best_frac:.1%} "
            f"[{len(best_te_pos)} rows], deviation {best_dev:.1%}). Note: for >20 groups this "
            "reflects a heuristic search limit rather than proven mathematical infeasibility; "
            "adjust test_size, max_split_deviation, random_state, or use duplicate_policy='deduplicate'."
        )

    return best_tr_pos, best_te_pos, duplicate_predictor_rows


def train_baseline_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    model_name: str,
    task_type: TaskType | None = None,
    test_size: float = 0.2,
    n_estimators: int = 80,
    max_depth: int | None = 8,
    max_categories: int = 20,
    max_encoded_features: int = 500,
    winsorize_iqr_in_fold: bool = False,
    iqr_multiplier: float = 1.5,
    duplicate_policy: DuplicatePolicy = "group",
    max_split_deviation: float = 0.10,
    random_state: int = 42,
    resource_budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """
    Train a leakage-safe local Scikit-Learn baseline model and return validated metrics,
    split deviation diagnostics, per-class support (classification), warnings, and Plotly figures.
    """
    # Validate dataset and target existence BEFORE calling suggest_task_type (EDA-036)
    validate_dataset_for_eda(df)
    if not isinstance(target_col, str) or target_col not in df.columns:
        raise ValidationError(f"Target column '{target_col}' does not exist in the dataset.")

    # Validate hyperparameters strictly (EDA-035)
    n_est = validate_positive_int(n_estimators, "n_estimators", minimum=1)
    m_depth = (
        None if max_depth is None else validate_positive_int(max_depth, "max_depth", minimum=1)
    )
    max_cat = validate_positive_int(max_categories, "max_categories", minimum=1)
    max_enc = validate_positive_int(max_encoded_features, "max_encoded_features", minimum=1)
    iqr_mult = validate_positive_finite_float(iqr_multiplier, "iqr_multiplier")
    max_dev = validate_positive_finite_float(max_split_deviation, "max_split_deviation")
    if max_dev > 0.5:
        raise ValidationError(
            f"Parameter 'max_split_deviation' must be in (0.0, 0.5] (got {max_dev})."
        )
    seed = validate_positive_int(random_state, "random_state", minimum=0)
    budget = resolve_budget(resource_budget)

    resolved_task: TaskType = (
        task_type if task_type is not None else suggest_task_type(df[target_col]).suggested
    )

    validated = validate_ml_inputs(
        df=df,
        target_col=target_col,
        feature_cols=feature_cols,
        task_type=resolved_task,
        test_size=test_size,
        duplicate_policy=duplicate_policy,
    )

    valid_models_for_task = (
        {"Random Forest Regressor", "Linear Regression"}
        if resolved_task == "regression"
        else {"Random Forest Classifier", "Logistic Regression"}
    )
    if model_name not in valid_models_for_task:
        raise ValidationError(
            f"Model '{model_name}' is incompatible with task_type='{resolved_task}'. "
            f"Choose one of: {sorted(valid_models_for_task)}."
        )

    warnings = list(validated.warnings)
    X_work = validated.X.reset_index(drop=True)
    y_work = validated.y.reset_index(drop=True)
    global_labels = list(validated.global_class_labels)

    # Detect duplicate predictor groups with conflicting targets (EDA-041)
    duplicate_target_conflicts, conflicting_obs = _detect_duplicate_target_conflicts(X_work, y_work)

    duplicate_rows_removed = 0
    if duplicate_policy == "deduplicate":
        if duplicate_target_conflicts > 0:
            raise ValidationError(
                f"Cannot deduplicate predictor rows: {duplicate_target_conflicts} duplicate "
                f"predictor group(s) spanning {conflicting_obs} observation(s) have conflicting "
                f"target values in '{target_col}'. Refusing silent keep-first/drop resolution. "
                "Switch duplicate_policy='group' to preserve observations or resolve target "
                "conflicts upstream."
            )
        keys = compute_row_keys(X_work)
        seen_keys: set[Any] = set()
        keep_pos: list[int] = []
        for idx, k in enumerate(keys):
            if k not in seen_keys:
                seen_keys.add(k)
                keep_pos.append(idx)
        duplicate_rows_removed = len(X_work) - len(keep_pos)
        if duplicate_rows_removed > 0:
            X_work = X_work.iloc[keep_pos].reset_index(drop=True)
            y_work = y_work.iloc[keep_pos].reset_index(drop=True)
            warnings.append(
                f"Duplicate policy 'deduplicate': removed {duplicate_rows_removed} exact duplicate "
                "predictor row(s) with identical target values before splitting to eliminate "
                "train/holdout contamination."
            )
            if len(y_work) < 6:
                raise ValidationError(
                    f"Only {len(y_work)} unique predictor row(s) remain after deduplication; "
                    "at least 6 rows are required."
                )
            if resolved_task == "regression":
                if int(y_work.nunique()) < 2:
                    raise ValidationError(
                        "Target became constant after deduplicating predictor rows."
                    )
            else:
                _, _, global_labels = validate_classification_split_feasibility(y_work, test_size)
    elif duplicate_target_conflicts > 0:
        warnings.append(
            f"Observed {duplicate_target_conflicts} repeated predictor group(s) spanning "
            f"{conflicting_obs} row(s) with differing target values; duplicate_policy='group' "
            "preserved all observations inside the same partition."
        )

    n_total_work = len(X_work)
    requested_n_test = int(math.ceil(round(n_total_work * test_size, 10)))
    min_valid_n_test = 2 if resolved_task == "regression" else max(2, len(global_labels))
    max_valid_n_test = (
        (n_total_work - 4)
        if resolved_task == "regression"
        else min(n_total_work - 4, n_total_work - len(global_labels))
    )
    optimal_integer_n_test, unavoidable_integer_deviation = _select_optimal_integer_test_count(
        n_rows=n_total_work,
        test_size=test_size,
        min_n_test=min_valid_n_test,
        max_n_test=max_valid_n_test,
    )

    if resolved_task == "regression":
        train_idx, test_idx, grouped_dups = _split_regression_grouped(
            X_work,
            test_size=test_size,
            random_state=seed,
            max_split_deviation=max_dev,
        )
        stratified_used = False
    else:
        train_idx, test_idx, grouped_dups = _split_classification_grouped(
            X_work,
            y_work,
            global_labels=global_labels,
            test_size=test_size,
            random_state=seed,
            max_split_deviation=max_dev,
        )
        stratified_used = True

    actual_n_test = len(test_idx)
    actual_test_size = actual_n_test / n_total_work
    test_size_deviation = abs(actual_test_size - float(test_size))
    raw_group_dev = test_size_deviation - unavoidable_integer_deviation
    group_induced_deviation = 0.0 if raw_group_dev <= _DEVIATION_EPS else float(raw_group_dev)

    X_train = X_work.iloc[train_idx].copy()
    X_test = X_work.iloc[test_idx].copy()
    y_train = y_work.iloc[train_idx].copy()
    y_test = y_work.iloc[test_idx].copy()

    # Shared post-split validation gate across ALL split paths (EDA-003, EDA-004, EDA-038, EDA-045)
    overlap_rows, class_support_df, class_support_map = _validate_split_invariants(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        resolved_task=resolved_task,
        global_labels=global_labels,
        requested_test_size=float(test_size),
        actual_test_size=actual_test_size,
        actual_n_test=actual_n_test,
        n_total_work=n_total_work,
        test_size_deviation=test_size_deviation,
        unavoidable_integer_deviation=unavoidable_integer_deviation,
        group_induced_deviation=group_induced_deviation,
        max_split_deviation=max_dev,
    )

    if duplicate_policy == "group" and grouped_dups > 0:
        warnings.append(
            f"Duplicate policy 'group': kept {grouped_dups} repeated predictor row(s) inside "
            "the same partition so identical predictor records never appear in both train and holdout."
        )
    if grouped_dups > 0 and (
        actual_n_test != requested_n_test
        or group_induced_deviation > _DEVIATION_EPS
        or test_size_deviation >= _MEANINGFUL_UNAVOIDABLE_DEVIATION_WARN
    ):
        warnings.append(
            f"Grouped split fraction deviation: requested test_size={test_size:.1%} "
            f"({requested_n_test} rows), achieved {actual_test_size:.1%} "
            f"({actual_n_test}/{n_total_work} rows, total deviation {test_size_deviation:.1%}: "
            f"unavoidable integer deviation {unavoidable_integer_deviation:.1%}, "
            f"group-induced deviation {group_induced_deviation:.1%}, tolerance {max_dev:.1%}) "
            "to preserve zero train/test predictor overlap."
        )
    elif test_size_deviation >= _MEANINGFUL_UNAVOIDABLE_DEVIATION_WARN:
        warnings.append(
            f"Unavoidable split fraction deviation (integer discretization): requested "
            f"test_size={test_size:.1%}, closest valid integer holdout is "
            f"{actual_n_test}/{n_total_work} rows ({actual_test_size:.1%}, total deviation "
            f"{test_size_deviation:.1%}: unavoidable integer deviation "
            f"{unavoidable_integer_deviation:.1%}, group-induced deviation 0.0%, "
            f"tolerance {max_dev:.1%})."
        )

    # EDA-026: project the full preprocess + fit + predict allocation before any matrix exists.
    resource_estimate = enforce_allocation_budget(
        estimate_fit_allocation(
            model_name,
            int(len(X_train)),
            int(len(X_test)),
            project_encoded_width(X_train, max_cat),
            n_estimators=n_est,
            max_depth=m_depth,
            n_classes=len(global_labels) if resolved_task == "classification" and global_labels else 1,
            n_jobs=-1 if model_name.startswith("Random Forest") else 1,
            budget=budget,
            context="Baseline ML Sandbox",
        )
    )

    preprocessor = LeakageSafePreprocessor(
        max_categories=max_cat,
        winsorize_iqr=winsorize_iqr_in_fold,
        iqr_multiplier=iqr_mult,
        max_encoded_features=max_enc,
        resource_budget=budget,
    )

    if model_name == "Random Forest Regressor":
        estimator = RandomForestRegressor(
            n_estimators=n_est,
            max_depth=m_depth,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "Linear Regression":
        estimator = LinearRegression()
    elif model_name == "Random Forest Classifier":
        estimator = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=m_depth,
            random_state=seed,
            n_jobs=-1,
        )
    else:
        estimator = LogisticRegression(max_iter=1000, random_state=seed)

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", estimator),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    fitted_prep: LeakageSafePreprocessor = pipeline.named_steps["prep"]
    if fitted_prep.dropped_all_null_:
        warnings.append(
            f"Dropped all-null training feature(s): {fitted_prep.dropped_all_null_}."
        )
    if fitted_prep.dropped_constant_:
        warnings.append(
            f"Dropped zero-variance constant training feature(s): {fitted_prep.dropped_constant_}."
        )
    if fitted_prep.high_cardinality_capped_:
        capped_desc = ", ".join(
            f"{col} ({cnt} rare levels grouped)"
            for col, cnt in fitted_prep.high_cardinality_capped_.items()
        )
        warnings.append(f"High-cardinality protection applied on train split: {capped_desc}.")

    feature_names = list(fitted_prep.get_feature_names_out())
    model_step = pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        raw_imp = np.asarray(model_step.feature_importances_, dtype=float)
    elif hasattr(model_step, "coef_"):
        coef = np.asarray(model_step.coef_, dtype=float)
        raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        raw_imp = np.zeros(len(feature_names), dtype=float)

    imp_sum = float(raw_imp.sum())
    norm_imp = raw_imp / imp_sum if (imp_sum > 0.0 and math.isfinite(imp_sum)) else np.zeros_like(raw_imp)

    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": norm_imp})
        .sort_values("Importance", ascending=True)
        .tail(15)
    )
    importance_fig = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance (Normalized)",
        color_discrete_sequence=["#1D4ED8"],
    )
    importance_fig.update_layout(
        template="plotly_white",
        xaxis_tickformat=".0%",
        margin=dict(l=40, r=30, t=55, b=40),
        height=420,
    )

    numeric_metrics: dict[str, float | None] = {}
    if resolved_task == "regression":
        y_test_arr = np.asarray(y_test, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        if not (np.all(np.isfinite(y_test_arr)) and np.all(np.isfinite(y_pred_arr))):
            raise ValidationError(
                "Model predictions or holdout target values became non-finite during evaluation."
            )

        with np.errstate(over="ignore", invalid="ignore"):
            rmse_cand = float(root_mean_squared_error(y_test_arr, y_pred_arr))
            mae_cand = float(mean_absolute_error(y_test_arr, y_pred_arr))

        rmse_val: float | None = rmse_cand if math.isfinite(rmse_cand) else None
        mae_val: float | None = mae_cand if math.isfinite(mae_cand) else None
        rmse_display = f"{rmse_val:,.3f}" if rmse_val is not None else "N/A (overflow)"
        mae_display = f"{mae_val:,.3f}" if mae_val is not None else "N/A (overflow)"
        if rmse_val is None or mae_val is None:
            warnings.append(
                "One or more regression error metrics overflowed float64 range and were marked N/A."
            )

        # Direct element-equality constant holdout R² guard (EDA-031) + overflow guard (EDA-040)
        if is_constant_finite_array(y_test_arr):
            r2_val: float | None = None
            r2_display = "N/A (constant holdout target)"
            warnings.append(
                "R² Score is undefined because all holdout target values are identical "
                "(zero target variance in test split). Inspect MAE and RMSE or adjust test_size/seed."
            )
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                y_mean = float(np.mean(y_test_arr))
                ss_tot = float(np.sum((y_test_arr - y_mean) ** 2))
                ss_res = float(np.sum((y_test_arr - y_pred_arr) ** 2))
            if ss_tot == 0.0:
                r2_val = None
                r2_display = "N/A (zero holdout variance)"
                warnings.append(
                    "R² Score is undefined because holdout target sum-of-squares is zero."
                )
            elif not (math.isfinite(ss_tot) and math.isfinite(ss_res)):
                r2_val = None
                r2_display = "N/A (numerical overflow)"
                warnings.append(
                    "R² Score is unavailable because squared error terms overflowed float64 range."
                )
            else:
                r2_cand = float(r2_score(y_test_arr, y_pred_arr, force_finite=False))
                if math.isfinite(r2_cand):
                    r2_val = r2_cand
                    r2_display = f"{r2_val:.4f}"
                else:
                    r2_val = None
                    r2_display = "N/A (non-finite R²)"
                    warnings.append(
                        "R² Score produced a non-finite value and was marked unavailable."
                    )

        metrics = {
            "R² Score": r2_display,
            "RMSE": rmse_display,
            "MAE": mae_display,
        }
        numeric_metrics = {
            "r2": r2_val,
            "rmse": rmse_val,
            "mae": mae_val,
        }

        eval_fig = px.scatter(
            x=y_test_arr,
            y=y_pred_arr,
            labels={"x": f"Actual {target_col}", "y": f"Predicted {target_col}"},
            title="Actual vs. Predicted (Holdout Set)",
            color_discrete_sequence=["#1D4ED8"],
            opacity=0.8,
        )
        min_v = float(min(np.min(y_test_arr), np.min(y_pred_arr)))
        max_v = float(max(np.max(y_test_arr), np.max(y_pred_arr)))
        eval_fig.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#0F172A", dash="dash", width=2),
            )
        )
        eval_fig.update_layout(
            template="plotly_white",
            margin=dict(l=40, r=30, t=55, b=40),
            height=420,
        )
    else:
        # Single explicit global class-label scope for all classification metrics (EDA-004)
        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(
            f1_score(y_test, y_pred, labels=global_labels, average="macro", zero_division=0)
        )
        prec = float(
            precision_score(
                y_test, y_pred, labels=global_labels, average="macro", zero_division=0
            )
        )
        rec = float(
            recall_score(y_test, y_pred, labels=global_labels, average="macro", zero_division=0)
        )
        metrics = {
            "Accuracy": f"{acc * 100:.1f}%",
            "Macro F1": f"{f1:.3f}",
            "Precision": f"{prec:.3f}",
            "Recall": f"{rec:.3f}",
        }
        numeric_metrics = {
            "accuracy": acc,
            "macro_f1": f1,
            "precision": prec,
            "recall": rec,
        }

        cm = confusion_matrix(y_test, y_pred, labels=global_labels)
        eval_fig = px.imshow(
            cm,
            x=global_labels,
            y=global_labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "Actual"},
            title="Confusion Matrix (Holdout Set — Global Class Scope)",
        )
        eval_fig.update_layout(
            template="plotly_white",
            margin=dict(l=40, r=30, t=55, b=40),
            height=420,
        )

    return {
        "task_type": resolved_task,
        "model_name": model_name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "requested_test_size": float(test_size),
        "actual_test_size": actual_test_size,
        "requested_n_test": requested_n_test,
        "optimal_integer_n_test": optimal_integer_n_test,
        "actual_n_test": actual_n_test,
        "test_size_deviation": test_size_deviation,
        "unavoidable_integer_deviation": unavoidable_integer_deviation,
        "group_induced_deviation": group_induced_deviation,
        "max_split_deviation": max_dev,
        "stratified": stratified_used,
        "duplicate_policy": duplicate_policy,
        "duplicate_rows_removed": duplicate_rows_removed,
        "duplicate_target_conflicts": duplicate_target_conflicts,
        "train_test_predictor_overlap": overlap_rows,
        "dropped_target_rows": validated.dropped_target_rows,
        "dropped_features": fitted_prep.dropped_columns_,
        "encoded_feature_count": len(feature_names),
        "resource_estimate": resource_estimate.to_dict(),
        "global_class_labels": global_labels,
        "class_support": class_support_df,
        "class_support_map": class_support_map,
        "warnings": warnings,
        "metrics": metrics,
        "numeric_metrics": numeric_metrics,
        "pipeline": pipeline,
        "importance_fig": importance_fig,
        "evaluation_fig": eval_fig,
    }
