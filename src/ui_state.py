"""
Presentation-layer widget-state lifecycle for the Model Evaluation Laboratory (EDA-079 / EDA-M05).

Streamlit keeps keyed widget values in `st.session_state` across reruns. When the *original*
dataset is replaced (a different content-based `DatasetIdentity.session_key`, from an upload or a
built-in sample), the laboratory's dataset-dependent selections (target, task type, predictors,
model list, baseline, diagnostics/holdout/history selections) and its evaluation-plan settings
(folds, holdout fraction, duplicate policy, deviation tolerance, split seed) no longer describe
the new dataset. This module (1) scopes those widgets' keys to the dataset identity with `lab_widget_key()`, so a
replacement creates *new* widgets, and (2) removes the stale keys of the previous dataset so the
next render derives fresh, valid defaults from the newly loaded dataset.

Why scoping is required (found in EDA-M05 browser verification): deleting a widget's key resets the
server-side value, but a real browser keeps the existing frontend widget (same key, same identity)
and keeps *displaying* the previous dataset's selection, which it may send back on the next
interaction. A new key gives the widget a new identity, so the frontend must render it afresh with
the new defaults. Streamlit's headless `AppTest` has no frontend state and cannot show this.

Policy
------
- Reset on actual replacement only: identical-content reloads keep the same `session_key` and
  nothing is touched. Exploratory cleaning never changes the original dataset identity, so it
  never triggers a reset.
- Dataset-agnostic model preferences (`m04_rf_n`, `m04_rf_d`, `m04_cats`, `m04_iqr`) are always
  valid for any dataset and are preserved as intentional configuration.
- Pure function over a mutable mapping: no Streamlit import, no model training, and no change to
  the transformation engine or experiment ledger.
"""

from __future__ import annotations

import hashlib
from typing import Any, MutableMapping

M04_WIDGET_DATASET_KEY = "m04_widget_dataset_key"
M04_SCOPE_SEPARATOR = "@"

#: Selections whose valid values depend on the loaded dataset's columns, target or task.
M04_DATASET_BOUND_KEYS: tuple[str, ...] = (
    "m04_target",
    "m04_task",
    "m04_features",
    "m04_models",
    "m04_base",
    "m04_diag_model",
    "m04_holdout_model",
    "m04_hist_select",
)
#: Evaluation-plan settings: an evaluation plan is dataset-specific, so these return to defaults.
M04_PLAN_KEYS: tuple[str, ...] = (
    "m04_k",
    "m04_holdout",
    "m04_dup",
    "m04_dev",
    "m04_seed",
)
#: Dataset-agnostic estimator preferences preserved across replacement.
M04_PRESERVED_KEYS: tuple[str, ...] = (
    "m04_rf_n",
    "m04_rf_d",
    "m04_cats",
    "m04_iqr",
)


def lab_widget_key(base: str, dataset_session_key: str) -> str:
    """
    Dataset-scoped Streamlit widget key for a dataset-bound or plan setting, e.g.
    `m04_target@3f2a9c1b07de`. Identical datasets map to the identical key (state is kept); a different
    dataset maps to a different key (a new widget). Preserved preference keys are never scoped.
    """
    if base not in M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS:
        raise ValueError(f"{base!r} is not a dataset-scoped laboratory widget key.")
    if not isinstance(dataset_session_key, str) or not dataset_session_key:
        raise ValueError("dataset_session_key must be a non-empty string.")
    scope = hashlib.sha256(dataset_session_key.encode("utf-8")).hexdigest()[:12]
    return f"{base}{M04_SCOPE_SEPARATOR}{scope}"


def _scoped_base(key: Any) -> str | None:
    if not isinstance(key, str):
        return None
    base = key.split(M04_SCOPE_SEPARATOR, 1)[0]
    return base if base in M04_DATASET_BOUND_KEYS + M04_PLAN_KEYS else None


def reconcile_lab_widget_state(state: MutableMapping[str, Any], dataset_session_key: str) -> tuple[str, ...]:
    """
    Bind laboratory widget state to `dataset_session_key`. On the first call for a session the key
    is recorded; when it later changes, every dataset-bound and plan key present in `state`, whether
    unscoped (`m04_seed`) or scoped to any dataset (`m04_seed@…`), is removed, and the sorted base
    names of the removed keys are returned. Returns `()` when nothing was reset.
    Must be called before the laboratory widgets are instantiated in a script run.
    """
    if not isinstance(dataset_session_key, str) or not dataset_session_key:
        raise ValueError("dataset_session_key must be a non-empty string.")
    previous = state.get(M04_WIDGET_DATASET_KEY)
    if previous == dataset_session_key:
        return ()
    removed: set[str] = set()
    if previous is not None:
        for key in [k for k in list(state.keys()) if _scoped_base(k) is not None]:
            removed.add(_scoped_base(key))  # type: ignore[arg-type]
            del state[key]
    state[M04_WIDGET_DATASET_KEY] = dataset_session_key
    return tuple(sorted(removed))
