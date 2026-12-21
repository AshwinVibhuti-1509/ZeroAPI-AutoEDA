"""
Conservative preflight memory budget for encoded ML feature matrices (EDA-026 / EDA-M05).

Why this exists
---------------
`LeakageSafePreprocessor` already caps the *encoded width* (`max_encoded_features`), but memory
use is the product of width AND observation count, multiplied by dtype sizes and by the number of
intermediate copies scikit-learn makes. A 500-column limit is harmless at 1,000 rows and can be
dangerous at 5,000,000 rows. This module projects the allocation of one leakage-safe
fit/transform/estimate cycle BEFORE any expensive matrix is materialised and rejects
configurations whose projection exceeds a configurable budget.

What it never does
------------------
- It never truncates rows, drops predictors, lowers `max_categories`, shrinks forests, or
  otherwise alters the accepted evaluation plan or model configuration. It only accepts or rejects.
- It never fits anything. Width projection counts distinct values on the frame it is given
  purely to bound resources; no learned statistic flows into any model (no global preprocessing).

Accuracy disclaimer
-------------------
The projection is a deliberately conservative *estimate* of the dominant array allocations made by
the supported code paths (pandas column extraction, the numeric and categorical pipelines,
`OneHotEncoder`, `ColumnTransformer` stacking, and estimator-internal copies). It is NOT a
guarantee of exact process memory: the Python interpreter, imported libraries, allocator
fragmentation, BLAS/OpenMP thread buffers and the source DataFrame itself are outside the estimate.
A safety multiplier (`safety_margin`, default 1.25) is applied to absorb part of that uncertainty.

Model of one fit/eval cycle (bytes)
-----------------------------------
Let n = rows, p_num = numeric inputs, p_cat = categorical inputs, w_cat = projected one-hot width,
W = p_num + w_cat. Constants are module-level and named below.

encoded matrix
  representation follows `ColumnTransformer(sparse_threshold=0.3)` exactly:
  density = (p_num + p_cat) / W ; sparse iff a categorical block exists and density < 0.3
  dense : n * W * 8
  sparse: (n * (p_num + p_cat)) * (8 data + 8 index) + (n + 1) * 8 indptr
transform intermediates (alive during one preprocessing call; phase-specific)
  numeric     : n * p_num * 8 * NUMERIC_{FIT,TRANSFORM}_LIVE_COPIES   (fit_transform: 8, transform: 4)
  categorical : n * p_cat * (token_bytes + 8 * CATEGORICAL_POINTER_ARRAYS + OHE_CODE_BYTES_PER_CELL)
  stacking    : sparse -> SPARSE_STACK_FACTOR * sparse bytes ; dense -> one dense copy
estimator overhead (fit on n_train rows; see `estimator_overhead_bytes`)
peak = enc(n_train) + enc(n_eval)
       + max(intermediates_fit(n_train), intermediates_transform(n_eval), estimator_overhead + model_storage)

Calibration (EDA-M05, tracemalloc on Python 3.12 / NumPy 2.5 / pandas 2.3 / scikit-learn 1.10):
numeric `transform` peaked at 3.3-4.8 float64 copies (incl. output) and `fit_transform` at
6.5-8.7 copies; categorical cells peaked at 88-121 bytes. The constants below exceed every
observed value; see tests/test_resource_budget.py and docs/EDA-M05-ARCHITECTURE.md.
projected = ceil(peak * safety_margin)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
import os
from typing import Any, Literal, Mapping

import pandas as pd

from src.stats_core import (
    canonical_cell_key,
    is_true_numeric_series,
)
from src.validation import ValidationError

RESOURCE_BUDGET_POLICY_VERSION = 1

MIB = 1024 * 1024
GIB = 1024 * MIB

#: Default projected-peak ceiling for one fit/eval cycle. Deliberately well below the memory of a
#: typical 8-16 GiB workstation so that the Streamlit process, the browser and the OS keep headroom.
DEFAULT_MAX_PROJECTED_BYTES = 2 * GIB
#: Bounds accepted for an explicit budget (16 MiB .. 1 TiB).
MIN_BUDGET_BYTES = 16 * MIB
MAX_BUDGET_BYTES = 1024 * GIB
DEFAULT_SAFETY_MARGIN = 1.25
MAX_SAFETY_MARGIN = 10.0
#: Optional override, in MiB, read only when no explicit budget is supplied.
BUDGET_ENV_VAR = "ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB"

BYTES_FLOAT64 = 8
BYTES_FLOAT32 = 4
#: scipy may use int32 indices; int64 is assumed so that the estimate stays conservative.
BYTES_SPARSE_INDEX = 8
BYTES_POINTER = 8
#: CPython `str` header (~49 B) plus a short typed prefix such as "str:"; floor per categorical token.
MIN_TOKEN_STRING_BYTES = 64
#: Typed-prefix allowance added to the observed average value size (e.g. "datetime:" + slack).
TOKEN_PREFIX_BYTES = 16
#: Numeric pipeline float64 copies alive at once, excluding the encoded output: `transform` holds the
#: extracted sub-frame, `pd.to_numeric` frame, its NumPy copy and a step output (4); `fit_transform`
#: additionally holds fit-time statistics copies and the ColumnTransformer's internal fit output (8).
NUMERIC_TRANSFORM_LIVE_COPIES = 4
NUMERIC_FIT_LIVE_COPIES = 8
#: Categorical pipeline object arrays besides the token array: grouper input copy, grouper output,
#: most-frequent imputer output.
CATEGORICAL_POINTER_ARRAYS = 3
#: OneHotEncoder integer codes (int64) + boolean known-category mask per categorical cell.
OHE_CODE_BYTES_PER_CELL = 9
#: COO/CSR intermediate created while sparse blocks are stacked or converted.
SPARSE_STACK_FACTOR = 2
#: Must equal `ColumnTransformer(sparse_threshold=...)` in `LeakageSafePreprocessor`.
SKLEARN_SPARSE_THRESHOLD = 0.3
#: Conservative bytes per stored tree node: sklearn `Node` struct (~64 B incl. padding).
TREE_NODE_BYTES = 64
#: Per concurrent tree builder per training row: sample indices (8) + feature values (4)
#: + sample weights (8) + bootstrap counts (8) + slack (4).
TREE_BUILDER_BYTES_PER_ROW = 32
#: Linear / logistic solvers: number of n x K float64 work vectors (gradient, loss, predictions...).
LINEAR_SOLVER_WORK_VECTORS = 4

Representation = Literal["dense", "sparse"]
Phase = Literal["fit", "transform"]

DUMMY_MODEL_PREFIX = "Dummy "
RANDOM_FOREST_MODELS = frozenset({"Random Forest Regressor", "Random Forest Classifier"})
LINEAR_REGRESSION_MODELS = frozenset({"Linear Regression"})
LOGISTIC_MODELS = frozenset({"Logistic Regression"})


def _format_mib(num_bytes: float) -> str:
    return f"{num_bytes / MIB:,.1f} MiB"


def _validate_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValidationError(f"Resource estimate input '{name}' must be a non-negative integer.")
    if value < 0:
        raise ValidationError(f"Resource estimate input '{name}' must be >= 0 (got {value}).")
    return int(value)


@dataclass(frozen=True)
class ResourceBudget:
    """Validated memory budget for one leakage-safe fit/eval cycle."""

    max_projected_bytes: int = DEFAULT_MAX_PROJECTED_BYTES
    safety_margin: float = DEFAULT_SAFETY_MARGIN
    source: str = "default"

    def __post_init__(self) -> None:
        mpb = self.max_projected_bytes
        if isinstance(mpb, bool) or not isinstance(mpb, int):
            raise ValidationError(
                "Resource budget 'max_projected_bytes' must be an integer number of bytes "
                f"(got {type(mpb).__name__})."
            )
        if not MIN_BUDGET_BYTES <= mpb <= MAX_BUDGET_BYTES:
            raise ValidationError(
                f"Resource budget 'max_projected_bytes' must be between {_format_mib(MIN_BUDGET_BYTES)} "
                f"and {_format_mib(MAX_BUDGET_BYTES)} (got {mpb} bytes)."
            )
        margin = self.safety_margin
        if isinstance(margin, bool) or not isinstance(margin, (int, float)):
            raise ValidationError("Resource budget 'safety_margin' must be a finite number >= 1.0.")
        if not math.isfinite(float(margin)) or not 1.0 <= float(margin) <= MAX_SAFETY_MARGIN:
            raise ValidationError(
                f"Resource budget 'safety_margin' must be finite and within [1.0, {MAX_SAFETY_MARGIN}] "
                f"(got {margin!r})."
            )
        if not isinstance(self.source, str) or not self.source:
            raise ValidationError("Resource budget 'source' must be a non-empty string.")

    @classmethod
    def from_mib(cls, mib: int, *, safety_margin: float = DEFAULT_SAFETY_MARGIN, source: str = "explicit") -> "ResourceBudget":
        if isinstance(mib, bool) or not isinstance(mib, int):
            raise ValidationError(f"Resource budget in MiB must be an integer (got {mib!r}).")
        return cls(max_projected_bytes=mib * MIB, safety_margin=safety_margin, source=source)

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "ResourceBudget":
        """Return the default budget, or the `ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB` override if set."""
        env = os.environ if environ is None else environ
        raw = env.get(BUDGET_ENV_VAR)
        if raw is None or raw.strip() == "":
            return cls()
        text = raw.strip()
        if not text.isdigit():
            raise ValidationError(
                f"Environment variable {BUDGET_ENV_VAR}={raw!r} is invalid: expected a whole number of "
                f"MiB between {MIN_BUDGET_BYTES // MIB} and {MAX_BUDGET_BYTES // MIB}. Unset it to use the "
                f"default of {DEFAULT_MAX_PROJECTED_BYTES // MIB} MiB."
            )
        return cls.from_mib(int(text), source=f"environment:{BUDGET_ENV_VAR}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": RESOURCE_BUDGET_POLICY_VERSION,
            "max_projected_bytes": self.max_projected_bytes,
            "max_projected_mib": round(self.max_projected_bytes / MIB, 1),
            "safety_margin": float(self.safety_margin),
            "source": self.source,
        }


def resolve_budget(budget: ResourceBudget | None) -> ResourceBudget:
    if budget is None:
        return ResourceBudget.from_environment()
    if not isinstance(budget, ResourceBudget):
        raise ValidationError(
            f"resource_budget must be a ResourceBudget instance or None (got {type(budget).__name__})."
        )
    return budget


@dataclass(frozen=True)
class EncodedWidthProjection:
    """Upper-bound description of the encoded design matrix."""

    n_numeric: int
    n_categorical_inputs: int
    categorical_width: int
    token_bytes_per_cell: float = float(MIN_TOKEN_STRING_BYTES + BYTES_POINTER)

    def __post_init__(self) -> None:
        _validate_nonnegative_int(self.n_numeric, "n_numeric")
        _validate_nonnegative_int(self.n_categorical_inputs, "n_categorical_inputs")
        _validate_nonnegative_int(self.categorical_width, "categorical_width")
        if self.categorical_width < self.n_categorical_inputs:
            raise ValidationError("categorical_width cannot be smaller than n_categorical_inputs.")
        if not math.isfinite(self.token_bytes_per_cell) or self.token_bytes_per_cell <= 0:
            raise ValidationError("token_bytes_per_cell must be a positive finite number.")

    @property
    def total_width(self) -> int:
        return self.n_numeric + self.categorical_width

    @property
    def density(self) -> float:
        if self.total_width == 0:
            return 1.0
        return (self.n_numeric + self.n_categorical_inputs) / self.total_width

    @property
    def representation(self) -> Representation:
        if self.n_categorical_inputs > 0 and self.density < SKLEARN_SPARSE_THRESHOLD:
            return "sparse"
        return "dense"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_numeric": self.n_numeric,
            "n_categorical_inputs": self.n_categorical_inputs,
            "categorical_width": self.categorical_width,
            "total_width": self.total_width,
            "density": round(self.density, 6),
            "representation": self.representation,
            "token_bytes_per_cell": round(self.token_bytes_per_cell, 2),
        }


def estimate_token_bytes_per_cell(frame: pd.DataFrame) -> float:
    """Average bytes of one typed categorical token + its pointer, from the frame's deep memory use."""
    n_cells = int(frame.shape[0]) * int(frame.shape[1])
    if n_cells == 0:
        return float(MIN_TOKEN_STRING_BYTES + BYTES_POINTER)
    deep = float(frame.memory_usage(deep=True, index=False).sum())
    avg_value = deep / n_cells
    return float(max(MIN_TOKEN_STRING_BYTES, avg_value + TOKEN_PREFIX_BYTES) + BYTES_POINTER)


def project_encoded_width(
    X: pd.DataFrame,
    max_categories: int,
) -> EncodedWidthProjection:
    """
    Upper-bound the encoded width of `X` under `LeakageSafePreprocessor(max_categories=...)` without
    fitting. Numeric columns contribute 1; categorical columns contribute min(distinct, max_categories+1).
    Columns that a fit would drop (all-null / constant) are still counted, keeping the bound conservative.
    Computed on a superset of any training subset, the result upper-bounds every fold's width.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValidationError("project_encoded_width requires a pandas DataFrame.")
    if isinstance(max_categories, bool) or not isinstance(max_categories, int) or max_categories < 1:
        raise ValidationError("max_categories must be an integer >= 1.")
    n_num = 0
    cat_cols: list[Any] = []
    cat_width = 0
    for col in X.columns:
        series = X[col]
        if is_true_numeric_series(series):
            n_num += 1
            continue
        cat_cols.append(col)
        non_null = series.dropna()
        n_unique = int(non_null.map(canonical_cell_key).nunique()) if not non_null.empty else 1
        cat_width += min(max(n_unique, 1), max_categories + 1)
    token_bytes = (
        estimate_token_bytes_per_cell(X[cat_cols]) if cat_cols else float(MIN_TOKEN_STRING_BYTES + BYTES_POINTER)
    )
    return EncodedWidthProjection(
        n_numeric=n_num,
        n_categorical_inputs=len(cat_cols),
        categorical_width=cat_width,
        token_bytes_per_cell=token_bytes,
    )


def encoded_matrix_bytes(n_rows: int, proj: EncodedWidthProjection) -> int:
    n = _validate_nonnegative_int(n_rows, "n_rows")
    if proj.representation == "dense":
        return n * proj.total_width * BYTES_FLOAT64
    stored = n * (proj.n_numeric + proj.n_categorical_inputs)
    return stored * (BYTES_FLOAT64 + BYTES_SPARSE_INDEX) + (n + 1) * BYTES_SPARSE_INDEX


def transform_intermediate_bytes(n_rows: int, proj: EncodedWidthProjection, phase: Phase = "transform") -> int:
    n = _validate_nonnegative_int(n_rows, "n_rows")
    if phase not in ("fit", "transform"):
        raise ValidationError(f"Unknown preprocessing phase {phase!r}; expected 'fit' or 'transform'.")
    copies = NUMERIC_FIT_LIVE_COPIES if phase == "fit" else NUMERIC_TRANSFORM_LIVE_COPIES
    numeric = n * proj.n_numeric * BYTES_FLOAT64 * copies
    per_cat_cell = proj.token_bytes_per_cell + BYTES_POINTER * CATEGORICAL_POINTER_ARRAYS + OHE_CODE_BYTES_PER_CELL
    categorical = int(math.ceil(n * proj.n_categorical_inputs * per_cat_cell))
    if proj.n_categorical_inputs == 0:
        stacking = 0
    elif proj.representation == "sparse":
        stacking = SPARSE_STACK_FACTOR * encoded_matrix_bytes(n, proj)
    else:
        stacking = encoded_matrix_bytes(n, proj)  # sparse one-hot block densified into a dense copy
    return numeric + categorical + stacking


def _model_kind(model_name: str) -> str:
    if model_name.startswith(DUMMY_MODEL_PREFIX):
        return "dummy"
    if model_name in RANDOM_FOREST_MODELS:
        return "random_forest"
    if model_name in LINEAR_REGRESSION_MODELS:
        return "linear_regression"
    if model_name in LOGISTIC_MODELS:
        return "logistic_regression"
    raise ValidationError(f"No resource model is defined for estimator '{model_name}'.")


def resolve_parallel_workers(n_jobs: int | None, n_estimators: int) -> int:
    if n_jobs is None or n_jobs == 1:
        return 1
    cpus = os.cpu_count() or 1
    workers = cpus if n_jobs < 0 else int(n_jobs)
    return max(1, min(workers, n_estimators))


def estimator_overhead_bytes(
    model_name: str,
    n_train: int,
    n_eval: int,
    proj: EncodedWidthProjection,
    *,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    n_classes: int = 1,
    n_jobs: int | None = 1,
) -> dict[str, int]:
    """
    Estimator-internal allocations beyond the encoded matrices, by component:
    - Linear Regression: dense -> centred copy + least-squares workspace (2 x n*W*8);
      sparse -> one validated copy + LSQR work vectors.
    - Logistic Regression: one validated copy of X + LINEAR_SOLVER_WORK_VECTORS x n*K*8.
    - Random Forest: float32 copy of X (dense Fortran n*W*4 or CSC), per-worker builders
      (TREE_BUILDER_BYTES_PER_ROW x n), stored nodes per tree
      min(2n-1, 2^(depth+1)-1) x (TREE_NODE_BYTES + 8 x value_width), and prediction buffers.
    - Dummy baselines are fitted on an (n, 1) zero stub: n*8 bytes.
    """
    n_tr = _validate_nonnegative_int(n_train, "n_train")
    n_ev = _validate_nonnegative_int(n_eval, "n_eval")
    k = max(1, _validate_nonnegative_int(n_classes, "n_classes"))
    kind = _model_kind(model_name)
    W = proj.total_width
    rep = proj.representation
    enc_tr = encoded_matrix_bytes(n_tr, proj)
    out: dict[str, int] = {}
    if kind == "dummy":
        out["dummy_stub_inputs"] = (n_tr + n_ev) * BYTES_FLOAT64
        return out
    if kind == "linear_regression":
        if rep == "dense":
            out["linear_centred_copy"] = n_tr * W * BYTES_FLOAT64
            out["linear_lstsq_workspace"] = n_tr * W * BYTES_FLOAT64
        else:
            out["linear_validated_copy"] = enc_tr
            out["linear_lsqr_vectors"] = (n_tr + W) * BYTES_FLOAT64 * LINEAR_SOLVER_WORK_VECTORS
        return out
    if kind == "logistic_regression":
        width_k = 1 if k <= 2 else k
        out["logistic_validated_copy"] = enc_tr
        out["logistic_solver_vectors"] = n_tr * width_k * BYTES_FLOAT64 * LINEAR_SOLVER_WORK_VECTORS
        out["logistic_coefficients"] = (W + 1) * width_k * BYTES_FLOAT64
        return out
    # random forest
    n_est = 1 if n_estimators is None else max(1, int(n_estimators))
    workers = resolve_parallel_workers(n_jobs, n_est)
    if rep == "dense":
        out["forest_float32_copy"] = n_tr * W * BYTES_FLOAT32
    else:
        stored = n_tr * (proj.n_numeric + proj.n_categorical_inputs)
        out["forest_float32_copy"] = stored * (BYTES_FLOAT32 + BYTES_SPARSE_INDEX) + (W + 1) * BYTES_SPARSE_INDEX
    out["forest_tree_builders"] = workers * n_tr * TREE_BUILDER_BYTES_PER_ROW
    max_nodes_by_rows = max(1, 2 * n_tr - 1)
    if max_depth is None:
        nodes = max_nodes_by_rows
    else:
        depth = max(1, int(max_depth))
        nodes = max_nodes_by_rows if depth >= 62 else min(max_nodes_by_rows, 2 ** (depth + 1) - 1)
    value_width = k if model_name == "Random Forest Classifier" else 1
    out["forest_tree_storage"] = n_est * nodes * (TREE_NODE_BYTES + BYTES_FLOAT64 * value_width)
    out["forest_prediction_buffers"] = (workers + 1) * n_ev * value_width * BYTES_FLOAT64
    return out


@dataclass(frozen=True)
class AllocationEstimate:
    """Projected peak allocation for one guarded operation."""

    context: str
    operation: str
    n_rows_train: int
    n_rows_eval: int
    width: EncodedWidthProjection
    components: tuple[tuple[str, int], ...]
    raw_peak_bytes: int
    projected_peak_bytes: int
    budget: ResourceBudget = field(default_factory=ResourceBudget)

    @property
    def within_budget(self) -> bool:
        return self.projected_peak_bytes <= self.budget.max_projected_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": RESOURCE_BUDGET_POLICY_VERSION,
            "context": self.context,
            "operation": self.operation,
            "n_rows_train": self.n_rows_train,
            "n_rows_eval": self.n_rows_eval,
            "width": self.width.to_dict(),
            "components": {k: v for k, v in self.components},
            "raw_peak_bytes": self.raw_peak_bytes,
            "projected_peak_bytes": self.projected_peak_bytes,
            "budget": self.budget.to_dict(),
            "within_budget": self.within_budget,
            "disclaimer": (
                "Conservative preflight estimate of dominant array allocations; not a guarantee "
                "of exact process memory."
            ),
        }

    def rejection_message(self) -> str:
        largest = sorted(self.components, key=lambda kv: kv[1], reverse=True)[:3]
        largest_txt = ", ".join(f"{name}={_format_mib(val)}" for name, val in largest)
        return (
            f"Resource budget exceeded ({self.context}): projected peak allocation "
            f"{_format_mib(self.projected_peak_bytes)} (raw {_format_mib(self.raw_peak_bytes)} x safety margin "
            f"{self.budget.safety_margin:g}) exceeds the configured budget of "
            f"{_format_mib(self.budget.max_projected_bytes)} for {self.operation} on "
            f"{self.n_rows_train:,} training / {self.n_rows_eval:,} evaluation rows with "
            f"{self.width.total_width:,} encoded features ({self.width.representation}). "
            f"Largest components: {largest_txt}. Nothing was materialised and no rows or predictors "
            "were dropped. To proceed, select fewer predictors, lower 'max_categories', exclude "
            "high-cardinality columns, use a smaller dataset, choose a lighter estimator, or raise the "
            f"budget via {BUDGET_ENV_VAR} (MiB) if this machine has the memory. This is a preflight "
            "estimate, not an exact measurement of process memory."
        )


def _finish(
    context: str,
    operation: str,
    n_train: int,
    n_eval: int,
    proj: EncodedWidthProjection,
    components: dict[str, int],
    raw_peak: int,
    budget: ResourceBudget,
) -> AllocationEstimate:
    projected = int(math.ceil(raw_peak * float(budget.safety_margin)))
    return AllocationEstimate(
        context=context,
        operation=operation,
        n_rows_train=n_train,
        n_rows_eval=n_eval,
        width=proj,
        components=tuple(components.items()),
        raw_peak_bytes=int(raw_peak),
        projected_peak_bytes=projected,
        budget=budget,
    )


def estimate_transform_allocation(
    n_rows: int,
    proj: EncodedWidthProjection,
    *,
    phase: Phase = "transform",
    budget: ResourceBudget | None = None,
    context: str = "preprocessing transform",
) -> AllocationEstimate:
    """Projected peak of a single `LeakageSafePreprocessor` fit_transform (`phase="fit"`) or transform call."""
    b = resolve_budget(budget)
    n = _validate_nonnegative_int(n_rows, "n_rows")
    comps = {
        "encoded_output": encoded_matrix_bytes(n, proj),
        f"{phase}_intermediates": transform_intermediate_bytes(n, proj, phase),
    }
    op = "preprocessing fit_transform" if phase == "fit" else "preprocessing transform"
    return _finish(context, op, n, 0, proj, comps, sum(comps.values()), b)


def estimate_fit_allocation(
    model_name: str,
    n_train: int,
    n_eval: int,
    proj: EncodedWidthProjection,
    *,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    n_classes: int = 1,
    n_jobs: int | None = 1,
    budget: ResourceBudget | None = None,
    context: str = "model fit",
) -> AllocationEstimate:
    """Projected peak of a preprocess + fit + predict cycle (see module docstring for the model)."""
    b = resolve_budget(budget)
    n_tr = _validate_nonnegative_int(n_train, "n_train")
    n_ev = _validate_nonnegative_int(n_eval, "n_eval")
    est = estimator_overhead_bytes(
        model_name, n_tr, n_ev, proj,
        n_estimators=n_estimators, max_depth=max_depth, n_classes=n_classes, n_jobs=n_jobs,
    )
    if _model_kind(model_name) == "dummy":
        comps = dict(est)
        raw = sum(comps.values())
        return _finish(context, f"fit/predict of '{model_name}'", n_tr, n_ev, proj, comps, raw, b)
    comps = {
        "encoded_train": encoded_matrix_bytes(n_tr, proj),
        "encoded_eval": encoded_matrix_bytes(n_ev, proj),
        "transform_intermediates_peak": max(
            transform_intermediate_bytes(n_tr, proj, "fit"), transform_intermediate_bytes(n_ev, proj, "transform")
        ),
    }
    comps.update(est)
    est_total = sum(est.values())
    raw = comps["encoded_train"] + comps["encoded_eval"] + max(comps["transform_intermediates_peak"], est_total)
    return _finish(context, f"fit/predict of '{model_name}'", n_tr, n_ev, proj, comps, raw, b)


def enforce_allocation_budget(estimate: AllocationEstimate) -> AllocationEstimate:
    """Raise an actionable `ValidationError` if `estimate` exceeds its budget; otherwise return it."""
    if not estimate.within_budget:
        raise ValidationError(estimate.rejection_message())
    return estimate
