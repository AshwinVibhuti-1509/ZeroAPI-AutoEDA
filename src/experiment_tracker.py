"""
Bounded Session-Local Experiment Tracking Ledger (EDA-M04-R2 / v0.5.2-dev)
==========================================================================
Pure Python stdlib experiment tracking (zero scikit-learn, Plotly, Streamlit, or database).

Design guarantees:
- Recursively immutable records (`freeze_value()` -> `MappingProxyType` / `tuple`) and
  defensive deep copies (`unfreeze_value()`) across every public accessor (EDA-072).
- Strict atomic validation on `attach_holdout_evaluation()`: verifies experiment identity,
  matching `plan_fingerprint`, compatible `model_name` & `model_spec_fingerprint`, matching
  dev/holdout sizes, overlap, and coherent status/metrics (EDA-072).
- Cross-experiment reserved-holdout consultation tracking keyed by
  `(original_dataset_fingerprint, holdout_membership_fingerprint)` — survives experiment
  changes and FIFO ledger eviction so repeated holdout reuse is never silently reset (EDA-075).
- Missing current plan/config identity is never treated as fresh (EDA-075).
- Bounded history (`DEFAULT_MAX_EXPERIMENTS = 25`, `MAX_HOLDOUT_EVALUATIONS_PER_EXPERIMENT = 10`).
- Zero `pickle`, `joblib`, `eval`, or executable artifact serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Any, Literal, Mapping, Sequence

from src.dataset_identity import freeze_value, unfreeze_value
from src.evaluation_plan import APP_VERSION, EVALUATION_PROTOCOL_VERSION
from src.stats_core import validate_positive_int
from src.validation import ValidationError

EXPERIMENT_LEDGER_VERSION = 1
DEFAULT_MAX_EXPERIMENTS = 25
MAX_HOLDOUT_EVALUATIONS_PER_EXPERIMENT = 10

ExperimentStatus = Literal["completed", "failed", "partially_failed", "unavailable"]
HoldoutStatus = Literal["not_run", "completed", "failed", "unavailable"]

SUPPORTED_REGRESSION_MODELS: tuple[str, ...] = (
    "Dummy Regressor (Mean)",
    "Dummy Regressor (Median)",
    "Linear Regression",
    "Random Forest Regressor",
)

SUPPORTED_CLASSIFICATION_MODELS: tuple[str, ...] = (
    "Dummy Classifier (Most Frequent)",
    "Dummy Classifier (Prior)",
    "Logistic Regression",
    "Random Forest Classifier",
)

BASELINE_MODEL_NAMES = frozenset({
    "Dummy Regressor (Mean)",
    "Dummy Regressor (Median)",
    "Dummy Classifier (Most Frequent)",
    "Dummy Classifier (Prior)",
})

ALL_SUPPORTED_MODELS = frozenset(SUPPORTED_REGRESSION_MODELS + SUPPORTED_CLASSIFICATION_MODELS)


@dataclass(frozen=True)
class ModelSpec:
    """Validated, immutable candidate or baseline estimator specification."""

    model_name: str
    task_type: Literal["regression", "classification"]
    n_estimators: int | None = None
    max_depth: int | None = None
    max_categories: int = 20
    winsorize_iqr_in_fold: bool = False
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.task_type == "regression":
            if self.model_name not in SUPPORTED_REGRESSION_MODELS:
                raise ValidationError(
                    f"Unsupported regression model '{self.model_name}'. "
                    f"Supported: {list(SUPPORTED_REGRESSION_MODELS)}."
                )
        elif self.task_type == "classification":
            if self.model_name not in SUPPORTED_CLASSIFICATION_MODELS:
                raise ValidationError(
                    f"Unsupported classification model '{self.model_name}'. "
                    f"Supported: {list(SUPPORTED_CLASSIFICATION_MODELS)}."
                )
        else:
            raise ValidationError(f"Unsupported task_type '{self.task_type}'.")

        is_rf = "Random Forest" in self.model_name
        if is_rf:
            n_est = validate_positive_int(
                80 if self.n_estimators is None else self.n_estimators, "n_estimators", minimum=10
            )
            if n_est > 200:
                raise ValidationError(f"n_estimators must be <= 200, got {n_est}.")
            m_dep = validate_positive_int(
                8 if self.max_depth is None else self.max_depth, "max_depth", minimum=2
            )
            if m_dep > 20:
                raise ValidationError(f"max_depth must be <= 20, got {m_dep}.")
        else:
            n_est = None
            m_dep = None

        max_cat = validate_positive_int(self.max_categories, "max_categories", minimum=5)
        if max_cat > 50:
            raise ValidationError(f"max_categories must be <= 50, got {max_cat}.")
        if not isinstance(self.winsorize_iqr_in_fold, bool):
            raise ValidationError("winsorize_iqr_in_fold must be a boolean.")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int) or self.random_state < 0:
            raise ValidationError("random_state must be a non-negative integer.")

        object.__setattr__(self, "n_estimators", n_est)
        object.__setattr__(self, "max_depth", m_dep)
        object.__setattr__(self, "max_categories", max_cat)

    @property
    def is_baseline(self) -> bool:
        return self.model_name in BASELINE_MODEL_NAMES

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "task_type": self.task_type,
            "is_baseline": self.is_baseline,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "max_categories": self.max_categories,
            "winsorize_iqr_in_fold": self.winsorize_iqr_in_fold,
            "random_state": self.random_state,
        }

    def spec_fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_experiment_config_identity(
    original_dataset_fingerprint: str,
    plan_fingerprint: str,
    model_specs: Sequence[ModelSpec],
    designated_baseline: str,
) -> str:
    """Canonical configuration identity excluding incidental timestamps."""
    payload = json.dumps(
        {
            "protocol_version": EVALUATION_PROTOCOL_VERSION,
            "original_dataset_fingerprint": original_dataset_fingerprint,
            "plan_fingerprint": plan_fingerprint,
            "designated_baseline": designated_baseline,
            "model_specs": [m.to_dict() for m in model_specs],
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HoldoutEvaluationRecord:
    """Recursively immutable record of an explicit final reserved-holdout evaluation (EDA-072)."""

    evaluation_index: int
    status: HoldoutStatus
    model_name: str
    model_spec_fingerprint: str
    plan_fingerprint: str
    dev_size: int
    holdout_size: int
    dev_holdout_predictor_overlap: int
    holdout_class_counts: tuple[tuple[str, int], ...] | None
    metrics: Mapping[str, Any] | None
    warnings: tuple[str, ...]
    error_message: str | None = None
    recorded_at_utc: str = ""
    diagnostic_payload: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", freeze_value(self.metrics) if self.metrics is not None else None)
        object.__setattr__(
            self,
            "diagnostic_payload",
            freeze_value(self.diagnostic_payload) if self.diagnostic_payload is not None else None,
        )
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def get_metrics_copy(self) -> dict[str, Any] | None:
        return unfreeze_value(self.metrics) if self.metrics is not None else None

    def get_diagnostic_payload_copy(self) -> dict[str, Any] | None:
        return unfreeze_value(self.diagnostic_payload) if self.diagnostic_payload is not None else None

    def to_public_dict(self) -> dict[str, Any]:
        """Return a deep-copied deterministic dict excluding nondeterministic timestamps and raw plot points."""
        return {
            "evaluation_index": self.evaluation_index,
            "status": self.status,
            "model_name": self.model_name,
            "model_spec_fingerprint": self.model_spec_fingerprint,
            "plan_fingerprint": self.plan_fingerprint,
            "dev_size": self.dev_size,
            "holdout_size": self.holdout_size,
            "dev_holdout_predictor_overlap": self.dev_holdout_predictor_overlap,
            "holdout_class_counts": (
                dict(self.holdout_class_counts) if self.holdout_class_counts is not None else None
            ),
            "metrics": self.get_metrics_copy(),
            "warnings": list(self.warnings),
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class ExperimentRecord:
    """Recursively immutable experiment record stored in the bounded session-local ledger (EDA-072)."""

    experiment_id: str
    config_identity_fingerprint: str
    original_dataset_fingerprint: str
    plan_fingerprint: str
    protocol_version: int
    app_version: str
    dataset_name: str
    target_col: str
    feature_cols: tuple[str, ...]
    task_type: Literal["regression", "classification"]
    status: ExperimentStatus
    designated_baseline: str
    plan_summary: Mapping[str, Any]
    model_specs: tuple[ModelSpec, ...]
    model_results: tuple[Mapping[str, Any], ...]
    holdout_evaluations: tuple[HoldoutEvaluationRecord, ...]
    warnings: tuple[str, ...]
    dependency_versions: Mapping[str, str | None]
    recorded_at_utc: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_cols", tuple(self.feature_cols))
        object.__setattr__(self, "plan_summary", freeze_value(self.plan_summary))
        object.__setattr__(self, "model_specs", tuple(self.model_specs))
        object.__setattr__(self, "model_results", tuple(freeze_value(r) for r in self.model_results))
        object.__setattr__(self, "holdout_evaluations", tuple(self.holdout_evaluations))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "dependency_versions", freeze_value(self.dependency_versions))

    def with_holdout_evaluation(self, holdout_rec: HoldoutEvaluationRecord) -> "ExperimentRecord":
        """Return a new ExperimentRecord appending a bounded holdout evaluation."""
        updated_ho = (self.holdout_evaluations + (holdout_rec,))[-MAX_HOLDOUT_EVALUATIONS_PER_EXPERIMENT:]
        return replace(self, holdout_evaluations=updated_ho)

    def get_model_results_copy(self) -> list[dict[str, Any]]:
        return [unfreeze_value(r) for r in self.model_results]

    def get_plan_summary_copy(self) -> dict[str, Any]:
        return unfreeze_value(self.plan_summary)

    def get_dependency_versions_copy(self) -> dict[str, str | None]:
        return unfreeze_value(self.dependency_versions)


class ExperimentLedger:
    """
    Bounded session-local experiment ledger with recursive immutability (EDA-072),
    strict atomic holdout validation, and cross-experiment holdout consultation accounting (EDA-075).
    """

    def __init__(self, max_experiments: int = DEFAULT_MAX_EXPERIMENTS) -> None:
        self._max_experiments = validate_positive_int(max_experiments, "max_experiments", minimum=1)
        self._records: list[ExperimentRecord] = []
        self._counter: int = 0
        self._active_experiment_id: str | None = None
        # Retained across experiments AND across FIFO eviction (EDA-075)
        self._holdout_consultations: dict[tuple[str, str], dict[str, int]] = {}

    @property
    def max_experiments(self) -> int:
        return self._max_experiments

    @property
    def count(self) -> int:
        return len(self._records)

    def next_experiment_id(self) -> str:
        self._counter += 1
        return f"exp_{self._counter:04d}"

    def get_holdout_consultation_summary(
        self,
        original_dataset_fingerprint: str,
        holdout_membership_fingerprint: str,
    ) -> dict[str, int]:
        """Return cross-experiment holdout consultation counts for a dataset + reserved holdout."""
        key = (original_dataset_fingerprint, holdout_membership_fingerprint)
        counts = self._holdout_consultations.get(key)
        if counts is None:
            return {"attempted": 0, "completed": 0, "failed": 0, "unavailable": 0}
        return dict(counts)

    def _increment_holdout_consultation(
        self,
        original_dataset_fingerprint: str,
        holdout_membership_fingerprint: str,
        status: HoldoutStatus,
    ) -> None:
        key = (original_dataset_fingerprint, holdout_membership_fingerprint)
        bucket = self._holdout_consultations.setdefault(
            key, {"attempted": 0, "completed": 0, "failed": 0, "unavailable": 0}
        )
        bucket["attempted"] += 1
        if status in bucket:
            bucket[status] += 1

    def record_experiment(self, record: ExperimentRecord) -> ExperimentRecord:
        if not isinstance(record, ExperimentRecord):
            raise ValidationError("record must be an ExperimentRecord instance.")
        if any(r.experiment_id == record.experiment_id for r in self._records):
            raise ValidationError(f"Duplicate experiment_id '{record.experiment_id}' already exists in ledger.")
        # ExperimentRecord.__post_init__ already recursively froze all nested structures
        self._records.append(record)
        if len(self._records) > self._max_experiments:
            evicted = self._records.pop(0)
            if self._active_experiment_id == evicted.experiment_id:
                self._active_experiment_id = self._records[-1].experiment_id if self._records else None
        self._active_experiment_id = record.experiment_id
        return record

    def attach_holdout_evaluation(
        self,
        experiment_id: str,
        holdout_rec: HoldoutEvaluationRecord,
    ) -> ExperimentRecord:
        """
        Atomically validate and attach a HoldoutEvaluationRecord to an existing ExperimentRecord (EDA-072).
        Updates persistent cross-experiment holdout consultation counts (EDA-075).
        """
        if not isinstance(holdout_rec, HoldoutEvaluationRecord):
            raise ValidationError("holdout_rec must be a HoldoutEvaluationRecord instance.")

        target_idx: int | None = None
        for idx, rec in enumerate(self._records):
            if rec.experiment_id == experiment_id:
                target_idx = idx
                break
        if target_idx is None:
            raise ValidationError(f"Experiment '{experiment_id}' not found in ledger.")

        existing = self._records[target_idx]
        if holdout_rec.plan_fingerprint != existing.plan_fingerprint:
            raise ValidationError(
                "Incompatible holdout evaluation: plan_fingerprint does not match the experiment's EvaluationPlan."
            )

        matching_specs = [
            sp
            for sp in existing.model_specs
            if sp.model_name == holdout_rec.model_name
            and sp.spec_fingerprint() == holdout_rec.model_spec_fingerprint
        ]
        if not matching_specs:
            raise ValidationError(
                f"Incompatible holdout evaluation: model '{holdout_rec.model_name}' "
                f"(spec FP {holdout_rec.model_spec_fingerprint[:12]}) does not match any model in experiment '{experiment_id}'."
            )

        ps = existing.plan_summary
        exp_dev = ps.get("dev_row_count")
        exp_ho = ps.get("holdout_row_count")
        if exp_dev is not None and holdout_rec.dev_size != exp_dev:
            raise ValidationError(
                f"Holdout evaluation dev_size ({holdout_rec.dev_size}) contradicts plan dev_row_count ({exp_dev})."
            )
        if exp_ho is not None and holdout_rec.holdout_size != exp_ho:
            raise ValidationError(
                f"Holdout evaluation holdout_size ({holdout_rec.holdout_size}) contradicts plan holdout_row_count ({exp_ho})."
            )
        if holdout_rec.status not in ("completed", "failed", "unavailable"):
            raise ValidationError(
                f"Unsupported holdout attachment status '{holdout_rec.status}'; expected 'completed', 'failed', or 'unavailable'."
            )

        ho_fp = str(ps.get("holdout_membership_fingerprint") or existing.plan_fingerprint)
        prior_consult = self.get_holdout_consultation_summary(existing.original_dataset_fingerprint, ho_fp)
        expected_eval_idx = prior_consult["attempted"] + 1
        if holdout_rec.evaluation_index != expected_eval_idx:
            raise ValidationError(
                f"Holdout evaluation_index ({holdout_rec.evaluation_index}) contradicts expected session-wide "
                f"consultation sequence ({expected_eval_idx}); duplicate or out-of-order attachment rejected."
            )
        if any(h.evaluation_index == holdout_rec.evaluation_index for h in existing.holdout_evaluations):
            raise ValidationError(
                f"Duplicate holdout evaluation_index ({holdout_rec.evaluation_index}) already attached to '{experiment_id}'."
            )

        if holdout_rec.status == "completed":
            if holdout_rec.dev_holdout_predictor_overlap != 0:
                raise ValidationError(
                    "Completed holdout evaluation cannot have non-zero dev/holdout predictor overlap."
                )
            if holdout_rec.error_message is not None:
                raise ValidationError("Completed holdout evaluation cannot carry an error_message.")
            if not holdout_rec.metrics:
                raise ValidationError("Completed holdout evaluation must include non-empty metrics.")
            m = holdout_rec.metrics
            if m.get("n_evaluated") != holdout_rec.holdout_size:
                raise ValidationError(
                    f"Completed holdout metrics n_evaluated ({m.get('n_evaluated')}) does not match "
                    f"holdout_size ({holdout_rec.holdout_size})."
                )
            if existing.task_type == "regression":
                if "mae" not in m or "rmse" not in m:
                    raise ValidationError("Completed regression holdout metrics must include 'mae' and 'rmse'.")
                rs = m.get("residual_summary")
                if rs is not None and rs.get("n_evaluated") != holdout_rec.holdout_size:
                    raise ValidationError(
                        f"Holdout residual_summary n_evaluated ({rs.get('n_evaluated')}) does not match "
                        f"holdout_size ({holdout_rec.holdout_size})."
                    )
            else:
                if "accuracy" not in m:
                    raise ValidationError("Completed classification holdout metrics must include 'accuracy'.")
                cm = m.get("confusion_matrix")
                if cm is not None and sum(sum(row) for row in cm) != holdout_rec.holdout_size:
                    raise ValidationError("Holdout confusion_matrix total count does not match holdout_size.")
                pc = m.get("per_class")
                if pc is not None and sum(int(item.get("support", 0)) for item in pc) != holdout_rec.holdout_size:
                    raise ValidationError("Holdout per_class support total does not match holdout_size.")
                if holdout_rec.holdout_class_counts is not None and sum(
                    cnt for _, cnt in holdout_rec.holdout_class_counts
                ) != holdout_rec.holdout_size:
                    raise ValidationError("Holdout class_counts total does not match holdout_size.")
        else:
            if holdout_rec.metrics is not None:
                raise ValidationError(
                    f"Holdout evaluation with status '{holdout_rec.status}' cannot include completed metrics."
                )
            if not holdout_rec.error_message:
                raise ValidationError(
                    f"Holdout evaluation with status '{holdout_rec.status}' must include error_message."
                )

        updated = existing.with_holdout_evaluation(holdout_rec)
        self._records[target_idx] = updated
        self._increment_holdout_consultation(
            existing.original_dataset_fingerprint,
            ho_fp,
            holdout_rec.status,
        )
        return updated

    def list_experiments(self) -> tuple[ExperimentRecord, ...]:
        return tuple(self._records)

    def get_experiment(self, experiment_id: str) -> ExperimentRecord | None:
        for rec in self._records:
            if rec.experiment_id == experiment_id:
                return rec
        return None

    def get_active_experiment(self) -> ExperimentRecord | None:
        if self._active_experiment_id is None:
            return None
        return self.get_experiment(self._active_experiment_id)

    def resolve_active_state(
        self,
        *,
        current_original_dataset_fingerprint: str,
        current_plan_fingerprint: str | None,
        current_config_identity_fingerprint: str | None,
    ) -> dict[str, Any]:
        """
        Classify the active experiment relative to current dataset, evaluation plan, and model config (EDA-075).
        Missing current plan or config identity is explicitly treated as `stale`, never `fresh`.
        """
        active = self.get_active_experiment()
        if active is None:
            return {"status": "missing", "record": None, "differences": []}
        if active.original_dataset_fingerprint != current_original_dataset_fingerprint:
            return {
                "status": "invalidated",
                "record": None,
                "differences": ["Original dataset replaced."],
            }
        diffs: list[str] = []
        if current_plan_fingerprint is None:
            diffs.append("Current evaluation plan is unavailable or infeasible.")
        elif active.plan_fingerprint != current_plan_fingerprint:
            diffs.append("Evaluation plan / split configuration changed.")
        if current_config_identity_fingerprint is None:
            diffs.append("Current model or baseline configuration is unavailable.")
        elif active.config_identity_fingerprint != current_config_identity_fingerprint:
            diffs.append("Selected models, hyperparameters, or designated baseline changed.")
        if diffs:
            return {"status": "stale", "record": active, "differences": diffs}
        return {"status": "fresh", "record": active, "differences": []}
