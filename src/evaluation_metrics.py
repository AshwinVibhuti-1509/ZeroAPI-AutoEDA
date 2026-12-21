"""
Pure Evaluation Metrics, Diagnostics & Baseline Comparisons (EDA-M04-R2 / v0.5.2-dev)
=====================================================================================
Pure NumPy + SciPy + stdlib metric arithmetic (zero scikit-learn, Plotly, or Streamlit).

Design guarantees:
- Overflow-safe scaled reductions (`_scaled_mean`, `_scaled_median`, `_scaled_std`,
  `_scaled_percentile`) preserving exact finite metrics at extreme magnitudes such as
  `[1e308, 1e308]` vs `[0.0, 0.0]` and flagging `has_numerical_overflow=True` with an
  explicit warning whenever overflow prevents any metric (EDA-074).
- Regression: MAE, RMSE, R² (preserving authentic negative R²; explicit `None` when target
  is constant or n < 2 or overflow occurs), plus residual summary diagnostics.
- Classification: Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, per-class metrics
  and support, and confusion matrix under consistent global class-label ordering. If ANY
  global class has 0 true support, global macro/balanced metrics are explicitly marked `None`
  with an explanatory warning rather than silently computing supported-only metrics (EDA-074).
- Strictly separates fold-averaged metrics from pooled out-of-fold metrics.
- Explicit metric directionality (`lower_is_better` vs `higher_is_better`), safe
  baseline-relative deltas, and support-eligibility enforcement for fair baseline comparisons (EDA-073).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from src.stats_core import is_constant_finite_array
from src.validation import ValidationError

METRIC_DIRECTIONS: dict[str, str] = {
    "mae": "lower_is_better",
    "rmse": "lower_is_better",
    "r2": "higher_is_better",
    "accuracy": "higher_is_better",
    "balanced_accuracy": "higher_is_better",
    "macro_f1": "higher_is_better",
    "macro_precision": "higher_is_better",
    "macro_recall": "higher_is_better",
}

_RATIO_SCALE_METRICS = frozenset({
    "mae",
    "rmse",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
})


def _scaled_mean(arr: np.ndarray) -> float | None:
    """Overflow-safe arithmetic mean via max-abs scaling (EDA-074)."""
    if len(arr) == 0:
        return None
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return None
    if max_abs == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        val = max_abs * float(np.mean(arr / max_abs))
    return val if math.isfinite(val) else None


def _scaled_median(arr: np.ndarray) -> float | None:
    """Overflow-safe median via max-abs scaling (avoids (a+b)/2 overflow at 1e308, EDA-074)."""
    if len(arr) == 0:
        return None
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return None
    if max_abs == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        val = max_abs * float(np.median(arr / max_abs))
    return val if math.isfinite(val) else None


def _scaled_std(arr: np.ndarray, *, ddof: int = 1) -> float | None:
    """Overflow-safe sample standard deviation via shift-first / max-abs scaling (EDA-074)."""
    n = len(arr)
    if n <= ddof:
        return None
    if is_constant_finite_array(arr):
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return None
    if max_abs == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = arr / max_abs
        val = max_abs * float(np.std(scaled, ddof=ddof))
    return val if math.isfinite(val) else None


def _scaled_percentile(arr: np.ndarray, q: float) -> float | None:
    """Overflow-safe percentile via max-abs scaling (EDA-074)."""
    if len(arr) == 0:
        return None
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return None
    if max_abs == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        val = max_abs * float(np.percentile(arr / max_abs, q))
    return val if math.isfinite(val) else None


@dataclass(frozen=True)
class ResidualSummary:
    n_evaluated: int
    mean_residual: float | None
    median_residual: float | None
    std_residual: float | None
    min_residual: float | None
    max_residual: float | None
    q25_residual: float | None
    q75_residual: float | None
    max_abs_error: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_evaluated": self.n_evaluated,
            "mean_residual": self.mean_residual,
            "median_residual": self.median_residual,
            "std_residual": self.std_residual,
            "min_residual": self.min_residual,
            "max_residual": self.max_residual,
            "q25_residual": self.q25_residual,
            "q75_residual": self.q75_residual,
            "max_abs_error": self.max_abs_error,
        }


@dataclass(frozen=True)
class RegressionMetrics:
    n_evaluated: int
    mae: float | None
    rmse: float | None
    r2: float | None
    r2_unavailable_reason: str | None
    residual_summary: ResidualSummary | None
    has_numerical_overflow: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_evaluated": self.n_evaluated,
            "mae": self.mae,
            "rmse": self.rmse,
            "r2": self.r2,
            "r2_unavailable_reason": self.r2_unavailable_reason,
            "residual_summary": self.residual_summary.to_dict() if self.residual_summary is not None else None,
            "has_numerical_overflow": self.has_numerical_overflow,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PerClassMetrics:
    label: str
    support: int
    predicted_count: int
    precision: float | None
    recall: float | None
    f1: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "support": self.support,
            "predicted_count": self.predicted_count,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(frozen=True)
class ClassificationMetrics:
    n_evaluated: int
    global_labels: tuple[str, ...]
    accuracy: float | None
    balanced_accuracy: float | None
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    per_class: tuple[PerClassMetrics, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    zero_prediction_classes: tuple[str, ...]
    missing_support_classes: tuple[str, ...]
    zero_division_policy: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_evaluated": self.n_evaluated,
            "global_labels": list(self.global_labels),
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "per_class": [pc.to_dict() for pc in self.per_class],
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
            "zero_prediction_classes": list(self.zero_prediction_classes),
            "missing_support_classes": list(self.missing_support_classes),
            "zero_division_policy": self.zero_division_policy,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class FoldMetricSummary:
    metric_name: str
    direction: str
    valid_fold_count: int
    total_fold_count: int
    mean: float | None
    std: float | None
    min_val: float | None
    max_val: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "direction": self.direction,
            "valid_fold_count": self.valid_fold_count,
            "total_fold_count": self.total_fold_count,
            "mean": self.mean,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
        }


@dataclass(frozen=True)
class BaselineComparisonEntry:
    metric_name: str
    direction: str
    candidate_value: float | None
    baseline_value: float | None
    absolute_delta: float | None  # candidate - baseline
    improvement_delta: float | None  # > 0 always means better than baseline
    relative_pct_improvement: float | None
    relative_unavailable_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "direction": self.direction,
            "candidate_value": self.candidate_value,
            "baseline_value": self.baseline_value,
            "absolute_delta": self.absolute_delta,
            "improvement_delta": self.improvement_delta,
            "relative_pct_improvement": self.relative_pct_improvement,
            "relative_unavailable_reason": self.relative_unavailable_reason,
        }


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> RegressionMetrics:
    """Compute overflow-safe MAE, RMSE, R², and residual summary without replacing undefined R²."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ValidationError("y_true and y_pred must be 1-D arrays of identical length.")
    n = int(len(yt))
    if n == 0:
        return RegressionMetrics(
            n_evaluated=0,
            mae=None,
            rmse=None,
            r2=None,
            r2_unavailable_reason="Empty evaluation sample.",
            residual_summary=None,
            has_numerical_overflow=False,
            warnings=("Empty evaluation sample; regression metrics unavailable.",),
        )
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValidationError("Non-finite values detected in regression targets or predictions.")

    warnings_list: list[str] = []
    overflow = False

    with np.errstate(over="ignore", invalid="ignore"):
        residuals = yt - yp
        abs_err = np.abs(residuals)

    if not np.all(np.isfinite(residuals)):
        overflow = True
        warnings_list.append("Numerical overflow computing residuals (y_true - y_pred).")
        return RegressionMetrics(
            n_evaluated=n,
            mae=None,
            rmse=None,
            r2=None,
            r2_unavailable_reason="Numerical overflow computing residuals.",
            residual_summary=None,
            has_numerical_overflow=True,
            warnings=tuple(warnings_list),
        )

    mae = _scaled_mean(abs_err)
    if mae is None:
        overflow = True

    max_abs = float(np.max(abs_err))
    if max_abs == 0.0:
        rmse: float | None = 0.0
    elif not math.isfinite(max_abs):
        rmse = None
        overflow = True
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = abs_err / max_abs
            rmse_raw = max_abs * math.sqrt(float(np.mean(scaled * scaled)))
        rmse = rmse_raw if math.isfinite(rmse_raw) else None
        if rmse is None:
            overflow = True

    # R²: preserve negative values; explicit None when n < 2 or constant target or overflow
    r2: float | None = None
    r2_reason: str | None = None
    if n < 2:
        r2_reason = "R² requires at least 2 evaluation observations."
    elif is_constant_finite_array(yt):
        r2_reason = "N/A (constant evaluation target)."
    else:
        anchor = _scaled_median(yt)
        if anchor is None:
            r2_reason = "Numerical overflow determining target anchor."
            overflow = True
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                yt_shifted = yt - anchor
                yt_mean_shifted = _scaled_mean(yt_shifted)
            if yt_mean_shifted is None or not np.all(np.isfinite(yt_shifted)):
                r2_reason = "Numerical overflow centering target values."
                overflow = True
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    yt_centered = yt_shifted - yt_mean_shifted
                    max_scale = max(float(np.max(np.abs(yt_centered))), max_abs)
                if not math.isfinite(max_scale) or max_scale == 0.0:
                    r2_reason = "Numerical overflow or zero variance in target sum of squares."
                    overflow = overflow or not math.isfinite(max_scale)
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        ss_res_scaled = float(np.sum((residuals / max_scale) ** 2))
                        ss_tot_scaled = float(np.sum((yt_centered / max_scale) ** 2))
                    if ss_tot_scaled <= 0.0 or not (math.isfinite(ss_res_scaled) and math.isfinite(ss_tot_scaled)):
                        r2_reason = "Numerical overflow or degenerate target variance in R² calculation."
                        overflow = True
                    else:
                        r2_raw = 1.0 - (ss_res_scaled / ss_tot_scaled)
                        if math.isfinite(r2_raw):
                            r2 = float(r2_raw)
                        else:
                            r2_reason = "R² overflowed to non-finite value."
                            overflow = True

    res_mean = _scaled_mean(residuals)
    res_med = _scaled_median(residuals)
    res_std = _scaled_std(residuals, ddof=1) if n >= 2 else None
    res_min = float(np.min(residuals))
    res_max = float(np.max(residuals))
    q25 = _scaled_percentile(residuals, 25.0)
    q75 = _scaled_percentile(residuals, 75.0)

    if res_mean is None or res_med is None or (n >= 2 and res_std is None) or q25 is None or q75 is None:
        overflow = True

    res_summary = ResidualSummary(
        n_evaluated=n,
        mean_residual=res_mean,
        median_residual=res_med,
        std_residual=res_std,
        min_residual=res_min if math.isfinite(res_min) else None,
        max_residual=res_max if math.isfinite(res_max) else None,
        q25_residual=q25,
        q75_residual=q75,
        max_abs_error=max_abs if math.isfinite(max_abs) else None,
    )

    if overflow:
        warnings_list.append("Numerical overflow encountered during regression metric computation.")

    return RegressionMetrics(
        n_evaluated=n,
        mae=mae,
        rmse=rmse,
        r2=r2,
        r2_unavailable_reason=r2_reason,
        residual_summary=res_summary,
        has_numerical_overflow=overflow,
        warnings=tuple(warnings_list),
    )


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    global_labels: Sequence[str],
) -> ClassificationMetrics:
    """
    Compute deterministic classification metrics under fixed global_labels ordering (EDA-074).

    Global class-support policy:
    - If ANY class in `global_labels` has 0 true support in this evaluation partition,
      global macro precision/recall/F1 and balanced accuracy are explicitly set to `None`
      (unavailable) with an explanatory warning rather than silently computing supported-only
      averages and labeling them as full global metrics.
    - When all global classes have positive support, classes with 0 predicted observations
      receive precision = 0.0 under `zero_division=0.0` with an explicit warning.
    """
    yt = [str(v) for v in y_true]
    yp = [str(v) for v in y_pred]
    if len(yt) != len(yp):
        raise ValidationError("y_true and y_pred must have identical length.")
    labels = tuple(str(l) for l in global_labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValidationError("global_labels must be a non-empty sequence of unique class labels.")

    n = len(yt)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    k = len(labels)
    cm = [[0 for _ in range(k)] for _ in range(k)]
    for t_lbl, p_lbl in zip(yt, yp):
        if t_lbl not in label_to_idx:
            raise ValidationError(f"Unexpected true class label '{t_lbl}' outside global_labels.")
        if p_lbl not in label_to_idx:
            raise ValidationError(f"Unexpected predicted class label '{p_lbl}' outside global_labels.")
        cm[label_to_idx[t_lbl]][label_to_idx[p_lbl]] += 1

    if n == 0:
        return ClassificationMetrics(
            n_evaluated=0,
            global_labels=labels,
            accuracy=None,
            balanced_accuracy=None,
            macro_precision=None,
            macro_recall=None,
            macro_f1=None,
            per_class=tuple(PerClassMetrics(lbl, 0, 0, None, None, None) for lbl in labels),
            confusion_matrix=tuple(tuple(row) for row in cm),
            zero_prediction_classes=labels,
            missing_support_classes=labels,
            zero_division_policy="zero_division=0.0 with explicit warning",
            warnings=("Empty evaluation sample; classification metrics unavailable.",),
        )

    correct = sum(cm[i][i] for i in range(k))
    accuracy = correct / float(n)

    per_class_list: list[PerClassMetrics] = []
    zero_pred_classes: list[str] = []
    missing_support_classes: list[str] = []
    warnings_list: list[str] = []

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, lbl in enumerate(labels):
        tp = cm[i][i]
        support = sum(cm[i])
        pred_cnt = sum(cm[r][i] for r in range(k))

        if pred_cnt == 0:
            zero_pred_classes.append(lbl)
            prec: float | None = 0.0
        else:
            prec = tp / float(pred_cnt)

        if support == 0:
            missing_support_classes.append(lbl)
            rec: float | None = None
            f1: float | None = None
        else:
            rec = tp / float(support)
            if prec is not None and (prec + rec) > 0.0:
                f1 = 2.0 * prec * rec / (prec + rec)
            else:
                f1 = 0.0
            precisions.append(prec if prec is not None else 0.0)
            recalls.append(rec)
            f1s.append(f1)

        per_class_list.append(
            PerClassMetrics(
                label=lbl,
                support=support,
                predicted_count=pred_cnt,
                precision=prec,
                recall=rec,
                f1=f1,
            )
        )

    if zero_pred_classes:
        warnings_list.append(
            f"Model predicted 0 observations for class(es): {', '.join(zero_pred_classes)} "
            "(precision set to 0.0 under zero_division=0 policy)."
        )

    if missing_support_classes:
        warnings_list.append(
            f"Global macro and balanced accuracy metrics are unavailable because global class(es) "
            f"{', '.join(missing_support_classes)} have 0 true support in this partition."
        )
        macro_prec: float | None = None
        macro_rec: float | None = None
        macro_f1: float | None = None
        bal_acc: float | None = None
    else:
        macro_prec = float(np.mean(precisions)) if precisions else None
        macro_rec = float(np.mean(recalls)) if recalls else None
        macro_f1 = float(np.mean(f1s)) if f1s else None
        bal_acc = macro_rec

    return ClassificationMetrics(
        n_evaluated=n,
        global_labels=labels,
        accuracy=accuracy,
        balanced_accuracy=bal_acc,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_f1=macro_f1,
        per_class=tuple(per_class_list),
        confusion_matrix=tuple(tuple(row) for row in cm),
        zero_prediction_classes=tuple(zero_pred_classes),
        missing_support_classes=tuple(missing_support_classes),
        zero_division_policy="zero_division=0.0 with explicit warning",
        warnings=tuple(warnings_list),
    )


def aggregate_fold_metrics(
    metric_name: str,
    fold_values: Sequence[float | None],
) -> FoldMetricSummary:
    """Aggregate finite fold-level metric values using overflow-safe scaled reductions (EDA-074)."""
    direction = METRIC_DIRECTIONS.get(metric_name, "higher_is_better")
    total = len(fold_values)
    valid = [float(v) for v in fold_values if v is not None and math.isfinite(float(v))]
    n_valid = len(valid)
    if n_valid == 0:
        return FoldMetricSummary(
            metric_name=metric_name,
            direction=direction,
            valid_fold_count=0,
            total_fold_count=total,
            mean=None,
            std=None,
            min_val=None,
            max_val=None,
        )
    arr = np.asarray(valid, dtype=float)
    mean_v = _scaled_mean(arr)
    std_v = _scaled_std(arr, ddof=1) if n_valid >= 2 else None
    return FoldMetricSummary(
        metric_name=metric_name,
        direction=direction,
        valid_fold_count=n_valid,
        total_fold_count=total,
        mean=mean_v,
        std=std_v,
        min_val=float(min(valid)),
        max_val=float(max(valid)),
    )


def compare_metric_to_baseline(
    metric_name: str,
    candidate_value: float | None,
    baseline_value: float | None,
    *,
    eligible: bool = True,
    ineligible_reason: str | None = None,
) -> BaselineComparisonEntry:
    """
    Compare a candidate model metric against a designated dummy baseline using explicit
    metric directionality and fold-support eligibility (EDA-073).
    """
    direction = METRIC_DIRECTIONS.get(metric_name, "higher_is_better")
    if not eligible:
        return BaselineComparisonEntry(
            metric_name=metric_name,
            direction=direction,
            candidate_value=candidate_value,
            baseline_value=baseline_value,
            absolute_delta=None,
            improvement_delta=None,
            relative_pct_improvement=None,
            relative_unavailable_reason=ineligible_reason
            or "Baseline comparison unavailable due to incompatible fold support.",
        )

    if (
        candidate_value is None
        or baseline_value is None
        or not math.isfinite(candidate_value)
        or not math.isfinite(baseline_value)
    ):
        return BaselineComparisonEntry(
            metric_name=metric_name,
            direction=direction,
            candidate_value=candidate_value,
            baseline_value=baseline_value,
            absolute_delta=None,
            improvement_delta=None,
            relative_pct_improvement=None,
            relative_unavailable_reason="Candidate and/or baseline metric is unavailable.",
        )

    with np.errstate(over="ignore", invalid="ignore"):
        abs_delta = candidate_value - baseline_value
        imp_delta = (
            baseline_value - candidate_value
            if direction == "lower_is_better"
            else candidate_value - baseline_value
        )

    rel_pct: float | None = None
    rel_reason: str | None = None
    if metric_name not in _RATIO_SCALE_METRICS:
        rel_reason = f"Relative percentage improvement is not defined for non-ratio metric '{metric_name}'; use absolute delta."
    elif baseline_value == 0.0:
        rel_reason = "Baseline metric is 0.0; relative percentage improvement is undefined (division by zero avoided)."
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            raw_rel = (imp_delta / abs(baseline_value)) * 100.0
        if math.isfinite(raw_rel):
            rel_pct = raw_rel
        else:
            rel_reason = "Relative percentage improvement overflowed."

    return BaselineComparisonEntry(
        metric_name=metric_name,
        direction=direction,
        candidate_value=candidate_value,
        baseline_value=baseline_value,
        absolute_delta=abs_delta if math.isfinite(abs_delta) else None,
        improvement_delta=imp_delta if math.isfinite(imp_delta) else None,
        relative_pct_improvement=rel_pct,
        relative_unavailable_reason=rel_reason,
    )
