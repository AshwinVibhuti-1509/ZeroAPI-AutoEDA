"""
Regression Suite for Pure Evaluation Metrics & Baseline Comparisons (EDA-M04 / v0.5.0-dev).
Pure NumPy/SciPy (executes in sandbox via unittest and locally via pytest).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.evaluation_metrics import (
    aggregate_fold_metrics,
    compare_metric_to_baseline,
    compute_classification_metrics,
    compute_regression_metrics,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_known_mae_rmse_and_positive_r2(self) -> None:
        y_true = [2.0, 4.0, 6.0, 8.0]
        y_pred = [3.0, 3.0, 7.0, 7.0]  # residuals: -1, +1, -1, +1 -> MAE=1.0, RMSE=1.0
        # SS_res = 4, mean=5, SS_tot = 9+1+1+9 = 20 -> R2 = 1 - 4/20 = 0.8
        m = compute_regression_metrics(y_true, y_pred)
        self.assertEqual(m.n_evaluated, 4)
        self.assertAlmostEqual(m.mae or 0.0, 1.0, places=12)
        self.assertAlmostEqual(m.rmse or 0.0, 1.0, places=12)
        self.assertAlmostEqual(m.r2 or 0.0, 0.8, places=12)
        self.assertFalse(m.has_numerical_overflow)

    def test_negative_r2_preserved_and_constant_target_r2_undefined(self) -> None:
        # Negative R²: y_true=[0, 2] (SS_tot=2), y_pred=[10, 10] (SS_res=100+64=164) -> R2 = 1 - 82 = -81.0
        m_neg = compute_regression_metrics([0.0, 2.0], [10.0, 10.0])
        self.assertAlmostEqual(m_neg.r2 or 0.0, -81.0, places=12)

        # Constant target -> R² must be None (never 0.0 or 1.0)
        m_const = compute_regression_metrics([0.1, 0.1, 0.1], [0.1, 0.2, 0.1])
        self.assertIsNone(m_const.r2)
        self.assertIn("constant", (m_const.r2_unavailable_reason or "").lower())
        self.assertIsNotNone(m_const.mae)

    def test_regression_overflow_handled_without_inf(self) -> None:
        m_ov = compute_regression_metrics([-1e308, 1e308], [1e308, -1e308])
        self.assertTrue(m_ov.has_numerical_overflow)
        self.assertIsNone(m_ov.mae)
        self.assertIsNone(m_ov.rmse)
        self.assertIsNone(m_ov.r2)

    def test_classification_macro_metrics_missing_predicted_class_and_label_order(self) -> None:
        # Global labels fixed as ["A", "B", "C"]; model never predicts "C"
        y_true = ["A", "A", "B", "B", "C", "C"]
        y_pred = ["A", "B", "B", "B", "A", "A"]
        m = compute_classification_metrics(y_true, y_pred, global_labels=["A", "B", "C"])
        self.assertEqual(m.global_labels, ("A", "B", "C"))
        self.assertEqual(m.confusion_matrix, ((1, 1, 0), (0, 2, 0), (2, 0, 0)))
        self.assertAlmostEqual(m.accuracy or 0.0, 3.0 / 6.0, places=12)
        # Recalls: A=1/2, B=2/2, C=0/2 -> balanced_accuracy = (0.5 + 1.0 + 0.0) / 3 = 0.5
        self.assertAlmostEqual(m.balanced_accuracy or 0.0, 0.5, places=12)
        self.assertEqual(m.zero_prediction_classes, ("C",))
        self.assertTrue(any("predicted 0 observations" in w for w in m.warnings))

    def test_fold_average_vs_pooled_metric_distinction(self) -> None:
        # Fold 1 (n=2): 1/2 = 0.5 accuracy; Fold 2 (n=8): 8/8 = 1.0 accuracy
        # Mean of fold accuracies = 0.75; Pooled OOF accuracy = 9/10 = 0.90!
        f1 = compute_classification_metrics(["A", "B"], ["A", "A"], ["A", "B"])
        f2 = compute_classification_metrics(["A"] * 4 + ["B"] * 4, ["A"] * 4 + ["B"] * 4, ["A", "B"])
        fold_avg = aggregate_fold_metrics("accuracy", [f1.accuracy, f2.accuracy])
        pooled = compute_classification_metrics(
            ["A", "B"] + ["A"] * 4 + ["B"] * 4,
            ["A", "A"] + ["A"] * 4 + ["B"] * 4,
            ["A", "B"],
        )
        self.assertAlmostEqual(fold_avg.mean or 0.0, 0.75, places=12)
        self.assertAlmostEqual(pooled.accuracy or 0.0, 0.90, places=12)
        self.assertNotAlmostEqual(fold_avg.mean or 0.0, pooled.accuracy or 0.0, places=3)

    def test_baseline_comparisons_direction_and_undefined_relative_pct(self) -> None:
        # MAE (lower is better): candidate 8.0 vs baseline 10.0 -> improvement_delta = +2.0, +20%
        c_mae = compare_metric_to_baseline("mae", 8.0, 10.0)
        self.assertAlmostEqual(c_mae.absolute_delta or 0.0, -2.0, places=12)
        self.assertAlmostEqual(c_mae.improvement_delta or 0.0, 2.0, places=12)
        self.assertAlmostEqual(c_mae.relative_pct_improvement or 0.0, 20.0, places=12)

        # Baseline == 0 -> relative percentage improvement must be None (no division by zero)
        c_zero = compare_metric_to_baseline("mae", 1.0, 0.0)
        self.assertIsNone(c_zero.relative_pct_improvement)
        self.assertIsNotNone(c_zero.relative_unavailable_reason)

        # R² is non-ratio scale -> relative percentage improvement must be None
        c_r2 = compare_metric_to_baseline("r2", 0.75, -0.05)
        self.assertAlmostEqual(c_r2.improvement_delta or 0.0, 0.80, places=12)
        self.assertIsNone(c_r2.relative_pct_improvement)


    def test_eda_074_extreme_1e308_scaled_reductions_and_global_class_support(self) -> None:
        # Exact audit reproduction: [1e308, 1e308] vs [0.0, 0.0]
        m = compute_regression_metrics([1e308, 1e308], [0.0, 0.0])
        self.assertAlmostEqual(m.mae or 0.0, 1e308, delta=1e295)
        self.assertAlmostEqual(m.rmse or 0.0, 1e308, delta=1e295)
        self.assertIsNone(m.r2)  # constant target
        assert m.residual_summary is not None
        self.assertAlmostEqual(m.residual_summary.mean_residual or 0.0, 1e308, delta=1e295)
        self.assertAlmostEqual(m.residual_summary.median_residual or 0.0, 1e308, delta=1e295)
        self.assertEqual(m.residual_summary.std_residual, 0.0)
        self.assertFalse(m.has_numerical_overflow)

        # Fold aggregation must also handle 1e308 without overflow
        agg = aggregate_fold_metrics("mae", [1e308, 1e308])
        self.assertAlmostEqual(agg.mean or 0.0, 1e308, delta=1e295)
        self.assertEqual(agg.std, 0.0)

        # Exact audit reproduction: missing global class 'b' -> global macro/balanced metrics None
        cm = compute_classification_metrics(["a", "a"], ["a", "a"], ["a", "b"])
        self.assertEqual(cm.accuracy, 1.0)
        self.assertEqual(cm.missing_support_classes, ("b",))
        self.assertIsNone(cm.macro_f1)
        self.assertIsNone(cm.balanced_accuracy)
        self.assertIsNone(cm.macro_precision)
        self.assertIsNone(cm.macro_recall)
        self.assertTrue(any("0 true support" in w for w in cm.warnings))

    def test_eda_073_ineligible_partial_fold_baseline_comparison(self) -> None:
        comp = compare_metric_to_baseline(
            "mae",
            2.5,
            15.0,
            eligible=False,
            ineligible_reason="Candidate model completed only 1/2 folds.",
        )
        self.assertIsNone(comp.absolute_delta)
        self.assertIsNone(comp.improvement_delta)
        self.assertIsNone(comp.relative_pct_improvement)
        self.assertIn("1/2 folds", comp.relative_unavailable_reason or "")


if __name__ == "__main__":
    unittest.main()
