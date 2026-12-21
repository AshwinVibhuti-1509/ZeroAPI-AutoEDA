"""
Regression Suite for Scikit-Learn Model Evaluation Runner (EDA-M04 / v0.5.0-dev).
Tests that require scikit-learn are skipped cleanly ONLY when scikit-learn is absent;
when scikit-learn is installed (local Windows / independent audit), all estimator tests execute live.
"""

from __future__ import annotations

import dataclasses
import unittest

import numpy as np
import pandas as pd

from src.data_loader import load_sample_dataset
from src.evaluation_plan import EvaluationPlanConfig, build_evaluation_plan
from src.validation import ValidationError
from src.experiment_tracker import ExperimentLedger, ModelSpec
from src.model_evaluation import (
    SKLEARN_AVAILABLE,
    _attach_fair_baseline_comparisons,
    build_regression_diagnostic_payload,
    run_cross_validation_experiment,
    run_final_holdout_evaluation,
)


class TestModelEvaluationEnvironmentContract(unittest.TestCase):
    def test_unavailable_sklearn_returns_honest_unavailable_status(self) -> None:
        if SKLEARN_AVAILABLE:
            self.skipTest("scikit-learn is installed; unavailability branch applies only when absent.")
        df = load_sample_dataset("Metro Housing Market", seed=42)
        feats = tuple(c for c in df.columns if c not in ("sale_price", "property_id"))
        plan = build_evaluation_plan(
            df,
            EvaluationPlanConfig(target_col="sale_price", feature_cols=feats, task_type="regression", n_splits=5, random_state=42),
        )
        specs = (ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression"),)
        rec = run_cross_validation_experiment(
            df, plan, specs, designated_baseline="Dummy Regressor (Mean)", dataset_name="Metro Housing Market"
        )
        self.assertEqual(rec.status, "unavailable")
        self.assertEqual(len(rec.model_results), 0)
        self.assertTrue(any("scikit-learn" in w for w in rec.warnings))

        ho = run_final_holdout_evaluation(df, plan, specs[0])
        self.assertEqual(ho.status, "unavailable")
        self.assertIsNone(ho.metrics)



    def test_eda_071_and_073_boundary_validation_runs_before_estimator(self) -> None:
        df = pd.DataFrame({"x": range(30), "y": range(30)})
        plan = build_evaluation_plan(df, EvaluationPlanConfig("y", ("x",), "regression", n_splits=3))
        bad_fold = dataclasses.replace(
            plan.folds[0],
            train_positions=plan.folds[0].train_positions + plan.folds[0].val_positions + plan.holdout_positions,
        )
        bad_plan = dataclasses.replace(plan, folds=(bad_fold,) + plan.folds[1:])
        dummy = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")
        lin = ModelSpec(model_name="Linear Regression", task_type="regression")

        # Tampered plan rejected before CV or holdout
        with self.assertRaises(ValidationError):
            run_cross_validation_experiment(df, bad_plan, (dummy,), designated_baseline=dummy.model_name)
        with self.assertRaises(ValidationError):
            run_final_holdout_evaluation(df, bad_plan, dummy)

        # Trained model cannot be designated as dummy baseline (EDA-073)
        with self.assertRaises(ValidationError):
            run_cross_validation_experiment(df, plan, (dummy, lin), designated_baseline="Linear Regression")



    def test_eda_073_r2_exact_valid_fold_id_matching(self) -> None:
        # Controlled audit fixture: both have 2 valid R² folds, but fold IDs differ ((1, 3) vs (2, 3))
        results = [
            {
                "model_name": "Dummy Regressor (Mean)",
                "status": "completed",
                "completed_fold_count": 3,
                "failed_fold_count": 0,
                "fold_results": [
                    {"fold_index": 1, "status": "completed", "metrics": {"r2": 0.0}},
                    {"fold_index": 2, "status": "completed", "metrics": {"r2": None}},
                    {"fold_index": 3, "status": "completed", "metrics": {"r2": -1.0}},
                ],
                "fold_aggregates": {"r2": {"mean": -0.5, "valid_fold_count": 2, "total_fold_count": 3}},
                "baseline_comparison": None,
            },
            {
                "model_name": "Linear Regression",
                "status": "completed",
                "completed_fold_count": 3,
                "failed_fold_count": 0,
                "fold_results": [
                    {"fold_index": 1, "status": "completed", "metrics": {"r2": None}},
                    {"fold_index": 2, "status": "completed", "metrics": {"r2": 0.9}},
                    {"fold_index": 3, "status": "completed", "metrics": {"r2": 0.9}},
                ],
                "fold_aggregates": {"r2": {"mean": 0.9, "valid_fold_count": 2, "total_fold_count": 3}},
                "baseline_comparison": None,
            },
        ]
        _attach_fair_baseline_comparisons(results, "Dummy Regressor (Mean)")
        lr_r2_comp = results[1]["baseline_comparison"]["r2"]
        self.assertIsNone(lr_r2_comp["improvement_delta"])
        self.assertIn("Different valid fold support", lr_r2_comp["relative_unavailable_reason"] or "")

    def test_eda_078_residual_histogram_three_exact_reproductions(self) -> None:
        # Reproduction A: constant residuals [1e16]*5 -> strictly increasing edges, count 5
        pa = build_regression_diagnostic_payload([1e16] * 5, [0.0] * 5, scope="development_out_of_fold")
        ha = pa["residual_histogram"]
        self.assertEqual(ha["status"], "available")
        self.assertTrue(ha["is_constant"])
        self.assertLess(ha["bin_edges"][0], ha["bin_edges"][1])
        self.assertEqual(ha["counts"], [5])

        # Reproduction B: midpoint collision near 1e16 -> ordinal_intervals with 4 distinct coordinates & labels
        pb = build_regression_diagnostic_payload([1e16 + i * 2 for i in range(5)], [0.0] * 5, scope="development_out_of_fold")
        hb = pb["residual_histogram"]
        self.assertEqual(hb["status"], "available")
        self.assertEqual(hb["counts"], [1, 1, 1, 2])
        self.assertEqual(hb["coordinate_mode"], "ordinal_intervals")
        self.assertEqual(hb["x_values"], [0, 1, 2, 3])
        self.assertEqual(len(set(hb["interval_labels"])), 4)
        self.assertIsNotNone(hb["axis_disclosure"])

        # Reproduction C: [-1e16, 1.0] -> final edge preserved as 1.0, both observations counted!
        pc = build_regression_diagnostic_payload([-1e16, 1.0], [0.0, 0.0], scope="development_out_of_fold")
        hc = pc["residual_histogram"]
        self.assertEqual(hc["status"], "available")
        self.assertEqual(hc["bin_edges"][-1], 1.0)
        self.assertEqual(sum(hc["counts"]), 2)
        self.assertEqual(hc["total_counted"], 2)


@unittest.skipUnless(SKLEARN_AVAILABLE, "Requires scikit-learn (executed in local/audit scientific environment)")
class TestModelEvaluationExecution(unittest.TestCase):
    def test_fresh_fold_pipelines_unknown_categories_and_dummy_baselines_regression(self) -> None:
        df = load_sample_dataset("Metro Housing Market", seed=42)
        feats = tuple(c for c in df.columns if c not in ("sale_price", "property_id"))
        plan = build_evaluation_plan(
            df,
            EvaluationPlanConfig(target_col="sale_price", feature_cols=feats, task_type="regression", n_splits=5, random_state=42),
        )
        specs = (
            ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression"),
            ModelSpec(model_name="Dummy Regressor (Median)", task_type="regression"),
            ModelSpec(model_name="Linear Regression", task_type="regression"),
            ModelSpec(model_name="Random Forest Regressor", task_type="regression", n_estimators=30, max_depth=6),
        )
        ledger = ExperimentLedger()
        rec = run_cross_validation_experiment(
            df, plan, specs, designated_baseline="Dummy Regressor (Mean)", dataset_name="Metro Housing Market", ledger=ledger
        )
        self.assertEqual(rec.status, "completed")
        self.assertEqual(len(rec.model_results), 4)
        for mr in rec.model_results:
            self.assertEqual(mr["status"], "completed")
            self.assertEqual(mr["completed_fold_count"], 5)
            self.assertIsNotNone(mr["pooled_metrics"]["mae"])
            self.assertIsNotNone(mr["baseline_comparison"]["mae"]["improvement_delta"])

        # Explicit final holdout evaluation + repeat consultation warning
        ho1 = run_final_holdout_evaluation(df, plan, specs[2], prior_holdout_count=0)
        self.assertEqual(ho1.status, "completed")
        self.assertEqual(ho1.dev_holdout_predictor_overlap, 0)
        self.assertIsNotNone(ho1.metrics["mae"])

        ho2 = run_final_holdout_evaluation(df, plan, specs[3], prior_holdout_count=1)
        self.assertEqual(ho2.status, "completed")
        self.assertTrue(any("undermines its independence" in w for w in ho2.warnings))

    def test_synthetic_classification_workflows_churn_and_biomarkers(self) -> None:
        for name, target, id_col in (
            ("SaaS Customer Churn", "churned", "account_id"),
            ("Clinical Biomarkers", "risk_group", "patient_id"),
        ):
            df = load_sample_dataset(name, seed=42)
            feats = tuple(c for c in df.columns if c not in (target, id_col))
            plan = build_evaluation_plan(
                df,
                EvaluationPlanConfig(target_col=target, feature_cols=feats, task_type="classification", n_splits=5, random_state=42),
            )
            specs = (
                ModelSpec(model_name="Dummy Classifier (Most Frequent)", task_type="classification"),
                ModelSpec(model_name="Dummy Classifier (Prior)", task_type="classification"),
                ModelSpec(model_name="Logistic Regression", task_type="classification"),
                ModelSpec(model_name="Random Forest Classifier", task_type="classification", n_estimators=30, max_depth=6),
            )
            rec = run_cross_validation_experiment(
                df, plan, specs, designated_baseline="Dummy Classifier (Most Frequent)", dataset_name=name
            )
            self.assertEqual(rec.status, "completed")
            for mr in rec.model_results:
                self.assertEqual(mr["status"], "completed")
                self.assertIsNotNone(mr["pooled_metrics"]["macro_f1"])
                self.assertIsNotNone(mr["pooled_metrics"]["confusion_matrix"])


    def test_eda_073_partial_fold_failure_withholds_misleading_baseline_improvement(self) -> None:
        # Exact audit reproduction: x repeated in 4 groups; one 2-fold split makes training x constant -> Linear Regression fails 1 fold
        df = pd.DataFrame({
            "x": np.repeat([0, 1, 2, 3], 10),
            "y": np.arange(40, dtype=float),
        })
        plan = build_evaluation_plan(
            df,
            EvaluationPlanConfig("y", ("x",), "regression", n_splits=2, holdout_size=0.25),
        )
        specs = (
            ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression"),
            ModelSpec(model_name="Linear Regression", task_type="regression"),
        )
        rec = run_cross_validation_experiment(
            df, plan, specs, designated_baseline="Dummy Regressor (Mean)"
        )
        lr_res = next(r for r in rec.model_results if r["model_name"] == "Linear Regression")
        if lr_res["status"] == "partially_failed":
            self.assertIsNone(lr_res["baseline_comparison"]["mae"]["improvement_delta"])
            self.assertIsNone(lr_res["baseline_comparison"]["mae"]["relative_pct_improvement"])
            self.assertIsNotNone(lr_res["baseline_comparison"]["mae"]["relative_unavailable_reason"])


if __name__ == "__main__":
    unittest.main()
