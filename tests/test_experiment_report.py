"""
Regression Suite for Deterministic Experiment Report Exporters (EDA-M04 / v0.5.0-dev).
Pure Python stdlib (executes in sandbox via unittest and locally via pytest).
"""

from __future__ import annotations

import json
import unittest

from src.experiment_report import (
    EXPERIMENT_PRIVACY_NOTICE,
    EXPERIMENT_REPORT_SCHEMA_VERSION,
    export_experiment_report_json,
    export_experiment_report_markdown,
)
from src.experiment_tracker import ExperimentRecord, HoldoutEvaluationRecord, ModelSpec
from src.model_evaluation import build_regression_diagnostic_payload


class TestExperimentReportExporters(unittest.TestCase):
    def _sample_record(self, *, dataset_name: str = "Synthetic", target_col: str = "y", recorded_at: str = "2026-01-01T00:00:00Z") -> ExperimentRecord:
        spec = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")
        return ExperimentRecord(
            experiment_id="exp_0001",
            config_identity_fingerprint="cfg_fp_abc",
            original_dataset_fingerprint="orig_fp_xyz",
            plan_fingerprint="plan_fp_123",
            protocol_version=1,
            app_version="0.5.2-dev",
            dataset_name=dataset_name,
            target_col=target_col,
            feature_cols=("x1", "x2"),
            task_type="regression",
            status="completed",
            designated_baseline="Dummy Regressor (Mean)",
            plan_summary={
                "original_row_count": 100,
                "cohort_row_count": 100,
                "dev_row_count": 80,
                "holdout_row_count": 20,
                "requested_holdout_size": 0.2,
                "achieved_holdout_size": 0.2,
                "dev_holdout_predictor_overlap": 0,
                "max_fold_predictor_overlap": 0,
                "config": {"duplicate_policy": "group", "n_splits": 5},
                "limitations": ["Identical-predictor grouping does not guarantee temporal independence."],
            },
            model_specs=(spec,),
            model_results=(
                {
                    "model_name": "Dummy Regressor (Mean)",
                    "status": "completed",
                    "fold_aggregates": {
                        "mae": {"mean": 10.0, "std": 1.5, "valid_fold_count": 5, "total_fold_count": 5},
                        "rmse": {"mean": 12.0, "std": 2.0, "valid_fold_count": 5, "total_fold_count": 5},
                        "r2": {"mean": None, "std": None, "valid_fold_count": 0, "total_fold_count": 5},
                    },
                    "pooled_metrics": {"mae": 10.1, "rmse": 12.2, "r2": float("nan")},
                },
            ),
            holdout_evaluations=(),
            warnings=("Sample warning",),
            dependency_versions={"python": "3.11.2", "scikit-learn": None},
            recorded_at_utc=recorded_at,
        )

    def test_deterministic_strict_finite_json_and_privacy_defaults(self) -> None:
        r1 = self._sample_record(recorded_at="2026-01-01T00:00:00Z")
        r2 = self._sample_record(recorded_at="2026-12-31T23:59:59Z")

        j1 = export_experiment_report_json(r1)
        j2 = export_experiment_report_json(r2)
        self.assertEqual(j1, j2)  # Timestamps excluded from canonical deterministic export
        self.assertNotIn("NaN", j1)
        self.assertNotIn("Infinity", j1)

        parsed = json.loads(j1)
        self.assertEqual(parsed["experiment_report_schema_version"], EXPERIMENT_REPORT_SCHEMA_VERSION)
        self.assertEqual(parsed["app_version"], "1.0.0-rc.1")
        self.assertEqual(parsed["holdout_evaluation"]["latest_status"], "not_run")
        self.assertIsNone(parsed["cross_validation_results"][0]["pooled_metrics"]["r2"])
        self.assertEqual(parsed["privacy_and_scope"]["privacy_notice"], EXPERIMENT_PRIVACY_NOTICE)
        self.assertFalse(parsed["privacy_and_scope"]["raw_rows_included"])
        self.assertFalse(parsed["privacy_and_scope"]["fitted_estimator_state_included"])
        self.assertFalse(parsed["privacy_and_scope"]["partition_membership_included"])

    def test_markdown_determinism_and_injection_resistance(self) -> None:
        rec = self._sample_record(
            dataset_name='<script>alert("xss")</script>|evil\n# H1',
            target_col="![img](https://evil.example/x.png)|col",
        )
        m1 = export_experiment_report_markdown(rec)
        m2 = export_experiment_report_markdown(rec)
        self.assertEqual(m1, m2)
        self.assertNotIn("<script>", m1)
        self.assertNotIn("\n# H1", m1)
        self.assertNotIn("![img](https://evil.example/x.png)", m1)
        self.assertIn("&lt;script&gt;", m1)
        self.assertIn("not been executed", m1)


    def test_eda_076_and_077_markdown_completeness_and_plot_sample_stripping(self) -> None:
        spec = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")
        diag = build_regression_diagnostic_payload(
            [float(i) for i in range(600)],
            [float(i) + 0.5 for i in range(600)],
            scope="development_out_of_fold",
            max_points=500,
        )
        self.assertTrue(diag["is_sampled"])
        self.assertEqual(diag["sampled_points"], 500)
        self.assertEqual(diag["total_points"], 600)

        ho = HoldoutEvaluationRecord(
            evaluation_index=1,
            status="completed",
            model_name=spec.model_name,
            model_spec_fingerprint=spec.spec_fingerprint(),
            plan_fingerprint="plan_fp_123",
            dev_size=80,
            holdout_size=20,
            dev_holdout_predictor_overlap=0,
            holdout_class_counts=None,
            metrics={"mae": 3.25, "rmse": 4.5, "r2": 0.65, "residual_summary": {"n_evaluated": 20, "mean_residual": 0.1, "median_residual": 0.0, "std_residual": 1.2, "max_abs_error": 5.0}},
            warnings=(),
            diagnostic_payload=diag,
        )
        rec = ExperimentRecord(
            experiment_id="exp_0001",
            config_identity_fingerprint="cfg_fp_abc",
            original_dataset_fingerprint="orig_fp_xyz",
            plan_fingerprint="plan_fp_123",
            protocol_version=1,
            app_version="0.5.1-dev",
            dataset_name="Synthetic",
            target_col="y",
            feature_cols=("x1",),
            task_type="regression",
            status="completed",
            designated_baseline=spec.model_name,
            plan_summary={"original_row_count": 100, "cohort_row_count": 100, "dev_row_count": 80, "holdout_row_count": 20, "config": {"duplicate_policy": "group", "n_splits": 2}},
            model_specs=(spec,),
            model_results=({
                "model_name": spec.model_name,
                "status": "completed",
                "fold_results": [{"fold_index": 1, "status": "completed", "train_size": 40, "val_size": 40, "metrics": {"mae": 3.0, "rmse": 4.0, "r2": 0.5}, "error_message": None}],
                "fold_aggregates": {"mae": {"mean": 3.0, "std": 0.2}, "rmse": {"mean": 4.0, "std": 0.3}, "r2": {"mean": 0.5, "std": 0.05}},
                "pooled_metrics": {"mae": 3.1, "rmse": 4.1, "r2": 0.48, "residual_summary": {"n_evaluated": 80, "mean_residual": 0.0, "median_residual": 0.0, "std_residual": 1.0, "q25_residual": -0.5, "q75_residual": 0.5, "max_abs_error": 3.0}},
                "baseline_comparison": {"mae": {"improvement_delta": 0.0}},
                "diagnostic_payload": diag,
                "warnings": [],
            },),
            holdout_evaluations=(ho,),
            warnings=(),
            dependency_versions={"python": "3.11.2"},
        )

        raw_json = export_experiment_report_json(rec)
        # Bounded plotting samples must NEVER appear in default JSON report
        self.assertNotIn("actual_sample", raw_json)
        self.assertNotIn("predicted_sample", raw_json)

        md = export_experiment_report_markdown(rec)
        self.assertIn("Fold-Level Details", md)
        self.assertIn("Pooled OOF Residual Summary", md)
        self.assertIn("MAE=`3.2500`", md)
        self.assertIn("Holdout Residual Summary", md)


if __name__ == "__main__":
    unittest.main()
