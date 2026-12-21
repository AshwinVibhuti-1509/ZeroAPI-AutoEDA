"""
Regression Suite for Session-Local Experiment Tracking Ledger (EDA-M04 / v0.5.0-dev).
Pure Python stdlib (executes in sandbox via unittest and locally via pytest).
"""

from __future__ import annotations

import dataclasses
import unittest

from src.validation import ValidationError

from src.experiment_tracker import (
    ExperimentLedger,
    ExperimentRecord,
    HoldoutEvaluationRecord,
    ModelSpec,
    build_experiment_config_identity,
)


class TestExperimentTracker(unittest.TestCase):
    def _make_record(
        self,
        ledger: ExperimentLedger,
        *,
        orig_fp: str = "orig_fp_1",
        plan_fp: str = "plan_fp_1",
        cfg_fp: str = "cfg_fp_1",
        recorded_at: str = "2026-01-01T00:00:00Z",
    ) -> ExperimentRecord:
        spec = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")
        return ExperimentRecord(
            experiment_id=ledger.next_experiment_id(),
            config_identity_fingerprint=cfg_fp,
            original_dataset_fingerprint=orig_fp,
            plan_fingerprint=plan_fp,
            protocol_version=1,
            app_version="0.5.2-dev",
            dataset_name="Synthetic",
            target_col="y",
            feature_cols=("x1",),
            task_type="regression",
            status="completed",
            designated_baseline="Dummy Regressor (Mean)",
            plan_summary={"cohort_row_count": 50},
            model_specs=(spec,),
            model_results=({"model_name": "Dummy Regressor (Mean)", "status": "completed"},),
            holdout_evaluations=(),
            warnings=(),
            dependency_versions={"python": "3.11.2"},
            recorded_at_utc=recorded_at,
        )

    def test_config_identity_independent_of_timestamps_and_immutability(self) -> None:
        s1 = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")
        s2 = ModelSpec(model_name="Linear Regression", task_type="regression")
        id1 = build_experiment_config_identity("origA", "planA", (s1, s2), "Dummy Regressor (Mean)")
        id2 = build_experiment_config_identity("origA", "planA", (s1, s2), "Dummy Regressor (Mean)")
        id3 = build_experiment_config_identity("origA", "planB", (s1, s2), "Dummy Regressor (Mean)")
        self.assertEqual(id1, id2)
        self.assertNotEqual(id1, id3)

        ledger = ExperimentLedger()
        rec = ledger.record_experiment(self._make_record(ledger))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec.status = "failed"  # type: ignore[misc]
        # External mutation of returned copy cannot corrupt stored ledger record
        mr_copy = rec.get_model_results_copy()
        mr_copy[0]["status"] = "MUTATED"
        self.assertEqual(ledger.get_active_experiment().model_results[0]["status"], "completed")  # type: ignore[union-attr]

    def test_fresh_stale_invalidated_and_exploratory_cleaning_isolation(self) -> None:
        ledger = ExperimentLedger()
        ledger.record_experiment(self._make_record(ledger, orig_fp="orig_1", plan_fp="plan_1", cfg_fp="cfg_1"))

        # Exploratory cleaning never changes original_dataset_fingerprint -> stays fresh!
        st_fresh = ledger.resolve_active_state(
            current_original_dataset_fingerprint="orig_1",
            current_plan_fingerprint="plan_1",
            current_config_identity_fingerprint="cfg_1",
        )
        self.assertEqual(st_fresh["status"], "fresh")

        # Config change on same dataset -> stale with disclosed difference
        st_stale = ledger.resolve_active_state(
            current_original_dataset_fingerprint="orig_1",
            current_plan_fingerprint="plan_2",
            current_config_identity_fingerprint="cfg_2",
        )
        self.assertEqual(st_stale["status"], "stale")
        self.assertEqual(len(st_stale["differences"]), 2)

        # Dataset replacement -> invalidated
        st_inv = ledger.resolve_active_state(
            current_original_dataset_fingerprint="orig_NEW",
            current_plan_fingerprint="plan_1",
            current_config_identity_fingerprint="cfg_1",
        )
        self.assertEqual(st_inv["status"], "invalidated")

    def test_bounded_history_and_holdout_preservation(self) -> None:
        ledger = ExperimentLedger(max_experiments=3)
        for i in range(5):
            ledger.record_experiment(self._make_record(ledger, cfg_fp=f"cfg_{i}"))
        self.assertEqual(ledger.count, 3)
        ids = [r.experiment_id for r in ledger.list_experiments()]
        self.assertEqual(ids, ["exp_0003", "exp_0004", "exp_0005"])

        rec5 = ledger.get_experiment("exp_0005")
        assert rec5 is not None
        sp5 = rec5.model_specs[0]
        ho = HoldoutEvaluationRecord(
            evaluation_index=1,
            status="completed",
            model_name=sp5.model_name,
            model_spec_fingerprint=sp5.spec_fingerprint(),
            plan_fingerprint=rec5.plan_fingerprint,
            dev_size=40,
            holdout_size=10,
            dev_holdout_predictor_overlap=0,
            holdout_class_counts=None,
            metrics={"n_evaluated": 10, "mae": 1.25, "rmse": 1.5},
            warnings=(),
        )
        updated = ledger.attach_holdout_evaluation("exp_0005", ho)
        self.assertEqual(len(updated.holdout_evaluations), 1)
        self.assertEqual(updated.holdout_evaluations[0].status, "completed")


    def test_eda_072_recursive_immutability_and_incompatible_holdout_rejection(self) -> None:
        ledger = ExperimentLedger()
        rec = ledger.record_experiment(self._make_record(ledger))

        # Direct nested mutation of stored record must raise TypeError (MappingProxyType)
        with self.assertRaises(TypeError):
            rec.model_results[0]["status"] = "MUTATED"  # type: ignore[index]

        # Duplicate experiment_id rejected
        with self.assertRaises(ValidationError):
            ledger.record_experiment(rec)

        spec = rec.model_specs[0]
        # Wrong plan_fingerprint rejected atomically
        bad_plan_ho = HoldoutEvaluationRecord(
            evaluation_index=1,
            status="completed",
            model_name=spec.model_name,
            model_spec_fingerprint=spec.spec_fingerprint(),
            plan_fingerprint="WRONG_PLAN_FP",
            dev_size=40,
            holdout_size=10,
            dev_holdout_predictor_overlap=0,
            holdout_class_counts=None,
            metrics={"mae": 1.0},
            warnings=(),
        )
        with self.assertRaises(ValidationError):
            ledger.attach_holdout_evaluation(rec.experiment_id, bad_plan_ho)
        self.assertEqual(len(ledger.get_experiment(rec.experiment_id).holdout_evaluations), 0)  # type: ignore[union-attr]

        # Wrong model_spec_fingerprint rejected atomically
        bad_model_ho = HoldoutEvaluationRecord(
            evaluation_index=1,
            status="completed",
            model_name=spec.model_name,
            model_spec_fingerprint="WRONG_SPEC_FP",
            plan_fingerprint=rec.plan_fingerprint,
            dev_size=40,
            holdout_size=10,
            dev_holdout_predictor_overlap=0,
            holdout_class_counts=None,
            metrics={"mae": 1.0},
            warnings=(),
        )
        with self.assertRaises(ValidationError):
            ledger.attach_holdout_evaluation(rec.experiment_id, bad_model_ho)

    def test_eda_075_cross_experiment_holdout_consultation_tracking_and_eviction(self) -> None:
        ledger = ExperimentLedger(max_experiments=2)
        spec = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")

        def _make_with_ho_fp(exp_id: str, plan_fp: str) -> ExperimentRecord:
            return ExperimentRecord(
                experiment_id=exp_id,
                config_identity_fingerprint=f"cfg_{exp_id}",
                original_dataset_fingerprint="orig_ds_1",
                plan_fingerprint=plan_fp,
                protocol_version=1,
                app_version="0.5.1-dev",
                dataset_name="Synth",
                target_col="y",
                feature_cols=("x1",),
                task_type="regression",
                status="completed",
                designated_baseline=spec.model_name,
                plan_summary={"dev_row_count": 40, "holdout_row_count": 10, "holdout_membership_fingerprint": "SHARED_HO_FP"},
                model_specs=(spec,),
                model_results=({"model_name": spec.model_name, "status": "completed"},),
                holdout_evaluations=(),
                warnings=(),
                dependency_versions={"python": "3.11.2"},
            )

        r1 = ledger.record_experiment(_make_with_ho_fp("exp_0001", "plan_A"))
        ho1 = HoldoutEvaluationRecord(
            evaluation_index=1, status="completed", model_name=spec.model_name,
            model_spec_fingerprint=spec.spec_fingerprint(), plan_fingerprint="plan_A",
            dev_size=40, holdout_size=10, dev_holdout_predictor_overlap=0,
            holdout_class_counts=None, metrics={"n_evaluated": 10, "mae": 2.0, "rmse": 2.5}, warnings=(),
        )
        ledger.attach_holdout_evaluation("exp_0001", ho1)

        # Second experiment with different plan_fp but SAME reserved holdout membership
        r2 = ledger.record_experiment(_make_with_ho_fp("exp_0002", "plan_B"))
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_ds_1", "SHARED_HO_FP")["attempted"], 1)
        ho2 = HoldoutEvaluationRecord(
            evaluation_index=2, status="completed", model_name=spec.model_name,
            model_spec_fingerprint=spec.spec_fingerprint(), plan_fingerprint="plan_B",
            dev_size=40, holdout_size=10, dev_holdout_predictor_overlap=0,
            holdout_class_counts=None, metrics={"n_evaluated": 10, "mae": 1.8, "rmse": 2.2}, warnings=(),
        )
        ledger.attach_holdout_evaluation("exp_0002", ho2)
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_ds_1", "SHARED_HO_FP")["attempted"], 2)

        # Evict exp_0001 via FIFO -> consultation count must persist!
        ledger.record_experiment(_make_with_ho_fp("exp_0003", "plan_C"))
        self.assertEqual(ledger.count, 2)
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_ds_1", "SHARED_HO_FP")["attempted"], 2)

        # Missing current plan/config identity must NEVER resolve as 'fresh'
        st = ledger.resolve_active_state(
            current_original_dataset_fingerprint="orig_ds_1",
            current_plan_fingerprint=None,
            current_config_identity_fingerprint=None,
        )
        self.assertEqual(st["status"], "stale")


    def test_eda_072_075_r2_holdout_attachment_integrity_and_atomicity(self) -> None:
        ledger = ExperimentLedger()
        spec = ModelSpec(model_name="Dummy Regressor (Mean)", task_type="regression")
        rec = ExperimentRecord(
            experiment_id="exp_0001",
            config_identity_fingerprint="cfg_1",
            original_dataset_fingerprint="orig_1",
            plan_fingerprint="plan_1",
            protocol_version=1,
            app_version="0.5.2-dev",
            dataset_name="Synth",
            target_col="y",
            feature_cols=("x",),
            task_type="regression",
            status="completed",
            designated_baseline=spec.model_name,
            plan_summary={"dev_row_count": 24, "holdout_row_count": 6, "holdout_membership_fingerprint": "ho_fp_1"},
            model_specs=(spec,),
            model_results=({"model_name": spec.model_name, "status": "completed"},),
            holdout_evaluations=(),
            warnings=(),
            dependency_versions={"python": "3.11.2"},
        )
        ledger.record_experiment(rec)

        valid_ho = HoldoutEvaluationRecord(
            evaluation_index=1, status="completed", model_name=spec.model_name,
            model_spec_fingerprint=spec.spec_fingerprint(), plan_fingerprint="plan_1",
            dev_size=24, holdout_size=6, dev_holdout_predictor_overlap=0,
            holdout_class_counts=None, metrics={"n_evaluated": 6, "mae": 1.0, "rmse": 1.2}, warnings=(),
        )
        ledger.attach_holdout_evaluation("exp_0001", valid_ho)
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_1", "ho_fp_1")["attempted"], 1)

        # A. Same genuine record attached twice -> rejected, counters unchanged
        with self.assertRaises(ValidationError):
            ledger.attach_holdout_evaluation("exp_0001", valid_ho)
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_1", "ho_fp_1")["attempted"], 1)

        # B. Unsupported status "not_run" -> rejected, counters unchanged
        bad_status = dataclasses.replace(valid_ho, evaluation_index=2, status="not_run", metrics=None)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            ledger.attach_holdout_evaluation("exp_0001", bad_status)
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_1", "ho_fp_1")["attempted"], 1)

        # C. Contradictory n_evaluated=999 on 6-row holdout -> rejected, counters unchanged
        bad_support = dataclasses.replace(valid_ho, evaluation_index=2, metrics={"mae": 999.0, "rmse": 999.0, "n_evaluated": 999})
        with self.assertRaises(ValidationError):
            ledger.attach_holdout_evaluation("exp_0001", bad_support)
        self.assertEqual(ledger.get_holdout_consultation_summary("orig_1", "ho_fp_1")["attempted"], 1)
        self.assertEqual(len(ledger.get_experiment("exp_0001").holdout_evaluations), 1)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
