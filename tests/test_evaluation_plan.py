"""
Regression Suite for Duplicate-Aware Evaluation Planning (EDA-M04 / v0.5.0-dev).
Pure Pandas/NumPy/SciPy (executes in sandbox via unittest and locally via pytest).
"""

from __future__ import annotations

import dataclasses
import unittest

import numpy as np
import pandas as pd

from src.data_loader import load_sample_dataset
from src.dataset_identity import compute_dataframe_fingerprint
from src.evaluation_plan import (
    EVALUATION_PROTOCOL_VERSION,
    EvaluationPlanConfig,
    build_evaluation_plan,
    validate_plan_against_dataset,
)
from src.validation import ValidationError


class TestEvaluationPlan(unittest.TestCase):
    def _make_regression_df(self, n: int = 40) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        return pd.DataFrame({
            "x1": rng.normal(10.0, 2.0, size=n),
            "x2": rng.choice(["A", "B", "C"], size=n),
            "y": rng.normal(100.0, 15.0, size=n),
        })

    def _make_classification_df(self, n_per_class: int = 20) -> pd.DataFrame:
        rng = np.random.default_rng(456)
        rows = []
        for cls in ("low", "med", "high"):
            for i in range(n_per_class):
                rows.append({
                    "f1": float(rng.normal(0.0, 1.0) + i * 0.01),
                    "f2": f"cat_{i % 4}",
                    "target": cls,
                })
        return pd.DataFrame(rows)

    def test_deterministic_split_plans_and_seed_sensitivity(self) -> None:
        df = self._make_regression_df(40)
        cfg1 = EvaluationPlanConfig(target_col="y", feature_cols=("x1", "x2"), task_type="regression", n_splits=5, random_state=42)
        cfg2 = EvaluationPlanConfig(target_col="y", feature_cols=("x1", "x2"), task_type="regression", n_splits=5, random_state=42)
        cfg3 = EvaluationPlanConfig(target_col="y", feature_cols=("x1", "x2"), task_type="regression", n_splits=5, random_state=99)

        p1 = build_evaluation_plan(df, cfg1)
        p2 = build_evaluation_plan(df, cfg2)
        p3 = build_evaluation_plan(df, cfg3)

        self.assertEqual(p1.protocol_version, EVALUATION_PROTOCOL_VERSION)
        self.assertEqual(p1.plan_fingerprint, p2.plan_fingerprint)
        self.assertEqual(p1.holdout_positions, p2.holdout_positions)
        self.assertNotEqual(p1.plan_fingerprint, p3.plan_fingerprint)

    def test_grouped_duplicate_isolation_and_conflicting_targets(self) -> None:
        # 12 distinct predictor groups, 3 rows each; group 0 has conflicting classification targets
        rows = []
        for g in range(12):
            for r in range(3):
                lbl = ("A" if r % 2 == 0 else "B") if g == 0 else ("A" if g % 2 == 0 else "B")
                rows.append({"x": float(g), "y": lbl})
        df = pd.DataFrame(rows)
        fp_before = compute_dataframe_fingerprint(df)

        # Group policy: preserves conflicting targets atomically with zero predictor overlap
        cfg_grp = EvaluationPlanConfig(
            target_col="y", feature_cols=("x",), task_type="classification", n_splits=3, holdout_size=0.25, duplicate_policy="group", max_split_deviation=0.15, random_state=7
        )
        plan = build_evaluation_plan(df, cfg_grp)
        self.assertEqual(compute_dataframe_fingerprint(df), fp_before)
        self.assertEqual(plan.conflicting_target_group_count, 1)
        self.assertEqual(plan.dev_holdout_predictor_overlap, 0)
        self.assertEqual(plan.max_fold_predictor_overlap, 0)

        # Verify every dev row appears in validation exactly once and zero holdout rows appear in folds
        val_all = [pos for f in plan.folds for pos in f.val_positions]
        self.assertEqual(sorted(val_all), list(plan.dev_positions))
        self.assertTrue(set(plan.dev_positions).isdisjoint(plan.holdout_positions))

        # Deduplicate policy: must reject conflicting targets explicitly
        cfg_dedup = EvaluationPlanConfig(
            target_col="y", feature_cols=("x",), task_type="classification", n_splits=3, holdout_size=0.25, duplicate_policy="deduplicate", random_state=7
        )
        with self.assertRaises(ValidationError):
            build_evaluation_plan(df, cfg_dedup)

    def test_duplicate_dataframe_index_labels_safe(self) -> None:
        df = self._make_regression_df(30)
        df.index = [0] * len(df)  # all duplicate index labels!
        cfg = EvaluationPlanConfig(target_col="y", feature_cols=("x1", "x2"), task_type="regression", n_splits=4, random_state=11)
        plan = build_evaluation_plan(df, cfg)
        self.assertEqual(len(set(plan.cohort_original_positions)), 30)
        self.assertEqual(plan.cohort_original_positions, tuple(range(30)))

    def test_infeasible_rare_class_and_group_constrained_k_never_silently_reduced(self) -> None:
        # Rare class 'rare' appears in only 3 distinct groups -> n_splits=5 + holdout needs 6 groups -> must raise!
        rows = [{"x": float(i), "y": "common"} for i in range(30)]
        rows.extend([{"x": float(100 + i), "y": "rare"} for i in range(3)])
        df = pd.DataFrame(rows)
        cfg = EvaluationPlanConfig(target_col="y", feature_cols=("x",), task_type="classification", n_splits=5, random_state=42)
        with self.assertRaises(ValidationError) as ctx:
            build_evaluation_plan(df, cfg)
        self.assertIn("n_splits", str(ctx.exception))

        # Invalid fold counts rejected
        with self.assertRaises(ValidationError):
            EvaluationPlanConfig(target_col="y", feature_cols=("x",), task_type="classification", n_splits=1)
        with self.assertRaises(ValidationError):
            EvaluationPlanConfig(target_col="y", feature_cols=("x",), task_type="classification", n_splits=11)

    def test_incompatible_plan_reuse_and_immutability(self) -> None:
        df = self._make_regression_df(30)
        cfg = EvaluationPlanConfig(target_col="y", feature_cols=("x1", "x2"), task_type="regression", n_splits=3, random_state=42)
        plan = build_evaluation_plan(df, cfg)

        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.plan_fingerprint = "tampered"  # type: ignore[misc]

        # Incompatible dataset rejected
        df_other = df.copy()
        df_other.iloc[0, 0] = 99999.0
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(plan, df_other, cfg)

        # Incompatible config rejected
        cfg_other = EvaluationPlanConfig(target_col="y", feature_cols=("x1",), task_type="regression", n_splits=3, random_state=42)
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(plan, df, cfg_other)

    def test_three_synthetic_datasets_produce_valid_zero_overlap_plans(self) -> None:
        cases = [
            ("Metro Housing Market", "sale_price", "property_id", "regression"),
            ("SaaS Customer Churn", "churned", "account_id", "classification"),
            ("Clinical Biomarkers", "risk_group", "patient_id", "classification"),
        ]
        for name, target, id_col, task in cases:
            df = load_sample_dataset(name, seed=42)
            feats = tuple(c for c in df.columns if c not in (target, id_col))
            cfg = EvaluationPlanConfig(
                target_col=target,
                feature_cols=feats,
                task_type=task,  # type: ignore[arg-type]
                n_splits=5,
                holdout_size=0.20,
                duplicate_policy="group",
                random_state=42,
            )
            plan = build_evaluation_plan(df, cfg)
            self.assertEqual(len(plan.folds), 5)
            self.assertEqual(plan.dev_holdout_predictor_overlap, 0)
            self.assertEqual(plan.max_fold_predictor_overlap, 0)


    def test_eda_071_tampered_plan_fold_holdout_counts_and_fingerprint_rejected(self) -> None:
        df = pd.DataFrame({"x": range(30), "y": range(30)})
        cfg = EvaluationPlanConfig("y", ("x",), "regression", n_splits=3)
        plan = build_evaluation_plan(df, cfg)

        # Exact audit reproduction: leak val + holdout into fold 0 train_positions
        fold = plan.folds[0]
        bad_fold = dataclasses.replace(
            fold,
            train_positions=(fold.train_positions + fold.val_positions + plan.holdout_positions),
        )
        bad_plan_fold = dataclasses.replace(plan, folds=(bad_fold,) + plan.folds[1:])
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(bad_plan_fold, df)

        # Tampered holdout membership
        bad_plan_ho = dataclasses.replace(plan, holdout_positions=plan.holdout_positions[:-1])
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(bad_plan_ho, df)

        # Tampered overlap / counts
        bad_plan_cnt = dataclasses.replace(plan, dev_holdout_predictor_overlap=1)
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(bad_plan_cnt, df)

        # Forged plan fingerprint
        bad_plan_fp = dataclasses.replace(plan, plan_fingerprint="0" * 64)
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(bad_plan_fp, df)


    def test_eda_071_r2_tampered_holdout_size_metadata_rejected(self) -> None:
        df = pd.DataFrame({"x": range(30), "y": range(30)})
        plan = build_evaluation_plan(df, EvaluationPlanConfig("y", ("x",), "regression", n_splits=3, holdout_size=0.25))
        bad_plan = dataclasses.replace(
            plan,
            requested_holdout_size=0.99,
            achieved_holdout_size=0.99,
            holdout_size_deviation=0.0,
        )
        with self.assertRaises(ValidationError):
            validate_plan_against_dataset(bad_plan, df)


if __name__ == "__main__":
    unittest.main()
