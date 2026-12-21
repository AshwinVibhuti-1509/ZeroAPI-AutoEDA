"""Unit and adversarial regression tests for src/ml_sandbox.py & src/transformers.py (EDA-M01-R4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_sample_dataset
from src.ml_sandbox import train_baseline_model
from src.transformers import (
    LeakageSafePreprocessor,
    RareCategoryGrouper,
    SafeTypeNormalizer,
    TrainOnlyIQRWinsorizer,
)
from src.validation import ValidationError


def test_audit_repro_1_singleton_rare_class_rejected_with_validation_error() -> None:
    # EDA-004 Independent Reproduction 1: 19 A + 1 B MUST be rejected (never return 100% metrics)
    df = pd.DataFrame({
        "x": list(range(20)),
        "y": ["A"] * 19 + ["B"],
    })
    with pytest.raises(ValidationError, match="at least 2 observations per class"):
        train_baseline_model(
            df=df,
            target_col="y",
            feature_cols=["x"],
            model_name="Logistic Regression",
            task_type="classification",
            test_size=0.2,
            random_state=42,
        )


def test_audit_repro_2_rare_class_count_2_guarantees_both_train_and_test_support() -> None:
    # EDA-004 Independent Reproduction 2: 98 A + 2 B at test_size=0.2 MUST place class B in BOTH splits
    df = pd.DataFrame({
        "x": list(range(100)),
        "y": ["A"] * 98 + ["B"] * 2,
    })
    result = train_baseline_model(
        df=df,
        target_col="y",
        feature_cols=["x"],
        model_name="Logistic Regression",
        task_type="classification",
        test_size=0.2,
        random_state=42,
    )

    assert result["stratified"] is True
    assert result["global_class_labels"] == ["A", "B"]
    assert result["class_support"] is not None
    support = result["class_support_map"]
    assert support["B"]["train"] == 1
    assert support["B"]["test"] == 1
    assert support["A"]["train"] == 79
    assert support["A"]["test"] == 19
    assert result["train_test_predictor_overlap"] == 0


def test_infeasible_small_multiclass_raises_validation_error_no_silent_fallback() -> None:
    # EDA-004: 16 rows across 4 classes with test_size=0.15 -> n_test=3 < 4 classes MUST raise ValidationError
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "f1": rng.normal(0, 1, size=16),
        "f2": rng.normal(5, 2, size=16),
        "label": ["C0"] * 4 + ["C1"] * 4 + ["C2"] * 4 + ["C3"] * 4,
    })

    with pytest.raises(ValidationError, match="smaller than the number of classes"):
        train_baseline_model(
            df=df,
            target_col="label",
            feature_cols=["f1", "f2"],
            model_name="Random Forest Classifier",
            task_type="classification",
            test_size=0.15,
            n_estimators=20,
            max_depth=4,
            random_state=42,
        )


def test_metro_housing_without_property_id_has_zero_predictor_overlap() -> None:
    # EDA-003 & EDA-032: Independent audit reproduction on Metro Housing Market without property_id
    df = load_sample_dataset("Metro Housing Market", seed=42)
    features = [c for c in df.columns if c not in ("property_id", "sale_price")]

    res_group = train_baseline_model(
        df=df,
        target_col="sale_price",
        feature_cols=features,
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.2,
        duplicate_policy="group",
        random_state=42,
    )
    assert res_group["train_test_predictor_overlap"] == 0
    assert res_group["n_train"] + res_group["n_test"] == len(df)
    assert res_group["duplicate_rows_removed"] == 0

    res_dedup = train_baseline_model(
        df=df,
        target_col="sale_price",
        feature_cols=features,
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.2,
        duplicate_policy="deduplicate",
        random_state=42,
    )
    assert res_dedup["train_test_predictor_overlap"] == 0
    assert res_dedup["duplicate_rows_removed"] == 6
    assert res_dedup["n_train"] + res_dedup["n_test"] == len(df) - 6


def test_classification_group_split_zero_overlap_and_full_class_coverage() -> None:
    # EDA-003 & EDA-004 on bundled classification sample datasets without IDs
    for sample_name, id_col, target_col in [
        ("SaaS Customer Churn", "account_id", "churned"),
        ("Clinical Biomarkers", "patient_id", "risk_group"),
    ]:
        df = load_sample_dataset(sample_name, seed=42)
        features = [c for c in df.columns if c not in (id_col, target_col)]
        res = train_baseline_model(
            df=df,
            target_col=target_col,
            feature_cols=features,
            model_name="Logistic Regression",
            task_type="classification",
            test_size=0.2,
            duplicate_policy="group",
            random_state=42,
        )
        assert res["train_test_predictor_overlap"] == 0
        for lbl in res["global_class_labels"]:
            assert res["class_support_map"][lbl]["train"] >= 1
            assert res["class_support_map"][lbl]["test"] >= 1


def test_classification_group_split_rejects_single_predictor_group_class() -> None:
    # Class B has 4 rows, ALL with identical predictor x=999 -> cannot split overlap-free into train & test
    df = pd.DataFrame({
        "x": list(range(20)) + [999, 999, 999, 999],
        "y": ["A"] * 20 + ["B"] * 4,
    })
    with pytest.raises(ValidationError, match="fewer than 2 distinct predictor groups"):
        train_baseline_model(
            df=df,
            target_col="y",
            feature_cols=["x"],
            model_name="Logistic Regression",
            task_type="classification",
            test_size=0.2,
            duplicate_policy="group",
            random_state=42,
        )


def test_nullable_int64_features_do_not_crash_ml_sandbox_or_overlap_check() -> None:
    # EDA-032: Pandas nullable Int64 with pd.NA must work cleanly across duplicate grouping and fitting
    df = pd.DataFrame({
        "x_int": pd.Series([1, 2, 3, 4, pd.NA, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype="Int64"),
        "x_float": np.linspace(0.5, 8.0, 16),
        "y": np.linspace(10.0, 40.0, 16),
    })
    res = train_baseline_model(
        df=df,
        target_col="y",
        feature_cols=["x_int", "x_float"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.25,
        random_state=42,
    )
    assert res["train_test_predictor_overlap"] == 0
    assert res["numeric_metrics"]["r2"] is not None
    assert res["numeric_metrics"]["r2"] > 0.9


def test_constant_holdout_regression_target_reports_undefined_r2_not_zero() -> None:
    # EDA-031: When holdout y_test has zero variance, R² MUST be None / "N/A", never silent 0.0000
    df = pd.DataFrame({
        "x": list(range(10)),
        "y": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 20.0],
    })
    constant_hit = False
    for seed in range(50):
        res = train_baseline_model(
            df=df,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.2,
            random_state=seed,
        )
        if res["numeric_metrics"]["r2"] is None:
            assert "N/A" in res["metrics"]["R² Score"]
            assert any("zero target variance" in w for w in res["warnings"])
            assert res["numeric_metrics"]["mae"] is not None
            assert res["numeric_metrics"]["rmse"] is not None
            assert np.isfinite(res["numeric_metrics"]["mae"])
            assert np.isfinite(res["numeric_metrics"]["rmse"])
            constant_hit = True
            break
    assert constant_hit, "Expected at least one deterministic seed to hit a constant holdout split"


def test_constant_decimal_holdout_r2_is_none_not_huge_negative() -> None:
    # EDA-031 audit reproduction: y[[6, 7, 9]] = 0.1 produced R² = -2.79e35 due to float mean(0.1) != 0.1
    x = np.arange(15, dtype=float)
    y = np.arange(15, dtype=float)
    y[[6, 7, 9]] = 0.1
    df = pd.DataFrame({"x": x, "y": y})

    # Verify across seeds that whenever holdout is [0.1, 0.1, 0.1], R² is None (never catastrophic -1e35)
    for seed in range(100):
        res = train_baseline_model(
            df=df,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.2,
            random_state=seed,
        )
        r2_val = res["numeric_metrics"]["r2"]
        if r2_val is not None:
            assert abs(r2_val) < 1e6, f"Catastrophic float rounding R² detected: {r2_val}"

    # Direct guaranteed constant-decimal holdout: 5 predictor groups of 2 where 4 groups have y=0.1
    df_const_dec = pd.DataFrame({
        "x": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        "y": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 10.0, 20.0],
    })
    hit_const_dec = False
    for seed in range(25):
        res = train_baseline_model(
            df=df_const_dec,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.2,
            random_state=seed,
        )
        if res["numeric_metrics"]["r2"] is None:
            assert "N/A" in res["metrics"]["R² Score"]
            hit_const_dec = True
            break
    assert hit_const_dec, "Expected guaranteed constant-decimal [0.1, 0.1] holdout to report R²=None"


def test_negative_regression_r2_is_preserved() -> None:
    # EDA-037: Deterministic, seed-independent analytical fixture.
    # 5 predictor groups of 2 rows each; test_size=0.2 holds out exactly 1 group (2 rows).
    # For EVERY possible held-out group, exact closed-form OLS R² is in
    # {-10000.0, -360000/49 (-7346.9387755), -2500.0} — strictly <= -2500.0 for ANY seed!
    df = pd.DataFrame({
        "x": [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
        "y": [0.0, 2.0, 100.0, 102.0, 0.0, 2.0, 100.0, 102.0, 0.0, 2.0],
    })
    valid_analytical_r2 = (-10000.0, -360000.0 / 49.0, -2500.0)

    for seed in (0, 7, 42, 99):
        res = train_baseline_model(
            df=df,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.2,
            duplicate_policy="group",
            random_state=seed,
        )
        r2_val = res["numeric_metrics"]["r2"]
        assert r2_val is not None
        assert r2_val <= -2500.0
        assert any(
            np.isclose(r2_val, expected, rtol=1e-6, atol=1e-6) for expected in valid_analytical_r2
        ), f"Observed R² {r2_val} did not match exact analytical OLS values {valid_analytical_r2}"


def test_grouped_split_deviation_rejects_infeasible_audit_repro_and_reports_metadata() -> None:
    # EDA-038 audit reproduction: 4 groups of 50 rows, 2 classes, test_size=0.05 ->
    # minimum class-covering overlap-free holdout is 100 rows (50%, deviation 45% > 10%).
    df_audit = pd.DataFrame({
        "x": [0] * 50 + [1] * 50 + [2] * 50 + [3] * 50,
        "y": ["A"] * 100 + ["B"] * 100,
    })
    with pytest.raises(ValidationError, match="mathematically infeasible"):
        train_baseline_model(
            df=df_audit,
            target_col="y",
            feature_cols=["x"],
            model_name="Logistic Regression",
            task_type="classification",
            test_size=0.05,
            duplicate_policy="group",
            max_split_deviation=0.10,
            random_state=42,
        )

    # Feasible grouped split within max_split_deviation succeeds and exposes full split metadata
    # 10 groups of 2 rows each = 20 rows; test_size=0.22 -> requested 5 rows (25%), achieved 4 rows (20%)
    df_feasible = pd.DataFrame({
        "x": [i // 2 for i in range(20)],
        "y": [float(i * 2) for i in range(20)],
    })
    res = train_baseline_model(
        df=df_feasible,
        target_col="y",
        feature_cols=["x"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.22,
        duplicate_policy="group",
        max_split_deviation=0.10,
        random_state=42,
    )
    assert res["requested_test_size"] == 0.22
    assert res["requested_n_test"] == 5
    assert res["actual_n_test"] == 4
    assert np.isclose(res["actual_test_size"], 0.20)
    assert np.isclose(res["test_size_deviation"], 0.02)
    assert any("Grouped split fraction deviation" in w for w in res["warnings"])


def test_deduplicate_rejects_conflicting_targets_while_group_preserves_them() -> None:
    # EDA-041: Duplicate predictor row x=0 has conflicting target values (y=10 vs y=90)
    df_reg = pd.DataFrame({
        "x": [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "y": [10.0, 90.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
    })
    with pytest.raises(ValidationError, match="conflicting target values"):
        train_baseline_model(
            df=df_reg,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.25,
            duplicate_policy="deduplicate",
            random_state=42,
        )

    res_reg_group = train_baseline_model(
        df=df_reg,
        target_col="y",
        feature_cols=["x"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.25,
        duplicate_policy="group",
        random_state=42,
    )
    assert res_reg_group["duplicate_target_conflicts"] == 1
    assert res_reg_group["n_train"] + res_reg_group["n_test"] == len(df_reg)

    # Classification target conflict on repeated predictor row
    df_clf = pd.DataFrame({
        "x": [0, 0] + list(range(1, 19)),
        "y": ["A", "B"] + ["A"] * 9 + ["B"] * 9,
    })
    with pytest.raises(ValidationError, match="conflicting target values"):
        train_baseline_model(
            df=df_clf,
            target_col="y",
            feature_cols=["x"],
            model_name="Logistic Regression",
            task_type="classification",
            test_size=0.2,
            duplicate_policy="deduplicate",
            random_state=42,
        )


def test_mixed_type_categories_remain_distinct_in_ml_pipeline() -> None:
    # EDA-021 & EDA-039: int 1 vs str "1", bool True vs str "True", str "int:1", str "__OTHER__", None
    df_mix = pd.DataFrame({
        "mix": pd.Series([1, "1", True, "True", "int:1", "__OTHER__", "__NA__", None], dtype="object"),
    })
    norm = SafeTypeNormalizer()
    out = norm.fit_transform(df_mix)[:, 0]
    non_null_tokens = [v for v in out if not pd.isna(v)]
    assert len(non_null_tokens) == 7
    assert len(set(non_null_tokens)) == 7  # All 7 distinct typed values remain injective!
    assert pd.isna(out[7])

    # Column with ONLY [1, "1"] has 2 distinct typed categories -> MUST NOT be dropped as constant!
    df_two = pd.DataFrame({
        "id_like_mix": pd.Series([1, "1"] * 10, dtype="object"),
        "num": np.linspace(0.0, 1.0, 20),
    })
    prep = LeakageSafePreprocessor(max_categories=10)
    prep.fit(df_two)
    assert "id_like_mix" not in prep.dropped_constant_
    assert "id_like_mix" in prep.categorical_cols_


def test_ml_rejects_high_precision_int64_and_extreme_quadratic_overflow() -> None:
    # EDA-011: > 2^53 Int64 predictor or regression target must raise ValidationError
    big = 2**53 + 10
    df_big_x = pd.DataFrame({
        "x_big": pd.Series([big + i for i in range(12)], dtype="Int64"),
        "y": np.linspace(1.0, 12.0, 12),
    })
    with pytest.raises(ValidationError, match="precision"):
        train_baseline_model(
            df=df_big_x,
            target_col="y",
            feature_cols=["x_big"],
            model_name="Linear Regression",
            task_type="regression",
        )

    df_big_y = pd.DataFrame({
        "x": np.linspace(1.0, 12.0, 12),
        "y_big": pd.Series([big + i for i in range(12)], dtype="Int64"),
    })
    with pytest.raises(ValidationError, match="precision"):
        train_baseline_model(
            df=df_big_y,
            target_col="y_big",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
        )

    # EDA-040: Extreme magnitudes exceeding safe quadratic range (1e150) must raise ValidationError
    df_huge = pd.DataFrame({
        "x": np.linspace(1.0, 12.0, 12) * 1e200,
        "y": np.linspace(1.0, 12.0, 12),
    })
    with pytest.raises(ValidationError, match="extreme finite magnitude"):
        train_baseline_model(
            df=df_huge,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
        )


def test_missing_target_raises_validation_error_even_when_task_type_none() -> None:
    # EDA-036: Must raise ValidationError (not raw KeyError) when target_col is missing & task_type=None
    df = pd.DataFrame({"x": list(range(10)), "y": list(range(10))})
    with pytest.raises(ValidationError, match="does not exist"):
        train_baseline_model(
            df=df,
            target_col="does_not_exist",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type=None,
        )


def test_invalid_hyperparameters_raise_validation_error() -> None:
    # EDA-035: Reject invalid n_estimators, max_depth, max_categories, random_state, iqr_multiplier, max_split_deviation
    df = pd.DataFrame({"x": np.linspace(1, 20, 20), "y": np.linspace(2, 40, 20)})
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Random Forest Regressor", "regression", n_estimators=0)
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Random Forest Regressor", "regression", max_depth=0)
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Linear Regression", "regression", max_categories=0)
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Linear Regression", "regression", iqr_multiplier=-1.0)
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Linear Regression", "regression", max_split_deviation=0.0)
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Linear Regression", "regression", max_split_deviation=0.9)
    with pytest.raises(ValidationError):
        train_baseline_model(df, "y", ["x"], "Linear Regression", "regression", random_state=True)  # type: ignore[arg-type]


def test_rare_category_grouper_avoids_literal_other_sentinel_collision() -> None:
    # EDA-026: Literal "__OTHER__" category in X_train must remain distinct from grouped rare/unseen categories
    X_train = pd.DataFrame({
        "cat": ["__OTHER__"] * 10 + ["A"] * 8 + ["rare_1", "rare_2"],
    })
    grouper = RareCategoryGrouper(max_categories=2, other_label="__OTHER__")
    grouper.fit(X_train)

    assert grouper.other_labels_[0] != "__OTHER__"
    assert 0 in grouper.sentinel_collision_cols_

    X_test = pd.DataFrame({"cat": ["__OTHER__", "A", "rare_1", "brand_new_unseen"]})
    out = grouper.transform(X_test)[:, 0].tolist()
    assert out[0] == "str:__OTHER__"
    assert out[1] == "str:A"
    assert out[2] == grouper.other_labels_[0]
    assert out[3] == grouper.other_labels_[0]
    assert out[0] != out[2]


def test_early_encoded_feature_ceiling_rejects_before_onehot_fit() -> None:
    # EDA-036: Reject oversized projected encoded width BEFORE creating/fitting ColumnTransformer
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        f"c{i}": rng.choice([f"L{j}" for j in range(15)], size=60) for i in range(5)
    })
    prep = LeakageSafePreprocessor(max_categories=10, max_encoded_features=20)
    with pytest.raises(ValidationError, match="Projected encoded feature count"):
        prep.fit(df)
    assert not hasattr(prep, "column_transformer_")


def test_leakage_safe_preprocessor_fits_strictly_on_train_and_respects_zero_iqr() -> None:
    X_train = pd.DataFrame({
        "num": [10.0, 12.0, 14.0, 16.0, 18.0, np.nan, 11.0, 15.0],
        "sparse_zero_iqr": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
        "cat": ["A", "A", "B", "B", "A", "B", "A", "B"],
    })
    X_test = pd.DataFrame({
        "num": [1e9, -1e9, np.nan],
        "sparse_zero_iqr": [0.0, 100.0, 200.0],
        "cat": ["UNSEEN_TEST_CATEGORY", "A", np.nan],
    })

    winsor_unit = TrainOnlyIQRWinsorizer(multiplier=1.5)
    winsor_unit.fit(X_train[["num", "sparse_zero_iqr"]].to_numpy(dtype=float))
    assert 1 in winsor_unit.degenerate_columns_
    tx_w = winsor_unit.transform(X_test[["num", "sparse_zero_iqr"]].to_numpy(dtype=float))
    # Degenerate zero-IQR column MUST NOT collapse 100.0 / 200.0 to 0.0
    assert tx_w[1, 1] == 100.0
    assert tx_w[2, 1] == 200.0

    prep = LeakageSafePreprocessor(max_categories=5, winsorize_iqr=True)
    prep.fit(X_train)
    num_pipe = prep.column_transformer_.named_transformers_["num"]
    assert np.isclose(num_pipe.named_steps["imputer"].statistics_[0], 14.0)
    assert num_pipe.named_steps["iqr_cap"].upper_bounds_[0] < 30.0
    assert num_pipe.named_steps["scaler"].mean_[0] < 20.0

    X_test_tx = prep.transform(X_test)
    if hasattr(X_test_tx, "toarray"):
        X_test_tx = X_test_tx.toarray()
    assert np.all(np.isfinite(X_test_tx))


def test_explicit_regression_vs_classification_on_discrete_numeric_target() -> None:
    rng = np.random.default_rng(19)
    n = 80
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    rating = np.clip(np.round(3.0 + 0.9 * x1 - 0.5 * x2), 1, 5).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "rating": rating})

    reg_res = train_baseline_model(
        df=df,
        target_col="rating",
        feature_cols=["x1", "x2"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.2,
        random_state=42,
    )
    assert reg_res["task_type"] == "regression"
    assert "R² Score" in reg_res["metrics"]

    clf_res = train_baseline_model(
        df=df,
        target_col="rating",
        feature_cols=["x1", "x2"],
        model_name="Random Forest Classifier",
        task_type="classification",
        test_size=0.2,
        n_estimators=25,
        max_depth=5,
        random_state=42,
    )
    assert clf_res["task_type"] == "classification"
    assert "Accuracy" in clf_res["metrics"]
    for lbl in clf_res["global_class_labels"]:
        assert clf_res["class_support_map"][lbl]["train"] >= 1
        assert clf_res["class_support_map"][lbl]["test"] >= 1


def test_high_cardinality_categorical_is_memory_bounded() -> None:
    rng = np.random.default_rng(23)
    n = 400
    df = pd.DataFrame({
        "x_num": rng.normal(0, 1, size=n),
        "high_card_sku": [f"SKU-{i:04d}" for i in range(n)],
        "y": rng.normal(100, 15, size=n),
    })

    result = train_baseline_model(
        df=df,
        target_col="y",
        feature_cols=["x_num", "high_card_sku"],
        model_name="Linear Regression",
        task_type="regression",
        max_categories=15,
        test_size=0.2,
        random_state=42,
    )

    assert result["encoded_feature_count"] <= 17
    assert any("High-cardinality protection" in w for w in result["warnings"])


def test_pipeline_handles_inf_all_null_constant_and_mixed_type_features() -> None:
    rng = np.random.default_rng(31)
    n = 60
    x_signal = rng.normal(0, 1, size=n)
    x_with_inf = x_signal.copy()
    x_with_inf[3] = np.inf
    x_with_inf[12] = -np.inf
    x_with_inf[21] = np.nan

    df = pd.DataFrame({
        "signal_inf": x_with_inf,
        "all_null_feat": [np.nan] * n,
        "constant_feat": [7.0] * n,
        "mixed_feat": [1, "alpha", 2.5, None] * (n // 4),
        "target": 3.5 * x_signal + 10.0 + rng.normal(0, 0.2, size=n),
    })
    df.loc[0, "target"] = np.inf
    df.loc[1, "target"] = np.nan

    result = train_baseline_model(
        df=df,
        target_col="target",
        feature_cols=["signal_inf", "all_null_feat", "constant_feat", "mixed_feat"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.2,
        random_state=42,
    )

    assert result["dropped_target_rows"] == 2
    assert "all_null_feat" in result["dropped_features"]
    assert "constant_feat" in result["dropped_features"]
    assert result["numeric_metrics"]["r2"] is not None
    assert result["numeric_metrics"]["r2"] > 0.85


def test_incompatible_model_and_task_raises_validation_error() -> None:
    df = pd.DataFrame({"x": np.arange(20, dtype=float), "y": np.arange(20, dtype=float) * 2})
    with pytest.raises(ValidationError, match="incompatible"):
        train_baseline_model(
            df=df,
            target_col="y",
            feature_cols=["x"],
            model_name="Logistic Regression",
            task_type="regression",
        )


def test_eda_043_rare_category_grouper_mixed_type_contract_and_no_double_encoding() -> None:
    # EDA-043 audit reproduction: standalone mixed-type [1, "int:1", True, "bool:True"] MUST NOT collide
    X_mix = pd.DataFrame({
        "x": pd.Series([1, "int:1", True, "bool:True"], dtype=object),
    })
    grouper_raw = RareCategoryGrouper(max_categories=5)
    out_raw = grouper_raw.fit_transform(X_mix)[:, 0].tolist()
    assert out_raw == ["int:1", "str:int:1", "bool:True", "str:bool:True"]
    assert len(set(out_raw)) == 4

    # Explicit input_mode="encoded" accepts pre-encoded tokens without double encoding
    norm = SafeTypeNormalizer(always_typed=True)
    X_pre = norm.fit_transform(X_mix)
    grouper_enc = RareCategoryGrouper(max_categories=5, input_mode="encoded")
    out_enc = grouper_enc.fit_transform(X_pre)[:, 0].tolist()
    assert out_enc == ["int:1", "str:int:1", "bool:True", "str:bool:True"]

    # input_mode="encoded" MUST reject raw non-string objects explicitly
    with pytest.raises(ValidationError, match="input_mode='encoded'"):
        RareCategoryGrouper(max_categories=5, input_mode="encoded").fit(X_mix)

    # Full LeakageSafePreprocessor preserves all distinct categories + literal "__OTHER__"
    # with ZERO double-encoding ("str:str:" must never occur)
    X_pipe = pd.DataFrame({
        "cat": pd.Series(
            [1, "int:1", True, "bool:True", "__OTHER__"] * 4 + ["rare_a", "rare_b"],
            dtype=object,
        ),
        "num": np.linspace(0.0, 1.0, 22),
    })
    prep = LeakageSafePreprocessor(max_categories=5)
    prep.fit(X_pipe)
    names = prep.get_feature_names_out()
    assert not any("str:str:" in n for n in names), f"Double encoding detected: {names}"
    assert any(n.endswith("int:1") for n in names)
    assert any(n.endswith("str:int:1") for n in names)
    assert any(n.endswith("bool:True") for n in names)
    assert any(n.endswith("str:bool:True") for n in names)
    assert any(n.endswith("str:__OTHER__") for n in names)


def test_eda_045_split_deviation_enforced_consistently_across_all_paths() -> None:
    # EDA-045 audit repro 1 (unique-row regression): n=6, test_size=0.20 -> actual 2/6 (33.33%),
    # unavoidable deviation 13.33% > max_split_deviation=0.01 -> MUST raise ValidationError
    df_reg6 = pd.DataFrame({"x": list(range(6)), "y": np.arange(6, dtype=float)})
    with pytest.raises(ValidationError, match="max_split_deviation"):
        train_baseline_model(
            df=df_reg6,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.20,
            max_split_deviation=0.01,
            random_state=42,
        )

    # Same regression fixture succeeds when tolerance >= 0.1333, with exact decomposition & warning
    res_reg6 = train_baseline_model(
        df=df_reg6,
        target_col="y",
        feature_cols=["x"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.20,
        max_split_deviation=0.15,
        random_state=42,
    )
    assert res_reg6["actual_n_test"] == 2
    assert res_reg6["optimal_integer_n_test"] == 2
    assert np.isclose(res_reg6["actual_test_size"], 2.0 / 6.0)
    assert np.isclose(res_reg6["unavoidable_integer_deviation"], (2.0 / 6.0) - 0.20)
    assert np.isclose(res_reg6["test_size_deviation"], (2.0 / 6.0) - 0.20)
    assert res_reg6["group_induced_deviation"] == 0.0
    assert any("Unavoidable split fraction deviation" in w for w in res_reg6["warnings"])

    # EDA-045 audit repro 2 (unique-row classification): n=6, 2 classes, test_size=0.20, tol=0.01
    df_clf6 = pd.DataFrame({"x": list(range(6)), "y": ["A"] * 3 + ["B"] * 3})
    with pytest.raises(ValidationError, match="max_split_deviation"):
        train_baseline_model(
            df=df_clf6,
            target_col="y",
            feature_cols=["x"],
            model_name="Logistic Regression",
            task_type="classification",
            test_size=0.20,
            max_split_deviation=0.01,
            random_state=42,
        )

    res_clf6 = train_baseline_model(
        df=df_clf6,
        target_col="y",
        feature_cols=["x"],
        model_name="Logistic Regression",
        task_type="classification",
        test_size=0.20,
        max_split_deviation=0.15,
        random_state=42,
    )
    assert res_clf6["actual_n_test"] == 2
    assert np.isclose(res_clf6["unavoidable_integer_deviation"], (2.0 / 6.0) - 0.20)
    assert res_clf6["group_induced_deviation"] == 0.0
    assert any("Unavoidable split fraction deviation" in w for w in res_clf6["warnings"])

    # Deduplicated path also enforces max_split_deviation consistently (6 unique + 2 exact dups)
    df_dedup = pd.DataFrame({
        "x": [0, 0, 1, 1, 2, 3, 4, 5],
        "y": [0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    })
    with pytest.raises(ValidationError, match="max_split_deviation"):
        train_baseline_model(
            df=df_dedup,
            target_col="y",
            feature_cols=["x"],
            model_name="Linear Regression",
            task_type="regression",
            test_size=0.20,
            duplicate_policy="deduplicate",
            max_split_deviation=0.01,
            random_state=42,
        )

    # Grouped path decomposes unavoidable integer deviation (0.0) vs group-induced deviation (0.05)
    # 5 groups of 4 rows (n=20), test_size=0.25 -> optimal integer is 5/20=0.25 (unavoidable=0.0),
    # closest overlap-free grouped split is 1 group = 4/20=0.20 (group-induced=0.05).
    df_grp_dev = pd.DataFrame({
        "x": [i // 4 for i in range(20)],
        "y": [float(i) for i in range(20)],
    })
    res_grp_dev = train_baseline_model(
        df=df_grp_dev,
        target_col="y",
        feature_cols=["x"],
        model_name="Linear Regression",
        task_type="regression",
        test_size=0.25,
        duplicate_policy="group",
        max_split_deviation=0.10,
        random_state=42,
    )
    assert res_grp_dev["optimal_integer_n_test"] == 5
    assert res_grp_dev["actual_n_test"] == 4
    assert np.isclose(res_grp_dev["unavoidable_integer_deviation"], 0.0)
    assert np.isclose(res_grp_dev["test_size_deviation"], 0.05)
    assert np.isclose(res_grp_dev["group_induced_deviation"], 0.05)
    assert any("Grouped split fraction deviation" in w for w in res_grp_dev["warnings"])


def test_eda_046_train_only_iqr_winsorizer_translation_invariance() -> None:
    # EDA-046: TrainOnlyIQRWinsorizer must cap identically under large translations (a vs a + 1e16)
    a = np.array([[0.0], [2.0], [2.0], [6.0]], dtype=float)
    b = a + 1e16
    c = -a + 1e16

    w_a = TrainOnlyIQRWinsorizer(multiplier=1.5).fit(a)
    w_b = TrainOnlyIQRWinsorizer(multiplier=1.5).fit(b)
    w_c = TrainOnlyIQRWinsorizer(multiplier=1.5).fit(c)

    out_a = w_a.transform(a)
    out_b = w_b.transform(b)
    out_c = w_c.transform(c)

    assert int((out_a != a).sum()) == 1
    assert int((out_b != b).sum()) == 1
    assert int((out_c != c).sum()) == 1
    assert out_a[:, 0].tolist() == [0.0, 2.0, 2.0, 5.25]
    assert out_b[:, 0].tolist() == [1e16, 1e16 + 2.0, 1e16 + 2.0, 1e16 + 4.0]
    assert out_c[:, 0].tolist() == [1e16, 1e16 - 2.0, 1e16 - 2.0, 1e16 - 4.0]


