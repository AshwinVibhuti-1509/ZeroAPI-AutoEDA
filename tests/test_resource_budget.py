"""EDA-026 (EDA-M05): row-aware encoded-feature memory budget tests.

All fixtures are synthetic and bounded (largest frame here ~10 MiB). Large workloads are exercised
through the pure projection functions only, so no test ever attempts a large allocation.
"""

from __future__ import annotations

import tracemalloc
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.evaluation_plan import EvaluationPlanConfig, build_evaluation_plan
from src.experiment_tracker import ExperimentLedger, ModelSpec
from src.ml_sandbox import train_baseline_model
from src.model_evaluation import run_cross_validation_experiment, run_final_holdout_evaluation
from src.resource_budget import (
    BUDGET_ENV_VAR,
    DEFAULT_MAX_PROJECTED_BYTES,
    MIB,
    MIN_BUDGET_BYTES,
    SKLEARN_SPARSE_THRESHOLD,
    EncodedWidthProjection,
    ResourceBudget,
    encoded_matrix_bytes,
    enforce_allocation_budget,
    estimate_fit_allocation,
    estimate_transform_allocation,
    project_encoded_width,
    transform_intermediate_bytes,
)
from src.transformers import LeakageSafePreprocessor
from src.validation import ValidationError


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def _tall_narrow(n: int = 4000) -> pd.DataFrame:
    r = _rng(1)
    return pd.DataFrame({"x1": r.normal(size=n), "x2": r.normal(size=n)})


def _wide_numeric(n: int = 400, p: int = 120) -> pd.DataFrame:
    r = _rng(2)
    return pd.DataFrame(r.normal(size=(n, p)), columns=[f"f{i:03d}" for i in range(p)])


def _high_card(n: int = 3000, levels: int = 400) -> pd.DataFrame:
    r = _rng(3)
    return pd.DataFrame({
        "city": [f"city_{i}" for i in r.integers(0, levels, size=n)],
        "sku": [f"sku_{i}" for i in r.integers(0, levels, size=n)],
    })


def _mixed(n: int = 3000) -> pd.DataFrame:
    r = _rng(4)
    df = _high_card(n, 300)
    df["num_a"] = r.normal(size=n)
    df["num_b"] = r.integers(0, 100, size=n).astype("int64")
    df["seg"] = r.choice(["a", "b", "c"], size=n)
    return df


# --------------------------------------------------------------------------- configuration validation
def test_budget_configuration_validation() -> None:
    assert ResourceBudget().max_projected_bytes == DEFAULT_MAX_PROJECTED_BYTES == 2048 * MIB
    assert ResourceBudget.from_mib(512).max_projected_bytes == 512 * MIB
    for bad in (True, 1.5, "1024", None):
        with pytest.raises(ValidationError):
            ResourceBudget(max_projected_bytes=bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="between"):
        ResourceBudget(max_projected_bytes=MIN_BUDGET_BYTES - 1)
    for bad_margin in (0.99, float("nan"), float("inf"), 11.0, True):
        with pytest.raises(ValidationError):
            ResourceBudget(safety_margin=bad_margin)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ResourceBudget.from_mib(1.5)  # type: ignore[arg-type]


def test_budget_environment_override_and_rejection() -> None:
    assert ResourceBudget.from_environment({}) == ResourceBudget()
    assert ResourceBudget.from_environment({BUDGET_ENV_VAR: "  "}) == ResourceBudget()
    b = ResourceBudget.from_environment({BUDGET_ENV_VAR: "4096"})
    assert b.max_projected_bytes == 4096 * MIB and b.source.startswith("environment:")
    for raw in ("-5", "1e3", "abc", "8"):  # 8 MiB is below the 16 MiB floor
        with pytest.raises(ValidationError, match=BUDGET_ENV_VAR if raw != "8" else "between"):
            ResourceBudget.from_environment({BUDGET_ENV_VAR: raw})


def test_preprocessor_rejects_invalid_budget_object() -> None:
    with pytest.raises(ValidationError, match="ResourceBudget"):
        LeakageSafePreprocessor(resource_budget=1024).fit(_tall_narrow(50))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- projection fidelity
@pytest.mark.parametrize(
    "frame_factory, max_categories, expected_repr",
    [
        (_tall_narrow, 20, "dense"),
        (_wide_numeric, 20, "dense"),
        (lambda: _high_card(3000, 400), 50, "sparse"),
        (_mixed, 50, "sparse"),
        (lambda: _mixed().assign(seg=lambda d: d["seg"]), 2, "dense"),
    ],
)
def test_projection_matches_actual_width_and_sparse_representation(frame_factory, max_categories, expected_repr) -> None:
    X = frame_factory()
    proj = project_encoded_width(X, max_categories)
    prep = LeakageSafePreprocessor(max_categories=max_categories, max_encoded_features=10_000).fit(X)
    Xt = prep.transform(X)
    # Width projection is exact for frames without all-null/constant columns.
    assert proj.total_width == len(prep.get_feature_names_out()) == Xt.shape[1]
    # Representation mirrors ColumnTransformer(sparse_threshold=0.3) exactly.
    assert prep.column_transformer_.sparse_threshold == SKLEARN_SPARSE_THRESHOLD
    assert proj.representation == expected_repr
    assert sparse.issparse(Xt) == (expected_repr == "sparse") == bool(prep.column_transformer_.sparse_output_)
    if sparse.issparse(Xt):
        # Encoded sparse projection upper-bounds the actual CSR payload.
        actual = Xt.data.nbytes + Xt.indices.nbytes + Xt.indptr.nbytes
        assert encoded_matrix_bytes(X.shape[0], proj) >= actual
    else:
        assert encoded_matrix_bytes(X.shape[0], proj) == Xt.nbytes


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("frame_factory", [_tall_narrow, _wide_numeric, _high_card, _mixed])
def test_projection_upper_bounds_traced_python_allocations(frame_factory, phase) -> None:
    """tracemalloc (Python + NumPy allocations, not full RSS) peak stays below the projected raw peak."""
    X = frame_factory()
    prep = LeakageSafePreprocessor(max_categories=50, max_encoded_features=10_000)
    if phase == "transform":
        prep.fit(X)
    est = estimate_transform_allocation(len(X), project_encoded_width(X, 50), phase=phase)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        out = prep.fit_transform(X) if phase == "fit" else prep.transform(X)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out.shape[0] == len(X)
    assert peak - base <= est.raw_peak_bytes, (peak - base, est.to_dict())


# --------------------------------------------------------------------------- dimension-driven scenarios
def test_tall_narrow_wide_and_high_cardinality_scale_with_rows_and_width() -> None:
    narrow = EncodedWidthProjection(n_numeric=2, n_categorical_inputs=0, categorical_width=0)
    small = estimate_transform_allocation(10_000, narrow)
    tall = estimate_transform_allocation(10_000_000, narrow)
    assert small.within_budget
    assert tall.projected_peak_bytes > 900 * small.projected_peak_bytes  # linear in rows
    assert not estimate_transform_allocation(60_000_000, narrow).within_budget  # tall-narrow rejection

    wide = EncodedWidthProjection(n_numeric=500, n_categorical_inputs=0, categorical_width=0)
    assert not estimate_fit_allocation("Linear Regression", 200_000, 50_000, wide).within_budget
    assert estimate_fit_allocation("Linear Regression", 2_000, 500, wide).within_budget

    # High-cardinality categoricals stay sparse: memory grows with rows x inputs, not width.
    hc = EncodedWidthProjection(n_numeric=0, n_categorical_inputs=3, categorical_width=153)
    assert hc.representation == "sparse"
    assert encoded_matrix_bytes(100_000, hc) < 100_000 * 153 * 8 / 5
    # Mixed: numeric columns push density over 0.3 -> dense materialisation is accounted for.
    mixed_dense = EncodedWidthProjection(n_numeric=40, n_categorical_inputs=2, categorical_width=42)
    assert mixed_dense.representation == "dense"
    assert encoded_matrix_bytes(1_000, mixed_dense) == 1_000 * 82 * 8


def test_random_forest_tree_storage_and_parallel_builders_are_accounted() -> None:
    proj = EncodedWidthProjection(n_numeric=10, n_categorical_inputs=0, categorical_width=0)
    shallow = estimate_fit_allocation("Random Forest Regressor", 100_000, 20_000, proj, n_estimators=80, max_depth=8)
    deep = estimate_fit_allocation("Random Forest Regressor", 100_000, 20_000, proj, n_estimators=80, max_depth=None)
    comps_s, comps_d = dict(shallow.components), dict(deep.components)
    assert comps_s["forest_tree_storage"] == 80 * 511 * (64 + 8)
    assert comps_d["forest_tree_storage"] == 80 * (2 * 100_000 - 1) * (64 + 8)
    par = estimate_fit_allocation("Random Forest Regressor", 100_000, 20_000, proj, n_estimators=80, max_depth=8, n_jobs=4)
    assert dict(par.components)["forest_tree_builders"] == min(4, 80) * 100_000 * 32
    dummy = estimate_fit_allocation("Dummy Regressor (Mean)", 1_000, 100, proj)
    assert dummy.raw_peak_bytes == 1_100 * 8
    with pytest.raises(ValidationError, match="No resource model"):
        estimate_fit_allocation("Gradient Boosting", 10, 10, proj)


def test_exact_allocation_budget_boundary() -> None:
    proj = EncodedWidthProjection(n_numeric=8, n_categorical_inputs=0, categorical_width=0)
    est = estimate_transform_allocation(400_000, proj)
    exact = est.projected_peak_bytes
    assert exact >= MIN_BUDGET_BYTES
    at = estimate_transform_allocation(400_000, proj, budget=ResourceBudget(max_projected_bytes=exact))
    assert at.within_budget and enforce_allocation_budget(at) is at
    below = estimate_transform_allocation(400_000, proj, budget=ResourceBudget(max_projected_bytes=exact - 1))
    assert not below.within_budget
    with pytest.raises(ValidationError, match="Resource budget exceeded") as excinfo:
        enforce_allocation_budget(below)
    msg = str(excinfo.value)
    for fragment in ("400,000 training", "no rows or predictors", BUDGET_ENV_VAR, "not an exact measurement"):
        assert fragment in msg
    # The safety margin scales the raw estimate deterministically.
    assert exact == -(-est.raw_peak_bytes * 125 // 100)


def test_preprocessor_fit_boundary_and_rejection_before_materialisation() -> None:
    X = _tall_narrow(250_000).assign(x3=lambda d: d["x1"] * 2.0 + 1.0)
    projected = estimate_transform_allocation(len(X), project_encoded_width(X, 20), phase="fit").projected_peak_bytes
    assert projected >= MIN_BUDGET_BYTES

    ok = LeakageSafePreprocessor(resource_budget=ResourceBudget(max_projected_bytes=projected)).fit(X)
    assert ok.fit_allocation_estimate_.projected_peak_bytes == projected

    with mock.patch("src.transformers.ColumnTransformer.fit", side_effect=AssertionError("materialised")) as ct_fit:
        with pytest.raises(ValidationError, match="LeakageSafePreprocessor.fit"):
            LeakageSafePreprocessor(resource_budget=ResourceBudget(max_projected_bytes=projected - 1)).fit(X)
        ct_fit.assert_not_called()


def test_rejected_fit_allocates_far_less_than_projection() -> None:
    X = _mixed(60_000)
    budget = ResourceBudget(max_projected_bytes=MIN_BUDGET_BYTES)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        with pytest.raises(ValidationError, match="Resource budget exceeded"):
            LeakageSafePreprocessor(max_categories=50, resource_budget=budget).fit(X)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    projected = estimate_transform_allocation(len(X), project_encoded_width(X, 50), phase="fit").projected_peak_bytes
    assert peak - base < projected / 4


def test_validation_and_holdout_transforms_are_guarded() -> None:
    train = _high_card(1_000, 50)
    prep = LeakageSafePreprocessor(max_categories=50, resource_budget=ResourceBudget(max_projected_bytes=MIN_BUDGET_BYTES)).fit(train)
    assert prep.transform(train).shape[0] == 1_000
    huge_eval = _high_card(200_000, 50)
    with mock.patch("src.transformers.ColumnTransformer.transform", side_effect=AssertionError("materialised")) as ct_tr:
        with pytest.raises(ValidationError, match="validation/holdout rows"):
            prep.transform(huge_eval)
        ct_tr.assert_not_called()


def test_sparse_matrices_preserved_for_supported_estimators() -> None:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    X = _high_card(2_000, 300)
    prep = LeakageSafePreprocessor(max_categories=50).fit(X)
    Xt = prep.transform(X)
    assert sparse.issparse(Xt)
    y_reg = _rng(9).normal(size=len(X))
    LinearRegression().fit(Xt, y_reg)
    LogisticRegression(max_iter=200).fit(Xt, (y_reg > 0).astype(int))


# --------------------------------------------------------------------------- application integration
def _regression_frame(n: int) -> pd.DataFrame:
    r = _rng(11)
    df = _mixed(n)
    df["target"] = df["num_a"] * 3.0 + r.normal(size=n)
    return df


def test_sandbox_rejects_before_training_and_reports_estimate() -> None:
    df = _regression_frame(40_000)
    with mock.patch("src.ml_sandbox.Pipeline.fit", side_effect=AssertionError("trained")) as pfit:
        with pytest.raises(ValidationError, match=r"Resource budget exceeded \(Baseline ML Sandbox\)"):
            train_baseline_model(
                df, "target", ["city", "sku", "num_a", "num_b", "seg"], "Random Forest Regressor",
                task_type="regression", max_categories=50,
                resource_budget=ResourceBudget(max_projected_bytes=MIN_BUDGET_BYTES),
            )
        pfit.assert_not_called()

    small = _regression_frame(300)
    res_default = train_baseline_model(small, "target", ["num_a", "num_b", "seg"], "Linear Regression", task_type="regression")
    res_large = train_baseline_model(
        small, "target", ["num_a", "num_b", "seg"], "Linear Regression", task_type="regression",
        resource_budget=ResourceBudget.from_mib(65_536),
    )
    assert res_default["metrics"] == res_large["metrics"]  # budget never changes accepted results
    assert res_default["resource_estimate"]["within_budget"] is True
    assert res_default["resource_estimate"]["context"] == "Baseline ML Sandbox"


def _lab_plan(df: pd.DataFrame):
    cfg = EvaluationPlanConfig(
        target_col="target",
        feature_cols=tuple(c for c in df.columns if c != "target"),
        task_type="regression",
        n_splits=3,
        holdout_size=0.2,
        random_state=42,
    )
    return build_evaluation_plan(df, cfg)


def test_lab_cross_validation_and_holdout_reject_without_records() -> None:
    df = _regression_frame(20_000)
    extra = pd.DataFrame(_rng(12).normal(size=(len(df), 30)), columns=[f"z{i:02d}" for i in range(30)])
    df = pd.concat([df, extra], axis=1)  # dense mixed design: ~140 encoded features
    plan = _lab_plan(df)
    specs = (
        ModelSpec("Dummy Regressor (Mean)", "regression"),
        ModelSpec("Random Forest Regressor", "regression", n_estimators=50, max_depth=8, max_categories=50),
    )
    ledger = ExperimentLedger()
    tiny = ResourceBudget(max_projected_bytes=MIN_BUDGET_BYTES)
    with mock.patch("src.model_evaluation._fit_and_predict_single_split", side_effect=AssertionError("fitted")) as fit:
        with pytest.raises(ValidationError, match="Model Evaluation Laboratory cross-validation"):
            run_cross_validation_experiment(df, plan, specs, designated_baseline="Dummy Regressor (Mean)", ledger=ledger, resource_budget=tiny)
        with pytest.raises(ValidationError, match="Model Evaluation Laboratory reserved holdout"):
            run_final_holdout_evaluation(df, plan, specs[1], resource_budget=tiny)
        fit.assert_not_called()
    assert ledger.list_experiments() == ()
    assert ledger.get_holdout_consultation_summary(plan.original_dataset_fingerprint, plan.holdout_membership_fingerprint)["attempted"] == 0


def test_lab_results_identical_with_and_without_explicit_budget() -> None:
    df = _regression_frame(240).drop(columns=["city", "sku"])
    plan = _lab_plan(df)
    specs = (
        ModelSpec("Dummy Regressor (Mean)", "regression"),
        ModelSpec("Linear Regression", "regression", max_categories=20),
    )
    a = run_cross_validation_experiment(df, plan, specs, designated_baseline="Dummy Regressor (Mean)")
    b = run_cross_validation_experiment(
        df, plan, specs, designated_baseline="Dummy Regressor (Mean)", resource_budget=ResourceBudget.from_mib(65_536)
    )
    assert a.status == b.status == "completed"
    strip = lambda mrs: [{k: v for k, v in m.items() if k != "recorded_at_utc"} for m in mrs]  # noqa: E731
    assert strip(a.get_model_results_copy()) == strip(b.get_model_results_copy())
