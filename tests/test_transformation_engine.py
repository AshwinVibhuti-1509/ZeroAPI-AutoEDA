"""
Regression tests for Reproducible Transformation Engine, Provenance, Atomic Failure Handling,
No-Op Semantics, Bounded Undo/Redo, Original-Dataset ML Isolation, and EDA-M02-R1/R2 Hardening
(EDA-023, EDA-024, EDA-050, EDA-051, EDA-054, EDA-055, EDA-056, EDA-057).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dataset_identity import compute_dataframe_fingerprint, load_sample_with_identity
from src.health_report import apply_all_recommended_fixes
from src.ml_sandbox import train_baseline_model
from src.stats_core import StatisticalValidationError
from src.transformation_engine import (
    SUPPORTED_OPERATIONS,
    TransformationError,
    TransformationSession,
    apply_dataset_to_state,
    build_ml_evaluation_config,
    cache_ml_result,
    resolve_cached_ml_result,
    sync_session_views,
    validate_operation_parameters,
)
from src.transformation_recipe import export_session_recipe, replay_recipe_on_session
from src.validation import ValidationError


def test_all_seven_supported_operations_record_provenance_and_keep_original_immutable() -> None:
    # Construct a rich deterministic dataset exercising every single supported operation
    df_orig = pd.DataFrame({
        "id": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "x_inf": [1.0, 1.0, np.inf, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "x_miss": [10.0, 10.0, np.nan, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0],
        "x_iqr": [10.0, 10.0, 10.0, 11.0, 11.0, 12.0, 12.0, 12.0, 13.0, 13.0, 13.0, 500.0],
        "x_z": [0.0, 0.0, 0.0, 0.1, -0.1, 0.2, -0.2, 0.0, 0.1, -0.1, 0.0, 500.0],
        "x_skew": [0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 120.0],
        "target": [100.0, 100.0, np.nan, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0, 9999.0],
    })
    orig_snapshot = df_orig.copy(deep=True)
    orig_fp = compute_dataframe_fingerprint(df_orig)

    session = TransformationSession(df_orig)
    assert len(SUPPORTED_OPERATIONS) == 7

    # 1. drop_duplicates
    rec1 = session.apply_operation(
        "drop_duplicates",
        parameters={"subset": None},
        protected_columns=["id"],
        designated_target="target",
    )
    assert rec1.outcome == "applied"
    assert rec1.protection_scope == "row_removal"
    assert rec1.input_rows == 12 and rec1.output_rows == 11
    assert rec1.removed_rows == 1 and rec1.changed_cells == 0
    assert rec1.input_fingerprint == orig_fp
    assert rec1.output_fingerprint == session.current_fingerprint
    assert rec1.effective_protected_columns == ("id", "target")

    # 2. replace_infinite_with_nan
    rec2 = session.apply_operation(
        "replace_infinite_with_nan",
        protected_columns=["id"],
        designated_target="target",
    )
    assert rec2.outcome == "applied"
    assert rec2.protection_scope == "column_values"
    assert rec2.changed_cells == 1
    assert rec2.affected_columns == ("x_inf",)
    assert rec2.input_fingerprint == rec1.output_fingerprint
    assert rec2.output_fingerprint == session.current_fingerprint

    # 3. impute_missing_values (designated target 'target' MUST remain untouched!)
    rec3 = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median", "mixed_type_policy": "reject"},
        protected_columns=["id"],
        designated_target="target",
    )
    assert rec3.outcome == "applied"
    assert rec3.parameters == {"numeric_strategy": "median", "mixed_type_policy": "reject"}
    assert "target" in rec3.effective_protected_columns
    assert "target" not in rec3.affected_columns
    assert session.current_df["target"].isna().sum() == 1
    assert session.current_df["x_inf"].isna().sum() == 0
    assert session.current_df["x_miss"].isna().sum() == 0
    assert rec3.changed_cells == 2
    assert "per_column_fills" in rec3.fitted_parameters

    # 4. cap_outliers_iqr
    rec4 = session.apply_operation(
        "cap_outliers_iqr",
        parameters={"iqr_multiplier": 1.5},
        protected_columns=["id"],
        designated_target="target",
    )
    assert rec4.outcome == "applied"
    assert rec4.parameters == {"iqr_multiplier": 1.5}
    assert "target" not in rec4.affected_columns
    assert rec4.changed_cells >= 1
    assert "fences" in rec4.fitted_parameters

    # 5. log1p_transform_skewed on a separate fresh session (so x_skew still has extreme right skew)
    s_log = TransformationSession(df_orig)
    rec_log = s_log.apply_operation(
        "log1p_transform_skewed",
        parameters={"skew_threshold": 1.0},
        protected_columns=["id"],
        designated_target="target",
    )
    assert rec_log.outcome == "applied"
    assert "x_skew" in rec_log.affected_columns
    assert "target" not in rec_log.affected_columns
    expected_log = np.log1p(df_orig["x_skew"].to_numpy(dtype=float))
    np.testing.assert_allclose(s_log.current_df["x_skew"].to_numpy(dtype=float), expected_log)

    # 6. remove_outliers_zscore on a fresh session
    s_z = TransformationSession(df_orig)
    rec_z = s_z.apply_operation(
        "remove_outliers_zscore",
        parameters={"threshold": 2.5},
        protected_columns=["id"],
        designated_target="target",
    )
    assert rec_z.outcome == "applied"
    assert rec_z.protection_scope == "row_removal"
    assert rec_z.removed_rows >= 1
    assert rec_z.output_rows == len(df_orig) - rec_z.removed_rows

    # 7. apply_recommended_fixes matches health_report.apply_all_recommended_fixes() exactly
    s_rec = TransformationSession(df_orig)
    rec_all = s_rec.apply_operation(
        "apply_recommended_fixes",
        parameters={"cap_outliers": True, "mixed_type_policy": "reject"},
        protected_columns=["id"],
        designated_target="target",
    )
    expected_df, _ = apply_all_recommended_fixes(
        df_orig,
        protected_columns=["id"],
        designated_target="target",
        allow_target_modification=False,
        cap_outliers=True,
    )
    assert rec_all.outcome == "applied"
    assert list(rec_all.fitted_parameters["sequence"]) == [
        "drop_duplicates",
        "replace_infinite_with_nan",
        "impute_missing_values",
        "cap_outliers_iqr",
    ]
    pd.testing.assert_frame_equal(s_rec.current_df, expected_df, check_dtype=True, check_index_type=True)

    # Immutable original dataset never modified across any session
    pd.testing.assert_frame_equal(session.original_df, orig_snapshot, check_dtype=True, check_index_type=True)
    assert session.original_fingerprint == orig_fp


def test_protected_column_override_semantics_and_enforcement() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "target": [10.0, np.nan, 30.0]})
    session = TransformationSession(df)

    # Default: target is protected even if omitted from user protected_columns
    rec_safe = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=[],
        designated_target="target",
        allow_target_modification=False,
    )
    assert rec_safe.effective_protected_columns == ("target",)
    assert session.current_df["target"].isna().sum() == 1
    assert session.current_df["x"].isna().sum() == 0

    # Explicit override permits modifying designated target on the working copy
    rec_override = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=[],
        designated_target="target",
        allow_target_modification=True,
    )
    assert rec_override.allow_target_modification is True
    assert "target" not in rec_override.effective_protected_columns
    assert session.current_df["target"].isna().sum() == 0
    assert any("override active" in w.lower() for w in rec_override.warnings)
    # Original remains untouched
    assert session.original_df["target"].isna().sum() == 1


def test_atomic_rollback_on_failure_preserves_working_dataset_and_redo_branch() -> None:
    # Step 1 (drop_duplicates) succeeds, Step 2 (impute_missing_values) fails on mixed-type column
    df = pd.DataFrame({
        "a": [1.0, 1.0, 2.0, 3.0],
        "mixed": pd.Series([1, 1, "1", None], dtype="object"),
    })
    session = TransformationSession(df)
    rec1 = session.apply_operation("drop_duplicates")
    assert rec1.outcome == "applied"
    assert session.cursor == 1

    # Undo step 1 so we have a valid redo branch [rec1]
    session.undo()
    assert session.cursor == 0
    assert session.can_redo is True
    fp_before = session.current_fingerprint
    df_before = session.current_df

    # 1. Failed single operation must not corrupt state or invalidate redo branch
    with pytest.raises(ValidationError):
        session.apply_operation(
            "impute_missing_values",
            parameters={"numeric_strategy": "median", "mixed_type_policy": "reject"},
        )
    assert session.cursor == 0
    assert session.can_redo is True
    assert len(session.redo_records) == 1
    assert session.current_fingerprint == fp_before
    pd.testing.assert_frame_equal(session.current_df, df_before, check_dtype=True, check_index_type=True)

    # 2. Failed atomic apply_recommended_fixes (step 1 drop_duplicates succeeds, step 3 impute fails!)
    #    must roll back ALL constituent steps atomically and still keep redo branch intact!
    with pytest.raises(ValidationError):
        session.apply_operation(
            "apply_recommended_fixes",
            parameters={"cap_outliers": False, "mixed_type_policy": "reject"},
        )
    assert session.cursor == 0
    assert session.can_redo is True
    assert len(session.redo_records) == 1
    assert session.current_fingerprint == fp_before
    pd.testing.assert_frame_equal(session.current_df, df_before, check_dtype=True, check_index_type=True)

    # 3. Unknown operation and invalid parameter also leave state and redo intact
    with pytest.raises(TransformationError):
        session.apply_operation("eval_arbitrary_code")
    with pytest.raises(TransformationError):
        session.apply_operation("cap_outliers_iqr", parameters={"iqr_multiplier": -1.0})
    assert session.cursor == 0
    assert session.can_redo is True


def test_noop_operations_do_not_pollute_history_or_destroy_redo_branch() -> None:
    df = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [10.0, np.nan, 30.0]},
        index=pd.Index([100, 200, 300], name="custom_idx"),
    )
    session = TransformationSession(df)

    # Apply one real edit, then undo so a redo branch exists
    rec_real = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=[],
        designated_target=None,
    )
    assert rec_real.outcome == "applied"
    session.undo()
    assert session.cursor == 0
    assert session.can_redo is True

    # Drop duplicates with 0 duplicates on custom index -> exact no-op (index preserved!)
    rec_noop_dup = session.apply_operation("drop_duplicates")
    assert rec_noop_dup.outcome == "no_op"
    assert rec_noop_dup.changed_cells == 0
    assert rec_noop_dup.removed_rows == 0
    assert session.cursor == 0
    assert len(session.active_records) == 0
    assert session.can_redo is True
    pd.testing.assert_frame_equal(session.current_df, df, check_dtype=True, check_index_type=True)

    # Impute missing when the only missing column is protected -> exact no-op
    rec_noop_imp = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=["y"],
    )
    assert rec_noop_imp.outcome == "no_op"
    assert session.cursor == 0
    assert session.can_redo is True


def test_sequential_undo_redo_branching_reset_and_dtype_preservation() -> None:
    df = pd.DataFrame({
        "int_col": pd.Series([1, 1, 2, pd.NA, 4], dtype="Int64"),
        "bool_col": pd.Series([True, True, False, pd.NA, True], dtype="boolean"),
        "float_col": pd.Series([1.0, 1.0, np.inf, 4.0, 5.0], dtype="float64"),
        "cat_col": pd.Categorical(["A", "A", "B", "A", "B"], categories=["A", "B"], ordered=True),
    })
    session = TransformationSession(df)
    state0 = session.current_df

    r1 = session.apply_operation("drop_duplicates")
    assert r1.outcome == "applied"
    state1 = session.current_df

    r2 = session.apply_operation("replace_infinite_with_nan")
    assert r2.outcome == "applied"
    state2 = session.current_df

    r3 = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=["bool_col"],
    )
    assert r3.outcome == "applied"
    state3 = session.current_df

    assert session.cursor == 3
    assert session.can_undo is True and session.can_redo is False

    # Sequential undo: 3 -> 2 -> 1 -> 0 with strict dtype & index equality
    assert session.undo() == r3
    pd.testing.assert_frame_equal(session.current_df, state2, check_dtype=True, check_index_type=True)
    assert session.undo() == r2
    pd.testing.assert_frame_equal(session.current_df, state1, check_dtype=True, check_index_type=True)
    assert session.undo() == r1
    pd.testing.assert_frame_equal(session.current_df, state0, check_dtype=True, check_index_type=True)
    assert session.undo() is None

    # Sequential redo: 0 -> 1 -> 2 -> 3
    assert session.redo() == r1
    pd.testing.assert_frame_equal(session.current_df, state1, check_dtype=True, check_index_type=True)
    assert session.redo() == r2
    pd.testing.assert_frame_equal(session.current_df, state2, check_dtype=True, check_index_type=True)
    assert session.redo() == r3
    pd.testing.assert_frame_equal(session.current_df, state3, check_dtype=True, check_index_type=True)
    assert session.redo() is None

    # Undo 1 step and commit a NEW branch -> invalidates abandoned redo step r3
    session.undo()
    assert session.cursor == 2 and len(session.redo_records) == 1
    r_branch = session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "mean"},
        protected_columns=["bool_col"],
    )
    assert r_branch.outcome == "applied"
    assert session.cursor == 3
    assert session.can_redo is False
    assert len(session.redo_records) == 0
    assert session.active_records[-1].parameters["numeric_strategy"] == "mean"

    # Reset Original restores immutable original without mutating it
    session.reset_original()
    assert session.cursor == 0
    assert session.can_undo is False and session.can_redo is False
    pd.testing.assert_frame_equal(session.current_df, state0, check_dtype=True, check_index_type=True)
    pd.testing.assert_frame_equal(session.original_df, state0, check_dtype=True, check_index_type=True)


def test_bounded_snapshot_count_and_memory_eviction_preserve_active_recipe_and_full_undo() -> None:
    df = pd.DataFrame({
        "a": [1.0, 1.0, np.inf, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 500.0],
        "b": [10.0, 10.0, 10.0, np.nan, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
        "c": [0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.5, 1.0, 80.0],
    })

    # Case A: Small snapshot count bound (max_undo_snapshots=1)
    session_count = TransformationSession(df, max_undo_snapshots=1)
    states = [session_count.current_df]
    ops = [
        ("drop_duplicates", {}),
        ("replace_infinite_with_nan", {}),
        ("impute_missing_values", {"numeric_strategy": "median"}),
        ("cap_outliers_iqr", {"iqr_multiplier": 1.5}),
        ("log1p_transform_skewed", {"skew_threshold": 1.0}),
    ]
    for op_name, params in ops:
        rec = session_count.apply_operation(op_name, parameters=params)
        assert rec.outcome == "applied"
        states.append(session_count.current_df)
        assert session_count.retained_snapshot_count <= 1

    assert len(session_count.active_records) == 5
    assert session_count.evicted_snapshot_count >= 3

    # Full undo all the way back to state 0 transparently reconstructs evicted snapshots!
    for step_idx in range(4, -1, -1):
        session_count.undo()
        assert session_count.retained_snapshot_count <= 1
        pd.testing.assert_frame_equal(
            session_count.current_df, states[step_idx], check_dtype=True, check_index_type=True
        )

    # Full redo all the way forward to state 5
    for step_idx in range(1, 6):
        session_count.redo()
        assert session_count.retained_snapshot_count <= 1
        pd.testing.assert_frame_equal(
            session_count.current_df, states[step_idx], check_dtype=True, check_index_type=True
        )

    # Case B: Tight snapshot memory budget (budget=1 byte -> zero cached snapshots, full recipe retained)
    session_mem = TransformationSession(df, max_undo_snapshots=20, snapshot_memory_budget_bytes=1)
    for op_name, params in ops:
        rec = session_mem.apply_operation(op_name, parameters=params)
        assert rec.outcome == "applied"
        assert session_mem.retained_snapshot_count == 0
        assert session_mem.retained_snapshot_bytes == 0

    assert len(session_mem.active_records) == 5
    assert session_mem.evicted_snapshot_count >= 4
    pd.testing.assert_frame_equal(session_mem.current_df, states[5], check_dtype=True, check_index_type=True)
    session_mem.undo()
    pd.testing.assert_frame_equal(session_mem.current_df, states[4], check_dtype=True, check_index_type=True)


def test_original_dataset_ml_isolation_preserved_after_exploratory_transforms() -> None:
    df_sample, identity = load_sample_with_identity("Metro Housing Market", seed=42)
    session = TransformationSession(df_sample, identity=identity)

    ml_before = train_baseline_model(
        df=session.get_original_df_copy(),
        target_col="sale_price",
        feature_cols=["sqft_living", "bedrooms", "lot_acres", "home_age_years", "transit_score", "district"],
        model_name="Linear Regression",
        task_type="regression",
        random_state=42,
    )

    # Heavily modify exploratory working dataset
    session.apply_operation(
        "apply_recommended_fixes",
        parameters={"cap_outliers": True},
        protected_columns=["property_id"],
        designated_target="sale_price",
    )
    session.apply_operation(
        "log1p_transform_skewed",
        parameters={"skew_threshold": 1.0},
        protected_columns=["property_id"],
        designated_target="sale_price",
    )
    assert session.current_fingerprint != session.original_fingerprint

    # Validated ML continues evaluating on immutable original dataset with identical results
    ml_after = train_baseline_model(
        df=session.get_original_df_copy(),
        target_col="sale_price",
        feature_cols=["sqft_living", "bedrooms", "lot_acres", "home_age_years", "transit_score", "district"],
        model_name="Linear Regression",
        task_type="regression",
        random_state=42,
    )
    assert ml_before["metrics"] == ml_after["metrics"]
    assert ml_before["n_train"] == ml_after["n_train"]
    assert ml_before["n_test"] == ml_after["n_test"]
    assert ml_after["train_test_predictor_overlap"] == 0


def test_eda_050_public_exception_contracts_and_strict_parameter_type_validation() -> None:
    df = pd.DataFrame({"x": [1.0, 1.0, 2.0, 3.0], "y": [10.0, 10.0, 20.0, 30.0]})
    session = TransformationSession(df)
    session.apply_operation("drop_duplicates")
    session.undo()
    fp_before = session.current_fingerprint
    snap_before = session.retained_snapshot_count

    # Invalid numeric thresholds must raise TransformationError with StatisticalValidationError chained
    for op_name, param_key in (
        ("cap_outliers_iqr", "iqr_multiplier"),
        ("remove_outliers_zscore", "threshold"),
        ("log1p_transform_skewed", "skew_threshold"),
    ):
        for bad_val in (-1.0, 0.0, float("nan"), float("inf"), True, "1.5"):
            with pytest.raises(TransformationError) as exc_info:
                session.apply_operation(op_name, parameters={param_key: bad_val})
            assert isinstance(exc_info.value.__cause__, StatisticalValidationError)

    # Scalar, dictionary, and string column-list inputs must raise TransformationError (never TypeError!)
    for bad_subset in (123, {"x": 1}, "x", [123], [""], []):
        with pytest.raises(TransformationError):
            session.apply_operation("drop_duplicates", parameters={"subset": bad_subset})

    # Non-string parameter keys and invalid protected_columns types raise TransformationError
    with pytest.raises(TransformationError):
        validate_operation_parameters("drop_duplicates", {1: "x"})  # type: ignore[dict-item]
    with pytest.raises(TransformationError):
        session.apply_operation("drop_duplicates", protected_columns={"x": 1})  # type: ignore[arg-type]
    with pytest.raises(TransformationError):
        session.apply_operation("drop_duplicates", protected_columns=123)  # type: ignore[arg-type]

    # Invalid session bounds also translate StatisticalValidationError -> TransformationError
    with pytest.raises(TransformationError) as exc_bounds:
        TransformationSession(df, max_undo_snapshots=-1)
    assert isinstance(exc_bounds.value.__cause__, StatisticalValidationError)

    # All failed operations preserved working state, fingerprints, cursor, snapshots, and redo history
    assert session.cursor == 0
    assert session.can_redo is True
    assert len(session.redo_records) == 1
    assert session.current_fingerprint == fp_before
    assert session.retained_snapshot_count == snap_before


def test_eda_051_immutable_provenance_records_survive_mutation_attempts_with_evicted_snapshots() -> None:
    # Exact EDA-AUD-007 reproduction with max_undo_snapshots=0
    df = pd.DataFrame({"x": [1.0, 1.0, 10.0, None]})
    session = TransformationSession(df, max_undo_snapshots=0)

    record = session.apply_operation("impute_missing_values", {"numeric_strategy": "median"})
    expected_after = session.current_df

    # External mutation attempts on returned record, active_records, nested fitted_parameters MUST fail
    with pytest.raises(TypeError):
        record.parameters["numeric_strategy"] = "mean"  # type: ignore[index]
    with pytest.raises(TypeError):
        record.fitted_parameters["per_column_fills"]["x"]["fill_value"] = 999.0  # type: ignore[index]
    with pytest.raises(TypeError):
        session.active_records[0].parameters["numeric_strategy"] = "mean"  # type: ignore[index]

    # Exported audit & recipe dicts are completely independent copies
    audit_copy = record.to_audit_dict()
    audit_copy["parameters"]["numeric_strategy"] = "mean"
    audit_copy["fitted_parameters"]["per_column_fills"]["x"]["fill_value"] = 999.0

    recipe_dict_copy = record.to_recipe_operation_dict()
    recipe_dict_copy["parameters"]["numeric_strategy"] = "mean"

    # Undo, redo (forcing replay since max_undo_snapshots=0), and recipe replay MUST succeed cleanly
    undone = session.undo()
    assert undone is not None
    with pytest.raises(TypeError):
        undone.parameters["numeric_strategy"] = "mean"  # type: ignore[index]
    with pytest.raises(TypeError):
        session.redo_records[0].parameters["numeric_strategy"] = "mean"  # type: ignore[index]

    redone = session.redo()
    assert redone is not None
    assert redone.parameters["numeric_strategy"] == "median"
    assert redone.fitted_parameters["per_column_fills"]["x"]["fill_value"] == 1.0
    pd.testing.assert_frame_equal(session.current_df, expected_after, check_dtype=True, check_index_type=True)

    # Full recipe export & replay remains deterministic
    recipe = export_session_recipe(session)
    fresh = TransformationSession(df)
    replay_recipe_on_session(fresh, recipe, commit=True)
    pd.testing.assert_frame_equal(fresh.current_df, expected_after, check_dtype=True, check_index_type=True)


def test_eda_054_subset_deduplication_rejects_conflicting_protected_and_target_values() -> None:
    # 1. Classification target conflict (exact EDA-AUD-007 reproduction)
    df_cls = pd.DataFrame({"x": [1, 1], "target": ["A", "B"]})
    session_cls = TransformationSession(df_cls)
    fp_cls = session_cls.current_fingerprint
    with pytest.raises(TransformationError, match="Subset deduplication.*rejected"):
        session_cls.apply_operation(
            "drop_duplicates",
            parameters={"subset": ["x"]},
            designated_target="target",
        )
    assert session_cls.current_fingerprint == fp_cls
    assert len(session_cls.current_df) == 2

    # 2. Regression numeric target conflict
    df_reg = pd.DataFrame({"x": [10.0, 10.0, 20.0], "y_target": [100.0, 250.0, 300.0]})
    session_reg = TransformationSession(df_reg)
    with pytest.raises(TransformationError, match="y_target"):
        session_reg.apply_operation(
            "drop_duplicates",
            parameters={"subset": ["x"]},
            designated_target="y_target",
        )
    assert len(session_reg.current_df) == 3

    # 3. Protected identifier column conflict
    df_id = pd.DataFrame({"customer_id": [1, 2, 3], "email": ["a@x", "a@x", "b@x"]})
    session_id = TransformationSession(df_id)
    with pytest.raises(TransformationError, match="customer_id"):
        session_id.apply_operation(
            "drop_duplicates",
            parameters={"subset": ["email"]},
            protected_columns=["customer_id"],
        )
    assert len(session_id.current_df) == 3

    # 4. Explicit override succeeds, discloses conflicts & discarded rows, preserves first target (no aggregation),
    #    and replays deterministically via recipe
    rec_override = session_cls.apply_operation(
        "drop_duplicates",
        parameters={"subset": ["x"], "allow_conflicting_protected_values": True},
        designated_target="target",
    )
    assert rec_override.outcome == "applied"
    assert rec_override.removed_rows == 1
    assert session_cls.current_df["target"].tolist() == ["A"]
    assert rec_override.fitted_parameters["deduplication_mode"] == "subset"
    assert list(rec_override.fitted_parameters["conflicting_protected_columns"]) == ["target"]
    assert rec_override.fitted_parameters["conflicting_groups"] == 1
    assert rec_override.fitted_parameters["conflicting_rows_discarded"] == 1
    assert any("allow_conflicting_protected_values=True" in w for w in rec_override.warnings)
    assert not any("exact full-row duplicates" in w for w in rec_override.warnings)

    recipe = export_session_recipe(session_cls)
    fresh_cls = TransformationSession(df_cls)
    replay_recipe_on_session(fresh_cls, recipe, commit=True)
    pd.testing.assert_frame_equal(fresh_cls.current_df, session_cls.current_df, check_dtype=True)

    # 5. Non-conflicting subset duplicates AND legitimate full-row duplicates still succeed cleanly
    df_ok_subset = pd.DataFrame({"x": [1, 1, 2], "note": ["u", "v", "w"], "target": ["A", "A", "B"]})
    s_ok = TransformationSession(df_ok_subset)
    rec_ok = s_ok.apply_operation("drop_duplicates", parameters={"subset": ["x"]}, designated_target="target")
    assert rec_ok.outcome == "applied" and rec_ok.removed_rows == 1

    df_full_dup = pd.DataFrame({"x": [1, 1, 2], "target": ["A", "A", "B"]})
    s_full = TransformationSession(df_full_dup)
    rec_full = s_full.apply_operation("drop_duplicates", parameters={"subset": None}, designated_target="target")
    assert rec_full.outcome == "applied"
    assert rec_full.removed_rows == 1
    assert rec_full.fitted_parameters["deduplication_mode"] == "full_row"


def test_eda_055_composite_operation_distinguishes_distinct_changed_cells_from_events_and_propagates_warnings() -> None:
    # Exact EDA-AUD-007 reproduction: [inf, 1.0, 2.0] -> inf->NaN (event 1), NaN->1.5 (event 2),
    # only 1 distinct cell actually changed!
    df = pd.DataFrame({"x": [float("inf"), 1.0, 2.0]})
    session = TransformationSession(df)
    rec = session.apply_operation("apply_recommended_fixes", parameters={"cap_outliers": False})

    assert rec.outcome == "applied"
    assert rec.changed_cells == 1
    assert rec.total_modification_events == 2
    assert rec.removed_rows == 0
    assert rec.dtype_only_changed_columns == ()
    assert rec.fitted_parameters["cell_comparison_scope"] == "full_input_vs_output"
    assert rec.fitted_parameters["distinct_changed_cells"] == 1
    assert rec.fitted_parameters["total_modification_events"] == 2
    assert session.current_df["x"].tolist() == [1.5, 1.0, 2.0]

    # Composite with row removal + protected target: distinct retained cells measured against post-dedup rows
    # and constituent warnings propagated into parent record
    df_with_dup = pd.DataFrame({
        "x": [1.0, 1.0, float("inf"), 3.0],
        "target": [10.0, 10.0, 20.0, 30.0],
    })
    s_dup = TransformationSession(df_with_dup)
    rec_dup = s_dup.apply_operation(
        "apply_recommended_fixes",
        parameters={"cap_outliers": False},
        designated_target="target",
    )
    assert rec_dup.removed_rows == 1
    assert rec_dup.changed_cells == 1  # single retained cell (row 1, col 'x') changed from inf -> 2.0
    assert rec_dup.total_modification_events == 2  # inf->NaN + NaN->2.0
    assert rec_dup.fitted_parameters["cell_comparison_scope"] == "retained_rows_post_row_removal"
    assert any("full-row deduplication" in w for w in rec_dup.warnings)


def test_eda_056_cached_ml_result_attribution_detects_config_drift_and_preserves_across_exploratory_cleaning() -> None:
    df_a, id_a = load_sample_with_identity("Metro Housing Market", seed=42)
    df_b, id_b = load_sample_with_identity("SaaS Customer Churn", seed=42)

    state: dict = {}
    apply_dataset_to_state(state, df_a, id_a)

    base_cfg = build_ml_evaluation_config(
        dataset_fingerprint=id_a.parsed_fingerprint,
        target_col="sale_price",
        feature_cols=["sqft_living", "bedrooms"],
        model_name="Random Forest Regressor",
        task_type="regression",
        test_size=0.20,
        n_estimators=80,
        max_depth=8,
        max_categories=20,
        winsorize_iqr_in_fold=False,
        duplicate_policy="group",
        max_split_deviation=0.10,
        random_state=42,
    )
    fake_result = {"model_name": "Random Forest Regressor", "metrics": {"R2": "0.85"}}
    cache_ml_result(state, base_cfg, fake_result)

    # Exact match -> fresh
    fresh_view = resolve_cached_ml_result(state, id_a.parsed_fingerprint, base_cfg)
    assert fresh_view["status"] == "fresh"
    assert fresh_view["result"] is fake_result

    # Applying exploratory cleaning changes df_current, NOT df_original -> cached ML result MUST stay fresh!
    session: TransformationSession = state["tx_session"]
    session.apply_operation("drop_duplicates", designated_target="sale_price", protected_columns=["property_id"])
    sync_session_views(state, session)
    assert session.current_fingerprint != session.original_fingerprint
    after_clean_view = resolve_cached_ml_result(state, session.original_fingerprint, base_cfg)
    assert after_clean_view["status"] == "fresh"
    assert after_clean_view["result"] is fake_result

    # Changing ANY evaluation control marks the cached result stale and reports exact differences
    drift_cases = [
        ("target_col", {"target_col": "bedrooms"}),
        ("feature_cols", {"feature_cols": ["sqft_living"]}),
        ("model_name", {"model_name": "Linear Regression"}),
        ("task_type", {"task_type": "classification"}),
        ("test_size", {"test_size": 0.25}),
        ("n_estimators", {"n_estimators": 100}),
        ("max_depth", {"max_depth": 12}),
        ("max_categories", {"max_categories": 10}),
        ("winsorize_iqr_in_fold", {"winsorize_iqr_in_fold": True}),
        ("duplicate_policy", {"duplicate_policy": "deduplicate"}),
        ("max_split_deviation", {"max_split_deviation": 0.15}),
        ("random_state", {"random_state": 99}),
    ]
    base_kwargs = {
        "dataset_fingerprint": id_a.parsed_fingerprint,
        "target_col": "sale_price",
        "feature_cols": ["sqft_living", "bedrooms"],
        "model_name": "Random Forest Regressor",
        "task_type": "regression",
        "test_size": 0.20,
        "n_estimators": 80,
        "max_depth": 8,
        "max_categories": 20,
        "winsorize_iqr_in_fold": False,
        "duplicate_policy": "group",
        "max_split_deviation": 0.10,
        "random_state": 42,
    }
    for _, override in drift_cases:
        cfg_changed = build_ml_evaluation_config(**{**base_kwargs, **override})
        view = resolve_cached_ml_result(state, id_a.parsed_fingerprint, cfg_changed)
        assert view["status"] == "stale"
        assert view["cached_config"] == base_cfg
        assert len(view["differences"]) >= 1

    # Dataset replacement invalidates cached ML result cleanly
    replaced = apply_dataset_to_state(state, df_b, id_b)
    assert replaced is True
    assert state["last_ml_result"] is None
    cfg_b = build_ml_evaluation_config(**{**base_kwargs, "dataset_fingerprint": id_b.parsed_fingerprint})
    assert resolve_cached_ml_result(state, id_b.parsed_fingerprint, cfg_b)["status"] == "missing"


def test_eda_057_session_ownership_isolation_under_cow_and_inplace_buffer_mutation() -> None:
    df = pd.DataFrame({
        "x": np.array([1.0, 1.0, np.nan, 4.0], dtype="float64"),
        "i": pd.Series([10, 10, 20, 30], dtype="Int64"),
    })
    df.attrs["meta"] = {"source": ["initial"]}
    expected_orig_fp = compute_dataframe_fingerprint(df)

    with pd.option_context("mode.copy_on_write", True):
        session = TransformationSession(df)
        rec = session.apply_operation("drop_duplicates")
        assert rec.outcome == "applied"
        expected_cur_fp = session.current_fingerprint

        orig_view = session.original_df
        cur_view = session.current_df

        # External mutations on input df and returned views (including backing NumPy buffers & attrs)
        for target_frame in (df, orig_view, cur_view):
            buf = target_frame["x"].to_numpy(copy=False)
            if buf.flags.writeable:
                buf[0] = -99999.0
            target_frame.attrs["meta"]["source"].append("tampered")
            target_frame.iloc[0, 0] = -88888.0

        # Session's internal immutable original, current, and undo/redo states MUST remain uncorrupted
        assert compute_dataframe_fingerprint(session.original_df) == expected_orig_fp
        assert compute_dataframe_fingerprint(session.current_df) == expected_cur_fp
        assert session.original_df["x"].iloc[0] == 1.0
        assert session.current_df["x"].iloc[0] == 1.0
        assert session.original_df.attrs["meta"]["source"] == ["initial"]

        session.undo()
        assert compute_dataframe_fingerprint(session.current_df) == expected_orig_fp
        session.redo()
        assert compute_dataframe_fingerprint(session.current_df) == expected_cur_fp

