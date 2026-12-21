"""
Regression tests for Versioned JSON Transformation Recipes & Deterministic Replay
(EDA-M02-FINAL / EDA-023, EDA-050, EDA-051, EDA-052, EDA-053, EDA-058, EDA-059, EDA-061).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from src.dataset_identity import load_sample_with_identity
from src.transformation_engine import (
    OPERATION_SCHEMA_VERSION,
    TransformationError,
    TransformationSession,
)
from src.transformation_recipe import (
    ENGINE_VERSION,
    RECIPE_SCHEMA_VERSION,
    RecipeReplayError,
    RecipeValidationError,
    export_session_recipe,
    export_session_recipe_json,
    parse_recipe_json,
    replay_recipe_json_on_session,
    replay_recipe_on_session,
    serialize_recipe_to_json,
    validate_recipe_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_example_inventory_df() -> pd.DataFrame:
    return pd.DataFrame({
        "item_id": pd.Series([101, 101, 102, 103], dtype="int64"),
        "quantity": pd.Series([10.0, 10.0, float("nan"), 20.0], dtype="float64"),
        "unit_price": pd.Series([25.0, 25.0, 30.0, 40.0], dtype="float64"),
    })


def test_json_recipe_round_trip_and_deterministic_replay_on_sample_dataset() -> None:
    df_sample, identity = load_sample_with_identity("Metro Housing Market", seed=42)
    session_src = TransformationSession(df_sample, identity=identity)

    session_src.apply_operation(
        "drop_duplicates",
        protected_columns=["property_id"],
        designated_target="sale_price",
    )
    session_src.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median", "mixed_type_policy": "reject"},
        protected_columns=["property_id"],
        designated_target="sale_price",
    )
    session_src.apply_operation(
        "cap_outliers_iqr",
        parameters={"iqr_multiplier": 1.5},
        protected_columns=["property_id"],
        designated_target="sale_price",
    )

    recipe_json = export_session_recipe_json(session_src)
    # Strict JSON: zero NaN/Infinity tokens, zero raw row payloads
    assert "NaN" not in recipe_json
    assert "Infinity" not in recipe_json

    parsed = parse_recipe_json(recipe_json)
    assert parsed["recipe_schema_version"] == RECIPE_SCHEMA_VERSION == 2
    assert parsed["engine_version"] == ENGINE_VERSION == "0.3.4-dev"
    assert len(parsed["operations"]) == 3
    assert parsed["expected_final_fingerprint"] == session_src.current_fingerprint

    # Replay on a fresh session built from an identical original dataset
    df_fresh, identity_fresh = load_sample_with_identity("Metro Housing Market", seed=42)
    session_target = TransformationSession(df_fresh, identity=identity_fresh)
    replay_recipe_json_on_session(session_target, recipe_json, commit=True)

    pd.testing.assert_frame_equal(
        session_target.current_df,
        session_src.current_df,
        check_dtype=True,
        check_index_type=True,
    )
    assert session_target.current_fingerprint == session_src.current_fingerprint
    assert len(session_target.active_records) == 3


def test_bundled_example_cleaning_recipe_replays_deterministically_with_exact_fingerprints() -> None:
    example_path = REPO_ROOT / "examples" / "example_cleaning_recipe.json"
    assert example_path.exists(), "Missing bundled examples/example_cleaning_recipe.json"

    df = _make_example_inventory_df()
    session = TransformationSession(df)
    recipe_text = example_path.read_text(encoding="utf-8")

    replay_recipe_json_on_session(session, recipe_text, commit=True)

    expected = pd.DataFrame({
        "item_id": pd.Series([101, 102, 103], dtype="int64"),
        "quantity": pd.Series([10.0, 15.0, 20.0], dtype="float64"),
        "unit_price": pd.Series([25.0, 30.0, 40.0], dtype="float64"),
    })
    pd.testing.assert_frame_equal(session.current_df, expected, check_dtype=True, check_index_type=True)
    assert len(session.active_records) == 2


def test_exported_recipe_excludes_abandoned_redo_branch() -> None:
    df = _make_example_inventory_df()
    session = TransformationSession(df)
    session.apply_operation("drop_duplicates", designated_target="unit_price", protected_columns=["item_id"])
    session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        designated_target="unit_price",
        protected_columns=["item_id"],
    )
    assert len(session.active_records) == 2

    # Undo step 2 -> step 2 is now on the redo branch, NOT active
    session.undo()
    assert len(session.active_records) == 1
    assert len(session.redo_records) == 1

    recipe = export_session_recipe(session)
    assert len(recipe["operations"]) == 1
    assert recipe["operations"][0]["operation_type"] == "drop_duplicates"
    assert recipe["expected_final_fingerprint"] == session.current_fingerprint


def test_replay_rejects_dataset_mismatch_intermediate_mismatch_and_final_mismatch_atomically() -> None:
    df = _make_example_inventory_df()
    src_session = TransformationSession(df)
    src_session.apply_operation("drop_duplicates", protected_columns=["item_id"], designated_target="unit_price")
    src_session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=["item_id"],
        designated_target="unit_price",
    )
    valid_recipe = export_session_recipe(src_session)

    # 1. Dataset mismatch
    other_df = pd.DataFrame({"item_id": [999, 998], "quantity": [1.0, 2.0], "unit_price": [5.0, 6.0]})
    other_session = TransformationSession(other_df)
    with pytest.raises(RecipeReplayError, match="Dataset mismatch"):
        replay_recipe_on_session(other_session, valid_recipe, commit=True)
    pd.testing.assert_frame_equal(other_session.current_df, other_df, check_dtype=True, check_index_type=True)

    # Prepare a target session with an existing applied edit AND a redo step to assert atomic preservation
    target_session = TransformationSession(df)
    target_session.apply_operation("drop_duplicates", protected_columns=["item_id"], designated_target="unit_price")
    target_session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=["item_id"],
        designated_target="unit_price",
    )
    target_session.undo()
    prior_df = target_session.current_df
    prior_fp = target_session.current_fingerprint
    prior_count = len(target_session.active_records)
    prior_redo_count = len(target_session.redo_records)

    # 2. Intermediate fingerprint mismatch (tamper step 1 output_fingerprint & step 2 input_fingerprint)
    bad_inter = copy.deepcopy(valid_recipe)
    fake_fp = "0" * 64
    bad_inter["operations"][0]["output_fingerprint"] = fake_fp
    bad_inter["operations"][1]["input_fingerprint"] = fake_fp
    with pytest.raises(RecipeReplayError, match="Intermediate fingerprint mismatch"):
        replay_recipe_on_session(target_session, bad_inter, commit=True)
    assert target_session.current_fingerprint == prior_fp
    assert len(target_session.active_records) == prior_count
    assert len(target_session.redo_records) == prior_redo_count
    pd.testing.assert_frame_equal(target_session.current_df, prior_df, check_dtype=True, check_index_type=True)

    # 3. Final fingerprint mismatch (valid chain structurally, tampered final output fingerprint)
    bad_final = copy.deepcopy(valid_recipe)
    bad_final["operations"][-1]["output_fingerprint"] = "f" * 64
    bad_final["expected_final_fingerprint"] = "f" * 64
    with pytest.raises(RecipeReplayError, match="Final fingerprint mismatch"):
        replay_recipe_on_session(target_session, bad_final, commit=True)
    assert target_session.current_fingerprint == prior_fp
    assert len(target_session.active_records) == prior_count
    assert len(target_session.redo_records) == prior_redo_count
    pd.testing.assert_frame_equal(target_session.current_df, prior_df, check_dtype=True, check_index_type=True)


def test_recipe_validation_rejects_malformed_unknown_version_invalid_params_oversized_and_code_injection() -> None:
    df = _make_example_inventory_df()
    session = TransformationSession(df)
    session.apply_operation("drop_duplicates")
    valid = export_session_recipe(session)

    # Malformed JSON
    with pytest.raises(RecipeValidationError, match="Malformed"):
        parse_recipe_json("{not valid json")

    # Nonstandard NaN / Infinity JSON literals rejected
    with pytest.raises(RecipeValidationError, match="Nonstandard JSON"):
        parse_recipe_json('{"recipe_schema_version": 2, "bad": NaN}')
    with pytest.raises(RecipeValidationError, match="Nonstandard JSON"):
        parse_recipe_json('{"recipe_schema_version": 2, "bad": Infinity}')

    # Unsupported schema version
    bad_ver = copy.deepcopy(valid)
    bad_ver["recipe_schema_version"] = 99
    with pytest.raises(RecipeValidationError, match="Unsupported recipe_schema_version"):
        parse_recipe_json(json.dumps(bad_ver))

    # Unknown operation
    bad_op = copy.deepcopy(valid)
    bad_op["operations"][0]["operation_type"] = "os_system_shell"
    with pytest.raises(RecipeValidationError, match="allowlist"):
        parse_recipe_json(json.dumps(bad_op))

    # Invalid parameter value and unknown extra parameter (EDA-050: translates StatisticalValidationError!)
    bad_param = copy.deepcopy(valid)
    bad_param["operations"][0]["operation_type"] = "cap_outliers_iqr"
    bad_param["operations"][0]["protection_scope"] = "column_values"
    bad_param["operations"][0]["parameters"] = {"iqr_multiplier": -5.0}
    with pytest.raises(RecipeValidationError, match="invalid") as exc_info:
        parse_recipe_json(json.dumps(bad_param))
    assert isinstance(exc_info.value.__cause__, TransformationError)

    extra_param = copy.deepcopy(valid)
    extra_param["operations"][0]["parameters"] = {"subset": None, "injected": True}
    with pytest.raises(RecipeValidationError, match="invalid"):
        parse_recipe_json(json.dumps(extra_param))

    # Oversized recipe bytes and oversized operation count
    valid_text = serialize_recipe_to_json(valid)
    with pytest.raises(RecipeValidationError, match="exceeds maximum limit"):
        parse_recipe_json(valid_text, max_bytes=32)

    many_ops = copy.deepcopy(valid)
    many_ops["operations"] = [copy.deepcopy(valid["operations"][0]) for _ in range(5)]
    with pytest.raises(RecipeValidationError, match="exceeding maximum limit"):
        parse_recipe_json(json.dumps(many_ops), max_operations=3)

    # Arbitrary code execution / executable keys rejected
    for forbidden_key in ("code", "python", "eval", "exec", "callable", "pickle"):
        injected = copy.deepcopy(valid)
        injected["operations"][0][forbidden_key] = "__import__('os').system('echo pwned')"
        with pytest.raises(RecipeValidationError, match="forbidden executable"):
            parse_recipe_json(json.dumps(injected))


def test_partial_replay_failure_rolls_back_atomically_preserving_prior_state_and_redo() -> None:
    df = pd.DataFrame({
        "a": [1.0, 1.0, 2.0, 3.0],
        "mixed": pd.Series([1, 1, "1", None], dtype="object"),
    })
    session = TransformationSession(df)
    rec_step1 = session.apply_operation("drop_duplicates")
    session.undo()
    assert session.cursor == 0 and session.can_redo is True
    prior_fp = session.current_fingerprint

    # Build a schema-valid v2 recipe where step 1 (drop_duplicates) succeeds,
    # and step 2 (impute_missing_values with mixed_type_policy='reject') FAILS mid-replay
    fake_final_fp = "a" * 64
    failing_recipe = {
        "recipe_schema_version": RECIPE_SCHEMA_VERSION,
        "engine_version": ENGINE_VERSION,
        "source_dataset": session.identity.to_recipe_source_dict(),
        "operations": [
            rec_step1.to_recipe_operation_dict(),
            {
                "operation_schema_version": OPERATION_SCHEMA_VERSION,
                "operation_type": "impute_missing_values",
                "parameters": {"numeric_strategy": "median", "mixed_type_policy": "reject"},
                "selected_columns": ["a", "mixed"],
                "affected_columns": ["mixed"],
                "effective_protected_columns": [],
                "designated_target": None,
                "allow_target_modification": False,
                "protection_scope": "column_values",
                "input_fingerprint": rec_step1.output_fingerprint,
                "output_fingerprint": fake_final_fp,
                "expected_input_shape": [3, 2],
                "expected_output_shape": [3, 2],
                "changed_cells": 1,
                "total_modification_events": 1,
                "removed_rows": 0,
                "dtype_only_changed_columns": [],
                "warnings": [],
                "fitted_parameters": {},
            },
        ],
        "expected_final_fingerprint": fake_final_fp,
        "expected_final_shape": [3, 2],
    }

    with pytest.raises(RecipeReplayError, match="Replay failed at step 2"):
        replay_recipe_on_session(session, failing_recipe, commit=True)

    # Caller's session (working copy, cursor, redo branch) is 100% untouched!
    assert session.cursor == 0
    assert session.can_redo is True
    assert len(session.redo_records) == 1
    assert session.current_fingerprint == prior_fp
    pd.testing.assert_frame_equal(session.current_df, df, check_dtype=True, check_index_type=True)


def test_eda_051_exported_recipe_mutation_does_not_corrupt_session_records() -> None:
    # Exact EDA-AUD-007 second reproduction
    df = pd.DataFrame({"x": [1.0, 1.0, 10.0, None]})
    session = TransformationSession(df)
    session.apply_operation("impute_missing_values", {"numeric_strategy": "median"})

    recipe = export_session_recipe(session)
    recipe["operations"][0]["fitted_parameters"]["per_column_fills"]["x"]["fill_value"] = 99999.0
    recipe["operations"][0]["parameters"]["numeric_strategy"] = "mean"

    # Authoritative internal record and fresh exports remain completely unaffected
    assert session.active_records[0].fitted_parameters["per_column_fills"]["x"]["fill_value"] == 1.0
    assert session.active_records[0].parameters["numeric_strategy"] == "median"

    fresh_recipe = export_session_recipe(session)
    assert fresh_recipe["operations"][0]["fitted_parameters"]["per_column_fills"]["x"]["fill_value"] == 1.0
    assert fresh_recipe["operations"][0]["parameters"]["numeric_strategy"] == "median"


def test_eda_052_strict_recipe_validation_rejects_all_adversarial_inputs() -> None:
    df = _make_example_inventory_df()
    session = TransformationSession(df)
    session.apply_operation("drop_duplicates", protected_columns=["item_id"], designated_target="unit_price")
    session.apply_operation(
        "impute_missing_values",
        parameters={"numeric_strategy": "median"},
        protected_columns=["item_id"],
        designated_target="unit_price",
    )
    valid = export_session_recipe(session)

    # 1. Missing input_fingerprint or output_fingerprint rejected
    for missing_fp_key in ("input_fingerprint", "output_fingerprint"):
        bad = copy.deepcopy(valid)
        del bad["operations"][0][missing_fp_key]
        with pytest.raises(RecipeValidationError, match="missing required"):
            validate_recipe_dict(bad)

    # 2. Unsupported engine_version ("999.0" and prior dev "0.3.3-dev", "0.3.2-dev", "0.3.1-dev", "0.3.0-dev") rejected
    for bad_eng in ("999.0", "0.3.3-dev", "0.3.2-dev", "0.3.1-dev", "0.3.0-dev", "", 123):
        bad = copy.deepcopy(valid)
        bad["engine_version"] = bad_eng
        with pytest.raises(RecipeValidationError, match="Unsupported engine_version"):
            validate_recipe_dict(bad)

    # 3. Floating schema_version (2.0 / 1.0), boolean (True), and legacy v1 rejected
    for bad_schema in (2.0, 1.0, True, 1):
        bad = copy.deepcopy(valid)
        bad["recipe_schema_version"] = bad_schema
        with pytest.raises(RecipeValidationError, match="Unsupported recipe_schema_version"):
            validate_recipe_dict(bad)

    for bad_fp_ver in (1, 2, 3.0, True):
        bad_fp_schema = copy.deepcopy(valid)
        bad_fp_schema["source_dataset"]["fingerprint_schema_version"] = bad_fp_ver
        with pytest.raises(RecipeValidationError, match="Unsupported source fingerprint_schema_version"):
            validate_recipe_dict(bad_fp_schema)

    # 4. Dictionary passed as column-name list rejected
    bad_dict_subset = copy.deepcopy(valid)
    bad_dict_subset["operations"][0]["parameters"]["subset"] = {"item_id": 1}
    with pytest.raises(RecipeValidationError, match="invalid"):
        validate_recipe_dict(bad_dict_subset)

    bad_dict_cols = copy.deepcopy(valid)
    bad_dict_cols["operations"][0]["selected_columns"] = {"item_id": 1}
    with pytest.raises(RecipeValidationError, match="must be a JSON list"):
        validate_recipe_dict(bad_dict_cols)

    # 5. Contradictory expected_output_shape rejected
    bad_shape_cols = copy.deepcopy(valid)
    bad_shape_cols["operations"][1]["expected_output_shape"] = [3, 99]
    bad_shape_cols["expected_final_shape"] = [3, 99]
    with pytest.raises(RecipeValidationError, match="Contradictory"):
        validate_recipe_dict(bad_shape_cols)

    bad_shape_rows = copy.deepcopy(valid)
    bad_shape_rows["operations"][1]["expected_output_shape"] = [2, 3]
    bad_shape_rows["expected_final_shape"] = [2, 3]
    with pytest.raises(RecipeValidationError, match="Contradictory"):
        validate_recipe_dict(bad_shape_rows)

    # 6. Fabricated changed_cells rejected (impossible count at validation, plausible lie at replay)
    bad_cells_static = copy.deepcopy(valid)
    bad_cells_static["operations"][1]["changed_cells"] = 999
    bad_cells_static["operations"][1]["total_modification_events"] = 999
    with pytest.raises(RecipeValidationError, match="Contradictory"):
        validate_recipe_dict(bad_cells_static)

    bad_cells_replay = copy.deepcopy(valid)
    bad_cells_replay["operations"][1]["changed_cells"] = 2  # plausible <= 9 cells, but actual is 1!
    bad_cells_replay["operations"][1]["total_modification_events"] = 2
    target_session = TransformationSession(df)
    target_session.apply_operation("drop_duplicates", protected_columns=["item_id"], designated_target="unit_price")
    target_session.undo()
    with pytest.raises(RecipeReplayError, match="Authoritative provenance mismatch"):
        replay_recipe_on_session(target_session, bad_cells_replay, commit=True)
    # Atomic preservation including redo branch
    assert target_session.cursor == 0 and len(target_session.redo_records) == 1

    # 7. Duplicate JSON object keys rejected
    dup_key_json = '{"recipe_schema_version": 2, "recipe_schema_version": 2}'
    with pytest.raises(RecipeValidationError, match="Duplicate JSON object key"):
        parse_recipe_json(dup_key_json)

    # 8. Overflowed numeric literal 1e999 in metadata field rejected (decoded to inf)
    valid_json_text = serialize_recipe_to_json(valid)
    overflow_json = valid_json_text.replace('"fill_value": 15.0', '"fill_value": 1e999')
    assert "1e999" in overflow_json
    with pytest.raises(RecipeValidationError, match="Non-finite JSON numeric value"):
        parse_recipe_json(overflow_json)

    # 9. Unknown fields rejected at root, source_dataset, and operation levels
    bad_unknown_root = copy.deepcopy(valid)
    bad_unknown_root["unexpected_field"] = "nope"
    with pytest.raises(RecipeValidationError, match="unknown field"):
        validate_recipe_dict(bad_unknown_root)

    bad_unknown_op = copy.deepcopy(valid)
    bad_unknown_op["operations"][0]["smuggled"] = 1
    with pytest.raises(RecipeValidationError, match="unknown field"):
        validate_recipe_dict(bad_unknown_op)

    # 10. Excessive nesting depth rejected
    deep_obj: dict = {"leaf": 1}
    for _ in range(20):
        deep_obj = {"nested": deep_obj}
    bad_deep = copy.deepcopy(valid)
    bad_deep["operations"][0]["fitted_parameters"] = deep_obj
    with pytest.raises(RecipeValidationError, match="nesting depth"):
        validate_recipe_dict(bad_deep)


def test_eda_059_malformed_unicode_surrogates_and_invalid_utf8_raise_recipe_validation_error() -> None:
    df = _make_example_inventory_df()
    session = TransformationSession(df)
    session.apply_operation("drop_duplicates", protected_columns=["item_id"], designated_target="unit_price")
    valid = export_session_recipe(session)

    # 1. Raw Python string containing unpaired Unicode surrogate passed to parse_recipe_json
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        parse_recipe_json('{"privacy_notice": "\ud800"}')

    # 2. JSON-escaped unpaired surrogate (\ud800) in valid ASCII/UTF-8 text & bytes
    valid_json_text = serialize_recipe_to_json(valid)
    escaped_surrogate_json = valid_json_text.replace(
        '"Local JSON export only.',
        '"Local JSON export only. \\ud800',
    )
    assert "\\ud800" in escaped_surrogate_json
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        parse_recipe_json(escaped_surrogate_json)
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        parse_recipe_json(escaped_surrogate_json.encode("utf-8"))

    # 3. Invalid UTF-8 byte sequence passed to parse_recipe_json
    with pytest.raises(RecipeValidationError, match="not valid UTF-8"):
        parse_recipe_json(b"\xff\xfe{}")

    # 4. Unpaired surrogate in recipe dict value or key passed to validate_recipe_dict & serialize_recipe_to_json
    bad_val_dict = copy.deepcopy(valid)
    bad_val_dict["privacy_notice"] = "bad\udc00text"
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        validate_recipe_dict(bad_val_dict)
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        serialize_recipe_to_json(bad_val_dict)

    bad_key_dict = copy.deepcopy(valid)
    bad_key_dict["operations"][0]["fitted_parameters"] = {"bad\ud800key": 1}
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        validate_recipe_dict(bad_key_dict)
    with pytest.raises(RecipeValidationError, match="unpaired surrogate"):
        serialize_recipe_to_json(bad_key_dict)

