"""Unit and adversarial regression tests for src/validation.py (EDA-M01-R4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import (
    ValidationError,
    canonicalize_classification_target,
    count_infinite_values,
    detect_identifier_columns,
    is_mixed_type_series,
    suggest_task_type,
    validate_classification_split_feasibility,
    validate_ml_inputs,
)


def test_detect_identifier_columns_flags_ids_without_false_positives() -> None:
    rng = np.random.default_rng(1)
    n = 40
    df = pd.DataFrame({
        "customer_id": np.arange(1001, 1001 + n),
        "order_uuid": [f"ORD-{i:05d}" for i in range(n)],
        "sale_price": np.round(rng.normal(500_000, 75_000, size=n), 2),
        "bedrooms": rng.integers(1, 6, size=n),
        "region": rng.choice(["North", "South", "East"], size=n),
    })

    ids = detect_identifier_columns(df)
    assert "customer_id" in ids
    assert "order_uuid" in ids
    assert "sale_price" not in ids
    assert "bedrooms" not in ids
    assert "region" not in ids


def test_low_cardinality_numeric_target_suggests_regression_with_ambiguity() -> None:
    bedrooms = pd.Series([1, 2, 3, 4, 5, 2, 3, 4, 1, 5] * 4)
    suggestion = suggest_task_type(bedrooms)
    assert suggestion.suggested == "regression"
    assert suggestion.ambiguous is True


def test_binary_zero_one_target_suggests_classification_with_ambiguity() -> None:
    binary_target = pd.Series([0, 1, 0, 1, 1, 0, 1, 0])
    suggestion = suggest_task_type(binary_target)
    assert suggestion.suggested == "classification"
    assert suggestion.ambiguous is True


def test_string_and_boolean_targets_suggest_classification() -> None:
    assert suggest_task_type(pd.Series(["Low", "Medium", "High"])).suggested == "classification"
    assert suggest_task_type(pd.Series([True, False, True, False])).suggested == "classification"


def test_classification_feasibility_rejects_rare_and_undersized_splits() -> None:
    # EDA-004: Small multiclass with n_test=3 < 4 classes MUST raise ValidationError (no silent fallback)
    y_small_multi = pd.Series(["A"] * 4 + ["B"] * 4 + ["C"] * 4 + ["D"] * 3)
    with pytest.raises(ValidationError, match="smaller than the number of classes"):
        validate_classification_split_feasibility(y_small_multi, test_size=0.2)

    # EDA-004: Rare singleton class MUST raise ValidationError
    y_rare = pd.Series(["A"] * 19 + ["B"])
    with pytest.raises(ValidationError, match="at least 2 observations per class"):
        validate_classification_split_feasibility(y_rare, test_size=0.2)

    # Sufficient dataset passes feasibility cleanly
    y_ok = pd.Series(["A"] * 20 + ["B"] * 20 + ["C"] * 20)
    n_train, n_test, labels = validate_classification_split_feasibility(y_ok, test_size=0.2)
    assert n_train == 48
    assert n_test == 12
    assert labels == ["A", "B", "C"]


def test_classification_target_rejects_mixed_type_and_whitespace_collisions() -> None:
    # EDA-033: int 1 vs str "1" collision
    y_mixed_collision = pd.Series([1, "1", 2, "2", 1, "1"], dtype=object, name="label")
    with pytest.raises(ValidationError, match="mixed-type"):
        canonicalize_classification_target(y_mixed_collision)

    # EDA-033: heterogeneous int + str without string collision
    y_hetero = pd.Series([1, "cat", 1, "cat", 1, "cat"], dtype=object, name="label")
    with pytest.raises(ValidationError, match="Mixed-type"):
        canonicalize_classification_target(y_hetero)

    # EDA-033: whitespace collision "A" vs " A "
    y_whitespace = pd.Series(["A", " A ", "B", "B", "A", "B"], dtype=object, name="label")
    with pytest.raises(ValidationError, match="whitespace"):
        canonicalize_classification_target(y_whitespace)


def test_mixed_type_and_infinite_detectors() -> None:
    mixed = pd.Series([10, "twenty", 30.5, None], dtype=object)
    clean_str = pd.Series(["a", "b", None, "c"], dtype=object)
    inf_series = pd.Series([1.0, np.inf, -np.inf, 4.0, np.nan])

    assert is_mixed_type_series(mixed) is True
    assert is_mixed_type_series(clean_str) is False
    assert count_infinite_values(inf_series) == 2


def test_validate_ml_inputs_rejects_duplicate_features_and_invalid_configs() -> None:
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "cat_target": ["yes", "no"] * 5,
        "const_target": [5.0] * 10,
        "cont_target": np.linspace(1.1, 10.9, 10),
        "complex_col": [1 + 2j] * 10,
    })

    # EDA-034: Duplicated selected features
    with pytest.raises(ValidationError, match="Duplicate feature"):
        validate_ml_inputs(df, "cont_target", ["x", "x"], task_type="regression", test_size=0.2)

    # EDA-036: Missing target column
    with pytest.raises(ValidationError, match="does not exist"):
        validate_ml_inputs(df, "missing_col", ["x"], task_type="regression", test_size=0.2)

    # Unsupported complex dtype
    with pytest.raises(ValidationError, match="complex"):
        validate_ml_inputs(df, "cont_target", ["complex_col"], task_type="regression", test_size=0.2)

    # Invalid test_size / bool test_size (EDA-035)
    with pytest.raises(ValidationError, match="test_size"):
        validate_ml_inputs(df, "cont_target", ["x"], task_type="regression", test_size=0.9)
    with pytest.raises(ValidationError, match="test_size"):
        validate_ml_inputs(df, "cont_target", ["x"], task_type="regression", test_size=True)  # type: ignore[arg-type]

    # Non-numeric target with explicit regression
    with pytest.raises(ValidationError, match="non-numeric"):
        validate_ml_inputs(df, "cat_target", ["x"], task_type="regression", test_size=0.2)

    # Constant target
    with pytest.raises(ValidationError, match="constant"):
        validate_ml_inputs(df, "const_target", ["x"], task_type="regression", test_size=0.2)

    # Target leakage
    with pytest.raises(ValidationError, match="target leakage"):
        validate_ml_inputs(df, "cont_target", ["x", "cont_target"], task_type="regression", test_size=0.2)

    # Too few rows after dropping NaN/inf targets
    tiny = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1.0, np.nan, np.inf, 2.0]})
    with pytest.raises(ValidationError, match="at least 6 rows"):
        validate_ml_inputs(tiny, "y", ["x"], task_type="regression", test_size=0.2)


def test_validate_ml_inputs_rejects_int64_precision_loss_before_float_conversion() -> None:
    # EDA-011: Verify safe integer precision guard covers >2^53, INT64_MIN, and UInt64
    big = 2**53 + 10
    df_feat = pd.DataFrame({
        "big_x": pd.Series([big + i for i in range(10)], dtype="Int64"),
        "y": np.linspace(1.0, 10.0, 10),
    })
    with pytest.raises(ValidationError, match="precision"):
        validate_ml_inputs(df_feat, "y", ["big_x"], task_type="regression", test_size=0.2)

    df_neg = pd.DataFrame({
        "x": np.linspace(1.0, 10.0, 10),
        "min_y": pd.Series([-(2**63) + i for i in range(10)], dtype="Int64"),
    })
    with pytest.raises(ValidationError, match="precision"):
        validate_ml_inputs(df_neg, "min_y", ["x"], task_type="regression", test_size=0.2)

    df_u64 = pd.DataFrame({
        "u_x": pd.Series([2**63 + i for i in range(10)], dtype="UInt64"),
        "y": np.linspace(1.0, 10.0, 10),
    })
    with pytest.raises(ValidationError, match="precision"):
        validate_ml_inputs(df_u64, "y", ["u_x"], task_type="regression", test_size=0.2)

