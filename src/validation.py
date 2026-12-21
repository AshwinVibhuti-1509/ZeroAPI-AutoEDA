"""
Dataset, schema, target, label-collision, numerical precision, and split validation
utilities (EDA-M01-R2 / v0.2.2).
Enforces strict statistical and numerical preconditions before cleaning or model fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Literal

import numpy as np
import pandas as pd

from src.stats_core import (
    StatisticalValidationError,
    canonical_cell_key,
    check_float_quadratic_overflow_risk,
    check_integer_float64_precision,
    extract_finite_float_array,
    is_boolean_series,
    is_integer_series,
    is_true_numeric_series,
    is_unsupported_numeric_series,
    to_float64_series,
    validate_positive_finite_float,
)


TaskType = Literal["regression", "classification"]
DuplicatePolicy = Literal["group", "deduplicate"]

_EXACT_ID_NAMES = {
    "id",
    "uuid",
    "guid",
    "pk",
    "index",
    "row_id",
    "record_id",
    "rowid",
    "unnamed: 0",
}
_SUFFIX_ID_PATTERN = re.compile(r"(?:^|_)(id|uuid|guid|key|pk|ssn|account_no|record_no)$")


ValidationError = StatisticalValidationError


@dataclass
class TaskSuggestion:
    """Advisory task type suggestion — never overrides explicit user selection."""

    suggested: TaskType
    ambiguous: bool
    reason: str


@dataclass
class ValidatedMLData:
    """Validated, target-filtered inputs ready for leakage-safe splitting."""

    X: pd.DataFrame
    y: pd.Series
    task_type: TaskType
    dropped_target_rows: int
    global_class_labels: list[str] = field(default_factory=list)
    label_display_map: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def is_mixed_type_series(series: pd.Series) -> bool:
    """Detect object-dtype columns mixing incompatible Python value types (e.g., int and str)."""
    if series.dtype != object:
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False

    type_groups: set[str] = set()
    for val in non_null:
        if isinstance(val, (bool, np.bool_)):
            type_groups.add("bool")
        elif isinstance(val, (int, float, np.integer, np.floating)):
            type_groups.add("number")
        elif isinstance(val, str):
            type_groups.add("str")
        else:
            type_groups.add(type(val).__name__)
        if len(type_groups) > 1:
            return True
    return False


def count_infinite_values(series: pd.Series) -> int:
    """Count +inf and -inf entries in a real numeric series."""
    if not is_true_numeric_series(series) or is_integer_series(series):
        return 0
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return int(np.isinf(arr).sum())


def get_finite_numeric_values(series: pd.Series) -> pd.Series:
    """Return a float64 Series containing only finite, non-null values (enforcing integer precision)."""
    if is_unsupported_numeric_series(series):
        raise ValidationError(
            f"Column '{series.name}' has unsupported complex numeric dtype '{series.dtype}'."
        )
    numeric = to_float64_series(series, context="finite numeric extraction")
    mask = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    return numeric.loc[mask]


def detect_identifier_columns(df: pd.DataFrame) -> list[str]:
    """
    Heuristically detect likely identifier columns (IDs, UUIDs, monotonic keys).
    Returned as suggestions for user-controlled protection/exclusion.
    """
    n_rows = len(df)
    if n_rows == 0:
        return []

    detected: list[str] = []
    for col in df.columns:
        col_str = str(col).strip()
        col_lower = col_str.lower()
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            continue

        n_unique = int(non_null.map(canonical_cell_key).nunique())
        unique_ratio = n_unique / max(len(non_null), 1)

        if col_lower in _EXACT_ID_NAMES:
            detected.append(col)
            continue

        if _SUFFIX_ID_PATTERN.search(col_lower) and unique_ratio >= 0.75:
            detected.append(col)
            continue

        if (
            n_rows >= 20
            and unique_ratio == 1.0
            and is_integer_series(series)
            and (non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing)
        ):
            detected.append(col)
            continue

        if (
            n_rows >= 20
            and unique_ratio >= 0.98
            and (series.dtype == object or pd.api.types.is_string_dtype(series))
            and not is_mixed_type_series(series)
        ):
            detected.append(col)

    return detected


def validate_dataset_for_eda(df: pd.DataFrame) -> None:
    """Validate basic structural integrity of an ingested DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise ValidationError("Expected a Pandas DataFrame.")
    if df.empty or len(df.columns) == 0:
        raise ValidationError("Dataset is empty or contains zero columns.")
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValidationError(f"Dataset contains duplicate column names: {dups}")


def suggest_task_type(target_series: pd.Series) -> TaskSuggestion:
    """
    Suggest whether a target column is regression or classification.
    Never silently misclassifies low-cardinality numeric counts as nominal classes,
    and avoids lossy float64 conversion on large integer columns.
    """
    if is_unsupported_numeric_series(target_series):
        raise ValidationError(
            f"Target column '{target_series.name}' has unsupported complex numeric dtype."
        )

    non_null = target_series.dropna()
    if non_null.empty:
        return TaskSuggestion(
            suggested="classification",
            ambiguous=True,
            reason="Target column contains only missing values.",
        )

    if is_boolean_series(target_series) or not is_true_numeric_series(target_series):
        return TaskSuggestion(
            suggested="classification",
            ambiguous=False,
            reason="Categorical, string, or boolean target column.",
        )

    if is_integer_series(target_series):
        unique_ints = {int(v) for v in non_null.unique().tolist()}
        n_unique = len(unique_ints)
        if n_unique == 2 and unique_ints.issubset({0, 1}):
            return TaskSuggestion(
                suggested="classification",
                ambiguous=True,
                reason=(
                    "Binary numeric {0, 1} target detected. Verify whether Classification "
                    "or Regression matches your modeling objective."
                ),
            )
        if n_unique <= 10:
            return TaskSuggestion(
                suggested="regression",
                ambiguous=True,
                reason=(
                    f"Numeric target has only {n_unique} unique integer values (e.g., counts or "
                    "ratings). Defaulting to Regression; explicitly select Classification if these "
                    "are nominal class codes."
                ),
            )
        return TaskSuggestion(
            suggested="regression",
            ambiguous=False,
            reason="Integer numeric target column.",
        )

    finite = get_finite_numeric_values(non_null)
    if finite.empty:
        return TaskSuggestion(
            suggested="regression",
            ambiguous=True,
            reason="Numeric target has no finite values.",
        )

    n_unique = int(finite.nunique())
    is_integer_like = bool(np.all(np.isclose(finite.to_numpy(), np.round(finite.to_numpy()))))

    if n_unique == 2 and set(np.round(finite.unique()).astype(int).tolist()).issubset({0, 1}):
        return TaskSuggestion(
            suggested="classification",
            ambiguous=True,
            reason=(
                "Binary numeric {0, 1} target detected. Verify whether Classification "
                "or Regression matches your modeling objective."
            ),
        )

    if n_unique <= 10 and is_integer_like:
        return TaskSuggestion(
            suggested="regression",
            ambiguous=True,
            reason=(
                f"Numeric target has only {n_unique} unique integer values (e.g., counts or "
                "ratings). Defaulting to Regression; explicitly select Classification if these "
                "are nominal class codes."
            ),
        )

    return TaskSuggestion(
        suggested="regression",
        ambiguous=False,
        reason="Continuous numeric target column.",
    )


def canonicalize_classification_target(target_series: pd.Series) -> tuple[pd.Series, list[str]]:
    """
    Validate classification target labels against silent mixed-type and whitespace collisions
    (EDA-033).

    - Rejects mixed-type collisions such as integer `1` and string `"1"` colliding under `str()`.
    - Rejects whitespace collisions such as `"A"` and `" A "` collapsing under `.strip()`.
    - Returns uniform string labels and sorted global class-label list when unambiguous.
    """
    raw_values = target_series.tolist()

    str_to_raw_keys: dict[str, set[tuple[str, str]]] = {}
    stripped_to_raw_strs: dict[str, set[str]] = {}

    for v in raw_values:
        ckey = canonical_cell_key(v)
        type_tag = str(ckey[0])
        raw_str = str(v)
        stripped = raw_str.strip()

        str_to_raw_keys.setdefault(raw_str, set()).add((type_tag, repr(v)))
        stripped_to_raw_strs.setdefault(stripped, set()).add(raw_str)

    type_collisions = {
        s: sorted(entries) for s, entries in str_to_raw_keys.items() if len(entries) > 1
    }
    if type_collisions:
        sample_key = next(iter(type_collisions))
        details = ", ".join(f"{rep} ({ttag})" for ttag, rep in type_collisions[sample_key])
        raise ValidationError(
            f"Ambiguous mixed-type target labels in '{target_series.name}': distinct values "
            f"[{details}] collide as '{sample_key}'. Standardize target data types explicitly "
            "before training a classifier."
        )

    ws_collisions = {
        s: sorted(raws) for s, raws in stripped_to_raw_strs.items() if len(raws) > 1
    }
    if ws_collisions:
        sample_key = next(iter(ws_collisions))
        details = ", ".join(repr(r) for r in ws_collisions[sample_key])
        raise ValidationError(
            f"Ambiguous whitespace in target labels for '{target_series.name}': distinct labels "
            f"[{details}] would collapse if whitespace were stripped. Clean target whitespace "
            "explicitly before training a classifier."
        )

    distinct_types = {str(canonical_cell_key(v)[0]) for v in raw_values}
    if len(distinct_types) > 1:
        if not distinct_types.issubset({"int", "float"}):
            raise ValidationError(
                f"Mixed-type target labels ({sorted(distinct_types)}) detected in "
                f"'{target_series.name}'. Convert the target column to a single uniform dtype "
                "before classification."
            )

    encoded = pd.Series([str(v) for v in raw_values], index=target_series.index, dtype="object")
    global_labels = sorted(encoded.unique().tolist())
    return encoded, global_labels


def validate_classification_split_feasibility(
    y: pd.Series,
    test_size: float,
) -> tuple[int, int, list[str]]:
    """
    Strictly validate that a classification dataset can yield both train and test partitions
    covering EVERY class (EDA-004). Never silently falls back to unstratified evaluation.
    """
    n_samples = len(y)
    n_test = int(math.ceil(round(n_samples * test_size, 10)))
    n_train = n_samples - n_test

    counts = y.value_counts(dropna=True)
    n_classes = int(len(counts))

    if n_classes < 2:
        raise ValidationError(
            "Classification target has fewer than 2 distinct classes; cannot train a classifier."
        )

    rare = counts[counts < 2]
    if not rare.empty:
        rare_map = {str(k): int(v) for k, v in rare.items()}
        raise ValidationError(
            "Classification evaluation requires at least 2 observations per class so every class "
            f"can appear in both training and holdout splits. Insufficient class support: {rare_map}. "
            "Collect more samples or merge/remove rare classes before validated evaluation."
        )

    if n_test < n_classes:
        min_test_frac = min(0.5, math.ceil((n_classes / n_samples) * 100) / 100)
        raise ValidationError(
            f"Holdout split size ({n_test} rows at test_size={test_size:.2f}) is smaller than the "
            f"number of classes ({n_classes}). Every class must be represented in holdout evaluation. "
            f"Increase test_size to at least {min_test_frac:.2f} or provide more samples."
        )

    if n_train < n_classes:
        raise ValidationError(
            f"Training split size ({n_train} rows) is smaller than the number of classes ({n_classes}). "
            "Reduce test_size or provide more samples."
        )

    if n_train < 4 or n_test < 2:
        raise ValidationError(
            f"Split yields {n_train} train and {n_test} test rows; at least 4 train and 2 test "
            "rows are required."
        )

    return n_train, n_test, sorted(counts.index.astype(str).tolist())


def validate_ml_inputs(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    task_type: TaskType,
    test_size: float,
    duplicate_policy: DuplicatePolicy = "group",
) -> ValidatedMLData:
    """
    Validate dataset, target, feature list, numerical precision/overflow safety, task compatibility,
    label integrity, and split feasibility prior to fitting any local Scikit-Learn pipeline.
    """
    validate_dataset_for_eda(df)

    if task_type not in ("regression", "classification"):
        raise ValidationError(
            f"Invalid task_type '{task_type}'. Must be explicitly 'regression' or 'classification'."
        )

    if duplicate_policy not in ("group", "deduplicate"):
        raise ValidationError(
            f"Invalid duplicate_policy '{duplicate_policy}'. Must be 'group' or 'deduplicate'."
        )

    ts = validate_positive_finite_float(test_size, "test_size")
    if not (0.05 <= ts <= 0.50):
        raise ValidationError("Parameter 'test_size' must be between 0.05 and 0.50.")

    if not isinstance(target_col, str) or target_col not in df.columns:
        raise ValidationError(f"Target column '{target_col}' does not exist in the dataset.")

    if not feature_cols:
        raise ValidationError("Select at least one feature column.")

    seen_feats: set[str] = set()
    dup_feats: list[str] = []
    for col in feature_cols:
        if col in seen_feats and col not in dup_feats:
            dup_feats.append(col)
        seen_feats.add(col)
    if dup_feats:
        raise ValidationError(
            f"Duplicate feature column(s) selected: {dup_feats}. Each feature may be selected once."
        )

    missing_features = [c for c in feature_cols if c not in df.columns]
    if missing_features:
        raise ValidationError(f"Feature column(s) not found: {missing_features}")

    if target_col in feature_cols:
        raise ValidationError("Target column must not be included in feature_cols (direct target leakage).")

    for col in [target_col, *feature_cols]:
        if is_unsupported_numeric_series(df[col]):
            raise ValidationError(
                f"Column '{col}' uses unsupported complex numeric dtype '{df[col].dtype}'."
            )

    # Enforce integer precision & quadratic float overflow guard on numeric predictors (EDA-011, EDA-040)
    for col in feature_cols:
        if is_true_numeric_series(df[col]):
            check_integer_float64_precision(df[col], context="ML feature preprocessing")
            check_float_quadratic_overflow_risk(df[col], context="ML feature preprocessing")

    warnings: list[str] = []
    target_raw = df[target_col]

    if task_type == "regression":
        if is_boolean_series(target_raw):
            raise ValidationError(
                "Target column is boolean. Select 'classification' or choose a continuous numeric target."
            )

        # Check integer precision BEFORE any float64 conversion on regression target (EDA-011)
        if is_integer_series(target_raw):
            check_integer_float64_precision(target_raw, context="regression target validation")

        coerced_y = pd.to_numeric(target_raw, errors="coerce")
        non_null_raw = int(target_raw.notna().sum())
        non_null_coerced = int(coerced_y.notna().sum())
        if non_null_raw > 0 and non_null_coerced == 0:
            raise ValidationError(
                f"Target column '{target_col}' is non-numeric and cannot be used for regression. "
                "Switch task type to 'classification'."
            )
        if non_null_coerced < non_null_raw:
            unparseable = non_null_raw - non_null_coerced
            raise ValidationError(
                f"Target column '{target_col}' contains {unparseable} non-numeric value(s). "
                "Clean the target column or switch task type to 'classification'."
            )

        # Also check object-dtype columns containing large Python ints before float64 coercion
        if target_raw.dtype == object:
            for val in target_raw.dropna().tolist():
                if isinstance(val, int) and not isinstance(val, bool) and abs(val) > 2**53:
                    raise ValidationError(
                        f"Target column '{target_col}' contains integer {val} exceeding exact "
                        "float64 precision (±2^53). Refusing lossy regression target conversion."
                    )

        check_float_quadratic_overflow_risk(coerced_y.rename(target_col), context="regression target")

        y_float = to_float64_series(coerced_y.rename(target_col), context="regression target")
        finite_mask = y_float.notna() & np.isfinite(y_float.to_numpy(dtype=float, na_value=np.nan))
        dropped_target_rows = int((~finite_mask).sum())
        if dropped_target_rows > 0:
            warnings.append(
                f"Excluded {dropped_target_rows} row(s) with missing or infinite values in target '{target_col}'."
            )

        X_clean = df.loc[finite_mask, feature_cols].copy()
        y_clean = y_float.loc[finite_mask].copy()

        if len(y_clean) < 6:
            raise ValidationError(
                f"Only {len(y_clean)} valid rows remain after dropping missing/infinite targets; "
                "at least 6 rows are required."
            )
        if int(y_clean.nunique()) < 2:
            raise ValidationError(
                f"Target column '{target_col}' is constant (only 1 unique value); cannot fit a regression model."
            )

        n_test = int(math.ceil(round(len(y_clean) * ts, 10)))
        n_train = len(y_clean) - n_test
        if n_train < 4 or n_test < 2:
            raise ValidationError(
                f"Split yields {n_train} train and {n_test} test rows; regression requires at least "
                "4 training rows and 2 test rows."
            )

        return ValidatedMLData(
            X=X_clean,
            y=y_clean,
            task_type="regression",
            dropped_target_rows=dropped_target_rows,
            warnings=warnings,
        )

    # Classification path
    if is_true_numeric_series(target_raw) and not is_integer_series(target_raw):
        arr = pd.to_numeric(target_raw, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite_mask = target_raw.notna() & np.isfinite(arr)
    else:
        finite_mask = target_raw.notna()

    dropped_target_rows = int((~finite_mask).sum())
    if dropped_target_rows > 0:
        warnings.append(
            f"Excluded {dropped_target_rows} row(s) with missing or infinite values in target '{target_col}'."
        )

    X_clean = df.loc[finite_mask, feature_cols].copy()
    y_raw_valid = target_raw.loc[finite_mask]

    if len(y_raw_valid) < 6:
        raise ValidationError(
            f"Only {len(y_raw_valid)} valid rows remain after dropping missing/infinite targets; "
            "at least 6 rows are required."
        )

    # Guard against accidentally classifying continuous floating-point targets
    if is_true_numeric_series(y_raw_valid) and not is_integer_series(y_raw_valid):
        vals = pd.to_numeric(y_raw_valid, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        n_unique = int(len(np.unique(vals)))
        is_int_like = bool(np.all(np.isclose(vals, np.round(vals))))
        if not is_int_like and n_unique > 20 and (n_unique / len(vals)) > 0.5:
            raise ValidationError(
                f"Target '{target_col}' has {n_unique} unique continuous float values. "
                "Use 'regression' instead of 'classification'."
            )

    y_clean, global_labels = canonicalize_classification_target(y_raw_valid)
    validate_classification_split_feasibility(y_clean, ts)

    return ValidatedMLData(
        X=X_clean,
        y=y_clean,
        task_type="classification",
        dropped_target_rows=dropped_target_rows,
        global_class_labels=global_labels,
        warnings=warnings,
    )
