"""
Leakage-safe Scikit-Learn transformers for ZeroAPI AutoEDA (EDA-M01-R4 / v0.2.4).
Every statistic (column drops, imputation medians, IQR fences, top-K categories,
scaling parameters) is learned strictly inside `fit(X_train)` and applied to `X_test`.

Key guarantees:
- Explicit categorical encoding contract (`EDA-043`, `EDA-039`, `EDA-021`):
  - `SafeTypeNormalizer(always_typed=True)` encodes every non-null raw value unconditionally
    using injective typed tokens (`int:1`, `str:1`, `bool:True`, `str:True`, `str:int:1`,
    `str:__OTHER__`) while keeping missing cells as `np.nan`.
  - `RareCategoryGrouper` declares an explicit `input_mode: Literal["raw", "encoded"] = "raw"`:
    - `input_mode="raw"` (default for standalone use) encodes ALL non-null inputs via
      `encode_typed_category_token()` so mixed-type raw inputs like `[1, "int:1", True, "bool:True"]`
      produce 4 strictly distinct tokens (`["int:1", "str:int:1", "bool:True", "str:bool:True"]`).
      Never guesses whether a string is already encoded from its contents.
    - `input_mode="encoded"` (used inside `LeakageSafePreprocessor` directly after
      `SafeTypeNormalizer`) accepts ONLY already-encoded string tokens (or NA), prevents
      double encoding, and raises `ValidationError` if raw non-string objects are passed.
  - Reserved rare-category bucket sentinels use a disjoint collision-free namespace (`EDA-026`).
- `LeakageSafePreprocessor` enforces integer precision (`EDA-011`), float quadratic overflow
  bounds (`EDA-040`), and `max_encoded_features` BEFORE fitting `OneHotEncoder` (`EDA-036`).
- EDA-M05 (`EDA-026`): `LeakageSafePreprocessor` additionally projects the allocation of every
  fit/transform call from row count x encoded width x dtype sizes (`src/resource_budget.py`) and
  raises `ValidationError` BEFORE materialising matrices that would exceed the configured
  `ResourceBudget`. Statistical behaviour of accepted configurations is unchanged.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.stats_core import (
    TYPED_CATEGORY_PREFIXES,
    canonical_cell_key,
    check_float_quadratic_overflow_risk,
    check_integer_float64_precision,
    compute_iqr_fences,
    encode_typed_category_token,
    is_true_numeric_series,
    is_unsupported_numeric_series,
    validate_positive_finite_float,
    validate_positive_int,
)
from src.validation import ValidationError
from src.resource_budget import (
    EncodedWidthProjection,
    ResourceBudget,
    enforce_allocation_budget,
    estimate_token_bytes_per_cell,
    estimate_transform_allocation,
    resolve_budget,
)

RareGrouperInputMode = Literal["raw", "encoded"]


class InfinityToNaNTransformer(BaseEstimator, TransformerMixin):
    """Replace +inf and -inf with np.nan after enforcing exact integer precision checks."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "InfinityToNaNTransformer":
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                check_integer_float64_precision(X[col], context="numeric feature transformation")
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                check_integer_float64_precision(X[col], context="numeric feature transformation")
            arr = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        else:
            arr = np.asarray(X, dtype=float)
        return np.where(np.isfinite(arr), arr, np.nan)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class TrainOnlyIQRWinsorizer(BaseEstimator, TransformerMixin):
    """
    Leakage-safe IQR outlier capper using the centralized translation-invariant `compute_iqr_fences()`
    policy (EDA-008, EDA-040, EDA-046). Learns exact inward-rounded Q1/Q3 fences strictly on X_train
    during fit() and clips X_test using those fences. Degenerate zero-IQR columns (Q1 == Q3) and
    overflowed fences are left uncapped.
    """

    def __init__(self, multiplier: float = 1.5) -> None:
        self.multiplier = multiplier

    def fit(self, X: np.ndarray, y: Any = None) -> "TrainOnlyIQRWinsorizer":
        k = validate_positive_finite_float(self.multiplier, "iqr_multiplier")
        arr = np.asarray(X, dtype=float)
        n_cols = arr.shape[1]
        self.lower_bounds_ = np.full(n_cols, -np.inf, dtype=float)
        self.upper_bounds_ = np.full(n_cols, np.inf, dtype=float)
        self.degenerate_columns_: list[int] = []

        for j in range(n_cols):
            fences = compute_iqr_fences(arr[:, j], multiplier=k)
            if fences.is_degenerate_zero_iqr:
                self.degenerate_columns_.append(j)
            elif fences.is_defined and fences.lower is not None and fences.upper is not None:
                self.lower_bounds_[j] = fences.lower
                self.upper_bounds_[j] = fences.upper
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        for j in range(arr.shape[1]):
            lo = self.lower_bounds_[j]
            hi = self.upper_bounds_[j]
            if np.isfinite(lo) and np.isfinite(hi):
                finite_mask = np.isfinite(arr[:, j])
                arr[finite_mask, j] = np.clip(arr[finite_mask, j], lo, hi)
        return arr

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class SafeTypeNormalizer(BaseEstimator, TransformerMixin):
    """
    Reversible, collision-free categorical normalizer (EDA-021 / EDA-039 / EDA-043).

    - Preserves missing values (`None`, `np.nan`, `pd.NA`) strictly as `np.nan` (never conflated
      with literal `"__NA__"` or `"nan"` strings).
    - Uses injective typed category encoding (`encode_typed_category_token`: `"int:1"`, `"str:1"`,
      `"bool:True"`, `"str:True"`, `"str:int:1"`, `"str:__OTHER__"`) so distinct Python types
      and literal reserved strings can NEVER collide into identical categories.
    """

    def __init__(self, always_typed: bool = True) -> None:
        self.always_typed = always_typed

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "SafeTypeNormalizer":
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.use_typed_column_: list[bool] = []
        self.train_uniform_tag_: list[str | None] = []
        for col in df.columns:
            non_null = df[col].dropna().tolist()
            tags = {str(canonical_cell_key(v)[0]) for v in non_null}
            if self.always_typed or len(tags) != 1 or next(iter(tags)) != "str":
                self.use_typed_column_.append(True)
                self.train_uniform_tag_.append(None)
            else:
                self.use_typed_column_.append(False)
                self.train_uniform_tag_.append("str")
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.empty(df.shape, dtype=object)
        use_typed = getattr(self, "use_typed_column_", [True] * df.shape[1])

        for j, col in enumerate(df.columns):
            series = df[col]
            col_typed = use_typed[j] if j < len(use_typed) else True
            for i, val in enumerate(series):
                ckey = canonical_cell_key(val)
                if ckey[0] == "NA":
                    out[i, j] = np.nan
                elif col_typed:
                    out[i, j] = encode_typed_category_token(val)
                else:
                    if ckey[0] == "str":
                        out[i, j] = str(ckey[1])
                    else:
                        out[i, j] = encode_typed_category_token(val)
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """
    Memory-bounded categorical cardinality capper with an explicit input encoding contract
    (`EDA-043`, `EDA-039`, `EDA-021`) and collision-free sentinel selection (`EDA-026`).

    Input Contract (`input_mode`):
    - `input_mode="raw"` (default for standalone usage):
      Accepts raw categorical values of any Python type (str, int, bool, float, mixed).
      Encodes EVERY non-null cell unconditionally using `encode_typed_category_token()`
      (e.g., `1 -> "int:1"`, `"int:1" -> "str:int:1"`, `True -> "bool:True"`,
      `"bool:True" -> "str:bool:True"`, `"__OTHER__" -> "str:__OTHER__"`).
      Never infers whether a string is already encoded from its text contents.
    - `input_mode="encoded"` (pipeline mode following `SafeTypeNormalizer`):
      Accepts ONLY pre-encoded string tokens (plus missing values `None`/`np.nan`/`pd.NA`),
      preventing double encoding inside `LeakageSafePreprocessor`. Raises `ValidationError`
      if non-string raw values are supplied under `input_mode="encoded"`.

    Reserved Bucket Sentinel Guarantee:
    - Learns top `max_categories` frequent levels strictly on `X_train` and maps rare/unseen
      levels to a per-column sentinel `other_labels_[j]`.
    - Ensures the sentinel NEVER collides with any observed category (including literal
      `"__OTHER__"` or `"str:__OTHER__"`) or any typed category token namespace (`str:`, `int:`,
      `bool:`, `float:`, `inf:`, `datetime:`, `other:`).
    """

    def __init__(
        self,
        max_categories: int = 20,
        min_frequency: int = 1,
        other_label: str = "__OTHER__",
        input_mode: RareGrouperInputMode = "raw",
    ) -> None:
        self.max_categories = max_categories
        self.min_frequency = min_frequency
        self.other_label = other_label
        self.input_mode = input_mode

    def _validate_input_mode(self) -> RareGrouperInputMode:
        if self.input_mode not in ("raw", "encoded"):
            raise ValidationError(
                f"Invalid input_mode '{self.input_mode}' for RareCategoryGrouper. "
                "Must be 'raw' (standalone raw inputs) or 'encoded' (pre-encoded string tokens)."
            )
        return self.input_mode

    def _canonicalize_value(self, val: Any, mode: RareGrouperInputMode, col_index: int) -> str | None:
        ckey = canonical_cell_key(val)
        if ckey[0] == "NA":
            return None
        if mode == "raw":
            return encode_typed_category_token(val)
        # mode == "encoded": require already-encoded string tokens; never silently guess or coerce
        if not isinstance(val, str):
            raise ValidationError(
                f"RareCategoryGrouper(input_mode='encoded') received non-string raw value "
                f"{val!r} (type {type(val).__name__}) in column index {col_index}. "
                "Use input_mode='raw' for raw categorical inputs or precede with SafeTypeNormalizer."
            )
        return val

    @staticmethod
    def _select_collision_free_sentinel(
        base_label: str,
        existing_levels: set[str],
    ) -> tuple[str, bool]:
        """
        Select an internal rare-category bucket token that cannot collide with:
        - Any observed token in `existing_levels`
        - A raw literal string equal to `base_label` (encoded as `f"str:{base_label}"`)
        - Any typed token namespace (`str:`, `int:`, `bool:`, `float:`, `inf:`, `datetime:`, `other:`)
        """
        typed_str_form = f"str:{base_label}"
        collides_with_data = base_label in existing_levels or typed_str_form in existing_levels
        collides_with_namespace = base_label.startswith(TYPED_CATEGORY_PREFIXES)
        if not collides_with_data and not collides_with_namespace:
            return base_label, False

        suffix = 1
        while True:
            candidate = f"rare:{base_label}__RARE_GROUP_{suffix}"
            if candidate not in existing_levels:
                return candidate, True
            suffix += 1

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "RareCategoryGrouper":
        max_cat = validate_positive_int(self.max_categories, "max_categories", minimum=1)
        min_freq = validate_positive_int(self.min_frequency, "min_frequency", minimum=1)
        mode = self._validate_input_mode()
        if not isinstance(self.other_label, str) or not self.other_label:
            raise ValidationError("Parameter 'other_label' must be a non-empty string.")

        arr = X.to_numpy(dtype=object) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=object)
        n_cols = arr.shape[1]
        self.top_categories_: list[set[str]] = []
        self.grouped_counts_: list[int] = []
        self.other_labels_: list[str] = []
        self.sentinel_collision_cols_: list[int] = []

        for j in range(n_cols):
            non_null_tokens: list[str] = []
            for v in arr[:, j]:
                tok = self._canonicalize_value(v, mode=mode, col_index=j)
                if tok is not None:
                    non_null_tokens.append(tok)

            counts = pd.Series(non_null_tokens, dtype=object).value_counts()
            all_levels = set(counts.index.tolist())
            sentinel, collided = self._select_collision_free_sentinel(self.other_label, all_levels)
            self.other_labels_.append(sentinel)
            if collided:
                self.sentinel_collision_cols_.append(j)

            eligible = counts[counts >= min_freq]
            top = eligible.head(max_cat).index.tolist()
            self.top_categories_.append(set(top))
            self.grouped_counts_.append(max(0, len(counts) - len(top)))
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        mode = self._validate_input_mode()
        arr = X.to_numpy(dtype=object) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=object)
        out = np.empty(arr.shape, dtype=object)

        for j in range(arr.shape[1]):
            allowed = self.top_categories_[j]
            sentinel = self.other_labels_[j]
            for i, val in enumerate(arr[:, j]):
                tok = self._canonicalize_value(val, mode=mode, col_index=j)
                if tok is None:
                    out[i, j] = np.nan
                else:
                    out[i, j] = tok if tok in allowed else sentinel
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class LeakageSafePreprocessor(BaseEstimator, TransformerMixin):
    """
    End-to-end leakage-safe tabular preprocessor designed for train-only fitting.

    During fit(X_train):
    1. Validates hyperparameters (`max_categories`, `iqr_multiplier`, `max_encoded_features`).
    2. Enforces integer precision (`EDA-011`) and quadratic float overflow (`EDA-040`) guards.
    3. Drops all-null and constant columns strictly on X_train using `canonical_cell_key()` so
       mixed-type columns like `[1, "1"]` are never misclassified as constant (`EDA-021`, `EDA-039`).
    4. Enforces `max_encoded_features` BEFORE fitting `OneHotEncoder` (`EDA-036`), then the
       row-aware `ResourceBudget` allocation projection (`EDA-026`, EDA-M05). `transform()` repeats
       the budget check for validation/holdout row counts before materialising output.
    5. Fits numeric pipeline: InfinityToNaN -> optional TrainOnlyIQRWinsorizer -> Median Imputer -> StandardScaler.
    6. Fits categorical pipeline:
       SafeTypeNormalizer(always_typed=True) -> RareCategoryGrouper(input_mode="encoded") ->
       Mode Imputer -> Sparse OneHotEncoder (zero double encoding, EDA-043).
    """

    def __init__(
        self,
        max_categories: int = 20,
        winsorize_iqr: bool = False,
        iqr_multiplier: float = 1.5,
        max_encoded_features: int = 500,
        resource_budget: ResourceBudget | None = None,
    ) -> None:
        self.max_categories = max_categories
        self.winsorize_iqr = winsorize_iqr
        self.iqr_multiplier = iqr_multiplier
        self.max_encoded_features = max_encoded_features
        self.resource_budget = resource_budget

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LeakageSafePreprocessor":
        max_cat = validate_positive_int(self.max_categories, "max_categories", minimum=1)
        iqr_mult = validate_positive_finite_float(self.iqr_multiplier, "iqr_multiplier")
        max_enc = validate_positive_int(self.max_encoded_features, "max_encoded_features", minimum=1)
        budget = resolve_budget(self.resource_budget)

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        self.input_columns_ = list(X.columns)
        self.dropped_all_null_: list[str] = []
        self.dropped_constant_: list[str] = []
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.high_cardinality_capped_: dict[str, int] = {}
        self.sentinel_collision_columns_: list[str] = []
        cat_projected_widths: dict[str, int] = {}

        for col in X.columns:
            series = X[col]
            if is_unsupported_numeric_series(series):
                raise ValidationError(
                    f"Feature column '{col}' uses unsupported complex numeric dtype '{series.dtype}'."
                )

            if is_true_numeric_series(series):
                check_integer_float64_precision(series, context="ML feature preprocessing")
                check_float_quadratic_overflow_risk(series, context="ML feature preprocessing")
                vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                finite = vals[np.isfinite(vals)]
                if len(finite) == 0:
                    self.dropped_all_null_.append(col)
                    continue
                if len(np.unique(finite)) <= 1:
                    self.dropped_constant_.append(col)
                    continue
                self.numeric_cols_.append(col)
            else:
                non_null = series.dropna()
                if non_null.empty:
                    self.dropped_all_null_.append(col)
                    continue
                n_unique = int(non_null.map(canonical_cell_key).nunique())
                if n_unique <= 1:
                    self.dropped_constant_.append(col)
                    continue
                self.categorical_cols_.append(col)
                cat_projected_widths[col] = (max_cat + 1) if n_unique > max_cat else n_unique

        if not self.numeric_cols_ and not self.categorical_cols_:
            raise ValidationError(
                "All selected feature columns are either all-null or constant on the training split."
            )

        projected_encoded = len(self.numeric_cols_) + sum(cat_projected_widths.values())
        if projected_encoded > max_enc:
            raise ValidationError(
                f"Projected encoded feature count ({projected_encoded}) exceeds safety limit "
                f"({max_enc}) prior to one-hot encoding. Reduce max_categories, increase "
                "max_encoded_features, or drop high-cardinality columns."
            )

        # EDA-026: row-aware allocation preflight BEFORE any ColumnTransformer materialisation.
        fit_projection = EncodedWidthProjection(
            n_numeric=len(self.numeric_cols_),
            n_categorical_inputs=len(self.categorical_cols_),
            categorical_width=sum(cat_projected_widths.values()),
            token_bytes_per_cell=(
                estimate_token_bytes_per_cell(X[self.categorical_cols_])
                if self.categorical_cols_
                else EncodedWidthProjection(0, 0, 0).token_bytes_per_cell
            ),
        )
        self.fit_allocation_estimate_ = enforce_allocation_budget(
            estimate_transform_allocation(
                len(X),
                fit_projection,
                phase="fit",
                budget=budget,
                context="LeakageSafePreprocessor.fit (training rows)",
            )
        )

        transformers: list[tuple[str, Pipeline, list[str]]] = []

        if self.numeric_cols_:
            num_steps: list[tuple[str, Any]] = [
                ("inf_to_nan", InfinityToNaNTransformer()),
            ]
            if self.winsorize_iqr:
                num_steps.append(("iqr_cap", TrainOnlyIQRWinsorizer(multiplier=iqr_mult)))
            num_steps.extend([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("num", Pipeline(num_steps), self.numeric_cols_))

        if self.categorical_cols_:
            cat_pipeline = Pipeline([
                ("normalize", SafeTypeNormalizer(always_typed=True)),
                (
                    "rare_grouper",
                    RareCategoryGrouper(max_categories=max_cat, input_mode="encoded"),
                ),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                    ),
                ),
            ])
            transformers.append(("cat", cat_pipeline, self.categorical_cols_))

        self.column_transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.3,
        )
        self.column_transformer_.fit(X)

        if self.categorical_cols_:
            grouper: RareCategoryGrouper = (
                self.column_transformer_.named_transformers_["cat"].named_steps["rare_grouper"]
            )
            for idx, (col, grouped_n) in enumerate(zip(self.categorical_cols_, grouper.grouped_counts_)):
                if grouped_n > 0:
                    self.high_cardinality_capped_[col] = grouped_n
                if idx in grouper.sentinel_collision_cols_:
                    self.sentinel_collision_columns_.append(col)

        self.feature_names_out_ = self._extract_feature_names()
        if len(self.feature_names_out_) > max_enc:
            raise ValidationError(
                f"Encoded feature count ({len(self.feature_names_out_)}) exceeds safety limit "
                f"({max_enc}). Reduce max_categories or drop high-cardinality columns."
            )

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray | sparse.spmatrix:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.input_columns_)
        # EDA-026: guard validation / holdout transforms with the fitted encoded width.
        n_cat_inputs = len(self.categorical_cols_)
        present_cat = [c for c in self.categorical_cols_ if c in X.columns]
        projection = EncodedWidthProjection(
            n_numeric=len(self.numeric_cols_),
            n_categorical_inputs=n_cat_inputs,
            categorical_width=len(self.feature_names_out_) - len(self.numeric_cols_),
            token_bytes_per_cell=(
                estimate_token_bytes_per_cell(X[present_cat])
                if present_cat
                else EncodedWidthProjection(0, 0, 0).token_bytes_per_cell
            ),
        )
        enforce_allocation_budget(
            estimate_transform_allocation(
                len(X),
                projection,
                phase="transform",
                budget=resolve_budget(self.resource_budget),
                context="LeakageSafePreprocessor.transform (validation/holdout rows)",
            )
        )
        return self.column_transformer_.transform(X)

    def _extract_feature_names(self) -> list[str]:
        names: list[str] = []
        if self.numeric_cols_:
            names.extend(self.numeric_cols_)
        if self.categorical_cols_:
            encoder: OneHotEncoder = (
                self.column_transformer_.named_transformers_["cat"].named_steps["encoder"]
            )
            encoded = encoder.get_feature_names_out(self.categorical_cols_)
            names.extend([str(n) for n in encoded])
        return names

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)

    @property
    def dropped_columns_(self) -> list[str]:
        return self.dropped_all_null_ + self.dropped_constant_
