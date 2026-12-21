"""
Versioned JSON Transformation Recipe Export, Strict Validation & Deterministic Replay
(EDA-M02-FINAL / EDA-023, EDA-050, EDA-051, EDA-052, EDA-053, EDA-058, EDA-059, EDA-061).

Security, Integrity & Determinism Contract:
- Strict RFC-8259 JSON serialization (`allow_nan=False`) and parsing:
  - Rejects nonstandard `NaN`, `Infinity`, `-Infinity` literals (`parse_constant`).
  - Rejects overflowed finite-syntax numeric literals such as `1e999` (`parse_float`).
  - Rejects duplicate JSON object keys at every nesting level (`object_pairs_hook`).
  - Rejects invalid UTF-8 bytes and unpaired Unicode surrogates (U+D800..U+DFFF,
    both raw strings and JSON-escaped `\\ud800`) with `RecipeValidationError` (`EDA-059`).
- Bounded resource limits:
  - `MAX_RECIPE_BYTES = 1 MiB`
  - `MAX_RECIPE_OPERATIONS = 200`
  - `MAX_RECIPE_NESTING_DEPTH = 12`
- Strict Version & Compatibility Policy:
  - `RECIPE_SCHEMA_VERSION = 2` (exact integer only; floats like `2.0` or `1.0` and booleans rejected).
  - `FINGERPRINT_SCHEMA_VERSION = 3` (exact integer only; prior schema v1 and v2 fingerprints rejected).
  - `OPERATION_SCHEMA_VERSION = 2` (exact integer only).
  - `SUPPORTED_ENGINE_VERSIONS = frozenset({"0.3.4-dev"})` — unsupported or prior development engine
    versions (`"999.0"`, `"0.3.3-dev"`, `"0.3.2-dev"`, `"0.3.1-dev"`, `"0.3.0-dev"`) and prior schema-v1 recipes
    are rejected explicitly with actionable migration guidance.
- Strict Unknown-Field & Allowlist Policy:
  - Unknown fields are rejected at root, `source_dataset`, and `operations[i]` levels.
  - Forbidden executable keys (`code`, `python`, `eval`, `exec`, `lambda`, `callable`, `function`,
    `pickle`) are explicitly rejected anywhere in the JSON tree; zero `eval`/`exec`/`pickle`.
- Authoritative vs. Informational Provenance Fields:
  - **Authoritative Verified Fields** (required, chain-validated before execution, and recomputed &
    verified for exact equality during replay):
    - `source_dataset`: `fingerprint_algorithm`, `fingerprint_schema_version`, `fingerprint`, `shape`,
      `columns`, `source_kind`
    - `operations[i]`: `operation_schema_version`, `operation_type`, `parameters`, `selected_columns`,
      `affected_columns`, `effective_protected_columns`, `designated_target`, `allow_target_modification`,
      `protection_scope`, `input_fingerprint`, `output_fingerprint`, `expected_input_shape`,
      `expected_output_shape`, `changed_cells`, `total_modification_events`, `removed_rows`,
      `dtype_only_changed_columns`
    - Root: `expected_final_fingerprint`, `expected_final_shape`
  - **Informational Metadata Fields** (structurally type-checked and finite-checked, but NOT
    treated as authoritative execution contracts):
    - `privacy_notice`, `source_dataset.parser_settings`, `source_dataset.raw_source_fingerprint`,
      `source_dataset.raw_byte_size`, `operations[i].warnings`, `operations[i].fitted_parameters`
- Hash Scope Disclosure:
  - SHA-256 recipe fingerprints verify **dataset/state content integrity and deterministic replay
    reproducibility only**. They do NOT cryptographically authenticate the identity or trustworthiness
    of the recipe author.
- Atomic Replay:
  - Executes on an isolated staged `TransformationSession` starting from the immutable original
    dataset; any validation error, execution failure, or authoritative provenance mismatch raises
    `RecipeValidationError` / `RecipeReplayError` and leaves the caller's session completely untouched.
"""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from src.dataset_identity import (
    FINGERPRINT_ALGORITHM,
    FINGERPRINT_SCHEMA_VERSION,
    SAMPLE_GENERATOR_SCHEMA_VERSION,
)
from src.stats_core import StatisticalValidationError
from src.transformation_engine import (
    OPERATION_PROTECTION_SCOPES,
    OPERATION_SCHEMA_VERSION,
    ROW_REMOVAL_OPERATIONS,
    SUPPORTED_OPERATIONS,
    TransformationError,
    TransformationSession,
    validate_operation_parameters,
)
from src.validation import ValidationError

RECIPE_SCHEMA_VERSION: int = 2
ENGINE_VERSION: str = "0.3.4-dev"
SUPPORTED_ENGINE_VERSIONS: frozenset[str] = frozenset({"0.3.4-dev"})
MAX_RECIPE_BYTES: int = 1 * 1024 * 1024  # 1 MiB
MAX_RECIPE_OPERATIONS: int = 200
MAX_RECIPE_NESTING_DEPTH: int = 12

RECIPE_PRIVACY_NOTICE: str = (
    "Local JSON export only. Raw dataset rows are excluded, but column names, designated "
    "target names, warnings, and fitted parameters (such as fill values or IQR fences) may "
    "still reflect sensitive dataset characteristics. SHA-256 recipe hashes verify content "
    "integrity and deterministic replay only—not recipe authorship."
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_FORBIDDEN_EXECUTABLE_KEYS: frozenset[str] = frozenset({
    "code",
    "python",
    "eval",
    "exec",
    "lambda",
    "callable",
    "function",
    "pickle",
})

_REQUIRED_ROOT_KEYS: frozenset[str] = frozenset({
    "recipe_schema_version",
    "engine_version",
    "source_dataset",
    "operations",
    "expected_final_fingerprint",
    "expected_final_shape",
})
_OPTIONAL_ROOT_KEYS: frozenset[str] = frozenset({"privacy_notice"})
_ALLOWED_ROOT_KEYS: frozenset[str] = _REQUIRED_ROOT_KEYS | _OPTIONAL_ROOT_KEYS

_REQUIRED_SOURCE_KEYS: frozenset[str] = frozenset({
    "fingerprint_algorithm",
    "fingerprint_schema_version",
    "fingerprint",
    "shape",
    "columns",
    "source_kind",
})
_OPTIONAL_SOURCE_KEYS: frozenset[str] = frozenset({
    "raw_source_fingerprint",
    "raw_byte_size",
    "parser_settings",
    "sample_generator",
    "sample_seed",
    "sample_schema_version",
})
_ALLOWED_SOURCE_KEYS: frozenset[str] = _REQUIRED_SOURCE_KEYS | _OPTIONAL_SOURCE_KEYS

_REQUIRED_OPERATION_KEYS: frozenset[str] = frozenset({
    "operation_schema_version",
    "operation_type",
    "parameters",
    "selected_columns",
    "affected_columns",
    "effective_protected_columns",
    "designated_target",
    "allow_target_modification",
    "protection_scope",
    "input_fingerprint",
    "output_fingerprint",
    "expected_input_shape",
    "expected_output_shape",
    "changed_cells",
    "total_modification_events",
    "removed_rows",
    "dtype_only_changed_columns",
})
_INFORMATIONAL_OPERATION_KEYS: frozenset[str] = frozenset({
    "warnings",
    "fitted_parameters",
})
_ALLOWED_OPERATION_KEYS: frozenset[str] = _REQUIRED_OPERATION_KEYS | _INFORMATIONAL_OPERATION_KEYS

AUTHORITATIVE_OPERATION_FIELDS: frozenset[str] = _REQUIRED_OPERATION_KEYS
INFORMATIONAL_OPERATION_FIELDS: frozenset[str] = _INFORMATIONAL_OPERATION_KEYS


class RecipeValidationError(TransformationError):
    """Raised when a JSON recipe fails structural, schema, type, size, or safety validation."""


class RecipeReplayError(TransformationError):
    """Raised when deterministic replay fails dataset matching, operation execution, or verification."""


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_strict_nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _validate_sha256_hex(value: Any, field_name: str) -> str:
    if type(value) is not str or not _SHA256_HEX_RE.match(value):
        raise RecipeValidationError(
            f"Field '{field_name}' must be a 64-character lowercase SHA-256 hex digest."
        )
    return value


def _validate_shape_pair(value: Any, field_name: str) -> list[int]:
    if (
        type(value) is not list
        or len(value) != 2
        or not _is_strict_nonneg_int(value[0])
        or not _is_strict_nonneg_int(value[1])
    ):
        raise RecipeValidationError(
            f"Field '{field_name}' must be a 2-element list of non-negative integers."
        )
    return [value[0], value[1]]


def _validate_strict_str_list(value: Any, field_name: str, allow_empty_items: bool = False) -> list[str]:
    if type(value) is not list:
        raise RecipeValidationError(
            f"Field '{field_name}' must be a JSON list of strings (got {type(value).__name__})."
        )
    for item in value:
        if type(item) is not str or (not allow_empty_items and not item):
            raise RecipeValidationError(
                f"Field '{field_name}' must contain only "
                f"{'strings' if allow_empty_items else 'non-empty strings'} (got {item!r})."
            )
    return list(value)


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise RecipeValidationError(
        f"Nonstandard JSON literal {token!r} is forbidden in ZeroAPI transformation recipes."
    )


def _parse_strict_finite_float(token: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise RecipeValidationError(f"Malformed numeric literal {token!r}: {exc}") from exc
    if not math.isfinite(value):
        raise RecipeValidationError(
            f"Non-finite JSON numeric value {token!r} (overflowed to {value}) is forbidden "
            "in ZeroAPI transformation recipes."
        )
    return value


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RecipeValidationError(
                f"Duplicate JSON object key {key!r} is forbidden in ZeroAPI transformation recipes."
            )
        result[key] = value
    return result


def _ensure_valid_utf8_str(value: str, path: str) -> None:
    """Reject unpaired Unicode surrogate code points anywhere in recipe text or dicts (EDA-059)."""
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise RecipeValidationError(
            f"Malformed Unicode string (unpaired surrogate code point) at '{path}': {exc}"
        ) from exc


def _validate_json_tree(
    node: Any,
    path: str = "recipe",
    depth: int = 0,
    max_depth: int = MAX_RECIPE_NESTING_DEPTH,
) -> None:
    """
    Recursively enforce nesting-depth bounds, strict JSON-native types, finite floats,
    valid UTF-8 surrogate-free strings, string-only dict keys, and zero forbidden executable
    keys anywhere in the recipe tree (EDA-052 / EDA-059).
    """
    if depth > max_depth:
        raise RecipeValidationError(
            f"Recipe nesting depth exceeds maximum allowed depth of {max_depth} at '{path}'."
        )
    if node is None or type(node) in (bool, int):
        return
    if type(node) is str:
        _ensure_valid_utf8_str(node, path)
        return
    if type(node) is float:
        if not math.isfinite(node):
            raise RecipeValidationError(
                f"Non-finite numeric value {node!r} at '{path}' is forbidden."
            )
        return
    if type(node) is list:
        for i, item in enumerate(node):
            _validate_json_tree(item, path=f"{path}[{i}]", depth=depth + 1, max_depth=max_depth)
        return
    if type(node) is dict:
        for key, val in node.items():
            if type(key) is not str:
                raise RecipeValidationError(
                    f"Object key {key!r} at '{path}' must be a string."
                )
            _ensure_valid_utf8_str(key, f"{path}.<key>")
            if key in _FORBIDDEN_EXECUTABLE_KEYS:
                raise RecipeValidationError(
                    f"'{path}' contains forbidden executable field(s): [{key!r}]."
                )
            _validate_json_tree(
                val, path=f"{path}.{key}", depth=depth + 1, max_depth=max_depth
            )
        return

    raise RecipeValidationError(
        f"Unsupported non-JSON value type {type(node).__name__} at '{path}'."
    )


def export_session_recipe(session: TransformationSession) -> dict[str, Any]:
    """
    Export the active transformation chain of `session` as a validated, deeply independent
    versioned recipe dictionary. Abandoned redo operations and raw dataset rows are excluded
    (EDA-023 / EDA-051).
    """
    if not isinstance(session, TransformationSession):
        raise RecipeValidationError("Expected a TransformationSession instance.")

    active_ops = [rec.to_recipe_operation_dict() for rec in session.active_records]
    cur_df = session.get_current_df_copy()

    recipe: dict[str, Any] = {
        "recipe_schema_version": RECIPE_SCHEMA_VERSION,
        "engine_version": ENGINE_VERSION,
        "privacy_notice": RECIPE_PRIVACY_NOTICE,
        "source_dataset": session.identity.to_recipe_source_dict(),
        "operations": active_ops,
        "expected_final_fingerprint": session.current_fingerprint,
        "expected_final_shape": [int(cur_df.shape[0]), int(cur_df.shape[1])],
    }
    return validate_recipe_dict(recipe)


def serialize_recipe_to_json(recipe: dict[str, Any]) -> str:
    """Validate and serialize a recipe dict to strict RFC-8259 JSON (`allow_nan=False`)."""
    validated = validate_recipe_dict(recipe)
    try:
        serialized = json.dumps(validated, indent=2, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise RecipeValidationError(f"Recipe contains non-JSON-serializable values: {exc}") from exc

    try:
        serialized_bytes = serialized.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise RecipeValidationError(
            f"Serialized recipe contains invalid Unicode (unpaired surrogate code points): {exc}"
        ) from exc

    if len(serialized_bytes) > MAX_RECIPE_BYTES:
        raise RecipeValidationError(
            f"Serialized recipe exceeds maximum allowed size ({MAX_RECIPE_BYTES:,} bytes)."
        )
    return serialized + "\n"


def export_session_recipe_json(session: TransformationSession) -> str:
    """Convenience helper: export active transformation chain directly to strict JSON text."""
    return serialize_recipe_to_json(export_session_recipe(session))


def validate_recipe_dict(
    recipe: Any,
    max_operations: int = MAX_RECIPE_OPERATIONS,
    max_nesting_depth: int = MAX_RECIPE_NESTING_DEPTH,
) -> dict[str, Any]:
    """
    Strictly validate an imported or constructed recipe dictionary without executing any
    operations, returning an independent deep copy on success (EDA-050 / EDA-051 / EDA-052).
    """
    if type(recipe) is not dict:
        raise RecipeValidationError("Recipe root must be a JSON object.")

    # Recursive tree safety check first: rejects forbidden executable keys, NaN/Inf, deep nesting
    _validate_json_tree(recipe, path="recipe", depth=0, max_depth=max_nesting_depth)

    unknown_root = sorted(set(recipe.keys()) - _ALLOWED_ROOT_KEYS)
    if unknown_root:
        raise RecipeValidationError(
            f"Recipe root contains unsupported unknown field(s): {unknown_root}."
        )
    missing_root = sorted(_REQUIRED_ROOT_KEYS - set(recipe.keys()))
    if missing_root:
        raise RecipeValidationError(
            f"Recipe root is missing required field(s): {missing_root}."
        )

    schema_ver = recipe["recipe_schema_version"]
    if not _is_strict_int(schema_ver) or schema_ver != RECIPE_SCHEMA_VERSION:
        migration_hint = (
            f" Prior development schema v1 (v0.3.0-dev) recipes are incompatible with "
            f"schema v{RECIPE_SCHEMA_VERSION} ({ENGINE_VERSION}) and must be re-exported."
            if schema_ver == 1 and _is_strict_int(schema_ver)
            else ""
        )
        raise RecipeValidationError(
            f"Unsupported recipe_schema_version {schema_ver!r} (type {type(schema_ver).__name__}). "
            f"Exact integer version {RECIPE_SCHEMA_VERSION} is required.{migration_hint}"
        )

    engine_ver = recipe["engine_version"]
    if type(engine_ver) is not str or engine_ver not in SUPPORTED_ENGINE_VERSIONS:
        raise RecipeValidationError(
            f"Unsupported engine_version {engine_ver!r}. "
            f"Supported engine versions: {sorted(SUPPORTED_ENGINE_VERSIONS)}."
        )

    if "privacy_notice" in recipe and type(recipe["privacy_notice"]) is not str:
        raise RecipeValidationError("Field 'privacy_notice' must be a string.")

    # Validate source_dataset strictly
    source = recipe["source_dataset"]
    if type(source) is not dict:
        raise RecipeValidationError("Field 'source_dataset' must be a JSON object.")

    unknown_source = sorted(set(source.keys()) - _ALLOWED_SOURCE_KEYS)
    if unknown_source:
        raise RecipeValidationError(
            f"Field 'source_dataset' contains unsupported unknown field(s): {unknown_source}."
        )
    missing_source = sorted(_REQUIRED_SOURCE_KEYS - set(source.keys()))
    if missing_source:
        raise RecipeValidationError(
            f"Field 'source_dataset' is missing required field(s): {missing_source}."
        )

    fp_algo = source["fingerprint_algorithm"]
    if type(fp_algo) is not str or fp_algo != FINGERPRINT_ALGORITHM:
        raise RecipeValidationError(
            f"Unsupported source fingerprint_algorithm {fp_algo!r}. Expected '{FINGERPRINT_ALGORITHM}'."
        )

    fp_schema = source["fingerprint_schema_version"]
    if not _is_strict_int(fp_schema) or fp_schema != FINGERPRINT_SCHEMA_VERSION:
        migration_hint = (
            f" Prior development fingerprint schema v{fp_schema} is incompatible with "
            f"schema v{FINGERPRINT_SCHEMA_VERSION} ({ENGINE_VERSION}); re-export the recipe "
            f"under {ENGINE_VERSION}."
            if _is_strict_int(fp_schema) and fp_schema in (1, 2)
            else ""
        )
        raise RecipeValidationError(
            f"Unsupported source fingerprint_schema_version {fp_schema!r}. "
            f"Exact integer version {FINGERPRINT_SCHEMA_VERSION} is required.{migration_hint}"
        )

    source_fp = _validate_sha256_hex(source["fingerprint"], "source_dataset.fingerprint")
    source_shape = _validate_shape_pair(source["shape"], "source_dataset.shape")
    source_cols = _validate_strict_str_list(source["columns"], "source_dataset.columns")
    if len(source_cols) != source_shape[1]:
        raise RecipeValidationError(
            f"Contradictory source_dataset metadata: columns length ({len(source_cols)}) "
            f"does not match source_dataset.shape[1] ({source_shape[1]})."
        )

    source_kind = source["source_kind"]
    if type(source_kind) is not str or source_kind not in ("upload", "sample", "in_memory"):
        raise RecipeValidationError(
            f"Unsupported source_dataset.source_kind {source_kind!r}."
        )

    if "raw_source_fingerprint" in source:
        _validate_sha256_hex(source["raw_source_fingerprint"], "source_dataset.raw_source_fingerprint")
    if "raw_byte_size" in source and not _is_strict_nonneg_int(source["raw_byte_size"]):
        raise RecipeValidationError("Field 'source_dataset.raw_byte_size' must be a non-negative int.")
    if "parser_settings" in source and type(source["parser_settings"]) is not dict:
        raise RecipeValidationError("Field 'source_dataset.parser_settings' must be a JSON object.")
    if "sample_generator" in source and (
        type(source["sample_generator"]) is not str or not source["sample_generator"]
    ):
        raise RecipeValidationError("Field 'source_dataset.sample_generator' must be a non-empty string.")
    if "sample_seed" in source and source["sample_seed"] is not None and not _is_strict_int(source["sample_seed"]):
        raise RecipeValidationError("Field 'source_dataset.sample_seed' must be an integer or null.")
    if "sample_schema_version" in source:
        s_ver = source["sample_schema_version"]
        if not _is_strict_int(s_ver) or s_ver != SAMPLE_GENERATOR_SCHEMA_VERSION:
            raise RecipeValidationError(
                f"Unsupported source_dataset.sample_schema_version {s_ver!r} "
                f"(expected {SAMPLE_GENERATOR_SCHEMA_VERSION})."
            )

    operations = recipe["operations"]
    if type(operations) is not list:
        raise RecipeValidationError("Field 'operations' must be a JSON array.")
    if len(operations) > max_operations:
        raise RecipeValidationError(
            f"Recipe contains {len(operations)} operations, exceeding maximum limit of {max_operations}."
        )

    expected_final_fp = _validate_sha256_hex(
        recipe["expected_final_fingerprint"], "expected_final_fingerprint"
    )
    expected_final_shape = _validate_shape_pair(
        recipe["expected_final_shape"], "expected_final_shape"
    )

    prev_expected_fp = source_fp
    prev_expected_shape = list(source_shape)

    for idx, op in enumerate(operations):
        prefix = f"operations[{idx}]"
        if type(op) is not dict:
            raise RecipeValidationError(f"{prefix} must be a JSON object.")

        unknown_op_keys = sorted(set(op.keys()) - _ALLOWED_OPERATION_KEYS)
        if unknown_op_keys:
            raise RecipeValidationError(
                f"{prefix} contains unsupported unknown field(s): {unknown_op_keys}."
            )
        missing_op_keys = sorted(_REQUIRED_OPERATION_KEYS - set(op.keys()))
        if missing_op_keys:
            raise RecipeValidationError(
                f"{prefix} is missing required authoritative field(s): {missing_op_keys}."
            )

        op_schema_ver = op["operation_schema_version"]
        if not _is_strict_int(op_schema_ver) or op_schema_ver != OPERATION_SCHEMA_VERSION:
            raise RecipeValidationError(
                f"{prefix}.operation_schema_version {op_schema_ver!r} is unsupported "
                f"(exact integer {OPERATION_SCHEMA_VERSION} required)."
            )

        op_type = op["operation_type"]
        if type(op_type) is not str or op_type not in SUPPORTED_OPERATIONS:
            raise RecipeValidationError(
                f"{prefix}.operation_type {op_type!r} is not in the explicit allowlist "
                f"{sorted(SUPPORTED_OPERATIONS)}."
            )

        params = op["parameters"]
        if type(params) is not dict:
            raise RecipeValidationError(f"{prefix}.parameters must be a JSON object.")
        try:
            validate_operation_parameters(op_type, params, df_columns=source_cols)
        except (TransformationError, StatisticalValidationError, ValidationError) as exc:
            raise RecipeValidationError(f"{prefix}.parameters invalid: {exc}") from exc

        _validate_strict_str_list(op["selected_columns"], f"{prefix}.selected_columns")
        _validate_strict_str_list(op["affected_columns"], f"{prefix}.affected_columns")
        _validate_strict_str_list(
            op["effective_protected_columns"], f"{prefix}.effective_protected_columns"
        )
        _validate_strict_str_list(
            op["dtype_only_changed_columns"], f"{prefix}.dtype_only_changed_columns"
        )

        designated_target = op["designated_target"]
        if designated_target is not None and (type(designated_target) is not str or not designated_target):
            raise RecipeValidationError(
                f"{prefix}.designated_target must be a non-empty string or null."
            )

        allow_override = op["allow_target_modification"]
        if type(allow_override) is not bool:
            raise RecipeValidationError(
                f"{prefix}.allow_target_modification must be a boolean."
            )

        scope = op["protection_scope"]
        expected_scope = OPERATION_PROTECTION_SCOPES[op_type]
        if type(scope) is not str or scope != expected_scope:
            raise RecipeValidationError(
                f"{prefix}.protection_scope {scope!r} does not match expected scope "
                f"'{expected_scope}' for '{op_type}'."
            )

        in_fp = _validate_sha256_hex(op["input_fingerprint"], f"{prefix}.input_fingerprint")
        out_fp = _validate_sha256_hex(op["output_fingerprint"], f"{prefix}.output_fingerprint")
        if in_fp != prev_expected_fp:
            raise RecipeValidationError(
                f"{prefix}.input_fingerprint ({in_fp[:12]}) does not chain from previous "
                f"expected state ({prev_expected_fp[:12]})."
            )
        if out_fp == in_fp:
            raise RecipeValidationError(
                f"{prefix} records an identical input and output fingerprint ({in_fp[:12]}); "
                "no-op steps are excluded from active recipes."
            )

        in_shape = _validate_shape_pair(op["expected_input_shape"], f"{prefix}.expected_input_shape")
        out_shape = _validate_shape_pair(op["expected_output_shape"], f"{prefix}.expected_output_shape")
        if in_shape != prev_expected_shape:
            raise RecipeValidationError(
                f"{prefix}.expected_input_shape {in_shape} does not chain from previous "
                f"expected shape {prev_expected_shape}."
            )
        if out_shape[1] != in_shape[1]:
            raise RecipeValidationError(
                f"Contradictory {prefix}.expected_output_shape {out_shape}: allowlisted EDA-M02 "
                f"operations do not add or remove columns (expected {in_shape[1]} columns)."
            )
        if expected_scope == "column_values" and out_shape[0] != in_shape[0]:
            raise RecipeValidationError(
                f"Contradictory {prefix}.expected_output_shape {out_shape}: column-value operation "
                f"'{op_type}' cannot change row count ({in_shape[0]})."
            )
        if out_shape[0] > in_shape[0]:
            raise RecipeValidationError(
                f"Contradictory {prefix}.expected_output_shape {out_shape}: operation '{op_type}' "
                f"cannot increase row count above {in_shape[0]}."
            )

        removed_rows = op["removed_rows"]
        if not _is_strict_nonneg_int(removed_rows):
            raise RecipeValidationError(f"{prefix}.removed_rows must be a non-negative integer.")
        if removed_rows != (in_shape[0] - out_shape[0]):
            raise RecipeValidationError(
                f"Contradictory {prefix}.removed_rows ({removed_rows}): expected "
                f"{in_shape[0] - out_shape[0]} from input/output row counts."
            )

        changed_cells = op["changed_cells"]
        if not _is_strict_nonneg_int(changed_cells):
            raise RecipeValidationError(f"{prefix}.changed_cells must be a non-negative integer.")
        max_possible_cells = out_shape[0] * out_shape[1]
        if changed_cells > max_possible_cells:
            raise RecipeValidationError(
                f"Contradictory {prefix}.changed_cells ({changed_cells}): exceeds total cells "
                f"in output dataset ({max_possible_cells})."
            )

        total_events = op["total_modification_events"]
        if not _is_strict_nonneg_int(total_events):
            raise RecipeValidationError(
                f"{prefix}.total_modification_events must be a non-negative integer."
            )
        if op_type in ROW_REMOVAL_OPERATIONS:
            if changed_cells != 0 or total_events != 0:
                raise RecipeValidationError(
                    f"Contradictory {prefix}: pure row-removal operation '{op_type}' must have "
                    "changed_cells == 0 and total_modification_events == 0."
                )
        elif total_events < changed_cells:
            raise RecipeValidationError(
                f"Contradictory {prefix}: total_modification_events ({total_events}) cannot be "
                f"less than distinct changed_cells ({changed_cells})."
            )

        # Informational fields (type-checked cleanly)
        if "warnings" in op:
            _validate_strict_str_list(op["warnings"], f"{prefix}.warnings", allow_empty_items=True)
        if "fitted_parameters" in op and type(op["fitted_parameters"]) is not dict:
            raise RecipeValidationError(f"{prefix}.fitted_parameters must be a JSON object.")

        prev_expected_fp = out_fp
        prev_expected_shape = out_shape

    if prev_expected_fp != expected_final_fp:
        raise RecipeValidationError(
            "Final operation output_fingerprint (or source fingerprint for empty recipe) "
            "does not match expected_final_fingerprint."
        )
    if prev_expected_shape != expected_final_shape:
        raise RecipeValidationError(
            f"Contradictory expected_final_shape {expected_final_shape}: final chained shape "
            f"is {prev_expected_shape}."
        )

    return copy.deepcopy(recipe)


def parse_recipe_json(
    raw_json: str | bytes,
    max_bytes: int = MAX_RECIPE_BYTES,
    max_operations: int = MAX_RECIPE_OPERATIONS,
    max_nesting_depth: int = MAX_RECIPE_NESTING_DEPTH,
) -> dict[str, Any]:
    """
    Safely parse and validate a JSON transformation recipe with strict byte-size,
    RFC-8259 constant, finite-float, duplicate-key, nesting-depth, schema version,
    allowlist, and parameter checks (EDA-050 / EDA-052).
    """
    if isinstance(raw_json, bytes):
        if len(raw_json) > max_bytes:
            raise RecipeValidationError(
                f"Recipe size ({len(raw_json):,} bytes) exceeds maximum limit of {max_bytes:,} bytes."
            )
        try:
            text = raw_json.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RecipeValidationError(f"Recipe bytes are not valid UTF-8: {exc}") from exc
    elif isinstance(raw_json, str):
        try:
            raw_len = len(raw_json.encode("utf-8", errors="strict"))
        except UnicodeEncodeError as exc:
            raise RecipeValidationError(
                f"Recipe text contains malformed Unicode (unpaired surrogate code points): {exc}"
            ) from exc
        if raw_len > max_bytes:
            raise RecipeValidationError(
                f"Recipe size ({raw_len:,} bytes) exceeds maximum limit of {max_bytes:,} bytes."
            )
        text = raw_json
    else:
        raise RecipeValidationError("Recipe input must be a UTF-8 string or bytes.")

    if not text.strip():
        raise RecipeValidationError("Recipe JSON is empty.")

    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonstandard_json_constant,
            parse_float=_parse_strict_finite_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except RecipeValidationError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise RecipeValidationError(f"Malformed recipe JSON: {exc}") from exc

    return validate_recipe_dict(
        parsed,
        max_operations=max_operations,
        max_nesting_depth=max_nesting_depth,
    )


def replay_recipe_on_session(
    session: TransformationSession,
    recipe: dict[str, Any],
    commit: bool = True,
) -> TransformationSession:
    """
    Deterministically replay a validated JSON recipe starting from `session`'s immutable
    original dataset.

    - Strictly validates the recipe schema first (`RecipeValidationError`).
    - Refuses to run on a dataset whose original fingerprint, shape, or columns do not match
      `recipe["source_dataset"]` (`RecipeReplayError`).
    - Recomputes every operation from scratch on an isolated staged `TransformationSession`.
    - Verifies EVERY authoritative provenance field at each step (`input_fingerprint`,
      `output_fingerprint`, `expected_input_shape`, `expected_output_shape`, `changed_cells`,
      `total_modification_events`, `removed_rows`, `affected_columns`,
      `dtype_only_changed_columns`, `effective_protected_columns`, `protection_scope`) AND
      the final fingerprint & shape (`RecipeReplayError`).
    - If ANY check or operation fails, raises `RecipeReplayError` and leaves `session`
      (working dataset, history, cursor, snapshots, and redo stack) completely unchanged.
    - When `commit=True`, atomically adopts the verified staged session into `session`.
    """
    if not isinstance(session, TransformationSession):
        raise RecipeValidationError("Expected a TransformationSession instance.")

    validated = validate_recipe_dict(recipe)

    source = validated["source_dataset"]
    expected_source_fp = source["fingerprint"]
    expected_source_shape = tuple(source["shape"])
    expected_source_cols = tuple(source["columns"])

    if session.original_fingerprint != expected_source_fp:
        raise RecipeReplayError(
            f"Dataset mismatch: recipe targets source fingerprint {expected_source_fp[:12]}, "
            f"but the loaded original dataset has fingerprint {session.original_fingerprint[:12]}. "
            "Cross-dataset recipe application is not supported in EDA-M02."
        )
    if session.identity.shape != expected_source_shape:
        raise RecipeReplayError(
            f"Dataset shape mismatch: recipe expects {expected_source_shape}, "
            f"but loaded original dataset has shape {session.identity.shape}."
        )
    if session.identity.columns != expected_source_cols:
        raise RecipeReplayError(
            f"Dataset column mismatch: recipe expects {list(expected_source_cols)}, "
            f"but loaded original dataset has {list(session.identity.columns)}."
        )

    staged = TransformationSession(
        original_df=session.get_original_df_copy(),
        identity=session.identity,
        max_undo_snapshots=session.max_undo_snapshots,
        snapshot_memory_budget_bytes=session.snapshot_memory_budget_bytes,
    )

    total_steps = len(validated["operations"])
    for idx, op in enumerate(validated["operations"], start=1):
        op_type = op["operation_type"]
        params = op["parameters"]
        prot_cols = op["effective_protected_columns"]
        designated_target = op["designated_target"]
        allow_override = op["allow_target_modification"]

        if staged.current_fingerprint != op["input_fingerprint"]:
            raise RecipeReplayError(
                f"Pre-step fingerprint mismatch at step {idx} ('{op_type}'): "
                f"expected {op['input_fingerprint'][:12]}, actual {staged.current_fingerprint[:12]}. "
                "Replay aborted atomically."
            )

        staged_shape = list(staged.get_current_df_copy().shape)
        if staged_shape != op["expected_input_shape"]:
            raise RecipeReplayError(
                f"Pre-step shape mismatch at step {idx} ('{op_type}'): "
                f"expected {op['expected_input_shape']}, actual {staged_shape}. "
                "Replay aborted atomically."
            )

        try:
            record = staged.apply_operation(
                operation_type=op_type,
                parameters=params,
                protected_columns=prot_cols,
                designated_target=designated_target,
                allow_target_modification=allow_override,
            )
        except Exception as exc:
            raise RecipeReplayError(
                f"Replay failed at step {idx} ('{op_type}'): {exc}. "
                "Previous working dataset and history remain unchanged."
            ) from exc

        if record.outcome == "no_op":
            raise RecipeReplayError(
                f"Step {idx} ('{op_type}') unexpectedly produced a no-op during replay. "
                "Replay aborted atomically."
            )

        if staged.current_fingerprint != op["output_fingerprint"]:
            label = "Final" if idx == total_steps else "Intermediate"
            raise RecipeReplayError(
                f"{label} fingerprint mismatch after step {idx} ('{op_type}'): "
                f"expected {op['output_fingerprint'][:12]}, actual {staged.current_fingerprint[:12]}. "
                "Replay aborted atomically."
            )

        actual_out_shape = [record.output_rows, record.output_cols]
        if actual_out_shape != op["expected_output_shape"]:
            raise RecipeReplayError(
                f"Output shape mismatch after step {idx} ('{op_type}'): "
                f"expected {op['expected_output_shape']}, actual {actual_out_shape}. "
                "Replay aborted atomically."
            )

        if record.changed_cells != op["changed_cells"]:
            raise RecipeReplayError(
                f"Authoritative provenance mismatch at step {idx} ('{op_type}'): "
                f"recipe claims changed_cells={op['changed_cells']}, "
                f"recomputed changed_cells={record.changed_cells}. Replay aborted atomically."
            )
        if record.total_modification_events != op["total_modification_events"]:
            raise RecipeReplayError(
                f"Authoritative provenance mismatch at step {idx} ('{op_type}'): "
                f"recipe claims total_modification_events={op['total_modification_events']}, "
                f"recomputed total_modification_events={record.total_modification_events}. "
                "Replay aborted atomically."
            )
        if record.removed_rows != op["removed_rows"]:
            raise RecipeReplayError(
                f"Authoritative provenance mismatch at step {idx} ('{op_type}'): "
                f"recipe claims removed_rows={op['removed_rows']}, "
                f"recomputed removed_rows={record.removed_rows}. Replay aborted atomically."
            )
        if list(record.affected_columns) != op["affected_columns"]:
            raise RecipeReplayError(
                f"Authoritative provenance mismatch at step {idx} ('{op_type}'): "
                f"recipe claims affected_columns={op['affected_columns']}, "
                f"recomputed affected_columns={list(record.affected_columns)}. "
                "Replay aborted atomically."
            )
        if list(record.dtype_only_changed_columns) != op["dtype_only_changed_columns"]:
            raise RecipeReplayError(
                f"Authoritative provenance mismatch at step {idx} ('{op_type}'): "
                f"recipe claims dtype_only_changed_columns={op['dtype_only_changed_columns']}, "
                f"recomputed dtype_only_changed_columns={list(record.dtype_only_changed_columns)}. "
                "Replay aborted atomically."
            )
        if list(record.effective_protected_columns) != op["effective_protected_columns"]:
            raise RecipeReplayError(
                f"Authoritative provenance mismatch at step {idx} ('{op_type}'): "
                f"recipe claims effective_protected_columns={op['effective_protected_columns']}, "
                f"recomputed effective_protected_columns={list(record.effective_protected_columns)}. "
                "Replay aborted atomically."
            )

    expected_final_fp = validated["expected_final_fingerprint"]
    if staged.current_fingerprint != expected_final_fp:
        raise RecipeReplayError(
            f"Final fingerprint mismatch after replaying {total_steps} step(s): "
            f"expected {expected_final_fp[:12]}, actual {staged.current_fingerprint[:12]}. "
            "Replay aborted atomically."
        )

    expected_final_shape = tuple(validated["expected_final_shape"])
    actual_shape = staged.get_current_df_copy().shape
    if actual_shape != expected_final_shape:
        raise RecipeReplayError(
            f"Final shape mismatch after replay: expected {expected_final_shape}, "
            f"actual {actual_shape}."
        )

    if commit:
        session.adopt_verified_session(staged)
        return session
    return staged


def replay_recipe_json_on_session(
    session: TransformationSession,
    raw_json: str | bytes,
    commit: bool = True,
) -> TransformationSession:
    """Parse, strictly validate, and atomically replay a JSON recipe string/bytes on `session`."""
    recipe = parse_recipe_json(raw_json)
    return replay_recipe_on_session(session, recipe, commit=commit)
