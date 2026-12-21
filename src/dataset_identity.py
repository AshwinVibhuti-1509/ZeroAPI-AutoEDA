"""
Deterministic Dataset Identity, Ownership-Safe Cloning & Canonical Fingerprinting
(EDA-M02-R3 / EDA-022, EDA-051, EDA-053, EDA-057, EDA-058).

Replaces fragile `filename:size` upload keys with cryptographic SHA-256 identity
distinguishing:
A. Raw source fingerprint: SHA-256 over exact uploaded file bytes + parser metadata.
B. Parsed dataset fingerprint: Schema-versioned, length-prefixed canonical SHA-256
   (`FINGERPRINT_SCHEMA_VERSION = 3`) over DataFrame shape, row index metadata/values,
   column-axis metadata/labels (including `columns.name`, `columns.dtype`, and complete
   `MultiIndex` level definitions, codes, names, dtypes, and `sortorder` for both row
   and column MultiIndex structures), column dtypes (including full `CategoricalDtype`
   category index type, name, dtype, ordering, and values, and structured
   `DatetimeTZDtype` timezone metadata), and ordered typed cell values.
C. Sample dataset identity: Generator name, deterministic seed, generator schema
   version, and parsed DataFrame fingerprint.

Explicit Supported Fingerprint Type Contract (`EDA-058`):
- Supported Dtype Families (`SUPPORTED_FINGERPRINT_DTYPE_FAMILIES`):
  - Standard & nullable booleans (`bool`, `boolean`)
  - Standard & nullable signed/unsigned integers (`int8..64`, `uint8..64`, `Int8..64`, `UInt8..64`)
  - Standard & nullable IEEE-754 real floats (`float16`, `float32`, `float64`, `Float32`, `Float64`)
  - Strings & object columns containing explicitly supported immutable scalars (`string`, `object`, `str`)
  - `CategoricalDtype` whose `categories` index has a supported dtype
  - Temporal dtypes: naive `datetime64[unit]`, timezone-aware `DatetimeTZDtype(unit, tz)` with a
    canonical timezone (`datetime.timezone`, `zoneinfo.ZoneInfo`, `pytz`, or fixed/file `dateutil.tz`),
    and `timedelta64[unit]`
- Explicitly Unsupported / Rejected Dtype & Value Families (`UNSUPPORTED_FINGERPRINT_DTYPE_FAMILIES`):
  - Complex numbers (`complex`, `complex64`, `complex128`, `np.complexfloating`)
  - Extended-precision floats (`np.longdouble` / `float128`)
  - Pandas `PeriodDtype`, `IntervalDtype`, `SparseDtype`, Arrow/custom `ExtensionDtype`s
  - Mutable containers & opaque objects (`list`, `dict`, `set`, `tuple` cells, `bytearray`,
    `memoryview`, custom subclasses of primitive types, arbitrary class instances, callables)
  - Opaque or host-dependent `datetime.tzinfo` subclasses (e.g., `dateutil.tz.tzlocal`, custom `tzinfo`)
  - Invalid UTF-8 strings containing unpaired Unicode surrogate code points
  - Validated at BOTH the dtype/axis level (including 0-row and all-NA DataFrames) and cell level;
    nondeterministic `repr()` fallback is never used.

Canonical Parsed DataFrame Serialization Contract (`FINGERPRINT_SCHEMA_VERSION = 3`):
- Header: `ZEROAPI_DF_FP_V3;`
- Every structural field is length-prefixed: `<TAG>:<byte_len>:<payload>;`
- Structural axes:
  - `SHAPE:<rows>,<cols>;`
  - Row index via `_encode_index_bytes(df.index, b"IDX")` (for `MultiIndex`, encodes `nlevels`,
    `sortorder`, per-level `name`, `dtype`, full level `Index` definition including unused
    level entries via `_encode_index_bytes(lvl, ...)`, per-level `codes`, and visible tuples)
  - Column axis via `_encode_index_bytes(df.columns, b"COLS")` (identical full `MultiIndex` contract)
  - Per-column payload: `COL_START:<idx>`, `COL_DTYPE:<encoded dtype>`, followed by
    `n_rows` typed scalar cell tokens.
- Supported immutable scalar cell tokens (temporal types dispatched BEFORE `np.integer` so
  `np.timedelta64` is never captured by `isinstance(val, np.integer)`):
  - Missing (`None`, `pd.NA`, `pd.NaT`, `NaN`, `np.datetime64('NaT')`, `np.timedelta64('NaT')`,
    `Decimal('NaN')` / `Decimal('sNaN')`): `NA:0:;`
  - Bool (`bool`, `np.bool_`): `BOOL:1:1;` or `BOOL:1:0;`
  - Pandas Timestamp (`pd.Timestamp`): `DT_TS:<len>:<raw_i64_in_unit>|<unit>|<count>|<fold>|<utcoffset_us_or_NONE>|<tz_token>;`
    (reads `val.asm8.view("int64")` directly, avoiding nanosecond `OverflowError` on non-ns dates outside 1677–2262)
  - NumPy datetime64 (`np.datetime64`): `DT_NP64:<len>:<int64_value>|<unit>|<count>;`
  - Pandas Timedelta (`pd.Timedelta`): `TD_PD:<len>:<raw_i64_in_unit>|<unit>|<count>;`
    (reads `val.asm8.view("int64")` directly, avoiding nanosecond `OverflowError` on large non-ns durations)
  - NumPy timedelta64 (`np.timedelta64`): `TD_NP64:<len>:<int64_value>|<unit>|<count>;`
  - Int (`int`, `np.integer`): `INT:<len>:<decimal>;`
  - Float (`float`, `np.float16`, `np.float32`, `np.float64`):
    - Infinite: `INF:1:+;` or `INF:1:-;`
    - Finite: `FLOAT:16:<big-endian IEEE-754 float64 hex with -0.0 normalized to +0.0>;`
  - String (`str`, `np.str_`, valid UTF-8): `STR:<utf8_byte_len>:<utf8_bytes>;`
  - Immutable Bytes (`bytes`, `np.bytes_`): `BYTES:<len>:<raw_bytes>;`
  - Python datetime (`datetime.datetime`): `DT_PY:<len>:<isoformat>|<fold>|<utcoffset_us_or_NONE>|<tz_token>;`
  - Python timedelta (`datetime.timedelta`): `TD_PY:<len>:<days>|<seconds>|<microseconds>;`
  - Python date (`datetime.date`): `DATE:<len>:<isoformat>;`
  - Python time (`datetime.time`): `TIME_PY:<len>:<isoformat>|<fold>|<utcoffset_us_or_NONE>|<tz_token>;`
  - Decimal (`decimal.Decimal`): `DEC:<len>:<str>;` (or `DEC_INF:1:+/-;` or `NA:0:;`; preserves exact decimal scale & sign)

Ownership-Safe DataFrame Cloning (`EDA-057`):
- `clone_dataframe_owned(df)` allocates physically independent NumPy and ExtensionArray buffers
  for every column, row index, column index, `MultiIndex`, `Categorical` codes & categories,
  nullable masked `_data`/`_mask` arrays, and deep-copied `df.attrs`. Survives external in-place
  buffer mutation and Pandas Copy-on-Write (`pd.options.mode.copy_on_write = True`).

Intentional Normalization vs. Exact Equality Semantics (`EDA-053` / `EDA-058`):
- Fingerprints enforce strict schema, dtype, axis-metadata, timezone, and value equality.
- Exactly two intentional cell-level normalizations apply within a column:
  1. Missing sentinels (`None`, `pd.NA`, `pd.NaT`, `NaN`, `Decimal('NaN')`) map to `NA:0:;`
     while column dtype remains hashed separately in `COL_DTYPE`.
  2. IEEE-754 float signed zero `-0.0` normalizes to `+0.0`.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, field
import datetime
from decimal import Decimal
import hashlib
import io
import math
import struct
from types import MappingProxyType
from typing import Any, Literal
import zoneinfo

import numpy as np
import pandas as pd

from src.data_loader import (
    SAMPLE_DATASETS,
    load_sample_dataset,
    load_uploaded_file,
)
from src.validation import ValidationError

FINGERPRINT_ALGORITHM: str = "sha256"
FINGERPRINT_SCHEMA_VERSION: int = 3
SAMPLE_GENERATOR_SCHEMA_VERSION: int = 1

SUPPORTED_FINGERPRINT_DTYPE_FAMILIES: tuple[str, ...] = (
    "bool",
    "boolean",
    "integer",
    "unsigned_integer",
    "nullable_integer",
    "float_ieee754_up_to_64bit",
    "nullable_float",
    "string",
    "object_supported_immutable_scalars",
    "categorical_with_supported_categories",
    "datetime64",
    "datetime64_tz_canonical",
    "timedelta64",
)

UNSUPPORTED_FINGERPRINT_DTYPE_FAMILIES: tuple[str, ...] = (
    "complex",
    "float_extended_precision_longdouble",
    "period",
    "interval",
    "sparse",
    "arrow_or_custom_extension_dtype",
    "mutable_or_opaque_objects",
    "opaque_or_host_local_tzinfo",
    "unpaired_unicode_surrogates",
)

_SUPPORTED_NULLABLE_EXTENSION_DTYPES: tuple[type, ...] = (
    pd.BooleanDtype,
    pd.StringDtype,
    pd.Int8Dtype,
    pd.Int16Dtype,
    pd.Int32Dtype,
    pd.Int64Dtype,
    pd.UInt8Dtype,
    pd.UInt16Dtype,
    pd.UInt32Dtype,
    pd.UInt64Dtype,
    pd.Float32Dtype,
    pd.Float64Dtype,
)

SourceKind = Literal["upload", "sample", "in_memory"]


def freeze_value(value: Any) -> Any:
    """
    Recursively convert nested mutable mappings/sequences into immutable read-only
    structures (`MappingProxyType`, `tuple`, `frozenset`) so authoritative provenance
    and identity metadata cannot be mutated externally (EDA-051).
    """
    if isinstance(value, Mapping):
        frozen_dict = {k: freeze_value(v) for k, v in value.items()}
        return MappingProxyType(frozen_dict)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def unfreeze_value(value: Any) -> Any:
    """
    Recursively convert frozen provenance structures into fresh, independent plain
    Python `dict` / `list` copies safe for strict JSON serialization and external callers
    (EDA-051).
    """
    if isinstance(value, Mapping):
        return {k: unfreeze_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [unfreeze_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [unfreeze_value(item) for item in sorted(value, key=str)]
    return value


def _clone_array_owned(arr: Any) -> Any:
    """
    Allocate a physically independent backing array/ExtensionArray copy regardless of
    Pandas Copy-on-Write (`pd.options.mode.copy_on_write`) or read-only views (EDA-057).
    """
    if isinstance(arr, np.ndarray):
        return np.array(arr, copy=True)
    if isinstance(arr, pd.Categorical):
        cloned_cats = _clone_index_owned(arr.categories)
        cloned_codes = np.array(arr.codes, copy=True)
        return pd.Categorical.from_codes(
            cloned_codes,
            dtype=pd.CategoricalDtype(categories=cloned_cats, ordered=arr.ordered),
        )
    if isinstance(arr, (pd.arrays.IntegerArray, pd.arrays.FloatingArray, pd.arrays.BooleanArray)):
        return type(arr)(
            np.array(arr._data, copy=True),
            np.array(arr._mask, copy=True),
            copy=False,
        )
    if hasattr(arr, "copy"):
        return arr.copy()
    return copy.deepcopy(arr)


def _clone_index_owned(idx: pd.Index) -> pd.Index:
    """
    Clone a Pandas Index (`RangeIndex`, `MultiIndex`, `CategoricalIndex`, `DatetimeIndex`,
    `TimedeltaIndex`, or standard `Index`) with physically owned backing buffers (EDA-057).
    """
    if isinstance(idx, pd.RangeIndex):
        return pd.RangeIndex(
            start=idx.start,
            stop=idx.stop,
            step=idx.step,
            name=copy.deepcopy(idx.name),
        )
    if isinstance(idx, pd.MultiIndex):
        cloned_levels = [_clone_index_owned(lvl) for lvl in idx.levels]
        cloned_codes = [np.array(code, copy=True) for code in idx.codes]
        return pd.MultiIndex(
            levels=cloned_levels,
            codes=cloned_codes,
            names=copy.deepcopy(list(idx.names)),
            sortorder=idx.sortorder,
            verify_integrity=False,
        )
    if isinstance(idx, pd.CategoricalIndex):
        cloned_cats = _clone_index_owned(idx.categories)
        cloned_codes = np.array(idx.codes, copy=True)
        cat = pd.Categorical.from_codes(
            cloned_codes,
            dtype=pd.CategoricalDtype(categories=cloned_cats, ordered=idx.ordered),
        )
        return pd.CategoricalIndex(cat, name=copy.deepcopy(idx.name))
    if isinstance(idx, pd.DatetimeIndex):
        cloned_arr = _clone_array_owned(idx._values)
        return pd.DatetimeIndex(cloned_arr, freq=idx.freq, name=copy.deepcopy(idx.name))
    if isinstance(idx, pd.TimedeltaIndex):
        cloned_arr = _clone_array_owned(idx._values)
        return pd.TimedeltaIndex(cloned_arr, freq=idx.freq, name=copy.deepcopy(idx.name))
    cloned_arr = _clone_array_owned(idx._values)
    return pd.Index(
        cloned_arr,
        dtype=cloned_arr.dtype,
        name=copy.deepcopy(idx.name),
        copy=False,
        tupleize_cols=False,
    )


def clone_dataframe_owned(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create an ownership-safe, physically isolated clone of `df` (EDA-057).

    Guarantees:
    - Zero shared backing memory (`np.shares_memory == False`) across all NumPy columns,
      nullable masked arrays (`_data` and `_mask`), `Categorical` codes & categories,
      temporal arrays, row indexes, column axes, and `MultiIndex` levels/codes—even when
      `pd.options.mode.copy_on_write = True`.
    - Deep-copies `df.attrs` so nested metadata mutations cannot bleed across copies.
    - Preserves duplicate row labels, MultiIndex rows/columns, exact dtypes, and `flags`.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValidationError("Expected a pandas DataFrame for ownership-safe cloning.")

    cloned_index = _clone_index_owned(df.index)
    cloned_columns = _clone_index_owned(df.columns)
    n_cols = df.shape[1]

    if n_cols == 0:
        out = pd.DataFrame(index=cloned_index, columns=cloned_columns)
    else:
        col_arrays = {
            idx: pd.Series(
                _clone_array_owned(df.iloc[:, idx]._values),
                index=cloned_index,
                dtype=df.dtypes.iloc[idx],
                copy=False,
            )
            for idx in range(n_cols)
        }
        out = pd.DataFrame(col_arrays, index=cloned_index, copy=False)
        out.columns = cloned_columns

    if df.attrs:
        out.attrs = copy.deepcopy(df.attrs)
    out.flags.allows_duplicate_labels = df.flags.allows_duplicate_labels
    return out


def _frame_token(tag: bytes, payload: bytes) -> bytes:
    return tag + b":" + str(len(payload)).encode("ascii") + b":" + payload + b";"


def _encode_utf8_strict(text: str, context: str) -> bytes:
    try:
        return text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValidationError(
            f"Invalid Unicode string (unpaired surrogate code point) in {context}: {exc}"
        ) from exc


def _timedelta_to_microseconds(td: datetime.timedelta | None) -> int:
    if td is None:
        return 0
    return int(td.days * 86_400_000_000 + td.seconds * 1_000_000 + td.microseconds)


def _encode_timezone_bytes(tz: Any) -> bytes:
    """
    Canonically serialize supported timezone objects without falling back to opaque `str()`/`repr()`
    or host-dependent local timezones (EDA-058).
    """
    if tz is None:
        return b"NONE"
    if isinstance(tz, datetime.timezone):
        off_us = _timedelta_to_microseconds(tz.utcoffset(None))
        tz_name = tz.tzname(None) or ""
        return _encode_utf8_strict(f"FIXED|{off_us}|{tz_name}", "timezone name")
    if isinstance(tz, zoneinfo.ZoneInfo):
        if tz.key is None:
            raise ValidationError(
                "Unsupported anonymous zoneinfo.ZoneInfo (key=None) for deterministic fingerprinting (EDA-058)."
            )
        return _encode_utf8_strict(f"ZONEINFO|{tz.key}", "ZoneInfo key")

    tz_mod = type(tz).__module__
    tz_cls_name = type(tz).__qualname__

    # Safe duck-typed support for pytz timezones (without adding a hard import)
    if tz_mod.startswith("pytz"):
        zone = getattr(tz, "zone", None)
        if isinstance(zone, str) and zone:
            return _encode_utf8_strict(f"PYTZ|{zone}", "pytz zone")
        minutes = getattr(tz, "_minutes", None)
        if isinstance(minutes, int):
            return f"PYTZ_FIXED|{minutes}".encode("ascii")

    # Safe duck-typed support for deterministic dateutil.tz timezones (rejecting host-local tzlocal)
    if tz_mod.startswith("dateutil.tz"):
        if tz_cls_name == "tzutc":
            return b"DATEUTIL_UTC"
        if tz_cls_name == "tzoffset":
            off_us = _timedelta_to_microseconds(tz.utcoffset(None))
            name = getattr(tz, "_name", None) or ""
            return _encode_utf8_strict(f"DATEUTIL_OFFSET|{off_us}|{name}", "dateutil tzoffset")
        filename = getattr(tz, "_filename", None)
        if isinstance(filename, str) and filename:
            return _encode_utf8_strict(f"DATEUTIL_FILE|{filename}", "dateutil tzfile")

    raise ValidationError(
        f"Unsupported opaque or host-dependent timezone '{tz_mod}.{tz_cls_name}' "
        "for deterministic fingerprinting (EDA-058). Use datetime.timezone, zoneinfo.ZoneInfo, "
        "or a named IANA timezone."
    )


def _validate_supported_dtype(dtype: Any) -> None:
    """
    Enforce the explicit supported fingerprint dtype contract at schema/axis level so
    unsupported dtypes (complex, longdouble, Period, Interval, Sparse, unknown ExtensionDtype)
    are rejected consistently even on 0-row or all-NA DataFrames (EDA-058).
    """
    if isinstance(dtype, pd.CategoricalDtype):
        _validate_supported_dtype(dtype.categories.dtype)
        return
    if isinstance(dtype, pd.DatetimeTZDtype):
        _encode_timezone_bytes(dtype.tz)
        return
    if isinstance(dtype, _SUPPORTED_NULLABLE_EXTENSION_DTYPES):
        return
    if isinstance(dtype, np.dtype):
        if dtype.kind in ("b", "i", "u", "O", "U", "S", "M", "m"):
            return
        if dtype.kind == "f" and dtype.itemsize <= 8:
            return
    cls = type(dtype)
    raise ValidationError(
        f"Unsupported dtype '{dtype}' ({cls.__module__}.{cls.__qualname__}) for deterministic "
        f"fingerprinting (EDA-058). Supported dtype families: {SUPPORTED_FINGERPRINT_DTYPE_FAMILIES}."
    )


def _validate_supported_index(idx: pd.Index) -> None:
    """Recursively validate all index and MultiIndex level dtypes (EDA-058)."""
    if isinstance(idx, pd.MultiIndex):
        for lvl in idx.levels:
            _validate_supported_index(lvl)
        return
    _validate_supported_dtype(idx.dtype)


def validate_dataframe_fingerprint_types(df: pd.DataFrame) -> None:
    """
    Validate all index, column-axis, and column dtypes of `df` against the explicit supported
    fingerprint type contract (EDA-058).
    """
    if not isinstance(df, pd.DataFrame):
        raise ValidationError("Expected a pandas DataFrame for fingerprinting.")
    _validate_supported_index(df.index)
    _validate_supported_index(df.columns)
    for col_idx in range(df.shape[1]):
        _validate_supported_dtype(df.iloc[:, col_idx].dtype)


def _encode_scalar_bytes(val: Any) -> bytes:
    """
    Serialize an explicitly supported immutable scalar into an injective, length-prefixed
    byte token. Rejects mutable containers, custom primitive subclasses, unsupported numeric/
    temporal types, and opaque Python objects without `repr()` fallback (EDA-051 / EDA-053 / EDA-058).
    """
    if val is None or val is pd.NA or val is pd.NaT:
        return b"NA:0:;"

    val_type = type(val)

    # Must check bool before int because bool subclasses int in Python
    if val_type is bool or isinstance(val, np.bool_):
        return b"BOOL:1:1;" if bool(val) else b"BOOL:1:0;"

    # Must check NumPy & Pandas temporal scalars BEFORE generic np.integer because
    # np.timedelta64 subclasses np.signedinteger -> np.integer in NumPy (EDA-058).
    # Also check pd.Timestamp before datetime.datetime and pd.Timedelta before datetime.timedelta.
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return b"NA:0:;"
        asm8 = val.asm8
        unit_str, count = np.datetime_data(asm8.dtype)
        # Read raw unit-native int64 via asm8.view("int64") to prevent nanosecond overflow
        # on non-ns dates outside [1677-09-21, 2262-04-11] (EDA-058).
        raw_i64 = int(asm8.view("int64"))
        tz_bytes = _encode_timezone_bytes(val.tz)
        fold_val = int(getattr(val, "fold", 0))
        off = val.utcoffset() if val.tz is not None else None
        off_str = "NONE" if off is None else str(_timedelta_to_microseconds(off))
        payload = f"{raw_i64}|{unit_str}|{count}|{fold_val}|{off_str}|".encode("ascii") + tz_bytes
        return _frame_token(b"DT_TS", payload)

    if isinstance(val, np.datetime64):
        if bool(np.isnat(val)):
            return b"NA:0:;"
        unit_str, count = np.datetime_data(val.dtype)
        int_val = int(val.view("int64"))
        payload = f"{int_val}|{unit_str}|{count}".encode("ascii")
        return _frame_token(b"DT_NP64", payload)

    if isinstance(val, pd.Timedelta):
        if pd.isna(val):
            return b"NA:0:;"
        asm8 = val.asm8
        unit_str, count = np.datetime_data(asm8.dtype)
        # Read raw unit-native int64 via asm8.view("int64") to prevent nanosecond overflow (EDA-058).
        raw_i64 = int(asm8.view("int64"))
        payload = f"{raw_i64}|{unit_str}|{count}".encode("ascii")
        return _frame_token(b"TD_PD", payload)

    if isinstance(val, np.timedelta64):
        if bool(np.isnat(val)):
            return b"NA:0:;"
        unit_str, count = np.datetime_data(val.dtype)
        int_val = int(val.view("int64"))
        payload = f"{int_val}|{unit_str}|{count}".encode("ascii")
        return _frame_token(b"TD_NP64", payload)

    if val_type is int or isinstance(val, np.integer):
        payload = str(int(val)).encode("ascii")
        return _frame_token(b"INT", payload)

    if val_type is float or isinstance(val, (np.float16, np.float32, np.float64)):
        fval = float(val)
        if math.isnan(fval):
            return b"NA:0:;"
        if math.isinf(fval):
            return b"INF:1:+;" if fval > 0 else b"INF:1:-;"
        if fval == 0.0:
            fval = 0.0
        hex_bits = struct.pack("!d", fval).hex().encode("ascii")
        return _frame_token(b"FLOAT", hex_bits)

    if val_type in (str, np.str_):
        return _frame_token(b"STR", _encode_utf8_strict(str(val), "string scalar"))

    if val_type in (bytes, np.bytes_):
        return _frame_token(b"BYTES", bytes(val))

    if val_type is datetime.datetime:
        tz_bytes = _encode_timezone_bytes(val.tzinfo)
        off = val.utcoffset() if val.tzinfo is not None else None
        off_str = "NONE" if off is None else str(_timedelta_to_microseconds(off))
        payload = f"{val.isoformat()}|{val.fold}|{off_str}|".encode("utf-8") + tz_bytes
        return _frame_token(b"DT_PY", payload)

    if val_type is datetime.timedelta:
        payload = f"{val.days}|{val.seconds}|{val.microseconds}".encode("ascii")
        return _frame_token(b"TD_PY", payload)

    if val_type is datetime.date:
        return _frame_token(b"DATE", val.isoformat().encode("ascii"))

    if val_type is datetime.time:
        tz_bytes = _encode_timezone_bytes(val.tzinfo)
        off = val.utcoffset() if val.tzinfo is not None else None
        off_str = "NONE" if off is None else str(_timedelta_to_microseconds(off))
        payload = f"{val.isoformat()}|{val.fold}|{off_str}|".encode("utf-8") + tz_bytes
        return _frame_token(b"TIME_PY", payload)

    if val_type is Decimal:
        if val.is_nan():
            return b"NA:0:;"
        if val.is_infinite():
            return b"DEC_INF:1:+;" if val > 0 else b"DEC_INF:1:-;"
        return _frame_token(b"DEC", str(val).encode("ascii"))

    raise ValidationError(
        f"Unsupported cell or label object type '{val_type.__module__}.{val_type.__qualname__}' "
        "for deterministic fingerprinting (EDA-053 / EDA-058). Mutable containers, custom "
        "subclasses, complex/extended floats, and opaque Python objects are not supported."
    )


def _encode_index_bytes(idx: pd.Index, prefix: bytes) -> bytes:
    """
    Serialize any supported Pandas Index (row index, column axis, or CategoricalDtype
    categories index) capturing index type, axis/level names, dtypes, complete MultiIndex
    level definitions/codes/sortorder, and ordered entries (EDA-053 / EDA-058).
    """
    parts: list[bytes] = [
        _frame_token(prefix + b"_TYPE", type(idx).__name__.encode("utf-8")),
    ]
    if isinstance(idx, pd.MultiIndex):
        parts.append(_frame_token(prefix + b"_LEVELS", str(idx.nlevels).encode("ascii")))
        parts.append(_frame_token(prefix + b"_SORTORDER", _encode_scalar_bytes(idx.sortorder)))
        for lvl_i in range(idx.nlevels):
            parts.append(_frame_token(prefix + b"_NAME", _encode_scalar_bytes(idx.names[lvl_i])))
            parts.append(
                _frame_token(prefix + b"_DTYPE", _encode_dtype_bytes(idx.dtypes.iloc[lvl_i]))
            )
            parts.append(
                _frame_token(
                    prefix + b"_LEVEL_DEF",
                    _encode_index_bytes(idx.levels[lvl_i], prefix + b"_LVL"),
                )
            )
            codes_arr = np.asarray(idx.codes[lvl_i], dtype=np.int64)
            codes_payload = ",".join(str(int(c)) for c in codes_arr.tolist()).encode("ascii")
            parts.append(_frame_token(prefix + b"_CODES", codes_payload))
        for entry in idx.tolist():
            entry_bytes = b"".join(_encode_scalar_bytes(elem) for elem in entry)
            parts.append(_frame_token(prefix + b"_TUPLE", entry_bytes))
    else:
        parts.append(_frame_token(prefix + b"_NAME", _encode_scalar_bytes(idx.name)))
        parts.append(_frame_token(prefix + b"_DTYPE", _encode_dtype_bytes(idx.dtype)))
        if isinstance(idx, pd.RangeIndex):
            parts.append(
                _frame_token(
                    prefix + b"_RANGE",
                    f"{idx.start},{idx.stop},{idx.step}".encode("ascii"),
                )
            )
        for entry in idx.tolist():
            parts.append(_frame_token(prefix + b"_VAL", _encode_scalar_bytes(entry)))
    return b"".join(parts)


def _encode_dtype_bytes(dtype: Any) -> bytes:
    """
    Validate and serialize a supported Pandas/NumPy column or index dtype, preserving complete
    `CategoricalDtype` and `DatetimeTZDtype` metadata (EDA-053 / EDA-058).
    """
    _validate_supported_dtype(dtype)
    if isinstance(dtype, pd.CategoricalDtype):
        parts = [
            _frame_token(b"DTYPE_KIND", b"CategoricalDtype"),
            _frame_token(b"CAT_ORDERED", b"1" if dtype.ordered else b"0"),
            _frame_token(b"CAT_INDEX", _encode_index_bytes(dtype.categories, b"CAT")),
        ]
        return b"".join(parts)
    if isinstance(dtype, pd.DatetimeTZDtype):
        parts = [
            _frame_token(b"DTYPE_KIND", b"DatetimeTZDtype"),
            _frame_token(b"DT_UNIT", str(dtype.unit).encode("ascii")),
            _frame_token(b"DT_TZ", _encode_timezone_bytes(dtype.tz)),
        ]
        return b"".join(parts)
    return _frame_token(b"DTYPE_STR", str(dtype).encode("utf-8"))


def compute_raw_bytes_fingerprint(raw_bytes: bytes | bytearray | memoryview) -> str:
    """Compute SHA-256 hex digest over exact raw uploaded source bytes (EDA-022)."""
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise ValidationError("raw_bytes must be a bytes-like object.")
    return hashlib.sha256(bytes(raw_bytes)).hexdigest()


def compute_dataframe_fingerprint(df: pd.DataFrame) -> str:
    """
    Compute deterministic schema-v3 SHA-256 fingerprint of a Pandas DataFrame
    (EDA-022 / EDA-053 / EDA-058).

    Enforces the explicit supported fingerprint type contract across all axes, dtypes,
    MultiIndex level definitions/codes, and cell values (including 0-row and all-NA frames).
    """
    validate_dataframe_fingerprint_types(df)

    hasher = hashlib.sha256()
    hasher.update(b"ZEROAPI_DF_FP_V3;")
    hasher.update(_frame_token(b"SHAPE", f"{df.shape[0]},{df.shape[1]}".encode("ascii")))
    hasher.update(_encode_index_bytes(df.index, b"IDX"))
    hasher.update(_encode_index_bytes(df.columns, b"COLS"))

    n_cols = df.shape[1]
    for col_idx in range(n_cols):
        series = df.iloc[:, col_idx]
        hasher.update(_frame_token(b"COL_START", str(col_idx).encode("ascii")))
        hasher.update(_frame_token(b"COL_DTYPE", _encode_dtype_bytes(series.dtype)))
        for val in series.tolist():
            hasher.update(_encode_scalar_bytes(val))

    return hasher.hexdigest()


@dataclass(frozen=True)
class DatasetIdentity:
    """
    Structured, recursively immutable content-based identity separating raw source bytes,
    canonical parsed DataFrame fingerprint, and descriptive metadata (EDA-022 / EDA-051).
    """

    source_kind: SourceKind
    display_name: str
    parsed_fingerprint: str
    shape: tuple[int, int]
    columns: tuple[str, ...]
    dtypes: Mapping[str, str]
    raw_source_fingerprint: str | None = None
    raw_byte_size: int | None = None
    parser_settings: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    sample_generator: str | None = None
    sample_seed: int | None = None
    sample_schema_version: int | None = None
    fingerprint_algorithm: str = FINGERPRINT_ALGORITHM
    fingerprint_schema_version: int = FINGERPRINT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        # Recursively freeze nested metadata so external callers cannot mutate provenance (EDA-051)
        object.__setattr__(self, "shape", (int(self.shape[0]), int(self.shape[1])))
        object.__setattr__(self, "columns", tuple(str(c) for c in self.columns))
        object.__setattr__(self, "dtypes", freeze_value({str(k): str(v) for k, v in self.dtypes.items()}))
        object.__setattr__(self, "parser_settings", freeze_value(dict(self.parser_settings)))

    @property
    def session_key(self) -> str:
        """
        Content-based session identity key (EDA-022).
        Filename is intentionally excluded so identical content re-uploads preserve valid
        session state while distinct bytes with identical filename & size always differ.
        """
        if self.source_kind == "upload":
            return f"upload:{self.raw_source_fingerprint}:{self.parsed_fingerprint}"
        if self.source_kind == "sample":
            return (
                f"sample:{self.sample_generator}:v{self.sample_schema_version}:"
                f"seed={self.sample_seed}:{self.parsed_fingerprint}"
            )
        return f"in_memory:{self.parsed_fingerprint}"

    def abbreviated_fingerprint(self, length: int = 12) -> str:
        """Return abbreviated parsed DataFrame SHA-256 prefix for readable UI display."""
        return self.parsed_fingerprint[: max(6, int(length))]

    def abbreviated_raw_fingerprint(self, length: int = 12) -> str | None:
        """Return abbreviated raw-bytes SHA-256 prefix for uploaded files, or None."""
        if self.raw_source_fingerprint is None:
            return None
        return self.raw_source_fingerprint[: max(6, int(length))]

    def to_recipe_source_dict(self) -> dict[str, Any]:
        """Serialize a fresh, independent strict JSON-compatible source dataset identity block."""
        payload: dict[str, Any] = {
            "fingerprint_algorithm": self.fingerprint_algorithm,
            "fingerprint_schema_version": int(self.fingerprint_schema_version),
            "fingerprint": self.parsed_fingerprint,
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "columns": [str(c) for c in self.columns],
            "source_kind": self.source_kind,
        }
        if self.raw_source_fingerprint is not None:
            payload["raw_source_fingerprint"] = self.raw_source_fingerprint
        if self.raw_byte_size is not None:
            payload["raw_byte_size"] = int(self.raw_byte_size)
        if self.parser_settings:
            payload["parser_settings"] = unfreeze_value(self.parser_settings)
        if self.sample_generator is not None:
            payload["sample_generator"] = self.sample_generator
            payload["sample_seed"] = int(self.sample_seed) if self.sample_seed is not None else None
            payload["sample_schema_version"] = (
                int(self.sample_schema_version)
                if self.sample_schema_version is not None
                else SAMPLE_GENERATOR_SCHEMA_VERSION
            )
        return payload


class _NamedBytesIO(io.BytesIO):
    """BytesIO wrapper exposing a `.name` attribute for `load_uploaded_file()`."""

    def __init__(self, initial_bytes: bytes, name: str) -> None:
        super().__init__(initial_bytes)
        self.name = name


def build_in_memory_identity(
    df: pd.DataFrame,
    display_name: str = "In-Memory Dataset",
) -> DatasetIdentity:
    """Construct a content-based `DatasetIdentity` for an in-memory DataFrame."""
    parsed_fp = compute_dataframe_fingerprint(df)
    return DatasetIdentity(
        source_kind="in_memory",
        display_name=display_name,
        parsed_fingerprint=parsed_fp,
        shape=(int(df.shape[0]), int(df.shape[1])),
        columns=tuple(str(c) for c in df.columns.tolist()),
        dtypes={str(col): str(df.iloc[:, idx].dtype) for idx, col in enumerate(df.columns)},
    )


def load_uploaded_with_identity(
    raw_bytes: bytes,
    filename: str,
) -> tuple[pd.DataFrame, DatasetIdentity]:
    """
    Load uploaded .csv or .xlsx bytes using accepted `load_uploaded_file()` and compute
    both raw-bytes SHA-256 and parsed DataFrame SHA-256 identities (EDA-022).
    """
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise ValidationError("Uploaded file content must be bytes.")
    raw = bytes(raw_bytes)
    raw_fp = compute_raw_bytes_fingerprint(raw)

    lower = str(filename).lower()
    if lower.endswith(".csv"):
        try:
            raw.decode("utf-8")
            detected_encoding = "utf-8"
        except UnicodeDecodeError:
            detected_encoding = "latin-1"
        parser_settings: dict[str, Any] = {
            "file_format": "csv",
            "encoding": detected_encoding,
            "header_deduplication": True,
        }
    elif lower.endswith(".xlsx"):
        parser_settings = {
            "file_format": "xlsx",
            "engine": "openpyxl",
            "header_deduplication": True,
        }
    else:
        parser_settings = {
            "file_format": "unknown",
            "header_deduplication": True,
        }

    buf = _NamedBytesIO(raw, name=filename)
    df = load_uploaded_file(buf)
    parsed_fp = compute_dataframe_fingerprint(df)

    identity = DatasetIdentity(
        source_kind="upload",
        display_name=str(filename),
        parsed_fingerprint=parsed_fp,
        shape=(int(df.shape[0]), int(df.shape[1])),
        columns=tuple(str(c) for c in df.columns.tolist()),
        dtypes={str(col): str(df.iloc[:, idx].dtype) for idx, col in enumerate(df.columns)},
        raw_source_fingerprint=raw_fp,
        raw_byte_size=len(raw),
        parser_settings=parser_settings,
    )
    return df, identity


def load_sample_with_identity(
    name: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, DatasetIdentity]:
    """
    Generate a deterministic built-in sample dataset using accepted `load_sample_dataset()`
    and attach its generator, seed, schema version, and parsed DataFrame fingerprint (EDA-022).
    """
    if name not in SAMPLE_DATASETS:
        raise ValidationError(
            f"Unknown sample dataset '{name}'. Available samples: {sorted(SAMPLE_DATASETS.keys())}."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValidationError(f"Sample seed must be an integer (got {seed!r}).")

    df = load_sample_dataset(name, seed=seed)
    parsed_fp = compute_dataframe_fingerprint(df)
    identity = DatasetIdentity(
        source_kind="sample",
        display_name=f"{name} (Sample)",
        parsed_fingerprint=parsed_fp,
        shape=(int(df.shape[0]), int(df.shape[1])),
        columns=tuple(str(c) for c in df.columns.tolist()),
        dtypes={str(col): str(df.iloc[:, idx].dtype) for idx, col in enumerate(df.columns)},
        sample_generator=name,
        sample_seed=seed,
        sample_schema_version=SAMPLE_GENERATOR_SCHEMA_VERSION,
    )
    return df, identity
