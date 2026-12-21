# ZeroAPI AutoEDA — EDA-M02 / R1 / R2 / R3 / FINAL Architecture & Contracts (`v0.3.4-dev`)

## 1. Module Ownership & Dependency DAG

EDA-M02 through EDA-M02-FINAL layers three pure-Python modules cleanly above the accepted M01 core without altering any of the 8 existing M01 `src/*.py` modules (all byte-identical to `v0.2.5`):

```text
app.py (Streamlit UI shell — thin view, explicit actions, EDA-056 stale ML disclosure)
  ├── src/dataset_identity.py         (EDA-022 / 051 / 053 / 057 / 058 / 061: SHA-256 v3 identity, dtype-preserving owned cloning & type contract)
  │     └── src/data_loader.py        (accepted M01, byte-identical)
  ├── src/transformation_engine.py    (EDA-023 / 024 / 050 / 051 / 054 / 055 / 056 / 057)
  │     ├── src/dataset_identity.py
  │     ├── src/health_report.py      (accepted M01 cleaning algorithms, byte-identical)
  │     ├── src/stats_core.py         (accepted M01 numerical core, byte-identical)
  │     └── src/validation.py         (accepted M01 validation, byte-identical)
  └── src/transformation_recipe.py    (EDA-023 / 050 / 051 / 052 / 053 / 059: strict JSON v2 recipe, Unicode-safe parsing & replay)
        ├── src/dataset_identity.py
        └── src/transformation_engine.py
```

---

## 2. Canonical Dataset Identity & Fingerprint Schema v3 (`EDA-022`, `EDA-053` & `EDA-058`)

### 2.1 Three Distinct Identity Layers
1. **Raw Source Fingerprint** (`compute_raw_bytes_fingerprint`):
   - `hashlib.sha256(raw_bytes).hexdigest()` over exact uploaded file bytes.
   - `display_name` (filename) is descriptive metadata only and is excluded from `DatasetIdentity.session_key`.
   - Records `raw_byte_size` and frozen `parser_settings` (`file_format`, `encoding`, `engine`, `header_deduplication`).
2. **Parsed Dataset Fingerprint** (`compute_dataframe_fingerprint`, `FINGERPRINT_SCHEMA_VERSION = 3`):
   - Never relies on Python's salted `hash()` and **never uses a `repr()` fallback**.
   - Length-prefixed canonical byte stream fed into `hashlib.sha256()`:
     - Magic version prefix: `ZEROAPI_DF_FP_V3;`
     - Structural tokens framed as `<TAG>:<byte_len>:<payload>;`:
       - `SHAPE`: `<n_rows>,<n_cols>`
       - Row index via `_encode_index_bytes(df.index, b"IDX")`: `IDX_TYPE`, `IDX_NAME`, `IDX_DTYPE`, `IDX_RANGE` (for `RangeIndex`), and ordered `IDX_VAL` tokens; for `MultiIndex`, encodes `IDX_LEVELS`, `IDX_SORTORDER`, per-level `IDX_NAME`, `IDX_DTYPE`, complete `IDX_LEVEL_DEF` (recursive `_encode_index_bytes` over every level including unused level values), `IDX_CODES` (exact `int64` code arrays), and visible `IDX_TUPLE` entries.
       - Column axis via `_encode_index_bytes(df.columns, b"COLS")`: identical complete encoding for `Index` and `MultiIndex` columns (`COLS_TYPE`, `COLS_NAME`, `COLS_DTYPE`, full `COLS_LEVEL_DEF` / `COLS_CODES` / `COLS_SORTORDER` for column MultiIndexes, and ordered labels).
       - Per-column payload: `COL_START:<idx>`, `COL_DTYPE:<encoded dtype>`, followed by `n_rows` typed scalar tokens.
       - `CategoricalDtype` encoding (`_encode_dtype_bytes`): `DTYPE_KIND=CategoricalDtype`, `CAT_ORDERED=0|1`, and `CAT_INDEX=_encode_index_bytes(dtype.categories, b"CAT")`, preserving underlying category index type, name, dtype (e.g., `int64` vs `uint64`), category order, and exact typed values.
       - Explicitly supported immutable scalar cell tokens (`EDA-058`, with NumPy/Pandas temporal checks strictly ordered **before** generic `np.integer` so `np.timedelta64` never falls into `int()`):
         - Missing (`None`, `pd.NA`, `pd.NaT`, `NaN`, `np.datetime64('NaT')`, `np.timedelta64('NaT')`, `Decimal('NaN')`): `NA:0:;`
         - Boolean (`bool`, `np.bool_`, checked before `int`): `BOOL:1:1;` / `BOOL:1:0;`
         - Temporal types (checked before `np.integer`): `DT_TS` (`pd.Timestamp`: `<asm8_int64>|<unit>|<count>|<fold>|<utcoffset_us_or_NONE>|<canonical_tz>`, avoiding nanosecond overflow on out-of-ns dates), `DT_NP64` (`np.datetime64`: `<int64>|<unit>|<count>`), `TD_PD` (`pd.Timedelta`: `<asm8_int64>|<unit>|<count>`), `TD_NP64` (`np.timedelta64`: `<int64>|<unit>|<count>`), `DT_PY` (`datetime.datetime`: `<isoformat>|<fold>|<utcoffset_us_or_NONE>|<canonical_tz>`), `TD_PY` (`datetime.timedelta`: `<days>|<seconds>|<microseconds>`), `DATE` (`datetime.date`: `<isoformat>`), `TIME_PY` (`datetime.time`: `<isoformat>|<fold>|<utcoffset_us_or_NONE>|<canonical_tz>`).
         - Integer (`int`, `np.integer`): `INT:<len>:<decimal>;`
         - Float (`float`, `np.float16`, `np.float32`, `np.float64`): `INF:1:+;` / `INF:1:-;` or finite `FLOAT:16:<big-endian IEEE-754 float64 hex with -0.0 -> +0.0>;`
         - String (`str`, `np.str_`, valid UTF-8 surrogate-free): `STR:<utf8_len>:<utf8_bytes>;`
         - Immutable Bytes (`bytes`, `np.bytes_`): `BYTES:<len>:<raw>;`
         - Decimal (`decimal.Decimal`): `DEC:<len>:<str>;` (or `DEC_INF:1:+/-;` or `NA:0:;`).
       - **Explicit Supported vs. Unsupported Type Contract (`EDA-051` / `EDA-053` / `EDA-058`)**: `validate_dataframe_fingerprint_types(df)` enforces `SUPPORTED_FINGERPRINT_DTYPE_FAMILIES` recursively across row/column axes (including all `MultiIndex` levels, used or unused) and column dtypes (even on 0-row or all-NA frames), rejecting complex numbers, extended floats (`longdouble`), `PeriodDtype`, `IntervalDtype`, `SparseDtype`, unknown `ExtensionDtype`s, opaque/host-local `tzinfo`, mutable containers (`list`, `dict`, `set`, `tuple`, `bytearray`, `memoryview`), custom primitive subclasses, opaque objects, and unpaired Unicode surrogates with `ValidationError` (translated to `TransformationError` by `TransformationSession`).
3. **Sample Dataset Identity** (`load_sample_with_identity`):
   - Records `sample_generator`, `sample_seed`, `sample_schema_version = 1`, and `parsed_fingerprint`.

### 2.2 Ownership-Safe, Dtype-Preserving DataFrame Cloning (`EDA-057` & `EDA-061`)
- `clone_dataframe_owned(df)` allocates physically independent NumPy and ExtensionArray buffers for all columns, nullable masked `_data`/`_mask` arrays, `Categorical` codes & categories, `RangeIndex`/`MultiIndex` (preserving `levels`, `codes`, `names`, and `sortorder`)/`DatetimeIndex`/`TimedeltaIndex`, and deep-copied `df.attrs`.
- Each column is wrapped in an explicitly typed `pd.Series(_clone_array_owned(df.iloc[:, idx]._values), index=cloned_index, dtype=df.dtypes.iloc[idx], copy=False)` before DataFrame assembly (`EDA-061`), preventing Pandas from coercing `object` columns containing NumPy/Pandas temporal scalars (`np.timedelta64`, `np.datetime64`, `NaT`, `pd.Timestamp`, `pd.Timedelta`) into `timedelta64`/`datetime64` dtypes.
- All `TransformationSession` ingress, egress (`original_df`, `current_df`, `get_original_df_copy()`, `get_current_df_copy()`), isolated operation execution, and undo/redo snapshot boundaries use `clone_dataframe_owned()` so external in-place buffer mutation or Pandas Copy-on-Write (`pd.options.mode.copy_on_write = True`) cannot corrupt stored states.

### 2.3 Semantic Equivalence vs. Exact Equality & Intentional Normalizations (`EDA-053` / `EDA-058`)
- Fingerprints enforce **strict schema, dtype, axis-metadata (including complete MultiIndex level definitions, codes, and `sortorder`), timezone, and value equality** (NOT loose semantic equivalence across distinct dtypes: `int64` vs `float64`, `int64` vs `Int64`, and `Categorical(int64)` vs `Categorical(uint64)` always yield distinct hashes).
- Exactly two documented cell-level normalizations apply within a column:
  1. Missing sentinels (`None`, `pd.NA`, `pd.NaT`, `NaN`, `np.datetime64('NaT')`, `np.timedelta64('NaT')`, `Decimal('NaN')`) map to `NA:0:;` while column dtype remains hashed separately in `COL_DTYPE`.
  2. Float signed zero `-0.0` normalizes to `+0.0`.

### 2.4 Schema & Engine Version Migration Policy (`v0.3.0-dev`..`v0.3.3-dev` -> `v0.3.4-dev`)
- `SUPPORTED_ENGINE_VERSIONS = frozenset({"0.3.4-dev"})` with `RECIPE_SCHEMA_VERSION = 2`, `OPERATION_SCHEMA_VERSION = 2`, and `FINGERPRINT_SCHEMA_VERSION = 3`.
- Recipes exported under prior development versions (`v0.3.0-dev`, `v0.3.1-dev`, `v0.3.2-dev`, `v0.3.3-dev`) or prior fingerprint schemas (`fingerprint_schema_version` `1` or `2`) are **explicitly rejected** during `validate_recipe_dict()` / `parse_recipe_json()` with an actionable migration message instructing users to re-export recipes on `v0.3.4-dev`. Compatibility with superseded development versions is never silently claimed.

---

## 3. Transformation Engine Contracts (`EDA-023`, `EDA-050`, `EDA-051`, `EDA-054`, `EDA-055`)

### 3.1 Exception Contracts (`EDA-050`)
- All M01 `StatisticalValidationError` and `ValidationError` exceptions raised during parameter validation, session initialization, or isolated execution are translated at module boundaries into `TransformationError` (subclass of `ValidationError`) with original messages and `from exc` exception chaining preserved.
- Recipe structural/parameter errors always raise `RecipeValidationError(TransformationError)` with chaining; replay execution and authoritative provenance mismatches always raise `RecipeReplayError(TransformationError)`.
- Column-list parameters (`subset`, `protected_columns`) explicitly reject scalars (`123`), strings, bytes, and dictionaries (`{"x": 1}`), and parameter dictionaries reject non-string keys.

### 3.2 Recursively Immutable Provenance (`EDA-051`)
- `DatasetIdentity` freezes `dtypes` and `parser_settings` via `MappingProxyType` in `__post_init__`.
- `TransformationRecord` recursively freezes `parameters` and `fitted_parameters` via `MappingProxyType` and `tuple` in `__post_init__`.
- `to_recipe_operation_dict()`, `to_audit_dict()`, `DatasetIdentity.to_recipe_source_dict()`, and `export_session_recipe()` always return completely independent plain-Python deep copies so external mutation can never alter authoritative session records.

### 3.3 Subset Deduplication Protection (`EDA-054`)
- `drop_duplicates` explicitly distinguishes:
  - **Full-row deduplication** (`subset=None` or all columns): legitimate exact full-row duplicates are removed cleanly (`deduplication_mode="full_row"`).
  - **Subset deduplication** (`subset` is a proper subset of columns): inspects all protected columns and `designated_target` outside `subset` using M01 `compute_row_keys()` and `canonical_cell_key()`. Any duplicate subset group with conflicting protected/target values is **rejected by default** with `TransformationError`.
  - Explicit override `allow_conflicting_protected_values=True` is permitted only when explicitly passed, is recorded in the recipe parameters, discloses conflicting columns/groups/discarded rows in `warnings` and `fitted_parameters`, and never silently aggregates or replaces target values.

### 3.4 Composite Operation Provenance (`EDA-055`)
- `TransformationRecord` strictly separates:
  - `changed_cells`: exact distinct retained cells whose canonical value changed (never cumulative modification events).
  - `total_modification_events`: sum of constituent cell-modification events across steps (e.g., `[inf, 1.0, 2.0]` under `apply_recommended_fixes` records `changed_cells=1`, `total_modification_events=2`).
  - `removed_rows`: count of dropped rows.
  - `dtype_only_changed_columns`: columns whose dtype changed with 0 cell-value changes.
- For `apply_recommended_fixes`, step 1 (`drop_duplicates`) is the sole row-removal step; distinct retained changed cells are measured by comparing the post-step-1 retained DataFrame against the final output (`cell_comparison_scope="retained_rows_post_row_removal"` when rows were removed, `"full_input_vs_output"` otherwise). Non-noop constituent warnings are propagated into the parent record.

---

## 4. Bounded Undo/Redo History & Memory Budget (`EDA-024`)

- `DEFAULT_MAX_UNDO_SNAPSHOTS = 20`, `DEFAULT_SNAPSHOT_MEMORY_BUDGET_BYTES = 128 MiB` (approximate pandas `memory_usage(deep=True)` heuristic, not a hard OS RSS cap).
- `_original_df` and `_current_df` are always retained outside the eviction pool. Evicted intermediate snapshots preserve the complete active recipe and are transparently reconstructed via fingerprint-verified replay from the nearest retained prior snapshot or `_original_df`.

---

## 5. Strict Local JSON Recipe v2 Contract (`EDA-052` / `EDA-059`)

- **Parser & Unicode Protections**: `parse_constant` rejects `NaN`/`Infinity`/`-Infinity`; `parse_float` rejects overflowed numeric literals (`1e999`); `object_pairs_hook` rejects duplicate JSON object keys; strict UTF-8 encode/decode and recursive surrogate checks reject raw unpaired surrogates, JSON-escaped `\ud800`, and invalid UTF-8 bytes as `RecipeValidationError` (`EDA-059`); `MAX_RECIPE_BYTES = 1 MiB`, `MAX_RECIPE_OPERATIONS = 200`, `MAX_RECIPE_NESTING_DEPTH = 12`; zero `eval`/`exec`/`pickle`.
- **Version Policy**: Exact integer `recipe_schema_version == 2`, `fingerprint_schema_version == 3`, `operation_schema_version == 2`, and `engine_version in SUPPORTED_ENGINE_VERSIONS` (`{"0.3.4-dev"}`). Prior fingerprint schema versions (`1`, `2`), floating versions (`3.0`, `2.0`, `1.0`), and booleans are rejected.
- **Unknown-Field Policy**: Strict allowlist at root, `source_dataset`, and `operations[i]`; unknown fields and forbidden executable keys anywhere in the JSON tree are rejected.
- **Authoritative vs. Informational Fields**:
  - **Authoritative Verified Fields** (required, chain-checked statically, and recomputed & checked for exact equality on replay): `source_dataset` (`fingerprint_algorithm`, `fingerprint_schema_version`, `fingerprint`, `shape`, `columns`, `source_kind`), `operations[i]` (`operation_schema_version`, `operation_type`, `parameters`, `selected_columns`, `affected_columns`, `effective_protected_columns`, `designated_target`, `allow_target_modification`, `protection_scope`, `input_fingerprint`, `output_fingerprint`, `expected_input_shape`, `expected_output_shape`, `changed_cells`, `total_modification_events`, `removed_rows`, `dtype_only_changed_columns`), and root (`expected_final_fingerprint`, `expected_final_shape`).
  - **Informational Metadata Fields** (structurally validated & finite-checked, non-authoritative): `privacy_notice`, `source_dataset.parser_settings`, `source_dataset.raw_source_fingerprint`, `source_dataset.raw_byte_size`, `operations[i].warnings`, `operations[i].fitted_parameters`.
- **Integrity vs. Authorship Notice**: SHA-256 hashes verify content/state integrity and deterministic replay reproducibility only—they do NOT authenticate the identity of the recipe author.

---

## 6. Cached ML Result Attribution (`EDA-056`)

- `MLEvaluationConfig` binds each cached ML result to the immutable original dataset fingerprint plus normalized `target_col`, `feature_cols`, `model_name`, `task_type`, `test_size`, RF `n_estimators` & `max_depth` (`None` for linear models), `max_categories`, `winsorize_iqr_in_fold`, `duplicate_policy`, `max_split_deviation`, and `random_state`.
- `resolve_cached_ml_result()` classifies cached state as `"missing"`, `"invalidated"` (different dataset), `"fresh"` (exact config match; preserved across exploratory cleaning edits since ML runs on `df_original`), or `"stale"` (same dataset, changed controls -> discloses exact changed settings and original evaluation configuration in `app.py`).
