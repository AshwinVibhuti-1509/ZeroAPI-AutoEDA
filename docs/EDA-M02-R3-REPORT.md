# ZeroAPI AutoEDA — EDA-M02-R3 Final Fingerprint & Regression Micro-Patch Report (`v0.3.3-dev`)

## 1. Executive Summary

Following independent audit **EDA-AUD-009** of `ZeroAPI-AutoEDA-EDA-M02-R2.zip` (`v0.3.2-dev`, verdict: **CONDITIONAL PASS**, 107/108 `pytest` passed, 7/7 compliance checks passed, all 8 accepted M01 `src/*.py` modules byte-identical), this targeted micro-patch (**EDA-M02-R3**, version `0.3.3-dev`) resolves the remaining fingerprint and test-fixture findings without altering the accepted architecture, statistical/ML algorithms, transformation/undo engine, or UI design.

---

## 2. Targeted Corrections Implemented

### 2.1 `EDA-060` (P2) — Invalid Large-Timedelta Test Fixture
- **Location**: `tests/test_dataset_identity.py::test_eda_058_explicit_fingerprint_type_contract_and_temporal_handling`
- **Root Cause**: `pd.Timedelta(days=200000).as_unit("s")` overflowed during `pd.Timedelta(days=200000)` nanosecond construction before `.as_unit("s")` could run.
- **Fix**: Replaced the `"td_s"` column fixture with:
  ```python
  pd.Series(
      np.array(
          [200000, -200000],
          dtype="timedelta64[D]",
      ).astype("timedelta64[s]")
  )
  ```
  All remaining assertions in the test are preserved; production timedelta encoding was not weakened or altered to satisfy the bad fixture.

### 2.2 `EDA-058` (P1) — NumPy Temporal Scalar Branch Ordering in Object Columns
- **Location**: `src/dataset_identity.py::_encode_scalar_bytes()`
- **Root Cause**: `np.timedelta64` subclasses `np.signedinteger -> np.integer` in NumPy. Because the `val_type is int or isinstance(val, np.integer)` branch ran before temporal checks, an object column containing `np.timedelta64(1, "D")` entered the integer branch and raised `TypeError: int() argument must be a string, a bytes-like object or a real number, not 'datetime.timedelta'`.
- **Fix**: Reordered `_encode_scalar_bytes()` so `pd.Timestamp`, `np.datetime64`, `pd.Timedelta`, and `np.timedelta64` checks run **before** `val_type is int or isinstance(val, np.integer)` (immediately after `None`/`NA`/`NaT` and `bool`/`np.bool_`).
- **Regression Coverage**: Added `tests/test_dataset_identity.py::test_eda_058_numpy_temporal_scalars_in_object_columns` covering `np.timedelta64(1, "D")`, `np.timedelta64(2, "D")`, `np.timedelta64(24, "h")`, `np.timedelta64("NaT")`, `np.datetime64` values & `NaT` in object columns, and unsupported object cells raising `ValidationError`.

### 2.3 `EDA-058` / `EDA-053` — Complete MultiIndex Level Definitions, Codes & `sortorder`
- **Location**: `src/dataset_identity.py` (`_validate_supported_index`, `_clone_index_owned`, `_encode_index_bytes`)
- **Root Cause**: Prior schema-v2 MultiIndex serialization hashed level names, level dtypes, and visible tuple entries (`idx.tolist()`), but omitted full `idx.levels` definitions (including unused level values), `idx.codes`, and `idx.sortorder`. Two MultiIndexes with identical visible tuple `(1, "a")` but different unused levels (`[[1, 2], ["a", "b"]]` vs `[[1, 3], ["a", "c"]]`, `codes=[[0], [0]]`) produced colliding fingerprints.
- **Fix**:
  - Updated `_encode_index_bytes()` for `pd.MultiIndex` (applied uniformly to both `df.index` and `df.columns`) to encode `prefix + b"_LEVELS"`, `prefix + b"_SORTORDER"`, and for each level: `NAME`, `DTYPE`, complete `LEVEL_DEF` via recursive `_encode_index_bytes(idx.levels[lvl_i], prefix + b"_LVL")`, and `CODES` (`np.asarray(idx.codes[lvl_i], dtype=np.int64)`), alongside visible `TUPLE` entries.
  - Added recursive `_validate_supported_index()` invoked in `validate_dataframe_fingerprint_types()` so unsupported dtypes in any MultiIndex level (even unused levels) are rejected consistently with `ValidationError`.
  - Updated `_clone_index_owned()` for `pd.MultiIndex` to preserve `sortorder=idx.sortorder` alongside owned cloned levels, codes, and names.
- **Regression Coverage**: Added `tests/test_dataset_identity.py::test_eda_058_multiindex_full_level_definitions_and_codes_for_rows_and_columns` covering the exact audit reproduction, reordered level definitions/codes with identical visible tuples, column MultiIndexes, Copy-on-Write ownership-safe cloning, and unsupported dtypes/objects in unused levels.

### 2.4 Fingerprint Schema Version 3 & Supported Engine-Version Policy
- **Fingerprint Schema Bump**: Incremented `FINGERPRINT_SCHEMA_VERSION = 3` and canonical magic prefix `b"ZEROAPI_DF_FP_V3;"` in `src/dataset_identity.py`.
- **Recipe Contract**: Kept `RECIPE_SCHEMA_VERSION = 2` and `OPERATION_SCHEMA_VERSION = 2` unchanged in `src/transformation_recipe.py`. Updated `ENGINE_VERSION = "0.3.3-dev"` and `SUPPORTED_ENGINE_VERSIONS = frozenset({"0.3.3-dev"})`. Prior fingerprint schema versions (`1` and `2`) and prior development engine versions (`0.3.0-dev`, `0.3.1-dev`, `0.3.2-dev`) are explicitly rejected with actionable migration guidance.
- **Bundled Example Recipe**: Regenerated `examples/example_cleaning_recipe.json` for `engine_version = "0.3.3-dev"` and `fingerprint_schema_version = 3` with exact schema-v3 SHA-256 hashes:
  - Source / Step 1 input: `ee155f65559fb9facc758af7e19cb6197912d0b827d44ad569c2e117615afbec`
  - Step 1 output / Step 2 input: `3788ce44d479e29b223907b40d5900a51a3f20070edb25213bb7962b576e10d6`
  - Step 2 output / Expected final: `e9dceb9821bdcc35af533e50f44b5e41eecf722f4129db1936ac46e45fd3ece6`
  - Note: These digests were verified statically via pure-Python reproduction of the schema-v2 -> schema-v3 byte stream (proving bit-exact reproduction of all three independently audited v2 digests before switching `ZEROAPI_DF_FP_V2;` -> `ZEROAPI_DF_FP_V3;`). Executed pandas replay via `pytest` remains pending independent local verification because `pandas` and `pytest` are not installed in this container.

---

## 3. Scope Freeze & Preserved Baseline Integrity

- **Accepted M01 Core (`v0.2.5`)**: All 8 production modules (`src/stats_core.py`, `src/data_loader.py`, `src/validation.py`, `src/transformers.py`, `src/health_report.py`, `src/visual_studio.py`, `src/ml_sandbox.py`, `src/utils.py`) remain **byte-for-byte identical** to `v0.2.5`.
- **Privacy & Security**: Loopback binding (`127.0.0.1`), telemetry disabled (`gatherUsageStats = false`), zero external AI/LLM/network dependencies, and zero `eval`/`exec`/`pickle` usage remain enforced and verified by `tests/test_zero_api_compliance.py`.
- **Test Count**: All 108 existing tests are preserved plus 2 focused EDA-M02-R3 tests (**110 total `def test_*` functions**).
- **Defect Register**: Updated `docs/DEFECT-REGISTER.md` to exact `EDA-001`..`EDA-060` (60 unique IDs) and verified programmatically in `tests/test_zero_api_compliance.py`.

---

## 4. Verification Transparency

- **Executed in Build Container (`Python 3.11.2`, stdlib only)**:
  - `python3 -m py_compile app.py src/*.py tests/*.py` (all 23 `.py` files)
  - `python3 tests/test_zero_api_compliance.py` (7/7 stdlib checks)
  - Cross-module Python AST import/scope/undefined-name audit across all 23 `.py` files and 110 `def test_*` functions
  - Static RFC-8259 JSON, Unicode surrogate, and schema-v3 SHA-256 chain validation of `examples/example_cleaning_recipe.json`
  - Byte-identity SHA-256 verification of all 8 accepted M01 `src/*.py` modules against `v0.2.5`
  - Deterministic `ZeroAPI-AutoEDA-EDA-M02-R3.zip` build, cross-TZ reproducibility, ZIP CRC (`testzip() is None`), and disk parity verification
- **Pending Independent Local Execution** (scientific packages are not installed in this container):
  - `pytest -v` (103 scientific tests across 8 modules, including executed pandas replay of `examples/example_cleaning_recipe.json`)
  - Live `streamlit run app.py` browser and network-isolated runtime verification
