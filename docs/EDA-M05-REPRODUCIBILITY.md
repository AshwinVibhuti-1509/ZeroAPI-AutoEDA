# EDA-M05 Reproducibility — Dependency Locks, Clean Environment, Archives

## 1. Lock generation (EDA-027)

| Item | Value |
|---|---|
| Sources | `requirements/runtime.in` (same ranges as `pyproject.toml`), `requirements/dev.in` (`-c runtime.lock.txt`, `-r runtime.in`, `pytest`) |
| Constraints | `requirements/verified-constraints.txt`: `pip freeze` of the environment in which the suite was verified, so the locks reproduce the tested versions rather than whatever was newest on the day |
| Resolver | pip-tools **7.7.0** (`pip-compile`, backtracking resolver) with pip 26.3.1, in a throwaway virtual environment outside the source tree |
| Command | `pip-compile --generate-hashes --allow-unsafe --strip-extras --no-emit-index-url --no-emit-trusted-host -c verified-constraints.txt --output-file runtime.lock.txt runtime.in` (same for `dev`) |
| Output | `runtime.lock.txt`: 44 packages, 1073 `sha256` hashes. `dev.lock.txt`: 49 packages (adds colorama, iniconfig, pluggy, pygments, pytest), 1083 hashes |
| Hashes | taken by pip-compile from the package index for **every** distribution file of each pinned version (all wheels and the sdist), not only the Windows wheel |
| Resolver platform | Windows 11 x64, CPython 3.12.10. Environment markers were evaluated for this platform (for example `colorama` enters only through pytest on Windows) |

To regenerate (needs network access):

```powershell
py -3.12 -m venv ..\locktool-venv
..\locktool-venv\Scripts\python.exe -m pip install pip-tools==7.7.0
cd requirements
..\..\locktool-venv\Scripts\pip-compile.exe --generate-hashes --allow-unsafe --strip-extras --no-emit-index-url --no-emit-trusted-host -c verified-constraints.txt --output-file runtime.lock.txt runtime.in
..\..\locktool-venv\Scripts\pip-compile.exe --generate-hashes --allow-unsafe --strip-extras --no-emit-index-url --no-emit-trusted-host -c verified-constraints.txt --output-file dev.lock.txt dev.in
```

## 2. Clean-environment verification (executed 2026-12-19)

| Step | Result |
|---|---|
| Fresh `python -m venv` (CPython 3.12.10, bundled pip 25.0.1) outside the source tree | created |
| `pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements/dev.lock.txt` | exit 0; 49 packages installed, every one hash-verified |
| `pip check` | `No broken requirements found.` |
| `pip freeze` versus `verified-constraints.txt` | identical (49 packages; pip itself excluded) |
| Full pytest suite run with the clean interpreter (at commit `4424325`) | **302 passed, 1 skipped, 0 failed, 0 warnings** (75.4 s) |

Logs: review evidence archive, folder `clean-env/` (`clean-install.log`, `clean-pip-check.log`,
`clean-freeze.txt`, `pip-compile-*.log`, `pytest-full.txt`, `pytest-junit.xml`). The final gate repeats
the suite at the release commit (see `docs/EDA-M05-TEST-RESULTS.md`).

### Platforms

| Platform | Lock install | Tests |
|---|---|---|
| Windows 11 x64, CPython 3.12.10 | **verified** | **verified** |
| Linux (manylinux) x64, CPython 3.12 | **not executed** | **not executed** |
| macOS | **not executed** | **not executed** |

Linux and macOS are expected to work, because the locks carry hashes for those platforms' wheels
and no Linux-only dependency is known. This expectation is **not** a compatibility claim. The
`ubuntu-latest` job in `.github/workflows/ci.yml` would be the first real check, and it has not been
run.

## 3. Deterministic archives

`ZeroAPI-AutoEDA-1.0.0-RC1.zip` is built by `python tools/build_release_archive.py OUT.zip --commit <sha>`
from the bytes Git stores at the release commit (never the working tree), with the same layout as
earlier accepted archives:

* single root folder `zeroapi_autoeda/`;
* members sorted by UTF-8 path bytes; no directory entries;
* fixed timestamp 2026-01-01 00:00:00, `ZIP_DEFLATED` level 9;
* `create_system = 3` (Unix); permissions `0644`, or `0755` for `verify.sh` and `run_app.sh`.

Rebuilding from the same commit gives a byte-identical archive. The canonical content-tree hash
(`tools/content_tree.py`) is independent of all ZIP metadata. Recorded values: `SHA256SUMS.txt` and
`docs/EDA-M05-REPORT.md`.

## 4. Scientific reproducibility

`tools/scientific_smoke.py` reproduces the accepted three-dataset workflow from EDA-CC-01 (seed 42,
5 folds, duplicate-aware plans, 4 models per dataset, one reserved-holdout evaluation each).
**244 of 244** recorded values matched bit-for-bit on the verification machine. They cover the
dataset fingerprints, plan fingerprints `f10534e4baf2…` (Metro) and `a13ee9273a26…` (SaaS),
partition sizes, and every fold-mean, fold-std, pooled and holdout metric (for example the Metro
Linear Regression fold-mean MAE of 46784.49363403606 and the Clinical Logistic Regression fold-mean
macro-F1 of 0.9180680877551965).
