# ZeroAPI AutoEDA Studio — The Data Observatory

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/editorial/hero-still.png">
  <img src="docs/editorial/hero.gif" width="100%" alt="Conceptual data audit: six fictional rows with one missing value and one duplicate, followed by a five-row table, recipe provenance, and development versus holdout partitions.">
</picture>

**Inspect. Transform. Evaluate.**

[Hosted demo](https://zeroapi-autoeda.onrender.com/) · [Studio guide](docs/STUDIO-GUIDE.md) · [Install locally](#installation-hash-pinned-recommended) · [Workspaces](#what-it-does) · [Verification](#verification) · [Architecture](docs/EDA-M05-ARCHITECTURE.md) · [Static illustration](docs/editorial/hero-still.png)

*Original conceptual illustration using fictional data, not an application recording, real dataset or benchmark. See [asset provenance](docs/editorial/PROVENANCE.md).*

**Exploratory data analysis, data-health auditing, reproducible cleaning, dataset comparison and leakage-safe baseline modelling. No external analytical APIs or language models. Local workstation mode uses loopback; hosted demo mode uses synthetic data.**

**AutoEDA Studio 2.0 RC1 — Amethyst Edition** · Application engine `1.0.0-rc.1` · Transformation engine `0.3.4-dev`.

The Studio presentation is now merged into `main`. The underlying release remains a candidate; no final release or independent acceptance is claimed.

![Existing Studio 2.0 data health screenshot in Obsidian Dark](docs/studio-screenshots/01_data_health_dark_1920.png)

*Existing Studio release screenshot; not a newly captured or verified hosted session.*

| Local workstation | Hosted demo |
|---|---|
| CSV, XLSX and recipe JSON uploads enabled | Synthetic datasets only; data and recipe uploads disabled |
| Python process bound to loopback by local launchers | Computation runs on the remote hosting server, not the visitor's device |
| Default modelling budget 2048 MiB | Default modelling budget 512 MiB if not overridden |

See the [runtime and deployment guide](docs/STUDIO-GUIDE.md). The hosted URL is configured in GitHub; deployment parity and availability are not independently certified.

| Visual Studio | Evaluation Laboratory |
|---|---|
| ![Existing heatmap workspace screenshot](docs/studio-screenshots/04_visual_studio_heatmap_dark.png) | ![Existing regression evaluation screenshot](docs/studio-screenshots/06_eval_lab_regression_dark.png) |

[Light theme](docs/studio-screenshots/07_eval_lab_light_1920.png) · [Mobile layout](docs/studio-screenshots/10_mobile_390x844.png)

## From a dataset to a reproducible investigation

Rather than treating cleaning as a black box, ZeroAPI AutoEDA separates diagnosis, transformations and evaluation. Inspect missingness and duplicate groups, apply explicit cleaning operations, retain the provenance of the resulting dataset, then evaluate baseline models using controlled partitions.

```mermaid
flowchart LR
    A[CSV or XLSX] --> B[Health audit]
    B --> C[Transformation history]
    C --> D[Comparison and recipe replay]
    C --> E[Duplicate-aware evaluation plan]
    E --> F[Development cross-validation]
    E --> G[Reserved holdout]
```

| Inspect | Reproduce | Evaluate |
|---|---|---|
| Profile missingness, duplicates and distributions | Explicit operations, undo/redo and fingerprint-verified recipe replay | Baseline models, duplicate-aware splits, cross-validation and recorded holdout consultations |

## Recorded engineering evidence

The [EDA-M05 verification report](docs/EDA-M05-TEST-RESULTS.md) records 316 passing tests, one intentional skip, seven compliance checks and 244 bit-identical scientific reference checks on Windows. These are historical developer results, not tests rerun for the editorial revision. The [Studio 2.0 release report](docs/STUDIO-2.0-RELEASE-REPORT.md) additionally records 322 passed, one skipped, seven compliance checks and 244 exact scientific reference checks on Windows. These are recorded results, not fresh tests of the merge or editorial revision. A [hosted workflow at the original public baseline](https://github.com/AshwinVibhuti-1509/ZeroAPI-AutoEDA/actions/runs/50862770274) failed; its jobs list was empty when inspected. The cause is not established. See [workflow history](https://github.com/AshwinVibhuti-1509/ZeroAPI-AutoEDA/actions) for current results. No hosted PASS is claimed.


---

## What it does

| Workspace | Purpose |
|---|---|
| Data Health Report | Missingness, duplicates, infinities, IQR / z-score outliers, skew, cardinality; protected-column-aware recommended fixes |
| Transformation History | Allowlisted, deterministic cleaning operations with SHA-256 provenance, bounded undo/redo and strict JSON recipe v2 export / verified replay |
| Dataset Comparison & Reports | Original-versus-current comparison and quality-intelligence reports (JSON / Markdown) |
| Interactive Visual Studio | Plotly histograms, box plots, scatter and correlation views with exact interval labelling |
| Baseline ML Sandbox | Leakage-safe single-split scikit-learn baselines with duplicate-aware partitioning |
| Model Evaluation Laboratory | Duplicate-aware cross-validation, fair dummy baselines, a reserved holdout with consultation accounting, and experiment reports |

Computation runs in the Python process using Streamlit, pandas, NumPy, SciPy, Plotly and scikit-learn. Local mode supports CSV and XLSX uploads (up to 200 MB) and synthetic samples; hosted demo mode supports synthetic samples only.

## Requirements

* Python 3.10 or newer (verified: CPython 3.12.10 on Windows 11).
* No administrator rights. Network access is needed only once, to install dependencies.

## Installation (hash-pinned, recommended)

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements\runtime.lock.txt
# add the test runner for verification:
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements\dev.lock.txt
```

```sh
# macOS / Linux (lock not yet verified on these platforms; see Limitations)
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements/dev.lock.txt
```

`requirements/runtime.lock.txt` and `dev.lock.txt` pin every package, including transitive ones,
with SHA-256 hashes. They were generated by pip-compile from `requirements/*.in`.
`requirements.txt` keeps the plain version ranges for environments that cannot use the locks.

## Running

```powershell
.\run_app.ps1          # Windows
```

```sh
./run_app.sh           # macOS / Linux
```

The launchers check the virtual environment and dependencies, then start
`streamlit run app.py` on `http://127.0.0.1:8501` with usage statistics disabled
(`.streamlit/config.toml`). Extra Streamlit options are passed through, e.g.
`.\run_app.ps1 --server.port 8600`.

### Memory budget

Before any model is trained, the application projects the peak memory of encoding and fitting.
The projection uses row count, encoded width, data types, whether the encoding will be dense or
sparse, and estimator overhead. A job whose projection exceeds the budget is refused with an
explanation. Rows and predictors are never dropped silently. The local default budget is **2048 MiB** (hosted default: 512 MiB unless configured otherwise)
(safety margin 1.25). To change it:

```powershell
$env:ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB = '4096'; .\run_app.ps1
```

The projection is a conservative estimate of the dominant array allocations, not an exact
measurement of process memory.

### CSV exports

CSV downloads are **spreadsheet-safe by default**. Text cells and headers that a spreadsheet could
interpret as formulas (leading `=`, `+`, `-`, `@`, their full-width forms, or leading control
characters) are prefixed with an apostrophe. Plain numbers are untouched. An unprotected raw
export is available behind an explicit warning; open it only in tools that do not evaluate
formulas.

## Verification

```powershell
.\verify.ps1                       # Windows
```

```sh
./verify.sh                        # macOS / Linux
```

`tools/verify.py` runs these steps offline and writes per-step logs and `summary.json` to
`verification-output/<timestamp>/`:

* in-memory compilation of all sources;
* `pip check` and installed versions versus the lock;
* the full pytest suite with JUnit XML, plus the compliance tests on their own;
* the scientific smoke test, which reproduces the accepted three-dataset workflow and compares 244
  recorded fingerprints and metrics;
* the canonical content-tree hash.

Options: `--skip-tests`, `--strict-lock`, `--archive ZIP --expect-tree SHA256`.

Other tools: `tools/benchmark.py` (bounded synthetic benchmark), `tools/offline_check.py`
(process-scoped network guard for the test suite or the server), `tools/build_release_archive.py`
(deterministic release ZIP from a commit).

## Integrity: canonical content-tree hash

The content-tree SHA-256 identifies a source tree independently of ZIP metadata, timestamps or
operating system:

```sh
python tools/content_tree.py                         # current directory
python tools/content_tree.py --git-tracked           # exactly `git ls-files` (ignores local files)
python tools/content_tree.py ZeroAPI-AutoEDA-1.0.0-RC1.zip --expect <sha256>
```

* **Order**: files are sorted by the UTF-8 bytes of their POSIX relative path. The order is
  case-sensitive (`B.txt` before `a.txt`) and character-wise (`a-b` < `a.b` < `a/b`), never
  `pathlib` order.
* **Digest**: one SHA-256 over `relative_path + NUL + raw bytes + NUL` for each file.
* **Excluded**: `.git`, `.venv`, `venv`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`,
  `.ipynb_checkpoints` and `*.egg-info` at any depth; top-level `build`, `dist`; `*.pyc`, `*.pyo`,
  `.DS_Store`, `Thumbs.db`, `.coverage`. Symbolic links and unsafe archive paths are rejected.
* **Line endings**: bytes are hashed as stored. `.gitattributes` (`* -text`) stops Git from
  converting line endings, so every checkout reproduces the hash.
* **Archives**: members are hashed without extraction, and a single top-level folder (for
  example `zeroapi_autoeda/`) is stripped, so an archive and its extracted folder give the same
  digest.

The README one-liner used before EDA-M05 sorted `pathlib` paths and is superseded (EDA-082).

## Privacy and zero-API compliance

* There are no external API clients, no LLM SDKs and no HTTP calls in the application. AST checks
  in `tests/test_zero_api_compliance.py` enforce this, and there is no `eval`, `exec` or `pickle`.
* Usage statistics are disabled. Local launchers bind to `127.0.0.1`; hosted mode uses a separate server configuration and disables uploads.
* The test suite and a live server session were run under a process-scoped network guard. No
  outbound attempt was recorded (see the EDA-M05 test results). Offline operation is verified for
  the guarded Python process, not certified for every environment.

## Repository structure

```text
app.py                     Streamlit application (six workspaces)
src/                       computational modules (statistics, identity, transformations,
                           comparison, evaluation, resource budget, CSV export, UI state)
tests/                     pytest suite (unit, regression, AppTest, compliance, scientific smoke)
tools/                     content_tree.py, verify.py, scientific_smoke.py, benchmark.py, build_release_archive.py,
                           offline_check.py, reference/ (recorded EDA-CC-01 values)
requirements/              *.in sources, hash-pinned *.lock.txt, verified constraints
examples/                  synthetic recipe and quality report examples (no personal data)
docs/                      architecture, reports, defect register, acceptance evidence
.github/workflows/ci.yml   CI definition (hosted acceptance not established)
run_app.ps1 / run_app.sh   launchers
verify.ps1 / verify.sh     verification wrappers
```

## Documentation

* `docs/EDA-M05-REPORT.md`: release-candidate report and decision.
* `docs/EDA-M05-ARCHITECTURE.md`, `docs/EDA-M05-DEFECT-RESOLUTION.md`.
* `docs/EDA-M05-ACCEPTANCE-MATRIX.md`, `docs/EDA-M05-TEST-RESULTS.md`.
* `docs/RELEASE-ACCEPTANCE-CHECKLIST.md`.
* `docs/EDA-M05-BENCHMARKS.md`, `docs/EDA-M05-REPRODUCIBILITY.md`.
* `docs/DEFECT-REGISTER.md`: cumulative register, `EDA-001` to `EDA-082`.
* `CHANGELOG.md`; earlier milestone architecture and reports in `docs/EDA-M0*`.

## Milestones

| Milestone | Version | Status |
|---|---|---|
| EDA-M01 (statistical correctness, leakage-safe pipelines) | `0.2.5` | Accepted (EDA-AUD-006) |
| EDA-M02 (dataset identity, reproducible transformations, recipes) | `0.3.4-dev` | Accepted (EDA-AUD-011) |
| EDA-M03 (dataset comparison, quality intelligence) | `0.4.2-dev` | Accepted (EDA-AUD-014) |
| EDA-M04 (model evaluation laboratory) | `0.5.2-dev` | Accepted baseline, tag `eda-m04-r2-accepted` |
| EDA-M05 (release engineering) | `1.0.0-rc.1` | Implemented, pending independent release acceptance |

## Limitations

* Verified on Windows 11 with CPython 3.12.10 only. The locks contain hashes for all published
  wheels of each pinned version, but Linux and macOS installs and tests have **not** been run. The
  historical release record predates hosted workflow attempts; hosted acceptance is not established.
* The memory budget bounds the dominant allocations it models. It is not a guarantee of total
  process memory (interpreter, Streamlit, browser and plotting are outside it).
* Benchmarks are synthetic, from one machine (`docs/EDA-M05-BENCHMARKS.md`).
* No software licence has been assigned. The owner has not authorised one, so no rights are
  granted beyond what the owner states.
