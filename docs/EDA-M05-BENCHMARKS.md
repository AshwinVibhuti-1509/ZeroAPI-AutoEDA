# EDA-M05 Benchmarks (bounded, synthetic, single machine)

Measured on 2026-12-19 with `tools/benchmark.py`. Raw output: review evidence `benchmark/`
(`benchmark.txt` / `.json`, full run; `benchmark_isolated.txt` / `.json`, fold-scope run).

**Machine**: Windows 11 (10.0.26300), Intel Core Ultra 9 288V (8 logical CPUs), 32 GB RAM,
CPython 3.12.10, NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.10.0. Default memory budget (2048 MiB)
except where stated.

**Data**: deterministic synthetic CSV (seed 20261219). It has an id column, 6 numeric columns
(normal, scaled, log-normal, integer-valued; 3 % missing in two of them), 4 categorical columns
(cardinality 5, 30 with 3 % missing, 200 and 2), a regression target and a 3-class target. 10
predictors in total.

**Method**: each size runs in a fresh Python subprocess. After an untimed warm-up, each stage runs 3
times with tracemalloc **off** (median reported), then once with tracemalloc **on** to record the
traced peak. Peak RSS is the subprocess's peak working set. These are real measurements, not
estimates. They are specific to this machine and are not performance guarantees.

## 1. Stage timings (median of 3, seconds) and traced peaks (MiB)

| Stage | 1,000 rows | 10,000 rows | 50,000 rows |
|---|---|---|---|
| CSV parse (`load_uploaded_file`) | 0.005 s / 0.4 | 0.028 s / 3.3 | 0.114 s / 16.4 |
| Dataset fingerprint (SHA-256 schema 3) | 0.028 s / 0.2 | 0.278 s / 1.6 | 1.280 s / 8.1 |
| Data health report | 0.056 s / 1.1 | 0.307 s / 11.6 | 1.517 s / 58.5 |
| Sandbox: Linear Regression | 0.206 s / 1.2 | 0.967 s / 11.4 | 3.991 s / 57.4 |
| Sandbox: Random Forest Classifier (80 trees, depth 8) | 0.611 s / 1.4 | 1.595 s / 11.4 | 6.250 s / 57.6 |
| Lab CV, 5 folds (Dummy, Linear, Random Forest Regressor) | 3.43 s / 1.4 | 31.67 s / 15.6 | 218.80 s / 78.3 |
| Reserved holdout (Random Forest Regressor) | 0.843 s / 1.4 | 9.030 s / 15.5 | 38.84 s / 78.2 |
| Budget rejection test (16 MiB) | accepted¹ | accepted¹ | **rejected** before fitting (1.57 s) |
| **Peak RSS of the subprocess** | **205.7 MiB** | **243.2 MiB** | **444.4 MiB** |

¹ At 1k and 10k rows the projection (4.9 and 13.0 MiB) is below the 16 MiB minimum budget, so the
job is correctly allowed.

Observations: parsing, fingerprinting and auditing scale roughly linearly. Random-forest
**regression** dominates laboratory time (5 folds × 80 trees, `n_jobs=1` for reproducible
evaluation). At 50,000 rows a full 3-model CV takes about 3.6 minutes on this machine.

## 2. Memory-budget validation (EDA-026)

The projection covers exactly **one fit/predict: encoding the training and evaluation partitions,
fitting, and the estimator's own structures**. The fair test of the bound is therefore that scope,
traced in isolation on the largest CV fold:

| Rows (fold train / eval) | Model | Traced peak | Projected | Projected ÷ traced |
|---|---|---|---|---|
| 1,000 (800 / 200) | Linear Regression | 0.35 MiB | 1.04 MiB | 2.97 |
| 1,000 | Random Forest Regressor | 0.36 MiB | 3.79 MiB | 10.45 |
| 10,000 (8,000 / 2,000) | Linear Regression | 2.80 MiB | 10.41 MiB | 3.72 |
| 10,000 | Random Forest Regressor | 2.80 MiB | 10.41 MiB | 3.72 |
| 50,000 (40,000 / 10,000) | Linear Regression | 13.59 MiB | 52.03 MiB | 3.83 |
| 50,000 | Random Forest Regressor | 13.59 MiB | 52.03 MiB | 3.83 |

**The projection exceeded the traced allocation in every case (ratio 2.97–10.45).**

Whole-stage ratios are **not** a test of the bound, and two of them are below 1:

| Stage | Traced peak (50k) | Projection | Ratio |
|---|---|---|---|
| Sandbox Linear / Random Forest | 57.4 / 57.6 MiB | 65.0 MiB | 1.13 |
| Lab CV (whole experiment) | 78.3 MiB | 52.0 MiB | **0.66** (also 0.67 at 10k) |

Whole stages also allocate memory the projection does not model:
- input validation and dataset slicing;
- re-validation and fingerprinting of the evaluation plan (the fingerprint alone traces 8 MiB at 50k);
- the preflight's own category counting (5.7 MiB at 50k, `preflight_width_projection`);
- out-of-fold predictions and records.

The 16 MiB rejection run shows the size of this overhead: at 50k it still traced 57.6 MiB although
nothing was fitted.

**Consequence (documented limitation)**: the budget bounds the modelling allocations, not the
process. At 50k rows, orchestration added about 65 MiB of traced memory beyond the modelled fold
scope, and process RSS was 444 MiB, mostly interpreter and libraries. Users on memory-constrained
machines should leave headroom above the configured budget. Extending the projection to
orchestration overhead is a possible future refinement and was not done in EDA-M05.

**tracemalloc limitation**: tracemalloc sees allocations made through Python's and NumPy's
allocators, not native allocations inside compiled estimators. The identical Linear and Random
Forest traced peaks show that the forest's tree arrays are not traced. The projection includes a
conservative tree-memory model, which these traced figures cannot validate. RSS is the only
measurement that covers it.

## 3. Reproduce

```powershell
.\.venv\Scripts\python.exe tools\benchmark.py --sizes 1000 10000 50000 --repeats 3 --json bench.json
.\.venv\Scripts\python.exe tools\benchmark.py --sizes 1000 10000 50000 --repeats 1 --stages preflight_width_projection isolated_fold_linear_regression isolated_fold_random_forest
```

The full run took about 23 minutes on the machine above (50k: 18.9 minutes, mostly the traced Random Forest runs).
