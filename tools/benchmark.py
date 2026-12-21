#!/usr/bin/env python3
"""
EDA-M05 bounded performance and memory benchmark (synthetic data only; no network).

Each dataset size runs in a fresh Python subprocess so that peak resident memory is attributable
to that size. Within a subprocess every stage is timed `--repeats` times (median reported) with
tracemalloc OFF, then run once more with tracemalloc ON to record the traced Python/NumPy peak.
Modelling stages also record the EDA-026 preflight projection, so the measured traced peak can be
compared with the conservative projection (projection / traced peak should stay >= 1).

Stages: csv_parse, dataset_fingerprint, health_report, sandbox_linear_regression,
sandbox_random_forest_classifier, cv_regression (Dummy Mean, Linear Regression, Random Forest;
5 folds), holdout_random_forest, budget_rejection (16 MiB minimum budget: rejects before fitting whenever the
projection exceeds it; small inputs whose projection fits are reported as accepted),
preflight_width_projection (allocation cost of the preflight itself), and
isolated_fold_linear_regression / isolated_fold_random_forest: one largest-fold encode + fit + predict
traced in isolation, i.e. exactly the scope the EDA-026 projection models. Whole-stage traced peaks
(sandbox, cv_regression) also include input validation, dataset slicing, plan re-validation and
record building, which the projection does not model, so their ratios are not a test of the bound.

Usage:  python tools/benchmark.py [--sizes 1000 10000 50000] [--repeats 3] [--json OUT]
Limitations: tracemalloc only sees allocations routed through Python/NumPy allocators (not every
native allocation inside compiled estimators); peak RSS includes interpreter and library imports.
Numbers are specific to the machine they were measured on.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc

REPO_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024


def peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize)
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def synthetic_csv(n: int, seed: int = 20261219) -> bytes:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    df = pd.DataFrame({
        "record_id": np.arange(1, n + 1),
        "num_a": x[:, 0], "num_b": x[:, 1] * 10 + 50, "num_c": np.exp(x[:, 2]),
        "num_d": rng.integers(0, 100, n).astype(float), "num_e": x[:, 4], "num_f": x[:, 5] * 3,
        "cat_low": rng.choice(list("ABCDE"), n),
        "cat_mid": rng.choice([f"m{i:02d}" for i in range(30)], n),
        "cat_high": rng.choice([f"h{i:03d}" for i in range(200)], n),
        "flag": rng.choice(["yes", "no"], n),
    })
    for col in ("num_b", "num_d", "cat_mid"):
        df.loc[rng.random(n) < 0.03, col] = np.nan
    signal = 3 * x[:, 0] - 2 * x[:, 1] + (df["cat_low"] == "A").to_numpy() * 4 + rng.normal(scale=1.0, size=n)
    df["target_value"] = signal * 1000 + 50000
    df["target_class"] = pd.cut(signal, [-np.inf, -1.5, 1.5, np.inf], labels=["low", "mid", "high"]).astype(str)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def run_size(n: int, repeats: int, only: list[str] | None = None) -> dict:
    sys.path.insert(0, str(REPO_ROOT))
    import src.model_evaluation as me
    from src.data_loader import load_uploaded_file
    from src.dataset_identity import compute_dataframe_fingerprint
    from src.evaluation_plan import EvaluationPlanConfig, build_evaluation_plan
    from src.experiment_tracker import ExperimentLedger, ModelSpec
    from src.health_report import compute_health_report
    from src.ml_sandbox import train_baseline_model
    from src.resource_budget import ResourceBudget
    from src.stats_core import StatisticalValidationError

    raw = synthetic_csv(n)
    feats = ["num_a", "num_b", "num_c", "num_d", "num_e", "num_f", "cat_low", "cat_mid", "cat_high", "flag"]

    def parse():
        f = io.BytesIO(raw)
        f.name = "benchmark.csv"
        return load_uploaded_file(f)

    df = parse()
    reg_specs = tuple(ModelSpec(model_name=m, task_type="regression", random_state=42) for m in
                      ("Dummy Regressor (Mean)", "Linear Regression", "Random Forest Regressor"))
    plan = build_evaluation_plan(df, EvaluationPlanConfig(
        target_col="target_value", feature_cols=tuple(feats), task_type="regression", n_splits=5, random_state=42))

    def cv():
        return me.run_cross_validation_experiment(df, plan, reg_specs, designated_baseline="Dummy Regressor (Mean)",
                                                  dataset_name="benchmark", ledger=ExperimentLedger())

    def cv_projection():
        X = df.iloc[list(plan.cohort_original_positions)][feats]
        est = me.preflight_resource_budget(
            X, plan, reg_specs, n_train=max(f.train_size for f in plan.folds),
            n_eval=max(f.val_size for f in plan.folds), context="benchmark")
        return max(e.projected_peak_bytes for e in est)

    def rejection():
        try:
            train_baseline_model(df, "target_class", feats, "Random Forest Classifier", task_type="classification",
                                 resource_budget=ResourceBudget.from_mib(16))
        except StatisticalValidationError as exc:
            return "rejected" if "Resource budget exceeded" in str(exc) else f"other: {exc}"
        return "accepted: projection within the 16 MiB minimum budget"

    from src.resource_budget import estimate_fit_allocation, project_encoded_width

    X_cohort = df.iloc[list(plan.cohort_original_positions)][feats]
    y_cohort = df.iloc[list(plan.cohort_original_positions)]["target_value"]
    big = max(plan.folds, key=lambda f: f.train_size)
    X_tr, y_tr = X_cohort.iloc[list(big.train_positions)], y_cohort.iloc[list(big.train_positions)]
    X_va = X_cohort.iloc[list(big.val_positions)]

    def isolated(spec):
        """Exactly the work the EDA-026 projection models: one fold's encode + fit + predict."""
        def fn():
            return me._fit_and_predict_single_split(X_tr, y_tr, X_va, spec)
        def projected():
            return estimate_fit_allocation(
                spec.model_name, len(X_tr), len(X_va), project_encoded_width(X_cohort, int(spec.max_categories)),
                n_estimators=spec.n_estimators, max_depth=spec.max_depth, n_classes=1, n_jobs=1,
                context="benchmark").projected_peak_bytes
        return fn, projected

    stages = {
        "csv_parse": (parse, None),
        "dataset_fingerprint": (lambda: compute_dataframe_fingerprint(df), None),
        "health_report": (lambda: compute_health_report(df), None),
        "sandbox_linear_regression": (lambda: train_baseline_model(
            df, "target_value", feats, "Linear Regression", task_type="regression"), "sandbox"),
        "sandbox_random_forest_classifier": (lambda: train_baseline_model(
            df, "target_class", feats, "Random Forest Classifier", task_type="classification"), "sandbox"),
        "cv_regression": (cv, "cv"),
        "holdout_random_forest": (lambda: me.run_final_holdout_evaluation(
            df, plan, reg_specs[-1], prior_holdout_count=0), None),
        "budget_rejection": (rejection, None),
        "preflight_width_projection": (lambda: project_encoded_width(X_cohort, 20), None),
        "isolated_fold_linear_regression": (isolated(reg_specs[1])[0], isolated(reg_specs[1])[1]),
        "isolated_fold_random_forest": (isolated(reg_specs[2])[0], isolated(reg_specs[2])[1]),
    }
    if only:
        stages = {k: v for k, v in stages.items() if k in only}
    # Untimed warm-up so lazy imports (scikit-learn, Plotly figure factories) are not billed to a stage.
    small = df.head(300)
    train_baseline_model(small, "target_value", feats, "Linear Regression", task_type="regression")
    train_baseline_model(small, "target_class", feats, "Random Forest Classifier", task_type="classification")
    out = {"rows": n, "csv_bytes": len(raw), "columns": int(df.shape[1]), "stages": {}}
    for name, (fn, kind) in stages.items():
        times, result = [], None
        for _ in range(repeats):
            t0 = time.perf_counter()
            result = fn()
            times.append(time.perf_counter() - t0)
        tracemalloc.start()
        fn()
        _, traced_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        row = {"median_s": round(statistics.median(times), 4), "min_s": round(min(times), 4),
               "max_s": round(max(times), 4), "repeats": repeats, "traced_peak_mib": round(traced_peak / MIB, 2)}
        projected = None
        if kind == "sandbox":
            projected = result["resource_estimate"]["projected_peak_bytes"]
            row["encoded_width"] = result["resource_estimate"]["width"]["total_width"]
            row["representation"] = result["resource_estimate"]["width"]["representation"]
        elif kind == "cv":
            projected = cv_projection()
            row["status"] = result.status
        elif callable(kind):
            projected = kind()
            row["fold_train_rows"], row["fold_eval_rows"] = len(X_tr), len(X_va)
        if projected is not None:
            row["projected_peak_mib"] = round(projected / MIB, 2)
            row["projection_over_traced"] = round(projected / traced_peak, 2) if traced_peak else None
        if name == "budget_rejection":
            row["outcome"] = result
        if name == "holdout_random_forest":
            row["status"] = result.status
        out["stages"][name] = row
    out["peak_rss_mib"] = round((peak_rss_bytes() or 0) / MIB, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZeroAPI AutoEDA bounded benchmark (synthetic data).")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--stages", nargs="+", help="Run only these stages.")
    ap.add_argument("--child", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(run_size(args.child, args.repeats, args.stages)))
        return 0
    import numpy, pandas, sklearn  # noqa: E401  (versions only)
    results = []
    for n in args.sizes:
        t0 = time.perf_counter()
        cmd = [sys.executable, __file__, "--child", str(n), "--repeats", str(args.repeats)]
        if args.stages:
            cmd += ["--stages", *args.stages]
        proc = subprocess.run(cmd,
                              capture_output=True, text=True, cwd=REPO_ROOT, check=False,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return 1
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        res["subprocess_wall_s"] = round(time.perf_counter() - t0, 2)
        results.append(res)
        print(f"rows={n:>6} peak_rss={res['peak_rss_mib']} MiB wall={res['subprocess_wall_s']} s")
        for stage, row in res["stages"].items():
            extra = ""
            if "projected_peak_mib" in row:
                extra = f" projected={row['projected_peak_mib']} MiB ratio={row['projection_over_traced']}"
            if "outcome" in row:
                extra = f" outcome={row['outcome']}"
            print(f"   {stage:34} median={row['median_s']:>8.4f}s traced_peak={row['traced_peak_mib']:>8.2f} MiB{extra}")
    report = {
        "tool": "tools/benchmark.py", "synthetic": True, "repeats": args.repeats,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "cpu_count": os.cpu_count(),
                        "numpy": numpy.__version__, "pandas": pandas.__version__, "scikit_learn": sklearn.__version__},
        "results": results,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
