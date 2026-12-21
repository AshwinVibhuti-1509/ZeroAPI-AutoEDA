#!/usr/bin/env python3
"""
EDA-M05 scientific workflow smoke test.

Re-runs the accepted three-dataset workflow recorded in EDA-CC-01 (seed 42, 5 folds,
duplicate-aware evaluation plan, four models per dataset, cross-validation, one reserved-holdout
evaluation of the last model) and compares every recorded value with
`tools/reference/cc01_scientific_reference.json`:

* dataset fingerprints and evaluation-plan fingerprints (exact string equality);
* partition sizes, group counts and fold sizes (exact);
* every fold-mean, fold-std and pooled metric of every model, and every holdout metric.

Floating-point values are reported as *exact* when bit-identical and otherwise must agree within
`--rel-tol` (default 1e-9, absolute floor 1e-12). The intent is to show that the release work did
not change statistical behaviour; a tolerance mismatch is a failure.

Usage:  python tools/scientific_smoke.py [--json OUT] [--rel-tol 1e-9]
Exit status: 0 all checks passed, 1 a check failed, 2 the workflow could not run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = REPO_ROOT / "tools" / "reference" / "cc01_scientific_reference.json"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _metric_keys(task: str) -> tuple[str, ...]:
    if task == "regression":
        return ("mae", "rmse", "r2")
    return ("accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall")


def run_case(case: dict[str, Any], seed: int, folds: int) -> dict[str, Any]:
    import src.model_evaluation as me
    from src.data_loader import load_sample_dataset
    from src.dataset_identity import compute_dataframe_fingerprint
    from src.evaluation_plan import EvaluationPlanConfig, build_evaluation_plan
    from src.experiment_tracker import ExperimentLedger, ModelSpec

    name, task, target, id_col = case["dataset"], case["task"], case["target"], case["excluded_id"]
    models = [m["model"] for m in case["models"]]
    baseline = next(m["model"] for m in case["models"] if m["baseline"])
    df = load_sample_dataset(name, seed=seed)
    feats = tuple(c for c in df.columns if c not in (target, id_col))
    plan = build_evaluation_plan(
        df, EvaluationPlanConfig(target_col=target, feature_cols=feats, task_type=task,
                                 n_splits=folds, random_state=seed))
    specs = tuple(ModelSpec(model_name=m, task_type=task, random_state=seed) for m in models)
    ledger = ExperimentLedger()
    t0 = time.perf_counter()
    rec = me.run_cross_validation_experiment(df, plan, specs, designated_baseline=baseline,
                                             dataset_name=name, ledger=ledger)
    t_cv = time.perf_counter() - t0
    holdout_spec = next(s for s in specs if s.model_name == case["holdout"]["model"])
    t0 = time.perf_counter()
    ho = me.run_final_holdout_evaluation(df, plan, holdout_spec, prior_holdout_count=0)
    t_ho = time.perf_counter() - t0
    ledger.attach_holdout_evaluation(rec.experiment_id, ho)

    keys = _metric_keys(task)
    results = rec.get_model_results_copy()
    model_rows = []
    for m in results:
        row: dict[str, Any] = {"model": m["model_name"], "baseline": m["is_baseline"]}
        for k in keys:
            agg = m["fold_aggregates"][k]
            row[f"{k}_fold_mean"] = agg["mean"]
            row[f"{k}_fold_std"] = agg.get("std")
            row[f"{k}_pooled"] = (m["pooled_metrics"] or {}).get(k)
        model_rows.append(row)
    hm = ho.get_metrics_copy()
    return {
        "dataset": name, "task": task, "target": target, "excluded_id": id_col,
        "plan": {
            "original_rows": plan.original_row_count, "cohort_rows": plan.cohort_row_count,
            "dropped_target_rows": plan.dropped_target_rows, "dev": len(plan.dev_positions),
            "holdout": len(plan.holdout_positions), "achieved_holdout_size": plan.achieved_holdout_size,
            "unique_groups": plan.unique_group_count,
            "duplicate_rows_grouped": plan.cohort_row_count - plan.unique_group_count,
            "fold_val_sizes": [f.val_size for f in plan.folds],
            "dev_holdout_predictor_overlap": plan.dev_holdout_predictor_overlap,
            "max_fold_predictor_overlap": plan.max_fold_predictor_overlap,
            "plan_fingerprint": plan.plan_fingerprint,
        },
        "experiment_status": rec.status,
        "cv_models_completed": sum(1 for m in results if m["status"] == "completed"),
        "model_fold_fits_completed": sum(
            1 for m in results for fr in m["fold_results"] if fr["status"] == "completed"),
        "models": model_rows,
        "holdout": {"model": ho.model_name, "status": ho.status, "dev_size": ho.dev_size,
                    "holdout_size": ho.holdout_size, "metrics": {k: hm.get(k) for k in keys}},
        "dataset_fingerprint": compute_dataframe_fingerprint(df),
        "timing_s": {"cv": round(t_cv, 3), "holdout": round(t_ho, 3)},
    }


class Comparator:
    def __init__(self, rel_tol: float) -> None:
        self.rel_tol = rel_tol
        self.rows: list[dict[str, Any]] = []

    def check(self, scope: str, name: str, expected: Any, actual: Any) -> None:
        if isinstance(expected, float) or isinstance(actual, float):
            if expected is None or actual is None:
                ok, kind = expected is actual, "exact" if expected is actual else "mismatch"
            elif float(expected) == float(actual):
                ok, kind = True, "exact"
            else:
                ok = math.isclose(float(expected), float(actual), rel_tol=self.rel_tol, abs_tol=1e-12)
                kind = "within_tolerance" if ok else "mismatch"
        else:
            ok = expected == actual
            kind = "exact" if ok else "mismatch"
        self.rows.append({"scope": scope, "check": name, "expected": expected, "actual": actual,
                          "result": "PASS" if ok else "FAIL", "match": kind})

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if r["result"] != "PASS"]


def compare(reference: dict[str, Any], observed: list[dict[str, Any]], rel_tol: float) -> Comparator:
    cmp = Comparator(rel_tol)
    for ref, obs in zip(reference["datasets"], observed):
        ds = ref["dataset"]
        cmp.check(ds, "dataset_fingerprint", ref["dataset_fingerprint"], obs["dataset_fingerprint"])
        for k in ("original_rows", "cohort_rows", "dropped_target_rows", "dev", "holdout",
                  "achieved_holdout_size", "unique_groups", "duplicate_rows_grouped",
                  "fold_val_sizes", "plan_fingerprint"):
            cmp.check(ds, f"plan.{k}", ref["plan"][k], obs["plan"][k])
        cmp.check(ds, "plan.dev_holdout_predictor_overlap", 0, obs["plan"]["dev_holdout_predictor_overlap"])
        cmp.check(ds, "plan.max_fold_predictor_overlap", 0, obs["plan"]["max_fold_predictor_overlap"])
        cmp.check(ds, "experiment_status", "completed", obs["experiment_status"])
        cmp.check(ds, "cv_models_completed", ref["cv_models_completed"], obs["cv_models_completed"])
        cmp.check(ds, "model_fold_fits_completed", ref["model_fold_fits_completed"],
                  obs["model_fold_fits_completed"])
        obs_models = {m["model"]: m for m in obs["models"]}
        cmp.check(ds, "model set", [m["model"] for m in ref["models"]], [m["model"] for m in obs["models"]])
        for rm in ref["models"]:
            om = obs_models.get(rm["model"], {})
            for k, v in rm.items():
                if k != "model":
                    cmp.check(ds, f"{rm['model']}.{k}", v, om.get(k))
        for k in ("model", "status", "dev_size", "holdout_size"):
            cmp.check(ds, f"holdout.{k}", ref["holdout"][k], obs["holdout"][k])
        for k, v in ref["holdout"]["metrics"].items():
            cmp.check(ds, f"holdout.metrics.{k}", v, obs["holdout"]["metrics"].get(k))
    return cmp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", type=Path, help="Write the full comparison to this JSON file.")
    ap.add_argument("--rel-tol", type=float, default=1e-9)
    args = ap.parse_args(argv)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    try:
        import sklearn
        observed = [run_case(c, reference["seed"], reference["folds"]) for c in reference["datasets"]]
    except Exception as exc:  # pragma: no cover - reported, not hidden
        print(f"error: workflow could not run: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    cmp = compare(reference, observed, args.rel_tol)
    counts = {kind: sum(1 for r in cmp.rows if r["match"] == kind)
              for kind in ("exact", "within_tolerance", "mismatch")}
    for r in cmp.rows:
        print(f"{r['result']:4} | {r['match']:16} | {r['scope']:22} | {r['check']}")
    for ds in observed:
        print(f"timing {ds['dataset']}: cv={ds['timing_s']['cv']}s holdout={ds['timing_s']['holdout']}s")
    print(f"checks={len(cmp.rows)} exact={counts['exact']} within_tolerance={counts['within_tolerance']} "
          f"failed={len(cmp.failed)}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "scikit_learn": sklearn.__version__},
            "reference_sha256_source": reference["provenance"]["source_sha256"],
            "rel_tol": args.rel_tol, "counts": counts, "failed": cmp.failed,
            "observed": observed, "checks": cmp.rows,
        }, indent=2, default=str) + "\n", encoding="utf-8")
    return 0 if not cmp.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
