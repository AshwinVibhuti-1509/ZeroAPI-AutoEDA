"""
EDA-M05 scientific preservation test: the accepted three-dataset workflow (EDA-CC-01, seed 42,
5 folds, 4 models per dataset, one reserved-holdout evaluation) must reproduce every recorded
dataset fingerprint, plan fingerprint, partition size and metric.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.model_evaluation import SKLEARN_AVAILABLE

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("scientific_smoke", REPO_ROOT / "tools" / "scientific_smoke.py")
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)  # type: ignore[union-attr]


def test_reference_provenance_recorded():
    ref = json.loads(smoke.REFERENCE.read_text(encoding="utf-8"))
    assert ref["provenance"]["evidence_archive_sha256"] == (
        "6398b8ca68ea1766e307579d19314b363058d373f0b1037891a68f569742e2bc")
    assert [d["dataset"] for d in ref["datasets"]] == [
        "Metro Housing Market", "SaaS Customer Churn", "Clinical Biomarkers"]
    metro = ref["datasets"][0]
    assert metro["plan"]["plan_fingerprint"].startswith("f10534e4baf2")
    assert next(m for m in metro["models"] if m["model"] == "Linear Regression")["mae_fold_mean"] == 46784.49363403606


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn is required for the accepted workflow")
def test_accepted_workflow_reproduces_cc01_values():
    ref = json.loads(smoke.REFERENCE.read_text(encoding="utf-8"))
    observed = [smoke.run_case(c, ref["seed"], ref["folds"]) for c in ref["datasets"]]
    cmp = smoke.compare(ref, observed, rel_tol=1e-9)
    assert cmp.failed == [], cmp.failed[:5]
    assert len(cmp.rows) >= 200
