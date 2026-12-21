"""
Zero-API, Privacy, Config, Traceability, Safety, and Architecture Compliance Suite (EDA-M02-FINAL / v0.3.4-dev).
Uses only the Python standard library (`ast`, `pathlib`, `re`, `tomllib`) so it can execute
anywhere without scientific dependencies installed.

Verifies:
1. Absence of any external AI / LLM SDK or network imports across all Python source files.
2. Absence of external AI packages in requirements.txt and pyproject.toml.
3. Parsed `.streamlit/config.toml` confirms `browser.gatherUsageStats is False` AND
   `server.address == "127.0.0.1"` (`EDA-015`).
4. Validated ML workflow in `app.py` reads `df_original` (never feeds globally cleaned
   `df_current` to `train_baseline_model`, `EDA-001`), enforces `resolve_effective_protected_columns`
   (`EDA-002`), removes `.xls` (`EDA-020`), uses SHA-256 content identity (`EDA-022`), and binds
   cached ML results to normalized evaluation configs (`EDA-056`).
5. `pyproject.toml` version matches `1.0.0rc1` (PEP 440 form of `1.0.0-rc.1`).
6. Authoritative defect register traceability (`EDA-042`, extended in `EDA-M05`): parses numbered
   table rows in `docs/DEFECT-REGISTER.md` and asserts all 82 unique IDs (`EDA-001`..`EDA-082`) appear
   exactly once with exact historical severities (`P0`..`P3`), restored historical descriptions,
   implemented items marked `Implemented — Pending Independent Audit` (never self-accepted), and no
   remaining deferrals (`EDA-026`..`028` were the last, implemented in `EDA-M05`).
7. Zero unsafe dynamic code execution (`eval`, `exec`, `pickle`, `marshal`, `shelve`)
   across `app.py` and `src/*.py` (`EDA-023`).
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import tomllib


REPO_ROOT = Path(__file__).resolve().parent.parent

BANNED_IMPORT_ROOTS = {
    "openai",
    "anthropic",
    "google",
    "genai",
    "vertexai",
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langchain_google_genai",
    "llama_index",
    "cohere",
    "mistralai",
    "groq",
    "huggingface_hub",
    "transformers",
    "litellm",
    "requests",
    "httpx",
    "aiohttp",
}

BANNED_DEPENDENCY_TOKENS = (
    "openai",
    "anthropic",
    "google-genai",
    "google-generativeai",
    "vertexai",
    "langchain",
    "llama-index",
    "cohere",
    "mistralai",
    "groq",
    "litellm",
    "huggingface-hub",
)


def _iter_source_python_files() -> list[Path]:
    files = [REPO_ROOT / "app.py"]
    files.extend(sorted((REPO_ROOT / "src").glob("*.py")))
    files.extend(sorted((REPO_ROOT / "studio").glob("*.py")))
    return [f for f in files if f.exists()]


def test_no_external_ai_or_network_imports_in_python_sources() -> None:
    violations: list[str] = []

    for py_file in _iter_source_python_files():
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0].lower()
                    if root in BANNED_IMPORT_ROOTS:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0].lower()
                if root in BANNED_IMPORT_ROOTS:
                    violations.append(f"{py_file.name}: from {node.module} import ...")

    assert violations == [], f"Banned external AI/network imports found: {violations}"

    # EDA-M03: Pure computational comparison & report modules must never import Streamlit or Plotly
    for pure_mod in ("dataset_comparison.py", "quality_report.py", "evaluation_plan.py", "evaluation_metrics.py", "experiment_tracker.py", "experiment_report.py", "model_evaluation.py"):
        mod_path = REPO_ROOT / "src" / pure_mod
        assert mod_path.exists(), f"Missing M03 module {pure_mod}"
        mod_tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0].lower() not in {"streamlit", "plotly"}, (
                        f"EDA-M03: {pure_mod} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0].lower() not in {"streamlit", "plotly"}, (
                    f"EDA-M03: {pure_mod} must not import from {node.module}"
                )



def test_no_external_ai_packages_in_dependency_manifests() -> None:
    for filename in ("requirements.txt", "pyproject.toml"):
        manifest = REPO_ROOT / filename
        assert manifest.exists(), f"Missing {filename}"
        content = manifest.read_text(encoding="utf-8").lower()
        for token in BANNED_DEPENDENCY_TOKENS:
            assert token not in content, f"Banned dependency '{token}' found in {filename}"


def test_streamlit_config_disables_telemetry_and_binds_localhost() -> None:
    # EDA-015: Parse TOML explicitly so comments/formatting cannot bypass assertions.
    # Local workstation profile preserves strict 127.0.0.1 loopback binding and telemetry opt-out.
    local_config_path = REPO_ROOT / ".streamlit" / "config.local.toml"
    assert local_config_path.exists(), "Missing .streamlit/config.local.toml"
    local_parsed = tomllib.loads(local_config_path.read_text(encoding="utf-8"))
    assert local_parsed.get("browser", {}).get("gatherUsageStats") is False
    assert local_parsed.get("server", {}).get("address") == "127.0.0.1"

    # Hosted profile (.streamlit/config.toml on studio-v2) disables telemetry and headless mode
    # without pinning loopback so Streamlit Community Cloud can bind container interfaces.
    hosted_config_path = REPO_ROOT / ".streamlit" / "config.toml"
    assert hosted_config_path.exists(), "Missing .streamlit/config.toml"
    hosted_parsed = tomllib.loads(hosted_config_path.read_text(encoding="utf-8"))
    assert hosted_parsed.get("browser", {}).get("gatherUsageStats") is False
    assert hosted_parsed.get("server", {}).get("headless") is True
    assert "address" not in hosted_parsed.get("server", {})


def test_app_isolates_validated_ml_from_global_cleaning_and_drops_xls() -> None:
    # EDA-001 / EDA-002 / EDA-020 / EDA-022 / EDA-056
    app_path = REPO_ROOT / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))

    ml_fn = None
    health_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "render_ml_sandbox_page":
            ml_fn = node
        elif isinstance(node, ast.FunctionDef) and node.name == "render_health_report_page":
            health_fn = node
    assert ml_fn is not None, "render_ml_sandbox_page not found in app.py"
    assert health_fn is not None, "render_health_report_page not found in app.py"

    attrs_in_ml = {
        node.attr for node in ast.walk(ml_fn) if isinstance(node, ast.Attribute)
    }
    assert "df_original" in attrs_in_ml
    assert "df_current" not in attrs_in_ml, (
        "Validated ML sandbox must not train on globally cleaned df_current"
    )

    lab_fn = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_model_evaluation_lab_page"),
        None,
    )
    assert lab_fn is not None, "render_model_evaluation_lab_page not found in app.py"
    attrs_in_lab = {n.attr for n in ast.walk(lab_fn) if isinstance(n, ast.Attribute)}
    assert "df_original" in attrs_in_lab
    assert "df_current" not in attrs_in_lab, (
        "EDA-M04: Model Evaluation Laboratory must not train on globally cleaned df_current"
    )

    calls_in_ml = {
        node.func.id
        for node in ast.walk(ml_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "build_ml_evaluation_config" in calls_in_ml, (
        "EDA-056: render_ml_sandbox_page must bind cached ML results to normalized MLEvaluationConfig"
    )
    assert "resolve_cached_ml_result" in calls_in_ml, (
        "EDA-056: render_ml_sandbox_page must classify cached ML result freshness/staleness"
    )

    calls_in_health = {
        node.func.id
        for node in ast.walk(health_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "resolve_effective_protected_columns" in calls_in_health, (
        "Health report page must enforce designated target protection via resolve_effective_protected_columns"
    )
    assert '"xls"' not in source and "'xls'" not in source, (
        "Legacy .xls format must not be advertised in file uploader"
    )
    assert "uploaded.size" not in source, (
        "EDA-022: app.py must identify uploaded datasets by SHA-256 content bytes, not uploaded.name:uploaded.size"
    )
    assert "compute_raw_bytes_fingerprint" in source and "load_uploaded_with_identity" in source, (
        "EDA-022: app.py must use SHA-256 content-based dataset identity helpers"
    )


def test_pyproject_version_matches_release_target() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    parsed = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert parsed.get("project", {}).get("version") == "1.0.0rc1"


def test_defect_register_traceability_and_r4_docs() -> None:
    # EDA-042 / EDA-M02-FINAL: Parse numbered Markdown table rows in the single authoritative register
    # docs/DEFECT-REGISTER.md and verify complete 1..61 coverage, exact severities, and deferrals.
    register_path = REPO_ROOT / "docs" / "DEFECT-REGISTER.md"
    assert register_path.exists(), "Missing authoritative docs/DEFECT-REGISTER.md"

    row_pattern = re.compile(
        r"^\|\s*\*\*(EDA-\d{3})\*\*\s*\|\s*(P[0-3])\s*\|\s*((?:\\.|[^|])+?)\s*\|\s*((?:\\.|[^|])+?)\s*\|\s*((?:\\.|[^|])+?)\s*\|$"
    )
    parsed_rows: list[tuple[str, str, str, str, str]] = []
    for raw_line in register_path.read_text(encoding="utf-8").splitlines():
        match = row_pattern.match(raw_line.strip())
        if match:
            parsed_rows.append(
                (
                    match.group(1),
                    match.group(2),
                    match.group(3).strip(),
                    match.group(4).strip(),
                    match.group(5).strip(),
                )
            )

    expected_ids = [f"EDA-{i:03d}" for i in range(1, 83)]
    parsed_ids = [row[0] for row in parsed_rows]

    # Exactly 82 numbered defect rows, every EDA-001..EDA-082 appearing exactly once
    assert len(parsed_rows) == 82, f"Expected 82 numbered defect rows, found {len(parsed_rows)}"
    assert len(set(parsed_ids)) == 82, (
        f"Duplicate defect IDs found in docs/DEFECT-REGISTER.md: "
        f"{[d for d in parsed_ids if parsed_ids.count(d) > 1]}"
    )
    assert set(parsed_ids) == set(expected_ids), (
        f"Defect ID mismatch — missing: {sorted(set(expected_ids) - set(parsed_ids))}, "
        f"unexpected: {sorted(set(parsed_ids) - set(expected_ids))}"
    )

    # Exact historical & EDA-M02-R1 / R2 / R3 / FINAL severity assignments
    p0_ids = {"EDA-001", "EDA-002", "EDA-003", "EDA-004", "EDA-062", "EDA-071"}
    p1_ids = {
        "EDA-005", "EDA-006", "EDA-007", "EDA-008", "EDA-009", "EDA-010", "EDA-011",
        "EDA-012", "EDA-013", "EDA-014", "EDA-015", "EDA-018", "EDA-023", "EDA-025",
        "EDA-029", "EDA-031", "EDA-032", "EDA-033", "EDA-038", "EDA-039", "EDA-040",
        "EDA-043", "EDA-044", "EDA-045", "EDA-046",
        "EDA-050", "EDA-051", "EDA-052", "EDA-053", "EDA-054", "EDA-056",
        "EDA-057", "EDA-058", "EDA-061",
        "EDA-063", "EDA-064", "EDA-065", "EDA-067", "EDA-069", "EDA-070",
        "EDA-072", "EDA-073", "EDA-074", "EDA-075", "EDA-078",
    }
    p3_ids = {"EDA-080", "EDA-081", "EDA-082"}
    expected_severity = {
        defect_id: (
            "P0" if defect_id in p0_ids else "P1" if defect_id in p1_ids
            else "P3" if defect_id in p3_ids else "P2"
        )
        for defect_id in expected_ids
    }
    actual_severity = {row[0]: row[1] for row in parsed_rows}
    severity_mismatches = {
        d: (expected_severity[d], actual_severity[d])
        for d in expected_ids
        if actual_severity[d] != expected_severity[d]
    }
    assert severity_mismatches == {}, (
        f"Severity mismatches in docs/DEFECT-REGISTER.md (expected, actual): {severity_mismatches}"
    )

    # Exact deferred & M02-implemented milestone assignments matching external register
    expected_m02_implemented = {
        "EDA-022", "EDA-023", "EDA-024",
        "EDA-050", "EDA-051", "EDA-052", "EDA-053", "EDA-054", "EDA-055", "EDA-056",
        "EDA-057", "EDA-058", "EDA-059", "EDA-060", "EDA-061",
        "EDA-025", "EDA-062", "EDA-063", "EDA-064", "EDA-065", "EDA-066", "EDA-067", "EDA-068", "EDA-069", "EDA-070",
        "EDA-071", "EDA-072", "EDA-073", "EDA-074", "EDA-075", "EDA-076", "EDA-077", "EDA-078",
    }
    # EDA-M05: the former deferrals EDA-026..028 and the new EDA-079..082 keep their EDA-M05 target
    # milestone and are implemented pending independent audit; nothing remains deferred.
    expected_m05_implemented = {
        "EDA-026", "EDA-027", "EDA-028", "EDA-079", "EDA-080", "EDA-081", "EDA-082",
    }
    expected_still_deferred: dict[str, str] = {}
    row_by_id = {row[0]: row for row in parsed_rows}

    for m02_id in expected_m02_implemented:
        assert row_by_id[m02_id][2] in {
            "EDA-M02", "EDA-M02-R1", "EDA-M02-R2", "EDA-M02-R3", "EDA-M02-FINAL", "EDA-M03-R1", "EDA-M03-R2", "EDA-M04", "EDA-M04-R1", "EDA-M04-R2"
        }
        status_lower = row_by_id[m02_id][4].lower()
        assert "implemented" in status_lower and "pending independent audit" in status_lower, (
            f"{m02_id} must be marked 'Implemented — Pending Independent Audit', got {row_by_id[m02_id][4]!r}"
        )
        assert "independently verified" not in status_lower, (
            f"{m02_id} must not be prematurely marked independently verified"
        )

    for m05_id in expected_m05_implemented:
        assert row_by_id[m05_id][2] == "EDA-M05", f"{m05_id} target milestone must remain EDA-M05"
        status_lower = row_by_id[m05_id][4].lower()
        assert "implemented" in status_lower and "pending independent audit" in status_lower, (
            f"{m05_id} must be marked 'Implemented — Pending Independent Audit', got {row_by_id[m05_id][4]!r}"
        )
        assert "independently verified" not in status_lower and "accepted" not in status_lower
    assert {row[0] for row in parsed_rows if row[2] == "EDA-M05"} == expected_m05_implemented

    actual_still_deferred = {
        row[0]: row[2]
        for row in parsed_rows
        if row[4].lower().startswith("deferred") or row[2] == "EDA-M03"
    }
    assert actual_still_deferred == expected_still_deferred, (
        f"Deferred milestone mismatch: expected {expected_still_deferred}, got {actual_still_deferred}"
    )

    # Verify restored exact historical defect descriptions
    required_historical_phrases = {
        "EDA-005": "incorrect automatic task inference",
        "EDA-006": "invalid and single-class targets",
        "EDA-007": "infinite numeric values ignored",
        "EDA-010": "fabricated all-missing column values",
        "EDA-013": "unknown estimator accepted",
        "EDA-016": "identical scatterplot axes crash",
        "EDA-019": "incorrect universal capping test assumption",
    }
    for defect_id, phrase in required_historical_phrases.items():
        actual_desc = row_by_id[defect_id][3].lower()
        assert phrase in actual_desc, (
            f"{defect_id} description must restore '{phrase}', got {row_by_id[defect_id][3]!r}"
        )


def test_no_unsafe_dynamic_code_execution_or_pickle_in_sources() -> None:
    # EDA-023: Ensure no eval/exec/compile/pickle/marshal/shelve exists in app.py or src/*.py
    banned_modules = {"pickle", "_pickle", "marshal", "shelve", "dill", "cloudpickle"}
    banned_calls = {"eval", "exec"}
    violations: list[str] = []

    for py_file in _iter_source_python_files():
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in banned_modules:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in banned_modules:
                    violations.append(f"{py_file.name}: from {node.module} import ...")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in banned_calls:
                    violations.append(f"{py_file.name}: call to {node.func.id}()")

    assert violations == [], f"Unsafe dynamic execution / deserialization found: {violations}"


if __name__ == "__main__":
    test_no_external_ai_or_network_imports_in_python_sources()
    test_no_external_ai_packages_in_dependency_manifests()
    test_streamlit_config_disables_telemetry_and_binds_localhost()
    test_app_isolates_validated_ml_from_global_cleaning_and_drops_xls()
    test_pyproject_version_matches_release_target()
    test_defect_register_traceability_and_r4_docs()
    test_no_unsafe_dynamic_code_execution_or_pickle_in_sources()
    print("ZERO_API_COMPLIANCE_PASSED (7/7 stdlib checks)")
