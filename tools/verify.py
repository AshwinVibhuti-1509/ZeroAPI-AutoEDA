#!/usr/bin/env python3
"""
ZeroAPI AutoEDA release verification entry point (EDA-M05). Standard library only; no network.

Runs, in order, and records each step's command, exit status, duration and output:

  1. environment   interpreter, platform and installed distributions
  2. compile       byte-compiles app.py, src/, tests/ and tools/ in memory (nothing is written)
  3. pip-check     `python -m pip check`
  4. lock-check    installed versions versus requirements/dev.lock.txt pins
                   (a difference is a warning, or a failure with --strict-lock)
  5. pytest        full suite with JUnit XML
  6. compliance    zero-API / register compliance tests on their own
  7. scientific    tools/scientific_smoke.py against the recorded EDA-CC-01 values
  8. content-tree  canonical content-tree SHA-256 of the source (tools/content_tree.py)
  9. archive       optional: ZIP CRC test and content-tree hash of --archive [--expect-tree]

Usage:
  python tools/verify.py [--output DIR] [--skip-tests] [--strict-lock]
                         [--archive ZIP] [--expect-tree SHA256]

Output goes to verification-output/<UTC timestamp>/ by default (git-ignored): one
<step>.log per step, pytest-junit.xml, scientific_smoke.json and summary.json / summary.txt.
Exit status 0 when every step passed (warnings allowed), otherwise 1.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import datetime as _dt
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import content_tree  # noqa: E402  (stdlib-only sibling module)


@dataclass
class Step:
    name: str
    status: str = "pending"  # pass | warn | fail | skipped
    seconds: float = 0.0
    command: str = ""
    detail: str = ""
    log: str = ""
    extra: dict = field(default_factory=dict)


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def run_cmd(step: Step, args: list[str], out_dir: Path, timeout: int = 1800) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    step.command = " ".join(args)
    t0 = time.perf_counter()
    proc = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=timeout, check=False)
    step.seconds = round(time.perf_counter() - t0, 2)
    log = out_dir / f"{step.name}.log"
    log.write_text(f"$ {step.command}\n# exit={proc.returncode} seconds={step.seconds}\n"
                   f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}", encoding="utf-8")
    step.log = log.name
    return proc


def step_environment(out_dir: Path) -> Step:
    s = Step("environment")
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions())
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "distributions": dists}
    (out_dir / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    s.status, s.detail, s.log = "pass", f"Python {platform.python_version()} on {platform.platform()}", "environment.json"
    return s


def step_compile(out_dir: Path) -> Step:
    s = Step("compile", command="compile() of app.py, src/, tests/, tools/ (in memory)")
    t0 = time.perf_counter()
    files = [REPO_ROOT / "app.py"] + sorted(
        p for d in ("src", "tests", "tools") for p in (REPO_ROOT / d).rglob("*.py"))
    errors = []
    for p in files:
        try:
            compile(p.read_bytes(), str(p), "exec", dont_inherit=True)
        except SyntaxError as exc:
            errors.append(f"{p.relative_to(REPO_ROOT).as_posix()}: {exc}")
    s.seconds = round(time.perf_counter() - t0, 2)
    (out_dir / "compile.log").write_text("\n".join(errors) or f"{len(files)} files compiled, 0 errors\n",
                                         encoding="utf-8")
    s.log, s.status = "compile.log", "fail" if errors else "pass"
    s.detail = f"{len(files)} files, {len(errors)} syntax errors"
    return s


def step_pip_check(out_dir: Path) -> Step:
    s = Step("pip-check")
    proc = run_cmd(s, [sys.executable, "-m", "pip", "check", "--disable-pip-version-check"], out_dir)
    s.status = "pass" if proc.returncode == 0 else "fail"
    s.detail = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
    return s


def step_lock_check(out_dir: Path, strict: bool) -> Step:
    s = Step("lock-check", command="compare installed versions with requirements/dev.lock.txt")
    lock = REPO_ROOT / "requirements" / "dev.lock.txt"
    pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s\\;]+)", lock.read_text(encoding="utf-8"), re.M))
    installed = {_norm(d.metadata["Name"]): d.version for d in md.distributions()}
    diffs = {n: {"locked": v, "installed": installed.get(_norm(n))}
             for n, v in pins.items() if installed.get(_norm(n)) != v}
    (out_dir / "lock-check.log").write_text(json.dumps({"pins": len(pins), "differences": diffs}, indent=2),
                                            encoding="utf-8")
    s.log, s.extra = "lock-check.log", {"pins": len(pins), "differences": len(diffs)}
    s.status = "pass" if not diffs else ("fail" if strict else "warn")
    s.detail = f"{len(pins)} pins, {len(diffs)} differ" + ("" if not diffs else f": {sorted(diffs)[:6]}")
    return s


def _pytest_counts(text: str) -> dict:
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    return {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|warnings?|deselected)", tail)}


def step_pytest(out_dir: Path) -> Step:
    s = Step("pytest")
    proc = run_cmd(s, [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs", "-q",
                       f"--junitxml={out_dir / 'pytest-junit.xml'}"], out_dir)
    s.extra = _pytest_counts(proc.stdout)
    s.status = "pass" if proc.returncode == 0 else "fail"
    s.detail = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
    return s


def step_compliance(out_dir: Path) -> Step:
    s = Step("compliance")
    proc = run_cmd(s, [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                       "tests/test_zero_api_compliance.py"], out_dir)
    s.extra = _pytest_counts(proc.stdout)
    s.status = "pass" if proc.returncode == 0 else "fail"
    s.detail = (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
    return s


def step_scientific(out_dir: Path) -> Step:
    s = Step("scientific")
    proc = run_cmd(s, [sys.executable, "tools/scientific_smoke.py", "--json",
                       str(out_dir / "scientific_smoke.json")], out_dir)
    s.status = "pass" if proc.returncode == 0 else "fail"
    s.detail = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("checks=")),
                    f"exit {proc.returncode}")
    return s


def step_content_tree(out_dir: Path) -> Step:
    s = Step("content-tree")
    git_tracked = (REPO_ROOT / ".git").exists()
    t0 = time.perf_counter()
    entries = content_tree.collect_directory(REPO_ROOT, git_tracked=git_tracked)
    digest = content_tree.content_tree_sha256(entries)
    s.seconds = round(time.perf_counter() - t0, 2)
    s.command = "tools/content_tree.py" + (" --git-tracked" if git_tracked else "")
    s.extra = {"files": len(entries), "content_tree_sha256": digest,
               "mode": "git-tracked" if git_tracked else "directory"}
    (out_dir / "content-tree.log").write_text(
        "\n".join(content_tree.canonical_sort(r for r, _ in entries)) +
        f"\nfiles={len(entries)} content_tree_sha256={digest}\n", encoding="utf-8")
    s.status, s.log, s.detail = "pass", "content-tree.log", f"files={len(entries)} sha256={digest}"
    return s


def step_archive(out_dir: Path, archive: Path, expect: str | None) -> Step:
    s = Step("archive", command=f"zip CRC test + content tree of {archive.name}")
    t0 = time.perf_counter()
    import hashlib
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        members = len(zf.infolist())
    entries, root = content_tree.collect_zip(archive)
    digest = content_tree.content_tree_sha256(entries)
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    s.seconds = round(time.perf_counter() - t0, 2)
    s.extra = {"archive_sha256": sha, "bytes": archive.stat().st_size, "members": members, "files": len(entries),
               "archive_root": root, "content_tree_sha256": digest, "crc_ok": bad is None,
               "expected_tree": expect, "tree_match": None if expect is None else digest == expect.lower()}
    (out_dir / "archive.log").write_text(json.dumps(s.extra, indent=2), encoding="utf-8")
    ok = bad is None and s.extra["tree_match"] in (None, True)
    s.status, s.log = ("pass" if ok else "fail"), "archive.log"
    s.detail = f"crc_ok={bad is None} files={len(entries)} tree={digest}" + (
        "" if expect is None else f" match={s.extra['tree_match']}")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ZeroAPI AutoEDA release verification (local, offline).")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--skip-tests", action="store_true", help="Skip pytest, compliance and scientific steps.")
    ap.add_argument("--strict-lock", action="store_true", help="Fail when installed versions differ from the lock.")
    ap.add_argument("--archive", type=Path, help="Release ZIP to integrity-check.")
    ap.add_argument("--expect-tree", help="Expected canonical content-tree SHA-256 (with --archive).")
    args = ap.parse_args(argv)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output or REPO_ROOT / "verification-output" / stamp).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    steps = [step_environment(out_dir), step_compile(out_dir), step_pip_check(out_dir),
             step_lock_check(out_dir, args.strict_lock)]
    if args.skip_tests:
        steps += [Step(n, status="skipped", detail="--skip-tests") for n in ("pytest", "compliance", "scientific")]
    else:
        steps += [step_pytest(out_dir), step_compliance(out_dir), step_scientific(out_dir)]
    steps.append(step_content_tree(out_dir))
    if args.archive:
        steps.append(step_archive(out_dir, args.archive, args.expect_tree))

    overall = "fail" if any(s.status == "fail" for s in steps) else "pass"
    summary = {"tool": "tools/verify.py", "utc": stamp, "overall": overall,
               "python": platform.python_version(), "platform": platform.platform(),
               "steps": [s.__dict__ for s in steps]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"{s.status.upper():7} {s.name:13} {s.seconds:7.2f}s  {s.detail}" for s in steps]
    lines.append(f"OVERALL {overall.upper()}  (output: {out_dir})")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if overall == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
