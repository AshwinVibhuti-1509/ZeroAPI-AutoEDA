"""
EDA-M05 offline-guard regression tests. The guard is exercised in a child interpreter so the test
process's own socket module is never patched. No packet leaves the machine: outbound attempts are
refused before any connection is made.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "offline_check.py"


def _child(code: str, log: Path) -> subprocess.CompletedProcess:
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT / 'tools')!r})
        import offline_check
        offline_check.install({str(log)!r})
    """) + textwrap.dedent(code)
    return subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60)


def test_outbound_and_resolution_blocked_loopback_allowed(tmp_path):
    log = tmp_path / "guard.jsonl"
    proc = _child("""
        import socket
        out = []
        for target in [("203.0.113.7", 80), ("example.invalid", 443)]:
            try:
                socket.create_connection(target, timeout=2)
                out.append("open")
            except OSError:
                out.append("blocked")
        try:
            socket.getaddrinfo("pypi.org", 443)
            out.append("resolved")
        except socket.gaierror:
            out.append("blocked")
        srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
        cli = socket.create_connection(srv.getsockname(), timeout=2)
        out.append("loopback-ok"); cli.close(); srv.close()
        print(",".join(out))
    """, log)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "blocked,blocked,blocked,loopback-ok"
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds.count("blocked_outbound") == 2 and kinds.count("blocked_resolution") == 1
    assert any(e["event"] == "bind" and e["loopback"] for e in events)


def test_report_fails_on_outbound_attempt_and_passes_when_clean(tmp_path):
    dirty, clean = tmp_path / "dirty.jsonl", tmp_path / "clean.jsonl"
    _child("""
        import socket
        try:
            socket.create_connection(("198.51.100.1", 80), timeout=1)
        except OSError:
            pass
    """, dirty)
    _child("""
        import socket
        s = socket.socket(); s.bind(("127.0.0.1", 0)); s.close()
    """, clean)
    run = lambda p: subprocess.run([sys.executable, str(TOOL), "report", str(p)], capture_output=True, text=True)
    assert run(dirty).returncode == 1
    r = run(clean)
    assert r.returncode == 0 and "OFFLINE CHECK: PASS" in r.stdout


def test_non_loopback_bind_is_reported(tmp_path):
    log = tmp_path / "bind.jsonl"
    _child("""
        import socket
        s = socket.socket(); s.bind(("0.0.0.0", 0)); s.close()
    """, log)
    r = subprocess.run([sys.executable, str(TOOL), "report", str(log)], capture_output=True, text=True)
    assert r.returncode == 1
    assert '"non_loopback_binds": 1' in r.stdout
