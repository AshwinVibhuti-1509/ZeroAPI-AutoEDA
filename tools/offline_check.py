#!/usr/bin/env python3
"""
EDA-M05 offline runtime verification. Standard library only.

Installs a *process-scoped* network guard (no firewall, system or administrator changes): inside
the guarded Python process every outbound connection or name resolution to a non-loopback
destination is refused with `OSError` and recorded, and every `bind()` address is recorded, as JSON
lines in the log file. Loopback (127.0.0.0/8, ::1, "localhost") stays allowed so the local Streamlit
server and its browser session work.

Subcommands
    pytest  [pytest args]       run the test suite inside the guarded process
    serve   --port N [args]     run `streamlit run app.py` (127.0.0.1) inside the guarded process
    report  LOG                 summarise a guard log; exit 1 if any outbound attempt or any
                                non-loopback bind was recorded

Common option: --log PATH (default: offline-guard.jsonl in the current directory).

Limitations: the guard covers Python-level sockets of this process and its threads. It does not
observe native code that bypasses the `socket` module, child processes, or the web browser; browser
requests are audited separately during browser verification.
"""

from __future__ import annotations

import argparse
import errno
import ipaddress
import json
from pathlib import Path
import socket
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()
_LOG: Path | None = None
_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", ""}


def _is_loopback(host) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip("[]").split("%", 1)[0]
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _record(event: str, **fields) -> None:
    if _LOG is None:
        return
    with _LOCK, _LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"t": round(time.time(), 3), "event": event, **fields}, default=str) + "\n")


def _addr_host(address):
    if isinstance(address, tuple) and address:
        return address[0]
    return address  # AF_UNIX path or other family: treated as local


def install(log_path: Path) -> None:
    """Patch the socket module of the current process."""
    global _LOG
    _LOG = Path(log_path).resolve()
    _LOG.parent.mkdir(parents=True, exist_ok=True)

    orig_connect, orig_connect_ex, orig_bind = socket.socket.connect, socket.socket.connect_ex, socket.socket.bind
    orig_getaddrinfo, orig_create_connection = socket.getaddrinfo, socket.create_connection

    def _guard(address, api):
        host = _addr_host(address)
        if isinstance(host, (str, bytes)) and not _is_loopback(host) and not (
                isinstance(host, str) and host.startswith(("/", "\0"))):
            _record("blocked_outbound", api=api, address=address)
            raise OSError(errno.ENETUNREACH, f"Network access blocked by ZeroAPI offline guard: {address!r}")

    def connect(self, address):
        _guard(address, "socket.connect")
        _record("loopback_connect", address=address)
        return orig_connect(self, address)

    def connect_ex(self, address):
        _guard(address, "socket.connect_ex")
        return orig_connect_ex(self, address)

    def bind(self, address):
        host = _addr_host(address)
        _record("bind", address=address, loopback=_is_loopback(host) if isinstance(host, (str, bytes)) else True)
        return orig_bind(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host):
            _record("blocked_resolution", host=host)
            raise socket.gaierror(socket.EAI_NONAME, f"Name resolution blocked by ZeroAPI offline guard: {host!r}")
        return orig_getaddrinfo(host, *args, **kwargs)

    def create_connection(address, *args, **kwargs):
        _guard(address, "socket.create_connection")
        return orig_create_connection(address, *args, **kwargs)

    socket.socket.connect, socket.socket.connect_ex, socket.socket.bind = connect, connect_ex, bind
    socket.getaddrinfo, socket.create_connection = getaddrinfo, create_connection
    _record("guard_installed", python=sys.version.split()[0], platform=sys.platform)


def report(log_path: Path) -> int:
    events = [json.loads(line) for line in Path(log_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    blocked = [e for e in events if e["event"] in ("blocked_outbound", "blocked_resolution")]
    binds = [e for e in events if e["event"] == "bind"]
    non_loop_binds = [e for e in binds if not e.get("loopback")]
    summary = {
        "log": str(log_path), "events": len(events),
        "guard_installed": any(e["event"] == "guard_installed" for e in events),
        "blocked_outbound_attempts": len(blocked), "blocked": blocked[:20],
        "binds": sorted({json.dumps(e["address"]) for e in binds}),
        "non_loopback_binds": len(non_loop_binds),
        "loopback_connects": sum(1 for e in events if e["event"] == "loopback_connect"),
    }
    print(json.dumps(summary, indent=2))
    ok = summary["guard_installed"] and not blocked and not non_loop_binds
    print("OFFLINE CHECK: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="Process-scoped offline runtime verification.")
    ap.add_argument("command", choices=["pytest", "serve", "report"])
    ap.add_argument("--log", type=Path, default=Path("offline-guard.jsonl"))
    ap.add_argument("--port", type=int, default=8501)
    args, rest = ap.parse_known_args(argv)
    if args.command == "report":
        return report(Path(rest[0]) if rest else args.log)
    install(args.log)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if args.command == "pytest":
        import pytest
        return int(pytest.main(["-p", "no:cacheprovider", *rest]))
    import runpy
    import os
    os.chdir(REPO_ROOT)
    sys.argv = ["streamlit", "run", str(REPO_ROOT / "app.py"), "--server.address", "127.0.0.1",
                "--server.port", str(args.port), "--server.headless", "true",
                "--browser.gatherUsageStats", "false", *rest]
    runpy.run_module("streamlit", run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
