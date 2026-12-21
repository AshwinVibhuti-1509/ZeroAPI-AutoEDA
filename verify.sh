#!/usr/bin/env sh
# ZeroAPI AutoEDA - local release verification (POSIX shell). No root privileges needed.
# Usage: ./verify.sh [--skip-tests] [--strict-lock] [--archive PATH.zip --expect-tree SHA256] [--output DIR]
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then PY=python3
else echo "Python 3.10+ not found. Create .venv first (see README, \"Installation\")." >&2; exit 2; fi
exec "$PY" "$ROOT/tools/verify.py" "$@"
