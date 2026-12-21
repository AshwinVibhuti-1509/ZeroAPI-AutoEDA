#!/usr/bin/env sh
# ZeroAPI AutoEDA - local launcher (POSIX shell). Binds to 127.0.0.1 only; usage statistics off.
# Optional: ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB=4096 ./run_app.sh  (default budget 2048 MiB)
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "No virtual environment found at .venv. Create it with:" >&2
  echo "  python3 -m venv .venv" >&2
  echo "  .venv/bin/python -m pip install --require-hashes -r requirements/runtime.lock.txt" >&2
  exit 2
fi
"$PY" -c "import importlib.util as u, sys; m=[n for n in ('streamlit','pandas','numpy','scipy','plotly','sklearn','openpyxl') if u.find_spec(n) is None]; sys.exit('Missing dependencies: ' + ', '.join(m) + '. Install with: python -m pip install --require-hashes -r requirements/runtime.lock.txt') if m else None" || exit 3
cd "$ROOT"
export ZEROAPI_AUTOEDA_RUNTIME_MODE=local
exec "$PY" -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false "$@"
