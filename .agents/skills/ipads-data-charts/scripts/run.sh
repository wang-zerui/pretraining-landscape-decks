#!/usr/bin/env bash
# run.sh <script.py> [args...] - run a chart script with the helper lib on PYTHONPATH.
# Uses ~/.claude/skills/.venv-charts if it exists, else the system python3
# (installing matplotlib/numpy with pip if they are missing).
set -euo pipefail
SKILL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/.claude/skills/.venv-charts/bin/python"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
  "$PY" -c "import matplotlib, numpy" 2>/dev/null || \
    "$PY" -m pip install --quiet matplotlib numpy 2>/dev/null || \
    "$PY" -m pip install --quiet --break-system-packages matplotlib numpy
fi
SCRIPT="${1:?usage: run.sh <script.py> [args]}"; shift || true
[ -f "$SCRIPT" ] || { echo "error: $SCRIPT not found" >&2; exit 1; }
STAMP="$(mktemp)"
PYTHONPATH="$SKILL/scripts${PYTHONPATH:+:$PYTHONPATH}" MPLBACKEND=Agg "$PY" "$SCRIPT" "$@"
echo "outputs:"
find "$(pwd)" -maxdepth 1 \( -name '*.pdf' -o -name '*.png' \) -newer "$STAMP" -exec ls -la {} \;
rm -f "$STAMP"
