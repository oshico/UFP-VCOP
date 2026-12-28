#!/usr/bin/env bash
# Kept for old commands: same as `python scripts/run_all.py [key=value ...]` (cross-platform version).
#   bash scripts/run_all.sh epochs=5
#   RUNS=runs_smoke OUT=results_smoke bash scripts/run_all.sh debug_per_class=4 epochs=2
set -euo pipefail
PY=$(command -v python || command -v python3)
exec "$PY" "$(dirname "$0")/run_all.py" "$@"
