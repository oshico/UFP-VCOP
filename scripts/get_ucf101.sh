#!/usr/bin/env bash
# Kept for old commands: same as `python scripts/get_ucf101.py [DEST]` (cross-platform version).
set -euo pipefail
PY=$(command -v python || command -v python3)
exec "$PY" "$(dirname "$0")/get_ucf101.py" "$@"
