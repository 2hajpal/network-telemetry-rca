#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export NIKA_SOURCE="${NIKA_SOURCE:-$root/.nika}"
export NIKA_RESULT_DIR="${NIKA_RESULT_DIR:-$root/.lab-sessions}"
mkdir -p "$NIKA_RESULT_DIR"
exec "${SIM_PYTHON:-$root/.venv-sim/bin/python}" "$root/simulation/main.py" "$@"
