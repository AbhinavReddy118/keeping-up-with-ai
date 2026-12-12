#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

if [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

mkdir -p data logs
echo "[run_monitor] Launching continuous monitor at $(date)"
exec "$PYTHON" -m keeping_up_with_ai.pipeline.monitor "$@"
