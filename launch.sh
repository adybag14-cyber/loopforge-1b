#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-7860}"
PYTHON="${PYTHON:-python3}"
exec "$PYTHON" -m loopforge --host 127.0.0.1 --port "$PORT"
