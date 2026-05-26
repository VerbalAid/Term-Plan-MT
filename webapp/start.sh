#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-/app}"
exec python -m uvicorn webapp.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
