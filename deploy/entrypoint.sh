#!/usr/bin/env sh
set -eu

python scripts/run_indexing.py --if-missing

exec uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
