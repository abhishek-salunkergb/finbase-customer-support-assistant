#!/usr/bin/env sh
set -eu

# Seed SQLite, Qdrant, and BM25 on persistent storage if missing or empty;
# skips in milliseconds on subsequent restarts without re-running BGE embeddings.
python scripts/run_indexing.py --if-missing

exec uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --workers 1
