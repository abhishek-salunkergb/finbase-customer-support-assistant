# FinBase Customer Support Assistant — Deployment Plan

This document outlines a practical, low-cost deployment plan matching the existing architecture (`FastAPI + SQLite + BGE + Qdrant + BM25 + LangChain Gemini + React/Vite`) without adding unnecessary cloud complexity.

---

## 1. Recommended Practical Hosting Architecture

1. **Frontend (`frontend/`):** Static hosting on **Vercel** (free tier).
   - Root directory: `frontend`
   - Framework preset: `Vite`
   - Build command: `npm run build`
   - Output directory: `dist`
   - Environment variable: `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`
2. **Backend (`backend/`):** Single-worker **Render Web Service** with a persistent disk mounted at `/var/data` (so local SQLite, Qdrant, and BM25 persist across restarts).
   - Root directory: `.` (Python `3.12.10` pinned in `.python-version`)
   - Build command:
     ```bash
     pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
     ```
   - Start command (initializes indexes once via `--if-missing`, then binds `0.0.0.0:$PORT` with `--workers 1` required for local file-locked Qdrant):
     ```bash
     python scripts/run_indexing.py --if-missing && uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT --workers 1
     ```

---

## 2. Storage, Index Initialization & PDF Availability

- **SQLite, Qdrant, and BM25 Persistent Disk (`PERSISTENT_STORAGE_DIR`):** Set `PERSISTENT_STORAGE_DIR=/var/data` on Render so `SQLITE_DB_PATH`, `QDRANT_LOCAL_PATH`, and `BM25_INDEX_PATH` automatically resolve under the mounted `/var/data` volume (`/var/data/data/structured/finbase_policies.db`, `/var/data/storage/qdrant`, `/var/data/storage/bm25_index.json`), while `PROCESSED_DIR` and `STRUCTURED_DIR` JSONs still load from the repository checkout.
- **Production Fail-Fast Guard:** When `ENVIRONMENT=production`, app startup verifies that SQLite, Qdrant, and BM25 exist and contain > 0 clauses, raising `ConfigurationError` instead of creating an empty knowledge base.
- **First-Boot Initialization (`--if-missing`):** `python scripts/run_indexing.py --if-missing` builds SQLite + Qdrant + BM25 on an empty persistent disk and skips re-embedding in milliseconds on subsequent restarts.
- **Qdrant Scaling Option:** Single-worker persistent disk uses `QDRANT_MODE=local` (`--workers 1`). For stateless multi-worker scaling later, switch `QDRANT_MODE=server` with `QDRANT_URL` + `QDRANT_API_KEY`.
- **Source PDFs (`data/raw/`):** Retain inside the repo (~330 KB) so ingestion (`scripts/run_ingestion.py`) remains reproducible and auditable.

---

## 3. Required Production Environment Variables

### Backend (`.env` / Host Secrets)
- `ENVIRONMENT=production`
- `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) — **required in production** (`Settings` enforces this at startup)
- `GEMINI_MODEL=gemini-3.5-flash-lite`
- `PERSISTENT_STORAGE_DIR=/var/data` (Render mounted persistent disk path)
- `QDRANT_MODE=local` (or `server` + `QDRANT_URL` / `QDRANT_API_KEY`)
- `QDRANT_LOCAL_PATH=storage/qdrant`
- `SQLITE_DB_PATH=data/structured/finbase_policies.db`
- `BM25_INDEX_PATH=storage/bm25_index.json`
- `CORS_ORIGINS=https://<your-vercel-app>.vercel.app` — supports comma-separated URLs or JSON array; update from localhost to the exact deployed frontend origin(s)

### Frontend
- `VITE_API_BASE_URL=https://<your-backend-domain>` *(never pass `GOOGLE_API_KEY` or `GEMINI_API_KEY` to Vite)*

---

## 4. Known Local-Storage Caveats in Hosted Environments

- Ephemeral container filesystems (e.g., free PaaS containers without persistent disks) wipe `data/structured/finbase_policies.db`, `storage/qdrant/`, and `storage/bm25_index.json` on redeploy/sleep. Either run `python scripts/run_indexing.py` cleanly before `uvicorn` starts (baking cached HF model or downloading `BAAI/bge-small-en-v1.5` ~130 MB once) or mount a persistent disk / use `QDRANT_MODE=server`.
- Multi-worker Uvicorn (`--workers > 1`) is incompatible with `QDRANT_MODE=local` because Qdrant's local SQLite store holds an exclusive file lock. Always use `--workers 1` for local Qdrant or switch to `QDRANT_MODE=server`.
