# FinBase AI Customer Support Assistant — Architecture

FinBase Customer Support Assistant is a policy-aware Hybrid RAG application built to answer customer questions over six operational banking policy PDFs without silently hiding contradictions, missing sections, or corrupted numerical values.

## End-to-End Architecture

```mermaid
flowchart TD
    PDFs["1. Document Ingestion (data/raw/*.pdf via PyMuPDF)"]
    Preprocess["2. Preprocessing (Currency normalization, quarantine, deduplication)"]
    Chunking["3. Structure-Aware Chunking (Sections, table rows, FAQs -> 326 canonical clauses)"]
    SQLite["Structured Store (SQLite: documents, clauses, financial values, 6 conflicts)"]
    Embed["4. Embeddings (OpenAI text-embedding-3-small, 1536 dims)"]
    Qdrant["5. Vector Database (Qdrant local persistent/runtime mode)"]
    BM25["Lexical Index (BM25Okapi with financial tokenizer)"]
    React["9. React + Vite on Vercel (Chat UI, SSE tokens, Sources, Warnings)"]
    FastAPI["8. FastAPI on Render Docker (/health, /api/v1/chat, /api/v1/chat/stream)"]
    Retrieval["6. Hybrid Retrieval & Policy Validation (Dense + BM25 + RRF + Validator)"]
    LLM["7. Grounded LLM (OpenAI gpt-4o-mini via LangChain ChatOpenAI)"]

    PDFs --> Preprocess --> Chunking --> SQLite
    SQLite --> Embed --> Qdrant
    SQLite --> BM25

    React -->|"HTTP / SSE"| FastAPI
    FastAPI --> Retrieval
    Qdrant --> Retrieval
    BM25 --> Retrieval
    SQLite --> Retrieval
    Retrieval -->|"Top clauses, conflicts, warnings"| LLM
    LLM -->|"Grounded answer + follow-ups"| FastAPI
    FastAPI -->|"Citations, status, streamed text"| React
```

## How Each Stage Works

1. **Document Ingestion (`backend/app/ingestion/pdf_extractor.py`)**
   - Reads the six FinBase policy PDFs (`sample_1.pdf` through `sample_6.pdf`) page by page using PyMuPDF, mapping document codes, effective dates, issuing authorities, tables, and page numbers.

2. **Preprocessing (`backend/app/ingestion/normalizer.py`, `deduplicator.py`, `auditor.py`)**
   - Fixes unambiguous extracted rupee prefixes (`I1,000` -> `₹1,000`) while preserving original text.
   - Quarantines truncated numerals (`I5,00,0` in Savings and `I1,00,0` in Personal Loans) with `amount = None` so they are never guessed.
   - Collapses exact and near-duplicate boilerplate across FAQs and sections (`1,829` raw clauses down to `326` canonical clauses) without merging entries that have different amounts, conditions, or dates, and logs `6` unresolved policy conflicts plus `6` missing TOC sections.

3. **Structure-Aware Chunking (`backend/app/ingestion/parser.py`, `backend/app/repositories/policy_db.py`)**
   - Instead of splitting by fixed character count and overlap (which cuts across rate tables and conditions), the parser keeps logical units intact: policy sections, individual table rows, and FAQ items.
   - Canonical clauses, extracted financial values, policy conflicts, and audit issues are persisted in SQLite (`data/structured/finbase_policies.db`) via `PolicyDatabaseRepository`.

4. **Embeddings (`backend/app/rag/embeddings.py`)**
   - Generates L2-normalized 1536-dimensional vectors in batches via OpenAI `text-embedding-3-small` (`OpenAIEmbeddings` via `langchain-openai`) with runtime dimension checking and zero local PyTorch/ML RAM overhead.

5. **Vector Database & Lexical Index (`backend/app/repositories/qdrant_store.py`, `backend/app/rag/bm25.py`)**
   - **Qdrant:** Stores vectors and filterable clause metadata for the `326` canonical clauses in local persistent mode (`storage/qdrant/`).
   - **BM25:** Maintains a parallel `BM25Okapi` index (`storage/bm25_index.json`) with tokenization tailored for banking codes (`CC-SEC-404`, `SAV-OPS-401`, `U69`), percentages, `T+2`, `2FA`, and currency amounts.
   - `scripts/run_indexing.py --if-missing` initializes SQLite, Qdrant, and BM25 once if missing and skips in milliseconds on subsequent restarts.

6. **Hybrid Retrieval & Policy Validation (`backend/app/rag/hybrid.py`, `backend/app/rag/validator.py`, `backend/app/services/answer_service.py`)**
   - Runs dense Qdrant search (`top_k=20`) and BM25 search (`top_k=20`), combines rankings with Reciprocal Rank Fusion (`rrf_k=60`), and passes fused candidates through `NoOpReranker` (`RERANKING_ENABLED=false`).
   - `PolicyEvidenceValidator` hydrates full clause records from SQLite, expands missing sides of active conflicts (`conflict_expansion`), retrieves topic-matched quarantined clauses even if missed by top-k (`quarantined_lookup`), and flags missing TOC sections.
   - Before prompting the LLM, `AnswerService` filters out clear out-of-scope questions (`is_out_of_scope_retrieval`), narrows results to explicitly targeted product documents when no cross-document comparison is requested, expands incomplete sections (`_expand_section_completeness`), and drops off-topic conflicts.

7. **Grounded LLM Generation (`backend/app/services/answer_service.py`)**
   - Sends only retrieved clauses, active conflict pairs, and safety warnings to OpenAI (`gpt-4o-mini` via `ChatOpenAI`).
   - Enforces response status deterministically in Python (`answered`, `partially_answered`, `policy_conflict`, `uncertain_information`, or `insufficient_evidence`), filters citations strictly to used clauses + quarantined/cited-conflict provenance, and generates up to 3 follow-up questions.

8. **FastAPI Backend on Render Docker (`backend/app/main.py`, `backend/app/api/routes/`, `backend/Dockerfile`)**
   - Packaged via `backend/Dockerfile` (`python:3.12-slim`, zero local PyTorch/ML weights) and launched by `deploy/entrypoint.sh` (`scripts/run_indexing.py --if-missing` + single-worker `uvicorn` bound to `0.0.0.0:${PORT:-8000}`).
   - Uses `PERSISTENT_STORAGE_DIR=/tmp/finbase_data` for SQLite, local Qdrant, and BM25 on Render Free's ephemeral filesystem, reconstructing indexes once on cold starts from bundled JSON policy artifacts.
   - Exposes `GET /health`, `POST /api/v1/chat`, `POST /api/v1/chat/stream` (Server-Sent Events), `POST /api/v1/retrieval/search`, and `/api/v1/knowledge/*` with structured JSON logging and `CORS_ORIGINS` enforcement.
   - In `ENVIRONMENT=production`, startup checks fail fast if SQLite, Qdrant, or BM25 indexes are missing.

9. **React + Vite Frontend on Vercel (`frontend/src/`)**
   - Built statically (`npm run build` → `dist/`) and deployed on Vercel Free, consuming the Render backend API via `VITE_API_BASE_URL` in `frontend/src/api/chatApi.js`.
   - Renders streamed Markdown answers, status badges, policy conflict/warning banners, grouped expandable source citations, and clickable follow-up suggestions.

## Deployed Architecture & Free-Tier Considerations

- **Frontend (`Vercel Free`):** `https://finbase-customer-support-assistant-inky.vercel.app` (Root Directory: `frontend`, Build Command: `npm run build`, Output Directory: `dist`, env var `VITE_API_BASE_URL`).
- **Backend (`Render Free`):** `https://finbase-customer-support-assistant-yrex.onrender.com` (Runtime: `Docker`, Root Directory: `.`, Dockerfile Path: `backend/Dockerfile`, Health Check: `/health`, single worker, env vars `OPENAI_API_KEY`, `ENVIRONMENT=production`, `PERSISTENT_STORAGE_DIR=/tmp/finbase_data`, `CORS_ORIGINS`).
- **Operational Trade-offs:** Render Free spins down after inactivity (cold-start latency) and does not provide persistent disk storage across container recycles, so `deploy/entrypoint.sh` rebuilds SQLite, Qdrant (`1536`-d OpenAI embeddings), and BM25 once per cold start from tracked policy JSONs (`data/processed/`, `data/structured/`).
