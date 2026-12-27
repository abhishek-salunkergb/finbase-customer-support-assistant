# FinBase AI Customer Support Assistant

A **policy-aware Hybrid RAG** financial customer-support application built with **FastAPI**, **SQLite**, **Qdrant**, **BM25 (`rank-bm25`)**, **OpenAI (`text-embedding-3-small` + `gpt-4o-mini`)**, **LangChain**, and **React + Vite**.

- **Live Frontend (Vercel):** https://finbase-customer-support-assistant-inky.vercel.app
- **Live Backend API (Render):** https://finbase-customer-support-assistant-yrex.onrender.com
- **Interactive API Docs (Swagger):** https://finbase-customer-support-assistant-yrex.onrender.com/docs

---

## 1. Project Overview & Problem Statement

Customer support in financial services cannot rely on generic LLM answers or naive fixed-size text chunking. The FinBase knowledge base spans six operational policy PDFs containing tables, multi-page FAQ directories, subtle conditions, **6 unresolved internal policy contradictions**, **6 missing table-of-contents sections**, and **corrupted source numerals** (e.g., extracted rupee prefixes `I1,000` and truncated numerals `I5,00,0` / `I1,00,0`).

FinBase Assistant solves this by separating authoritative structured storage (SQLite) from semantic and lexical retrieval (Qdrant + BM25), enforcing deterministic policy validation before **OpenAI `gpt-4o-mini`** generates a grounded, cited response.

---

## 2. Key Features

- **Structure-Aware PDF Ingestion (PyMuPDF):** Extracts page boundaries, sections, subsections, table rows, and FAQ items with full file/page provenance (`source_document_id`, `document_code`, `section_number`, `page_number`).
- **Financial Data Integrity & Quarantine:** Normalizes unambiguous rupee prefixes (`I1,000` → `₹1,000`) while quarantining corrupted numerals (`I5,00,0`, `I1,00,0`) with `amount=null` so values are never guessed.
- **Zero-Loss Deduplication:** Collapses 1,829 raw clauses into 326 canonical/unique clauses without merging records that differ in financial amounts, thresholds, conditions, or effective dates.
- **Hybrid Retrieval + Reciprocal Rank Fusion (RRF):** Combines dense `text-embedding-3-small` vector similarity in Qdrant with financial-token-preserving BM25 via RRF (`k=60`).
- **Deterministic Policy Validation:** Expands contradictory sibling clauses even when only one side hits top-k (`conflict_expansion`), attaches topic-relevant quarantined clauses missed by top-k (`quarantined_lookup`), and warns on missing TOC sections.
- **Grounded OpenAI Answers & Verifiable Citations:** Calls `ChatOpenAI` through LangChain with a 14-rule system prompt and constructs citations strictly from retrieved metadata.
- **Modern React Chat UI:** Clean, responsive customer-support interface with real-time SSE streaming, answer status badges, policy warnings, unresolved conflict cards, grouped expandable source citations, and contextual follow-up suggestions.

---

## 3. Technology Stack

| Layer | Technology |
|---|---|
| **Backend Framework** | Python 3.11+ (verified on 3.12), FastAPI, Pydantic v2, pydantic-settings, Uvicorn |
| **Structured Store** | SQLite (WAL mode) + SQLAlchemy 2.x ORM |
| **PDF Ingestion** | PyMuPDF (`pymupdf`) |
| **Embeddings** | OpenAI `text-embedding-3-small` (1536 dims) via `langchain-openai` |
| **Vector Store** | Qdrant (`qdrant-client`, persistent/runtime local mode) via `langchain-qdrant` |
| **Lexical Retrieval** | `rank-bm25` (`BM25Okapi`) with custom financial tokenization + SHA-256 verified persistence |
| **LLM Integration** | OpenAI (`gpt-4o-mini` default) via `langchain-openai` |
| **Frontend** | React 18, Vite 5, JavaScript, plain modular CSS |
| **Evaluation** | Real-pipeline evaluation runner (`backend/evaluation/evaluate.py`) |

---

## 4. Architecture & End-to-End RAG Workflow

```text
data/raw/*.pdf (6 FinBase Policies)
   │
   ▼  [PDF Ingestion: scripts/run_ingestion.py]
PyMuPDF Extractor ─► Structure Parser ─► Normalizer & Deduplicator ─► Policy Auditor
   │
   ├──► data/processed/ (extracted_documents.json, sections, tables)
   └──► data/structured/ (policy_records.json, data_quality_issues.json)
          │
          ▼  [Knowledge Indexing: scripts/run_indexing.py — Idempotent]
          ├──► SQLite (finbase_policies.db: 6 docs, 1,829 clauses, 1,256 values, 6 conflicts)
          ├──► Qdrant (storage/qdrant/: 326 canonical 1536-dim cosine vectors)
          └──► BM25 (storage/bm25_index.json: 326 canonical financial-tokenized docs)

User Question (React UI ─► POST /api/v1/chat or POST /api/v1/chat/stream)
   │
   ├──► Dense Qdrant Search (top 20) ──┐
   └──► BM25 Keyword Search (top 20) ──┴──► Reciprocal Rank Fusion (k=60)
                                                  │
                                                  ▼
                                      PolicyEvidenceValidator (SQLite)
                                       ├── Conflict sibling expansion
                                       ├── Quarantined numeral lookup
                                       └── Missing TOC section warnings
                                                  │
                                                  ▼
                              LangChain ChatOpenAI (gpt-4o-mini, 14 Rules)
                                                  │
                                                  ▼
                       Response / SSE Stream (answer, status, citations, warnings, follow-ups)
```

---

## 5. Deep-Dive Pipeline Components

- **PDF Ingestion & Chunking Strategy:** Instead of arbitrary token/character splitting (which breaks policy tables and conditions), [parser.py](backend/app/ingestion/parser.py) extracts hierarchical sections/subsections (`152` sections across `152` pages), individual table rows (`rate_row`, `fee_row`, `sla_row`, `limit_row`, `table_row`), and atomic FAQ items (`1,829` clauses total), linked to canonical representatives (`326` unique/canonical clauses).
- **Embedding Model (`text-embedding-3-small`):** Generates L2-normalized 1536-dimensional vectors via `OpenAIEmbeddings` with batched indexing (`batch_size=100`) and zero local PyTorch weight downloads or RAM overhead.
- **SQLite vs. Qdrant:** Qdrant stores lightweight filter metadata and dense vectors for the `326` canonical clauses. SQLite stores every raw and normalized clause, `1,256` extracted financial values, `6` unresolved conflicts, and `189` audit issues.
- **Dense + BM25 + RRF:** `BM25PolicyRetriever` preserves tokens like `T+2`, `UPI`, `APR`, `FOIR`, `GST`, `15G`, `15H`, `2FA`, `SAV-OPS-401`, percentages, and rupee amounts. Fusion computes `sum(1 / (60 + rank))` with deterministic tie-breaking. Optional reranking remains disabled (`NoOpReranker`, `RERANKING_ENABLED=false`).
- **OpenAI Generation, Citations & Safety:** [answer_service.py](backend/app/services/answer_service.py) checks empty retrieval first (returning `insufficient_evidence` deterministically), builds `SourceCitation` records strictly from retrieved metadata, and formats conflicts/quarantined warnings into the prompt context. Response `status` (`answered`, `partially_answered`, `insufficient_evidence`, `policy_conflict`, `uncertain_information`) is enforced in Python—not delegated to LLM output.

---

## 6. Evaluation

`backend/evaluation/evaluate.py` runs the real hybrid retrieval + policy validation pipeline (and OpenAI answer generation when `OPENAI_API_KEY` is configured) against [test_questions.json](backend/evaluation/test_questions.json), reporting retrieved clauses, RRF scores, active conflicts, warnings, and citations without hardcoded or mocked results:

```powershell
# Run retrieval + OpenAI answer evaluation (uses .env API key if configured)
.\backend\.venv\Scripts\python.exe backend\evaluation\evaluate.py

# Run retrieval + policy-validation checks offline without OpenAI API calls
.\backend\.venv\Scripts\python.exe backend\evaluation\evaluate.py --retrieval-only
```

---

## 7. Folder Structure

```text
finbase-customer-support-assistant/
├── .dockerignore                # Excludes dev files, evaluation, and local caches from Docker builds
├── .env.example                 # Backend local environment template (no secrets)
├── .gitattributes               # Enforces LF line endings for shell/Nginx deployment files
├── .gitignore                   # Excludes secrets, virtualenvs, node_modules, and runtime indexes
├── docker-compose.yml           # Orchestrates FastAPI backend + Nginx frontend with persistent storage
├── README.md
├── backend/
│   ├── Dockerfile               # ARM64/x86_64 Python 3.12 production container image
│   ├── requirements.txt
│   ├── evaluation/
│   │   ├── evaluate.py          # Real-pipeline evaluation runner
│   │   └── test_questions.json  # Policy, conflict, quarantine, missing-section, and OOS questions
│   └── app/
│       ├── main.py              # FastAPI app factory, CORS, lifespan, middleware
│       ├── api/                 # DI container, router, routes (health, knowledge, retrieval, chat)
│       ├── core/                # Settings, logging, custom exceptions
│       ├── ingestion/           # PyMuPDF extractor, parser, normalizer, deduplicator, auditor
│       ├── models/              # SQLAlchemy ORM & ingestion Pydantic models
│       ├── rag/                 # OpenAI embeddings, BM25, Hybrid RRF, reranker hook, policy validator
│       ├── repositories/        # SQLite & Qdrant repositories
│       ├── schemas/             # Pydantic v2 API schemas
│       └── services/            # Knowledge, Retrieval, and OpenAI Answer services
├── frontend/
│   ├── .env.example             # Frontend Vite API URL template
│   ├── Dockerfile               # Multi-stage Vite build -> lightweight Nginx 1.27 Alpine image
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       ├── api/chatApi.js       # Backend HTTP & SSE streaming client
│       ├── components/          # Header, WelcomeScreen, ChatInput, ChatMessage, CitationsPanel, MarkdownContent, SafetyAlerts, StatusBadge
│       └── styles/app.css       # Responsive FinTech UI styling
├── deploy/
│   ├── .env.production.example  # Production environment template (Render / container runtime)
│   ├── entrypoint.sh            # Runs idempotent --if-missing indexing before Uvicorn startup
│   ├── setup.sh                 # Ubuntu ARM64 host setup (Docker, Certbot, swap, UFW/iptables)
│   ├── deploy.sh                # Production build & health-verified startup script
│   ├── enable_https.sh          # Automated Let's Encrypt HTTPS setup
│   ├── backup.sh                # Consistent SQLite + persistent storage backup script
│   └── nginx/                   # HTTP & HTTPS SSE-ready Nginx reverse proxy configs
├── docs/
│   ├── architecture.md          # Mermaid pipeline diagram, component & deployment architecture
│   └── evaluation-results.md    # Historical BGE/Gemini retrieval benchmarks & post-audit findings
├── data/
│   ├── raw/                     # 6 original FinBase policy PDFs (sample_1.pdf .. sample_6.pdf)
│   ├── processed/               # Extracted documents, sections, and tables JSON
│   └── structured/              # Policy JSON artifacts & generated SQLite DB
├── scripts/
│   ├── run_indexing.py          # Seeds SQLite + builds Qdrant & BM25 indexes (used by Docker entrypoint)
│   └── run_ingestion.py         # Optional PDF re-ingestion CLI
└── storage/
    └── qdrant/                  # Generated local Qdrant collection & BM25 index (storage/bm25_index.json)
```

---

## 8. Setup, Commands & Startup (Windows PowerShell)

Follow this exact order from the repository root:

### Step 1 — Install Backend Dependencies
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### Step 2 — Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set your OpenAI API key (never commit `.env`):
- `OPENAI_API_KEY` — required for embeddings, `POST /api/v1/chat`, and `ENVIRONMENT=production` (note: OpenAI API usage may incur charges)
- `OPENAI_MODEL` — defaults to `gpt-4o-mini` (`OPENAI_TEMPERATURE=0.0`, `OPENAI_TIMEOUT_SECONDS=30.0`, `OPENAI_MAX_RETRIES=2`)
- `QDRANT_MODE=local`, `QDRANT_LOCAL_PATH=storage/qdrant`, `QDRANT_COLLECTION_NAME=finbase_policy_clauses`
- `SQLITE_DB_PATH=data/structured/finbase_policies.db`, `BM25_INDEX_PATH=storage/bm25_index.json`
- `EMBEDDING_MODEL=text-embedding-3-small`, `EMBEDDING_DIMENSION=1536`, `DENSE_TOP_K=20`, `BM25_TOP_K=20`, `RETRIEVAL_TOP_K=5`, `RRF_K=60`, `RERANKING_ENABLED=false`
- `CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`

### Step 3 — Run PDF Ingestion *(only if `data/processed/` & `data/structured/*.json` are absent or need regeneration)*
```powershell
.\backend\.venv\Scripts\python.exe scripts\run_ingestion.py
```

### Step 4 — Build SQLite, Qdrant & BM25 Indexes *(only if indexes are absent or need rebuild)*
```powershell
.\backend\.venv\Scripts\python.exe scripts\run_indexing.py
# Or rebuild Qdrant from scratch after schema/model updates:
# .\backend\.venv\Scripts\python.exe scripts\run_indexing.py --rebuild
```

### Step 5 — Start FastAPI Backend (Terminal 1)
```powershell
.\backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
Interactive OpenAPI Swagger docs: `http://127.0.0.1:8000/docs`

### Step 6 — Install Frontend Dependencies & Configure `.env` (Terminal 2)
```powershell
cd frontend
npm install
Copy-Item .env.example .env
```
Frontend `.env`: `VITE_API_BASE_URL=http://localhost:8000`

### Step 7 — Start Vite Development Server (Terminal 2)
```powershell
npm run dev
```
Open `http://localhost:5173`.

---

## 9. Production Deployment (Render Free + Vercel Free)

The application is deployed using **Render Free** (Docker Web Service, `512 MB` RAM, ephemeral filesystem) for the FastAPI backend and **Vercel Free** (Vite SPA) for the React frontend:

- **Frontend (Vercel Free):** https://finbase-customer-support-assistant-inky.vercel.app
  - Root Directory: `frontend` | Framework: `Vite` | Build Command: `npm run build` | Output Directory: `dist`
  - Environment Variable: `VITE_API_BASE_URL=https://finbase-customer-support-assistant-yrex.onrender.com`
- **Backend (Render Free Docker):** https://finbase-customer-support-assistant-yrex.onrender.com ([API Docs](https://finbase-customer-support-assistant-yrex.onrender.com/docs), [`/health`](https://finbase-customer-support-assistant-yrex.onrender.com/health))
  - Runtime: `Docker` | Root Directory: `.` | Dockerfile Path: `backend/Dockerfile` | Health Check Path: `/health`
  - Entrypoint (`deploy/entrypoint.sh`): runs `python scripts/run_indexing.py --if-missing` before launching Uvicorn with `--workers 1` on `0.0.0.0:${PORT:-8000}`
  - Environment Variables: `OPENAI_API_KEY`, `ENVIRONMENT=production`, `PERSISTENT_STORAGE_DIR=/tmp/finbase_data`, and `CORS_ORIGINS=https://finbase-customer-support-assistant-inky.vercel.app`
- **Free-Tier Runtime Behavior & Limitations:**
  - **Render cold starts:** Render Free services spin down after inactivity, so the first request after sleep incurs container wake-up latency.
  - **Ephemeral filesystem (`/tmp/finbase_data`):** Because Render Free has no persistent disk, container restarts or replacements trigger `scripts/run_indexing.py --if-missing` once at boot to reconstruct SQLite, local Qdrant (`326` `text-embedding-3-small` vectors), and BM25 from the bundled JSON policy artifacts (`data/processed/extracted_documents.json`, `data/structured/policy_records.json`, `data/structured/data_quality_issues.json`), then subsequent warm restarts skip re-indexing.
  - **Single-worker lock:** Local Qdrant uses `--workers 1` due to exclusive local file locking.
  - **OpenAI API usage:** Hosting is on free tiers, while OpenAI API calls (`text-embedding-3-small` and `gpt-4o-mini`) may incur OpenAI usage charges.

*(Docker Compose and Nginx configuration in `deploy/` remain available for self-hosted VM deployments.)*

---

## 10. API Endpoints & Build Commands

| Method & Path | Purpose |
|---|---|
| `GET /health` | Lightweight service, config, and OpenAI key status check |
| `POST /api/v1/chat` | Grounded customer-support Q&A (`{"question": "...", "top_k": 5}`) |
| `POST /api/v1/chat/stream` | SSE progressive streaming Q&A + final citations, warnings & 3 follow-ups |
| `POST /api/v1/retrieval/search` | Raw policy-validated Dense + BM25 + RRF search |
| `GET /api/v1/knowledge/health` | SQLite, Qdrant, OpenAI embedding, and BM25 readiness |
| `POST /api/v1/knowledge/index` | Trigger idempotent indexing (`409` if already running) |
| `GET /api/v1/knowledge/documents` | List all 6 indexed documents and clause counts |
| `GET /api/v1/knowledge/documents/{document_id}` | Detailed document metadata, clause breakdown, and conflicts |
| `GET /api/v1/knowledge/clauses/{clause_id}` | Full clause provenance, normalized/quarantined values, and conflicts |

Run RAG evaluation and frontend build:
```powershell
.\backend\.venv\Scripts\python.exe backend\evaluation\evaluate.py
cd frontend
npm run build
```

---

## 11. Documentation

- [System Architecture](docs/architecture.md) — Mermaid pipeline diagram and component walkthrough.
- [Evaluation Results](docs/evaluation-results.md) — Historical BGE/Gemini retrieval benchmarks (`Precision@K`, `Recall@K`, `MRR`), post-test fixes, and known limitations.

---

## 12. Final Project Deliverables

| Capability | Implementation & Verification Status | Notes / Incomplete Items |
|---|---|---|
| Six financial documents indexed | Implemented & verified (`sample_1.pdf`–`sample_6.pdf`, `1,829` raw → `326` canonical clauses in SQLite, Qdrant & BM25) | Complete; re-verified idempotently via `scripts/run_indexing.py --if-missing` |
| Semantic retrieval | Implemented & verified (OpenAI `text-embedding-3-small` 1536-d vectors in Qdrant + BM25 + RRF fusion) | `NoOpReranker` kept (`RERANKING_ENABLED=false`); no cross-encoder benchmarked |
| LLM-generated financial answers | Implemented & verified (`gpt-4o-mini` via `langchain-openai`) | Requires valid `OPENAI_API_KEY` at runtime (paid API usage may apply) |
| Citations linking to PDFs & sections | Implemented & verified (`[1]`, `[2]` inline markers mapped to `document_code`, `section_number`, `page_number`, `clause_id`) | Citation numbering & clause provenance `49/49` on baseline run; tighter retention verified on targeted queries |
| Follow-up question handling | Implemented (`POST /api/v1/chat` & `/chat/stream` return up to 3 grounded follow-ups using `conversation_context`) | Session-scoped follow-ups; no persistent chat database by design |
| Safe abstention for unsupported queries | Implemented & verified (`insufficient_evidence` with `0` citations on out-of-scope queries; conflict/quarantine/missing-section disclosures) | Checked via `EVAL-049`, `7/7` conflicts, `4/4` quarantined numerals, and `5/5` missing sections |
| RAG evaluation results | Implemented & verified across `49` questions in `backend/evaluation/evaluate.py` & [Evaluation Results](docs/evaluation-results.md) | Measures IR metrics & deterministic fact/citation checks; no LLM-as-judge semantic score |
| React interface | Implemented & Vite build verified (`frontend/src/` with SSE token streaming, citations, warnings, and follow-up buttons) | Interactive desktop/mobile UI tested locally; Vite build runs clean |
| Deployment | Deployed on **Vercel Free** (`frontend`) + **Render Free** (`backend/Dockerfile`) | Render Free sleeps on inactivity and rebuilds `/tmp/finbase_data` indexes once on cold starts |
| Reproducible source code | Implemented (`scripts/run_ingestion.py`, `scripts/run_indexing.py`, `backend/requirements.txt`, `frontend/package-lock.json`, [System Architecture](docs/architecture.md)) | Clean working repo ready for reproduction |

---

## 13. Assignment Evaluation Priorities

| Criterion | Weight |
|---|---:|
| RAG quality and answer accuracy | 25% |
| Retrieval and evaluation strategy | 20% |
| AI/ML understanding | 15% |
| System design and architecture | 15% |
| Code quality | 10% |
| Documentation and explanation | 10% |
| UI/UX and usability | 5% |

Retrieval quality, verifiable citation mapping, measured evaluation, and hallucination prevention are the core engineering priorities in this codebase—reflected in separating structured SQLite policy records from semantic Qdrant/BM25 retrieval, quarantining ambiguous numerals instead of guessing, surfacing policy conflicts, and validating citations against retrieved clauses.

---

## 14. Final Submission Links

- **GitHub repository:** https://github.com/abhishek-salunkergb/finbase-customer-support-assistant
- **Live Frontend (Vercel):** https://finbase-customer-support-assistant-inky.vercel.app
- **Live Backend API (Render):** https://finbase-customer-support-assistant-yrex.onrender.com ([Swagger Docs](https://finbase-customer-support-assistant-yrex.onrender.com/docs))
- **Five-minute explanation video:** [Add after the video is created]

---

## 15. Future Improvements

- Benchmark an optional cross-encoder reranker via `BaseReranker` (`backend/app/rag/reranker.py`).
- Expand table-column extraction heuristics for headerless cross-page table continuations.
- Configure external Qdrant Server (`QDRANT_MODE=server`) for multi-worker horizontal API scaling.
