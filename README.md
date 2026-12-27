# FinBase AI Customer Support Assistant

A **policy-aware Hybrid RAG** financial customer-support application built with **FastAPI**, **SQLite**, **Qdrant**, **BM25 (`rank-bm25`)**, **BGE Embeddings**, **LangChain**, **Google Gemini**, and **React + Vite**.

---

## 1. Project Overview & Problem Statement

Customer support in financial services cannot rely on generic LLM answers or naive fixed-size text chunking. The FinBase knowledge base spans six operational policy PDFs containing tables, multi-page FAQ directories, subtle conditions, **6 unresolved internal policy contradictions**, **6 missing table-of-contents sections**, and **corrupted source numerals** (e.g., extracted rupee prefixes `I1,000` and truncated numerals `I5,00,0` / `I1,00,0`).

FinBase Assistant solves this by separating authoritative structured storage (SQLite) from semantic and lexical retrieval (Qdrant + BM25), enforcing deterministic policy validation before **Google Gemini** generates a grounded, cited response.

---

## 2. Key Features

- **Structure-Aware PDF Ingestion (PyMuPDF):** Extracts page boundaries, sections, subsections, table rows, and FAQ items with full file/page provenance (`source_document_id`, `document_code`, `section_number`, `page_number`).
- **Financial Data Integrity & Quarantine:** Normalizes unambiguous rupee prefixes (`I1,000` → `₹1,000`) while quarantining corrupted numerals (`I5,00,0`, `I1,00,0`) with `amount=null` so values are never guessed.
- **Zero-Loss Deduplication:** Collapses 1,829 raw clauses into 326 canonical/unique clauses without merging records that differ in financial amounts, thresholds, conditions, or effective dates.
- **Hybrid Retrieval + Reciprocal Rank Fusion (RRF):** Combines dense `BAAI/bge-small-en-v1.5` vector similarity in Qdrant with financial-token-preserving BM25 via RRF (`k=60`).
- **Deterministic Policy Validation:** Expands contradictory sibling clauses even when only one side hits top-k (`conflict_expansion`), attaches topic-relevant quarantined clauses missed by top-k (`quarantined_lookup`), and warns on missing TOC sections.
- **Grounded Gemini Answers & Verifiable Citations:** Calls `ChatGoogleGenerativeAI` through LangChain with a 14-rule system prompt and constructs citations strictly from retrieved metadata.
- **Modern React Chat UI:** Clean, responsive customer-support interface displaying answer status badges, policy warnings, unresolved conflict cards, and expandable verified source citations.

---

## 3. Technology Stack

| Layer | Technology |
|---|---|
| **Backend Framework** | Python 3.11+ (verified on 3.12), FastAPI, Pydantic v2, pydantic-settings, Uvicorn |
| **Structured Store** | SQLite (WAL mode) + SQLAlchemy 2.x ORM |
| **PDF Ingestion** | PyMuPDF (`pymupdf`) |
| **Embeddings** | Local `BAAI/bge-small-en-v1.5` (384 dims) via `sentence-transformers` & `langchain-huggingface` |
| **Vector Store** | Qdrant (`qdrant-client`, persistent local mode) via `langchain-qdrant` |
| **Lexical Retrieval** | `rank-bm25` (`BM25Okapi`) with custom financial tokenization + SHA-256 verified persistence |
| **LLM Integration** | Google Gemini (`gemini-3.5-flash-lite` default) via `langchain-google-genai` |
| **Frontend** | React 18, Vite 5, JavaScript, plain modular CSS |
| **Testing** | Pytest, FastAPI `TestClient` |

---

## 4. Architecture & End-to-End RAG Workflow

```text
data/raw/*.pdf (6 FinBase Policies)
   │
   ▼  [Phase 2/2.1: scripts/run_ingestion.py]
PyMuPDF Extractor ─► Structure Parser ─► Normalizer & Deduplicator ─► Policy Auditor
   │
   ├──► data/processed/ (extracted_documents.json, sections, tables)
   └──► data/structured/ (policy_records.json, data_quality_issues.json)
          │
          ▼  [Phase 3: scripts/run_indexing.py — Idempotent]
          ├──► SQLite (finbase_policies.db: 6 docs, 1,829 clauses, 1,256 values, 6 conflicts)
          ├──► Qdrant (storage/qdrant/: 326 canonical BGE 384-dim cosine vectors)
          └──► BM25 (storage/bm25_index.json: 326 canonical financial-tokenized docs)

User Question (React UI ─► POST /api/v1/chat)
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
                              LangChain ChatGoogleGenerativeAI (14 Rules)
                                                  │
                                                  ▼
                       ChatResponse (answer, status, citations, warnings, conflicts)
```

---

## 5. Deep-Dive Pipeline Components

- **PDF Ingestion & Chunking Strategy:** Instead of arbitrary token/character splitting (which breaks policy tables and conditions), [parser.py](file:///c:/finbase%20assignment/backend/app/ingestion/parser.py) extracts hierarchical sections/subsections (`152` sections across `152` pages), individual table rows (`rate_row`, `fee_row`, `sla_row`, `limit_row`, `table_row`), and atomic FAQ items (`1,829` clauses total), linked to canonical representatives (`326` unique/canonical clauses).
- **Embedding Model (`BAAI/bge-small-en-v1.5`):** Runs locally on CPU/GPU via `HuggingFaceEmbeddings` with L2 normalization, runtime dimension validation (`384`), and BGE query prefix (`"Represent this sentence for searching relevant passages: "`).
- **SQLite vs. Qdrant:** Qdrant stores lightweight filter metadata and dense vectors for the `326` canonical clauses. SQLite stores every raw and normalized clause, `1,256` extracted financial values, `6` unresolved conflicts, and `189` audit issues.
- **Dense + BM25 + RRF:** `BM25PolicyRetriever` preserves tokens like `T+2`, `UPI`, `APR`, `FOIR`, `GST`, `15G`, `15H`, `2FA`, `SAV-OPS-401`, percentages, and rupee amounts. Fusion computes `sum(1 / (60 + rank))` with deterministic tie-breaking. Optional reranking remains disabled (`NoOpReranker`, `RERANKING_ENABLED=false`).
- **Gemini Generation, Citations & Safety:** [answer_service.py](file:///c:/finbase%20assignment/backend/app/services/answer_service.py) checks empty retrieval first (returning `insufficient_evidence` deterministically), builds `SourceCitation` records strictly from retrieved metadata, and formats conflicts/quarantined warnings into the prompt context. Response `status` (`answered`, `partially_answered`, `insufficient_evidence`, `policy_conflict`, `uncertain_information`) is enforced in Python—not delegated to LLM output.

---

## 6. Evaluation Methodology & Measured Results

Evaluated deterministically via `scripts/run_evaluation.py` against [retrieval_eval_dataset.json](file:///c:/finbase%20assignment/data/evaluation/retrieval_eval_dataset.json) (**48 grounded queries** across 9 categories with graded `nDCG@5` labels `0/1/2`):

| Method | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| **Dense** (`BAAI/bge-small-en-v1.5`) | **0.7848** | 0.8738 | **0.5167** | 0.9132 | **0.7498** |
| **BM25** (`rank-bm25`, financial tokenizer) | 0.7179 | 0.8458 | 0.4667 | **0.9243** | 0.6776 |
| **Hybrid RRF** (`k=60`) | 0.7735 | **0.8887** | 0.5042 | 0.9184 | 0.7258 |

**Analysis:** Hybrid RRF achieves the highest **Recall@10 (`0.8887`)**, while Dense leads **Recall@5 (`0.7848`)**, **Precision@5 (`0.5167`)**, and **nDCG@5 (`0.7498`)**, and BM25 leads **MRR (`0.9243`)**. Exact identifiers (`U69`, `SAV-OPS-401`, `CC-SEC-404`, `FOIR`) favor BM25, while paraphrased queries favor Dense embeddings.

**Policy-Aware Safety Validation (Validated Hybrid Pipeline):**
- Unique unresolved conflicts surfaced: **6 / 6 (1.0000)** (`7 / 7` conflict-query checks)
- Quarantined numeral queries flagged uncertain: **4 / 4 (1.0000)** covering **2 / 2** unique corrupted numerals (`I5,00,0`, `I1,00,0`), including cross-document `EVAL-048`
- All uncertainty-labeled queries: **6 / 6 (1.0000)**
- Missing TOC section warnings emitted: **5 / 5 (1.0000)**

Full breakdown: [retrieval_evaluation_report.md](file:///c:/finbase%20assignment/docs/retrieval_evaluation_report.md).

---

## 7. Folder Structure

```text
finbase assignment/
├── .env.example                 # Backend environment template (no secrets)
├── .gitignore                   # Excludes secrets, caches, node_modules, and runtime binary indexes
├── README.md
├── backend/
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py              # FastAPI app factory, CORS, lifespan, middleware
│   │   ├── api/                 # DI container, router, routes (health, knowledge, retrieval, chat)
│   │   ├── core/                # Settings, logging, custom exceptions
│   │   ├── evaluation/          # IR metrics and evaluation runner
│   │   ├── ingestion/           # PyMuPDF extractor, parser, normalizer, deduplicator, auditor
│   │   ├── models/              # SQLAlchemy ORM & ingestion Pydantic models
│   │   ├── rag/                 # BGE embeddings, BM25, Hybrid RRF, reranker hook, policy validator
│   │   ├── repositories/        # SQLite & Qdrant repositories
│   │   ├── schemas/             # Pydantic v2 API schemas
│   │   └── services/            # Knowledge, Retrieval, and Gemini Answer services
│   └── tests/                   # Automated pytest suite (Phases 1–5)
├── frontend/
│   ├── .env.example             # Frontend Vite API URL template
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       ├── api/chatApi.js       # Backend HTTP client
│       ├── components/          # Header, WelcomeScreen, ChatInput, ChatMessage, CitationsPanel, SafetyAlerts, StatusBadge
│       └── styles/app.css       # Responsive FinTech UI styling
├── data/
│   ├── raw/                     # 6 original FinBase policy PDFs (sample_1.pdf .. sample_6.pdf)
│   ├── processed/               # Extracted documents, sections, and tables JSON
│   ├── structured/              # Policy JSON artifacts & generated SQLite DB
│   └── evaluation/              # Labeled 48-query dataset & measured results JSON
├── docs/                        # Phase architecture, audit, implementation, evaluation, & deployment docs
├── scripts/                     # CLI scripts: run_ingestion.py, run_indexing.py, run_evaluation.py, manual_gemini_check.py
└── storage/                     # Generated local Qdrant collection & BM25 index
```

---

## 8. Setup, Commands & Startup (Windows PowerShell)

Follow this exact order from the repository root (`c:\finbase assignment`):

### Step 1 — Install Backend Dependencies
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### Step 2 — Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set your Gemini API key (never commit `.env`):
- `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) — required for `POST /api/v1/chat` and `ENVIRONMENT=production`
- `GEMINI_MODEL` — defaults to `gemini-3.5-flash-lite` (`GEMINI_TEMPERATURE=0.0`, `GEMINI_TIMEOUT_SECONDS=30.0`, `GEMINI_MAX_RETRIES=2`)
- `QDRANT_MODE=local`, `QDRANT_LOCAL_PATH=storage/qdrant`, `QDRANT_COLLECTION_NAME=finbase_policy_clauses`
- `SQLITE_DB_PATH=data/structured/finbase_policies.db`, `BM25_INDEX_PATH=storage/bm25_index.json`
- `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIMENSION=384`, `DENSE_TOP_K=20`, `BM25_TOP_K=20`, `RETRIEVAL_TOP_K=5`, `RRF_K=60`, `RERANKING_ENABLED=false`
- `CORS_ORIGINS=["http://localhost:5173","http://127.0.0.1:5173"]`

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

## 9. Production Deployment (Render + Vercel)

The project is deployment-ready for **Render Web Service** (FastAPI + SQLite + local Qdrant + BM25 on a persistent disk) and **Vercel** (React/Vite static frontend).

### Persistent Storage Design (`PERSISTENT_STORAGE_DIR`)
- Setting `PERSISTENT_STORAGE_DIR=/var/data` (Render's mounted disk path) automatically redirects runtime stores (`SQLITE_DB_PATH`, `QDRANT_LOCAL_PATH`, `BM25_INDEX_PATH`) under `/var/data/`, while source PDFs (`data/raw/`) and Phase 2.1 JSON artifacts (`data/processed/`, `data/structured/*.json`) continue loading from the repository root.
- When `ENVIRONMENT=production`, FastAPI validates at startup that SQLite, Qdrant, and BM25 exist and are non-empty, failing fast with an actionable `ConfigurationError` rather than serving an empty knowledge base.
- `scripts/run_indexing.py --if-missing` skips embedding generation in milliseconds once the persistent disk is initialized, while automatically seeding and indexing on first boot if the disk is empty.

### Backend Setup — Render Web Service
- **Root Directory:** `.` *(repository root so `backend/`, `data/`, and `scripts/` are accessible)*
- **Runtime:** Python `3.12.10` (pinned via `.python-version`)
- **Persistent Disk:** Attach a Render Disk mounted at `/var/data` (recommended >= `1 GB` for SQLite + Qdrant + BM25; `--workers 1` is required because local Qdrant uses an exclusive file lock)
- **Instance Sizing Note:** `sentence-transformers` + `torch` + `BAAI/bge-small-en-v1.5` typically requires >= `2 GB` RAM (`Standard` plan or higher); Render's `512 MB` free instance is generally insufficient for PyTorch + BGE inference.
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
  ```
- **Start Command:**
  ```bash
  python scripts/run_indexing.py --if-missing && uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT --workers 1
  ```
- **Health Check Path:** `/health`
- **Render Environment Variables:**
  - `ENVIRONMENT=production`
  - `GOOGLE_API_KEY=<your-gemini-api-key>` *(or `GEMINI_API_KEY`)*
  - `GEMINI_MODEL=gemini-3.5-flash-lite`
  - `PERSISTENT_STORAGE_DIR=/var/data`
  - `QDRANT_MODE=local`
  - `CORS_ORIGINS=https://<your-vercel-app>.vercel.app` *(comma-separated or JSON list; never commit secrets)*

### Frontend Setup — Vercel
- **Root Directory:** `frontend`
- **Framework Preset:** `Vite`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Vercel Environment Variables:**
  - `VITE_API_BASE_URL=https://<your-render-service>.onrender.com` *(never expose Gemini or backend keys in Vite env vars)*

### Oracle Cloud Always Free Docker Deployment (Ampere A1 ARM64 — ₹0/month)
For zero-cost full-stack self-hosting on an **Oracle Cloud Ampere A1 Ubuntu ARM64 VM** using Docker Compose + Nginx + Certbot HTTPS + host persistent storage (`/opt/finbase/data`):
```bash
git clone https://github.com/abhishek-salunkergb/finbase-customer-support-assistant.git
cd finbase-customer-support-assistant
bash deploy/setup.sh
cp deploy/.env.production.example .env   # set GOOGLE_API_KEY and CORS_ORIGINS
bash deploy/deploy.sh
# Optional once domain DNS points to VM:
bash deploy/enable_https.sh <your-domain> <your-email>
```
Full step-by-step instructions (OCI VCN ports, ARM64 configuration, backups via `deploy/backup.sh`, and TLS setup): [Oracle Cloud Deployment Guide](file:///c:/finbase%20assignment/docs/oracle_cloud_deployment.md).

---

## 10. API Endpoints & Evaluation Commands

| Method & Path | Purpose |
|---|---|
| `GET /health` | Lightweight service, config, and Gemini key status check |
| `POST /api/v1/chat` | Grounded customer-support Q&A (`{"question": "...", "top_k": 5}`) |
| `POST /api/v1/chat/stream` | SSE progressive streaming Q&A + final citations, warnings & 3 follow-ups |
| `POST /api/v1/retrieval/search` | Raw policy-validated Dense + BM25 + RRF search |
| `GET /api/v1/knowledge/health` | SQLite, Qdrant, BGE embedding, and BM25 readiness |
| `POST /api/v1/knowledge/index` | Trigger idempotent indexing (`409` if already running) |
| `GET /api/v1/knowledge/documents` | List all 6 indexed documents and clause counts |
| `GET /api/v1/knowledge/documents/{document_id}` | Detailed document metadata, clause breakdown, and conflicts |
| `GET /api/v1/knowledge/clauses/{clause_id}` | Full clause provenance, normalized/quarantined values, and conflicts |

Run retrieval evaluation:
```powershell
.\backend\.venv\Scripts\python.exe scripts\run_evaluation.py
```

Optional live Gemini check (requires `GOOGLE_API_KEY` or `GEMINI_API_KEY` in `.env`):
```powershell
.\backend\.venv\Scripts\python.exe scripts\manual_gemini_check.py
```

---

## 11. Automated Testing & Technical Docs

- **Backend tests (offline, Gemini mocked cleanly for `/api/v1/chat`):**
  ```powershell
  cd backend
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Frontend production build:**
  ```powershell
  cd frontend
  npm run build
  ```
- **Additional Documentation:**
  - [System Architecture](file:///c:/finbase%20assignment/docs/architecture.md)
  - [Data Quality Report](file:///c:/finbase%20assignment/docs/data_quality_report.md)
  - [Retrieval Evaluation Report](file:///c:/finbase%20assignment/docs/retrieval_evaluation_report.md)
  - [Deployment Plan](file:///c:/finbase%20assignment/docs/deployment_plan.md)
  - [Oracle Cloud Deployment Guide](file:///c:/finbase%20assignment/docs/oracle_cloud_deployment.md)

---

## 12. Known Limitations & Future Improvements

- **Live Gemini API Verification:** Automated CI tests mock `ChatGoogleGenerativeAI`; running `scripts/manual_gemini_check.py` with a live API key is still needed once credentials are provisioned.
- **Browser UI Inspection:** Automated headless browser verification (`chrome-devtools-mcp`) could not run under Node `v20.17.0` (`>= 20.19.0` required); full interactive browser testing on Node `20.19+` is recommended.
- **Future Improvements:** Benchmark an optional cross-encoder reranker via `BaseReranker`, expand table-column extraction heuristics for headerless continuation fragments, and configure managed Qdrant Server/Cloud persistence when moving to stateless multi-worker cloud hosting (see [deployment_plan.md](file:///c:/finbase%20assignment/docs/deployment_plan.md)).
