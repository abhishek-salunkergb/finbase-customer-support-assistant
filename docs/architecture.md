# FinBase Customer Support Assistant — Architecture

## 1. System Overview

FinBase uses a **policy-aware Hybrid RAG** architecture designed for financial customer support where contradicting terms, missing tables, and corrupted source numerals must be surfaced transparently rather than guessed.

```text
React + Vite Frontend (frontend/src/)
   │  GET /health, POST /api/v1/chat
   ▼
FastAPI Backend (backend/app/main.py)
   ├── Knowledge API (/api/v1/knowledge/*)  ──► KnowledgeService
   ├── Retrieval API (/api/v1/retrieval/search) ─► RetrievalService
   └── Chat API (/api/v1/chat) ─────────────────► AnswerService (LangChain ChatGoogleGenerativeAI)
                                                      │
                    ┌─────────────────────────────────┴──────────────────────────────────┐
                    ▼                                                                    ▼
        HybridRetriever (RRF k=60)                                         PolicyEvidenceValidator
         ├── Dense: QdrantVectorStore (BAAI/bge-small-en-v1.5, 384d)        ├── SQLite Clause Hydration
         └── Lexical: BM25Okapi (financial tokenizer)                      ├── Conflict Sibling Expansion
                                                                           ├── Quarantined Value Lookup
                                                                           └── Missing TOC Section Warnings
```

---

## 2. Core Components

| Layer | Module | Responsibility |
|---|---|---|
| **API & DI** | `backend/app/api/` | Thin FastAPI routers, `ServiceContainer` wiring, CORS middleware, and structured JSON error handling. |
| **Config & Logging** | `backend/app/core/` | Pydantic v2 `Settings` (`GOOGLE_API_KEY`/`GEMINI_API_KEY`, Qdrant, SQLite, BGE, RRF), request-ID correlation. |
| **PDF Ingestion** | `backend/app/ingestion/` | PyMuPDF page/table/clause extraction, unambiguous rupee normalization (`I1,000` → `₹1,000`), numeral quarantine (`I5,00,0`, `I1,00,0`), deduplication, and audit generation. |
| **Structured Store** | `backend/app/models/database.py`, `repositories/policy_db.py` | WAL-mode SQLite persistence for 6 documents, 1,829 raw clauses (326 canonical), 1,256 financial values, 6 unresolved conflicts, and 189 quality issues. |
| **Embeddings & Vector Store** | `rag/embeddings.py`, `repositories/qdrant_store.py` | Local `BAAI/bge-small-en-v1.5` embeddings (`langchain-huggingface`) indexed in Qdrant (`langchain-qdrant`, Cosine, UUID5 point IDs, dimension/model validation). |
| **Lexical & Hybrid Fusion** | `rag/bm25.py`, `rag/hybrid.py`, `rag/reranker.py` | Financial-token-preserving `BM25Okapi`, Reciprocal Rank Fusion (`k=60`), disabled `NoOpReranker` hook, and `FinBaseLangChainRetriever`. |
| **Policy Validation** | `rag/validator.py` | Expands contradictory conflict siblings across sections (`conflict_expansion`), attaches topic-relevant quarantined rows (`quarantined_lookup`), and flags missing TOC sections. |
| **Gemini Answer Service** | `services/answer_service.py` | Grounds `ChatGoogleGenerativeAI` with a 14-rule system prompt, constructs verifiable `SourceCitation` records from retrieved metadata, and enforces deterministic safety statuses. |
| **Evaluation Harness** | `backend/app/evaluation/` | Evaluates Dense, BM25, and Hybrid RRF across 48 grounded queries (`Recall@5`, `Recall@10`, `Precision@5`, `MRR`, `nDCG@5`) and safety checks. |
| **Frontend** | `frontend/src/` | React 18 + Vite 5 UI rendering customer/assistant bubbles, status badges, policy warnings, unresolved conflict cards, and expandable citations. |

---

## 3. Selective LangChain Boundaries

- **LangChain Used For:** `HuggingFaceEmbeddings` (`rag/embeddings.py`), `QdrantVectorStore` (`repositories/qdrant_store.py`), `BaseRetriever`/`Document` (`rag/hybrid.py`), and `ChatGoogleGenerativeAI` + `SystemMessage`/`HumanMessage` (`services/answer_service.py`).
- **Custom Python Retained For:** Financial PDF parsing, currency normalization/quarantine, financial BM25 tokenization, RRF fusion, conflict/uncertainty validation, citation extraction, and IR evaluation—avoiding opaque wrapper chains where domain rules require deterministic behavior.
