"""Knowledge base management, indexing, health, and inspection endpoints."""

from fastapi import APIRouter, Body, Depends

from ...schemas.knowledge import (
    ClauseDetailResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    IndexKnowledgeRequest,
    IndexKnowledgeResponse,
    KnowledgeHealthResponse,
)
from ...services.knowledge_service import KnowledgeService
from ..dependencies import get_knowledge_service

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


@router.get(
    "/health",
    response_model=KnowledgeHealthResponse,
    summary="Knowledge base subsystem health check",
)
def knowledge_health(
    service: KnowledgeService = Depends(get_knowledge_service),
) -> KnowledgeHealthResponse:
    """Return readiness and statistics for SQLite, Qdrant, OpenAI embeddings, and BM25."""
    return service.get_health()


@router.post(
    "/index",
    response_model=IndexKnowledgeResponse,
    summary="Seed SQLite and build Qdrant + BM25 policy indexes",
)
def index_knowledge(
    request: IndexKnowledgeRequest = Body(default_factory=IndexKnowledgeRequest),
    service: KnowledgeService = Depends(get_knowledge_service),
) -> IndexKnowledgeResponse:
    """Execute idempotent structured DB seeding, OpenAI embedding upsert, and BM25 indexing."""
    return service.run_indexing(rebuild=request.rebuild)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed FinBase policy documents",
)
def list_documents(
    service: KnowledgeService = Depends(get_knowledge_service),
) -> DocumentListResponse:
    """Return metadata summaries for all indexed policy documents."""
    return service.list_documents()


@router.get(
    "/documents/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document metadata and clause statistics",
)
def get_document_detail(
    document_id: str,
    service: KnowledgeService = Depends(get_knowledge_service),
) -> DocumentDetailResponse:
    """Return detailed metadata, clause counts, and conflicts for a document."""
    return service.get_document_detail(document_id)


@router.get(
    "/clauses/{clause_id}",
    response_model=ClauseDetailResponse,
    summary="Get full structured clause details, financial values, and conflicts",
)
def get_clause_detail(
    clause_id: str,
    service: KnowledgeService = Depends(get_knowledge_service),
) -> ClauseDetailResponse:
    """Return complete provenance, financial values, uncertainty, and conflicts for a clause."""
    return service.get_clause_detail(clause_id)
