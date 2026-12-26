"""Policy-aware hybrid retrieval search endpoint."""

from fastapi import APIRouter, Depends

from ...schemas.retrieval import RetrievalSearchRequest, RetrievalSearchResponse
from ...services.retrieval_service import RetrievalService
from ..dependencies import get_retrieval_service

router = APIRouter(prefix="/api/v1/retrieval", tags=["retrieval"])


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    summary="Search FinBase policies using hybrid Dense + BM25 + RRF retrieval",
)
def retrieval_search(
    request: RetrievalSearchRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrievalSearchResponse:
    """Return ranked, policy-validated evidence with provenance, uncertainty, and conflicts."""
    return service.search(request)
