"""Customer support chat endpoints (standard JSON and SSE streaming)."""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from ...schemas.chat import ChatRequest, ChatResponse
from ...services.answer_service import AnswerService
from ..dependencies import get_answer_service

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Generate a grounded FinBase policy answer with source citations and safety warnings",
)
def chat(
    request: ChatRequest,
    service: AnswerService = Depends(get_answer_service),
) -> ChatResponse:
    """Answer a FinBase customer question using verified policy retrieval and Gemini."""
    return service.generate_answer(request)


@router.post(
    "/chat/stream",
    summary="Stream a grounded FinBase policy answer over Server-Sent Events (SSE)",
)
def chat_stream(
    request: ChatRequest,
    service: AnswerService = Depends(get_answer_service),
) -> StreamingResponse:
    """Stream answer tokens followed by structured citations, warnings, and follow-up questions."""
    stream = service.prepare_stream(request)
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
