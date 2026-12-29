"""API router for RAG chat and codebase Q&A."""

import logging
import re
import time

from fastapi import APIRouter, Depends, HTTPException

from app.schemas import (
    ChatRequest,
    ChatResponse,
    ChatSessionCreateRequest,
    ChatSessionDeleteResponse,
    ChatSessionDetailResponse,
    ChatSessionItem,
    ChatSessionListResponse,
    ChatSessionRenameRequest,
    UserResponse,
)
from app.services.auth import get_current_user, require_repo_access
from app.services.rag import (
    PayloadTooLargeGenerationError,
    get_rag_service,
    is_payload_too_large_error,
    sanitize_error_message,
)
from app.services.workspace_store import (
    create_chat_session,
    delete_chat_session,
    get_chat_session,
    list_chat_sessions,
    record_chat_exchange,
    rename_chat_session,
    validate_owned_chat_session,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.get("/repos/{repo_id}/chat/sessions", response_model=ChatSessionListResponse)
def list_chat_sessions_endpoint(
    repo_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatSessionListResponse:
    """List persistent chat sessions for an owned repository."""
    return list_chat_sessions(current_user.id, repo_id)


@router.post("/repos/{repo_id}/chat/sessions", response_model=ChatSessionItem, status_code=201)
def create_chat_session_endpoint(
    repo_id: str,
    request: ChatSessionCreateRequest | None = None,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatSessionItem:
    """Create a persistent chat session linked to an owned repository."""
    title = request.title if request is not None else None
    return create_chat_session(current_user.id, repo_id, title=title)


@router.get("/chat/sessions/{session_id}", response_model=ChatSessionDetailResponse)
def get_chat_session_endpoint(
    session_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatSessionDetailResponse:
    """Retrieve an owned chat session and its complete message history."""
    return get_chat_session(current_user.id, session_id)


@router.patch("/chat/sessions/{session_id}", response_model=ChatSessionItem)
def rename_chat_session_endpoint(
    session_id: str,
    request: ChatSessionRenameRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatSessionItem:
    """Rename an owned persistent chat session."""
    return rename_chat_session(current_user.id, session_id, title=request.title)


@router.delete("/chat/sessions/{session_id}", response_model=ChatSessionDeleteResponse)
def delete_chat_session_endpoint(
    session_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatSessionDeleteResponse:
    """Delete an owned persistent chat session and its messages."""
    return delete_chat_session(current_user.id, session_id)


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(
    request: ChatRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatResponse:
    """Answer a natural language question about an ingested codebase with citations.

    Retrieves relevant code chunks from ChromaDB, constructs a grounded prompt,
    generates an answer with GroqCloud, validates source citations, and persists
    the turn in PostgreSQL chat history.
    """
    t_api_start = time.perf_counter()

    if not request.repo_id or not request.repo_id.strip():
        raise HTTPException(
            status_code=400,
            detail="repo_id is required and cannot be empty.",
        )

    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="question is required and cannot be empty.",
        )

    require_repo_access(request.repo_id, current_user.id)

    validated_session_id: str | None = None
    if request.session_id is not None and request.session_id.strip():
        validated_session_id = validate_owned_chat_session(
            current_user.id,
            request.repo_id,
            request.session_id,
        )

    rag_service = get_rag_service()
    try:
        kwargs = {
            "repo_id": request.repo_id,
            "question": request.question,
            "top_k": request.top_k,
            "user_id": current_user.id,
        }
        if request.search_mode is not None:
            kwargs["search_mode"] = request.search_mode
        response = rag_service.answer_question(**kwargs)
        response_obj = response if isinstance(response, ChatResponse) else ChatResponse.model_validate(response)
        persisted_session_id = record_chat_exchange(
            current_user.id,
            request.repo_id,
            request.question,
            response_obj,
            session_id=validated_session_id,
            search_mode=request.search_mode,
        )
        total_api_duration = time.perf_counter() - t_api_start
        logger.info(
            "[Chat API Performance] repo_id=%s | total_api_duration=%.3fs",
            request.repo_id,
            total_api_duration,
        )
        return response_obj.model_copy(update={"session_id": persisted_session_id})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raw_err = str(exc)
        logger.error(
            "RAG generation error for repo_id=%s: %s",
            request.repo_id,
            sanitize_error_message(raw_err),
        )
        lower_err = raw_err.lower()

        if isinstance(exc, PayloadTooLargeGenerationError) or is_payload_too_large_error(exc):
            raise HTTPException(
                status_code=413,
                detail="Question context exceeded the AI provider's payload or token limit. Try asking about a narrower module or fewer files.",
            )

        # Handle 504 Gateway Timeout / Deadline Exceeded gracefully
        if any(marker in lower_err for marker in ("504", "deadline_exceeded", "deadline expired", "timed out", "timeout")):
            raise HTTPException(
                status_code=504,
                detail="The AI model took too long to generate a response (request timed out). Please try asking your question again in a moment.",
            )

        # Handle 503 Service Unavailable / Model High Demand / Overloaded gracefully
        if any(marker in lower_err for marker in ("503", "unavailable", "high demand", "overloaded")):
            raise HTTPException(
                status_code=503,
                detail="The AI model is currently experiencing high demand. Spikes in demand are usually temporary. Please wait a few moments and try your request again.",
            )

        # Handle 429 Rate Limit / Quota Exceeded / Resource Exhausted gracefully
        if any(marker in lower_err for marker in ("429", "resource_exhausted", "quota", "rate limit")):
            raise HTTPException(
                status_code=429,
                detail="API rate limit or quota exceeded. Please wait a few moments before sending another question.",
            )

        # General sanitized fallback
        sanitized = sanitize_error_message(raw_err)
        # Strip internal JSON blocks to avoid leaking raw exception structures or metadata
        sanitized = re.sub(r"\{.*?\}", "", sanitized).strip()
        sanitized = re.sub(r"\s+", " ", sanitized).rstrip(": ").strip()
        if not sanitized or sanitized.lower() in ("groq generation call failed", "generation call failed", "embedding query failed"):
            sanitized = "An error occurred while generating the answer. Please try again."

        raise HTTPException(status_code=500, detail=sanitized)
    except Exception as exc:
        logger.exception("Unexpected error in chat endpoint: %s", sanitize_error_message(exc))
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your request. Please try again.",
        )

