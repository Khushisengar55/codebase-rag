"""API router for RAG chat and codebase Q&A."""

import logging
import re
import time

from fastapi import APIRouter, HTTPException

from app.schemas import ChatRequest, ChatResponse
from app.services.rag import get_rag_service, sanitize_error_message

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """Answer a natural language question about an ingested codebase with citations.

    Retrieves relevant code chunks from ChromaDB, constructs a grounded prompt,
    generates an answer with GroqCloud, and validates source citations.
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

    rag_service = get_rag_service()
    try:
        kwargs = {
            "repo_id": request.repo_id,
            "question": request.question,
            "top_k": request.top_k,
        }
        if request.search_mode is not None:
            kwargs["search_mode"] = request.search_mode
        response = rag_service.answer_question(**kwargs)
        total_api_duration = time.perf_counter() - t_api_start
        logger.info(
            "[Chat API Performance] repo_id=%s | total_api_duration=%.3fs",
            request.repo_id,
            total_api_duration,
        )
        return response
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

