"""Automated tests for FastAPI endpoints and backend configuration.

Endpoint handler functions are tested by direct invocation (no HTTP layer)
so the tests run in sandboxed environments that block socket access.

The CORS middleware test uses httpx ASGITransport and is skipped when
sockets are unavailable (marked with 'network').
"""

import pytest

from app.main import app, read_root, health_check
from app.config import settings, Settings


# ---------------------------------------------------------------------------
# Direct function tests (no sockets needed)
# ---------------------------------------------------------------------------

def test_root_endpoint():
    """Verify read_root returns the welcome message dict."""
    result = read_root()
    assert result == {"message": "Welcome to the AI-Powered Codebase RAG Assistant API"}


def test_health_endpoint():
    """Verify health_check returns status ok dict."""
    result = health_check()
    assert result == {"status": "ok"}


def test_config_defaults():
    """Verify backend settings load sensible defaults."""
    assert settings.chroma_persist_dir == "./chroma_db"
    assert settings.chroma_collection_name == "codebase_rag_local"
    assert settings.embedding_provider == "local"
    assert settings.generation_provider == "groq"
    assert settings.local_embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.local_chroma_collection_name == "codebase_rag_local"
    assert settings.local_embedding_batch_size == 16
    assert settings.local_embedding_threads == 2
    assert settings.groq_generation_model == "openai/gpt-oss-20b"
    assert settings.active_collection_name == "codebase_rag_local"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8001


def test_config_has_groq_api_key_logic():
    """Verify has_groq_api_key logic correctly identifies empty/placeholder keys."""
    assert Settings(groq_api_key="").has_groq_api_key is False
    assert Settings(groq_api_key="your_groq_api_key_here").has_groq_api_key is False
    assert Settings(groq_api_key="gsk_actual_key_123").has_groq_api_key is True


# ---------------------------------------------------------------------------
# FastAPI app structure tests (no sockets needed)
# ---------------------------------------------------------------------------

def test_app_routes_registered():
    """Verify that GET /, GET /health, and POST /api/ingest routes are registered on the app."""
    paths = []
    for route in app.routes:
        if hasattr(route, "path"):
            paths.append(route.path)
        elif hasattr(route, "original_router"):
            for sub_route in route.original_router.routes:
                if hasattr(sub_route, "path"):
                    paths.append(sub_route.path)

    assert "/" in paths
    assert "/health" in paths
    assert "/api/ingest" in paths
    assert "/api/chat" in paths


def test_app_cors_configured():
    """Verify CORS middleware is added with the expected origin."""
    from starlette.middleware.cors import CORSMiddleware as _CM
    cors_entries = [
        m for m in app.user_middleware if m.cls is _CM
    ]
    assert len(cors_entries) == 1, "CORSMiddleware not found in user_middleware"
    kwargs = cors_entries[0].kwargs
    assert "http://localhost:5174" in kwargs["allow_origins"]
    assert "http://127.0.0.1:5174" in kwargs["allow_origins"]
    assert kwargs["allow_credentials"] is True
