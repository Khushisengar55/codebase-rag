from contextlib import asynccontextmanager
import logging
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers.auth import router as auth_router
from app.routers.ingest import router as ingest_router
from app.routers.chat import router as chat_router
from app.security import ApiProtectionMiddleware
from app.services.database import init_database

logger = logging.getLogger(__name__)


def _preload_model_worker() -> None:
    """Warm the local embedding model asynchronously so /health responds immediately."""
    try:
        from app.services.embeddings import preload_embedding_model

        ok = preload_embedding_model()
        if not ok:
            logger.warning("Local embedding model preload did not succeed; will retry lazily on demand.")
    except Exception as exc:
        logger.error("Unexpected error during embedding model preload: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite persistence and warm the local embedding model asynchronously."""
    init_database()
    threading.Thread(
        target=_preload_model_worker,
        name="embedding_preload",
        daemon=True,
    ).start()
    yield


app = FastAPI(
    title="AI-Powered Codebase RAG Assistant",
    description="Backend API for the AI-Powered Codebase RAG Assistant.",
    version="0.1.0",
    lifespan=lifespan,
)

# Inner HTTP protection middleware runs inside CORSMiddleware so 401/413/429
# responses still carry CORS headers for cross-origin Vercel clients.
app.add_middleware(ApiProtectionMiddleware)

# Allow configured frontend origins (localhost dev by default; Vercel origin in production).
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(auth_router)
app.include_router(ingest_router)
app.include_router(chat_router)


@app.get("/")
def read_root():
    """Return a welcome message for the project."""
    return {"message": "Welcome to the AI-Powered Codebase RAG Assistant API"}


@app.get("/health")
def health_check():
    """Return the backend health status."""
    return {"status": "ok"}
