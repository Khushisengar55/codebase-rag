from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.ingest import router as ingest_router
from app.routers.chat import router as chat_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload local embedding model at startup without blocking app boot on error."""
    try:
        from app.services.embeddings import preload_embedding_model

        ok = preload_embedding_model()
        if not ok:
            logger.warning("Local embedding model preload did not succeed; will retry lazily on demand.")
    except Exception as exc:
        logger.error("Unexpected error during embedding model preload: %s", exc)
    yield


app = FastAPI(
    title="AI-Powered Codebase RAG Assistant",
    description="Backend API for the AI-Powered Codebase RAG Assistant.",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow the local frontend dev server to make cross-origin requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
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
