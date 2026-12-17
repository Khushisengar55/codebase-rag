"""Configuration settings for Codebase RAG Assistant backend."""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

# Search for .env in current working directory and backend directory
_backend_dir = Path(__file__).resolve().parent.parent
_env_path = _backend_dir / ".env"

if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
else:
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "codebase_rag_local")
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8001"))

    # Provider Selectors
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    generation_provider: str = os.getenv("GENERATION_PROVIDER", "groq")

    # Local Sentence Transformers Embedding Configuration
    local_embedding_model: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    local_chroma_collection_name: str = os.getenv(
        "LOCAL_CHROMA_COLLECTION_NAME", "codebase_rag_local"
    )
    local_embedding_batch_size: int = int(os.getenv("LOCAL_EMBEDDING_BATCH_SIZE", "16"))
    local_embedding_threads: int = int(os.getenv("LOCAL_EMBEDDING_THREADS", "2"))

    # GroqCloud Free API Generation Configuration
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_generation_model: str = os.getenv("GROQ_GENERATION_MODEL", "openai/gpt-oss-20b")

    # Ingestion Noise-Reduction Policy
    csv_max_file_size_bytes: int = int(os.getenv("CSV_MAX_FILE_SIZE_BYTES", "5120"))
    csv_max_lines: int = int(os.getenv("CSV_MAX_LINES", "50"))
    xml_max_file_size_bytes: int = int(os.getenv("XML_MAX_FILE_SIZE_BYTES", "51200"))

    # Hybrid Search & RRF Configuration
    hybrid_rrf_k: int = int(os.getenv("HYBRID_RRF_K", "60"))
    default_search_mode: str = os.getenv("DEFAULT_SEARCH_MODE", "hybrid")

    # RAG Evaluation Telemetry
    eval_telemetry_path: str = os.getenv("EVAL_TELEMETRY_PATH", "")

    @property
    def active_collection_name(self) -> str:
        """Return the ChromaDB collection name for local embeddings."""
        return self.local_chroma_collection_name

    @property
    def has_groq_api_key(self) -> bool:
        """Check if GROQ_API_KEY has been configured."""
        return bool(self.groq_api_key and self.groq_api_key != "your_groq_api_key_here")


# Singleton instance for easy import across the application
settings = Settings()
