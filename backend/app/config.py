"""Configuration settings for Codebase RAG Assistant backend."""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import os
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Search for .env in current working directory and backend directory
_backend_dir = Path(__file__).resolve().parent.parent
_env_path = _backend_dir / ".env"

if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
else:
    load_dotenv()

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)


def parse_cors_origins(raw: str | None) -> list[str]:
    """Parse comma-separated or JSON-array CORS origins safely.

    Strips whitespace and trailing slashes, ignores wildcards ('*') when
    credentials are enabled, and falls back to local development origins
    if the input is empty or contains no valid HTTP(S) origins.
    """
    if not raw or not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)

    text = raw.strip()
    candidates: list[str]
    if text.startswith("["):
        try:
            loaded = json.loads(text)
            candidates = [str(item) for item in loaded] if isinstance(loaded, list) else []
        except json.JSONDecodeError:
            candidates = text.split(",")
    else:
        candidates = text.split(",")

    origins: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        cleaned = item.strip().rstrip("/")
        if not cleaned:
            continue
        if cleaned == "*":
            logger.warning("Ignoring wildcard '*' in CORS_ORIGINS because allow_credentials=True.")
            continue
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            logger.warning("Ignoring invalid CORS origin '%s' (must start with http:// or https://).", cleaned)
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            origins.append(cleaned)

    return origins if origins else list(DEFAULT_CORS_ORIGINS)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "codebase_rag_local")
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8001"))
    cors_origins: str = os.getenv(
        "CORS_ORIGINS", "http://localhost:5174,http://127.0.0.1:5174"
    )

    # Provider Selectors
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    generation_provider: str = os.getenv("GENERATION_PROVIDER", "groq")

    # Local Sentence Transformers Embedding Configuration
    local_embedding_model: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    local_chroma_collection_name: str = os.getenv(
        "LOCAL_CHROMA_COLLECTION_NAME",
        os.getenv("CHROMA_COLLECTION_NAME", "codebase_rag_local"),
    )
    local_embedding_batch_size: int = int(os.getenv("LOCAL_EMBEDDING_BATCH_SIZE", "16"))
    local_embedding_threads: int = int(os.getenv("LOCAL_EMBEDDING_THREADS", "2"))
    hf_home: str = os.getenv("HF_HOME", "")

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

    # Persistent Application Data Directory & SQLite Store (separate from ChromaDB)
    app_data_dir: str = os.getenv("APP_DATA_DIR", "./data")
    sqlite_db_path: str = os.getenv("SQLITE_DB_PATH", "")

    # User Authentication & Signed JWT Settings (separate from API_ACCESS_TOKEN)
    auth_secret_key: str = os.getenv("AUTH_SECRET_KEY", "")
    auth_access_token_expire_minutes: int = int(
        os.getenv("AUTH_ACCESS_TOKEN_EXPIRE_MINUTES", "1440")
    )
    password_reset_token_expire_minutes: int = int(
        os.getenv("PASSWORD_RESET_TOKEN_EXPIRE_MINUTES", "30")
    )
    frontend_base_url: str = os.getenv("FRONTEND_BASE_URL", "http://localhost:5174")

    # Configurable SMTP Email Delivery Settings (for Forgot Password reset links)
    smtp_host: str = os.getenv("SMTP_HOST", "")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    smtp_username: str = os.getenv("SMTP_USERNAME", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    smtp_from_email: str = os.getenv("SMTP_FROM_EMAIL", "")
    smtp_use_tls: bool = (
        os.getenv("SMTP_USE_TLS", "true").strip().lower() in ("1", "true", "yes", "on")
    )
    smtp_use_ssl: bool = (
        os.getenv("SMTP_USE_SSL", "false").strip().lower() in ("1", "true", "yes", "on")
    )
    smtp_timeout_seconds: int = int(os.getenv("SMTP_TIMEOUT_SECONDS", "10"))

    # Request, Repository & Abuse Protection Limits
    max_request_body_bytes: int = int(os.getenv("MAX_REQUEST_BODY_BYTES", "1048576"))
    max_upload_body_bytes: int = int(
        os.getenv("MAX_UPLOAD_BODY_BYTES", "104857600")
    )
    upload_batch_max_files: int = int(os.getenv("UPLOAD_BATCH_MAX_FILES", "100"))
    upload_batch_max_bytes: int = int(os.getenv("UPLOAD_BATCH_MAX_BYTES", "26214400"))
    max_upload_total_bytes: int = int(
        os.getenv("MAX_UPLOAD_TOTAL_BYTES", os.getenv("MAX_REPO_DISK_BYTES", "536870912"))
    )
    upload_session_ttl_seconds: int = int(os.getenv("UPLOAD_SESSION_TTL_SECONDS", "3600"))
    max_repo_disk_bytes: int = int(os.getenv("MAX_REPO_DISK_BYTES", "536870912"))
    max_files_per_repo: int = int(os.getenv("MAX_FILES_PER_REPO", "20000"))
    max_chunks_per_repo: int = int(os.getenv("MAX_CHUNKS_PER_REPO", "40000"))
    max_file_size_bytes: int = int(os.getenv("MAX_FILE_SIZE_BYTES", "500000"))
    min_free_disk_bytes: int = int(os.getenv("MIN_FREE_DISK_BYTES", "2147483648"))
    ingest_file_batch_size: int = int(os.getenv("INGEST_FILE_BATCH_SIZE", "64"))
    max_queued_ingestion_jobs: int = int(os.getenv("MAX_QUEUED_INGESTION_JOBS", "5"))

    # Dynamic Chat Context Budgets
    default_chat_top_k: int = int(os.getenv("DEFAULT_CHAT_TOP_K", "20"))
    max_chat_top_k: int = int(os.getenv("MAX_CHAT_TOP_K", "50"))
    chat_context_token_budget: int = int(os.getenv("CHAT_CONTEXT_TOKEN_BUDGET", "6000"))

    rate_limit_enabled: bool = (
        os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
    )
    ingest_rate_limit_per_hour: int = int(os.getenv("INGEST_RATE_LIMIT_PER_HOUR", "10"))
    chat_rate_limit_per_minute: int = int(os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "20"))
    analysis_rate_limit_per_minute: int = int(os.getenv("ANALYSIS_RATE_LIMIT_PER_MINUTE", "20"))
    trust_proxy_headers: bool = (
        os.getenv("TRUST_PROXY_HEADERS", "true").strip().lower() in ("1", "true", "yes", "on")
    )
    api_access_token: str = os.getenv("API_ACCESS_TOKEN", "")

    @property
    def active_collection_name(self) -> str:
        """Return the ChromaDB collection name for local embeddings."""
        return self.local_chroma_collection_name

    @property
    def allowed_cors_origins(self) -> list[str]:
        """Return parsed list of permitted browser origins for CORS."""
        return parse_cors_origins(self.cors_origins)

    @property
    def has_groq_api_key(self) -> bool:
        """Check if GROQ_API_KEY has been configured."""
        return bool(self.groq_api_key and self.groq_api_key != "your_groq_api_key_here")

    @property
    def resolved_sqlite_db_path(self) -> Path:
        """Return the SQLite database file path outside ChromaDB collection directories."""
        explicit = (self.sqlite_db_path or "").strip()
        if explicit:
            return Path(explicit)
        base_dir = (self.app_data_dir or "./data").strip() or "./data"
        return Path(base_dir) / "codebase_rag.sqlite3"


# Singleton instance for easy import across the application
settings = Settings()
