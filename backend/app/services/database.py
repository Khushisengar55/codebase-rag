"""PostgreSQL persistence layer via SQLAlchemy 2.0 and psycopg 3.

Strictly uses PostgreSQL (`DATABASE_URL`); never falls back to SQLite.
ChromaDB vector collections (`codebase_rag`, `codebase_rag_local`) remain strictly
separate from relational storage. Schema migrations are managed with Alembic.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import logging
from pathlib import Path
import threading
from typing import Any, Iterator
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    asc,
    create_engine,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import QueuePool

from app import config as app_config

logger = logging.getLogger(__name__)

_ENGINE_LOCK = threading.Lock()
_ENGINES: dict[str, Engine] = {}
_SESSION_FACTORIES: dict[str, sessionmaker[Session]] = {}


class DatabaseConfigurationError(RuntimeError):
    """Raised when DATABASE_URL is missing, invalid, or points to SQLite."""


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 declarative base for all PostgreSQL models."""


class UserModel(Base):
    """Registered user account."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(254), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    bio: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default=text("''"))
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    token_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default=text("1")
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("uq_users_email_lower", func.lower(email), unique=True),
    )


class SavedProjectModel(Base):
    """User-owned ingested/indexed repository record."""

    __tablename__ = "saved_projects"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    repo_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    repo_url: Mapped[str] = mapped_column(Text, nullable=False)
    source_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="github", server_default=text("'github'")
    )
    display_name: Mapped[str] = mapped_column(
        String(255), nullable=False, default="", server_default=text("''")
    )
    total_files_discovered: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    supported_files: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    ignored_files: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    files_processed: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    total_chunks: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    indexed_chunks: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    language_counts: Mapped[dict[str, int]] = mapped_column(
        "language_counts_json",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    indexing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default=text("'pending'")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("idx_saved_projects_user_updated", "user_id", desc("updated_at")),
    )


class ChatSessionModel(Base):
    """Per-user conversation thread scoped to a repository."""

    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    repo_id: Mapped[str] = mapped_column(String(128), nullable=False)
    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        default="New Conversation",
        server_default=text("'New Conversation'"),
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("idx_chat_sessions_user_repo_updated", "user_id", "repo_id", desc("updated_at")),
    )


class ChatMessageModel(Base):
    """Persistent message turn belonging to a ChatSessionModel."""

    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        "citations_json",
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    search_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    retrieved_chunks_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    distinct_files_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    evidence_scope: Mapped[str | None] = mapped_column(String(32), nullable=True)
    query_intent: Mapped[str | None] = mapped_column(String(64), nullable=True)
    retrieval_passes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_error: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_chat_messages_role"),
        Index("idx_chat_messages_session_created", "session_id", asc("created_at")),
    )


class PasswordResetTokenModel(Base):
    """Hashed single-use expiring password reset token."""

    __tablename__ = "password_reset_tokens"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("idx_password_reset_tokens_user_id", "user_id"),
    )


class IngestionJobModel(Base):
    """Durable PostgreSQL tracking record for background repository ingestion jobs."""

    __tablename__ = "ingestion_jobs"

    repo_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    repo_url: Mapped[str] = mapped_column(Text, nullable=False)
    source_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="github", server_default=text("'github'")
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="queued", server_default=text("'queued'")
    )
    current_stage: Mapped[str] = mapped_column(
        String(32), nullable=False, default="queued", server_default=text("'queued'")
    )
    progress_percentage: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0, server_default=text("0.0")
    )
    processed_files: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    total_files: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    processed_chunks: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    total_chunks: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    indexed_chunks: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_json: Mapped[dict[str, Any] | None] = mapped_column(
        "summary_json", JSONB, nullable=True
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("idx_ingestion_jobs_user_status", "user_id", "status"),
        Index("idx_ingestion_jobs_status", "status"),
    )


class UploadSessionModel(Base):
    """Durable PostgreSQL metadata for resumable disk-staged local folder upload sessions."""

    __tablename__ = "upload_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    repo_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    folder_name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="open", server_default=text("'open'")
    )
    recoverable: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    recovery_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="recoverable", server_default=text("'recoverable'")
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    tmp_dir: Mapped[str] = mapped_column(Text, nullable=False)
    expected_total_files: Mapped[int] = mapped_column(Integer, nullable=False)
    expected_total_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    uploaded_files_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    staged_files_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    ignored_files_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    uploaded_bytes: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default=text("0")
    )
    max_batch_files: Mapped[int] = mapped_column(Integer, nullable=False)
    max_batch_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    max_total_files: Mapped[int] = mapped_column(Integer, nullable=False)
    max_total_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    committed_paths: Mapped[list[str]] = mapped_column(
        "committed_paths_json",
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    staged_paths: Mapped[list[str]] = mapped_column(
        "staged_paths_json",
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )
    completed_batches: Mapped[dict[str, Any]] = mapped_column(
        "completed_batches_json",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("idx_upload_sessions_user_status", "user_id", "status"),
        Index("idx_upload_sessions_expires_at", "expires_at"),
    )


def redact_database_url(raw_url: str | None) -> str:
    """Return a safe display string with any database password masked."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return "<unset>"
    try:
        parsed = urlsplit(cleaned)
        if not parsed.netloc or "@" not in parsed.netloc:
            return cleaned
        auth_part, host_part = parsed.netloc.rsplit("@", 1)
        user_part = auth_part.split(":", 1)[0]
        safe_netloc = f"{user_part}:[REDACTED]@{host_part}" if user_part else f"[REDACTED]@{host_part}"
        return urlunsplit((parsed.scheme, safe_netloc, parsed.path, "", ""))
    except Exception:
        return "<redacted-url>"


def resolve_database_url(
    custom_db_url: str | None = None,
    *,
    env_name: str = "DATABASE_URL",
) -> str:
    """Resolve and validate the PostgreSQL SQLAlchemy URL; fail loudly if absent or non-PostgreSQL."""
    raw = custom_db_url if custom_db_url is not None else app_config.settings.database_url
    try:
        return app_config.normalize_postgres_url(raw, env_name=env_name)
    except ValueError as exc:
        raise DatabaseConfigurationError(str(exc)) from exc


def get_engine(custom_db_url: str | None = None) -> Engine:
    """Return a cached pooled SQLAlchemy Engine for PostgreSQL."""
    url = resolve_database_url(custom_db_url)
    with _ENGINE_LOCK:
        engine = _ENGINES.get(url)
        if engine is None:
            cfg = app_config.settings
            engine = create_engine(
                url,
                poolclass=QueuePool,
                pool_size=max(1, int(cfg.db_pool_size)),
                max_overflow=max(0, int(cfg.db_max_overflow)),
                pool_timeout=max(1, int(cfg.db_pool_timeout)),
                pool_recycle=max(30, int(cfg.db_pool_recycle)),
                pool_pre_ping=True,
                connect_args={"connect_timeout": max(1, int(cfg.db_connect_timeout))},
                future=True,
            )
            _ENGINES[url] = engine
            _SESSION_FACTORIES[url] = sessionmaker(
                bind=engine,
                autoflush=False,
                autocommit=False,
                expire_on_commit=False,
                future=True,
            )
        return engine


def dispose_engines() -> None:
    """Dispose all cached SQLAlchemy engines and clear session factories."""
    with _ENGINE_LOCK:
        for engine in _ENGINES.values():
            try:
                engine.dispose()
            except Exception:
                pass
        _ENGINES.clear()
        _SESSION_FACTORIES.clear()


def run_alembic_migrations(custom_db_url: str | None = None) -> None:
    """Run Alembic migrations up to head idempotently against PostgreSQL."""
    from alembic import command
    from alembic.config import Config

    url = resolve_database_url(custom_db_url)
    backend_root = Path(__file__).resolve().parent.parent.parent
    alembic_ini = backend_root / "alembic.ini"
    alembic_dir = backend_root / "alembic"

    cfg = Config(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_dir))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    cfg.attributes["database_url"] = url
    cfg.attributes["skip_log_config"] = True
    command.upgrade(cfg, "head")


def init_database(
    custom_db_url: str | None = None,
    *,
    run_migrations: bool = True,
) -> Engine:
    """Verify PostgreSQL connectivity and optionally apply Alembic migrations up to head."""
    url = resolve_database_url(custom_db_url)
    engine = get_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.error("Failed connecting to PostgreSQL (%s): %s", redact_database_url(url), type(exc).__name__)
        raise RuntimeError(
            f"Unable to connect to PostgreSQL ({redact_database_url(url)})."
        ) from exc

    if run_migrations:
        run_alembic_migrations(url)

    logger.info("PostgreSQL persistence ready (%s)", redact_database_url(url))
    return engine


@contextmanager
def get_db_session(custom_db_url: str | None = None) -> Iterator[Session]:
    """Yield a transactional SQLAlchemy Session backed by PostgreSQL."""
    url = resolve_database_url(custom_db_url)
    get_engine(url)
    factory = _SESSION_FACTORIES[url]
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
