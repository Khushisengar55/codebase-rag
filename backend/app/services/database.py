"""SQLite persistence foundation for users, projects, chats, and password resets.

Stored in a configurable persistent data directory (`APP_DATA_DIR` / `SQLITE_DB_PATH`)
strictly separate from ChromaDB collections (`codebase_rag`, `codebase_rag_local`).
Schema initialization is idempotent (`CREATE TABLE IF NOT EXISTS`) so existing rows and
databases are never reset or destroyed across restarts.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Iterator

from app import config as app_config

logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    full_name TEXT NOT NULL,
    bio TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS saved_projects (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    repo_id TEXT NOT NULL,
    repo_url TEXT NOT NULL,
    source_mode TEXT NOT NULL DEFAULT 'github',
    display_name TEXT NOT NULL DEFAULT '',
    total_files_discovered INTEGER NOT NULL DEFAULT 0,
    supported_files INTEGER NOT NULL DEFAULT 0,
    ignored_files INTEGER NOT NULL DEFAULT 0,
    files_processed INTEGER NOT NULL DEFAULT 0,
    total_chunks INTEGER NOT NULL DEFAULT 0,
    indexed_chunks INTEGER NOT NULL DEFAULT 0,
    language_counts_json TEXT NOT NULL DEFAULT '{}',
    indexing_status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, repo_id)
);

CREATE INDEX IF NOT EXISTS idx_saved_projects_user_updated
    ON saved_projects(user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_saved_projects_repo_id
    ON saved_projects(repo_id);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    repo_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT 'New Conversation',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_repo_updated
    ON chat_sessions(user_id, repo_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    search_mode TEXT,
    retrieved_chunks_count INTEGER,
    distinct_files_count INTEGER,
    evidence_scope TEXT,
    query_intent TEXT,
    retrieval_passes INTEGER,
    is_error INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
    ON chat_messages(session_id, created_at ASC);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    used_at TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_user_id
    ON password_reset_tokens(user_id);
"""


def get_db_path(custom_path: str | Path | None = None) -> Path:
    """Resolve the persistent SQLite database path from explicit arg or settings."""
    if custom_path is not None:
        raw = str(custom_path).strip()
        return Path(raw) if raw else app_config.settings.resolved_sqlite_db_path
    return app_config.settings.resolved_sqlite_db_path


def _open_connection(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
    except sqlite3.OperationalError:
        # In-memory or read-only filesystems may ignore WAL pragmas safely
        pass
    return conn


def init_database(custom_path: str | Path | None = None, *, force: bool = False) -> Path:
    """Create parent directory and non-destructively ensure all SQLite tables exist."""
    path = get_db_path(custom_path)
    resolved_key = str(path.resolve())

    if not force and resolved_key in _INITIALIZED_PATHS and path.exists():
        return path

    with _INIT_LOCK:
        if not force and resolved_key in _INITIALIZED_PATHS and path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = _open_connection(path)
        try:
            with conn:
                conn.executescript(_SCHEMA_SQL)
            _INITIALIZED_PATHS.add(resolved_key)
            logger.debug("SQLite persistence schema verified at %s", path)
        finally:
            conn.close()

    return path


@contextmanager
def get_db_connection(custom_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection that commits/rolls back and always closes."""
    path = init_database(custom_path)
    conn = _open_connection(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
