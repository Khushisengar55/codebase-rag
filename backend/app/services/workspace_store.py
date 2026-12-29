"""PostgreSQL persistence service for Saved Projects and Chat History."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any
import uuid

from fastapi import HTTPException
from sqlalchemy import asc, delete, desc, func, select

from app.schemas import (
    ChatMessageItem,
    ChatResponse,
    ChatSessionDeleteResponse,
    ChatSessionDetailResponse,
    ChatSessionItem,
    ChatSessionListResponse,
    Citation,
    ProjectDeleteResponse,
    SavedProjectItem,
    SavedProjectListResponse,
)
from app.services.auth import require_repo_access
from app.services.database import (
    ChatMessageModel,
    ChatSessionModel,
    SavedProjectModel,
    get_db_session,
)
from app.services.ingestor import clear_project_memory_state, is_project_ingestion_active
from app.services.project_understanding import invalidate_project_summary
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

DEFAULT_CHAT_TITLE = "New Conversation"
_MAX_AUTO_TITLE_LEN = 72
_MAX_PREVIEW_LEN = 120


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_iso(dt: datetime | None) -> str:
    if dt is None:
        return _utc_now().isoformat()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _clean_identifier(value: str | None, field_name: str) -> str:
    cleaned = (value or "").strip() if isinstance(value, str) else ""
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"{field_name} is required and cannot be empty.")
    return cleaned


def _derive_session_title(question: str | None) -> str:
    collapsed = " ".join((question or "").split()).strip()
    if not collapsed:
        return DEFAULT_CHAT_TITLE
    if len(collapsed) <= _MAX_AUTO_TITLE_LEN:
        return collapsed
    return collapsed[: _MAX_AUTO_TITLE_LEN - 3].rstrip() + "..."


def _truncate_preview(content: str | None) -> str | None:
    collapsed = " ".join((content or "").split()).strip()
    if not collapsed:
        return None
    if len(collapsed) <= _MAX_PREVIEW_LEN:
        return collapsed
    return collapsed[: _MAX_PREVIEW_LEN - 3].rstrip() + "..."


def _to_saved_project_item(
    model: SavedProjectModel,
    *,
    chat_sessions_count: int = 0,
) -> SavedProjectItem:
    raw_langs = model.language_counts if isinstance(model.language_counts, dict) else {}
    safe_langs = {
        str(k): int(v)
        for k, v in raw_langs.items()
        if isinstance(v, (int, float))
    }
    return SavedProjectItem(
        id=model.id,
        repo_id=model.repo_id,
        repo_url=model.repo_url,
        source_mode=model.source_mode or "github",
        display_name=model.display_name or model.repo_url,
        total_files_discovered=int(model.total_files_discovered or 0),
        supported_files=int(model.supported_files or 0),
        ignored_files=int(model.ignored_files or 0),
        files_processed=int(model.files_processed or 0),
        total_chunks=int(model.total_chunks or 0),
        indexed_chunks=int(model.indexed_chunks or 0),
        language_counts=safe_langs,
        indexing_status=model.indexing_status or "pending",
        chat_sessions_count=int(chat_sessions_count),
        created_at=_format_iso(model.created_at),
        updated_at=_format_iso(model.updated_at),
    )


def _to_chat_session_item(
    model: ChatSessionModel,
    *,
    message_count: int = 0,
    last_message_preview: str | None = None,
) -> ChatSessionItem:
    return ChatSessionItem(
        id=model.id,
        repo_id=model.repo_id,
        title=model.title or DEFAULT_CHAT_TITLE,
        message_count=int(message_count),
        last_message_preview=last_message_preview,
        created_at=_format_iso(model.created_at),
        updated_at=_format_iso(model.updated_at),
    )


def _deserialize_citations(raw: Any) -> list[Citation]:
    if not isinstance(raw, list):
        return []
    parsed: list[Citation] = []
    for entry in raw:
        if isinstance(entry, dict):
            try:
                parsed.append(Citation.model_validate(entry))
            except Exception:
                continue
    return parsed


def _to_chat_message_item(model: ChatMessageModel) -> ChatMessageItem:
    return ChatMessageItem(
        id=model.id,
        session_id=model.session_id,
        role=model.role,  # type: ignore[arg-type]
        content=model.content,
        citations=_deserialize_citations(model.citations),
        search_mode=model.search_mode,  # type: ignore[arg-type]
        retrieved_chunks_count=model.retrieved_chunks_count,
        distinct_files_count=model.distinct_files_count,
        retrieval_passes=model.retrieval_passes,
        evidence_scope=model.evidence_scope,  # type: ignore[arg-type]
        query_intent=model.query_intent,
        is_error=bool(model.is_error),
        created_at=_format_iso(model.created_at),
    )


# ---------------------------------------------------------------------------
# Saved Projects persistence & cleanup
# ---------------------------------------------------------------------------


def list_user_projects(
    user_id: str,
    *,
    custom_db_url: str | None = None,
) -> SavedProjectListResponse:
    """List all saved projects owned by *user_id*, newest updated first."""
    clean_uid = _clean_identifier(user_id, "user_id")
    with get_db_session(custom_db_url) as session:
        rows = session.scalars(
            select(SavedProjectModel)
            .where(SavedProjectModel.user_id == clean_uid)
            .order_by(
                desc(SavedProjectModel.updated_at),
                desc(SavedProjectModel.created_at),
                desc(SavedProjectModel.id),
            )
        ).all()

        count_rows = session.execute(
            select(ChatSessionModel.repo_id, func.count(ChatSessionModel.id))
            .where(ChatSessionModel.user_id == clean_uid)
            .group_by(ChatSessionModel.repo_id)
        ).all()
        session_counts = {str(rid): int(cnt) for rid, cnt in count_rows}

    projects = [
        _to_saved_project_item(row, chat_sessions_count=session_counts.get(row.repo_id, 0))
        for row in rows
    ]
    return SavedProjectListResponse(projects=projects, total=len(projects))


def get_user_project(
    repo_id: str,
    user_id: str,
    *,
    custom_db_url: str | None = None,
) -> SavedProjectItem:
    """Return a single owned saved project or raise HTTP 404."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_repo_id = (repo_id or "").strip()
    require_repo_access(clean_repo_id, clean_uid, custom_db_url=custom_db_url)

    with get_db_session(custom_db_url) as session:
        row = session.scalar(
            select(SavedProjectModel).where(
                SavedProjectModel.repo_id == clean_repo_id,
                SavedProjectModel.user_id == clean_uid,
            )
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Repository not found.")

        chat_count = session.scalar(
            select(func.count(ChatSessionModel.id)).where(
                ChatSessionModel.user_id == clean_uid,
                ChatSessionModel.repo_id == clean_repo_id,
            )
        )

    return _to_saved_project_item(row, chat_sessions_count=int(chat_count or 0))


def delete_user_project(
    repo_id: str,
    user_id: str,
    *,
    vector_store: Any | None = None,
    chroma_persist_dir: str | None = None,
    custom_db_url: str | None = None,
) -> ProjectDeleteResponse:
    """Delete an owned project from ChromaDB, caches, and PostgreSQL cleanly.

    Rejects deletion if an ingestion job for *repo_id* is actively running or queued.
    """
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_repo_id = (repo_id or "").strip()
    require_repo_access(clean_repo_id, clean_uid, custom_db_url=custom_db_url)

    if is_project_ingestion_active(clean_repo_id):
        raise HTTPException(
            status_code=409,
            detail="Cannot delete project while ingestion is currently in progress. Please cancel or wait for completion.",
        )

    # Confirm project row exists before touching vector storage or caches.
    with get_db_session(custom_db_url) as session:
        existing_project = session.scalar(
            select(SavedProjectModel).where(
                SavedProjectModel.repo_id == clean_repo_id,
                SavedProjectModel.user_id == clean_uid,
            )
        )
        if existing_project is None:
            raise HTTPException(status_code=404, detail="Repository not found.")

    # Remove only this user's uniquely owned repository vectors first; if Chroma cleanup
    # fails, the PostgreSQL record stays intact so the user can retry cleanly.
    vstore = vector_store if vector_store is not None else get_vector_store()
    deleted_vectors = int(vstore.delete_repo(clean_repo_id) or 0)

    persist_dir = chroma_persist_dir
    if persist_dir is None and vector_store is not None:
        raw_dir = getattr(vector_store, "persist_dir", None)
        if raw_dir is not None:
            persist_dir = str(raw_dir)
    collection_name = getattr(vstore, "collection_name", None)
    invalidate_project_summary(
        clean_repo_id,
        collection_name=collection_name,
        persist_dir=persist_dir,
    )
    clear_project_memory_state(clean_repo_id)

    with get_db_session(custom_db_url) as session:
        deleted_sessions_res = session.execute(
            delete(ChatSessionModel).where(
                ChatSessionModel.user_id == clean_uid,
                ChatSessionModel.repo_id == clean_repo_id,
            )
        )
        deleted_projects_res = session.execute(
            delete(SavedProjectModel).where(
                SavedProjectModel.repo_id == clean_repo_id,
                SavedProjectModel.user_id == clean_uid,
            )
        )
        if int(deleted_projects_res.rowcount or 0) == 0:
            raise HTTPException(status_code=404, detail="Repository not found.")
        deleted_sessions = int(deleted_sessions_res.rowcount or 0)

    logger.info(
        "Deleted project repo_id=%s for user_id=%s (vectors=%d, chat_sessions=%d).",
        clean_repo_id,
        clean_uid,
        deleted_vectors,
        deleted_sessions,
    )
    return ProjectDeleteResponse(
        deleted=True,
        repo_id=clean_repo_id,
        deleted_vectors=deleted_vectors,
        deleted_chat_sessions=deleted_sessions,
        message=f"Project '{clean_repo_id}' deleted cleanly.",
    )


# ---------------------------------------------------------------------------
# Persistent Chat History CRUD
# ---------------------------------------------------------------------------


def _load_owned_session_row(
    session,
    *,
    session_id: str,
    user_id: str,
    expected_repo_id: str | None = None,
) -> ChatSessionModel:
    clean_sid = _clean_identifier(session_id, "session_id")
    clean_uid = _clean_identifier(user_id, "user_id")
    query = select(ChatSessionModel).where(
        ChatSessionModel.id == clean_sid,
        ChatSessionModel.user_id == clean_uid,
    )
    if expected_repo_id is not None:
        query = query.where(ChatSessionModel.repo_id == expected_repo_id)
    row = session.scalar(query)
    if row is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return row


def validate_owned_chat_session(
    user_id: str,
    repo_id: str,
    session_id: str,
    *,
    custom_db_url: str | None = None,
) -> str:
    """Verify that *session_id* belongs to *(user_id, repo_id)* or raise HTTP 404."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_repo_id = (repo_id or "").strip()
    require_repo_access(clean_repo_id, clean_uid, custom_db_url=custom_db_url)
    with get_db_session(custom_db_url) as session:
        row = _load_owned_session_row(
            session,
            session_id=session_id,
            user_id=clean_uid,
            expected_repo_id=clean_repo_id,
        )
        return row.id


def create_chat_session(
    user_id: str,
    repo_id: str,
    title: str | None = None,
    *,
    custom_db_url: str | None = None,
) -> ChatSessionItem:
    """Create a persistent chat session bound to *(user_id, repo_id)*."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_repo_id = (repo_id or "").strip()
    require_repo_access(clean_repo_id, clean_uid, custom_db_url=custom_db_url)
    clean_title = (title or "").strip()[:255] or DEFAULT_CHAT_TITLE
    now = _utc_now()

    with get_db_session(custom_db_url) as session:
        row = ChatSessionModel(
            id=uuid.uuid4().hex,
            user_id=clean_uid,
            repo_id=clean_repo_id,
            title=clean_title,
            created_at=now,
            updated_at=now,
        )
        session.add(row)
        session.flush()
        return _to_chat_session_item(row, message_count=0, last_message_preview=None)


def list_chat_sessions(
    user_id: str,
    repo_id: str,
    *,
    custom_db_url: str | None = None,
) -> ChatSessionListResponse:
    """List persistent chat sessions for an owned repository, newest activity first."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_repo_id = (repo_id or "").strip()
    require_repo_access(clean_repo_id, clean_uid, custom_db_url=custom_db_url)

    with get_db_session(custom_db_url) as session:
        rows = session.scalars(
            select(ChatSessionModel)
            .where(
                ChatSessionModel.user_id == clean_uid,
                ChatSessionModel.repo_id == clean_repo_id,
            )
            .order_by(
                desc(ChatSessionModel.updated_at),
                desc(ChatSessionModel.created_at),
                desc(ChatSessionModel.id),
            )
        ).all()

        session_ids = [r.id for r in rows]
        counts_by_sid: dict[str, int] = {}
        previews_by_sid: dict[str, str | None] = {}

        if session_ids:
            count_rows = session.execute(
                select(ChatMessageModel.session_id, func.count(ChatMessageModel.id))
                .where(ChatMessageModel.session_id.in_(session_ids))
                .group_by(ChatMessageModel.session_id)
            ).all()
            counts_by_sid = {str(sid): int(cnt) for sid, cnt in count_rows}

            latest_msgs = session.execute(
                select(ChatMessageModel.session_id, ChatMessageModel.content)
                .where(ChatMessageModel.session_id.in_(session_ids))
                .order_by(
                    ChatMessageModel.session_id,
                    desc(ChatMessageModel.created_at),
                    desc(ChatMessageModel.id),
                )
            ).all()
            for sid, content in latest_msgs:
                if sid not in previews_by_sid:
                    previews_by_sid[sid] = _truncate_preview(content)

    items = [
        _to_chat_session_item(
            row,
            message_count=counts_by_sid.get(row.id, 0),
            last_message_preview=previews_by_sid.get(row.id),
        )
        for row in rows
    ]
    return ChatSessionListResponse(sessions=items, total=len(items))


def get_chat_session(
    user_id: str,
    session_id: str,
    *,
    custom_db_url: str | None = None,
) -> ChatSessionDetailResponse:
    """Retrieve a single owned chat session and its ordered message history."""
    clean_uid = _clean_identifier(user_id, "user_id")
    with get_db_session(custom_db_url) as session:
        session_row = _load_owned_session_row(
            session,
            session_id=session_id,
            user_id=clean_uid,
        )
        require_repo_access(session_row.repo_id, clean_uid, custom_db_url=custom_db_url)

        msg_rows = session.scalars(
            select(ChatMessageModel)
            .where(ChatMessageModel.session_id == session_row.id)
            .order_by(asc(ChatMessageModel.created_at), asc(ChatMessageModel.id))
        ).all()

    last_preview = _truncate_preview(msg_rows[-1].content) if msg_rows else None
    return ChatSessionDetailResponse(
        session=_to_chat_session_item(
            session_row,
            message_count=len(msg_rows),
            last_message_preview=last_preview,
        ),
        messages=[_to_chat_message_item(m) for m in msg_rows],
    )


def rename_chat_session(
    user_id: str,
    session_id: str,
    title: str,
    *,
    custom_db_url: str | None = None,
) -> ChatSessionItem:
    """Rename an owned chat session cleanly."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_title = (title or "").strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Session title cannot be empty.")
    clean_title = clean_title[:255]

    with get_db_session(custom_db_url) as session:
        row = _load_owned_session_row(
            session,
            session_id=session_id,
            user_id=clean_uid,
        )
        require_repo_access(row.repo_id, clean_uid, custom_db_url=custom_db_url)
        row.title = clean_title
        row.updated_at = _utc_now()

        msg_count = session.scalar(
            select(func.count(ChatMessageModel.id)).where(ChatMessageModel.session_id == row.id)
        )
        latest_content = session.scalar(
            select(ChatMessageModel.content)
            .where(ChatMessageModel.session_id == row.id)
            .order_by(desc(ChatMessageModel.created_at), desc(ChatMessageModel.id))
            .limit(1)
        )
        session.flush()
        return _to_chat_session_item(
            row,
            message_count=int(msg_count or 0),
            last_message_preview=_truncate_preview(latest_content),
        )


def delete_chat_session(
    user_id: str,
    session_id: str,
    *,
    custom_db_url: str | None = None,
) -> ChatSessionDeleteResponse:
    """Delete an owned chat session and its cascaded messages."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_sid = _clean_identifier(session_id, "session_id")

    with get_db_session(custom_db_url) as session:
        row = _load_owned_session_row(
            session,
            session_id=clean_sid,
            user_id=clean_uid,
        )
        session.delete(row)

    return ChatSessionDeleteResponse(deleted=True, session_id=clean_sid)


def record_chat_exchange(
    user_id: str,
    repo_id: str,
    question: str,
    response: ChatResponse,
    *,
    session_id: str | None = None,
    search_mode: str | None = None,
    custom_db_url: str | None = None,
) -> str:
    """Atomically save a user question + assistant answer in an owned PostgreSQL chat session."""
    clean_uid = _clean_identifier(user_id, "user_id")
    clean_repo_id = (repo_id or "").strip()
    require_repo_access(clean_repo_id, clean_uid, custom_db_url=custom_db_url)

    t_user = _utc_now()
    t_bot = max(_utc_now(), t_user + timedelta(microseconds=1))
    serialized_citations = [c.model_dump() for c in response.citations]

    with get_db_session(custom_db_url) as session:
        if session_id and session_id.strip():
            chat_session = _load_owned_session_row(
                session,
                session_id=session_id,
                user_id=clean_uid,
                expected_repo_id=clean_repo_id,
            )
            if not chat_session.title or chat_session.title == DEFAULT_CHAT_TITLE:
                chat_session.title = _derive_session_title(question)
            chat_session.updated_at = t_bot
        else:
            chat_session = ChatSessionModel(
                id=uuid.uuid4().hex,
                user_id=clean_uid,
                repo_id=clean_repo_id,
                title=_derive_session_title(question),
                created_at=t_user,
                updated_at=t_bot,
            )
            session.add(chat_session)
            session.flush()

        user_msg = ChatMessageModel(
            id=uuid.uuid4().hex,
            session_id=chat_session.id,
            role="user",
            content=question,
            citations=[],
            search_mode=search_mode,
            is_error=False,
            created_at=t_user,
        )
        bot_msg = ChatMessageModel(
            id=uuid.uuid4().hex,
            session_id=chat_session.id,
            role="assistant",
            content=response.answer,
            citations=serialized_citations,
            search_mode=search_mode,
            retrieved_chunks_count=response.retrieved_chunks_count,
            distinct_files_count=response.distinct_files_count,
            retrieval_passes=response.retrieval_passes,
            evidence_scope=response.evidence_scope,
            query_intent=response.query_intent,
            is_error=False,
            created_at=t_bot,
        )
        session.add(user_msg)
        session.add(bot_msg)
        session.flush()
        return chat_session.id
