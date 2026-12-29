"""Resumable, batched local folder upload session manager.

Supports multi-batch folder uploads with PostgreSQL session persistence, strict
security path validation, incremental disk staging, idempotent retry of failed
batches, disk space checks, configurable limits, backend restart recovery, and
automatic cleanup of expired or cancelled sessions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hmac
import logging
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from typing import Any, Sequence
import uuid

from app.schemas import (
    IngestionSummary,
    UploadBatchResponse,
    UploadSessionResponse,
)
from app.services import ingestor as ing_mod

logger = logging.getLogger(__name__)


@dataclass
class UploadSessionState:
    """In-memory descriptor mirroring a persisted local folder upload session."""

    session_id: str
    user_id: str
    folder_name: str
    tmp_dir: Path
    repo_dir: Path
    expected_total_files: int
    expected_total_bytes: int
    max_batch_files: int
    max_batch_bytes: int
    max_total_files: int
    max_total_bytes: int
    created_at_ts: float
    expires_at_ts: float
    created_at: str
    expires_at: str
    repo_id: str | None = None
    status: str = "open"  # open | finalized | cancelled | failed
    recoverable: bool = True
    recovery_status: str = "recoverable"  # recoverable | non_recoverable
    error_message: str | None = None
    uploaded_files_count: int = 0
    staged_files_count: int = 0
    ignored_files_count: int = 0
    uploaded_bytes: int = 0
    committed_paths: set[str] = field(default_factory=set)
    staged_paths: set[str] = field(default_factory=set)
    completed_batches: dict[int, UploadBatchResponse] = field(default_factory=dict)
    db_url: str | None = None


_SESSIONS_LOCK = threading.Lock()
_UPLOAD_SESSIONS: dict[str, UploadSessionState] = {}
MAX_ACTIVE_UPLOAD_SESSIONS: int = 16
MAX_USER_ACTIVE_UPLOAD_SESSIONS: int = 6


def _is_owner_match(owner_id: str | None, clean_user_id: str) -> bool:
    return bool(
        owner_id is not None
        and clean_user_id
        and owner_id
        and hmac.compare_digest(owner_id, clean_user_id)
    )


def _is_session_owner(state: UploadSessionState | None, clean_user_id: str) -> bool:
    return state is not None and _is_owner_match(state.user_id, clean_user_id)


def _iso_from_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _utc_dt_from_ts(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _resolve_upload_db_url(
    state_db_url: str | None = None,
    custom_db_url: str | None = None,
) -> str | None:
    """Resolve the PostgreSQL database URL for persistent upload session tracking."""
    if custom_db_url is not None:
        cleaned = custom_db_url.strip()
        return cleaned or None
    if state_db_url is not None and state_db_url.strip():
        return state_db_url.strip()
    from app import config as app_config

    raw = (app_config.settings.database_url or "").strip()
    return raw or None


def _to_response(state: UploadSessionState) -> UploadSessionResponse:
    is_recoverable = state.status == "open" and bool(state.recoverable)
    rec_status = "recoverable" if is_recoverable and state.recovery_status == "recoverable" else "non_recoverable"
    return UploadSessionResponse(
        session_id=state.session_id,
        folder_name=state.folder_name,
        repo_id=state.repo_id,
        status=state.status,  # type: ignore[arg-type]
        recoverable=is_recoverable,
        recovery_status=rec_status,  # type: ignore[arg-type]
        error_message=state.error_message,
        expected_total_files=state.expected_total_files,
        expected_total_bytes=state.expected_total_bytes,
        uploaded_files_count=state.uploaded_files_count,
        staged_files_count=state.staged_files_count,
        ignored_files_count=state.ignored_files_count,
        uploaded_bytes=state.uploaded_bytes,
        completed_batches=sorted(state.completed_batches.keys()),
        max_batch_files=state.max_batch_files,
        max_batch_bytes=state.max_batch_bytes,
        max_total_files=state.max_total_files,
        max_total_bytes=state.max_total_bytes,
        created_at=state.created_at,
        expires_at=state.expires_at,
    )


def _staged_files_intact(
    tmp_dir: Path,
    repo_dir: Path,
    staged_paths: set[str],
    staged_files_count: int,
) -> tuple[bool, str | None]:
    """Verify that staged upload directories and every committed source file still exist on disk."""
    try:
        if not tmp_dir.is_dir() or not repo_dir.is_dir():
            return (
                False,
                "Upload temporary staging directory is missing after restart. Please start a new upload.",
            )
        if staged_paths:
            for rel_str in sorted(staged_paths):
                rel_path = PurePosixPath(rel_str)
                candidate = repo_dir / rel_path
                if (
                    ing_mod._safe_relative_path(repo_dir, candidate) is None
                    or ing_mod.has_symlink_component(repo_dir, candidate)
                    or not candidate.is_file()
                ):
                    return (
                        False,
                        "Staged temporary upload files are missing or inaccessible after restart. Please start a new upload.",
                    )
        elif staged_files_count > 0:
            existing_count = sum(1 for item in repo_dir.rglob("*") if item.is_file())
            if existing_count < staged_files_count:
                return (
                    False,
                    "Staged temporary upload files are missing or incomplete after restart. Please start a new upload.",
                )
    except OSError:
        return (
            False,
            "Unable to verify staged temporary upload files after restart. Please start a new upload.",
        )
    return True, None


def _row_to_state(row: Any, *, db_url: str | None = None) -> UploadSessionState:
    tmp_dir = Path(str(row.tmp_dir))
    repo_dir = tmp_dir / "repo"

    created_dt = row.created_at
    if created_dt.tzinfo is None:
        created_dt = created_dt.replace(tzinfo=timezone.utc)
    else:
        created_dt = created_dt.astimezone(timezone.utc)

    expires_dt = row.expires_at
    if expires_dt.tzinfo is None:
        expires_dt = expires_dt.replace(tzinfo=timezone.utc)
    else:
        expires_dt = expires_dt.astimezone(timezone.utc)

    parsed_batches: dict[int, UploadBatchResponse] = {}
    raw_batches = row.completed_batches if isinstance(row.completed_batches, dict) else {}
    for k, payload in raw_batches.items():
        try:
            batch_idx = int(k)
            parsed_batches[batch_idx] = UploadBatchResponse.model_validate(payload)
        except Exception:
            continue

    committed = {str(p) for p in (row.committed_paths or []) if isinstance(p, str)}
    staged = {str(p) for p in (row.staged_paths or []) if isinstance(p, str)}
    status_val = str(row.status or "open")
    recoverable_val = bool(row.recoverable) and status_val == "open"
    recovery_status_val = (
        str(row.recovery_status or "recoverable")
        if recoverable_val
        else "non_recoverable"
    )

    return UploadSessionState(
        session_id=str(row.session_id),
        user_id=str(row.user_id),
        repo_id=str(row.repo_id) if row.repo_id else None,
        folder_name=str(row.folder_name),
        tmp_dir=tmp_dir,
        repo_dir=repo_dir,
        expected_total_files=int(row.expected_total_files or 0),
        expected_total_bytes=int(row.expected_total_bytes or 0),
        max_batch_files=int(row.max_batch_files or 1),
        max_batch_bytes=int(row.max_batch_bytes or 1024),
        max_total_files=int(row.max_total_files or 1),
        max_total_bytes=int(row.max_total_bytes or 1024),
        created_at_ts=created_dt.timestamp(),
        expires_at_ts=expires_dt.timestamp(),
        created_at=created_dt.isoformat(),
        expires_at=expires_dt.isoformat(),
        status=status_val,
        recoverable=recoverable_val,
        recovery_status=recovery_status_val,
        error_message=row.error_message,
        uploaded_files_count=int(row.uploaded_files_count or 0),
        staged_files_count=int(row.staged_files_count or 0),
        ignored_files_count=int(row.ignored_files_count or 0),
        uploaded_bytes=int(row.uploaded_bytes or 0),
        committed_paths=committed,
        staged_paths=staged,
        completed_batches=parsed_batches,
        db_url=db_url,
    )


def _serialize_completed_batches(
    batches: dict[int, UploadBatchResponse],
) -> dict[str, dict[str, Any]]:
    return {str(idx): resp.model_dump(mode="json") for idx, resp in batches.items()}


def _persist_new_session(state: UploadSessionState) -> None:
    db_url = _resolve_upload_db_url(state.db_url)
    if not db_url:
        return
    from app.services.database import UploadSessionModel, get_db_session

    now_dt = datetime.now(timezone.utc)
    created_dt = _utc_dt_from_ts(state.created_at_ts)
    expires_dt = _utc_dt_from_ts(state.expires_at_ts)
    with get_db_session(db_url) as session:
        session.add(
            UploadSessionModel(
                session_id=state.session_id,
                user_id=state.user_id,
                repo_id=state.repo_id,
                folder_name=state.folder_name,
                status=state.status,
                recoverable=state.recoverable,
                recovery_status=state.recovery_status,
                error_message=state.error_message,
                tmp_dir=str(state.tmp_dir),
                expected_total_files=state.expected_total_files,
                expected_total_bytes=state.expected_total_bytes,
                uploaded_files_count=state.uploaded_files_count,
                staged_files_count=state.staged_files_count,
                ignored_files_count=state.ignored_files_count,
                uploaded_bytes=state.uploaded_bytes,
                max_batch_files=state.max_batch_files,
                max_batch_bytes=state.max_batch_bytes,
                max_total_files=state.max_total_files,
                max_total_bytes=state.max_total_bytes,
                committed_paths=sorted(state.committed_paths),
                staged_paths=sorted(state.staged_paths),
                completed_batches=_serialize_completed_batches(state.completed_batches),
                expires_at=expires_dt,
                created_at=created_dt,
                updated_at=now_dt,
            )
        )


def _persist_session_update(
    state: UploadSessionState,
    *,
    custom_db_url: str | None = None,
) -> None:
    db_url = _resolve_upload_db_url(state.db_url, custom_db_url)
    if not db_url:
        return
    try:
        from app.services.database import UploadSessionModel, get_db_session

        now_dt = datetime.now(timezone.utc)
        expires_dt = _utc_dt_from_ts(state.expires_at_ts)
        with get_db_session(db_url) as session:
            row = session.get(UploadSessionModel, state.session_id)
            if row is None:
                return
            row.repo_id = state.repo_id
            row.status = state.status
            row.recoverable = bool(state.recoverable)
            row.recovery_status = state.recovery_status
            row.error_message = state.error_message
            row.uploaded_files_count = state.uploaded_files_count
            row.staged_files_count = state.staged_files_count
            row.ignored_files_count = state.ignored_files_count
            row.uploaded_bytes = state.uploaded_bytes
            row.committed_paths = sorted(state.committed_paths)
            row.staged_paths = sorted(state.staged_paths)
            row.completed_batches = _serialize_completed_batches(state.completed_batches)
            row.expires_at = expires_dt
            row.updated_at = now_dt
    except Exception as exc:
        from app.services.rag import sanitize_error_message

        logger.warning(
            "Failed persisting upload session update for session_id=%s: %s",
            state.session_id,
            sanitize_error_message(exc),
        )


def _load_session_from_db(
    session_id: str,
    *,
    user_id: str,
    custom_db_url: str | None = None,
) -> UploadSessionState | None:
    db_url = _resolve_upload_db_url(None, custom_db_url)
    if not db_url:
        return None
    from app.services.database import UploadSessionModel, get_db_session

    with get_db_session(db_url) as session:
        row = session.get(UploadSessionModel, session_id)
        if row is None or not _is_owner_match(str(row.user_id), user_id):
            return None
        return _row_to_state(row, db_url=db_url)


def _mark_session_non_recoverable(
    state: UploadSessionState,
    *,
    status: str = "failed",
    reason: str,
    custom_db_url: str | None = None,
) -> None:
    state.status = status
    state.recoverable = False
    state.recovery_status = "non_recoverable"
    state.error_message = reason
    with _SESSIONS_LOCK:
        _UPLOAD_SESSIONS.pop(state.session_id, None)
    _persist_session_update(state, custom_db_url=custom_db_url)
    shutil.rmtree(state.tmp_dir, ignore_errors=True)


def cleanup_expired_upload_sessions(
    now_ts: float | None = None,
    *,
    custom_db_url: str | None = None,
) -> int:
    """Clean up expired open upload sessions across memory and PostgreSQL and delete temp dirs."""
    now = time.time() if now_ts is None else now_ts
    now_dt = _utc_dt_from_ts(now)
    expired_states: list[UploadSessionState] = []
    expired_ids: set[str] = set()

    with _SESSIONS_LOCK:
        stale_ids: list[str] = []
        for sid, state in _UPLOAD_SESSIONS.items():
            if state.status == "open" and now >= state.expires_at_ts:
                state.status = "failed"
                state.recoverable = False
                state.recovery_status = "non_recoverable"
                state.error_message = "Upload session expired before completion. Please start a new upload."
                expired_states.append(state)
                expired_ids.add(sid)
                stale_ids.append(sid)
            elif state.status != "open" and len(_UPLOAD_SESSIONS) > MAX_ACTIVE_UPLOAD_SESSIONS:
                stale_ids.append(sid)

        for sid in stale_ids:
            _UPLOAD_SESSIONS.pop(sid, None)

    for state in expired_states:
        _persist_session_update(state, custom_db_url=custom_db_url)
        shutil.rmtree(state.tmp_dir, ignore_errors=True)

    removed = len(expired_ids)
    db_url = _resolve_upload_db_url(None, custom_db_url)
    if db_url:
        from sqlalchemy import select
        from app.services.database import UploadSessionModel, get_db_session

        db_dirs_to_remove: list[Path] = []
        with get_db_session(db_url) as session:
            rows = (
                session.execute(
                    select(UploadSessionModel).where(
                        UploadSessionModel.status == "open",
                        UploadSessionModel.expires_at <= now_dt,
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                row.status = "failed"
                row.recoverable = False
                row.recovery_status = "non_recoverable"
                row.error_message = "Upload session expired before completion. Please start a new upload."
                row.updated_at = now_dt
                if row.session_id not in expired_ids:
                    removed += 1
                    expired_ids.add(str(row.session_id))
                    db_dirs_to_remove.append(Path(str(row.tmp_dir)))

        for path in db_dirs_to_remove:
            shutil.rmtree(path, ignore_errors=True)

    return removed


def recover_upload_sessions(
    now_ts: float | None = None,
    *,
    custom_db_url: str | None = None,
) -> dict[str, int]:
    """Hydrate valid open upload sessions after a backend restart and mark broken ones non-recoverable.

    This operation is idempotent and safe to invoke repeatedly at startup.
    """
    stats = {"recovered": 0, "expired": 0, "invalidated": 0}
    db_url = _resolve_upload_db_url(None, custom_db_url)
    if not db_url:
        return stats

    from sqlalchemy import select
    from app.services.database import UploadSessionModel, get_db_session

    now = time.time() if now_ts is None else now_ts
    now_dt = _utc_dt_from_ts(now)
    dirs_to_remove: list[Path] = []
    hydrated_states: list[UploadSessionState] = []

    with get_db_session(db_url) as session:
        rows = (
            session.execute(
                select(UploadSessionModel).where(UploadSessionModel.status == "open")
            )
            .scalars()
            .all()
        )
        for row in rows:
            state = _row_to_state(row, db_url=db_url)
            if now >= state.expires_at_ts:
                row.status = "failed"
                row.recoverable = False
                row.recovery_status = "non_recoverable"
                row.error_message = "Upload session expired before completion. Please start a new upload."
                row.updated_at = now_dt
                dirs_to_remove.append(state.tmp_dir)
                stats["expired"] += 1
                continue

            intact, reason = _staged_files_intact(
                state.tmp_dir,
                state.repo_dir,
                state.staged_paths,
                state.staged_files_count,
            )
            if not intact:
                row.status = "failed"
                row.recoverable = False
                row.recovery_status = "non_recoverable"
                row.error_message = reason
                row.updated_at = now_dt
                dirs_to_remove.append(state.tmp_dir)
                stats["invalidated"] += 1
                continue

            if not row.recoverable or row.recovery_status != "recoverable" or row.error_message is not None:
                row.recoverable = True
                row.recovery_status = "recoverable"
                row.error_message = None
                row.updated_at = now_dt
            state.recoverable = True
            state.recovery_status = "recoverable"
            state.error_message = None
            hydrated_states.append(state)
            stats["recovered"] += 1

    with _SESSIONS_LOCK:
        for state in hydrated_states:
            if state.session_id not in _UPLOAD_SESSIONS:
                _UPLOAD_SESSIONS[state.session_id] = state

    for path in dirs_to_remove:
        shutil.rmtree(path, ignore_errors=True)

    return stats


def clear_all_upload_sessions() -> None:
    """Reset in-memory tracked upload sessions and remove any un-finalized staging directories."""
    dirs_to_remove: list[Path] = []
    with _SESSIONS_LOCK:
        for state in _UPLOAD_SESSIONS.values():
            if state.status == "open":
                dirs_to_remove.append(state.tmp_dir)
        _UPLOAD_SESSIONS.clear()
    for path in dirs_to_remove:
        shutil.rmtree(path, ignore_errors=True)


def create_upload_session(
    *,
    user_id: str,
    folder_name: str | None,
    total_files: int,
    total_bytes: int,
    custom_db_url: str | None = None,
) -> UploadSessionResponse:
    """Validate declared upload scope, verify free disk space, persist metadata, and stage directory."""
    from app.config import settings

    cleanup_expired_upload_sessions(custom_db_url=custom_db_url)

    clean_user_id = (user_id or "").strip()
    if not clean_user_id:
        raise ValueError("user_id is required to create an upload session.")

    if total_files <= 0:
        raise ValueError("total_files must be at least 1.")
    if total_bytes < 0:
        raise ValueError("total_bytes cannot be negative.")

    max_files = max(1, int(settings.max_files_per_repo))
    max_total_bytes = max(1, min(int(settings.max_upload_total_bytes), int(settings.max_repo_disk_bytes)))
    max_batch_files = max(1, int(settings.upload_batch_max_files))
    max_batch_bytes = max(1024, int(settings.upload_batch_max_bytes))

    if total_files > max_files:
        raise ValueError(
            f"Folder contains {total_files} files, exceeding the configured maximum of {max_files} files."
        )
    if total_bytes > max_total_bytes:
        raise ValueError(
            f"Folder size ({total_bytes} bytes) exceeds maximum allowed upload limit ({max_total_bytes} bytes)."
        )

    db_url = _resolve_upload_db_url(None, custom_db_url)
    tmp_dir = Path(ing_mod.tempfile.mkdtemp(prefix="codebase_rag_session_"))
    try:
        ing_mod.check_available_disk_space(tmp_dir, required_bytes=total_bytes)
        repo_dir = tmp_dir / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    now_ts = time.time()
    ttl = max(60, int(settings.upload_session_ttl_seconds))
    expires_ts = now_ts + ttl
    clean_folder = ing_mod.sanitize_upload_folder_name(folder_name)
    session_id = uuid.uuid4().hex[:16]

    state = UploadSessionState(
        session_id=session_id,
        user_id=clean_user_id,
        folder_name=clean_folder,
        tmp_dir=tmp_dir,
        repo_dir=repo_dir,
        expected_total_files=total_files,
        expected_total_bytes=total_bytes,
        max_batch_files=max_batch_files,
        max_batch_bytes=max_batch_bytes,
        max_total_files=max_files,
        max_total_bytes=max_total_bytes,
        created_at_ts=now_ts,
        expires_at_ts=expires_ts,
        created_at=_iso_from_ts(now_ts),
        expires_at=_iso_from_ts(expires_ts),
        db_url=db_url,
    )

    try:
        open_owners: dict[str, str] = {}
        with _SESSIONS_LOCK:
            for sid, existing in _UPLOAD_SESSIONS.items():
                if existing.status == "open":
                    open_owners[sid] = existing.user_id

        if db_url:
            from sqlalchemy import select
            from app.services.database import UploadSessionModel, get_db_session

            with get_db_session(db_url) as session:
                rows = session.execute(
                    select(UploadSessionModel.session_id, UploadSessionModel.user_id).where(
                        UploadSessionModel.status == "open"
                    )
                ).all()
                for row_sid, row_uid in rows:
                    open_owners.setdefault(str(row_sid), str(row_uid))

        user_open_count = sum(
            1 for owner in open_owners.values() if _is_owner_match(owner, clean_user_id)
        )
        if user_open_count >= MAX_USER_ACTIVE_UPLOAD_SESSIONS:
            raise ing_mod.IngestionCapacityError(
                "You have reached the active upload session limit. Please finish or cancel one before starting another."
            )
        if len(open_owners) >= MAX_ACTIVE_UPLOAD_SESSIONS:
            raise ing_mod.IngestionCapacityError(
                "Too many concurrent upload sessions active. Please finish or retry shortly."
            )

        _persist_new_session(state)
        with _SESSIONS_LOCK:
            _UPLOAD_SESSIONS[session_id] = state
        return _to_response(state)
    except Exception:
        with _SESSIONS_LOCK:
            _UPLOAD_SESSIONS.pop(session_id, None)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def get_upload_session(
    session_id: str,
    *,
    user_id: str,
    custom_db_url: str | None = None,
) -> UploadSessionResponse | None:
    """Return current session metadata snapshot if present and owned by *user_id*."""
    cleanup_expired_upload_sessions(custom_db_url=custom_db_url)
    clean_user_id = (user_id or "").strip()
    clean_sid = (session_id or "").strip()
    if not clean_user_id or not clean_sid:
        return None

    loaded_from_db = False
    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(clean_sid)

    if state is not None:
        if not _is_session_owner(state, clean_user_id):
            return None
    else:
        state = _load_session_from_db(clean_sid, user_id=clean_user_id, custom_db_url=custom_db_url)
        if state is None:
            return None
        loaded_from_db = True

    if state.status == "open":
        if time.time() >= state.expires_at_ts:
            _mark_session_non_recoverable(
                state,
                status="failed",
                reason="Upload session expired before completion. Please start a new upload.",
                custom_db_url=custom_db_url,
            )
            return _to_response(state)

        intact, reason = _staged_files_intact(
            state.tmp_dir,
            state.repo_dir,
            state.staged_paths,
            state.staged_files_count,
        )
        if not intact:
            _mark_session_non_recoverable(
                state,
                status="failed",
                reason=reason or "Staged upload files are missing on disk.",
                custom_db_url=custom_db_url,
            )
            return _to_response(state)

        if loaded_from_db:
            with _SESSIONS_LOCK:
                _UPLOAD_SESSIONS.setdefault(clean_sid, state)

    return _to_response(state)


def _rollback_batch_files(written_files: Sequence[Path], repo_dir: Path) -> None:
    """Remove files created during a failed batch attempt without touching prior batches."""
    for fpath in written_files:
        try:
            if fpath.exists() or fpath.is_symlink():
                fpath.unlink()
        except OSError:
            pass
    for fpath in written_files:
        parent = fpath.parent
        while parent != repo_dir and repo_dir in parent.parents:
            try:
                if not any(parent.iterdir()):
                    parent.rmdir()
                else:
                    break
            except OSError:
                break
            parent = parent.parent


def stage_upload_batch(
    *,
    session_id: str,
    batch_index: int,
    upload_items: Sequence[tuple[str, Any]],
    user_id: str,
    custom_db_url: str | None = None,
) -> UploadBatchResponse:
    """Validate and transactionally stream one batch of files onto disk for *session_id*.

    If *batch_index* was already committed previously, returns the recorded response
    idempotently. If any validation/size error occurs while staging, files written by
    the failing attempt are rolled back so the caller can safely retry the same batch.
    """
    from app.config import settings

    cleanup_expired_upload_sessions(custom_db_url=custom_db_url)
    clean_user_id = (user_id or "").strip()
    clean_sid = (session_id or "").strip()
    if batch_index < 0:
        raise ValueError("batch_index must be >= 0.")
    if not upload_items:
        raise ValueError("Upload batch must include at least one file.")

    loaded_from_db = False
    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(clean_sid)

    if state is None:
        state = _load_session_from_db(clean_sid, user_id=clean_user_id, custom_db_url=custom_db_url)
        if state is None:
            raise KeyError(f"Upload session '{session_id}' not found or expired.")
        loaded_from_db = True

    if not _is_session_owner(state, clean_user_id):
        raise KeyError(f"Upload session '{session_id}' not found or expired.")

    if state.status == "open":
        intact, reason = _staged_files_intact(
            state.tmp_dir,
            state.repo_dir,
            state.staged_paths,
            state.staged_files_count,
        )
        if not intact:
            _mark_session_non_recoverable(
                state,
                status="failed",
                reason=reason or "Staged upload files are missing on disk.",
                custom_db_url=custom_db_url,
            )
            raise ValueError(state.error_message or f"Upload session '{session_id}' is no longer recoverable.")

    with _SESSIONS_LOCK:
        if loaded_from_db and state.status == "open":
            state = _UPLOAD_SESSIONS.setdefault(clean_sid, state)
        elif clean_sid in _UPLOAD_SESSIONS:
            state = _UPLOAD_SESSIONS[clean_sid]

        if not _is_session_owner(state, clean_user_id):
            raise KeyError(f"Upload session '{session_id}' not found or expired.")
        if state.status != "open":
            raise ValueError(f"Upload session '{session_id}' is '{state.status}' and cannot accept batches.")
        if batch_index in state.completed_batches:
            cached = state.completed_batches[batch_index]
            return cached.model_copy(update={"already_committed": True})

        max_batch_files = state.max_batch_files
        max_batch_bytes = state.max_batch_bytes
        max_total_files = state.max_total_files
        max_total_bytes = state.max_total_bytes
        repo_dir = state.repo_dir
        committed_snapshot = set(state.committed_paths)
        prior_staged = state.staged_files_count
        prior_bytes = state.uploaded_bytes

    if len(upload_items) > max_batch_files:
        raise ValueError(
            f"Batch contains {len(upload_items)} files, exceeding batch limit of {max_batch_files}."
        )

    batch_seen_paths: set[str] = set()
    staged_in_batch = 0
    ignored_in_batch = 0
    batch_bytes = 0
    written_files: list[Path] = []
    batch_paths: list[str] = []
    batch_staged_paths: list[str] = []

    try:
        for raw_path, file_source in upload_items:
            rel_path: PurePosixPath = ing_mod.validate_uploaded_relative_path(raw_path)
            rel_str = rel_path.as_posix()

            if rel_str in committed_snapshot or rel_str in batch_seen_paths:
                raise ValueError(f"Duplicate relative file path in upload: '{rel_str}'.")
            batch_seen_paths.add(rel_str)

            if not ing_mod._is_staged_upload_eligible(rel_path):
                ignored_in_batch += 1
                batch_paths.append(rel_str)
                continue

            staged_in_batch += 1
            if prior_staged + staged_in_batch > max_total_files:
                raise ValueError(
                    f"Repository exceeds maximum allowed processed file limit ({max_total_files} files)."
                )

            dest_path = repo_dir / rel_path
            if ing_mod._safe_relative_path(repo_dir, dest_path) is None:
                raise ValueError(f"Unsafe staged path escapes upload root: '{rel_str}'.")

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if ing_mod.has_symlink_component(repo_dir, dest_path):
                raise ValueError(f"Unsafe symlink path rejected during upload: '{rel_str}'.")

            written_files.append(dest_path)
            batch_paths.append(rel_str)
            batch_staged_paths.append(rel_str)

            with dest_path.open("wb") as out_fh:
                if isinstance(file_source, (bytes, bytearray)):
                    chunk_bytes = bytes(file_source)
                    batch_bytes += len(chunk_bytes)
                    if batch_bytes > max_batch_bytes:
                        raise ValueError(
                            f"Batch size ({batch_bytes} bytes) exceeds per-batch limit ({max_batch_bytes} bytes)."
                        )
                    if prior_bytes + batch_bytes > max_total_bytes:
                        raise ValueError(
                            f"Uploaded folder size ({prior_bytes + batch_bytes} bytes) exceeds maximum allowed limit ({max_total_bytes} bytes)."
                        )
                    ing_mod.check_available_disk_space(repo_dir, required_bytes=len(chunk_bytes))
                    out_fh.write(chunk_bytes)
                else:
                    file_obj = getattr(file_source, "file", file_source)
                    try:
                        file_obj.seek(0)
                    except Exception:
                        pass
                    while True:
                        buf = file_obj.read(65536)
                        if not buf:
                            break
                        batch_bytes += len(buf)
                        if batch_bytes > max_batch_bytes:
                            raise ValueError(
                                f"Batch size ({batch_bytes} bytes) exceeds per-batch limit ({max_batch_bytes} bytes)."
                            )
                        if prior_bytes + batch_bytes > max_total_bytes:
                            raise ValueError(
                                f"Uploaded folder size ({prior_bytes + batch_bytes} bytes) exceeds maximum allowed limit ({max_total_bytes} bytes)."
                            )
                        out_fh.write(buf)
                    ing_mod.check_available_disk_space(repo_dir, required_bytes=0)
    except Exception:
        _rollback_batch_files(written_files, repo_dir)
        raise

    batch_resp: UploadBatchResponse
    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(clean_sid)
        if not _is_session_owner(state, clean_user_id):
            _rollback_batch_files(written_files, repo_dir)
            raise KeyError(f"Upload session '{session_id}' not found or expired.")
        assert state is not None
        if state.status != "open":
            _rollback_batch_files(written_files, repo_dir)
            raise ValueError(f"Upload session '{session_id}' is no longer open.")

        if batch_index in state.completed_batches:
            # Another concurrent retry finished this exact batch; avoid double counting
            _rollback_batch_files(written_files, repo_dir)
            return state.completed_batches[batch_index].model_copy(update={"already_committed": True})

        for p in batch_paths:
            state.committed_paths.add(p)
        for p in batch_staged_paths:
            state.staged_paths.add(p)
        state.uploaded_files_count += len(upload_items)
        state.staged_files_count += staged_in_batch
        state.ignored_files_count += ignored_in_batch
        state.uploaded_bytes += batch_bytes
        state.expires_at_ts = max(state.expires_at_ts, time.time() + max(60, int(settings.upload_session_ttl_seconds)))
        state.expires_at = _iso_from_ts(state.expires_at_ts)

        batch_resp = UploadBatchResponse(
            session_id=session_id,
            batch_index=batch_index,
            batch_files_received=len(upload_items),
            batch_files_staged=staged_in_batch,
            batch_files_ignored=ignored_in_batch,
            batch_bytes_received=batch_bytes,
            uploaded_files_count=state.uploaded_files_count,
            staged_files_count=state.staged_files_count,
            ignored_files_count=state.ignored_files_count,
            uploaded_bytes=state.uploaded_bytes,
            already_committed=False,
        )
        state.completed_batches[batch_index] = batch_resp

    _persist_session_update(state, custom_db_url=custom_db_url)
    return batch_resp


def finalize_upload_session(
    session_id: str,
    *,
    user_id: str,
    auto_index: bool = True,
    custom_db_url: str | None = None,
) -> IngestionSummary:
    """Finalize an open upload session and schedule background ingestion + cleanup ownership."""
    cleanup_expired_upload_sessions(custom_db_url=custom_db_url)
    clean_user_id = (user_id or "").strip()
    clean_sid = (session_id or "").strip()

    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(clean_sid)

    loaded_from_db = False
    if state is None:
        state = _load_session_from_db(clean_sid, user_id=clean_user_id, custom_db_url=custom_db_url)
        if state is None:
            raise KeyError(f"Upload session '{session_id}' not found or expired.")
        loaded_from_db = True

    if not _is_session_owner(state, clean_user_id):
        raise KeyError(f"Upload session '{session_id}' not found or expired.")

    with _SESSIONS_LOCK:
        if loaded_from_db and state.status == "open":
            state = _UPLOAD_SESSIONS.setdefault(clean_sid, state)
        elif clean_sid in _UPLOAD_SESSIONS:
            state = _UPLOAD_SESSIONS[clean_sid]

        if not _is_session_owner(state, clean_user_id):
            raise KeyError(f"Upload session '{session_id}' not found or expired.")
        if state.status != "open":
            raise ValueError(f"Upload session '{session_id}' cannot be finalized (status={state.status}).")
        if state.staged_files_count == 0:
            state.status = "failed"
            state.recoverable = False
            state.recovery_status = "non_recoverable"
            state.error_message = "No supported source code files were uploaded in this session."
            tmp_to_clean = state.tmp_dir
            _UPLOAD_SESSIONS.pop(clean_sid, None)
        else:
            tmp_to_clean = None
            intact, reason = _staged_files_intact(
                state.tmp_dir,
                state.repo_dir,
                state.staged_paths,
                state.staged_files_count,
            )
            if not intact:
                state.status = "failed"
                state.recoverable = False
                state.recovery_status = "non_recoverable"
                state.error_message = reason or "Staged upload files are missing on disk."
                tmp_to_clean = state.tmp_dir
                _UPLOAD_SESSIONS.pop(clean_sid, None)
            else:
                state.status = "finalized"
                state.recoverable = False
                state.recovery_status = "non_recoverable"
                tmp_dir = state.tmp_dir
                repo_dir = state.repo_dir
                folder_name = state.folder_name
                pre_ignored = state.ignored_files_count
                owner_user_id = state.user_id

    if state.status == "failed":
        _persist_session_update(state, custom_db_url=custom_db_url)
        if tmp_to_clean is not None:
            shutil.rmtree(tmp_to_clean, ignore_errors=True)
        raise ValueError(state.error_message or "Upload session cannot be finalized.")

    try:
        summary = ing_mod.schedule_local_upload_ingestion(
            tmp_dir=tmp_dir,
            repo_dir=repo_dir,
            folder_name=folder_name,
            pre_ignored_count=pre_ignored,
            auto_index=auto_index,
            user_id=owner_user_id,
            custom_db_url=custom_db_url or state.db_url,
        )
        state.repo_id = summary.repo_id
        _persist_session_update(state, custom_db_url=custom_db_url)
        with _SESSIONS_LOCK:
            _UPLOAD_SESSIONS.pop(clean_sid, None)
        return summary
    except Exception as exc:
        state.status = "failed"
        state.recoverable = False
        state.recovery_status = "non_recoverable"
        state.error_message = str(exc) or "Failed to schedule local upload ingestion."
        _persist_session_update(state, custom_db_url=custom_db_url)
        with _SESSIONS_LOCK:
            _UPLOAD_SESSIONS.pop(clean_sid, None)
        raise


def cancel_upload_session(
    session_id: str,
    *,
    user_id: str,
    custom_db_url: str | None = None,
) -> bool:
    """Cancel an owned upload session and delete any staged temporary files."""
    clean_user_id = (user_id or "").strip()
    clean_sid = (session_id or "").strip()
    if not clean_user_id or not clean_sid:
        return False

    state: UploadSessionState | None = None
    with _SESSIONS_LOCK:
        existing = _UPLOAD_SESSIONS.get(clean_sid)
        if existing is not None:
            if not _is_session_owner(existing, clean_user_id) or existing.status != "open":
                return False
            state = _UPLOAD_SESSIONS.pop(clean_sid, None)

    if state is None:
        loaded = _load_session_from_db(clean_sid, user_id=clean_user_id, custom_db_url=custom_db_url)
        if loaded is None or loaded.status != "open":
            return False
        state = loaded

    _mark_session_non_recoverable(
        state,
        status="cancelled",
        reason="Upload session cancelled by user.",
        custom_db_url=custom_db_url,
    )
    return True
