"""Resumable, batched local folder upload session manager.

Supports multi-batch folder uploads with strict security path validation,
incremental disk staging, idempotent retry of failed batches, disk space checks,
configurable limits, and automatic cleanup of expired or cancelled sessions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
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
    """In-memory descriptor for a disk-staged local folder upload session."""

    session_id: str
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
    status: str = "open"  # open | finalized | cancelled | failed
    uploaded_files_count: int = 0
    staged_files_count: int = 0
    ignored_files_count: int = 0
    uploaded_bytes: int = 0
    committed_paths: set[str] = field(default_factory=set)
    completed_batches: dict[int, UploadBatchResponse] = field(default_factory=dict)


_SESSIONS_LOCK = threading.Lock()
_UPLOAD_SESSIONS: dict[str, UploadSessionState] = {}
MAX_ACTIVE_UPLOAD_SESSIONS: int = 16


def _iso_from_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _to_response(state: UploadSessionState) -> UploadSessionResponse:
    return UploadSessionResponse(
        session_id=state.session_id,
        folder_name=state.folder_name,
        status=state.status,  # type: ignore[arg-type]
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


def cleanup_expired_upload_sessions(now_ts: float | None = None) -> int:
    """Clean up expired or abandoned open upload sessions and remove their temp dirs."""
    now = time.time() if now_ts is None else now_ts
    dirs_to_remove: list[Path] = []
    removed = 0

    with _SESSIONS_LOCK:
        stale_ids: list[str] = []
        for sid, state in _UPLOAD_SESSIONS.items():
            if state.status == "open" and now >= state.expires_at_ts:
                state.status = "failed"
                dirs_to_remove.append(state.tmp_dir)
                stale_ids.append(sid)
            elif state.status != "open" and len(_UPLOAD_SESSIONS) > MAX_ACTIVE_UPLOAD_SESSIONS:
                stale_ids.append(sid)

        for sid in stale_ids:
            _UPLOAD_SESSIONS.pop(sid, None)
            removed += 1

    for path in dirs_to_remove:
        shutil.rmtree(path, ignore_errors=True)
    return removed


def clear_all_upload_sessions() -> None:
    """Reset all tracked upload sessions and remove any un-finalized staging directories."""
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
    folder_name: str | None,
    total_files: int,
    total_bytes: int,
) -> UploadSessionResponse:
    """Validate declared upload scope, verify free disk space, and allocate a temp staging session."""
    from app.config import settings

    cleanup_expired_upload_sessions()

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
    )

    with _SESSIONS_LOCK:
        open_count = sum(1 for s in _UPLOAD_SESSIONS.values() if s.status == "open")
        if open_count >= MAX_ACTIVE_UPLOAD_SESSIONS:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise ing_mod.IngestionCapacityError(
                "Too many concurrent upload sessions active. Please finish or retry shortly."
            )
        _UPLOAD_SESSIONS[session_id] = state
        return _to_response(state)


def get_upload_session(session_id: str) -> UploadSessionResponse | None:
    """Return current session metadata snapshot if present."""
    cleanup_expired_upload_sessions()
    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(session_id)
        return _to_response(state) if state is not None else None


def _rollback_batch_files(written_files: Sequence[Path], repo_dir: Path) -> None:
    """Remove files created during a failed batch attempt without touching prior batches."""
    for fpath in written_files:
        try:
            if fpath.exists() or fpath.is_symlink():
                fpath.unlink()
        except OSError:
            pass
    # Prune empty parent directories up to repo_dir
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
) -> UploadBatchResponse:
    """Validate and transactionally stream one batch of files onto disk for *session_id*.

    If *batch_index* was already committed previously, returns the recorded response
    idempotently. If any validation/size error occurs while staging, files written by
    the failing attempt are rolled back so the caller can safely retry the same batch.
    """
    from app.config import settings

    cleanup_expired_upload_sessions()
    if batch_index < 0:
        raise ValueError("batch_index must be >= 0.")
    if not upload_items:
        raise ValueError("Upload batch must include at least one file.")

    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(session_id)
        if state is None:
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

    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(session_id)
        if state is None or state.status != "open":
            _rollback_batch_files(written_files, repo_dir)
            raise ValueError(f"Upload session '{session_id}' is no longer open.")

        if batch_index in state.completed_batches:
            # Another concurrent retry finished this exact batch; avoid double counting
            _rollback_batch_files(written_files, repo_dir)
            return state.completed_batches[batch_index].model_copy(update={"already_committed": True})

        for p in batch_paths:
            state.committed_paths.add(p)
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
        return batch_resp


def finalize_upload_session(session_id: str, auto_index: bool = True) -> IngestionSummary:
    """Finalize an open upload session and schedule background ingestion + cleanup ownership."""
    cleanup_expired_upload_sessions()
    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.get(session_id)
        if state is None:
            raise KeyError(f"Upload session '{session_id}' not found or expired.")
        if state.status != "open":
            raise ValueError(f"Upload session '{session_id}' cannot be finalized (status={state.status}).")
        if state.staged_files_count == 0:
            state.status = "failed"
            tmp_to_clean = state.tmp_dir
            _UPLOAD_SESSIONS.pop(session_id, None)
            shutil.rmtree(tmp_to_clean, ignore_errors=True)
            raise ValueError("No supported source code files were uploaded in this session.")

        state.status = "finalized"
        tmp_dir = state.tmp_dir
        repo_dir = state.repo_dir
        folder_name = state.folder_name
        pre_ignored = state.ignored_files_count

    try:
        summary = ing_mod.schedule_local_upload_ingestion(
            tmp_dir=tmp_dir,
            repo_dir=repo_dir,
            folder_name=folder_name,
            pre_ignored_count=pre_ignored,
            auto_index=auto_index,
        )
        with _SESSIONS_LOCK:
            _UPLOAD_SESSIONS.pop(session_id, None)
        return summary
    except Exception:
        with _SESSIONS_LOCK:
            _UPLOAD_SESSIONS.pop(session_id, None)
        raise


def cancel_upload_session(session_id: str) -> bool:
    """Cancel an upload session and delete any staged temporary files."""
    tmp_dir: Path | None = None
    with _SESSIONS_LOCK:
        state = _UPLOAD_SESSIONS.pop(session_id, None)
        if state is None:
            return False
        state.status = "cancelled"
        tmp_dir = state.tmp_dir
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return True
