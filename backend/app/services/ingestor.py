"""Repository ingestion service.

Clones a public GitHub repository (shallow, depth 1), walks the file tree,
filters by extension allowlist, ignores generated / sensitive files, and
returns structured file data ready for the chunking and embedding pipeline.

Security invariants
-------------------
- Only public GitHub HTTPS URLs are accepted.
- Repository code is NEVER executed.
- Path traversal is prevented by normalizing all paths relative to the
  repository root and rejecting any path component that escapes it.
- Local filesystem paths are never exposed in API responses.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hmac
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

from app.schemas import IngestionStatusResponse, IngestionSummary, ProcessedFile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Regex for a valid public GitHub HTTPS URL
_GITHUB_URL_RE = re.compile(
    r"^https://github\.com/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+(\.git)?/?$"
)

# Source-code extensions we ingest (lowercase, with leading dot)
ALLOWED_EXTENSIONS: set[str] = {
    # Python & Notebooks
    ".py", ".ipynb",
    # JavaScript / TypeScript
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    # Web
    ".html", ".htm", ".css", ".scss", ".sass", ".less",
    # Data / Config
    ".json", ".yaml", ".yml", ".toml", ".xml", ".csv",
    # Documentation
    ".md", ".rst", ".txt",
    # Systems
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx",
    # JVM
    ".java", ".kt", ".kts", ".scala",
    # Other
    ".go", ".rs", ".rb", ".php", ".swift", ".r", ".R",
    ".sh", ".bash", ".zsh", ".bat", ".ps1",
    ".sql", ".graphql", ".gql",
    ".dockerfile",
}

# File names that are allowed even without an extension
ALLOWED_FILENAMES: set[str] = {
    "Dockerfile", "Makefile", "CMakeLists.txt", "Rakefile",
    ".gitignore", ".dockerignore", ".editorconfig",
}

# Directories to always ignore
IGNORED_DIRS: set[str] = {
    ".git", "node_modules", "venv", ".venv", "__pycache__",
    "dist", "build", ".tox", ".mypy_cache", ".ruff_cache",
    ".pytest_cache", "egg-info", ".eggs", ".idea", ".vscode",
    "vendor", "target", "out", "bin", "obj",
    ".ipynb_checkpoints",
}

# Sensitive file patterns (never ingest these)
SENSITIVE_PATTERNS: set[str] = {
    ".env", ".env.local", ".env.production", ".env.development",
    "id_rsa", "id_ed25519", "id_dsa",
    ".pem", ".key", ".p12", ".pfx", ".jks",
    "credentials.json", "service-account.json",
    ".npmrc", ".pypirc",
}

# Generated dependency lockfiles (high volume, zero semantic code value)
IGNORED_FILENAMES: set[str] = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "pipfile.lock",
    "composer.lock",
    "gemfile.lock",
    "bun.lockb",
}

# Default max file size in bytes (500 KB)
DEFAULT_MAX_FILE_SIZE: int = 500_000

# Map extensions to language names
EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "Python",
    ".ipynb": "Jupyter Notebook",
    ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".html": "HTML", ".htm": "HTML",
    ".css": "CSS", ".scss": "SCSS", ".sass": "SASS", ".less": "LESS",
    ".json": "JSON", ".yaml": "YAML", ".yml": "YAML",
    ".toml": "TOML", ".xml": "XML", ".csv": "CSV",
    ".md": "Markdown", ".rst": "reStructuredText", ".txt": "Text",
    ".c": "C", ".h": "C", ".cpp": "C++", ".hpp": "C++", ".cc": "C++", ".cxx": "C++",
    ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin", ".scala": "Scala",
    ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP", ".swift": "Swift",
    ".r": "R", ".R": "R",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".bat": "Batch", ".ps1": "PowerShell",
    ".sql": "SQL", ".graphql": "GraphQL", ".gql": "GraphQL",
    ".dockerfile": "Dockerfile",
}


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------

def validate_github_url(url: str) -> str:
    """Validate and normalize a GitHub HTTPS URL.

    Returns the cleaned URL or raises ValueError.
    """
    url = url.strip()
    if not url:
        raise ValueError("Repository URL must not be empty.")
    if not _GITHUB_URL_RE.match(url):
        raise ValueError(
            f"Invalid GitHub URL: '{url}'. "
            "Only public GitHub HTTPS URLs are supported "
            "(e.g. https://github.com/user/repo.git)."
        )
    # Normalize: ensure .git suffix for consistent cloning
    if not url.rstrip("/").endswith(".git"):
        url = url.rstrip("/") + ".git"
    return url


# ---------------------------------------------------------------------------
# File filtering helpers
# ---------------------------------------------------------------------------

def _is_ignored_dir(name: str) -> bool:
    """Return True if a directory name should be skipped."""
    lower = name.lower()
    return (
        lower in {d.lower() for d in IGNORED_DIRS}
        or lower.endswith(".egg-info")
    )


def _is_sensitive_file(file_path: PurePosixPath) -> bool:
    """Return True if the file matches a sensitive pattern."""
    name = file_path.name.lower()
    for pattern in SENSITIVE_PATTERNS:
        if name == pattern.lower() or name.endswith(pattern.lower()):
            return True
    return False


def _is_allowed_file(file_path: PurePosixPath) -> bool:
    """Return True if the file has an allowed extension or filename."""
    if file_path.name in ALLOWED_FILENAMES:
        return True
    ext = file_path.suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def _detect_language(file_path: PurePosixPath) -> str:
    """Detect language from file extension or name."""
    if file_path.name == "Dockerfile":
        return "Dockerfile"
    if file_path.name == "Makefile":
        return "Makefile"
    ext = file_path.suffix.lower()
    return EXTENSION_TO_LANGUAGE.get(ext, "Unknown")


def _is_binary_file(file_path: Path, sample_size: int = 8192) -> bool:
    """Heuristic check: read a sample and look for null bytes."""
    try:
        with open(file_path, "rb") as f:
            sample = f.read(sample_size)
        return b"\x00" in sample
    except (OSError, PermissionError):
        return True


def _is_noisy_xml_file(file_path: Path, rel_path: PurePosixPath, size: int, max_xml_size: int) -> bool:
    """Return True if XML file is a Haar cascade or large machine-generated numeric XML."""
    name = rel_path.name.lower()
    if name.startswith("haarcascade_"):
        return True
    if size > max_xml_size:
        return True
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read(4096)
        lower_head = head.lower()
        if "<opencv_storage>" in lower_head or ("<rects>" in lower_head and "<_>" in lower_head):
            return True
    except (OSError, PermissionError):
        return True
    return False


def _extract_notebook_content(raw_json: str) -> str | None:
    """Parse a Jupyter .ipynb JSON string and extract only code and markdown cells.

    Ignores cell outputs, base64 images, execution counts, and bulky metadata.
    Returns None if malformed or if no non-empty code/markdown cells exist.
    """
    try:
        nb = json.loads(raw_json)
    except Exception:
        return None

    if not isinstance(nb, dict):
        return None
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return None

    parts: list[str] = []
    for idx, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict):
            continue
        cell_type = cell.get("cell_type")
        if cell_type not in ("code", "markdown"):
            continue

        source = cell.get("source", "")
        if isinstance(source, list):
            text = "".join(str(line) for line in source)
        elif isinstance(source, str):
            text = source
        else:
            continue

        cleaned = text.strip()
        if not cleaned:
            continue

        # Strip embedded base64 data URIs if present in markdown/attachments
        cleaned = re.sub(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+", "[IMAGE_OMITTED]", cleaned)
        parts.append(f"# [Cell {idx}] ({cell_type})\n{cleaned}")

    if not parts:
        return None
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Safe path normalization
# ---------------------------------------------------------------------------

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_UNSAFE_LINK_EXTENSIONS = frozenset({".lnk", ".url", ".symlink"})
_ARCHIVE_EXTENSIONS = frozenset({".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"})


def sanitize_upload_folder_name(folder_name: str | None) -> str:
    """Return a clean display slug for an uploaded local folder name."""
    raw = (folder_name or "").strip().replace("\\", "/").strip("/")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip(".-")
    return safe[:80] or "local-folder"


def validate_uploaded_relative_path(raw_path: str) -> PurePosixPath:
    """Strictly validate an uploaded file's relative POSIX path.

    Rejects empty paths, null/control bytes, leading slashes, Windows drive prefixes,
    file:// URIs, '..' or '.' segments, empty path segments, colons, and link files.
    """
    if not raw_path or not raw_path.strip():
        raise ValueError("Uploaded file path must not be empty.")
    if "\x00" in raw_path or any(ord(ch) < 32 for ch in raw_path):
        raise ValueError("Uploaded file path contains unsafe control or null characters.")

    stripped = raw_path.strip()
    if stripped.startswith(("/", "\\")) or _DRIVE_PREFIX_RE.match(stripped):
        raise ValueError(f"Unsafe absolute or drive-prefixed upload path rejected: '{stripped}'.")
    if stripped.lower().startswith("file:"):
        raise ValueError(f"Unsafe URI upload path rejected: '{stripped}'.")
    if stripped.endswith(("/", "\\")):
        raise ValueError(f"Uploaded path must reference a file, not a directory: '{stripped}'.")

    normalized = stripped.replace("\\", "/")
    segments = normalized.split("/")
    for seg in segments:
        if seg in ("", ".", "..") or ":" in seg:
            raise ValueError(f"Unsafe path traversal or malformed segment in upload path: '{stripped}'.")

    rel_path = PurePosixPath(*segments)
    if rel_path.suffix.lower() in _UNSAFE_LINK_EXTENSIONS:
        raise ValueError(f"Unsafe link or shortcut file rejected: '{rel_path}'.")
    return rel_path


def _is_staged_upload_eligible(rel_path: PurePosixPath) -> bool:
    """Return True if an uploaded path should be written to staging for ingestion."""
    if any(_is_ignored_dir(part) for part in rel_path.parts[:-1]):
        return False
    if _is_sensitive_file(rel_path):
        return False
    if rel_path.name.lower() in IGNORED_FILENAMES:
        return False
    if rel_path.suffix.lower() in _ARCHIVE_EXTENSIONS:
        return False
    return _is_allowed_file(rel_path)


def _safe_relative_path(root: Path, file_path: Path) -> PurePosixPath | None:
    """Return a POSIX-normalized relative path, or None if traversal is detected."""
    try:
        rel = file_path.resolve().relative_to(root.resolve())
    except ValueError:
        return None  # Path escapes root — traversal attempt
    posix = PurePosixPath(rel.as_posix())
    # Double-check: no ".." components
    if ".." in posix.parts:
        return None
    return posix


def has_symlink_component(root: Path, dest_path: Path) -> bool:
    """Return True if *dest_path* or any intermediate directory inside *root* is a symlink."""
    cur = dest_path
    while cur != root:
        if cur.is_symlink():
            return True
        if cur.parent == cur:
            break
        cur = cur.parent
    return False


# ---------------------------------------------------------------------------
# Clone helper
# ---------------------------------------------------------------------------

def clone_repository(url: str, target_dir: Path) -> None:
    """Shallow-clone a Git repository into *target_dir*.

    Raises RuntimeError on failure.
    """
    result = subprocess.run(
        ["git", "clone", "--depth", "1", "--single-branch", url, str(target_dir)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git clone failed (exit {result.returncode}): {result.stderr.strip()}"
        )


# ---------------------------------------------------------------------------
# Walk & collect files (streaming-capable)
# ---------------------------------------------------------------------------

class IngestionCancelledError(RuntimeError):
    """Raised when an active ingestion job is cancelled by the user."""


def _existing_ancestor(path: Path) -> Path:
    """Return the nearest existing directory/path for disk space inspection."""
    current = path
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def check_available_disk_space(
    target_path: Path,
    required_bytes: int = 0,
    min_free_bytes: int | None = None,
) -> None:
    """Verify sufficient free disk space exists before staging or cloning."""
    from app.config import settings

    headroom = settings.min_free_disk_bytes if min_free_bytes is None else min_free_bytes
    probe = _existing_ancestor(target_path)
    usage = shutil.disk_usage(probe)
    needed = max(0, int(required_bytes))
    headroom_bytes = max(0, int(headroom))

    if needed > 0 and usage.free < needed:
        raise ValueError(
            f"Insufficient disk space: {usage.free} bytes free, need at least {needed} bytes."
        )
    if headroom_bytes > 0 and (usage.free - needed) < headroom_bytes:
        raise ValueError(
            f"Insufficient free disk headroom: {usage.free} bytes free, need {needed} bytes plus "
            f"{headroom_bytes} bytes safety reserve."
        )


def _safe_stat_and_filter_path(
    repo_root: Path,
    abs_path: Path,
    max_file_size: int,
) -> tuple[PurePosixPath, int, str] | None:
    """Validate path safety, extension allowlist, size, binary header, and XML/CSV noise rules."""
    if abs_path.is_symlink():
        return None
    rel_path = _safe_relative_path(repo_root, abs_path)
    if rel_path is None:
        return None
    if _is_sensitive_file(rel_path):
        return None
    if rel_path.name.lower() in IGNORED_FILENAMES:
        return None
    if not _is_allowed_file(rel_path):
        return None

    try:
        size = abs_path.stat().st_size
    except OSError:
        return None

    if size == 0:
        return None

    ext = rel_path.suffix.lower()
    raw_limit = max(max_file_size, 5_000_000) if ext == ".ipynb" else max_file_size
    if size > raw_limit:
        return None

    if _is_binary_file(abs_path):
        return None

    if ext == ".xml":
        from app.config import settings as _cfg

        if _is_noisy_xml_file(abs_path, rel_path, size, _cfg.xml_max_file_size_bytes):
            return None

    if ext == ".csv":
        from app.config import settings as _cfg

        if size > _cfg.csv_max_file_size_bytes:
            return None

    return rel_path, size, _detect_language(rel_path)


def _read_processed_file(
    abs_path: Path,
    rel_path: PurePosixPath,
    size: int,
    language: str,
    max_file_size: int,
) -> ProcessedFile | None:
    """Read a single pre-validated source file into a ProcessedFile model."""
    ext = rel_path.suffix.lower()
    try:
        content = abs_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, PermissionError):
        return None

    if ext == ".csv":
        from app.config import settings as _cfg

        csv_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        if csv_lines > _cfg.csv_max_lines:
            return None

    if ext == ".ipynb":
        extracted = _extract_notebook_content(content)
        if not extracted or len(extracted.encode("utf-8")) > max_file_size:
            return None
        content = extracted

    line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
    return ProcessedFile(
        file_path=str(rel_path),
        content=content,
        language=language,
        size_bytes=size,
        start_line=1,
        end_line=max(line_count, 1),
    )


def scan_eligible_file_paths(
    repo_root: Path,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    progress_callback: Callable[[int, int], None] | None = None,
    max_files: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[tuple[Path, PurePosixPath, int, str]], IngestionSummary]:
    """Scan *repo_root* cleanly and collect lightweight eligible file descriptors without buffering contents."""
    total_discovered = 0
    supported = 0
    ignored = 0
    descriptors: list[tuple[Path, PurePosixPath, int, str]] = []

    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        if cancel_check and cancel_check():
            raise IngestionCancelledError("Ingestion job cancelled during repository scan.")

        dirnames[:] = [
            d
            for d in dirnames
            if not _is_ignored_dir(d) and not (Path(dirpath) / d).is_symlink()
        ]

        for fname in filenames:
            total_discovered += 1
            abs_path = Path(dirpath) / fname
            validated = _safe_stat_and_filter_path(repo_root, abs_path, max_file_size)
            if validated is None:
                ignored += 1
                continue

            supported += 1
            descriptors.append((abs_path, *validated))
            if max_files is not None and len(descriptors) > max_files:
                raise ValueError(
                    f"Repository exceeds maximum allowed processed file limit ({max_files} files)."
                )

            if progress_callback and (len(descriptors) % 50 == 0):
                progress_callback(len(descriptors), total_discovered)

    if progress_callback:
        progress_callback(len(descriptors), total_discovered)

    summary = IngestionSummary(
        repo_id="",
        repo_url="",
        total_files_discovered=total_discovered,
        supported_files=supported,
        ignored_files=ignored,
        files_processed=len(descriptors),
        language_counts={},
        status="pending",
    )
    return descriptors, summary


def walk_and_collect(
    repo_root: Path,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    progress_callback: Callable[[int, int], None] | None = None,
    max_files: int | None = None,
) -> tuple[list[ProcessedFile], IngestionSummary]:
    """Walk a local directory tree and collect allowed source files.

    Returns (processed_files, partial_summary).
    The summary's repo_id, repo_url and status are filled in by the caller.
    """
    descriptors, scan_summary = scan_eligible_file_paths(
        repo_root,
        max_file_size=max_file_size,
        progress_callback=progress_callback,
        max_files=max_files,
    )
    processed_files: list[ProcessedFile] = []
    language_counts: dict[str, int] = {}
    extra_ignored = 0

    for abs_path, rel_path, size, language in descriptors:
        pf = _read_processed_file(abs_path, rel_path, size, language, max_file_size)
        if pf is None:
            extra_ignored += 1
            continue
        processed_files.append(pf)
        language_counts[language] = language_counts.get(language, 0) + 1

    if progress_callback:
        progress_callback(len(processed_files), scan_summary.total_files_discovered)

    summary = IngestionSummary(
        repo_id="",
        repo_url="",
        total_files_discovered=scan_summary.total_files_discovered,
        supported_files=max(0, scan_summary.supported_files - extra_ignored),
        ignored_files=scan_summary.ignored_files + extra_ignored,
        files_processed=len(processed_files),
        language_counts=language_counts,
        status="pending",
    )
    return processed_files, summary


# ---------------------------------------------------------------------------
# Top-level ingestion function
# ---------------------------------------------------------------------------

MAX_STORED_INGESTIONS: int = 16
MAX_TRACKED_JOBS: int = 100

# Bounded in-memory metadata store: repo_id -> (summary, optional raw files when unindexed)
_ingestion_store: OrderedDict[str, tuple[IngestionSummary, list[ProcessedFile]]] = OrderedDict()

# Thread-safe background job tracker & bounded single-worker executor
# (ensures sequential ChromaDB writes and bounded RAM usage)
_jobs_lock = threading.Lock()
_ingestion_jobs: OrderedDict[str, IngestionStatusResponse] = OrderedDict()
_job_owners: dict[str, str] = {}
_job_db_urls: dict[str, str] = {}
_active_urls: dict[tuple[str, str], str] = {}
_cancelled_jobs: set[str] = set()
_ingest_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest_worker")


def _is_job_owner(owner_id: str | None, clean_user_id: str) -> bool:
    return bool(
        owner_id is not None
        and clean_user_id
        and hmac.compare_digest(owner_id, clean_user_id)
    )


def _resolve_job_db_url(repo_id: str | None = None, custom_db_url: str | None = None) -> str | None:
    """Resolve the active PostgreSQL URL for persistent job state when configured."""
    if custom_db_url is not None:
        cleaned = custom_db_url.strip()
        return cleaned or None
    if repo_id:
        with _jobs_lock:
            stored = _job_db_urls.get(repo_id)
        if stored and stored.strip():
            return stored.strip()
    from app import config as app_config

    raw = (app_config.settings.database_url or "").strip()
    return raw or None


def _parse_utc_dt(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    cleaned = value.strip()
    if not cleaned:
        return None
    dt = datetime.fromisoformat(cleaned)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _job_model_to_status(row: Any) -> IngestionStatusResponse:
    """Convert a persisted IngestionJobModel ORM row to IngestionStatusResponse."""
    summary_obj: IngestionSummary | None = None
    if isinstance(row.summary_json, dict):
        try:
            summary_obj = IngestionSummary.model_validate(row.summary_json)
        except Exception:
            summary_obj = None

    started_dt = _parse_utc_dt(row.started_at)
    completed_dt = _parse_utc_dt(row.completed_at)
    return IngestionStatusResponse(
        repo_id=str(row.repo_id),
        repo_url=str(row.repo_url),
        current_stage=str(row.current_stage),
        status=str(row.status),
        progress_percentage=float(row.progress_percentage or 0.0),
        processed_files=int(row.processed_files or 0),
        total_files=int(row.total_files or 0),
        processed_chunks=int(row.processed_chunks or 0),
        total_chunks=int(row.total_chunks or 0),
        indexed_chunks=int(row.indexed_chunks or 0),
        error_message=row.error_message,
        started_at=started_dt.isoformat() if started_dt else None,
        completed_at=completed_dt.isoformat() if completed_dt else None,
        summary=summary_obj,
    )


def _persist_new_ingestion_job(
    *,
    repo_id: str,
    user_id: str,
    repo_url: str,
    source_mode: str,
    started_at_iso: str,
    custom_db_url: str | None = None,
) -> None:
    """Insert a newly scheduled ingestion job row into PostgreSQL."""
    db_url = _resolve_job_db_url(repo_id, custom_db_url)
    if not db_url:
        return
    from app.services.database import IngestionJobModel, get_db_session

    now_dt = _parse_utc_dt(started_at_iso) or datetime.now(timezone.utc)
    with get_db_session(db_url) as session:
        session.add(
            IngestionJobModel(
                repo_id=repo_id,
                user_id=user_id,
                repo_url=repo_url,
                source_mode=source_mode,
                status="queued",
                current_stage="queued",
                progress_percentage=0.0,
                processed_files=0,
                total_files=0,
                processed_chunks=0,
                total_chunks=0,
                indexed_chunks=0,
                error_message=None,
                summary_json=None,
                started_at=now_dt,
                completed_at=None,
                created_at=now_dt,
                updated_at=now_dt,
            )
        )


def _persist_job_update(
    repo_id: str,
    *,
    current_stage: str | None = None,
    status: str | None = None,
    progress_percentage: float | None = None,
    processed_files: int | None = None,
    total_files: int | None = None,
    processed_chunks: int | None = None,
    total_chunks: int | None = None,
    indexed_chunks: int | None = None,
    error_message: str | None = None,
    completed_at: str | None = None,
    summary: IngestionSummary | None = None,
    custom_db_url: str | None = None,
) -> None:
    """Persist a background ingestion job transition safely into PostgreSQL."""
    db_url = _resolve_job_db_url(repo_id, custom_db_url)
    if not db_url:
        return
    try:
        from sqlalchemy import func, update
        from app.services.database import IngestionJobModel, get_db_session

        now_dt = datetime.now(timezone.utc)
        values: dict[str, Any] = {"updated_at": now_dt}
        if current_stage is not None:
            values["current_stage"] = current_stage
        if status is not None:
            values["status"] = status
        if progress_percentage is not None:
            bounded = round(max(0.0, min(100.0, float(progress_percentage))), 1)
            values["progress_percentage"] = func.greatest(
                IngestionJobModel.progress_percentage, bounded
            )
        if processed_files is not None:
            values["processed_files"] = int(processed_files)
        if total_files is not None:
            values["total_files"] = int(total_files)
        if processed_chunks is not None:
            values["processed_chunks"] = int(processed_chunks)
        if total_chunks is not None:
            values["total_chunks"] = int(total_chunks)
        if indexed_chunks is not None:
            values["indexed_chunks"] = int(indexed_chunks)
        if error_message is not None:
            values["error_message"] = error_message
        if completed_at is not None:
            values["completed_at"] = _parse_utc_dt(completed_at)
        if summary is not None:
            values["summary_json"] = summary.model_dump(mode="json")

        with get_db_session(db_url) as session:
            if status == "completed":
                stmt = (
                    update(IngestionJobModel)
                    .where(
                        IngestionJobModel.repo_id == repo_id,
                        IngestionJobModel.status.in_(("queued", "running")),
                        IngestionJobModel.current_stage.notin_(("cancelling", "cancelled")),
                    )
                    .values(**values)
                )
            elif status == "failed":
                if current_stage == "failed":
                    # Never downgrade an already cancelled job back to generic failed
                    values_no_stage = {k: v for k, v in values.items() if k != "current_stage"}
                    session.execute(
                        update(IngestionJobModel)
                        .where(
                            IngestionJobModel.repo_id == repo_id,
                            IngestionJobModel.status != "completed",
                            IngestionJobModel.current_stage == "cancelled",
                        )
                        .values(**values_no_stage)
                    )
                    stmt = (
                        update(IngestionJobModel)
                        .where(
                            IngestionJobModel.repo_id == repo_id,
                            IngestionJobModel.status != "completed",
                            IngestionJobModel.current_stage != "cancelled",
                        )
                        .values(**values)
                    )
                else:
                    stmt = (
                        update(IngestionJobModel)
                        .where(
                            IngestionJobModel.repo_id == repo_id,
                            IngestionJobModel.status != "completed",
                        )
                        .values(**values)
                    )
            elif current_stage == "cancelling":
                stmt = (
                    update(IngestionJobModel)
                    .where(
                        IngestionJobModel.repo_id == repo_id,
                        IngestionJobModel.status.in_(("queued", "running")),
                    )
                    .values(**values)
                )
            else:
                stmt = (
                    update(IngestionJobModel)
                    .where(
                        IngestionJobModel.repo_id == repo_id,
                        IngestionJobModel.status.in_(("queued", "running")),
                        IngestionJobModel.current_stage.notin_(("cancelling", "cancelled")),
                    )
                    .values(**values)
                )
            session.execute(stmt)
    except Exception as exc:
        from app.services.rag import sanitize_error_message

        logger.warning(
            "Failed persisting ingestion job update for repo_id=%s: %s",
            repo_id,
            sanitize_error_message(exc),
        )


def recover_interrupted_ingestion_jobs(
    custom_db_url: str | None = None,
) -> dict[str, int]:
    """Detect and safely finalize queued/running/cancelling jobs left behind by a restart.

    Idempotent: running multiple times leaves already-terminal jobs and projects untouched.
    Never restarts cancelled jobs and never deletes/modifies ChromaDB vectors or completed data.
    """
    db_url = _resolve_job_db_url(None, custom_db_url)
    summary_counts = {
        "recovered_jobs": 0,
        "recovered_cancelled_jobs": 0,
        "recovered_projects": 0,
    }
    if not db_url:
        return summary_counts

    from sqlalchemy import select, update
    from app.services.database import IngestionJobModel, SavedProjectModel, get_db_session

    now_dt = datetime.now(timezone.utc)
    recovered_snapshots: list[tuple[str, str, IngestionStatusResponse]] = []

    with get_db_session(db_url) as session:
        interrupted_rows = session.scalars(
            select(IngestionJobModel)
            .where(IngestionJobModel.status.in_(("queued", "running")))
            .with_for_update()
        ).all()

        for row in interrupted_rows:
            was_cancelling = str(row.current_stage) == "cancelling"
            prev_stage = str(row.current_stage or "queued")
            next_stage = "cancelled" if was_cancelling else "failed"
            next_msg = (
                "Ingestion job was cancelled and interrupted by a backend restart before completion."
                if was_cancelling
                else f"Ingestion job was interrupted during '{prev_stage}' stage due to a backend restart. Please retry ingestion."
            )
            row.status = "failed"
            row.current_stage = next_stage
            row.indexed_chunks = 0
            row.error_message = next_msg
            row.completed_at = now_dt
            row.updated_at = now_dt

            proj_res = session.execute(
                update(SavedProjectModel)
                .where(
                    SavedProjectModel.repo_id == row.repo_id,
                    SavedProjectModel.indexing_status != "completed",
                )
                .values(indexing_status="failed", indexed_chunks=0, updated_at=now_dt)
            )
            summary_counts["recovered_jobs"] += 1
            if was_cancelling:
                summary_counts["recovered_cancelled_jobs"] += 1
            if int(proj_res.rowcount or 0) > 0:
                summary_counts["recovered_projects"] += int(proj_res.rowcount or 0)

            recovered_snapshots.append((row.repo_id, row.user_id, _job_model_to_status(row)))

        orphan_proj_res = session.execute(
            update(SavedProjectModel)
            .where(SavedProjectModel.indexing_status.in_(("queued", "running")))
            .values(indexing_status="failed", indexed_chunks=0, updated_at=now_dt)
        )
        summary_counts["recovered_projects"] += int(orphan_proj_res.rowcount or 0)

    if recovered_snapshots:
        with _jobs_lock:
            for rid, uid, snap in recovered_snapshots:
                if rid in _ingestion_jobs:
                    _ingestion_jobs[rid] = snap
                    _job_owners[rid] = uid
                _cancelled_jobs.discard(rid)
                for key in [k for k, active_rid in _active_urls.items() if active_rid == rid]:
                    _active_urls.pop(key, None)

    return summary_counts


def _safe_update_project_status(
    repo_id: str,
    *,
    user_id: str | None,
    indexing_status: str,
    summary: IngestionSummary | None = None,
    custom_db_url: str | None = None,
) -> None:
    """Persist ingestion status updates in PostgreSQL without breaking background cleanup."""
    clean_uid = (user_id or "").strip() if isinstance(user_id, str) else ""
    if not clean_uid:
        return
    try:
        from app.services.auth import update_project_index_status

        kwargs: dict[str, Any] = {
            "user_id": clean_uid,
            "indexing_status": indexing_status,
            "custom_db_url": custom_db_url,
        }
        if summary is not None:
            is_failed = indexing_status == "failed"
            kwargs.update(
                total_files_discovered=summary.total_files_discovered,
                supported_files=summary.supported_files,
                ignored_files=summary.ignored_files,
                files_processed=summary.files_processed,
                total_chunks=summary.total_chunks,
                indexed_chunks=0 if is_failed else summary.indexed_chunks,
                language_counts=summary.language_counts,
            )
        update_project_index_status(repo_id, **kwargs)
    except Exception as exc:
        from app.services.rag import sanitize_error_message

        logger.warning(
            "Failed updating PostgreSQL project status for repo_id=%s: %s",
            repo_id,
            sanitize_error_message(exc),
        )


def is_ingestion_cancelled(repo_id: str) -> bool:
    """Return True if cancellation has been requested for *repo_id*."""
    with _jobs_lock:
        return repo_id in _cancelled_jobs


def cancel_ingestion(
    repo_id: str,
    *,
    user_id: str | None = None,
    custom_db_url: str | None = None,
) -> bool:
    """Request cancellation of an owned queued or running ingestion job."""
    clean_id = (repo_id or "").strip()
    clean_user_id = (user_id or "").strip() if isinstance(user_id, str) else ""
    if not clean_id:
        return False

    queued_owner_id: str | None = None
    queued_db_url: str | None = None
    running_db_url: str | None = None
    was_queued = False
    was_running = False
    cancelled_at_iso: str | None = None

    with _jobs_lock:
        job = _ingestion_jobs.get(clean_id)
        if job is not None:
            if job.status not in ("queued", "running"):
                return False
            owner_id = _job_owners.get(clean_id)
            if user_id is not None and not _is_job_owner(owner_id, clean_user_id):
                return False
            _cancelled_jobs.add(clean_id)
            if job.status == "queued":
                was_queued = True
                queued_owner_id = owner_id
                queued_db_url = _job_db_urls.get(clean_id)
                cancelled_at_iso = _utc_now_iso()
                _ingestion_jobs[clean_id] = job.model_copy(
                    update={
                        "current_stage": "cancelled",
                        "status": "failed",
                        "indexed_chunks": 0,
                        "error_message": "Ingestion job cancelled by user.",
                        "completed_at": cancelled_at_iso,
                    }
                )
                url_keys = [key for key, rid in _active_urls.items() if rid == clean_id]
                for key in url_keys:
                    _active_urls.pop(key, None)
            else:
                was_running = True
                running_db_url = _job_db_urls.get(clean_id)
                _ingestion_jobs[clean_id] = job.model_copy(
                    update={
                        "current_stage": "cancelling",
                        "error_message": "Cancellation requested. Stopping background task...",
                    }
                )

    if was_queued:
        _persist_job_update(
            clean_id,
            current_stage="cancelled",
            status="failed",
            indexed_chunks=0,
            error_message="Ingestion job cancelled by user.",
            completed_at=cancelled_at_iso,
            custom_db_url=custom_db_url or queued_db_url,
        )
        _safe_update_project_status(
            clean_id,
            user_id=queued_owner_id,
            indexing_status="failed",
            custom_db_url=custom_db_url or queued_db_url,
        )
        return True

    if was_running:
        _persist_job_update(
            clean_id,
            current_stage="cancelling",
            error_message="Cancellation requested. Stopping background task...",
            custom_db_url=custom_db_url or running_db_url,
        )
        return True

    # Fallback: check PostgreSQL when job is not cached in memory (e.g., queued DB row across worker)
    db_url = _resolve_job_db_url(clean_id, custom_db_url)
    if not db_url:
        return False

    from app.services.database import IngestionJobModel, get_db_session

    db_owner_id: str | None = None
    now_dt = datetime.now(timezone.utc)
    with get_db_session(db_url) as session:
        row = session.get(IngestionJobModel, clean_id)
        if row is None or row.status not in ("queued", "running"):
            return False
        if user_id is not None and not _is_job_owner(str(row.user_id), clean_user_id):
            return False
        db_owner_id = str(row.user_id)
        row.current_stage = "cancelled"
        row.status = "failed"
        row.indexed_chunks = 0
        row.error_message = "Ingestion job cancelled by user."
        row.completed_at = now_dt
        row.updated_at = now_dt

    _safe_update_project_status(
        clean_id,
        user_id=db_owner_id,
        indexing_status="failed",
        custom_db_url=db_url,
    )
    return True


def _record_ingestion(
    repo_id: str,
    summary: IngestionSummary,
    processed_files: list[ProcessedFile],
    retain_files: bool = False,
) -> None:
    """Store bounded ingestion metadata while avoiding raw source retention after indexing."""
    stored_files = processed_files if retain_files else []
    with _jobs_lock:
        _ingestion_store[repo_id] = (summary, stored_files)
        _ingestion_store.move_to_end(repo_id)
        while len(_ingestion_store) > MAX_STORED_INGESTIONS:
            _ingestion_store.popitem(last=False)


def _prune_terminal_jobs_locked() -> None:
    """Evict oldest completed/failed jobs when _ingestion_jobs exceeds MAX_TRACKED_JOBS."""
    while len(_ingestion_jobs) >= MAX_TRACKED_JOBS:
        evict_id = next(
            (
                rid
                for rid, job in _ingestion_jobs.items()
                if job.status in ("completed", "failed")
            ),
            None,
        )
        if evict_id is None:
            break
        _ingestion_jobs.pop(evict_id, None)
        _job_owners.pop(evict_id, None)
        _job_db_urls.pop(evict_id, None)


def count_active_ingestion_jobs() -> int:
    """Return number of currently queued or running background ingestion jobs."""
    with _jobs_lock:
        return sum(1 for job in _ingestion_jobs.values() if job.status in ("queued", "running"))


class DuplicateIngestionError(RuntimeError):
    """Raised when an ingestion job for the same repository URL is already active."""


class IngestionCapacityError(RuntimeError):
    """Raised when the server active/queued ingestion queue has reached its limit."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _update_job(
    repo_id: str,
    *,
    current_stage: str | None = None,
    status: str | None = None,
    progress_percentage: float | None = None,
    processed_files: int | None = None,
    total_files: int | None = None,
    processed_chunks: int | None = None,
    total_chunks: int | None = None,
    indexed_chunks: int | None = None,
    error_message: str | None = None,
    completed_at: str | None = None,
    summary: IngestionSummary | None = None,
) -> None:
    """Thread-safely update a background ingestion job and persist significant updates to PostgreSQL."""
    should_persist = False
    persisted_args: dict[str, Any] | None = None
    job_db_url: str | None = None

    with _jobs_lock:
        job = _ingestion_jobs.get(repo_id)
        if job is None:
            return
        is_cancelled = repo_id in _cancelled_jobs
        if is_cancelled and status not in ("failed",):
            # Do not overwrite cancelling/cancelled state with late worker progress callbacks
            if status == "completed":
                return
            current_stage = "cancelling"
        updates: dict[str, Any] = {}
        if current_stage is not None:
            updates["current_stage"] = current_stage
        if status is not None:
            updates["status"] = status
        if progress_percentage is not None:
            bounded = max(0.0, min(100.0, float(progress_percentage)))
            # Keep progress strictly monotonic (never regress)
            updates["progress_percentage"] = round(max(job.progress_percentage, bounded), 1)
        if processed_files is not None:
            updates["processed_files"] = processed_files
        if total_files is not None:
            updates["total_files"] = total_files
        if processed_chunks is not None:
            updates["processed_chunks"] = processed_chunks
        if total_chunks is not None:
            updates["total_chunks"] = total_chunks
        if indexed_chunks is not None:
            updates["indexed_chunks"] = indexed_chunks
        if error_message is not None:
            updates["error_message"] = error_message
        if completed_at is not None:
            updates["completed_at"] = completed_at
        if summary is not None:
            updates["summary"] = summary

        updated_job = job.model_copy(update=updates)
        _ingestion_jobs[repo_id] = updated_job
        job_db_url = _job_db_urls.get(repo_id)

        stage_changed = current_stage is not None and current_stage != job.current_stage
        status_changed = status is not None and status != job.status
        terminal_or_meta = (
            completed_at is not None
            or summary is not None
            or error_message is not None
            or status in ("completed", "failed")
        )
        pct_jump = (
            progress_percentage is not None
            and (updated_job.progress_percentage - job.progress_percentage) >= 5.0
        )
        should_persist = bool(stage_changed or status_changed or terminal_or_meta or pct_jump)
        if should_persist:
            persisted_args = {
                "current_stage": updated_job.current_stage,
                "status": updated_job.status,
                "progress_percentage": updated_job.progress_percentage,
                "processed_files": updated_job.processed_files,
                "total_files": updated_job.total_files,
                "processed_chunks": updated_job.processed_chunks,
                "total_chunks": updated_job.total_chunks,
                "indexed_chunks": updated_job.indexed_chunks,
                "error_message": updated_job.error_message,
                "completed_at": updated_job.completed_at,
                "summary": updated_job.summary,
                "custom_db_url": job_db_url,
            }

    if should_persist and persisted_args is not None:
        _persist_job_update(repo_id, **persisted_args)


def get_ingestion_status(
    repo_id: str,
    *,
    user_id: str | None = None,
    custom_db_url: str | None = None,
) -> IngestionStatusResponse | None:
    """Return a snapshot of a background ingestion job's status from memory or PostgreSQL."""
    clean_id = (repo_id or "").strip()
    if not clean_id:
        return None
    clean_user_id = (user_id or "").strip() if isinstance(user_id, str) else ""
    with _jobs_lock:
        job = _ingestion_jobs.get(clean_id)
        if job is not None:
            owner_id = _job_owners.get(clean_id)
            if user_id is not None and owner_id is not None and not _is_job_owner(owner_id, clean_user_id):
                return None
            return job.model_copy(deep=True)

    db_url = _resolve_job_db_url(clean_id, custom_db_url)
    if not db_url:
        return None

    from app.services.database import IngestionJobModel, get_db_session

    with get_db_session(db_url) as session:
        row = session.get(IngestionJobModel, clean_id)
        if row is None:
            return None
        if user_id is not None and not _is_job_owner(str(row.user_id), clean_user_id):
            return None
        return _job_model_to_status(row)


def is_project_ingestion_active(
    repo_id: str,
    *,
    custom_db_url: str | None = None,
) -> bool:
    """Return True if *repo_id* currently has a queued or running ingestion job."""
    clean_id = (repo_id or "").strip()
    if not clean_id:
        return False
    with _jobs_lock:
        job = _ingestion_jobs.get(clean_id)
        if job is not None:
            return job.status in ("queued", "running")

    db_url = _resolve_job_db_url(clean_id, custom_db_url)
    if not db_url:
        return False
    from app.services.database import IngestionJobModel, get_db_session

    with get_db_session(db_url) as session:
        row = session.get(IngestionJobModel, clean_id)
        return bool(row is not None and row.status in ("queued", "running"))


def clear_project_memory_state(
    repo_id: str,
    *,
    custom_db_url: str | None = None,
) -> None:
    """Remove terminal job tracking and cached files for a deleted project."""
    clean_id = (repo_id or "").strip()
    if not clean_id:
        return
    with _jobs_lock:
        job = _ingestion_jobs.get(clean_id)
        if job is not None and job.status in ("queued", "running"):
            return
        _ingestion_jobs.pop(clean_id, None)
        _job_owners.pop(clean_id, None)
        _job_db_urls.pop(clean_id, None)
        _cancelled_jobs.discard(clean_id)
        _ingestion_store.pop(clean_id, None)
        for key in [k for k, rid in _active_urls.items() if rid == clean_id]:
            _active_urls.pop(key, None)

    db_url = _resolve_job_db_url(clean_id, custom_db_url)
    if not db_url:
        return
    try:
        from sqlalchemy import delete
        from app.services.database import IngestionJobModel, get_db_session

        with get_db_session(db_url) as session:
            session.execute(
                delete(IngestionJobModel).where(
                    IngestionJobModel.repo_id == clean_id,
                    IngestionJobModel.status.notin_(("queued", "running")),
                )
            )
    except Exception:
        pass


def _directory_size_bytes(root: Path) -> int:
    """Compute total regular file bytes under *root* safely without following symlinks."""
    total = 0
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            try:
                total += fpath.stat().st_size
            except OSError:
                continue
    return total


def _process_and_index_directory(
    *,
    repo_dir: Path,
    repo_id: str,
    repo_url: str,
    max_file_size: int | None = None,
    auto_index: bool = False,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    max_repo_disk_bytes: int | None = None,
    max_files: int | None = None,
    max_chunks: int | None = None,
    pre_ignored_count: int = 0,
) -> IngestionSummary:
    """Walk an already-acquired directory, enforce limits, and incrementally chunk, embed, and index."""
    from app.config import settings

    effective_file_limit = settings.max_file_size_bytes if max_file_size is None else max_file_size
    disk_limit = settings.max_repo_disk_bytes if max_repo_disk_bytes is None else max_repo_disk_bytes
    files_limit = settings.max_files_per_repo if max_files is None else max_files
    chunks_limit = settings.max_chunks_per_repo if max_chunks is None else max_chunks

    def _emit(payload: dict[str, Any]) -> None:
        if progress_callback:
            progress_callback(payload)

    def _check_not_cancelled() -> None:
        if is_ingestion_cancelled(repo_id):
            raise IngestionCancelledError("Ingestion job cancelled by user.")

    _check_not_cancelled()

    if disk_limit > 0:
        dir_bytes = _directory_size_bytes(repo_dir)
        if dir_bytes > disk_limit:
            raise ValueError(
                f"Repository size ({dir_bytes} bytes) exceeds maximum allowed limit ({disk_limit} bytes)."
            )

    _emit({"current_stage": "scanning", "status": "running", "progress_percentage": 12.0})

    def _scan_progress(proc_count: int, disc_count: int) -> None:
        pct = 12.0 + (8.0 * (proc_count / max(1, disc_count + pre_ignored_count)))
        _emit({
            "current_stage": "scanning",
            "processed_files": proc_count,
            "total_files": disc_count + pre_ignored_count,
            "progress_percentage": min(20.0, pct),
        })

    if not auto_index:
        processed_files, walked_summary = walk_and_collect(
            repo_dir,
            effective_file_limit,
            progress_callback=_scan_progress,
            max_files=files_limit if files_limit > 0 else None,
        )
        summary = IngestionSummary(
            repo_id=repo_id,
            repo_url=repo_url,
            total_files_discovered=walked_summary.total_files_discovered + pre_ignored_count,
            supported_files=walked_summary.supported_files,
            ignored_files=walked_summary.ignored_files + pre_ignored_count,
            files_processed=walked_summary.files_processed,
            language_counts=walked_summary.language_counts,
            status="completed",
            ingestion_status="completed",
            indexing_status="skipped",
            total_chunks=0,
            indexed_chunks=0,
            indexing_error=None,
            error=None,
        )
        _record_ingestion(repo_id, summary, processed_files, retain_files=True)
        return summary

    # Streaming / incremental mode for auto_index=True so large repos never buffer all source files in RAM
    from app.services.chunker import chunk_processed_files
    from app.services import pipeline as pipeline_mod
    from app.services.pipeline import index_repository_files

    descriptors, scan_summary = scan_eligible_file_paths(
        repo_dir,
        max_file_size=effective_file_limit,
        progress_callback=_scan_progress,
        max_files=files_limit if files_limit > 0 else None,
        cancel_check=lambda: is_ingestion_cancelled(repo_id),
    )

    vstore = vector_store or pipeline_mod.get_vector_store(collection_name=settings.active_collection_name)
    file_batch_size = max(1, int(settings.ingest_file_batch_size))
    total_descriptors = len(descriptors)
    total_discovered = scan_summary.total_files_discovered + pre_ignored_count
    language_counts: dict[str, int] = {}
    files_processed_count = 0
    extra_ignored_count = 0
    total_chunks_count = 0
    indexed_chunks_count = 0

    summary = IngestionSummary(
        repo_id=repo_id,
        repo_url=repo_url,
        total_files_discovered=total_discovered,
        supported_files=scan_summary.supported_files,
        ignored_files=scan_summary.ignored_files + pre_ignored_count,
        files_processed=0,
        language_counts={},
        status="completed",
        ingestion_status="completed",
        indexing_status="completed" if total_descriptors == 0 else "pending",
        total_chunks=0,
        indexed_chunks=0,
        indexing_error=None,
        error=None,
    )

    if total_descriptors == 0:
        _record_ingestion(repo_id, summary, [], retain_files=False)
        return summary

    _emit({
        "current_stage": "parsing",
        "processed_files": 0,
        "total_files": total_descriptors,
        "progress_percentage": 22.0,
    })

    def _rollback_repo_vectors() -> None:
        try:
            vstore.delete_repo(repo_id)
        except Exception as rollback_err:
            logger.warning("Rollback failed for repo '%s': %s", repo_id, rollback_err)

    indexing_failed_msg: str | None = None

    for start_idx in range(0, total_descriptors, file_batch_size):
        try:
            _check_not_cancelled()
        except IngestionCancelledError:
            _rollback_repo_vectors()
            raise

        batch_descs = descriptors[start_idx : start_idx + file_batch_size]
        batch_files: list[ProcessedFile] = []
        for abs_path, rel_path, size, language in batch_descs:
            pf = _read_processed_file(abs_path, rel_path, size, language, effective_file_limit)
            if pf is None:
                extra_ignored_count += 1
                continue
            batch_files.append(pf)
            files_processed_count += 1
            language_counts[language] = language_counts.get(language, 0) + 1

        if not batch_files:
            continue

        batch_chunks = chunk_processed_files(batch_files, repo_id=repo_id)
        batch_files.clear()
        batch_files = []

        if chunks_limit > 0 and (total_chunks_count + len(batch_chunks)) > chunks_limit:
            total_over = total_chunks_count + len(batch_chunks)
            batch_chunks.clear()
            _rollback_repo_vectors()
            raise ValueError(
                f"Repository generated {total_over} chunks, exceeding maximum allowed limit ({chunks_limit})."
            )

        total_chunks_count += len(batch_chunks)
        batch_end_file = min(total_descriptors, start_idx + len(batch_descs))
        base_pct = 22.0 + (75.0 * (start_idx / max(1, total_descriptors)))
        next_pct = 22.0 + (75.0 * (batch_end_file / max(1, total_descriptors)))

        _emit({
            "current_stage": "parsing",
            "processed_files": files_processed_count,
            "total_files": total_descriptors,
            "total_chunks": total_chunks_count,
            "progress_percentage": min(97.0, base_pct),
        })

        if batch_chunks:
            def _batch_progress(stage: str, proc_c: int, tot_c: int, idx_c: int) -> None:
                frac = (proc_c if stage == "embedding" else idx_c) / max(1, tot_c)
                pct = base_pct + (next_pct - base_pct) * frac
                _emit({
                    "current_stage": stage,
                    "processed_files": files_processed_count,
                    "total_files": total_descriptors,
                    "processed_chunks": total_chunks_count - len(batch_chunks) + proc_c,
                    "total_chunks": total_chunks_count,
                    "indexed_chunks": indexed_chunks_count + idx_c,
                    "progress_percentage": min(98.5, pct),
                })

            try:
                num_in_store, _ = index_repository_files(
                    repo_id=repo_id,
                    processed_files=[],
                    embedding_service=embedding_service,
                    vector_store=vstore,
                    precomputed_chunks=batch_chunks,
                    progress_callback=_batch_progress,
                    cancel_check=lambda: is_ingestion_cancelled(repo_id),
                )
                indexed_chunks_count = max(indexed_chunks_count, int(num_in_store))
            except IngestionCancelledError:
                _rollback_repo_vectors()
                batch_chunks.clear()
                raise
            except Exception as exc:
                indexing_failed_msg = str(exc)
                logger.error(
                    "Automatic indexing failed for repo '%s' (%s): %s",
                    repo_url,
                    repo_id,
                    indexing_failed_msg,
                )
                _rollback_repo_vectors()
                batch_chunks.clear()
                break
            finally:
                batch_chunks.clear()

        if total_descriptors >= file_batch_size:
            gc.collect()

    try:
        _check_not_cancelled()
    except IngestionCancelledError:
        _rollback_repo_vectors()
        raise

    summary.supported_files = max(0, scan_summary.supported_files - extra_ignored_count)
    summary.ignored_files = scan_summary.ignored_files + pre_ignored_count + extra_ignored_count
    summary.files_processed = files_processed_count
    summary.language_counts = language_counts
    summary.total_chunks = total_chunks_count

    if indexing_failed_msg is not None:
        summary.indexing_status = "failed"
        summary.indexing_error = f"Indexing failed: {indexing_failed_msg}"
        summary.indexed_chunks = 0
    else:
        summary.indexed_chunks = indexed_chunks_count if total_chunks_count > 0 else 0
        summary.indexing_status = "completed"

    _record_ingestion(repo_id, summary, [], retain_files=False)
    return summary


def ingest_repository(
    repo_url: str,
    max_file_size: int | None = None,
    auto_index: bool = False,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    repo_id: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    max_repo_disk_bytes: int | None = None,
    max_files: int | None = None,
    max_chunks: int | None = None,
) -> IngestionSummary:
    """Full ingestion pipeline: validate URL -> clone -> stream scan -> chunk -> embed -> index."""
    from app.config import settings

    clean_url = validate_github_url(repo_url)
    repo_id = repo_id or uuid.uuid4().hex[:12]

    tmp_dir = tempfile.mkdtemp(prefix="codebase_rag_")
    clone_dir = Path(tmp_dir) / "repo"

    try:
        expected_headroom = settings.max_repo_disk_bytes if max_repo_disk_bytes is None else max_repo_disk_bytes
        check_available_disk_space(Path(tmp_dir), required_bytes=min(max(0, expected_headroom), 104_857_600))
        if is_ingestion_cancelled(repo_id):
            raise IngestionCancelledError("Ingestion job cancelled by user.")
        if progress_callback:
            progress_callback({"current_stage": "cloning", "status": "running", "progress_percentage": 5.0})
        clone_repository(clean_url, clone_dir)
        return _process_and_index_directory(
            repo_dir=clone_dir,
            repo_id=repo_id,
            repo_url=clean_url,
            max_file_size=max_file_size,
            auto_index=auto_index,
            embedding_service=embedding_service,
            vector_store=vector_store,
            progress_callback=progress_callback,
            max_repo_disk_bytes=max_repo_disk_bytes,
            max_files=max_files,
            max_chunks=max_chunks,
        )
    except Exception as exc:
        clean_url_val = clean_url if "clean_url" in locals() else repo_url
        repo_id_val = repo_id if "repo_id" in locals() else ""
        return IngestionSummary(
            repo_id=repo_id_val,
            repo_url=clean_url_val,
            status="failed",
            ingestion_status="failed",
            indexing_status="failed",
            error=str(exc),
            indexing_error=None,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _finalize_background_job(
    repo_id: str,
    summary: IngestionSummary,
    *,
    was_cancelled: bool = False,
) -> None:
    """Update background job state from final IngestionSummary."""
    cancelled_outcome = was_cancelled or (
        isinstance(summary.error, str) and "cancelled" in summary.error.lower()
    )
    if cancelled_outcome:
        _update_job(
            repo_id,
            current_stage="cancelled",
            status="failed",
            indexed_chunks=0,
            error_message=summary.error or "Ingestion job cancelled by user.",
            completed_at=_utc_now_iso(),
        )
    elif summary.status == "failed" or summary.ingestion_status == "failed":
        _update_job(
            repo_id,
            current_stage="failed",
            status="failed",
            error_message=summary.error or "Repository ingestion failed.",
            completed_at=_utc_now_iso(),
        )
    elif summary.indexing_status == "failed":
        _update_job(
            repo_id,
            current_stage="failed",
            status="failed",
            processed_files=summary.files_processed,
            total_files=summary.total_files_discovered,
            total_chunks=summary.total_chunks,
            indexed_chunks=0,
            error_message=summary.indexing_error or "Vector indexing failed.",
            completed_at=_utc_now_iso(),
        )
    else:
        _update_job(
            repo_id,
            current_stage="completed",
            status="completed",
            progress_percentage=100.0,
            processed_files=summary.files_processed,
            total_files=summary.total_files_discovered,
            processed_chunks=summary.total_chunks,
            total_chunks=summary.total_chunks,
            indexed_chunks=summary.indexed_chunks,
            completed_at=_utc_now_iso(),
            summary=summary,
        )


def _next_unique_repo_id_locked() -> str:
    """Generate a unique 12-character repository ID while holding _jobs_lock."""
    for _ in range(16):
        candidate = uuid.uuid4().hex[:12]
        if candidate not in _ingestion_jobs and candidate not in _ingestion_store:
            return candidate
    raise RuntimeError("Failed to generate a unique repository identifier.")


def _publish_terminal_job_outcome(
    repo_id: str,
    summary: IngestionSummary | None,
    unhandled_error: str | None = None,
    *,
    clean_url: str | None = None,
    user_id: str | None = None,
    custom_db_url: str | None = None,
) -> None:
    """Release tracking state, persist DB outcome, and publish final job status."""
    with _jobs_lock:
        was_cancelled = repo_id in _cancelled_jobs
        _cancelled_jobs.discard(repo_id)
        owner_id = user_id or _job_owners.get(repo_id)
        effective_db_url = custom_db_url if custom_db_url is not None else _job_db_urls.get(repo_id)
        if clean_url is not None and owner_id:
            active_key = (owner_id, clean_url)
            if _active_urls.get(active_key) == repo_id:
                _active_urls.pop(active_key, None)
        for key in [k for k, rid in _active_urls.items() if rid == repo_id]:
            _active_urls.pop(key, None)

    if was_cancelled and summary is not None and summary.status != "failed":
        try:
            from app.config import settings
            from app.services.vector_store import get_vector_store

            get_vector_store(collection_name=settings.active_collection_name).delete_repo(repo_id)
        except Exception:
            pass
        summary = summary.model_copy(
            update={
                "status": "failed",
                "ingestion_status": "failed",
                "indexing_status": "failed",
                "indexed_chunks": 0,
                "error": "Ingestion job cancelled by user.",
                "indexing_error": None,
            }
        )

    if summary is not None:
        is_failed = (
            was_cancelled
            or summary.status == "failed"
            or summary.ingestion_status == "failed"
            or summary.indexing_status == "failed"
        )
        _safe_update_project_status(
            repo_id,
            user_id=owner_id,
            indexing_status="failed" if is_failed else "completed",
            summary=summary,
            custom_db_url=effective_db_url,
        )
    elif unhandled_error is not None:
        _safe_update_project_status(
            repo_id,
            user_id=owner_id,
            indexing_status="failed",
            custom_db_url=effective_db_url,
        )

    try:
        if summary is not None:
            _finalize_background_job(repo_id, summary, was_cancelled=was_cancelled)
        elif unhandled_error is not None:
            _update_job(
                repo_id,
                current_stage="cancelled" if was_cancelled else "failed",
                status="failed",
                error_message="Ingestion job cancelled by user." if was_cancelled else unhandled_error,
                completed_at=_utc_now_iso(),
            )
    except Exception as exc:
        logger.exception("Failed finalizing background job '%s': %s", repo_id, exc)
        _update_job(
            repo_id,
            current_stage="failed",
            status="failed",
            error_message=str(exc),
            completed_at=_utc_now_iso(),
        )


def _execute_background_ingestion(
    repo_id: str,
    clean_url: str,
    auto_index: bool,
    *,
    user_id: str | None = None,
    custom_db_url: str | None = None,
) -> None:
    """Worker entrypoint for background GitHub repository ingestion."""
    summary: IngestionSummary | None = None
    unhandled_error: str | None = None
    try:
        if is_ingestion_cancelled(repo_id):
            summary = IngestionSummary(
                repo_id=repo_id,
                repo_url=clean_url,
                status="failed",
                ingestion_status="failed",
                indexing_status="failed",
                error="Ingestion job cancelled by user.",
                indexing_error=None,
            )
        else:
            _safe_update_project_status(
                repo_id,
                user_id=user_id,
                indexing_status="running",
                custom_db_url=custom_db_url,
            )
            summary = ingest_repository(
                repo_url=clean_url,
                auto_index=auto_index,
                repo_id=repo_id,
                progress_callback=lambda data: _update_job(repo_id, **data),
            )
    except Exception as exc:
        logger.exception("Unhandled error in background ingestion job '%s': %s", repo_id, exc)
        unhandled_error = str(exc)

    _publish_terminal_job_outcome(
        repo_id,
        summary,
        unhandled_error,
        clean_url=clean_url,
        user_id=user_id,
        custom_db_url=custom_db_url,
    )


def stage_uploaded_directory(
    upload_items: Sequence[tuple[str, Any]],
    *,
    max_repo_disk_bytes: int | None = None,
    max_files: int | None = None,
) -> tuple[Path, Path, int]:
    """Validate and stage uploaded multipart files into an isolated temporary folder.

    *upload_items* is a sequence of (raw_relative_path, file_obj_or_bytes).
    Returns (tmp_dir, repo_dir, pre_ignored_count).
    Always cleans up *tmp_dir* on validation/limit failure.
    """
    from app.config import settings

    if not upload_items:
        raise ValueError("No files were uploaded. Please select a project folder.")

    disk_limit = settings.max_repo_disk_bytes if max_repo_disk_bytes is None else max_repo_disk_bytes
    files_limit = settings.max_files_per_repo if max_files is None else max_files

    if files_limit > 0 and len(upload_items) > max(files_limit * 4, files_limit + 50):
        raise ValueError(
            f"Too many uploaded files ({len(upload_items)}). Maximum allowed repository files is {files_limit}."
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="codebase_rag_upload_"))
    repo_dir = tmp_dir / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    try:
        check_available_disk_space(tmp_dir, required_bytes=0)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    seen_paths: set[str] = set()
    staged_count = 0
    ignored_count = 0
    total_bytes = 0

    try:
        for raw_path, file_source in upload_items:
            rel_path = validate_uploaded_relative_path(raw_path)
            rel_str = rel_path.as_posix()
            if rel_str in seen_paths:
                raise ValueError(f"Duplicate relative file path in upload: '{rel_str}'.")
            seen_paths.add(rel_str)

            if not _is_staged_upload_eligible(rel_path):
                ignored_count += 1
                continue

            staged_count += 1
            if files_limit > 0 and staged_count > files_limit:
                raise ValueError(
                    f"Repository exceeds maximum allowed processed file limit ({files_limit} files)."
                )

            dest_path = repo_dir / rel_path
            if _safe_relative_path(repo_dir, dest_path) is None:
                raise ValueError(f"Unsafe staged path escapes upload root: '{rel_str}'.")

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if has_symlink_component(repo_dir, dest_path):
                raise ValueError(f"Unsafe symlink path rejected during upload: '{rel_str}'.")

            with dest_path.open("wb") as out_fh:
                if isinstance(file_source, (bytes, bytearray)):
                    chunk_bytes = bytes(file_source)
                    total_bytes += len(chunk_bytes)
                    if disk_limit > 0 and total_bytes > disk_limit:
                        raise ValueError(
                            f"Uploaded folder size ({total_bytes} bytes) exceeds maximum allowed limit ({disk_limit} bytes)."
                        )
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
                        total_bytes += len(buf)
                        if disk_limit > 0 and total_bytes > disk_limit:
                            raise ValueError(
                                f"Uploaded folder size ({total_bytes} bytes) exceeds maximum allowed limit ({disk_limit} bytes)."
                            )
                        out_fh.write(buf)

        if staged_count == 0:
            raise ValueError("No supported source code files were found in the uploaded folder.")

        return tmp_dir, repo_dir, ignored_count
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _reserve_and_register_owned_job(
    *,
    user_id: str,
    repo_url: str,
    source_mode: str,
    display_name: str,
    active_url_key: tuple[str, str] | None = None,
    custom_db_url: str | None = None,
) -> tuple[str, str | None]:
    """Reserve a background job slot, register PostgreSQL ownership, and return (repo_id, db_url)."""
    from app import config as app_config
    from app.services.auth import DuplicateRepositoryOwnershipError, register_project_owner

    clean_user_id = (user_id or "").strip()
    if not clean_user_id:
        raise ValueError("user_id is required to schedule ingestion.")

    effective_db_url = custom_db_url
    if effective_db_url is None and app_config.settings.database_url:
        effective_db_url = app_config.settings.database_url

    for attempt in range(3):
        with _jobs_lock:
            if active_url_key is not None:
                existing_id = _active_urls.get(active_url_key)
                if existing_id:
                    existing_job = _ingestion_jobs.get(existing_id)
                    existing_owner = _job_owners.get(existing_id)
                    if existing_job and existing_job.status in ("queued", "running"):
                        if _is_job_owner(existing_owner, clean_user_id):
                            raise DuplicateIngestionError(
                                f"Ingestion is already in progress for '{active_url_key[1]}' (repo_id={existing_id})."
                            )
                        raise DuplicateIngestionError(
                            f"Ingestion is already in progress for '{active_url_key[1]}'."
                        )

            active_count = sum(
                1 for job in _ingestion_jobs.values() if job.status in ("queued", "running")
            )
            limit = app_config.settings.max_queued_ingestion_jobs
            if limit > 0 and active_count >= limit:
                raise IngestionCapacityError(
                    f"Ingestion queue is currently full ({active_count} active jobs). Please try again shortly."
                )

            started_iso = _utc_now_iso()
            repo_id = _next_unique_repo_id_locked()
            _prune_terminal_jobs_locked()
            _ingestion_jobs[repo_id] = IngestionStatusResponse(
                repo_id=repo_id,
                repo_url=repo_url,
                current_stage="queued",
                status="queued",
                progress_percentage=0.0,
                started_at=started_iso,
            )
            _job_owners[repo_id] = clean_user_id
            if effective_db_url:
                _job_db_urls[repo_id] = effective_db_url
            if active_url_key is not None:
                _active_urls[active_url_key] = repo_id

        try:
            register_project_owner(
                repo_id=repo_id,
                user_id=clean_user_id,
                repo_url=repo_url,
                source_mode=source_mode,
                display_name=display_name,
                indexing_status="queued",
                custom_db_url=effective_db_url,
            )
            _persist_new_ingestion_job(
                repo_id=repo_id,
                user_id=clean_user_id,
                repo_url=repo_url,
                source_mode=source_mode,
                started_at_iso=started_iso,
                custom_db_url=effective_db_url,
            )
            return repo_id, effective_db_url
        except DuplicateRepositoryOwnershipError:
            _rollback_reserved_job(repo_id, active_url_key=active_url_key)
            if attempt == 2:
                raise
        except Exception:
            _rollback_reserved_job(repo_id, active_url_key=active_url_key)
            raise

    raise RuntimeError("Failed to allocate a unique repository identifier.")


def _rollback_reserved_job(
    repo_id: str,
    *,
    active_url_key: tuple[str, str] | None = None,
) -> None:
    """Remove an unlaunched job reservation under _jobs_lock."""
    with _jobs_lock:
        _ingestion_jobs.pop(repo_id, None)
        _job_owners.pop(repo_id, None)
        _job_db_urls.pop(repo_id, None)
        if active_url_key is not None and _active_urls.get(active_url_key) == repo_id:
            _active_urls.pop(active_url_key, None)


def _execute_background_upload_ingestion(
    *,
    repo_id: str,
    repo_url: str,
    tmp_dir: Path,
    repo_dir: Path,
    pre_ignored_count: int,
    auto_index: bool,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    max_file_size: int | None = None,
    max_repo_disk_bytes: int | None = None,
    max_files: int | None = None,
    max_chunks: int | None = None,
    user_id: str | None = None,
    custom_db_url: str | None = None,
) -> None:
    """Worker entrypoint for background uploaded local folder ingestion."""
    summary: IngestionSummary | None = None
    unhandled_error: str | None = None
    try:
        if is_ingestion_cancelled(repo_id):
            summary = IngestionSummary(
                repo_id=repo_id,
                repo_url=repo_url,
                status="failed",
                ingestion_status="failed",
                indexing_status="failed",
                error="Ingestion job cancelled by user.",
                indexing_error=None,
            )
        else:
            _safe_update_project_status(
                repo_id,
                user_id=user_id,
                indexing_status="running",
                custom_db_url=custom_db_url,
            )
            try:
                summary = _process_and_index_directory(
                    repo_dir=repo_dir,
                    repo_id=repo_id,
                    repo_url=repo_url,
                    max_file_size=max_file_size,
                    auto_index=auto_index,
                    embedding_service=embedding_service,
                    vector_store=vector_store,
                    progress_callback=lambda data: _update_job(repo_id, **data),
                    max_repo_disk_bytes=max_repo_disk_bytes,
                    max_files=max_files,
                    max_chunks=max_chunks,
                    pre_ignored_count=pre_ignored_count,
                )
            except Exception as exc:
                summary = IngestionSummary(
                    repo_id=repo_id,
                    repo_url=repo_url,
                    status="failed",
                    ingestion_status="failed",
                    indexing_status="failed",
                    error=str(exc),
                    indexing_error=None,
                )
    except Exception as exc:
        logger.exception("Unhandled error in background upload job '%s': %s", repo_id, exc)
        unhandled_error = str(exc)
    finally:
        # Ensure staged temporary files are removed before terminal status is visible to pollers.
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _publish_terminal_job_outcome(
        repo_id,
        summary,
        unhandled_error,
        user_id=user_id,
        custom_db_url=custom_db_url,
    )


def schedule_local_upload_ingestion(
    *,
    tmp_dir: Path,
    repo_dir: Path,
    folder_name: str | None = None,
    pre_ignored_count: int = 0,
    auto_index: bool = True,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    max_file_size: int | None = None,
    max_repo_disk_bytes: int | None = None,
    max_files: int | None = None,
    max_chunks: int | None = None,
    user_id: str,
    custom_db_url: str | None = None,
) -> IngestionSummary:
    """Register ownership and schedule a staged local folder upload on the background executor."""
    safe_folder = sanitize_upload_folder_name(folder_name)
    repo_url = f"local://{safe_folder}"

    try:
        repo_id, effective_db_url = _reserve_and_register_owned_job(
            user_id=user_id,
            repo_url=repo_url,
            source_mode="local",
            display_name=safe_folder,
            custom_db_url=custom_db_url,
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    try:
        _ingest_executor.submit(
            _execute_background_upload_ingestion,
            repo_id=repo_id,
            repo_url=repo_url,
            tmp_dir=tmp_dir,
            repo_dir=repo_dir,
            pre_ignored_count=pre_ignored_count,
            auto_index=auto_index,
            embedding_service=embedding_service,
            vector_store=vector_store,
            max_file_size=max_file_size,
            max_repo_disk_bytes=max_repo_disk_bytes,
            max_files=max_files,
            max_chunks=max_chunks,
            user_id=user_id,
            custom_db_url=effective_db_url,
        )
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _rollback_reserved_job(repo_id)
        _persist_job_update(
            repo_id,
            current_stage="failed",
            status="failed",
            error_message="Failed to schedule background folder ingestion.",
            completed_at=_utc_now_iso(),
            custom_db_url=effective_db_url,
        )
        _safe_update_project_status(
            repo_id,
            user_id=user_id,
            indexing_status="failed",
            custom_db_url=effective_db_url,
        )
        raise RuntimeError(f"Failed to schedule background folder ingestion: {exc}") from exc

    return IngestionSummary(
        repo_id=repo_id,
        repo_url=repo_url,
        status="queued",
        ingestion_status="queued",
        indexing_status="pending",
    )


def schedule_ingestion(
    repo_url: str,
    auto_index: bool = True,
    *,
    user_id: str,
    custom_db_url: str | None = None,
) -> IngestionSummary:
    """Validate URL, prevent per-user duplicate concurrent runs, and schedule background ingestion."""
    clean_url = validate_github_url(repo_url)
    clean_user_id = (user_id or "").strip()
    active_key = (clean_user_id, clean_url) if clean_user_id else None

    repo_id, effective_db_url = _reserve_and_register_owned_job(
        user_id=user_id,
        repo_url=clean_url,
        source_mode="github",
        display_name="",
        active_url_key=active_key,
        custom_db_url=custom_db_url,
    )

    try:
        _ingest_executor.submit(
            _execute_background_ingestion,
            repo_id,
            clean_url,
            auto_index,
            user_id=clean_user_id,
            custom_db_url=effective_db_url,
        )
    except Exception as exc:
        _rollback_reserved_job(repo_id, active_url_key=active_key)
        _persist_job_update(
            repo_id,
            current_stage="failed",
            status="failed",
            error_message="Failed to schedule background ingestion.",
            completed_at=_utc_now_iso(),
            custom_db_url=effective_db_url,
        )
        _safe_update_project_status(
            repo_id,
            user_id=clean_user_id,
            indexing_status="failed",
            custom_db_url=effective_db_url,
        )
        raise RuntimeError(f"Failed to schedule background ingestion: {exc}") from exc

    return IngestionSummary(
        repo_id=repo_id,
        repo_url=clean_url,
        status="queued",
        ingestion_status="queued",
        indexing_status="pending",
    )


def get_ingestion(repo_id: str) -> tuple[IngestionSummary, list[ProcessedFile]] | None:
    """Retrieve stored ingestion results by repo_id."""
    with _jobs_lock:
        return _ingestion_store.get(repo_id)


def ingest_from_local_dir(
    repo_root: Path,
    repo_url: str = "local://",
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    auto_index: bool = False,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
) -> tuple[IngestionSummary, list[ProcessedFile]]:
    """Ingest from a local directory (used by tests and local-path support).

    Does NOT clone — walks the given directory directly.
    """
    repo_id = uuid.uuid4().hex[:12]
    processed_files, summary = walk_and_collect(repo_root, max_file_size)

    summary = IngestionSummary(
        repo_id=repo_id,
        repo_url=repo_url,
        total_files_discovered=summary.total_files_discovered,
        supported_files=summary.supported_files,
        ignored_files=summary.ignored_files,
        files_processed=summary.files_processed,
        language_counts=summary.language_counts,
        status="completed",
        ingestion_status="completed",
        indexing_status="skipped",
        total_chunks=0,
        indexed_chunks=0,
        indexing_error=None,
        error=None,
    )

    if auto_index:
        from app.services.chunker import chunk_processed_files
        from app.services.pipeline import index_repository_files
        from app.services.vector_store import get_vector_store

        chunks = chunk_processed_files(processed_files, repo_id=repo_id)
        summary.total_chunks = len(chunks)

        if not chunks:
            summary.indexing_status = "completed"
            summary.indexed_chunks = 0
        else:
            try:
                num_indexed, _ = index_repository_files(
                    repo_id=repo_id,
                    processed_files=processed_files,
                    embedding_service=embedding_service,
                    vector_store=vector_store,
                    precomputed_chunks=chunks,
                )
                summary.indexed_chunks = num_indexed
                summary.indexing_status = "completed"
            except Exception as exc:
                err_msg = str(exc)
                logger.error("Local indexing failed for repo '%s': %s", repo_id, err_msg)
                summary.indexing_status = "failed"
                summary.indexing_error = f"Indexing failed: {err_msg}"
                summary.indexed_chunks = 0
                try:
                    from app.config import settings
                    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
                    vstore.delete_repo(repo_id)
                except Exception:
                    pass

    _record_ingestion(repo_id, summary, processed_files, retain_files=not auto_index)
    return summary, processed_files
