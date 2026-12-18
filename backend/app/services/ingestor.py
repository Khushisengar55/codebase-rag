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
from typing import Any, Callable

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
# Walk & collect files
# ---------------------------------------------------------------------------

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
    total_discovered = 0
    supported = 0
    ignored = 0
    processed_files: list[ProcessedFile] = []
    language_counts: dict[str, int] = {}

    for dirpath, dirnames, filenames in os.walk(repo_root):
        # Prune ignored directories IN PLACE so os.walk skips them
        dirnames[:] = [
            d for d in dirnames if not _is_ignored_dir(d)
        ]

        for fname in filenames:
            total_discovered += 1
            abs_path = Path(dirpath) / fname
            rel_path = _safe_relative_path(repo_root, abs_path)

            if rel_path is None:
                ignored += 1
                continue

            # Skip sensitive files
            if _is_sensitive_file(rel_path):
                ignored += 1
                continue

            # Skip generated dependency lockfiles
            if rel_path.name.lower() in IGNORED_FILENAMES:
                ignored += 1
                continue

            # Check extension allowlist
            if not _is_allowed_file(rel_path):
                ignored += 1
                continue

            supported += 1

            # Check file size
            try:
                size = abs_path.stat().st_size
            except OSError:
                ignored += 1
                supported -= 1
                continue

            ext = rel_path.suffix.lower()

            if size == 0:
                ignored += 1
                supported -= 1
                continue

            # For .ipynb, allow larger raw files (outputs/images) up to 5MB and check extracted size after stripping outputs
            raw_limit = max(max_file_size, 5_000_000) if ext == ".ipynb" else max_file_size
            if size > raw_limit:
                ignored += 1
                supported -= 1
                continue

            # Check for binary content
            if _is_binary_file(abs_path):
                ignored += 1
                supported -= 1
                continue

            # Filter noisy XML (Haar cascades / large numeric XML) while keeping small XML configs
            if ext == ".xml":
                from app.config import settings as _cfg
                if _is_noisy_xml_file(abs_path, rel_path, size, _cfg.xml_max_file_size_bytes):
                    ignored += 1
                    supported -= 1
                    continue

            # Filter large raw CSV datasets while keeping small structured CSV files
            if ext == ".csv":
                from app.config import settings as _cfg
                if size > _cfg.csv_max_file_size_bytes:
                    ignored += 1
                    supported -= 1
                    continue

            # Read content
            try:
                content = abs_path.read_text(encoding="utf-8", errors="replace")
            except (OSError, PermissionError):
                ignored += 1
                supported -= 1
                continue

            if ext == ".csv":
                from app.config import settings as _cfg
                csv_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
                if csv_lines > _cfg.csv_max_lines:
                    ignored += 1
                    supported -= 1
                    continue

            if ext == ".ipynb":
                extracted = _extract_notebook_content(content)
                if not extracted or len(extracted.encode("utf-8")) > max_file_size:
                    ignored += 1
                    supported -= 1
                    continue
                content = extracted

            language = _detect_language(rel_path)
            line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)

            processed_files.append(
                ProcessedFile(
                    file_path=str(rel_path),
                    content=content,
                    language=language,
                    size_bytes=size,
                    start_line=1,
                    end_line=max(line_count, 1),
                )
            )
            if max_files is not None and len(processed_files) > max_files:
                raise ValueError(
                    f"Repository exceeds maximum allowed processed file limit ({max_files} files)."
                )
            language_counts[language] = language_counts.get(language, 0) + 1

            if progress_callback and (len(processed_files) % 20 == 0):
                progress_callback(len(processed_files), total_discovered)

    if progress_callback:
        progress_callback(len(processed_files), total_discovered)

    summary = IngestionSummary(
        repo_id="",        # filled by caller
        repo_url="",       # filled by caller
        total_files_discovered=total_discovered,
        supported_files=supported,
        ignored_files=ignored,
        files_processed=len(processed_files),
        language_counts=language_counts,
        status="pending",  # filled by caller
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
_active_urls: dict[str, str] = {}
_ingest_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest_worker")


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
    """Thread-safely update a background ingestion job with monotonic percentage."""
    with _jobs_lock:
        job = _ingestion_jobs.get(repo_id)
        if job is None:
            return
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

        _ingestion_jobs[repo_id] = job.model_copy(update=updates)


def get_ingestion_status(repo_id: str) -> IngestionStatusResponse | None:
    """Return a thread-safe snapshot of a background ingestion job's status."""
    with _jobs_lock:
        job = _ingestion_jobs.get(repo_id)
        return job.model_copy(deep=True) if job is not None else None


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


def ingest_repository(
    repo_url: str,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    auto_index: bool = False,
    embedding_service: Any | None = None,
    vector_store: Any | None = None,
    repo_id: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    max_repo_disk_bytes: int | None = None,
    max_files: int | None = None,
    max_chunks: int | None = None,
) -> IngestionSummary:
    """Full ingestion pipeline: validate URL → clone → walk → collect → chunk → embed → index.

    Returns an IngestionSummary. Processed files are stored in memory
    for the chunking and embedding pipeline to consume.
    If auto_index is True, automatically chunks code and indexes into ChromaDB.
    """
    from app.config import settings

    disk_limit = settings.max_repo_disk_bytes if max_repo_disk_bytes is None else max_repo_disk_bytes
    files_limit = settings.max_files_per_repo if max_files is None else max_files
    chunks_limit = settings.max_chunks_per_repo if max_chunks is None else max_chunks

    # 1. Validate
    clean_url = validate_github_url(repo_url)

    # 2. Generate or reuse repo ID
    repo_id = repo_id or uuid.uuid4().hex[:12]

    # 3. Clone into a temporary directory
    tmp_dir = tempfile.mkdtemp(prefix="codebase_rag_")
    clone_dir = Path(tmp_dir) / "repo"

    def _emit(payload: dict[str, Any]) -> None:
        if progress_callback:
            progress_callback(payload)

    try:
        _emit({"current_stage": "cloning", "status": "running", "progress_percentage": 5.0})
        clone_repository(clean_url, clone_dir)
        if disk_limit > 0:
            cloned_bytes = _directory_size_bytes(clone_dir)
            if cloned_bytes > disk_limit:
                raise ValueError(
                    f"Cloned repository size ({cloned_bytes} bytes) exceeds maximum allowed limit ({disk_limit} bytes)."
                )
        _emit({"current_stage": "scanning", "status": "running", "progress_percentage": 12.0})

        # 4. Walk and collect
        def _scan_progress(proc_count: int, disc_count: int) -> None:
            pct = 12.0 + (8.0 * (proc_count / max(1, disc_count)))
            _emit({
                "current_stage": "scanning",
                "processed_files": proc_count,
                "total_files": disc_count,
                "progress_percentage": min(20.0, pct),
            })

        processed_files, summary = walk_and_collect(
            clone_dir,
            max_file_size,
            progress_callback=_scan_progress,
            max_files=files_limit if files_limit > 0 else None,
        )

        # 5. Fill in summary fields
        summary = IngestionSummary(
            repo_id=repo_id,
            repo_url=clean_url,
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

        # 6. Store lightweight summary before indexing; retain raw files only if auto_index=False
        _record_ingestion(repo_id, summary, processed_files, retain_files=not auto_index)

        # 7. Automatic indexing if requested
        if auto_index:
            from app.services.chunker import chunk_processed_files
            from app.services.pipeline import index_repository_files
            from app.services.vector_store import get_vector_store

            _emit({
                "current_stage": "parsing",
                "processed_files": summary.files_processed,
                "total_files": summary.total_files_discovered,
                "progress_percentage": 22.0,
            })

            chunks = chunk_processed_files(processed_files, repo_id=repo_id)
            if chunks_limit > 0 and len(chunks) > chunks_limit:
                processed_files.clear()
                raise ValueError(
                    f"Repository generated {len(chunks)} chunks, exceeding maximum allowed limit ({chunks_limit})."
                )
            summary.total_chunks = len(chunks)
            # Release raw file strings from RAM immediately once chunks exist
            processed_files.clear()
            processed_files = []
            _emit({
                "current_stage": "parsing",
                "total_chunks": len(chunks),
                "progress_percentage": 25.0,
            })

            if not chunks:
                summary.indexing_status = "completed"
                summary.indexed_chunks = 0
            else:
                def _index_progress(stage: str, proc_c: int, tot_c: int, idx_c: int) -> None:
                    # Map embedding/indexing work into 25% -> 99%
                    if stage == "embedding":
                        pct = 25.0 + 70.0 * (proc_c / max(1, tot_c))
                    else:
                        pct = 25.0 + 74.0 * (idx_c / max(1, tot_c))
                    _emit({
                        "current_stage": stage,
                        "processed_chunks": proc_c,
                        "total_chunks": tot_c,
                        "indexed_chunks": idx_c,
                        "progress_percentage": min(99.0, pct),
                    })

                try:
                    num_indexed, _ = index_repository_files(
                        repo_id=repo_id,
                        processed_files=[],
                        embedding_service=embedding_service,
                        vector_store=vector_store,
                        precomputed_chunks=chunks,
                        progress_callback=_index_progress,
                    )
                    summary.indexed_chunks = num_indexed
                    summary.indexing_status = "completed"
                except Exception as exc:
                    err_msg = str(exc)
                    logger.error(
                        "Automatic indexing failed for repo '%s' (%s): %s",
                        clean_url,
                        repo_id,
                        err_msg,
                    )
                    summary.indexing_status = "failed"
                    summary.indexing_error = f"Indexing failed: {err_msg}"
                    summary.indexed_chunks = 0
                    # Roll back partial chunks if any were upserted
                    try:
                        from app.config import settings
                        vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
                        vstore.delete_repo(repo_id)
                    except Exception as rollback_err:
                        logger.warning("Rollback failed for repo '%s': %s", repo_id, rollback_err)

        return summary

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
        # Clean up cloned repo
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _execute_background_ingestion(repo_id: str, clean_url: str, auto_index: bool) -> None:
    """Worker entrypoint executed by the bounded ThreadPoolExecutor."""
    try:
        summary = ingest_repository(
            repo_url=clean_url,
            auto_index=auto_index,
            repo_id=repo_id,
            progress_callback=lambda data: _update_job(repo_id, **data),
        )

        if summary.status == "failed" or summary.ingestion_status == "failed":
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
    except Exception as exc:
        logger.exception("Unhandled error in background ingestion job '%s': %s", repo_id, exc)
        _update_job(
            repo_id,
            current_stage="failed",
            status="failed",
            error_message=str(exc),
            completed_at=_utc_now_iso(),
        )
    finally:
        with _jobs_lock:
            if _active_urls.get(clean_url) == repo_id:
                _active_urls.pop(clean_url, None)


def schedule_ingestion(repo_url: str, auto_index: bool = True) -> IngestionSummary:
    """Validate URL, prevent duplicate concurrent runs, and schedule background ingestion."""
    from app.config import settings

    clean_url = validate_github_url(repo_url)
    repo_id = uuid.uuid4().hex[:12]

    with _jobs_lock:
        existing_id = _active_urls.get(clean_url)
        if existing_id:
            existing_job = _ingestion_jobs.get(existing_id)
            if existing_job and existing_job.status in ("queued", "running"):
                raise DuplicateIngestionError(
                    f"Ingestion is already in progress for '{clean_url}' (repo_id={existing_id})."
                )

        active_count = sum(
            1 for job in _ingestion_jobs.values() if job.status in ("queued", "running")
        )
        if settings.max_queued_ingestion_jobs > 0 and active_count >= settings.max_queued_ingestion_jobs:
            raise IngestionCapacityError(
                f"Ingestion queue is currently full ({active_count} active jobs). Please try again shortly."
            )

        _prune_terminal_jobs_locked()
        _ingestion_jobs[repo_id] = IngestionStatusResponse(
            repo_id=repo_id,
            repo_url=clean_url,
            current_stage="queued",
            status="queued",
            progress_percentage=0.0,
            started_at=_utc_now_iso(),
        )
        _active_urls[clean_url] = repo_id

    try:
        _ingest_executor.submit(_execute_background_ingestion, repo_id, clean_url, auto_index)
    except Exception as exc:
        with _jobs_lock:
            _ingestion_jobs.pop(repo_id, None)
            if _active_urls.get(clean_url) == repo_id:
                _active_urls.pop(clean_url, None)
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
