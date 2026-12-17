"""Lightweight on-demand Repository Analytics Engine.

Computes structural metrics from existing indexed chunks and metadata in
ChromaDB without requiring repository re-ingestion or extra storage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import PurePosixPath
import re

from app.config import settings
from app.schemas import (
    FileChunkMetric,
    NotebookStatistics,
    RepoAnalyticsResponse,
    RepoAnalyticsSummary,
    RetrievedChunk,
    SymbolCounts,
)
from app.services.vector_store import ChromaVectorStore, get_vector_store

_CELL_HEADER_RE = re.compile(r"^#\s*\[Cell\s+(\d+)\]\s*\((code|markdown)\)", re.MULTILINE)


def _merge_line_intervals(intervals: list[tuple[int, int]]) -> int:
    """Merge overlapping 1-based inclusive line intervals and return total unique lines."""
    if not intervals:
        return 0
    sorted_iv = sorted(intervals)
    merged_start, merged_end = sorted_iv[0]
    total = 0
    for start, end in sorted_iv[1:]:
        if start <= merged_end + 1:
            merged_end = max(merged_end, end)
        else:
            total += merged_end - merged_start + 1
            merged_start, merged_end = start, end
    total += merged_end - merged_start + 1
    return total


def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate chunks by chunk_id while preserving order."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for chunk in chunks:
        if chunk.chunk_id and chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def compute_repository_analytics(
    repo_id: str,
    vector_store: ChromaVectorStore | None = None,
) -> RepoAnalyticsResponse:
    """Compute structural repository analytics on demand from indexed ChromaDB chunks."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id is required and cannot be empty.")

    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
    raw_chunks = vstore.get_repo_chunks(clean_repo_id)
    chunks = _deduplicate_chunks(raw_chunks)

    if not chunks:
        return RepoAnalyticsResponse(
            repository_id=clean_repo_id,
            summary=RepoAnalyticsSummary(
                total_indexed_chunks=0,
                unique_files=0,
                average_chunks_per_file=0.0,
                total_indexed_lines=None,
            ),
            available_metrics=[],
            missing_metrics=[
                "indexed_chunks",
                "unique_files",
                "language_distribution",
                "file_type_distribution",
                "symbol_distribution",
                "total_indexed_lines",
                "notebook_statistics",
            ],
        )

    lang_chunk_counts: Counter[str] = Counter()
    symbol_type_chunk_counts: Counter[str] = Counter()
    file_chunks: Counter[str] = Counter()
    file_language: dict[str, str] = {}
    file_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)

    unique_named_symbols: set[tuple[str, str, str]] = set()
    block_chunk_count = 0

    notebook_files_set: set[str] = set()
    source_files_set: set[str] = set()
    notebook_chunks = 0
    source_chunks = 0
    seen_nb_cells: set[tuple[str, str, str]] = set()
    nb_code_cells = 0
    nb_md_cells = 0

    has_any_valid_lines = False
    has_missing_file_path = False

    for chunk in chunks:
        fpath = (chunk.file_path or "").strip()
        if not fpath:
            fpath = "(unknown)"
            has_missing_file_path = True

        lang = (chunk.language or "").strip() or "Unknown"
        stype = (chunk.symbol_type or "").strip() or "unknown"

        lang_chunk_counts[lang] += 1
        symbol_type_chunk_counts[stype] += 1
        file_chunks[fpath] += 1
        if fpath not in file_language or file_language[fpath] == "Unknown":
            file_language[fpath] = lang

        # Reliable 1-based line metadata check
        if chunk.start_line >= 1 and chunk.end_line >= chunk.start_line:
            has_any_valid_lines = True
            file_intervals[fpath].append((chunk.start_line, chunk.end_line))

        # Symbol counts (deduplicate sub-chunked named AST symbols per file)
        sname = (chunk.symbol_name or "").strip()
        if stype in ("function", "async_function", "class", "method") and sname:
            unique_named_symbols.add((fpath, stype, sname))
        elif stype in ("function", "async_function", "class", "method"):
            # Fallback if symbol_name is missing
            unique_named_symbols.add((fpath, stype, chunk.chunk_id))
        else:
            block_chunk_count += 1

        # Notebook vs source-code classification
        is_notebook = fpath.lower().endswith(".ipynb") or lang.lower() == "jupyter notebook"
        if is_notebook:
            notebook_files_set.add(fpath)
            notebook_chunks += 1
            for match in _CELL_HEADER_RE.finditer(chunk.content or ""):
                cell_idx, cell_type = match.group(1), match.group(2)
                cell_key = (fpath, cell_idx, cell_type)
                if cell_key not in seen_nb_cells:
                    seen_nb_cells.add(cell_key)
                    if cell_type == "code":
                        nb_code_cells += 1
                    else:
                        nb_md_cells += 1
        else:
            source_files_set.add(fpath)
            source_chunks += 1

    # File-level distributions
    lang_file_counts: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    for fpath, lang in file_language.items():
        lang_file_counts[lang] += 1
        suffix = PurePosixPath(fpath).suffix.lower() if fpath != "(unknown)" else ""
        ext_counts[suffix if suffix else "(no_extension)"] += 1

    unique_file_count = len(file_chunks)
    total_chunks = len(chunks)
    avg_chunks = round(total_chunks / unique_file_count, 2) if unique_file_count > 0 else 0.0

    total_indexed_lines: int | None = None
    if has_any_valid_lines:
        total_indexed_lines = sum(_merge_line_intervals(ivs) for ivs in file_intervals.values())

    # Top 10 files by indexed chunk count
    top_files: list[FileChunkMetric] = []
    for fpath, cnt in sorted(file_chunks.items(), key=lambda item: (-item[1], item[0]))[:10]:
        ivs = file_intervals.get(fpath, [])
        top_files.append(
            FileChunkMetric(
                file_path=fpath,
                language=file_language.get(fpath, "Unknown"),
                chunk_count=cnt,
                indexed_lines=_merge_line_intervals(ivs) if ivs else None,
            )
        )

    fn_count = sum(1 for _, st, _ in unique_named_symbols if st in ("function", "async_function"))
    cls_count = sum(1 for _, st, _ in unique_named_symbols if st == "class")
    meth_count = sum(1 for _, st, _ in unique_named_symbols if st == "method")

    available = [
        "total_indexed_chunks",
        "unique_files",
        "average_chunks_per_file",
        "language_distribution",
        "file_type_distribution",
        "symbol_distribution",
        "top_files",
        "notebook_statistics",
    ]
    missing: list[str] = []
    if has_any_valid_lines:
        available.append("total_indexed_lines")
    else:
        missing.append("total_indexed_lines")
    if has_missing_file_path:
        missing.append("complete_file_path_metadata")
    if fn_count == 0 and cls_count == 0 and meth_count == 0:
        missing.append("ast_symbol_metadata")

    return RepoAnalyticsResponse(
        repository_id=clean_repo_id,
        summary=RepoAnalyticsSummary(
            total_indexed_chunks=total_chunks,
            unique_files=unique_file_count,
            average_chunks_per_file=avg_chunks,
            total_indexed_lines=total_indexed_lines,
        ),
        language_distribution=dict(lang_chunk_counts.most_common()),
        language_file_distribution=dict(lang_file_counts.most_common()),
        file_type_distribution=dict(ext_counts.most_common()),
        symbol_distribution=dict(symbol_type_chunk_counts.most_common()),
        symbol_counts=SymbolCounts(
            functions=fn_count,
            classes=cls_count,
            methods=meth_count,
            blocks=block_chunk_count,
        ),
        top_files=top_files,
        notebook_statistics=NotebookStatistics(
            notebook_files=len(notebook_files_set),
            notebook_chunks=notebook_chunks,
            source_files=len(source_files_set),
            source_chunks=source_chunks,
            notebook_code_cells=nb_code_cells,
            notebook_markdown_cells=nb_md_cells,
        ),
        available_metrics=available,
        missing_metrics=missing,
    )
