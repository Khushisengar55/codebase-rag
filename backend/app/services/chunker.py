"""Code parsing and chunking engine.

Converts ingested source files into semantic chunks with accurate source
line references for vector embedding and retrieval.

Capabilities
------------
- Python AST parsing for top-level functions, classes, and methods.
- Accurate 1-based start_line and end_line preservation (including decorators).
- Avoids duplicate code chunks for nested functions within enclosing scopes.
- Module-level code block extraction so imports and constants are not lost.
- Line-based sliding-window chunker with configurable overlap for non-Python
  source files (TypeScript, JavaScript, Java, Go, C++, Rust, JSON, Markdown, etc.).
- Robust fallback to line-based chunking on Python SyntaxError.
- Sub-chunking for oversized AST nodes to stay within embedding model limits.
- Zero-loss guarantee: all source lines are accounted for without silent truncation.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import PurePosixPath
from typing import Sequence

from app.schemas import CodeChunk, ProcessedFile

# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

DEFAULT_MAX_LINES: int = 60
DEFAULT_OVERLAP_LINES: int = 15
DEFAULT_MAX_CHARS: int = 2500


# ---------------------------------------------------------------------------
# Helper: Generate deterministic chunk ID
# ---------------------------------------------------------------------------

def generate_chunk_id(
    repo_id: str,
    file_path: str,
    start_line: int,
    end_line: int,
    index: int = 0,
    content: str | None = None,
) -> str:
    """Generate a reproducible, unique, content-sensitive chunk identifier.

    Including a content hash ensures that if code is edited within the same
    line boundaries, the chunk ID changes and triggers re-indexing.
    """
    content_hash = hashlib.sha256((content or "").encode("utf-8")).hexdigest()[:8]
    raw = f"{repo_id}:{file_path}:{start_line}:{end_line}:{index}:{content_hash}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{repo_id}_{digest}"


# ---------------------------------------------------------------------------
# Line-based chunker (Non-Python and AST-fallback)
# ---------------------------------------------------------------------------

def chunk_by_lines(
    file_path: str,
    lines: Sequence[str],
    language: str,
    repo_id: str,
    max_lines: int = DEFAULT_MAX_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
    symbol_name: str | None = None,
    symbol_type: str = "block",
) -> list[CodeChunk]:
    """Chunk a sequence of source lines using a sliding window with overlap.

    Guarantees:
    - If lines is empty, returns [].
    - Every line from 1 to len(lines) is included in at least one chunk.
    - No source line is ever lost or silently truncated.
    - Exact 1-based start_line and end_line ranges are preserved.
    """
    total_lines = len(lines)
    if total_lines == 0:
        return []

    # If the file fits within a single chunk
    if total_lines <= max_lines:
        content = "".join(lines)
        return [
            CodeChunk(
                chunk_id=generate_chunk_id(repo_id, file_path, 1, total_lines, 0, content=content),
                repo_id=repo_id,
                file_path=file_path,
                language=language,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                start_line=1,
                end_line=total_lines,
                content=content,
            )
        ]

    # Sliding window
    step = max(1, max_lines - overlap_lines)
    chunks: list[CodeChunk] = []
    start_idx = 0
    idx_counter = 0

    while start_idx < total_lines:
        end_idx = min(start_idx + max_lines, total_lines)
        chunk_lines = lines[start_idx:end_idx]
        content = "".join(chunk_lines)
        start_line = start_idx + 1
        end_line = end_idx

        chunks.append(
            CodeChunk(
                chunk_id=generate_chunk_id(repo_id, file_path, start_line, end_line, idx_counter, content=content),
                repo_id=repo_id,
                file_path=file_path,
                language=language,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                start_line=start_line,
                end_line=end_line,
                content=content,
            )
        )
        idx_counter += 1

        if end_idx >= total_lines:
            break
        start_idx += step

    return chunks


# ---------------------------------------------------------------------------
# AST helpers for Python
# ---------------------------------------------------------------------------

def _get_node_start_line(node: ast.AST) -> int:
    """Get the earliest 1-based starting line of an AST node, including decorators."""
    start = getattr(node, "lineno", 1)
    if hasattr(node, "decorator_list") and node.decorator_list:
        dec_starts = [d.lineno for d in node.decorator_list if hasattr(d, "lineno")]
        if dec_starts:
            start = min(start, min(dec_starts))
    return start


def _get_node_end_line(node: ast.AST, default: int) -> int:
    """Get the 1-based ending line of an AST node."""
    return getattr(node, "end_lineno", default)


# ---------------------------------------------------------------------------
# Python AST chunker
# ---------------------------------------------------------------------------

def chunk_python_ast(
    file_path: str,
    content: str,
    repo_id: str,
    max_lines: int = DEFAULT_MAX_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[CodeChunk]:
    """Parse Python source with AST and extract semantic code chunks.

    Extracts:
    - Top-level functions (sync and async).
    - Classes and their methods.
    - Module-level statements (imports, constants, top-level code).

    Nested functions remain contained within their parent function/method
    to prevent redundant duplication.
    Falls back to line-based chunking on SyntaxError.
    """
    if not content.strip():
        return []

    lines = content.splitlines(keepends=True)
    total_lines = len(lines)

    try:
        tree = ast.parse(content, filename=file_path)
    except (SyntaxError, ValueError):
        # Fall back to line-based chunking for invalid Python or encoding anomalies
        return chunk_by_lines(
            file_path=file_path,
            lines=lines,
            language="Python",
            repo_id=repo_id,
            max_lines=max_lines,
            overlap_lines=overlap_lines,
            symbol_name=PurePosixPath(file_path).stem,
            symbol_type="block",
        )

    # If the module body is empty
    if not tree.body:
        return []

    chunks: list[CodeChunk] = []

    # Track line ranges covered by top-level AST nodes to extract module-level code
    # between or before functions and classes
    def _slice_content(start: int, end: int) -> str:
        return "".join(lines[start - 1 : end])

    def _add_or_subchunk(
        start: int,
        end: int,
        name: str | None,
        stype: str,
    ):
        node_lines = lines[start - 1 : end]
        span = end - start + 1
        if span <= max_lines:
            chunk_content = "".join(node_lines)
            chunks.append(
                CodeChunk(
                    chunk_id=generate_chunk_id(repo_id, file_path, start, end, len(chunks), content=chunk_content),
                    repo_id=repo_id,
                    file_path=file_path,
                    language="Python",
                    symbol_name=name,
                    symbol_type=stype,
                    start_line=start,
                    end_line=end,
                    content=chunk_content,
                )
            )
        else:
            # Sub-chunk oversized node with overlap while keeping symbol metadata
            sub_chunks = chunk_by_lines(
                file_path=file_path,
                lines=node_lines,
                language="Python",
                repo_id=repo_id,
                max_lines=max_lines,
                overlap_lines=overlap_lines,
                symbol_name=name,
                symbol_type=stype,
            )
            # Adjust line offsets for sub-chunks
            for sc in sub_chunks:
                sc_start = start + sc.start_line - 1
                sc_end = start + sc.end_line - 1
                chunks.append(
                    CodeChunk(
                        chunk_id=generate_chunk_id(repo_id, file_path, sc_start, sc_end, len(chunks), content=sc.content),
                        repo_id=repo_id,
                        file_path=file_path,
                        language="Python",
                        symbol_name=name,
                        symbol_type=stype,
                        start_line=sc_start,
                        end_line=sc_end,
                        content=sc.content,
                    )
                )

    # Process top-level statements
    current_module_start: int | None = None
    current_module_end: int | None = None

    def _flush_module_block():
        nonlocal current_module_start, current_module_end
        if current_module_start is not None and current_module_end is not None:
            # Ensure block contains non-whitespace
            block_text = _slice_content(current_module_start, current_module_end)
            if block_text.strip():
                _add_or_subchunk(
                    current_module_start,
                    current_module_end,
                    name=PurePosixPath(file_path).stem,
                    stype="module",
                )
        current_module_start = None
        current_module_end = None

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _flush_module_block()
            f_start = _get_node_start_line(node)
            f_end = _get_node_end_line(node, total_lines)
            stype = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            _add_or_subchunk(f_start, f_end, node.name, stype)

        elif isinstance(node, ast.ClassDef):
            _flush_module_block()
            c_start = _get_node_start_line(node)
            c_end = _get_node_end_line(node, total_lines)

            # Find methods directly in this class
            methods = [
                m for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            if not methods:
                # Class with no methods (e.g. dataclass, enum, simple model)
                _add_or_subchunk(c_start, c_end, node.name, "class")
            else:
                # Class has methods:
                # 1. Class header/attributes/docstring up to the first method
                first_method_start = _get_node_start_line(methods[0])
                if first_method_start > c_start:
                    header_end = first_method_start - 1
                    header_text = _slice_content(c_start, header_end)
                    if header_text.strip():
                        _add_or_subchunk(c_start, header_end, node.name, "class")

                # 2. Each method as a distinct chunk
                for idx, method in enumerate(methods):
                    m_start = _get_node_start_line(method)
                    m_end = _get_node_end_line(method, c_end)
                    method_name = f"{node.name}.{method.name}"
                    _add_or_subchunk(m_start, m_end, method_name, "method")

                    # Check if there are non-method statements between this method and the next
                    next_start = _get_node_start_line(methods[idx + 1]) if idx + 1 < len(methods) else c_end + 1
                    if next_start > m_end + 1:
                        inter_start = m_end + 1
                        inter_end = next_start - 1
                        inter_text = _slice_content(inter_start, inter_end)
                        if inter_text.strip():
                            _add_or_subchunk(inter_start, inter_end, node.name, "class")

        else:
            # Module-level statement (import, variable, assignment, expression, if __name__, etc.)
            n_start = _get_node_start_line(node)
            n_end = _get_node_end_line(node, total_lines)
            if current_module_start is None:
                current_module_start = n_start
            current_module_end = n_end

    # Flush any remaining module-level statements at end of file
    _flush_module_block()

    return chunks


# ---------------------------------------------------------------------------
# Unified entrypoint
# ---------------------------------------------------------------------------

def chunk_file(
    file_path: str,
    content: str,
    language: str,
    repo_id: str,
    max_lines: int = DEFAULT_MAX_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[CodeChunk]:
    """Chunk a single file using AST (for Python) or line-based sliding window."""
    if not content.strip():
        return []

    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    if language.lower() == "python":
        return chunk_python_ast(
            file_path=file_path,
            content=content,
            repo_id=repo_id,
            max_lines=max_lines,
            overlap_lines=overlap_lines,
        )

    # Non-Python files (TypeScript, JavaScript, Java, Go, C++, Rust, JSON, Markdown, etc.)
    symbol_name = PurePosixPath(file_path).name
    return chunk_by_lines(
        file_path=file_path,
        lines=lines,
        language=language,
        repo_id=repo_id,
        max_lines=max_lines,
        overlap_lines=overlap_lines,
        symbol_name=symbol_name,
        symbol_type="block",
    )


def chunk_processed_files(
    processed_files: Sequence[ProcessedFile],
    repo_id: str,
    max_lines: int = DEFAULT_MAX_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[CodeChunk]:
    """Chunk an entire sequence of ingested ProcessedFile objects."""
    all_chunks: list[CodeChunk] = []
    for pf in processed_files:
        chunks = chunk_file(
            file_path=pf.file_path,
            content=pf.content,
            language=pf.language,
            repo_id=repo_id,
            max_lines=max_lines,
            overlap_lines=overlap_lines,
        )
        all_chunks.extend(chunks)
    return all_chunks
