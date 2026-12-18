"""Change Impact Analysis Engine.

Reuses the Static Dependency Graph Engine (dependency_graph.py) and
Hybrid Search (pipeline.py) to perform reverse-dependency BFS traversal,
symbol-level reference verification, and transparent impact classification.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import PurePosixPath
import re

from app.config import settings
from app.schemas import (
    ImpactAnalysisResponse,
    ImpactedFileItem,
    ImpactSummary,
    RetrievedChunk,
)
from app.services.dependency_graph import build_dependency_graph
from app.services.embeddings import BaseEmbeddingProvider, get_cached_embedding_provider
from app.services.pipeline import search_codebase
from app.services.vector_store import ChromaVectorStore, get_vector_store


def _is_test_file(file_path: str) -> bool:
    """Identify test files reliably using standard naming and directory conventions."""
    norm = file_path.replace("\\", "/").lower()
    parts = norm.split("/")
    name = PurePosixPath(norm).name
    if any(p in ("tests", "test", "__tests__") for p in parts[:-1]):
        return True
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    if any(name.endswith(ext) for ext in (".test.ts", ".test.tsx", ".test.js", ".test.jsx", ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx")):
        return True
    return False


def _classify_impact(total_affected: int, max_depth: int) -> tuple[str, str]:
    """Return (impact_level, rationale) using transparent heuristic thresholds."""
    if total_affected == 0:
        return (
            "low",
            "Heuristic: 0 static dependent files found (depth 0).",
        )
    if total_affected >= 8 or max_depth >= 3:
        return (
            "high",
            f"Heuristic: {total_affected} affected files with max dependency depth {max_depth} (>= 8 files or depth >= 3).",
        )
    if total_affected >= 3 or max_depth >= 2:
        return (
            "medium",
            f"Heuristic: {total_affected} affected files with max dependency depth {max_depth} (3-7 files or depth 2).",
        )
    return (
        "low",
        f"Heuristic: {total_affected} affected file(s) at max dependency depth {max_depth} (1-2 direct dependents).",
    )


def analyze_change_impact(
    repo_id: str,
    changed_files: list[str],
    changed_symbols: list[str] | None = None,
    vector_store: ChromaVectorStore | None = None,
    embedding_service: BaseEmbeddingProvider | None = None,
) -> ImpactAnalysisResponse:
    """Analyze direct and indirect downstream impact of changing files/symbols."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id is required and cannot be empty.")

    normalized_inputs: list[str] = []
    seen_inputs: set[str] = set()
    for raw in changed_files:
        norm = (raw or "").strip().replace("\\", "/").lstrip("./")
        if norm and norm not in seen_inputs:
            seen_inputs.add(norm)
            normalized_inputs.append(norm)

    if not normalized_inputs:
        raise ValueError("changed_files must contain at least one non-empty file path.")

    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)

    # 1. Reuse Static Dependency Graph Engine (no duplicate import parsing)
    graph = build_dependency_graph(clean_repo_id, vector_store=vstore)
    internal_files = {
        node.file_path
        for node in graph.nodes
        if node.node_type == "file" and node.file_path
    }

    limitations: list[str] = [
        "Static import analysis does not capture dynamic/runtime imports, reflection, or dependency injection wiring.",
    ]

    if not internal_files:
        limitations.append("Repository has no indexed files in ChromaDB.")
        return ImpactAnalysisResponse(
            repository_id=clean_repo_id,
            analyzed_files=[],
            unknown_files=normalized_inputs,
            impact_level="low",
            summary=ImpactSummary(
                analyzed_files_count=0,
                unknown_files_count=len(normalized_inputs),
                classification_rationale="Repository is empty or not indexed.",
            ),
            limitations=limitations,
        )

    valid_changed = [f for f in normalized_inputs if f in internal_files]
    unknown_files = [f for f in normalized_inputs if f not in internal_files]
    if unknown_files:
        limitations.append(
            f"{len(unknown_files)} requested file(s) were not found in the indexed repository: {', '.join(unknown_files[:5])}."
        )

    if not valid_changed:
        return ImpactAnalysisResponse(
            repository_id=clean_repo_id,
            analyzed_files=[],
            unknown_files=unknown_files,
            impact_level="low",
            summary=ImpactSummary(
                analyzed_files_count=0,
                unknown_files_count=len(unknown_files),
                classification_rationale="None of the requested changed_files exist in the indexed repository.",
            ),
            limitations=limitations,
        )

    # 2. Build reverse adjacency list strictly from internal edges (A imports B => B change impacts A)
    reverse_adj: dict[str, set[str]] = defaultdict(set)
    for edge in graph.edges:
        if edge.edge_type != "internal":
            continue
        if edge.source.startswith("file:") and edge.target.startswith("file:"):
            src_file = edge.source[5:]
            tgt_file = edge.target[5:]
            if src_file in internal_files and tgt_file in internal_files:
                reverse_adj[tgt_file].add(src_file)

    # 3. Multi-source BFS from valid_changed (depth 0), handling cycles and deduplication
    visited: dict[str, tuple[int, list[str]]] = {}
    queue: deque[str] = deque()
    for fpath in valid_changed:
        visited[fpath] = (0, [fpath])
        queue.append(fpath)

    while queue:
        current = queue.popleft()
        cur_depth, cur_path = visited[current]
        for dependent in sorted(reverse_adj.get(current, ())):
            if dependent not in visited:
                visited[dependent] = (cur_depth + 1, cur_path + [dependent])
                queue.append(dependent)

    # 4. Symbol-level verification using indexed chunks
    all_chunks = vstore.get_repo_chunks(clean_repo_id)
    chunks_by_file: dict[str, list[RetrievedChunk]] = defaultdict(list)
    for c in all_chunks:
        if c.file_path:
            chunks_by_file[c.file_path].append(c)

    target_symbols: list[str] = []
    if changed_symbols:
        target_symbols = [s.strip() for s in changed_symbols if s and s.strip()]
    else:
        seen_syms: set[str] = set()
        for fpath in valid_changed:
            for c in chunks_by_file.get(fpath, []):
                sname = (c.symbol_name or "").strip()
                if (
                    sname
                    and len(sname) >= 2
                    and c.symbol_type in ("function", "async_function", "class", "method")
                    and sname not in seen_syms
                ):
                    seen_syms.add(sname)
                    target_symbols.append(sname)
                    if len(target_symbols) >= 15:
                        break

    symbol_patterns = {
        sym: re.compile(rf"\b{re.escape(sym)}\b")
        for sym in target_symbols
    }

    direct_items: list[ImpactedFileItem] = []
    indirect_items: list[ImpactedFileItem] = []
    dependency_paths: dict[str, list[str]] = {}
    affected_tests: list[str] = []
    max_depth = 0

    for fpath, (depth, path) in sorted(visited.items(), key=lambda kv: (kv[1][0], kv[0])):
        if depth == 0:
            continue
        max_depth = max(max_depth, depth)
        dependency_paths[fpath] = path

        # Check confirmed symbol usage within this static dependent file
        matched_syms: list[str] = []
        if symbol_patterns:
            file_text = "\n".join(c.content for c in chunks_by_file.get(fpath, []))
            matched_syms = [
                sym for sym, pat in symbol_patterns.items() if pat.search(file_text)
            ]

        item = ImpactedFileItem(
            file_path=fpath,
            depth=depth,
            dependency_path=path,
            matched_symbols=matched_syms,
            evidence_type="confirmed_dependency_and_symbol" if matched_syms else "confirmed_dependency",
        )
        if depth == 1:
            direct_items.append(item)
        else:
            indirect_items.append(item)

        if _is_test_file(fpath):
            affected_tests.append(fpath)

    # 5. Optional Hybrid Search supplemental semantic references (when cached or provided)
    potential_semantic_refs: list[str] = []
    emb_svc = embedding_service if embedding_service is not None else get_cached_embedding_provider()
    if emb_svc is not None and target_symbols:
        try:
            query_text = " ".join(target_symbols[:5])
            hits = search_codebase(
                query=query_text,
                repo_id=clean_repo_id,
                top_k=5,
                embedding_service=emb_svc,
                vector_store=vstore,
            )
            already_known = set(visited.keys())
            for h in hits:
                if h.file_path and h.file_path not in already_known and h.file_path not in potential_semantic_refs:
                    potential_semantic_refs.append(h.file_path)
        except Exception:
            pass

    total_affected = len(direct_items) + len(indirect_items)
    impact_level, rationale = _classify_impact(total_affected, max_depth)

    return ImpactAnalysisResponse(
        repository_id=clean_repo_id,
        analyzed_files=valid_changed,
        unknown_files=unknown_files,
        directly_affected_files=direct_items,
        indirectly_affected_files=indirect_items,
        affected_tests=sorted(affected_tests),
        impact_level=impact_level,  # type: ignore[arg-type]
        dependency_paths=dependency_paths,
        potential_semantic_references=potential_semantic_refs,
        summary=ImpactSummary(
            analyzed_files_count=len(valid_changed),
            unknown_files_count=len(unknown_files),
            direct_count=len(direct_items),
            indirect_count=len(indirect_items),
            total_affected_files=total_affected,
            affected_tests_count=len(affected_tests),
            max_dependency_depth=max_depth,
            classification_rationale=rationale,
        ),
        limitations=limitations,
    )
