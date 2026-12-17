"""Static Dependency Graph Engine for indexed repositories.

Extracts Python (AST) and JavaScript/TypeScript import dependencies from
indexed ChromaDB chunks, resolves internal repository imports, detects
circular dependencies with Tarjan's SCC algorithm, and exposes structured
nodes, edges, and summary metrics.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import posixpath
from pathlib import PurePosixPath
import re
import textwrap

from app.config import settings
from app.schemas import (
    GraphEdge,
    GraphNode,
    GraphSummary,
    RepoGraphResponse,
    RetrievedChunk,
    UnresolvedImport,
)
from app.services.vector_store import ChromaVectorStore, get_vector_store

_JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")

_JS_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_JS_LINE_COMMENT_RE = re.compile(r"//[^\n\r]*")
_JS_IMPORT_FROM_RE = re.compile(
    r"""(?:^|[;\n])\s*(?:import|export)\s+(?:[\s\S]*?\s+from\s+)?['"]([^'"]+)['"]""",
    re.MULTILINE,
)
_JS_REQUIRE_RE = re.compile(r"""\brequire\s*\(\s*['"]([^'"]+)['"]\s*\)""")


def _deduplicate_and_group_chunks(
    chunks: list[RetrievedChunk],
) -> tuple[dict[str, list[RetrievedChunk]], dict[str, str]]:
    """Deduplicate chunks by chunk_id and group by normalized file_path."""
    seen: set[str] = set()
    by_file: dict[str, list[RetrievedChunk]] = defaultdict(list)
    file_lang: dict[str, str] = {}

    for chunk in chunks:
        if not chunk.chunk_id or chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        fpath = (chunk.file_path or "").strip()
        if not fpath:
            continue
        by_file[fpath].append(chunk)
        lang = (chunk.language or "").strip() or "Unknown"
        if fpath not in file_lang or file_lang[fpath] == "Unknown":
            file_lang[fpath] = lang

    for fpath in by_file:
        by_file[fpath].sort(key=lambda c: (c.start_line, c.end_line, c.chunk_id))
    return by_file, file_lang


def _parse_python_imports(content: str) -> list[tuple[int, str | None, list[str], str]]:
    """Return list of (level, module, names, raw_stmt) from Python source using AST."""
    if not content or not content.strip():
        return []

    tree = None
    for candidate in (content, textwrap.dedent(content)):
        try:
            tree = ast.parse(candidate)
            break
        except SyntaxError:
            continue

    if tree is None:
        return []

    imports: list[tuple[int, str | None, list[str], str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((0, alias.name, [], f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            level = node.level or 0
            names = [alias.name for alias in node.names if alias.name != "*"]
            dots = "." * level
            mod_part = node.module or ""
            raw = f"from {dots}{mod_part} import {', '.join(a.name for a in node.names)}"
            imports.append((level, node.module, names, raw))
    return imports


def _resolve_python_import(
    source_file: str,
    level: int,
    module: str | None,
    names: list[str],
    repo_files: set[str],
) -> tuple[str | None, str | None, str | None]:
    """Resolve a Python import.

    Returns (resolved_file_path, external_pkg, unresolved_reason).
    """
    src_dir = PurePosixPath(source_file).parent

    if level > 0:
        base_parts = list(src_dir.parts)
        up = level - 1
        if up > len(base_parts):
            return None, None, "Relative import escapes repository root"
        target_base = PurePosixPath(*base_parts[: len(base_parts) - up]) if up > 0 else src_dir

        candidates: list[str] = []
        if module:
            mod_rel = module.replace(".", "/")
            mod_path = target_base / mod_rel if str(target_base) != "." else PurePosixPath(mod_rel)
            candidates.append(f"{mod_path.as_posix()}.py")
            candidates.append(f"{mod_path.as_posix()}/__init__.py")
            for name in names:
                sub_path = mod_path / name
                candidates.append(f"{sub_path.as_posix()}.py")
                candidates.append(f"{sub_path.as_posix()}/__init__.py")
        else:
            for name in names:
                sub_path = target_base / name if str(target_base) != "." else PurePosixPath(name)
                candidates.append(f"{sub_path.as_posix()}.py")
                candidates.append(f"{sub_path.as_posix()}/__init__.py")

        for cand in candidates:
            if cand in repo_files:
                return cand, None, None
        return None, None, "Relative import target not found in indexed repository files"

    # Absolute import (level == 0)
    if not module:
        return None, None, None

    mod_rel = module.replace(".", "/")
    candidates = [f"{mod_rel}.py", f"{mod_rel}/__init__.py"]
    for name in names:
        candidates.append(f"{mod_rel}/{name}.py")
        candidates.append(f"{mod_rel}/{name}/__init__.py")

    # Also check sibling directory & common top-level prefixes (e.g. backend/, src/)
    if str(src_dir) != ".":
        sib = (src_dir / mod_rel).as_posix()
        candidates.extend([f"{sib}.py", f"{sib}/__init__.py"])
    for prefix in ("src/", "backend/", "app/"):
        candidates.extend([f"{prefix}{mod_rel}.py", f"{prefix}{mod_rel}/__init__.py"])

    for cand in candidates:
        if cand in repo_files:
            return cand, None, None

    top_pkg = module.split(".", 1)[0]
    return None, top_pkg, None


def _strip_js_comments(content: str) -> str:
    """Remove JS/TS comments so commented-out imports are not matched."""
    without_block = _JS_BLOCK_COMMENT_RE.sub(" ", content)
    return _JS_LINE_COMMENT_RE.sub("", without_block)


def _extract_js_imports(content: str) -> list[tuple[str, str]]:
    """Return list of (specifier, raw_stmt) from JS/TS source without matching comments."""
    if not content or not content.strip():
        return []
    cleaned = _strip_js_comments(content)
    results: list[tuple[str, str]] = []
    for match in _JS_IMPORT_FROM_RE.finditer(cleaned):
        spec = match.group(1).strip()
        if spec:
            results.append((spec, match.group(0).strip()))
    for match in _JS_REQUIRE_RE.finditer(cleaned):
        spec = match.group(1).strip()
        if spec:
            results.append((spec, match.group(0).strip()))
    return results


def _resolve_js_import(
    source_file: str,
    specifier: str,
    repo_files: set[str],
) -> tuple[str | None, str | None, str | None]:
    """Resolve a JS/TS import specifier.

    Returns (resolved_file_path, external_pkg, unresolved_reason).
    """
    if not (specifier.startswith("./") or specifier.startswith("../")):
        # External package (handle scoped @scope/pkg vs pkg/subpath)
        if specifier.startswith("@"):
            parts = specifier.split("/")
            pkg = "/".join(parts[:2]) if len(parts) >= 2 else specifier
        else:
            pkg = specifier.split("/", 1)[0]
        return None, pkg, None

    src_dir = PurePosixPath(source_file).parent.as_posix()
    joined = specifier if src_dir in ("", ".") else f"{src_dir}/{specifier}"
    norm = posixpath.normpath(joined)
    if norm == ".." or norm.startswith("../"):
        return None, None, "Relative import escapes repository root"

    candidates = [norm]
    for ext in _JS_EXTENSIONS:
        candidates.append(f"{norm}{ext}")
    for ext in _JS_EXTENSIONS:
        candidates.append(f"{norm}/index{ext}")

    for cand in candidates:
        if cand in repo_files:
            return cand, None, None

    return None, None, "Relative module target not found in indexed repository files"


def _tarjan_scc(nodes: list[str], adj: dict[str, set[str]]) -> list[list[str]]:
    """Find directed circular dependencies using Tarjan's Strongly Connected Components."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(adj.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == node:
                    break
            # Cycle if >= 2 nodes in SCC or self-loop exists
            if len(scc) > 1 or (len(scc) == 1 and node in adj.get(node, ())):
                cycles.append(sorted(scc))

    for n in sorted(nodes):
        if n not in indices:
            strongconnect(n)

    cycles.sort(key=lambda c: (len(c), c[0]))
    return cycles


def build_dependency_graph(
    repo_id: str,
    vector_store: ChromaVectorStore | None = None,
) -> RepoGraphResponse:
    """Build a static file-level dependency graph for an indexed repository."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id is required and cannot be empty.")

    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
    raw_chunks = vstore.get_repo_chunks(clean_repo_id)
    by_file, file_lang = _deduplicate_and_group_chunks(raw_chunks)

    if not by_file:
        return RepoGraphResponse(repository_id=clean_repo_id)

    repo_files = set(by_file.keys())
    edge_stmts: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    external_pkgs: set[str] = set()
    unresolved_seen: set[tuple[str, str]] = set()
    unresolved_imports: list[UnresolvedImport] = []

    internal_adj: dict[str, set[str]] = defaultdict(set)

    for fpath in sorted(repo_files):
        lang = file_lang.get(fpath, "Unknown").lower()
        suffix = PurePosixPath(fpath).suffix.lower()
        chunks = by_file[fpath]

        is_python = suffix == ".py" or lang == "python"
        is_js_ts = suffix in _JS_EXTENSIONS or lang in ("javascript", "typescript")

        if not (is_python or is_js_ts):
            continue

        src_node_id = f"file:{fpath}"
        for chunk in chunks:
            if is_python:
                for level, mod, names, raw_stmt in _parse_python_imports(chunk.content):
                    resolved, ext_pkg, reason = _resolve_python_import(
                        fpath, level, mod, names, repo_files
                    )
                    if resolved:
                        tgt_id = f"file:{resolved}"
                        edge_stmts[(src_node_id, tgt_id, "internal")].add(raw_stmt)
                        internal_adj[fpath].add(resolved)
                    elif ext_pkg:
                        tgt_id = f"ext:{ext_pkg}"
                        external_pkgs.add(ext_pkg)
                        edge_stmts[(src_node_id, tgt_id, "external")].add(raw_stmt)
                    elif reason:
                        spec = ("." * level) + (mod or "")
                        if (fpath, spec) not in unresolved_seen:
                            unresolved_seen.add((fpath, spec))
                            unresolved_imports.append(
                                UnresolvedImport(source_file=fpath, specifier=spec, reason=reason)
                            )
            elif is_js_ts:
                for spec, raw_stmt in _extract_js_imports(chunk.content):
                    resolved, ext_pkg, reason = _resolve_js_import(fpath, spec, repo_files)
                    if resolved:
                        tgt_id = f"file:{resolved}"
                        edge_stmts[(src_node_id, tgt_id, "internal")].add(raw_stmt)
                        internal_adj[fpath].add(resolved)
                    elif ext_pkg:
                        tgt_id = f"ext:{ext_pkg}"
                        external_pkgs.add(ext_pkg)
                        edge_stmts[(src_node_id, tgt_id, "external")].add(raw_stmt)
                    elif reason:
                        if (fpath, spec) not in unresolved_seen:
                            unresolved_seen.add((fpath, spec))
                            unresolved_imports.append(
                                UnresolvedImport(source_file=fpath, specifier=spec, reason=reason)
                            )

    # Deduplicate edges and compute node degree metrics
    edges: list[GraphEdge] = []
    in_deg: dict[str, int] = defaultdict(int)
    out_deg: dict[str, int] = defaultdict(int)
    internal_out: dict[str, int] = defaultdict(int)
    external_out: dict[str, int] = defaultdict(int)

    for (src, tgt, etype), stmts in sorted(edge_stmts.items()):
        edges.append(
            GraphEdge(
                source=src,
                target=tgt,
                edge_type=etype,  # type: ignore[arg-type]
                import_statements=sorted(stmts),
            )
        )
        out_deg[src] += 1
        in_deg[tgt] += 1
        if etype == "internal":
            internal_out[src] += 1
        else:
            external_out[src] += 1

    nodes: list[GraphNode] = []
    for fpath in sorted(repo_files):
        nid = f"file:{fpath}"
        nodes.append(
            GraphNode(
                id=nid,
                label=PurePosixPath(fpath).name,
                node_type="file",
                file_path=fpath,
                language=file_lang.get(fpath, "Unknown"),
                in_degree=in_deg[nid],
                out_degree=out_deg[nid],
                internal_dependency_count=internal_out[nid],
                external_dependency_count=external_out[nid],
            )
        )

    for pkg in sorted(external_pkgs):
        nid = f"ext:{pkg}"
        nodes.append(
            GraphNode(
                id=nid,
                label=pkg,
                node_type="external",
                file_path=None,
                language=None,
                in_degree=in_deg[nid],
                out_degree=0,
                internal_dependency_count=0,
                external_dependency_count=0,
            )
        )

    cycles = _tarjan_scc(sorted(repo_files), internal_adj)
    internal_edge_count = sum(1 for e in edges if e.edge_type == "internal")
    external_edge_count = sum(1 for e in edges if e.edge_type == "external")

    return RepoGraphResponse(
        repository_id=clean_repo_id,
        nodes=nodes,
        edges=edges,
        summary=GraphSummary(
            total_files=len(repo_files),
            total_nodes=len(nodes),
            internal_nodes=len(repo_files),
            external_nodes=len(external_pkgs),
            total_edges=len(edges),
            internal_dependencies=internal_edge_count,
            external_dependencies=external_edge_count,
            circular_dependency_count=len(cycles),
            unresolved_import_count=len(unresolved_imports),
        ),
        circular_dependencies=cycles,
        unresolved_imports=unresolved_imports,
    )
