"""Project-level codebase inventory & hierarchical summarization service.

Builds a repository-isolated understanding layer in three bounded stages:
1. Level 1 — File-level structural extraction (role, symbols, line spans, summaries).
2. Level 2 — Module / folder aggregation (internal/external deps, key files, citations).
3. Level 3 — Project-level overview combining manifests, entry points, module digests,
   and optional bounded hierarchical LLM synthesis (never sending the full repo at once).

Caches summaries strictly per repository + content fingerprint and invalidates them
automatically whenever chunks are updated or deleted in ChromaVectorStore.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path, PurePosixPath
import re
import threading
from typing import Any, Sequence

from app.config import settings
from app.schemas import (
    Citation,
    FileSummaryItem,
    ModuleSummaryItem,
    ProjectInventory,
    ProjectOverviewResponse,
    RepoGraphResponse,
    RetrievedChunk,
)
from app.services.analytics import _deduplicate_chunks, _merge_line_intervals
from app.services.dependency_graph import build_dependency_graph
from app.services.vector_store import ChromaVectorStore, get_vector_store

logger = logging.getLogger(__name__)

MAX_CACHED_PROJECT_SUMMARIES: int = 16
MAX_FILE_SUMMARIES_RETURNED: int = 200
MAX_MODULE_SUMMARIES_RETURNED: int = 40
MAX_DIRECTORY_TREE_ITEMS: int = 80
_SAFE_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

_SUMMARY_CACHE_LOCK = threading.Lock()
_PROJECT_SUMMARY_CACHE: OrderedDict[str, tuple[str, ProjectOverviewResponse]] = OrderedDict()

_MANIFEST_FILENAMES = frozenset({
    "requirements.txt", "requirements-dev.txt", "requirements-prod.txt",
    "pyproject.toml", "setup.py", "setup.cfg", "pipfile", "environment.yml",
    "package.json", "go.mod", "cargo.toml", "pom.xml",
    "build.gradle", "build.gradle.kts", "gemfile", "composer.json",
    "pubspec.yaml", "mix.exs",
})
_CONFIG_FILENAMES = frozenset({
    "dockerfile", "makefile", "cmakelists.txt", "rakefile", "procfile",
    "railpack.json", "vercel.json", "tsconfig.json", ".env.example", "schema.prisma",
})
_ENTRYPOINT_NAMES = frozenset({
    "main.py", "app.py", "server.py", "wsgi.py", "asgi.py", "manage.py",
    "__main__.py", "index.ts", "index.tsx", "index.js", "main.ts", "main.tsx",
    "app.tsx", "app.ts", "app.js", "dockerfile",
})
_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|e2e)/|(?:\.test\.|\.spec\.|_test\.py$|test_[^/]+\.py$)",
    re.IGNORECASE,
)
_ROUTE_PATTERN_RE = re.compile(
    r"@(?:router|app)\.(get|post|put|delete|patch)\(\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)
_EXPRESS_ROUTE_RE = re.compile(
    r"\b(?:app|router)\.(get|post|put|delete|patch)\(\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)

# Verified dependency keywords -> (canonical label, category: frontend | backend | database)
_TECH_DETECTION_MAP: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("React", "frontend", re.compile(r"\breact(?:-dom)?\b", re.IGNORECASE)),
    ("Next.js", "frontend", re.compile(r"\bnext\b", re.IGNORECASE)),
    ("Vue", "frontend", re.compile(r"\bvue\b", re.IGNORECASE)),
    ("Angular", "frontend", re.compile(r"@angular/core|\bangular\b", re.IGNORECASE)),
    ("Svelte", "frontend", re.compile(r"\bsvelte\b", re.IGNORECASE)),
    ("Vite", "frontend", re.compile(r"\bvite\b", re.IGNORECASE)),
    ("Tailwind CSS", "frontend", re.compile(r"\btailwindcss\b", re.IGNORECASE)),
    ("FastAPI", "backend", re.compile(r"\bfastapi\b", re.IGNORECASE)),
    ("Flask", "backend", re.compile(r"\bflask\b", re.IGNORECASE)),
    ("Django", "backend", re.compile(r"\bdjango\b", re.IGNORECASE)),
    ("Express", "backend", re.compile(r"\bexpress\b", re.IGNORECASE)),
    ("NestJS", "backend", re.compile(r"@nestjs/core|\bnestjs\b", re.IGNORECASE)),
    ("Uvicorn", "backend", re.compile(r"\buvicorn\b", re.IGNORECASE)),
    ("Groq SDK", "backend", re.compile(r"\bgroq\b", re.IGNORECASE)),
    ("SentenceTransformers", "backend", re.compile(r"\bsentence[-_]transformers\b", re.IGNORECASE)),
    ("ChromaDB", "database", re.compile(r"\bchromadb\b", re.IGNORECASE)),
    ("PostgreSQL", "database", re.compile(r"\b(?:psycopg\d*|asyncpg|postgresql|postgres)\b", re.IGNORECASE)),
    ("SQLite", "database", re.compile(r"\bsqlite3?\b", re.IGNORECASE)),
    ("MySQL", "database", re.compile(r"\b(?:pymysql|mysql2|mysql)\b", re.IGNORECASE)),
    ("MongoDB", "database", re.compile(r"\b(?:pymongo|mongodb|mongoose)\b", re.IGNORECASE)),
    ("Redis", "database", re.compile(r"\bredis\b", re.IGNORECASE)),
    ("SQLAlchemy", "database", re.compile(r"\bsqlalchemy\b", re.IGNORECASE)),
    ("Prisma", "database", re.compile(r"\bprisma\b", re.IGNORECASE)),
    ("Supabase", "database", re.compile(r"\bsupabase\b", re.IGNORECASE)),
)


def _compute_repo_fingerprint(chunks: Sequence[RetrievedChunk], vstore: Any, repo_id: str) -> str:
    """Compute a compact deterministic fingerprint detecting re-indexing or content changes."""
    versions = getattr(vstore, "_repo_versions", {})
    version = versions.get(repo_id, 0) if isinstance(versions, dict) else 0
    digest = hashlib.sha256()
    digest.update(f"v={version}|n={len(chunks)}|".encode("utf-8"))
    for cid in sorted(c.chunk_id for c in chunks):
        digest.update(cid.encode("utf-8"))
        digest.update(b"|")
    return digest.hexdigest()[:24]


def _summary_disk_path(repo_id: str, persist_dir: str | Path | None = None) -> Path | None:
    if not _SAFE_REPO_ID_RE.match(repo_id):
        return None
    base = Path(persist_dir or settings.chroma_persist_dir)
    return base / "project_summaries" / f"{repo_id}.json"


def invalidate_project_summary(
    repo_id: str,
    collection_name: str | None = None,
    persist_dir: str | Path | None = None,
) -> None:
    """Invalidate cached memory and disk project summaries for *repo_id*."""
    if not repo_id:
        return
    with _SUMMARY_CACHE_LOCK:
        if collection_name is not None:
            _PROJECT_SUMMARY_CACHE.pop(f"{collection_name}:{repo_id}", None)
        else:
            suffix = f":{repo_id}"
            for key in [k for k in _PROJECT_SUMMARY_CACHE if k.endswith(suffix)]:
                _PROJECT_SUMMARY_CACHE.pop(key, None)

    disk_path = _summary_disk_path(repo_id, persist_dir=persist_dir)
    if disk_path is not None and disk_path.exists():
        try:
            disk_path.unlink()
        except OSError:
            pass


def clear_project_summary_cache() -> None:
    """Clear in-memory cached project summaries (used in isolated tests)."""
    with _SUMMARY_CACHE_LOCK:
        _PROJECT_SUMMARY_CACHE.clear()


def _module_bucket(file_path: str) -> str:
    """Map a relative file path into a readable logical module bucket."""
    norm = file_path.replace("\\", "/").strip("/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) <= 1:
        return "(root)"
    if len(parts) == 2:
        return parts[0]
    # Group deep trees under 2 or 3 meaningful segments (e.g. backend/app/services, frontend/src/views)
    if parts[1] in ("app", "src", "lib", "pkg", "cmd", "internal") and len(parts) >= 4:
        return "/".join(parts[:3])
    return "/".join(parts[:2])


def _detect_file_role(file_path: str, language: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Classify a file's architectural role using verified path and content markers."""
    lower = file_path.replace("\\", "/").lower()
    fname = lower.rsplit("/", 1)[-1]
    if fname in _MANIFEST_FILENAMES or (fname.startswith("requirements") and fname.endswith(".txt")):
        return "dependency_manifest"
    if _TEST_PATH_RE.search(lower):
        return "test"
    if fname.startswith("readme") or lower.endswith((".md", ".rst")):
        return "documentation"
    if fname in _CONFIG_FILENAMES or fname.startswith(("vite.config.", "next.config.", "tsconfig", "docker-compose")):
        return "config"
    if fname in _ENTRYPOINT_NAMES:
        return "entrypoint"
    if any(seg in lower for seg in ("/routers/", "/routes/", "/controllers/", "/endpoints/", "/api/")):
        return "router_api"
    if any(seg in lower for seg in ("/services/", "/core/", "/engine/", "/domain/")):
        return "service"
    if any(seg in lower for seg in ("/views/", "/pages/", "/components/")):
        return "frontend_ui"
    combined_head = "\n".join(c.content[:600] for c in chunks[:2])
    if any(tok in combined_head for tok in ("FastAPI(", "Flask(", "createRoot(", 'if __name__ == "__main__"')):
        return "entrypoint"
    return "source_code"


def _summarize_single_file(
    file_path: str,
    chunks: list[RetrievedChunk],
) -> FileSummaryItem:
    """Build a Level-1 deterministic summary for a single source file."""
    ordered = sorted(chunks, key=lambda c: (c.start_line, c.end_line, c.chunk_id))
    language = ordered[0].language or "Unknown"
    role = _detect_file_role(file_path, language, ordered)
    min_line = min(max(1, c.start_line) for c in ordered)
    max_line = max(max(min_line, c.end_line) for c in ordered)

    symbols: list[str] = []
    seen_sym: set[str] = set()
    for ch in ordered:
        sname = (ch.symbol_name or "").strip()
        if sname and ch.symbol_type in ("function", "async_function", "class", "method") and sname not in seen_sym:
            seen_sym.add(sname)
            symbols.append(sname)

    # Extract concise grounded highlights from first docstring/heading/comment or symbols
    snippet_lines = [ln.strip() for ln in (ordered[0].content or "").splitlines() if ln.strip()]
    first_meaningful = ""
    for ln in snippet_lines[:8]:
        cleaned = ln.lstrip("#/*\"' ").rstrip("\"'*/ ")
        if cleaned and not cleaned.startswith(("from ", "import ", "{", "}")):
            first_meaningful = cleaned[:140]
            break

    role_label = role.replace("_", " ")
    if symbols:
        sym_preview = ", ".join(symbols[:5])
        extra = f" (+{len(symbols) - 5} more)" if len(symbols) > 5 else ""
        summary = f"{language} {role_label} defining {sym_preview}{extra}."
    elif first_meaningful:
        summary = f"{language} {role_label}: {first_meaningful}"
    else:
        summary = f"{language} {role_label} ({len(ordered)} indexed chunks)."

    return FileSummaryItem(
        file_path=file_path,
        language=language,
        role=role,
        line_span=(min_line, max_line),
        chunk_count=len(ordered),
        key_symbols=symbols[:12],
        summary=summary,
        chunk_id=ordered[0].chunk_id,
    )


def _extract_verified_technologies(
    files_by_path: dict[str, list[RetrievedChunk]],
    graph: RepoGraphResponse,
) -> tuple[list[str], list[str], list[str]]:
    """Detect frontend, backend, and database technologies strictly from manifests and imports."""
    frontend_tech: list[str] = []
    backend_tech: list[str] = []
    db_tech: list[str] = []
    seen: set[str] = set()

    # Check dependency manifests and actual code/config files only (never markdown prose)
    evidence_blobs: list[str] = []
    for fpath, chunks in sorted(files_by_path.items()):
        role = _detect_file_role(fpath, chunks[0].language, chunks)
        if role in ("dependency_manifest", "config", "entrypoint", "router_api", "service", "source_code", "frontend_ui"):
            for ch in chunks[:4]:
                evidence_blobs.append(ch.content[:1500])

    # Include external package names verified by the dependency graph AST parser
    ext_names = [n.label for n in graph.nodes if n.node_type == "external"]
    combined = "\n".join(evidence_blobs + ext_names)

    for label, bucket, pattern in _TECH_DETECTION_MAP:
        if label in seen:
            continue
        if pattern.search(combined):
            seen.add(label)
            if bucket == "frontend":
                frontend_tech.append(label)
            elif bucket == "database":
                db_tech.append(label)
            else:
                backend_tech.append(label)

    return frontend_tech, backend_tech, db_tech


def _extract_api_routes(files_by_path: dict[str, list[RetrievedChunk]]) -> list[str]:
    """Extract verified API route paths from router/backend source chunks."""
    routes: list[str] = []
    seen: set[str] = set()
    for fpath, chunks in sorted(files_by_path.items()):
        for ch in chunks:
            text = ch.content or ""
            for regex in (_ROUTE_PATTERN_RE, _EXPRESS_ROUTE_RE):
                for match in regex.finditer(text):
                    method = match.group(1).upper()
                    path = match.group(2)
                    entry = f"{method} {path} ({fpath})"
                    if entry not in seen:
                        seen.add(entry)
                        routes.append(entry)
                        if len(routes) >= 25:
                            return routes
    return routes


def _extract_readme_purpose(files_by_path: dict[str, list[RetrievedChunk]]) -> str | None:
    """Extract verified project purpose sentences from README / overview documentation."""
    readme_candidates = sorted(
        (fp for fp in files_by_path if fp.lower().rsplit("/", 1)[-1].startswith("readme")),
        key=lambda p: (p.count("/"), p),
    )
    for fpath in readme_candidates:
        chunks = sorted(files_by_path[fpath], key=lambda c: c.start_line)
        lines: list[str] = []
        for ch in chunks[:2]:
            for raw_ln in (ch.content or "").splitlines():
                s = raw_ln.strip()
                if not s or s.startswith(("![", "[![", "```", "|", "---")):
                    continue
                if s.startswith("#"):
                    heading = s.lstrip("# ").strip()
                    if heading and not lines:
                        lines.append(heading)
                    continue
                lines.append(s)
                if sum(len(x) for x in lines) >= 320:
                    break
        if lines:
            return " ".join(lines)[:420]
    return None


def _call_groq_json(
    groq_client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any] | None:
    """Execute one bounded Groq JSON call and parse the resulting object safely."""
    resp = groq_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    choices = getattr(resp, "choices", None) or []
    raw = (
        getattr(choices[0].message, "content", "")
        if choices and getattr(choices[0], "message", None)
        else ""
    )
    cleaned = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    parsed = json.loads(cleaned)
    return parsed if isinstance(parsed, dict) else None


def _bounded_llm_project_synthesis(
    *,
    groq_client: Any,
    model: str,
    inventory: ProjectInventory,
    module_summaries: list[ModuleSummaryItem],
    mod_files: dict[str, list[FileSummaryItem]],
    readme_excerpt: str | None,
) -> tuple[str | None, str | None]:
    """Hierarchical bounded Groq synthesis: Level 1->2 module batches then Level 2->3 project overview.

    Never sends raw file source or the entire repository in one request.
    """
    eligible_mods = [m for m in module_summaries if mod_files.get(m.module_path)][:9]
    batch_size = 3
    for i in range(0, len(eligible_mods), batch_size):
        batch = eligible_mods[i : i + batch_size]
        lines: list[str] = []
        for mod in batch:
            f_digests = [
                f"{fs.file_path} [{fs.role}]: {fs.summary}"
                for fs in mod_files.get(mod.module_path, [])[:8]
            ]
            lines.append(f"Module '{mod.module_path}':\n  " + "\n  ".join(f_digests))
        mod_prompt = (
            "Summarize each module below in 1 concise plain sentence using ONLY the listed files and symbols. "
            'Return strict JSON object mapping module name -> summary string.\n\n'
            + "\n".join(lines)
        )
        try:
            mod_map = _call_groq_json(
                groq_client,
                model,
                "Summarize software modules strictly from file digests. Output valid JSON only.",
                mod_prompt,
            )
            if mod_map:
                for mod in batch:
                    refined = mod_map.get(mod.module_path)
                    if isinstance(refined, str) and refined.strip():
                        mod.summary = refined.strip()[:300]
        except Exception as exc:
            logger.debug("Bounded Level-2 module synthesis batch skipped cleanly: %s", exc)

    mod_lines = [
        f"- {m.module_path} ({m.file_count} files, {', '.join(m.languages[:3])}): {m.summary}"
        for m in module_summaries[:15]
    ]
    digest = (
        f"Files: {inventory.total_eligible_files}, Modules: {len(module_summaries)}\n"
        f"Manifests: {', '.join(inventory.dependency_manifests[:8]) or 'None'}\n"
        f"Entry points: {', '.join(inventory.entry_points[:8]) or 'None'}\n"
        f"External packages: {', '.join(inventory.external_packages[:15]) or 'None'}\n"
        f"README excerpt: {(readme_excerpt or 'None unavailable')[:500]}\n"
        f"Module digests:\n" + "\n".join(mod_lines)
    )
    prompt = (
        "Using ONLY the verified repository inventory and module summaries below, write two concise plain-English "
        "paragraphs inside strict JSON:\n"
        '{"project_purpose": "...", "architecture_overview": "..."}\n'
        "Rules: Mention only modules, files, and dependencies listed below. "
        "If purpose is unclear, state it could not be verified.\n\n"
        f"{digest}"
    )
    try:
        parsed = _call_groq_json(
            groq_client,
            model,
            "You summarize software project architecture strictly from verified inventories. Return valid JSON only.",
            prompt,
        )
        if parsed:
            purpose = parsed.get("project_purpose")
            arch = parsed.get("architecture_overview")
            return (
                purpose.strip() if isinstance(purpose, str) and purpose.strip() else None,
                arch.strip() if isinstance(arch, str) and arch.strip() else None,
            )
    except Exception as exc:
        logger.debug("Bounded LLM project synthesis skipped/failed cleanly: %s", exc)
    return None, None


def build_project_understanding(
    repo_id: str,
    *,
    vector_store: ChromaVectorStore | None = None,
    groq_client: Any | None = None,
    model: str | None = None,
    force_refresh: bool = False,
) -> ProjectOverviewResponse:
    """Build or load cached hierarchical inventory & project understanding for *repo_id*."""
    clean_repo_id = (repo_id or "").strip()
    if not clean_repo_id:
        raise ValueError("repo_id is required and cannot be empty.")

    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
    raw_chunks = vstore.get_repo_chunks(clean_repo_id)
    chunks = _deduplicate_chunks(raw_chunks)

    if not chunks:
        return ProjectOverviewResponse(
            repository_id=clean_repo_id,
            generated_at=datetime.now(timezone.utc).isoformat(),
            project_purpose="Repository has no indexed code chunks.",
            architecture_overview="Unable to summarize architecture because no source files are indexed.",
            limitations=["No indexed chunks found for this repository."],
        )

    fingerprint = _compute_repo_fingerprint(chunks, vstore, clean_repo_id)
    col_name = getattr(vstore, "collection_name", "default")
    cache_key = f"{col_name}:{clean_repo_id}"
    persist_dir = getattr(vstore, "persist_dir", settings.chroma_persist_dir)

    if not force_refresh:
        with _SUMMARY_CACHE_LOCK:
            cached = _PROJECT_SUMMARY_CACHE.get(cache_key)
            if cached is not None and cached[0] == fingerprint:
                _PROJECT_SUMMARY_CACHE.move_to_end(cache_key)
                return cached[1]

        disk_path = _summary_disk_path(clean_repo_id, persist_dir=persist_dir)
        if disk_path is not None and disk_path.exists():
            try:
                loaded = ProjectOverviewResponse.model_validate_json(
                    disk_path.read_text(encoding="utf-8")
                )
                if loaded.repo_fingerprint == fingerprint:
                    with _SUMMARY_CACHE_LOCK:
                        _PROJECT_SUMMARY_CACHE[cache_key] = (fingerprint, loaded)
                        _PROJECT_SUMMARY_CACHE.move_to_end(cache_key)
                        while len(_PROJECT_SUMMARY_CACHE) > MAX_CACHED_PROJECT_SUMMARIES:
                            _PROJECT_SUMMARY_CACHE.popitem(last=False)
                    return loaded
            except Exception:
                pass

    # Group chunks by normalized file path
    files_by_path: dict[str, list[RetrievedChunk]] = defaultdict(list)
    for ch in chunks:
        fpath = (ch.file_path or "").strip() or "(unknown)"
        files_by_path[fpath].append(ch)

    # Level 1: File-level summaries & inventory counts
    file_summaries: list[FileSummaryItem] = []
    lang_counts: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    dir_set: set[str] = set()
    manifests: list[str] = []
    configs: list[str] = []
    docs: list[str] = []
    entry_points: list[str] = []
    important_symbols: list[str] = []
    seen_imp_sym: set[str] = set()

    for fpath in sorted(files_by_path.keys()):
        fchunks = files_by_path[fpath]
        fs = _summarize_single_file(fpath, fchunks)
        file_summaries.append(fs)
        lang_counts[fs.language] += 1
        suffix = PurePosixPath(fpath).suffix.lower() if fpath != "(unknown)" else ""
        ext_counts[suffix or "(no_extension)"] += 1

        norm = fpath.replace("\\", "/")
        if "/" in norm:
            top_dir = norm.split("/", 1)[0]
            dir_set.add(top_dir)
            parts = norm.split("/")
            if len(parts) >= 3:
                dir_set.add("/".join(parts[:2]))

        if fs.role == "dependency_manifest":
            manifests.append(fpath)
        elif fs.role == "config":
            configs.append(fpath)
        elif fs.role == "documentation":
            docs.append(fpath)
        elif fs.role == "entrypoint":
            entry_points.append(fpath)

        if fs.role != "test":
            for sym in fs.key_symbols:
                if sym not in seen_imp_sym and len(important_symbols) < 40:
                    seen_imp_sym.add(sym)
                    important_symbols.append(sym)

    # Dependency graph reuse (no duplicate AST/import extraction)
    graph = build_dependency_graph(clean_repo_id, vector_store=vstore)
    file_deps: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for edge in graph.edges:
        src_path = edge.source[5:] if edge.source.startswith("file:") else edge.source
        if edge.edge_type == "internal" and edge.target.startswith("file:"):
            file_deps[src_path][0].append(edge.target[5:])
        elif edge.edge_type == "external" and edge.target.startswith("ext:"):
            file_deps[src_path][1].append(edge.target[4:])

    # Level 2: Group into modules and summarize each module
    mod_files: dict[str, list[FileSummaryItem]] = defaultdict(list)
    for fs in file_summaries:
        mod_files[_module_bucket(fs.file_path)].append(fs)

    module_summaries: list[ModuleSummaryItem] = []
    cit_counter = 1
    anchor_citations: list[Citation] = []
    seen_anchor_chunks: set[str] = set()

    for mod_name, items in sorted(mod_files.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        mod_langs = sorted({i.language for i in items if i.language != "Unknown"})
        mod_syms: list[str] = []
        for it in items:
            for s in it.key_symbols:
                if s not in mod_syms and len(mod_syms) < 10:
                    mod_syms.append(s)

        mod_internal: set[str] = set()
        mod_external: set[str] = set()
        for it in items:
            i_deps, e_deps = file_deps.get(it.file_path, ([], []))
            for dep in i_deps:
                target_mod = _module_bucket(dep)
                if target_mod != mod_name:
                    mod_internal.add(target_mod)
            mod_external.update(e_deps)

        key_files = [it.file_path for it in sorted(items, key=lambda x: (-x.chunk_count, x.file_path))[:6]]
        mod_citations: list[Citation] = []
        for kf in key_files[:2]:
            ch = sorted(files_by_path[kf], key=lambda c: c.start_line)[0]
            cit = Citation(
                citation_id=cit_counter,
                file_path=ch.file_path,
                start_line=ch.start_line,
                end_line=ch.end_line,
                symbol_name=ch.symbol_name,
                symbol_type=ch.symbol_type,
                chunk_id=ch.chunk_id,
                snippet=ch.content.strip()[:240],
            )
            mod_citations.append(cit)
            if ch.chunk_id not in seen_anchor_chunks and len(anchor_citations) < 20:
                seen_anchor_chunks.add(ch.chunk_id)
                anchor_citations.append(cit)
            cit_counter += 1

        roles_in_mod = sorted({it.role.replace("_", " ") for it in items})
        mod_desc = (
            f"Contains {len(items)} file(s) ({', '.join(mod_langs[:3]) or 'mixed'}) "
            f"focused on {', '.join(roles_in_mod[:3])}. "
            + (f"Key symbols: {', '.join(mod_syms[:5])}. " if mod_syms else "")
            + (f"Depends on modules: {', '.join(sorted(mod_internal)[:4])}." if mod_internal else "")
        ).strip()

        module_summaries.append(
            ModuleSummaryItem(
                module_path=mod_name,
                file_count=len(items),
                languages=mod_langs,
                key_files=key_files,
                key_symbols=mod_syms,
                internal_dependencies=sorted(mod_internal)[:10],
                external_dependencies=sorted(mod_external)[:12],
                summary=mod_desc,
                citations=mod_citations,
            )
        )

    external_packages = sorted({n.label for n in graph.nodes if n.node_type == "external"})
    inventory = ProjectInventory(
        total_eligible_files=len(file_summaries),
        total_chunks=len(chunks),
        directory_tree=sorted(dir_set)[:MAX_DIRECTORY_TREE_ITEMS],
        languages=dict(lang_counts.most_common()),
        file_extensions=dict(ext_counts.most_common()),
        main_modules=[m.module_path for m in module_summaries[:MAX_MODULE_SUMMARIES_RETURNED]],
        important_symbols=important_symbols,
        dependency_manifests=manifests,
        config_files=configs,
        documentation_files=docs[:30],
        entry_points=entry_points[:15],
        internal_dependency_edges=graph.summary.internal_dependencies,
        external_packages=external_packages[:40],
    )

    fe_tech, be_tech, db_tech = _extract_verified_technologies(files_by_path, graph)
    api_routes = _extract_api_routes(files_by_path)
    readme_purpose = _extract_readme_purpose(files_by_path)

    # Deterministic grounded Level-3 synthesis
    purpose_default = (
        readme_purpose
        or (
            f"Software project across {inventory.total_eligible_files} indexed files "
            f"({', '.join(list(inventory.languages.keys())[:4])}) with entry point(s): "
            f"{', '.join(inventory.entry_points[:4])}."
            if inventory.entry_points
            else f"Software project containing {inventory.total_eligible_files} indexed source files; "
                 "no README purpose description was found to verify high-level domain intent."
        )
    )

    layer_parts: list[str] = []
    if fe_tech:
        layer_parts.append(f"Frontend uses {', '.join(fe_tech)}")
    if be_tech:
        layer_parts.append(f"Backend uses {', '.join(be_tech)}")
    if db_tech:
        layer_parts.append(f"Storage/Database tooling includes {', '.join(db_tech)}")
    arch_default = (
        f"Organized into {len(module_summaries)} module(s) with {graph.summary.internal_dependencies} internal "
        f"import links and {len(api_routes)} detected API route(s). "
        + (". ".join(layer_parts) + ". " if layer_parts else "")
        + f"Primary modules: {', '.join(m.module_path for m in module_summaries[:6])}."
    )

    workflows: list[str] = []
    if fe_tech and be_tech and api_routes:
        workflows.append(
            f"Client/API Communication: Frontend ({', '.join(fe_tech[:2])}) communicates with Backend ({', '.join(be_tech[:2])}) over {len(api_routes)} discovered API route(s)."
        )
    for m in module_summaries[:5]:
        if m.internal_dependencies:
            workflows.append(f"Module Flow: {m.module_path} depends on {', '.join(m.internal_dependencies[:4])}.")
    if not workflows and inventory.entry_points:
        workflows.append(f"Execution starts via entry point(s): {', '.join(inventory.entry_points[:4])}.")

    limitations: list[str] = []
    if readme_purpose is None:
        limitations.append("No README overview text was found; project purpose reflects verified code metadata only.")
    if len(file_summaries) > MAX_FILE_SUMMARIES_RETURNED:
        limitations.append(
            f"Detailed per-file summary list truncated to {MAX_FILE_SUMMARIES_RETURNED} representative files out of {len(file_summaries)}."
        )

    mode: str = "hierarchical_structural"
    final_purpose = purpose_default
    final_arch = arch_default
    if groq_client is not None:
        llm_purpose, llm_arch = _bounded_llm_project_synthesis(
            groq_client=groq_client,
            model=model or settings.groq_generation_model,
            inventory=inventory,
            module_summaries=module_summaries,
            mod_files=mod_files,
            readme_excerpt=readme_purpose,
        )
        if llm_purpose or llm_arch:
            mode = "hierarchical_llm"
            if llm_purpose:
                final_purpose = llm_purpose
            if llm_arch:
                final_arch = llm_arch

    prioritized_files = sorted(
        file_summaries,
        key=lambda f: (0 if f.role in ("entrypoint", "dependency_manifest", "documentation", "router_api", "service") else 1, -f.chunk_count, f.file_path),
    )[:MAX_FILE_SUMMARIES_RETURNED]

    response = ProjectOverviewResponse(
        repository_id=clean_repo_id,
        repo_fingerprint=fingerprint,
        generated_at=datetime.now(timezone.utc).isoformat(),
        summarization_mode=mode,  # type: ignore[arg-type]
        project_purpose=final_purpose,
        architecture_overview=final_arch,
        frontend_technologies=fe_tech,
        backend_technologies=be_tech,
        database_technologies=db_tech,
        api_structure=api_routes,
        important_workflows=workflows,
        inventory=inventory,
        module_summaries=module_summaries[:MAX_MODULE_SUMMARIES_RETURNED],
        file_summaries=prioritized_files,
        limitations=limitations,
        citations=anchor_citations,
    )

    with _SUMMARY_CACHE_LOCK:
        _PROJECT_SUMMARY_CACHE[cache_key] = (fingerprint, response)
        _PROJECT_SUMMARY_CACHE.move_to_end(cache_key)
        while len(_PROJECT_SUMMARY_CACHE) > MAX_CACHED_PROJECT_SUMMARIES:
            _PROJECT_SUMMARY_CACHE.popitem(last=False)

    disk_path = _summary_disk_path(clean_repo_id, persist_dir=persist_dir)
    if disk_path is not None:
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            disk_path.write_text(response.model_dump_json(), encoding="utf-8")
        except Exception as exc:
            logger.debug("Non-fatal error saving cached project summary: %s", exc)

    return response


def format_project_understanding_context(overview: ProjectOverviewResponse) -> str:
    """Format a compact, verified project summary block for broad architecture/overview prompts."""
    inv = overview.inventory
    lines = [
        f"Indexed files: {inv.total_eligible_files} | Indexed chunks: {inv.total_chunks}",
        f"Languages: {', '.join(f'{k} ({v})' for k, v in list(inv.languages.items())[:6])}",
        f"Dependency manifests: {', '.join(inv.dependency_manifests[:8]) or 'None detected'}",
        f"Entry points: {', '.join(inv.entry_points[:8]) or 'None detected'}",
        f"Verified frontend stack: {', '.join(overview.frontend_technologies) or 'None verified'}",
        f"Verified backend stack: {', '.join(overview.backend_technologies) or 'None verified'}",
        f"Verified storage/database stack: {', '.join(overview.database_technologies) or 'None verified'}",
        f"Project purpose summary: {overview.project_purpose}",
        f"Architecture summary: {overview.architecture_overview}",
    ]
    if overview.api_structure:
        lines.append(f"Sample API routes: {', '.join(overview.api_structure[:8])}")
    if overview.module_summaries:
        lines.append("Modules (with key files):")
        for mod in overview.module_summaries[:10]:
            files_preview = ", ".join(mod.key_files[:3])
            deps_preview = f" -> imports {', '.join(mod.internal_dependencies[:3])}" if mod.internal_dependencies else ""
            lines.append(f"- {mod.module_path} ({mod.file_count} files: {files_preview}){deps_preview}")
    return "<project_understanding>\n" + "\n".join(lines) + "\n</project_understanding>"
