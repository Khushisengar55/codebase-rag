"""End-to-end RAG pipeline orchestration for Codebase RAG Assistant.

Connects:
Ingestion (ProcessedFile) -> Code Parsing & Chunking (CodeChunk) ->
Embedding Generation (Local SentenceTransformers) -> Vector Storage & Retrieval (ChromaDB).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import logging
import math
import re
import threading
from typing import Callable, Sequence

from app.config import settings
from app.schemas import CodeChunk, ProcessedFile, RetrievedChunk
from app.services.chunker import chunk_processed_files
from app.services.embeddings import BaseEmbeddingProvider, get_embedding_provider
from app.services.vector_store import ChromaVectorStore, get_vector_store

logger = logging.getLogger(__name__)

DEFAULT_INDEX_PERSIST_BATCH_SIZE: int = 100
MAX_BM25_CACHE_REPOS: int = 3
MAX_BM25_BUILD_LOCKS: int = 32

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "code", "do", "does",
    "file", "find", "for", "from", "how", "in", "is", "it", "me", "of", "on",
    "or", "show", "that", "the", "this", "to", "what", "where", "which", "with",
})

_TECH_STACK_QUERY_RE = re.compile(
    r"\b("
    r"tech\s*stack|technology\s*stack|technology|technologies|framework|frameworks|"
    r"dependencies|dependency|packages|libraries|library|database|databases|orm|"
    r"built\s+with|written\s+in|powered\s+by|what\s+language|which\s+language|"
    r"backend\s+stack|frontend\s+stack|server\s+stack|"
    r"(?:backend|frontend|server)\s+(?:uses|tools|tooling|runtime)|"
    r"used\s+(?:in|for)\s+(?:the\s+)?(?:backend|frontend|server|database)"
    r")\b",
    re.IGNORECASE,
)
_OVERVIEW_QUERY_RE = re.compile(
    r"\b("
    r"what\s+does\s+(?:this|the)\s+(?:project|repo|repository|app|application|tool|system|codebase)\s+do|"
    r"what\s+is\s+(?:this|the)\s+(?:complete\s+)?(?:project|repo|repository|app|application|codebase)\s*(?:about|\?|$|for)|"
    r"purpose\s+of|main\s+purpose|project\s+purpose|repository\s+purpose|"
    r"project\s+overview|repository\s+overview|whole[\s-]project|entire\s+(?:project|codebase|repository)|"
    r"high[\s-]level\s+overview|overview\s+of|"
    r"summarize\s+(?:this|the)\s+(?:complete\s+)?(?:project|repo|repository|codebase)|"
    r"explain\s+(?:this|the)\s+(?:complete\s+)?(?:project|repo|repository|codebase)\b|"
    r"what\s+problem\s+does\s+(?:this|the)"
    r")\b",
    re.IGNORECASE,
)
_ARCHITECTURE_QUERY_RE = re.compile(
    r"\b("
    r"architecture|system\s+design|main\s+modules|modules\s+and\s+components|"
    r"project\s+structure|folder\s+structure|directory\s+structure|"
    r"frontend\s+(?:and|&|with)\s+backend|backend\s+(?:and|&|with)\s+frontend|"
    r"how\s+do(?:es)?\s+(?:the\s+)?(?:frontend|client|ui)\s+(?:and|talk|connect|communicate)|"
    r"complete\s+workflow|end[\s-]to[\s-]end\s+workflow|which\s+files\s+implement"
    r")\b",
    re.IGNORECASE,
)
_AUTH_QUERY_RE = re.compile(
    r"\b(auth|authentication|authorization|login|logout|sign[\s-]*in|jwt|oauth|bearer|api[\s_-]*key|token|rbac)\b",
    re.IGNORECASE,
)
_DB_API_QUERY_RE = re.compile(
    r"\b(database|chromadb|chroma|vector\s+store|collection|sql|schema|router|endpoint|endpoints|api\s+flow|routes?)\b",
    re.IGNORECASE,
)
_DEPENDENCY_QUERY_RE = re.compile(
    r"\b(dependency|dependencies|import\s+graph|depends\s+on|callers?|callees?|impact|circular\s+dependencies)\b",
    re.IGNORECASE,
)
_SECURITY_PERF_QUERY_RE = re.compile(
    r"\b(security|vulnerabilit(?:y|ies)|traversal|rate[\s-]*limit|sanitize|redact|performance|latency|memory|batching|oom)\b",
    re.IGNORECASE,
)
_SYMBOL_FILE_QUERY_RE = re.compile(
    r"(?:`[^`]+`|\b[A-Za-z0-9_./-]+\.(?:py|tsx?|jsx?|json|md|yaml|yml|toml)\b|\b[a-z]+_[a-z0-9_]+\b|\b[A-Z][a-zA-Z0-9]{2,}\b)"
)

_MANIFEST_FILENAMES = frozenset({
    "requirements.txt", "requirements-dev.txt", "requirements-prod.txt",
    "pyproject.toml", "setup.py", "setup.cfg", "pipfile", "environment.yml",
    "package.json", "go.mod", "cargo.toml", "pom.xml",
    "build.gradle", "build.gradle.kts", "gemfile", "composer.json",
    "pubspec.yaml", "mix.exs",
})
_OVERVIEW_DOC_MARKERS = ("readme", "intro", "overview", "about", "getting_started", "getting-started")
_DOC_EXTENSIONS = (".md", ".rst", ".mdx")
_CONFIG_FILENAMES = frozenset({
    "dockerfile", "makefile", "cmakelists.txt", "rakefile", "procfile",
    "railpack.json", "vercel.json", "tsconfig.json", "manage.py",
    ".env.example", "schema.prisma",
})
_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|e2e)/|(?:\.test\.|\.spec\.|_test\.py$|test_[^/]+\.py$)",
    re.IGNORECASE,
)
_FRONTEND_PATH_RE = re.compile(
    r"(?:^|/)(?:frontend|client|web|ui|components|views|pages|public)(?:/|$)",
    re.IGNORECASE,
)
_BACKEND_PATH_RE = re.compile(
    r"(?:^|/)(?:backend|server|api|app|services|routers|controllers|models|routes|db)(?:/|$)",
    re.IGNORECASE,
)
_DOCS_PATH_RE = re.compile(r"(?:^|/)(?:docs?|documentation|guides?)(?:/|$)", re.IGNORECASE)
_BACKEND_LANGUAGES = frozenset({"Python", "Go", "Rust", "Java", "Kotlin", "Ruby", "PHP", "C#", "C", "C++", "SQL"})
_IMPORT_SIGNAL_RE = re.compile(
    r"(?:^\s*(?:import|from)\s+\w+|require\(|FastAPI\(|Flask\(|Express\(|createApp|PrismaClient|"
    r"\"dependencies\"|\"devDependencies\"|install_requires|\[project\])",
    re.MULTILINE,
)

_IDENT_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_CAMEL_SPLIT_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_SPLIT_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")


def tokenize_code(text: str) -> list[str]:
    """Tokenize source code and queries while preserving snake_case and camelCase identifiers."""
    if not text:
        return []
    tokens: list[str] = []
    for raw in _IDENT_PATTERN.findall(text):
        lower_raw = raw.lower()
        tokens.append(lower_raw)
        # Split snake_case and camelCase into sub-tokens while keeping the full identifier
        for under_part in raw.split("_"):
            if not under_part:
                continue
            camel_expanded = _CAMEL_SPLIT_2.sub(r"\1 \2", _CAMEL_SPLIT_1.sub(r"\1 \2", under_part))
            for sub in camel_expanded.split():
                sub_lower = sub.lower()
                if sub_lower and sub_lower != lower_raw:
                    tokens.append(sub_lower)
    return tokens


class BM25Index:
    """Lightweight pure-Python Okapi BM25 index over repository chunks."""

    def __init__(self, chunks: Sequence[RetrievedChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks: list[RetrievedChunk] = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tf: list[dict[str, int]] = []
        self.doc_len: list[int] = []
        self.idf: dict[str, float] = {}

        n_docs = len(self.chunks)
        if n_docs == 0:
            self.avgdl = 0.0
            return

        df: Counter[str] = Counter()
        total_len = 0
        for chunk in self.chunks:
            searchable = f"{chunk.file_path} {chunk.symbol_name or ''} {chunk.content}"
            toks = tokenize_code(searchable)
            tf = dict(Counter(toks))
            self.doc_tf.append(tf)
            dl = len(toks)
            self.doc_len.append(dl)
            total_len += dl
            for term in tf:
                df[term] += 1

        self.avgdl = total_len / n_docs if n_docs > 0 else 0.0
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 15) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by BM25 score (excluding zero-score docs)."""
        if not self.chunks or top_k <= 0:
            return []
        q_tokens = tokenize_code(query)
        if not q_tokens:
            return []

        avgdl = self.avgdl or 1.0
        scores: list[tuple[float, int]] = []
        for idx, tf in enumerate(self.doc_tf):
            dl = self.doc_len[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((score, idx))

        scores.sort(key=lambda item: (-item[0], item[1]))
        return [self.chunks[idx] for _, idx in scores[:top_k]]


_BM25_INDEX_CACHE: OrderedDict[str, tuple[int, int, BM25Index]] = OrderedDict()
_BM25_CACHE_LOCK = threading.Lock()
_BM25_BUILD_LOCKS: OrderedDict[str, threading.Lock] = OrderedDict()
_BM25_INVALIDATION_GEN: dict[str, int] = {}


def clear_bm25_cache() -> None:
    """Clear the bounded BM25 LRU cache and associated build locks."""
    with _BM25_CACHE_LOCK:
        _BM25_INDEX_CACHE.clear()
        _BM25_BUILD_LOCKS.clear()
        _BM25_INVALIDATION_GEN.clear()


def invalidate_bm25_cache(repo_id: str, collection_name: str | None = None) -> None:
    """Invalidate cached BM25 index for *repo_id* safely during concurrent searches."""
    if not repo_id:
        return
    with _BM25_CACHE_LOCK:
        if collection_name is not None:
            keys_to_remove = [f"{collection_name}:{repo_id}"]
        else:
            suffix = f":{repo_id}"
            keys_to_remove = [k for k in _BM25_INDEX_CACHE if k.endswith(suffix)]
            if not keys_to_remove:
                keys_to_remove = [k for k in _BM25_INVALIDATION_GEN if k.endswith(suffix)]
        for key in keys_to_remove:
            _BM25_INDEX_CACHE.pop(key, None)
            _BM25_INVALIDATION_GEN[key] = _BM25_INVALIDATION_GEN.get(key, 0) + 1


def get_bm25_cache_keys() -> list[str]:
    """Return currently cached BM25 keys in LRU-to-MRU order."""
    with _BM25_CACHE_LOCK:
        return list(_BM25_INDEX_CACHE.keys())


def _get_repo_version(vstore: Any, repo_id: str) -> int:
    """Return optional mutation version for repo_id from the vector store."""
    versions = getattr(vstore, "_repo_versions", None)
    if isinstance(versions, dict):
        val = versions.get(repo_id, 0)
        if isinstance(val, int):
            return val
    return 0


def _get_build_lock(cache_key: str) -> threading.Lock:
    """Return a bounded per-repository build lock."""
    with _BM25_CACHE_LOCK:
        lock = _BM25_BUILD_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _BM25_BUILD_LOCKS[cache_key] = lock
        _BM25_BUILD_LOCKS.move_to_end(cache_key)
        while len(_BM25_BUILD_LOCKS) > MAX_BM25_BUILD_LOCKS:
            evict_key, evict_lock = next(iter(_BM25_BUILD_LOCKS.items()))
            if evict_lock.locked():
                break
            _BM25_BUILD_LOCKS.pop(evict_key, None)
        return lock


def _get_or_build_bm25_index(repo_id: str, vstore: Any) -> BM25Index | None:
    """Fetch cached BM25Index for repo_id or build with per-repo double-checked locking."""
    if not hasattr(vstore, "get_repo_chunks"):
        return None

    col_name = getattr(vstore, "collection_name", "default")
    if not isinstance(col_name, str):
        col_name = "default"
    cache_key = f"{col_name}:{repo_id}"

    current_count: int | None = None
    if hasattr(vstore, "count"):
        try:
            cnt = vstore.count(repo_id=repo_id)
            if isinstance(cnt, int):
                current_count = cnt
        except Exception:
            current_count = None
    current_version = _get_repo_version(vstore, repo_id)

    # Fast path under cache lock
    with _BM25_CACHE_LOCK:
        cached = _BM25_INDEX_CACHE.get(cache_key)
        if cached is not None:
            cached_count, cached_version, cached_index = cached
            if (current_count is None or current_count == cached_count) and current_version == cached_version:
                _BM25_INDEX_CACHE.move_to_end(cache_key)
                return cached_index

    # Per-repo build lock prevents duplicate concurrent builds for the same repo_id
    build_lock = _get_build_lock(cache_key)
    with build_lock:
        # Re-read count/version & double-check cache after acquiring build_lock
        if hasattr(vstore, "count"):
            try:
                cnt = vstore.count(repo_id=repo_id)
                if isinstance(cnt, int):
                    current_count = cnt
            except Exception:
                current_count = None
        current_version = _get_repo_version(vstore, repo_id)

        with _BM25_CACHE_LOCK:
            cached = _BM25_INDEX_CACHE.get(cache_key)
            if cached is not None:
                cached_count, cached_version, cached_index = cached
                if (current_count is None or current_count == cached_count) and current_version == cached_version:
                    _BM25_INDEX_CACHE.move_to_end(cache_key)
                    return cached_index
            start_gen = _BM25_INVALIDATION_GEN.get(cache_key, 0)

        try:
            chunks = vstore.get_repo_chunks(repo_id)
        except Exception as exc:
            logger.warning("Failed to load chunks for BM25 index (repo_id=%s): %s", repo_id, exc)
            return None

        if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)) or not chunks:
            return None
        if not all(hasattr(c, "chunk_id") and isinstance(getattr(c, "content", None), str) for c in chunks):
            return None

        index = BM25Index(chunks)
        with _BM25_CACHE_LOCK:
            # Only cache if repository was not invalidated mid-build
            if _BM25_INVALIDATION_GEN.get(cache_key, 0) == start_gen:
                _BM25_INDEX_CACHE[cache_key] = (len(chunks), current_version, index)
                _BM25_INDEX_CACHE.move_to_end(cache_key)
                while len(_BM25_INDEX_CACHE) > MAX_BM25_CACHE_REPOS:
                    _BM25_INDEX_CACHE.popitem(last=False)
        return index


def _compute_exact_match_boost(chunk: RetrievedChunk, query_terms: list[str]) -> float:
    """Compute a bounded ranking boost for exact symbol and file-path matches."""
    if not query_terms:
        return 0.0

    boost = 0.0
    symbol_lower = (chunk.symbol_name or "").strip().lower()
    if symbol_lower:
        if symbol_lower in query_terms:
            boost += 0.025
        elif len(symbol_lower) >= 3 and any(
            len(term) >= 4 and (term in symbol_lower or symbol_lower in term)
            for term in query_terms
        ):
            boost += 0.008

    path_lower = chunk.file_path.lower()
    filename = path_lower.rsplit("/", 1)[-1]
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    if any(
        term == filename or term == path_lower or (len(stem) >= 3 and term == stem)
        for term in query_terms
    ):
        boost += 0.010

    return min(boost, 0.035)


def classify_query_intent(query: str) -> str:
    """Classify query intent across project understanding and code-retrieval domains."""
    text = (query or "").strip()
    if not text:
        return "general"
    if _TECH_STACK_QUERY_RE.search(text):
        return "tech_stack"
    if _ARCHITECTURE_QUERY_RE.search(text):
        return "architecture"
    if _OVERVIEW_QUERY_RE.search(text):
        return "overview"
    if _AUTH_QUERY_RE.search(text):
        return "auth"
    if _DB_API_QUERY_RE.search(text):
        return "database_api"
    if _DEPENDENCY_QUERY_RE.search(text):
        return "dependency"
    if _SECURITY_PERF_QUERY_RE.search(text):
        return "security_perf"
    if _SYMBOL_FILE_QUERY_RE.search(text):
        return "symbol_file"
    return "general"


def classify_chunk_role(chunk: RetrievedChunk) -> str:
    """Classify a retrieved chunk's evidence role using path and language metadata."""
    path_lower = (chunk.file_path or "").replace("\\", "/").lower()
    filename = path_lower.rsplit("/", 1)[-1]

    if filename in _MANIFEST_FILENAMES or (filename.startswith("requirements") and filename.endswith(".txt")):
        return "dependency_manifest"
    if filename.startswith("readme") or (
        (filename.endswith(_DOC_EXTENSIONS) or filename == "overview.txt")
        and any(marker in filename for marker in _OVERVIEW_DOC_MARKERS)
    ):
        return "overview_doc"
    if (
        filename.endswith(_DOC_EXTENSIONS)
        or (filename.endswith(".txt") and filename != "cmakelists.txt")
        or bool(_DOCS_PATH_RE.search(path_lower))
    ):
        return "documentation"
    if (
        filename in _CONFIG_FILENAMES
        or filename.startswith(("docker-compose", "vite.config.", "next.config.", "nuxt.config.", "tsconfig", "nitro.config"))
        or chunk.language in ("YAML", "TOML", "Dockerfile")
    ):
        return "config"
    return "source_code"


def _query_scope_flags(query: str) -> tuple[bool, bool]:
    """Return (asks_backend_only, asks_frontend_only) flags from the user query."""
    q_lower = (query or "").lower()
    has_backend = bool(re.search(r"\b(?:backend|back-end|server|api|database|db|orm)\b", q_lower))
    has_frontend = bool(re.search(r"\b(?:frontend|front-end|client|ui|browser)\b", q_lower))
    return (has_backend and not has_frontend), (has_frontend and not has_backend)


def _compute_intent_relevance_adjustment(chunk: RetrievedChunk, query: str, intent: str) -> float:
    """Compute a bounded role-and-scope relevance adjustment for structured queries."""
    if intent == "general":
        return 0.0

    path_lower = (chunk.file_path or "").replace("\\", "/").lower()
    filename = path_lower.rsplit("/", 1)[-1]
    role = classify_chunk_role(chunk)
    is_test = bool(_TEST_PATH_RE.search(path_lower))
    asks_about_tests = bool(re.search(r"\b(?:tests?|pytest|vitest|unit\s+tests?)\b", query or "", re.IGNORECASE))

    if intent == "overview":
        if is_test and not asks_about_tests:
            return -0.012
        if role == "overview_doc":
            is_root_readme = filename.startswith("readme") and "/" not in path_lower
            score = 0.028 if is_root_readme else 0.022
            if chunk.start_line <= 80:
                score += 0.006
            return score
        if role == "documentation":
            return 0.012
        if role == "dependency_manifest" and chunk.start_line <= 40:
            return 0.008
        if filename in ("main.py", "app.py", "app.tsx", "index.ts", "index.tsx"):
            return 0.006
        return 0.0

    if intent == "architecture":
        if is_test and not asks_about_tests:
            return -0.016
        if filename in ("main.py", "app.py", "app.tsx", "client.ts", "index.ts", "index.tsx", "vite.config.ts", "vite.config.js"):
            return 0.026
        if role == "dependency_manifest":
            return 0.014
        if role == "overview_doc" and "/" not in path_lower:
            return 0.016
        if role == "documentation":
            return -0.008
        if any(seg in path_lower for seg in ("/routers/", "/routes/", "/services/", "/api/", "/views/", "/controllers/")):
            return 0.018
        if role == "config":
            return 0.010
        return 0.004

    if intent == "tech_stack":
        if is_test and not asks_about_tests:
            return -0.015

        asks_backend, asks_frontend = _query_scope_flags(query)
        is_frontend = bool(_FRONTEND_PATH_RE.search(path_lower))
        is_backend = (not is_frontend) and (
            bool(_BACKEND_PATH_RE.search(path_lower)) or chunk.language in _BACKEND_LANGUAGES
        )
        has_import_or_dep = bool(_IMPORT_SIGNAL_RE.search(chunk.content or ""))

        if role == "dependency_manifest":
            if asks_backend:
                if is_frontend:
                    return -0.006
                return 0.034 if _BACKEND_PATH_RE.search(path_lower) else 0.026
            if asks_frontend:
                if _BACKEND_PATH_RE.search(path_lower):
                    return -0.006
                return 0.034 if is_frontend else 0.022
            return 0.028

        if role in ("config", "source_code"):
            if asks_backend:
                if is_frontend:
                    return -0.014
                base = 0.020 if is_backend else 0.008
                return base + (0.008 if has_import_or_dep else 0.0)
            if asks_frontend:
                if is_backend and not is_frontend:
                    return -0.014
                base = 0.020 if is_frontend else 0.008
                return base + (0.008 if has_import_or_dep else 0.0)
            return 0.012 + (0.006 if has_import_or_dep else 0.0)

        # Documentation / overview docs on tech_stack queries are secondary to manifests/code
        if asks_backend and is_frontend:
            return -0.022
        if asks_backend and _DOCS_PATH_RE.search(path_lower):
            return -0.016
        if role == "overview_doc":
            return -0.004
        return -0.012

    if intent in ("auth", "database_api", "dependency", "security_perf", "symbol_file"):
        if is_test and not asks_about_tests:
            return -0.014
        if role in ("documentation", "overview_doc"):
            return -0.010
        if intent == "auth" and any(k in path_lower for k in ("auth", "security", "login", "token", "middleware")):
            return 0.024
        if intent == "database_api" and any(k in path_lower for k in ("vector_store", "db", "database", "schema", "router", "route", "api", "model")):
            return 0.022
        if intent == "dependency" and any(k in path_lower for k in ("dependency", "graph", "impact", "package.json", "requirements")):
            return 0.022
        if intent == "security_perf" and any(k in path_lower for k in ("security", "ingestor", "upload", "pipeline", "embeddings")):
            return 0.020
        if role == "source_code":
            return 0.006

    return 0.0


def _collect_intent_candidates(
    query: str,
    chunks: Sequence[RetrievedChunk],
    intent: str,
    max_candidates: int = 24,
) -> list[RetrievedChunk]:
    """Select high-value structural candidates (manifests, code, entry points, or overview docs) from cached chunks."""
    if intent == "general" or not chunks or max_candidates <= 0:
        return []

    scored: list[tuple[float, int, str, RetrievedChunk]] = []
    for chunk in chunks:
        adj = _compute_intent_relevance_adjustment(chunk, query, intent)
        if adj > 0.0:
            scored.append((-adj, int(chunk.start_line), chunk.file_path, chunk))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3].chunk_id))
    return [item[3] for item in scored[:max_candidates]]


def _are_chunks_overlapping(a: RetrievedChunk, b: RetrievedChunk) -> bool:
    """Return True if two chunks from the same file substantially overlap in source lines."""
    if a.chunk_id == b.chunk_id:
        return True
    if a.file_path != b.file_path:
        return False
    a_start, a_end = max(1, int(a.start_line)), max(1, int(a.end_line))
    b_start, b_end = max(1, int(b.start_line)), max(1, int(b.end_line))
    overlap = min(a_end, b_end) - max(a_start, b_start) + 1
    if overlap <= 0:
        return False
    shorter = max(1, min(a_end - a_start + 1, b_end - b_start + 1))
    return (overlap / shorter) >= 0.6


def select_diverse_chunks(
    ranked_chunks: Sequence[RetrievedChunk],
    top_k: int,
    *,
    max_per_file: int | None = None,
) -> list[RetrievedChunk]:
    """Deduplicate overlapping chunks and enforce multi-file diversity before filling up to *top_k*."""
    if not ranked_chunks or top_k <= 0:
        return []

    file_cap = max_per_file if max_per_file is not None else (2 if top_k >= 6 else max(2, top_k))
    selected: list[RetrievedChunk] = []
    deferred: list[RetrievedChunk] = []
    counts_by_file: dict[str, int] = {}

    def _overlaps_any_selected(cand: RetrievedChunk) -> bool:
        return any(_are_chunks_overlapping(cand, existing) for existing in selected)

    seen_ids: set[str] = set()
    unique_ranked: list[RetrievedChunk] = []
    for ch in ranked_chunks:
        if ch.chunk_id not in seen_ids:
            seen_ids.add(ch.chunk_id)
            unique_ranked.append(ch)

    for chunk in unique_ranked:
        if _overlaps_any_selected(chunk):
            continue
        f_count = counts_by_file.get(chunk.file_path, 0)
        if f_count < file_cap:
            selected.append(chunk)
            counts_by_file[chunk.file_path] = f_count + 1
            if len(selected) >= top_k:
                return selected
        else:
            deferred.append(chunk)

    for chunk in deferred:
        if _overlaps_any_selected(chunk):
            continue
        selected.append(chunk)
        if len(selected) >= top_k:
            break

    return selected


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievedChunk],
    bm25_results: Sequence[RetrievedChunk],
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    structural_results: Sequence[RetrievedChunk] | None = None,
    diversify: bool = True,
    max_per_file: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse dense, BM25, and optional structural rankings with RRF, evidence boosts, and diversity."""
    if top_k <= 0:
        return []

    k_const = max(1, rrf_k)
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_results, start=1):
        chunks_by_id[chunk.chunk_id] = chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k_const + rank))

    for rank, chunk in enumerate(bm25_results, start=1):
        if chunk.chunk_id not in chunks_by_id:
            chunks_by_id[chunk.chunk_id] = chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k_const + rank))

    if structural_results:
        for rank, chunk in enumerate(structural_results, start=1):
            if chunk.chunk_id not in chunks_by_id:
                chunks_by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k_const + rank))

    if not chunks_by_id:
        return []

    raw_terms = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9_./-]+", query)
        if len(t) >= 2 and t.lower() not in _STOP_WORDS
    ]
    intent = classify_query_intent(query)

    ranked: list[tuple[float, float, str]] = []
    for chunk_id, base_rrf in scores.items():
        chunk = chunks_by_id[chunk_id]
        boost = _compute_exact_match_boost(chunk, raw_terms)
        intent_adj = _compute_intent_relevance_adjustment(chunk, query, intent)
        dist = chunk.distance if chunk.distance is not None else float("inf")
        ranked.append((-(base_rrf + boost + intent_adj), dist, chunk_id))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    ordered = [chunks_by_id[chunk_id] for _, _, chunk_id in ranked]
    if not diversify:
        return ordered[:top_k]
    return select_diverse_chunks(ordered, top_k=top_k, max_per_file=max_per_file)


def index_repository_files(
    repo_id: str,
    processed_files: Sequence[ProcessedFile],
    embedding_service: BaseEmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    persist_batch_size: int = DEFAULT_INDEX_PERSIST_BATCH_SIZE,
    precomputed_chunks: Sequence[CodeChunk] | None = None,
    progress_callback: Callable[[str, int, int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[int, list[CodeChunk]]:
    """Convert ingested files to chunks, generate embeddings, and persist in ChromaDB.

    Processes unindexed chunks in incremental batches to support large repositories
    and safe resume after interruption without re-embedding already indexed chunks.
    Accepts optional *precomputed_chunks* to avoid duplicate AST parsing, an
    optional *progress_callback(stage, processed_chunks, total_chunks, indexed_chunks)*,
    and an optional *cancel_check* callback to interrupt long CPU embedding loops cleanly.
    Returns (num_chunks_indexed, chunks).
    """
    if not processed_files and not precomputed_chunks:
        return 0, []

    def _raise_if_cancelled() -> None:
        if cancel_check and cancel_check():
            from app.services.ingestor import IngestionCancelledError

            raise IngestionCancelledError("Ingestion job cancelled by user.")

    _raise_if_cancelled()

    # 1. Reuse precomputed chunks if provided, otherwise chunk files once
    chunks = (
        list(precomputed_chunks)
        if precomputed_chunks is not None
        else chunk_processed_files(processed_files, repo_id=repo_id)
    )
    if not chunks:
        return 0, []

    _raise_if_cancelled()

    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
    emb_svc = embedding_service or get_embedding_provider()

    # 2. Check for already indexed chunks for this repo to avoid duplicate embedding calls
    existing_ids = vstore.get_existing_chunk_ids(repo_id)
    chunks_to_embed = [c for c in chunks if c.chunk_id not in existing_ids]
    total_chunks = len(chunks)
    already_indexed = len(chunks) - len(chunks_to_embed)

    if not chunks_to_embed:
        logger.info(
            "All %d chunks for repo_id '%s' are already indexed in ChromaDB. Skipping embedding.",
            total_chunks,
            repo_id,
        )
        if progress_callback:
            progress_callback("indexing", total_chunks, total_chunks, total_chunks)
        return total_chunks, chunks

    total_to_embed = len(chunks_to_embed)
    logger.info(
        "Found %d existing chunks for repo '%s'. Embedding %d new/unindexed chunks (provider=%s, collection=%s).",
        len(existing_ids),
        repo_id,
        total_to_embed,
        settings.embedding_provider,
        vstore.collection_name,
    )

    # 3. Embed and persist incrementally in bounded batches
    effective_persist_batch = max(1, persist_batch_size)
    embed_sub_batch = max(1, min(effective_persist_batch, int(settings.local_embedding_batch_size or 16)))
    processed_so_far = already_indexed
    indexed_so_far = already_indexed

    for start_idx in range(0, total_to_embed, effective_persist_batch):
        _raise_if_cancelled()
        batch_chunks = chunks_to_embed[start_idx : start_idx + effective_persist_batch]

        if progress_callback:
            progress_callback("embedding", processed_so_far, total_chunks, indexed_so_far)

        if cancel_check is not None and len(batch_chunks) > embed_sub_batch:
            batch_embeddings: list[list[float]] = []
            for emb_offset in range(0, len(batch_chunks), embed_sub_batch):
                _raise_if_cancelled()
                sub_chunks = batch_chunks[emb_offset : emb_offset + embed_sub_batch]
                batch_embeddings.extend(emb_svc.embed_chunks(sub_chunks))
                _raise_if_cancelled()
                processed_so_far += len(sub_chunks)
                if progress_callback and (emb_offset + len(sub_chunks)) < len(batch_chunks):
                    progress_callback("embedding", processed_so_far, total_chunks, indexed_so_far)
        else:
            batch_embeddings = emb_svc.embed_chunks(batch_chunks)
            _raise_if_cancelled()
            processed_so_far += len(batch_chunks)

        if progress_callback:
            progress_callback("indexing", processed_so_far, total_chunks, indexed_so_far)

        _raise_if_cancelled()
        vstore.upsert_chunks(batch_chunks, batch_embeddings)
        indexed_so_far += len(batch_chunks)

        done_count = min(start_idx + len(batch_chunks), total_to_embed)
        pct = (done_count / total_to_embed) * 100.0
        logger.info(
            "Indexing progress for repo '%s': %d/%d new chunks persisted (%.1f%%)",
            repo_id,
            done_count,
            total_to_embed,
            pct,
        )
        if progress_callback:
            progress_callback("indexing", processed_so_far, total_chunks, indexed_so_far)
        _raise_if_cancelled()

    invalidate_bm25_cache(repo_id, getattr(vstore, "collection_name", None))
    total_in_repo = vstore.count(repo_id=repo_id)
    logger.info(
        "Successfully updated vector store for repo '%s'. Total indexed: %d",
        repo_id,
        total_in_repo,
    )
    return total_in_repo, chunks


def search_codebase(
    query: str,
    repo_id: str,
    top_k: int = 5,
    embedding_service: BaseEmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    search_mode: str | None = None,
    query_embedding: Sequence[float] | None = None,
    diversify: bool = True,
    max_per_file: int | None = None,
) -> list[RetrievedChunk]:
    """Search indexed codebase using hybrid (BM25 + dense RRF) or semantic retrieval.

    Strictly isolated to *repo_id*. Returns up to *top_k* relevant chunks with
    full source content, location metadata, overlap deduplication, and file diversity.
    """
    if not query or not query.strip() or top_k <= 0:
        return []

    mode = (search_mode or settings.default_search_mode).strip().lower()
    if mode not in ("hybrid", "semantic"):
        raise ValueError(f"Unsupported search_mode '{mode}'. Must be 'hybrid' or 'semantic'.")

    # 1. Embed query (or reuse precomputed query embedding)
    if query_embedding is not None:
        query_emb = list(query_embedding)
    else:
        emb_svc = embedding_service or get_embedding_provider()
        query_emb = emb_svc.embed_query(query)

    # 2. Retrieve from vector store
    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
    if mode == "semantic":
        sem_candidate_k = min(max(top_k * 2, 16), 100) if (diversify and top_k >= 6) else top_k
        sem_results = vstore.query(
            query_embedding=query_emb,
            repo_id=repo_id,
            top_k=sem_candidate_k,
        )
        if diversify and top_k >= 6:
            return select_diverse_chunks(sem_results, top_k=top_k, max_per_file=max_per_file)
        return sem_results

    candidate_k = min(max(top_k * 3, 24), 100)
    dense_results = vstore.query(
        query_embedding=query_emb,
        repo_id=repo_id,
        top_k=candidate_k,
    )

    bm25_index = _get_or_build_bm25_index(repo_id=repo_id, vstore=vstore)
    if bm25_index is None:
        if diversify and top_k >= 6:
            return select_diverse_chunks(dense_results, top_k=top_k, max_per_file=max_per_file)
        return list(dense_results[:top_k])

    bm25_results = bm25_index.search(query=query, top_k=candidate_k)
    intent = classify_query_intent(query)
    structural_results = (
        _collect_intent_candidates(
            query=query,
            chunks=bm25_index.chunks,
            intent=intent,
            max_candidates=candidate_k,
        )
        if intent != "general"
        else None
    )
    return reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        query=query,
        top_k=top_k,
        rrf_k=settings.hybrid_rrf_k,
        structural_results=structural_results,
        diversify=diversify,
        max_per_file=max_per_file,
    )
