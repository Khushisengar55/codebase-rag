"""ChromaDB vector store service for Codebase RAG Assistant.

Manages persistent local vector storage of code chunks and their embeddings.
Provides semantic similarity retrieval with repository-level isolation.

Features
--------
- Persistent local storage using chromadb.PersistentClient.
- Exact metadata preservation: repo_id, file_path, language, symbol_name,
  symbol_type, start_line, end_line.
- Repository-level isolation using ChromaDB 'where' filtering.
- Batch upsert with automatic chunk deduplication.
- Repository-specific deletion to cleanly purge re-ingested codebases.
- Safe handling of empty collections and unknown repository queries.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Any, Sequence

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from app.config import settings
from app.schemas import CodeChunk, RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_UPSERT_BATCH_SIZE: int = 100
DEFAULT_DELETE_BATCH_SIZE: int = 500


def _is_too_many_sql_variables_error(exc: Exception) -> bool:
    """Return True if an exception is caused by SQLite's bind-variable limit."""
    message = str(exc).lower()
    return "too many sql variables" in message or "sql variables" in message


class ChromaVectorStore:
    """Manages persistent code chunk storage and semantic retrieval in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        client: ClientAPI | None = None,
    ):
        self._persist_dir = str(persist_dir or settings.chroma_persist_dir)
        self._collection_name = collection_name or settings.active_collection_name
        self._client: ClientAPI = client or self._init_client()
        self._collection: Collection = self._get_or_create_collection()
        self._repo_versions: dict[str, int] = {}

    def _bump_repo_version(self, repo_id: str) -> None:
        """Increment local mutation version and invalidate cached BM25 & project summary caches for repo_id."""
        self._repo_versions[repo_id] = self._repo_versions.get(repo_id, 0) + 1
        try:
            from app.services.pipeline import invalidate_bm25_cache

            invalidate_bm25_cache(repo_id, self._collection_name)
        except Exception:
            pass
        try:
            from app.services.project_understanding import invalidate_project_summary

            invalidate_project_summary(repo_id, self._collection_name, self._persist_dir)
        except Exception:
            pass

    def _init_client(self) -> ClientAPI:
        """Initialize a persistent ChromaDB client."""
        # Ensure directory exists
        Path(self._persist_dir).mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=self._persist_dir)

    def _get_or_create_collection(self) -> Collection:
        """Get or create the target Chroma collection."""
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"description": "Codebase RAG code chunks with metadata"},
        )

    @property
    def persist_dir(self) -> str:
        """Persistence directory path."""
        return self._persist_dir

    @property
    def collection_name(self) -> str:
        """Active collection name."""
        return self._collection_name

    def count(self, repo_id: str | None = None) -> int:
        """Return total chunks in the collection or count for a specific repo_id."""
        if repo_id is None:
            return self._collection.count()
        results = self._collection.get(where={"repo_id": repo_id})
        return len(results.get("ids", []))

    def upsert_chunks(
        self,
        chunks: Sequence[CodeChunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> int:
        """Upsert code chunks and their precomputed embeddings in batches.

        Guarantees:
        - len(chunks) must equal len(embeddings).
        - Empty inputs return 0.
        - None values in metadata are sanitized for ChromaDB compatibility.
        - Duplicate chunk IDs are updated cleanly.
        """
        if not chunks:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: received {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        total_upserted = 0
        total_items = len(chunks)

        for i in range(0, total_items, batch_size):
            chunk_slice = chunks[i : i + batch_size]
            emb_slice = embeddings[i : i + batch_size]

            # Skip any entries with empty embeddings
            valid_entries = [
                (c, list(e)) for c, e in zip(chunk_slice, emb_slice) if e and len(e) > 0
            ]
            if not valid_entries:
                continue

            ids: list[str] = [c.chunk_id for c, _ in valid_entries]
            documents: list[str] = [c.content for c, _ in valid_entries]
            embs: list[list[float]] = [e for _, e in valid_entries]
            metadatas: list[dict[str, Any]] = [
                {
                    "repo_id": c.repo_id,
                    "file_path": c.file_path,
                    "language": c.language,
                    "symbol_name": c.symbol_name or "",
                    "symbol_type": c.symbol_type,
                    "start_line": int(c.start_line),
                    "end_line": int(c.end_line),
                }
                for c, _ in valid_entries
            ]

            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embs,
                metadatas=metadatas,
            )
            total_upserted += len(ids)

        if total_upserted > 0:
            for rid in {c.repo_id for c in chunks}:
                self._bump_repo_version(rid)

        return total_upserted

    def query(
        self,
        query_embedding: Sequence[float],
        repo_id: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Perform semantic retrieval strictly isolated to repo_id.

        Returns the top_k most similar chunks, sorted by ascending distance.
        Returns an empty list if the collection has no chunks for repo_id.
        """
        if not query_embedding:
            return []

        # If collection is completely empty, return empty list
        if self._collection.count() == 0:
            return []

        # Query with repository isolation
        results = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=top_k,
            where={"repo_id": repo_id},
        )

        ids_list = results.get("ids", [[]])
        if not ids_list or not ids_list[0]:
            return []

        ids = ids_list[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if results.get("distances") else [None] * len(ids)

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            meta = meta or {}
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    repo_id=str(meta.get("repo_id", repo_id)),
                    file_path=str(meta.get("file_path", "")),
                    language=str(meta.get("language", "Unknown")),
                    symbol_name=str(meta.get("symbol_name", "")) or None,
                    symbol_type=str(meta.get("symbol_type", "block")),
                    start_line=int(meta.get("start_line", 1)),
                    end_line=int(meta.get("end_line", 1)),
                    content=doc or "",
                    distance=float(dist) if dist is not None else None,
                )
            )

        return retrieved

    def _get_repo_chunk_id_batch(self, repo_id: str, limit: int) -> list[str]:
        """Fetch up to `limit` chunk IDs for `repo_id` without pulling documents or metadata."""
        try:
            batch = self._collection.get(
                where={"repo_id": repo_id},
                limit=limit,
                include=[],
            )
        except TypeError:
            batch = self._collection.get(where={"repo_id": repo_id})
        return list(batch.get("ids") or [])

    def _delete_ids_with_adaptive_batching(self, ids: list[str]) -> None:
        """Delete chunk IDs, splitting batches if SQLite bind-variable limits are hit."""
        if not ids:
            return
        try:
            self._collection.delete(ids=ids)
        except Exception as exc:
            if len(ids) > 1 and _is_too_many_sql_variables_error(exc):
                mid = len(ids) // 2
                self._delete_ids_with_adaptive_batching(ids[:mid])
                self._delete_ids_with_adaptive_batching(ids[mid:])
                return
            raise

    def _delete_repo_in_batches(
        self,
        repo_id: str,
        batch_size: int = DEFAULT_DELETE_BATCH_SIZE,
    ) -> int:
        """Delete all chunks for `repo_id` using bounded ID batches."""
        effective_batch_size = max(1, int(batch_size))
        deleted_total = 0
        previous_batch_ids: set[str] = set()

        while True:
            ids = self._get_repo_chunk_id_batch(repo_id, effective_batch_size)
            if not ids:
                break

            batch_id_set = set(ids)
            if previous_batch_ids and batch_id_set.issubset(previous_batch_ids):
                raise RuntimeError(
                    f"Aborted batched deletion for repository '{repo_id}': collection did not advance."
                )

            for offset in range(0, len(ids), effective_batch_size):
                id_slice = ids[offset : offset + effective_batch_size]
                self._delete_ids_with_adaptive_batching(id_slice)
                deleted_total += len(id_slice)

            previous_batch_ids = batch_id_set

        return deleted_total

    def delete_repo(self, repo_id: str) -> int:
        """Delete all indexed chunks for a specific repository.

        Prefers single-call repo-filtered deletion when supported by ChromaDB and
        falls back to bounded batch ID deletion if needed to avoid SQLite's
        bind-variable limit. Returns the number of chunks removed.
        """
        deleted_count = 0
        before_total: int | None = None
        try:
            before_total = self._collection.count()
            if before_total == 0:
                self._bump_repo_version(repo_id)
                return 0
            result = self._collection.delete(where={"repo_id": repo_id})
            if isinstance(result, Mapping) and "deleted" in result and result["deleted"] is not None:
                deleted_count = int(result["deleted"])
            else:
                after_total = self._collection.count()
                deleted_count = max(0, before_total - after_total)
        except Exception as exc:
            if not (
                isinstance(exc, (TypeError, NotImplementedError, ValueError))
                or _is_too_many_sql_variables_error(exc)
            ):
                raise
            logger.debug(
                "Falling back to bounded batch deletion for repo_id=%s (%s)",
                repo_id,
                exc,
            )
            deleted_count = self._delete_repo_in_batches(repo_id)

        self._bump_repo_version(repo_id)
        return deleted_count

    def get_existing_chunk_ids(self, repo_id: str) -> set[str]:
        """Return the set of chunk IDs already present in the collection for a repository."""
        existing = self._collection.get(where={"repo_id": repo_id})
        return set(existing.get("ids", []))

    def get_repo_chunks(self, repo_id: str) -> list[RetrievedChunk]:
        """Retrieve all chunks stored for a repository (unsorted)."""
        res = self._collection.get(where={"repo_id": repo_id})
        ids = res.get("ids", [])
        docs = res.get("documents", [])
        metas = res.get("metadatas", [])

        chunks: list[RetrievedChunk] = []
        for chunk_id, doc, meta in zip(ids, docs, metas):
            meta = meta or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    repo_id=str(meta.get("repo_id", repo_id)),
                    file_path=str(meta.get("file_path", "")),
                    language=str(meta.get("language", "Unknown")),
                    symbol_name=str(meta.get("symbol_name", "")) or None,
                    symbol_type=str(meta.get("symbol_type", "block")),
                    start_line=int(meta.get("start_line", 1)),
                    end_line=int(meta.get("end_line", 1)),
                    content=doc or "",
                    distance=None,
                )
            )
        return chunks


# Singleton instance
_vector_store: ChromaVectorStore | None = None


def get_vector_store(
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    client: ClientAPI | None = None,
) -> ChromaVectorStore:
    """Return the global ChromaVectorStore instance or create one with custom params."""
    global _vector_store
    if persist_dir or collection_name or client:
        return ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
            client=client,
        )
    if _vector_store is None:
        _vector_store = ChromaVectorStore()
    return _vector_store
