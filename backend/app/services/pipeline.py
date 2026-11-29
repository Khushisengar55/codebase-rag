"""End-to-end RAG pipeline orchestration for Codebase RAG Assistant.

Connects:
Ingestion (ProcessedFile) -> Code Parsing & Chunking (CodeChunk) ->
Embedding Generation (Local SentenceTransformers) -> Vector Storage & Retrieval (ChromaDB).
"""

from __future__ import annotations

import logging
from typing import Callable, Sequence

from app.config import settings
from app.schemas import CodeChunk, ProcessedFile, RetrievedChunk
from app.services.chunker import chunk_processed_files
from app.services.embeddings import BaseEmbeddingProvider, get_embedding_provider
from app.services.vector_store import ChromaVectorStore, get_vector_store

logger = logging.getLogger(__name__)

DEFAULT_INDEX_PERSIST_BATCH_SIZE: int = 100


def index_repository_files(
    repo_id: str,
    processed_files: Sequence[ProcessedFile],
    embedding_service: BaseEmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    persist_batch_size: int = DEFAULT_INDEX_PERSIST_BATCH_SIZE,
    precomputed_chunks: Sequence[CodeChunk] | None = None,
    progress_callback: Callable[[str, int, int, int], None] | None = None,
) -> tuple[int, list[CodeChunk]]:
    """Convert ingested files to chunks, generate embeddings, and persist in ChromaDB.

    Processes unindexed chunks in incremental batches to support large repositories
    and safe resume after interruption without re-embedding already indexed chunks.
    Accepts optional *precomputed_chunks* to avoid duplicate AST parsing and an
    optional *progress_callback(stage, processed_chunks, total_chunks, indexed_chunks)*.
    Returns (num_chunks_indexed, chunks).
    """
    if not processed_files and not precomputed_chunks:
        return 0, []

    # 1. Reuse precomputed chunks if provided, otherwise chunk files once
    chunks = (
        list(precomputed_chunks)
        if precomputed_chunks is not None
        else chunk_processed_files(processed_files, repo_id=repo_id)
    )
    if not chunks:
        return 0, []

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
    processed_so_far = already_indexed
    indexed_so_far = already_indexed

    for start_idx in range(0, total_to_embed, effective_persist_batch):
        batch_chunks = chunks_to_embed[start_idx : start_idx + effective_persist_batch]

        if progress_callback:
            progress_callback("embedding", processed_so_far, total_chunks, indexed_so_far)

        batch_embeddings = emb_svc.embed_chunks(batch_chunks)
        processed_so_far += len(batch_chunks)

        if progress_callback:
            progress_callback("indexing", processed_so_far, total_chunks, indexed_so_far)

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
) -> list[RetrievedChunk]:
    """Search indexed codebase using a natural-language query with repository isolation.

    Returns the top_k most relevant code chunks with full source content
    and location metadata.
    """
    if not query or not query.strip():
        return []

    # 1. Embed query
    emb_svc = embedding_service or get_embedding_provider()
    query_emb = emb_svc.embed_query(query)

    # 2. Retrieve from vector store
    vstore = vector_store or get_vector_store(collection_name=settings.active_collection_name)
    return vstore.query(
        query_embedding=query_emb,
        repo_id=repo_id,
        top_k=top_k,
    )
