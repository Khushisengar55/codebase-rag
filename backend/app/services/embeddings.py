"""Local SentenceTransformers embedding service.

Generates 384-dimensional normalized vector embeddings for code chunks and
search queries locally on CPU using `sentence-transformers/all-MiniLM-L6-v2`.

Features
--------
- Zero external embedding API calls or rate limits.
- Length-sorted batching to minimize padding overhead while restoring exact input order.
- torch.inference_mode() and configurable CPU thread/batch settings with automatic
  memory-pressure fallback for 8 GB RAM environments.
- Thread-safe model singleton cache with local_files_only fast path when cached.
- Identical model and L2 normalization for both document and query embeddings.
- API key / token redaction helper for safe error logging.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
import gc
import logging
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Sequence

from app.config import settings
from app.schemas import CodeChunk

logger = logging.getLogger(__name__)


def sanitize_error_message(error: Exception | str) -> str:
    """Sanitize error messages to ensure API keys, DB passwords, and tokens are never exposed."""
    msg = str(error)
    msg = re.sub(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/@\s]+:)([^@\s]+)(@)", r"\1[REDACTED]\3", msg)
    msg = re.sub(r"gsk_[0-9A-Za-z\-_]{20,}", "[REDACTED_API_KEY]", msg)
    msg = re.sub(
        r"(password|passwd|pwd|secret|key|api_key|token)=([^&\s]+)",
        r"\1=[REDACTED]",
        msg,
        flags=re.IGNORECASE,
    )
    return msg


def _is_memory_pressure_error(error: Exception) -> bool:
    """Detect CPU memory allocation failures (e.g. PyTorch DefaultCPUAllocator OOM)."""
    if isinstance(error, MemoryError):
        return True
    msg = str(error).lower()
    return any(
        marker in msg
        for marker in ("not enough memory", "defaultcpuallocator", "out of memory", "alloc_cpu")
    )


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @property
    @abstractmethod
    def model(self) -> str:
        """The configured embedding model name."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this embedding model."""

    @abstractmethod
    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate embedding vectors for a sequence of strings."""

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single string."""
        if not text or not text.strip():
            return []
        embeddings = self.embed_texts([text], batch_size=1)
        return embeddings[0] if embeddings else []

    def embed_query(self, query: str) -> list[float]:
        """Embed a natural-language search query."""
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty.")
        return self.embed_text(query)

    def embed_chunks(
        self,
        chunks: Sequence[CodeChunk],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate embeddings for a sequence of CodeChunk objects."""
        if not chunks:
            return []
        texts = [chunk.content for chunk in chunks]
        return self.embed_texts(texts, batch_size=batch_size)


# Thread-safe model cache for local SentenceTransformers so models load once and are reused
_LOCAL_MODEL_CACHE: dict[str, Any] = {}
_LOCAL_MODEL_LOCK = threading.Lock()


class LocalEmbeddingService(BaseEmbeddingProvider):
    """Local CPU embedding provider using SentenceTransformers (no external API calls)."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        num_threads: int | None = None,
        device: str = "cpu",
        model_instance: Any | None = None,
    ):
        self._model_name = model_name or settings.local_embedding_model
        self.batch_size = batch_size or settings.local_embedding_batch_size
        self._num_threads = num_threads or settings.local_embedding_threads
        self._device = device
        self._model = model_instance

    @property
    def model(self) -> str:
        """The configured local SentenceTransformers model name."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Vector dimension produced by the local embedding model (384 for all-MiniLM-L6-v2)."""
        if self._model is not None and hasattr(self._model, "get_sentence_embedding_dimension"):
            dim = self._model.get_sentence_embedding_dimension()
            if dim:
                return int(dim)
        return 384

    def _configure_torch_threads(self, threads: int) -> None:
        """Safely configure PyTorch CPU intra-op threads."""
        try:
            import torch

            torch.set_num_threads(max(1, threads))
        except Exception:
            pass

    def _get_model(self) -> Any:
        """Lazily load and cache the SentenceTransformer model on CPU, preferring local cache."""
        if self._model is not None:
            return self._model

        cache_key = f"{self._model_name}:{self._device}"
        with _LOCAL_MODEL_LOCK:
            if cache_key not in _LOCAL_MODEL_CACHE:
                configured_hf_home = settings.hf_home or os.getenv("HF_HOME", "")
                if configured_hf_home:
                    os.environ.setdefault("HF_HOME", configured_hf_home)
                    try:
                        Path(configured_hf_home).mkdir(parents=True, exist_ok=True)
                    except OSError:
                        pass
                self._configure_torch_threads(self._num_threads)
                logger.info(
                    "Loading local embedding model '%s' on device='%s' (threads=%d)...",
                    self._model_name,
                    self._device,
                    self._num_threads,
                )
                from sentence_transformers import SentenceTransformer

                try:
                    _LOCAL_MODEL_CACHE[cache_key] = SentenceTransformer(
                        self._model_name,
                        device=self._device,
                        local_files_only=True,
                    )
                except Exception:
                    logger.info(
                        "Local cache miss for '%s'; fetching from HuggingFace Hub...",
                        self._model_name,
                    )
                    _LOCAL_MODEL_CACHE[cache_key] = SentenceTransformer(
                        self._model_name,
                        device=self._device,
                    )
            self._model = _LOCAL_MODEL_CACHE[cache_key]
            return self._model

    def preload(self) -> bool:
        """Preload the local model into cache; returns True on success, False on failure."""
        try:
            self._get_model()
            return True
        except Exception as exc:
            logger.error("Failed to preload local embedding model '%s': %s", self._model_name, exc)
            return False

    def _encode_with_inference_mode(
        self,
        model: Any,
        texts: list[str],
        batch_size: int,
    ) -> Any:
        """Run model.encode inside torch.inference_mode() when PyTorch is loaded."""
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                ctx = torch_mod.inference_mode()
            except Exception:
                ctx = nullcontext()
        else:
            ctx = nullcontext()

        with ctx:
            return model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Generate normalized 384-d embeddings locally using length-sorted batching.

        Sorts non-empty texts by length before batching to minimize transformer padding,
        then restores the exact original input order. Falls back to smaller batch size
        and 1 CPU thread automatically if memory pressure occurs.
        """
        if not texts:
            return []

        model = self._get_model()
        effective_batch_size = max(1, batch_size or self.batch_size)
        all_embeddings: list[list[float]] = [[] for _ in texts]

        non_empty_pairs = [
            (orig_idx, text)
            for orig_idx, text in enumerate(texts)
            if text and text.strip()
        ]

        if not non_empty_pairs:
            return all_embeddings

        # Sort by text length to minimize padding waste within batches
        sorted_pairs = (
            sorted(non_empty_pairs, key=lambda pair: len(pair[1]))
            if len(non_empty_pairs) > 1
            else non_empty_pairs
        )
        sorted_texts = [text for _, text in sorted_pairs]

        try:
            vectors = self._encode_with_inference_mode(model, sorted_texts, effective_batch_size)
        except Exception as exc:
            if _is_memory_pressure_error(exc) and (effective_batch_size > 8 or self._num_threads > 1):
                logger.warning(
                    "Memory pressure during local embedding (batch_size=%d, threads=%d). "
                    "Falling back to batch_size=8, threads=1 and retrying.",
                    effective_batch_size,
                    self._num_threads,
                )
                gc.collect()
                self.batch_size = min(effective_batch_size, 8)
                self._num_threads = 1
                self._configure_torch_threads(1)
                vectors = self._encode_with_inference_mode(model, sorted_texts, self.batch_size)
            else:
                raise

        # Restore exact original input order
        for (orig_idx, _), vec in zip(sorted_pairs, vectors):
            all_embeddings[orig_idx] = vec.tolist() if hasattr(vec, "tolist") else list(vec)

        if len(sorted_texts) >= 64:
            gc.collect()

        return all_embeddings


_local_embedding_service: LocalEmbeddingService | None = None


def get_local_embedding_service() -> LocalEmbeddingService:
    """Return the global LocalEmbeddingService singleton."""
    global _local_embedding_service
    if _local_embedding_service is None:
        _local_embedding_service = LocalEmbeddingService()
    return _local_embedding_service


def preload_embedding_model() -> bool:
    """Preload the active local embedding model safely at startup."""
    return get_local_embedding_service().preload()


def get_cached_embedding_provider() -> BaseEmbeddingProvider | None:
    """Return the local embedding service ONLY if the model is already cached in memory.

    Prevents non-chat endpoints (e.g., impact analysis, code review) from blocking on a cold
    HuggingFace download or failing in offline test suites when preload has not run.
    """
    svc = get_local_embedding_service()
    if svc._model is not None:
        return svc
    cache_key = f"{svc.model}:{svc._device}"
    if cache_key in _LOCAL_MODEL_CACHE:
        svc._model = _LOCAL_MODEL_CACHE[cache_key]
        return svc
    return None


def get_embedding_provider(provider: str | None = None) -> BaseEmbeddingProvider:
    """Return the active local embedding provider."""
    selected = (provider or settings.embedding_provider).strip().lower()
    if selected == "local":
        return get_local_embedding_service()
    raise ValueError(
        f"Unsupported embedding provider: '{selected}'. Only 'local' is supported."
    )
