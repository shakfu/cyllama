"""Embedder class for generating text embeddings using llama.cpp."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from enum import IntEnum
from typing import Any, Iterator, NamedTuple

from .types import EmbedderProtocol
from ..utils.platform import resolve_n_threads

from ..llama.llama_cpp import (
    LLAMA_LOAD_MODE_MMAP,
    LlamaBatch,
    LlamaContext,
    LlamaContextParams,
    LlamaModel,
    LlamaModelParams,
    disable_logging,
    ggml_backend_load_all,
)
from .types import EmbeddingResult


class CacheInfo(NamedTuple):
    """Cache statistics for Embedder."""

    hits: int
    misses: int
    maxsize: int
    currsize: int
    memory_bytes: int = 0


# Estimated overhead per cache entry: 8 bytes per float + ~56 bytes tuple overhead
# + ~50 bytes key string overhead.  Only the float payload is significant at typical
# embedding dimensions (384-4096), so we track ``len(value) * 8`` as the entry size.
_BYTES_PER_FLOAT = 8


# Texts embed_batch packs into one decode (sequences per batch).
BATCH_SEQS = 16


class _LRUCache:
    """Memory-aware LRU cache for embeddings.

    Evicts entries when *either* the entry count exceeds ``maxsize`` *or* the
    estimated memory footprint exceeds ``max_memory_bytes`` (if set).

    Uses OrderedDict to maintain insertion order and evict oldest entries.
    Not thread-safe: it has no lock, and Embedder touches it only under its busy guard.
    """

    def __init__(self, maxsize: int, max_memory_bytes: int = 0):
        self.maxsize = maxsize
        self.max_memory_bytes = max_memory_bytes
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._memory_bytes = 0

    @staticmethod
    def _entry_bytes(value: tuple[float, ...]) -> int:
        return len(value) * _BYTES_PER_FLOAT

    def get(self, key: str) -> tuple[float, ...] | None:
        """Get item from cache, moving it to end (most recently used)."""
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self._misses += 1
        return None

    def _evict_one(self) -> None:
        """Evict the least-recently-used entry."""
        _, old_val = self._cache.popitem(last=False)
        self._memory_bytes -= self._entry_bytes(old_val)

    def put(self, key: str, value: tuple[float, ...]) -> None:
        """Add item to cache, evicting oldest if at capacity."""
        if key in self._cache:
            self._cache.move_to_end(key)
            return

        entry_size = self._entry_bytes(value)

        # Evict until within count limit
        while len(self._cache) >= self.maxsize:
            self._evict_one()

        # Evict until within memory limit (if configured)
        if self.max_memory_bytes > 0:
            while self._memory_bytes + entry_size > self.max_memory_bytes and self._cache:
                self._evict_one()

        self._cache[key] = value
        self._memory_bytes += entry_size

    def clear(self) -> None:
        """Clear the cache and reset statistics."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
        self._memory_bytes = 0

    def info(self) -> CacheInfo:
        """Return cache statistics."""
        return CacheInfo(
            hits=self._hits,
            misses=self._misses,
            maxsize=self.maxsize,
            currsize=len(self._cache),
            memory_bytes=self._memory_bytes,
        )


class PoolingType(IntEnum):
    """Pooling types for embedding generation."""

    NONE = 0
    MEAN = 1
    CLS = 2
    LAST = 3


class Embedder(EmbedderProtocol):
    """Generate embeddings using llama.cpp embedding models.

    The Embedder class wraps a llama.cpp model to generate vector embeddings
    from text. It supports various pooling strategies and optional L2 normalization.

    Inherits from :class:`EmbedderProtocol` so mypy enforces method-
    signature compatibility (PEP 544 supports subclassing
    ``runtime_checkable`` protocols; the class behaves as a regular
    concrete type).

    Example:
        >>> embedder = Embedder("models/bge-small-en-v1.5-q8_0.gguf")
        >>> embedding = embedder.embed("Hello, world!")
        >>> print(len(embedding))  # e.g., 384 for BGE-small
        384

        >>> # Batch embedding
        >>> texts = ["First text", "Second text", "Third text"]
        >>> embeddings = embedder.embed_batch(texts)
        >>> print(len(embeddings))
        3
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 512,
        n_batch: int = 512,
        n_gpu_layers: int = -1,
        pooling: str | PoolingType = "mean",
        normalize: bool = True,
        verbose: bool = False,
        cache_size: int = 0,
        cache_max_memory_bytes: int = 0,
    ):
        """Initialize embedder with an embedding model.

        Args:
            model_path: Path to GGUF embedding model (BGE, Snowflake, etc.)
            n_ctx: Context size (should match model's training)
            n_batch: Batch size for processing
            n_gpu_layers: GPU layers (-1 = all, 0 = CPU only)
            pooling: Pooling strategy: "mean", "cls", "last", "none", or a PoolingType
            normalize: Whether to L2-normalize output vectors
            verbose: Whether to print model loading info
            cache_size: Max number of embeddings to cache (0 = disabled)
            cache_max_memory_bytes: Max memory for cache in bytes (0 = no memory limit,
                count-based eviction only).  For example, 100_000_000 limits the cache
                to ~100 MB regardless of ``cache_size``.
        """
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self._normalize = normalize
        self._verbose = verbose

        if not verbose:
            disable_logging()

        # Load backends
        ggml_backend_load_all()

        # Parse pooling type
        pooling_map = {
            "none": PoolingType.NONE,
            "mean": PoolingType.MEAN,
            "cls": PoolingType.CLS,
            "last": PoolingType.LAST,
        }
        if isinstance(pooling, PoolingType):
            self._pooling_type = pooling
        elif isinstance(pooling, str) and pooling.lower() in pooling_map:
            self._pooling_type = pooling_map[pooling.lower()]
        else:
            raise ValueError(
                f"Invalid pooling type: {pooling!r}. Must be a PoolingType or one of: {list(pooling_map.keys())}"
            )

        # Load model
        model_params = LlamaModelParams()
        model_params.n_gpu_layers = n_gpu_layers
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP
        self._model = LlamaModel(model_path, model_params)

        # Create context with embedding settings
        # Note: We always use pooling_type=NONE (0) and do pooling manually
        # because llama.cpp's internal pooling doesn't always work correctly
        # with generative models being used for embeddings.
        # TODO(pooling): Re-evaluate periodically -- llama.cpp pooling has improved
        # in recent releases.  If llama_context returns correct pooled embeddings
        # for both dedicated embedding models AND generative models, the
        # manual pooling (LlamaContext._pool_embeddings) can be removed.
        ctx_params = LlamaContextParams()
        ctx_params.n_ctx = n_ctx
        ctx_params.n_batch = n_batch
        # One text decodes as one batch, and non-causal encoders need it in one ubatch.
        ctx_params.n_ubatch = n_batch
        ctx_params.pooling_type = 0  # NONE - we'll pool manually
        # embed_batch packs up to BATCH_SEQS texts into one decode, one sequence
        # each; a unified KV cache lets them share n_ctx instead of n_ctx / seqs.
        ctx_params.n_seq_max = BATCH_SEQS
        ctx_params.kv_unified = True
        ctx_params.n_threads = ctx_params.n_threads_batch = resolve_n_threads()
        self._ctx = LlamaContext(self._model, ctx_params)
        # Enable embedding mode on the context
        self._ctx.set_embeddings_mode(True)

        # Cache embedding dimension and vocab
        self._n_embd = self._model.n_embd_out
        self._vocab = self._model.get_vocab()

        # Initialize embedding cache if requested
        self._cache: _LRUCache | None = None
        if cache_size > 0:
            self._cache = _LRUCache(cache_size, max_memory_bytes=cache_max_memory_bytes)

        # Concurrent-use guard for the underlying llama.cpp context.
        # Mirrors the LLM guard (see src/cyllama/api.py and
        # docs/dev/runtime-guard.md): llama_context is not thread-safe
        # and the embedding code path releases the GIL inside _ctx.decode()
        # just like generation does, so two threads sharing one Embedder
        # can race inside C++ code and corrupt KV cache or embedder
        # state. The lock is acquired non-blockingly around each native-
        # touching public method; legitimate sequential ownership transfer
        # between threads (asyncio.to_thread, ThreadPoolExecutor) keeps
        # working since the guard catches contention, not thread identity.
        self._busy_lock = threading.Lock()
        self._closed = False

    @property
    def dimension(self) -> int:
        """Return embedding dimension (n_embd)."""
        return int(self._n_embd)

    @property
    def pooling(self) -> str:
        """Return current pooling strategy name."""
        pooling_names = {
            PoolingType.NONE: "none",
            PoolingType.MEAN: "mean",
            PoolingType.CLS: "cls",
            PoolingType.LAST: "last",
        }
        return pooling_names[self._pooling_type]

    @property
    def normalize(self) -> bool:
        """Whether L2 normalization is enabled."""
        return self._normalize

    @property
    def cache_enabled(self) -> bool:
        """Whether embedding cache is enabled."""
        return self._cache is not None

    def cache_info(self) -> CacheInfo | None:
        """Return cache statistics, or None if caching is disabled.

        Returns:
            CacheInfo with hits, misses, maxsize, currsize, or None

        Example:
            >>> embedder = Embedder("model.gguf", cache_size=1000)
            >>> embedder.embed("hello")
            >>> embedder.embed("hello")  # Cache hit
            >>> info = embedder.cache_info()
            >>> print(f"Hits: {info.hits}, Misses: {info.misses}")
            Hits: 1, Misses: 1
        """
        if self._cache is None:
            return None
        return self._cache.info()

    def cache_clear(self) -> None:
        """Clear the embedding cache and reset statistics.

        Does nothing if caching is disabled.
        """
        if self._cache is not None:
            self._cache.clear()

    def _try_acquire_busy(self) -> None:
        """Acquire the busy-lock or raise on contention.

        Non-blocking: if another thread is currently inside a guarded
        method, we raise immediately rather than serialize behind it.
        Mirrors the LLM/WhisperContext/SDContext pattern. See
        ``docs/dev/runtime-guard.md`` for the rationale.
        """
        if self._closed:
            raise RuntimeError("Embedder is closed")
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError(
                "Embedder is currently being used by another thread. llama.cpp "
                "contexts are not thread-safe — create one Embedder per thread "
                "instead of sharing a single instance across threads."
            )

    def embed(self, text: str) -> list[float]:
        """Embed a single text string.

        If caching is enabled (cache_size > 0), repeated calls with the same
        text will return cached results without recomputation.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as a list of floats
        """
        self._try_acquire_busy()
        try:
            # Check cache first if enabled. We check inside the busy lock
            # for the same reason LLM does: a cache hit during another
            # thread's in-flight call should still raise rather than
            # silently smuggling a result through. The user's contract
            # is "one in-flight call per Embedder instance" regardless of
            # whether that call hits cache or native code.
            if self._cache is not None:
                cached = self._cache.get(text)
                if cached is not None:
                    return list(cached)

            # Compute embedding
            result = self._embed_single(text)

            # Store in cache if enabled
            if self._cache is not None:
                self._cache.put(text, tuple(result.embedding))

            return result.embedding
        finally:
            self._busy_lock.release()

    def embed_with_info(self, text: str) -> EmbeddingResult:
        """Embed a single text string and return detailed result.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult with embedding, text, and token count
        """
        self._try_acquire_busy()
        try:
            return self._embed_single(text)
        finally:
            self._busy_lock.release()

    def embed_tokens(self, tokens: list[int]) -> EmbeddingResult:
        """Embed token ids as given, with no BOS/EOS added (llama-server semantics).

        Args:
            tokens: Token ids, non-empty

        Returns:
            EmbeddingResult with ``text`` empty

        Raises:
            ValueError: If ``tokens`` is empty or an id is outside the vocabulary
        """
        n_vocab = self._vocab.n_vocab
        if not tokens:
            raise ValueError("tokens must not be empty")
        if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < n_vocab for t in tokens):
            raise ValueError(f"token ids must be integers in [0, {n_vocab})")
        self._try_acquire_busy()
        try:
            return self._embed_token_list(list(tokens), "")
        finally:
            self._busy_lock.release()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts, several per decode.

        Texts are packed into one batch, one sequence each, up to BATCH_SEQS
        texts and min(n_ctx, n_batch) tokens; each text was its own decode.
        Cached texts are not recomputed.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors, in the order of ``texts``
        """
        self._try_acquire_busy()
        try:
            out: list[list[float] | None] = [None] * len(texts)
            todo: list[int] = []
            for i, text in enumerate(texts):
                cached = self._cache.get(text) if self._cache is not None else None
                if cached is not None:
                    out[i] = list(cached)
                else:
                    todo.append(i)
            results = self._embed_many([texts[i] for i in todo])
            for i, result in zip(todo, results):
                out[i] = result.embedding
                if self._cache is not None:
                    self._cache.put(texts[i], tuple(result.embedding))
            return [e for e in out if e is not None]
        finally:
            self._busy_lock.release()

    def embed_documents(
        self,
        documents: list[str],
        show_progress: bool = False,
    ) -> list[list[float]]:
        """Embed documents with optional progress tracking.

        Args:
            documents: List of document texts
            show_progress: Whether to show progress (prints to stdout)

        Returns:
            List of embedding vectors
        """
        # Batched through embed_batch, in slices so progress can be reported.
        embeddings: list[list[float]] = []
        total = len(documents)
        for start in range(0, total, 64):
            embeddings.extend(self.embed_batch(documents[start : start + 64]))
            if show_progress:
                print(f"Embedded {len(embeddings)}/{total} documents")
        return embeddings

    def embed_iter(self, texts: list[str]) -> Iterator[list[float]]:
        """Embed texts and yield embeddings one at a time.

        Useful for processing large collections without storing all
        embeddings in memory at once.

        Args:
            texts: List of texts to embed

        Yields:
            Embedding vectors one at a time
        """
        # No busy-lock acquire here — delegates to embed() per text.
        for text in texts:
            yield self.embed(text)

    def _embed_many(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed ``texts``, packing several into each decode."""
        limit = min(self.n_ctx, self.n_batch)
        token_lists = [self._vocab.tokenize(t, add_special=True, parse_special=False)[:limit] for t in texts]
        mode = {PoolingType.CLS: 1, PoolingType.LAST: 2}.get(self._pooling_type, 0)
        results: list[EmbeddingResult] = []
        i = 0
        while i < len(texts):
            # Greedy pack: as many whole texts as fit in one decode.
            group = [i]
            total = len(token_lists[i])
            while (
                i + len(group) < len(texts)
                and len(group) < BATCH_SEQS
                and total + len(token_lists[i + len(group)]) <= limit
            ):
                total += len(token_lists[i + len(group)])
                group.append(i + len(group))

            self._ctx.kv_cache_clear()
            if total:
                batch = LlamaBatch(n_tokens=total, embd=0, n_seq_max=1)
                for seq, j in enumerate(group):
                    for pos, token in enumerate(token_lists[j]):
                        batch.add(token, pos, [seq], True)
                self._ctx.decode(batch)

            row = 0
            for j in group:
                n = len(token_lists[j])
                embedding = self._ctx._pool_embeddings(n, mode, row) if n else [0.0] * self._n_embd
                row += n
                if self._normalize:
                    embedding = self._l2_normalize(embedding)
                results.append(EmbeddingResult(embedding=embedding, text=texts[j], token_count=n))
            i += len(group)
        return results

    def _embed_single(self, text: str) -> EmbeddingResult:
        """Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult with embedding vector
        """
        tokens = self._vocab.tokenize(text, add_special=True, parse_special=False)
        return self._embed_token_list(tokens, text)

    def _embed_token_list(self, tokens: list[int], text: str) -> EmbeddingResult:
        """Embed ``tokens`` as given, truncated to one decode."""
        n_tokens = len(tokens)

        # Truncate to what one decode accepts.
        limit = min(self.n_ctx, self.n_batch)
        if n_tokens > limit:
            tokens = tokens[:limit]
            n_tokens = limit

        # Clear context for new embedding
        self._ctx.kv_cache_clear()

        # Create batch - mark all tokens for output to enable pooling
        batch = LlamaBatch(n_tokens=n_tokens, embd=0, n_seq_max=1)
        for i, token in enumerate(tokens):
            # For embedding models, we need to mark all tokens for output
            # so that pooling can be computed correctly
            batch.add(token, i, [0], True)

        # Decode batch to compute embeddings
        self._ctx.decode(batch)

        # Every token is an output row; pool them in C. CLS takes the first
        # row, LAST the last; MEAN and NONE average all rows.
        mode = {PoolingType.CLS: 1, PoolingType.LAST: 2}.get(self._pooling_type, 0)
        embedding = self._ctx._pool_embeddings(n_tokens, mode)

        # Normalize if requested
        if self._normalize:
            embedding = self._l2_normalize(embedding)

        return EmbeddingResult(
            embedding=embedding,
            text=text,
            token_count=n_tokens,
        )

    def _l2_normalize(self, embedding: list[float]) -> list[float]:
        """L2 normalize an embedding vector.

        Args:
            embedding: Input vector

        Returns:
            Normalized vector with unit L2 norm
        """
        norm = math.sqrt(sum(x * x for x in embedding))
        if norm > 0:
            return [x / norm for x in embedding]
        return embedding

    def close(self) -> None:
        """Release the native context and model. Idempotent.

        Leaving these to their destructors keeps GPU memory alive until a
        nondeterministic collection runs, which strands a working set per
        RAG lifecycle. The context is closed first because it borrows the
        model.
        """
        if self._closed:
            return
        self._closed = True
        if self._cache is not None:
            self._cache.clear()
        self._ctx.close()
        self._model.close()

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        parts = [
            f"Embedder(model_path={self.model_path!r}",
            f"dimension={self.dimension}",
            f"pooling={self.pooling!r}",
            f"normalize={self.normalize}",
        ]
        if self._cache is not None:
            info = self._cache.info()
            parts.append(f"cache_size={info.maxsize}")
        return ", ".join(parts) + ")"
