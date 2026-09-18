"""
Embedding Cache for Triple-Hybrid-RAG

Provides caching of embeddings to avoid re-embedding identical content.
Supports multiple backends:
- In-memory LRU cache (default, no dependencies)
- Redis (optional, for distributed caching)

Cache keys are SHA256 hashes of the text content (first 16 chars).
"""

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast
from urllib.parse import quote

from triple_hybrid_rag.core.embedding_validation import validate_embedding_batch

logger = logging.getLogger(__name__)


@dataclass
class CacheStats:
    """Statistics for embedding cache operations."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def reset(self) -> None:
        """Reset all statistics."""
        self.hits = 0
        self.misses = 0
        self.evictions = 0


class EmbeddingCacheBackend(ABC):
    """Abstract base class for embedding cache backends."""

    stats: CacheStats

    @abstractmethod
    async def get(self, key: str) -> list[float] | None:
        """Get embedding from cache by key."""
        pass

    @abstractmethod
    async def set(self, key: str, embedding: list[float], ttl_seconds: int | None = None) -> None:
        """Store embedding in cache."""
        pass

    @abstractmethod
    async def get_many(self, keys: list[str]) -> dict[str, list[float] | None]:
        """Get multiple embeddings from cache."""
        pass

    @abstractmethod
    async def set_many(self, items: dict[str, list[float]], ttl_seconds: int | None = None) -> None:
        """Store multiple embeddings in cache."""
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete embedding from cache."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all cached embeddings."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close cache connection."""
        pass


class InMemoryEmbeddingCache(EmbeddingCacheBackend):
    """
    In-memory LRU cache for embeddings.

    Best for single-process applications or development.
    Uses a simple dict with LRU eviction.
    """

    def __init__(self, max_size: int = 100_000, default_ttl: int | None = None):
        """
        Initialize in-memory cache.

        Args:
            max_size: Maximum number of embeddings to cache
            default_ttl: Default TTL in seconds (None = no expiry)
        """
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: dict[str, list[float]] = {}
        self._expires_at: dict[str, float] = {}
        self._access_order: list[str] = []  # For LRU tracking
        self.stats = CacheStats()

    async def get(self, key: str) -> list[float] | None:
        """Get embedding from cache."""
        expires_at = self._expires_at.get(key)
        if expires_at is not None and time.monotonic() >= expires_at:
            await self.delete(key)
        if key in self._cache:
            # Move to end for LRU
            self._access_order.remove(key)
            self._access_order.append(key)
            self.stats.hits += 1
            return list(self._cache[key])

        self.stats.misses += 1
        return None

    async def set(self, key: str, embedding: list[float], ttl_seconds: int | None = None) -> None:
        """Store embedding in cache."""
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        await self.delete(key)
        if ttl is not None and ttl <= 0:
            return
        # Evict if at capacity
        while len(self._cache) >= self.max_size:
            oldest_key = self._access_order.pop(0)
            del self._cache[oldest_key]
            self._expires_at.pop(oldest_key, None)
            self.stats.evictions += 1

        self._cache[key] = list(embedding)
        if ttl is not None:
            self._expires_at[key] = time.monotonic() + ttl
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)

    async def get_many(self, keys: list[str]) -> dict[str, list[float] | None]:
        """Get multiple embeddings from cache."""
        result = {}
        for key in keys:
            result[key] = await self.get(key)
        return result

    async def set_many(self, items: dict[str, list[float]], ttl_seconds: int | None = None) -> None:
        """Store multiple embeddings in cache."""
        for key, embedding in items.items():
            await self.set(key, embedding, ttl_seconds)

    async def delete(self, key: str) -> bool:
        """Delete embedding from cache."""
        if key in self._cache:
            del self._cache[key]
            self._expires_at.pop(key, None)
            self._access_order.remove(key)
            return True
        return False

    async def clear(self) -> None:
        """Clear all cached embeddings."""
        self._cache.clear()
        self._expires_at.clear()
        self._access_order.clear()
        self.stats.reset()

    async def close(self) -> None:
        """Close cache (no-op for in-memory)."""
        pass

    def __len__(self) -> int:
        """Return number of cached embeddings."""
        return len(self._cache)


class RedisEmbeddingCache(EmbeddingCacheBackend):
    """
    Redis-backed embedding cache.

    Best for distributed applications or when embeddings should
    persist across restarts.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        key_prefix: str = "emb:",
        default_ttl: int = 86400 * 7,  # 7 days
    ):
        """
        Initialize Redis cache.

        Args:
            redis_url: Redis connection URL
            key_prefix: Prefix for all cache keys
            default_ttl: Default TTL in seconds
        """
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.default_ttl = default_ttl
        self._redis = None
        self.stats = CacheStats()

    async def _get_redis(self):
        """Lazy initialize Redis connection."""
        if self._redis is None:
            try:
                import redis.asyncio as redis

                self._redis = await redis.from_url(self.redis_url)
            except ImportError:
                raise RuntimeError(
                    "redis package required for Redis cache: pip install redis"
                ) from None
        return self._redis

    def _make_key(self, key: str) -> str:
        """Create full Redis key with prefix."""
        return f"{self.key_prefix}{key}"

    async def get(self, key: str) -> list[float] | None:
        """Get embedding from Redis."""
        redis = await self._get_redis()
        full_key = self._make_key(key)

        data = await redis.get(full_key)
        if data:
            self.stats.hits += 1
            return cast(list[float], json.loads(data))

        self.stats.misses += 1
        return None

    async def set(self, key: str, embedding: list[float], ttl_seconds: int | None = None) -> None:
        """Store embedding in Redis."""
        redis = await self._get_redis()
        full_key = self._make_key(key)
        ttl = ttl_seconds or self.default_ttl

        await redis.setex(full_key, ttl, json.dumps(embedding))

    async def get_many(self, keys: list[str]) -> dict[str, list[float] | None]:
        """Get multiple embeddings from Redis using pipeline."""
        redis = await self._get_redis()
        full_keys = [self._make_key(k) for k in keys]

        # Use MGET for efficiency
        values = await redis.mget(full_keys)

        result = {}
        for key, value in zip(keys, values, strict=False):
            if value:
                result[key] = json.loads(value)
                self.stats.hits += 1
            else:
                result[key] = None
                self.stats.misses += 1

        return result

    async def set_many(self, items: dict[str, list[float]], ttl_seconds: int | None = None) -> None:
        """Store multiple embeddings in Redis using pipeline."""
        redis = await self._get_redis()
        ttl = ttl_seconds or self.default_ttl

        pipe = redis.pipeline()
        for key, embedding in items.items():
            full_key = self._make_key(key)
            pipe.setex(full_key, ttl, json.dumps(embedding))

        await pipe.execute()

    async def delete(self, key: str) -> bool:
        """Delete embedding from Redis."""
        redis = await self._get_redis()
        full_key = self._make_key(key)
        result = await redis.delete(full_key)
        return int(result) > 0

    async def clear(self) -> None:
        """Clear all cached embeddings with prefix."""
        redis = await self._get_redis()

        # Find all keys with prefix
        cursor = 0
        while True:
            cursor, keys = await redis.scan(cursor, match=f"{self.key_prefix}*", count=1000)
            if keys:
                await redis.delete(*keys)
            if cursor == 0:
                break

        self.stats.reset()

    async def close(self) -> None:
        """Close Redis connection."""
        if self._redis:
            await self._redis.close()
            self._redis = None


def compute_text_hash(text: str) -> str:
    """
    Compute cache key from text content.

    Uses SHA256 hash truncated to 16 characters for compactness
    while maintaining very low collision probability.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class EmbeddingCache:
    """
    High-level embedding cache with automatic key generation.

    Usage:
        cache = EmbeddingCache()

        # Check for cached embeddings
        texts = ["hello world", "foo bar"]
        cached, missing_indices = await cache.get_cached_embeddings(texts)

        # Embed only missing texts
        missing_texts = [texts[i] for i in missing_indices]
        new_embeddings = await embedder.embed_texts(missing_texts)

        # Store new embeddings
        await cache.store_embeddings(missing_texts, new_embeddings)

        # Merge results
        all_embeddings = cache.merge_embeddings(cached, missing_indices, new_embeddings)
    """

    def __init__(
        self,
        backend: EmbeddingCacheBackend | None = None,
        enabled: bool = True,
        l2_backend: EmbeddingCacheBackend | None = None,
        namespace: str = "embedding",
        tenant: str = "default",
        l2_ttl_seconds: int = 86400 * 7,
    ):
        """
        Initialize embedding cache.

        Args:
            backend: Cache backend (defaults to in-memory)
            enabled: Whether caching is enabled
            l2_backend: Optional injected persistent backend
            namespace: L2 cache namespace
            tenant: L2 tenant scope
            l2_ttl_seconds: Default L2 TTL in seconds
        """
        self.backend = backend if backend is not None else InMemoryEmbeddingCache()
        self.enabled = enabled
        self.l2_backend = l2_backend
        self.namespace = namespace
        self.tenant = tenant
        self.l2_ttl_seconds = l2_ttl_seconds
        self._l2_available = True

    async def get_cached_embeddings(
        self,
        texts: list[str],
    ) -> tuple[dict[int, list[float]], list[int]]:
        """
        Get cached embeddings for texts.

        Args:
            texts: List of texts to look up

        Returns:
            Tuple of:
            - Dict mapping index -> embedding for cached texts
            - List of indices for texts that need embedding
        """
        if not self.enabled or not texts:
            return {}, list(range(len(texts)))

        # Compute keys
        keys = [self._l2_key(compute_text_hash(text)) for text in texts]

        # Batch lookup L1 first
        cached_values = await self.backend.get_many(keys)

        # Separate hits and misses
        cached: dict[int, list[float]] = {}
        missing_indices: list[int] = []

        for i, (key, _text) in enumerate(zip(keys, texts, strict=True)):
            embedding = cached_values.get(key)
            if embedding is not None:
                cached[i] = embedding
            else:
                missing_indices.append(i)

        if self.l2_backend is not None and self._l2_available and missing_indices:
            l2_keys = [keys[i] for i in missing_indices]
            try:
                l2_values = await self.l2_backend.get_many(l2_keys)
            except Exception as exc:
                self._disable_l2(exc)
                return cached, missing_indices

            promoted: dict[str, list[float]] = {}
            still_missing: list[int] = []
            for index, l2_key in zip(missing_indices, l2_keys, strict=True):
                embedding = l2_values.get(l2_key)
                if embedding is None:
                    still_missing.append(index)
                    continue
                cached[index] = embedding
                promoted[keys[index]] = embedding

            if promoted:
                await self.backend.set_many(promoted)
            missing_indices = still_missing

        return cached, missing_indices

    async def store_embeddings(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        ttl_seconds: int | None = None,
    ) -> None:
        """
        Store embeddings in cache.

        Args:
            texts: List of texts
            embeddings: Corresponding embeddings
            ttl_seconds: Optional TTL override
        """
        if not self.enabled or not texts:
            return

        validate_embedding_batch(embeddings, len(texts))

        items = {}
        for text, embedding in zip(texts, embeddings, strict=True):
            key = self._l2_key(compute_text_hash(text))
            items[key] = embedding

        await self.backend.set_many(items, ttl_seconds)
        if self.l2_backend is not None and self._l2_available:
            l2_items = items
            try:
                await self.l2_backend.set_many(
                    l2_items,
                    ttl_seconds if ttl_seconds is not None else self.l2_ttl_seconds,
                )
            except Exception as exc:
                self._disable_l2(exc)

    @staticmethod
    def merge_embeddings(
        cached: dict[int, list[float]],
        missing_indices: list[int],
        new_embeddings: list[list[float]],
        total_count: int,
    ) -> list[list[float]]:
        """
        Merge cached and newly computed embeddings in original order.

        Args:
            cached: Dict of index -> embedding for cached texts
            missing_indices: Indices of texts that were embedded
            new_embeddings: Newly computed embeddings
            total_count: Total number of texts

        Returns:
            List of all embeddings in original order
        """
        validate_embedding_batch(new_embeddings, len(missing_indices))
        all_indices = [*cached, *missing_indices]
        if (
            total_count < 0
            or len(all_indices) != total_count
            or set(all_indices) != set(range(total_count))
        ):
            raise ValueError("Cached and new embeddings must cover every index exactly once")
        result: list[list[float]] = [[] for _ in range(total_count)]

        # Fill in cached embeddings
        for idx, embedding in cached.items():
            result[idx] = embedding

        # Fill in new embeddings
        for idx, embedding in zip(missing_indices, new_embeddings, strict=True):
            result[idx] = embedding

        validate_embedding_batch(result, total_count)
        return result

    @property
    def stats(self) -> CacheStats:
        """Get cache statistics."""
        return cast(CacheStats, self.backend.stats)

    def _l2_key(self, key: str) -> str:
        """Build a tenant-scoped L2 key from an existing text hash."""
        return f"{quote(self.namespace, safe='')}:{quote(self.tenant, safe='')}:{key}"

    def scoped(self, *, namespace: str, tenant: str) -> "EmbeddingCache":
        """Share storage while keeping each caller's immutable model/tenant scope."""
        return EmbeddingCache(
            backend=self.backend,
            enabled=self.enabled,
            l2_backend=self.l2_backend,
            namespace=f"{self.namespace}:{namespace}",
            tenant=tenant,
            l2_ttl_seconds=self.l2_ttl_seconds,
        )

    def _disable_l2(self, exc: Exception) -> None:
        """Disable optional L2 after an error while preserving L1 behavior."""
        self._l2_available = False
        logger.warning("Embedding L2 cache unavailable; falling back to L1: %s", exc)

    async def clear(self) -> None:
        """Clear all cached embeddings."""
        await self.backend.clear()

    async def close(self) -> None:
        """Close cache connections."""
        await self.backend.close()
        if self.l2_backend is not None:
            await self.l2_backend.close()
