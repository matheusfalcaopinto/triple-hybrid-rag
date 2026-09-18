import importlib.util
import json
from pathlib import Path
from typing import Any

from triple_hybrid_rag.config import RAGConfig

ROOT = Path(__file__).resolve().parents[1]


def _load_module(module_name: str, relative_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


embedding_cache_module = _load_module(
    "l2_embedding_cache_module",
    "src/triple_hybrid_rag/core/embedding_cache.py",
)
retrieval_cache_module = _load_module(
    "l2_retrieval_cache_module",
    "src/triple_hybrid_rag/retrieval/caching.py",
)

CacheConfig = retrieval_cache_module.CacheConfig
MultiLevelCache = retrieval_cache_module.MultiLevelCache
QueryCache = retrieval_cache_module.QueryCache
CacheStats = embedding_cache_module.CacheStats
EmbeddingCache = embedding_cache_module.EmbeddingCache
InMemoryEmbeddingCache = embedding_cache_module.InMemoryEmbeddingCache
compute_text_hash = embedding_cache_module.compute_text_hash


class SyncRedisFake:
    def __init__(self, *, fail_get: bool = False, fail_set: bool = False) -> None:
        self.items: dict[str, tuple[Any, int | None]] = {}
        self.calls: list[tuple[str, str, int | None]] = []
        self.fail_get = fail_get
        self.fail_set = fail_set

    def get(self, key: str) -> Any | None:
        self.calls.append(("get", key, None))
        if self.fail_get:
            raise RuntimeError("redis get unavailable")
        item = self.items.get(key)
        return None if item is None else item[0]

    def set(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        self.calls.append(("set", key, ttl_seconds))
        if self.fail_set:
            raise RuntimeError("redis set unavailable")
        self.items[key] = (value, ttl_seconds)


class AsyncEmbeddingRedisFake:
    def __init__(self, *, fail_get_many: bool = False, fail_set_many: bool = False) -> None:
        self.items: dict[str, list[float]] = {}
        self.ttls: dict[str, int | None] = {}
        self.calls: list[tuple[str, tuple[str, ...], int | None]] = []
        self.fail_get_many = fail_get_many
        self.fail_set_many = fail_set_many
        self.stats = CacheStats()

    async def get(self, key: str) -> list[float] | None:
        values = await self.get_many([key])
        return values[key]

    async def set(self, key: str, embedding: list[float], ttl_seconds: int | None = None) -> None:
        await self.set_many({key: embedding}, ttl_seconds)

    async def get_many(self, keys: list[str]) -> dict[str, list[float] | None]:
        self.calls.append(("get_many", tuple(keys), None))
        if self.fail_get_many:
            raise RuntimeError("redis get_many unavailable")
        return {key: self.items.get(key) for key in keys}

    async def set_many(self, items: dict[str, list[float]], ttl_seconds: int | None = None) -> None:
        self.calls.append(("set_many", tuple(items), ttl_seconds))
        if self.fail_set_many:
            raise RuntimeError("redis set_many unavailable")
        for key, embedding in items.items():
            self.items[key] = list(embedding)
            self.ttls[key] = ttl_seconds

    async def delete(self, key: str) -> bool:
        return self.items.pop(key, None) is not None

    async def clear(self) -> None:
        self.items.clear()
        self.ttls.clear()

    async def close(self) -> None:
        return None


def test_retrieval_l2_hit_promotes_to_l1_and_tracks_l1_miss() -> None:
    redis = SyncRedisFake()
    cache = MultiLevelCache(l1_cache=QueryCache(), l2_backend=redis, l2_ttl_seconds=45)
    key = cache._l2_key("Refund policy", "retrieval", "tenant-a")
    redis.items[key] = (json.dumps({"results": ["from-l2"]}), 45)

    result = cache.get(" refund policy ", namespace="retrieval", tenant="tenant-a")

    assert result == ["from-l2"]
    assert cache.get("refund policy", namespace="retrieval", tenant="tenant-a") == ["from-l2"]
    assert redis.calls == [("get", key, None)]
    assert cache.l1.get_stats().misses == 1


def test_retrieval_l2_uses_tenant_scoped_key_and_ttl() -> None:
    redis = SyncRedisFake()
    cache = MultiLevelCache(
        l1_cache=QueryCache(config=CacheConfig(default_ttl_seconds=20)),
        l2_backend=redis,
        l2_ttl_seconds=90,
    )

    cache.set("same query", ["tenant-a"], namespace="retrieval", tenant="tenant-a")
    cache.set("same query", ["tenant-b"], namespace="retrieval", tenant="tenant-b")

    key_a = cache._l2_key("same query", "retrieval", "tenant-a")
    key_b = cache._l2_key("same query", "retrieval", "tenant-b")
    assert key_a != key_b
    assert key_a.startswith("retrieval:tenant-a:")
    assert key_b.startswith("retrieval:tenant-b:")
    assert redis.items[key_a][1] == 90
    assert redis.items[key_b][1] == 90


def test_retrieval_l2_disabled_or_fallback_preserves_l1_behavior() -> None:
    failing_redis = SyncRedisFake(fail_get=True)
    cache = MultiLevelCache(l2_backend=failing_redis, l2_circuit_breaker_seconds=60)

    assert cache.get("missing", namespace="retrieval", tenant="tenant-a") is None
    cache.set("query", ["l1 survives"], namespace="retrieval", tenant="tenant-a")

    assert cache.get("query", namespace="retrieval", tenant="tenant-a") == ["l1 survives"]
    assert [call[0] for call in failing_redis.calls] == ["get"]


def test_retrieval_cache_scope_components_cannot_collide_at_delimiters() -> None:
    redis = SyncRedisFake()
    cache = MultiLevelCache(l2_backend=redis)
    cache.set("query", ["private"], namespace="corpus:tenant", tenant="alpha")
    assert cache.get("query", namespace="corpus", tenant="tenant:alpha") is None
    cache.l1.invalidate()
    assert cache.get("query", namespace="corpus", tenant="tenant:alpha") is None
    assert cache.get("query", namespace="corpus:tenant", tenant="alpha") == ["private"]


async def test_embedding_l2_hit_promotes_to_l1_with_tenant_key() -> None:
    l1 = InMemoryEmbeddingCache()
    redis = AsyncEmbeddingRedisFake()
    text_hash = compute_text_hash("hello")
    l2_key = f"embedding:tenant-a:{text_hash}"
    redis.items[l2_key] = [0.1, 0.2]
    cache = EmbeddingCache(backend=l1, l2_backend=redis, namespace="embedding", tenant="tenant-a")

    cached, missing = await cache.get_cached_embeddings(["hello"])

    assert cached == {0: [0.1, 0.2]}
    assert missing == []
    assert await l1.get(text_hash) is None
    assert await l1.get(l2_key) == [0.1, 0.2]


async def test_embedding_l2_set_uses_distinct_ttl_from_retrieval() -> None:
    redis = AsyncEmbeddingRedisFake()
    cache = EmbeddingCache(
        backend=InMemoryEmbeddingCache(),
        l2_backend=redis,
        namespace="embedding",
        tenant="tenant-a",
        l2_ttl_seconds=604800,
    )

    await cache.store_embeddings(["hello"], [[0.3]], ttl_seconds=None)

    l2_key = f"embedding:tenant-a:{compute_text_hash('hello')}"
    assert redis.items[l2_key] == [0.3]
    assert redis.ttls[l2_key] == 604800


async def test_embedding_l2_disabled_or_fallback_never_bubbles_errors() -> None:
    redis = AsyncEmbeddingRedisFake(fail_get_many=True, fail_set_many=True)
    cache = EmbeddingCache(
        backend=InMemoryEmbeddingCache(),
        l2_backend=redis,
        namespace="embedding",
        tenant="tenant-a",
    )

    cached, missing = await cache.get_cached_embeddings(["hello"])
    await cache.store_embeddings(["hello"], [[0.4]])

    assert cached == {}
    assert missing == [0]
    assert [call[0] for call in redis.calls] == ["get_many"]


def test_config_disables_redis_l2_cache_by_default_and_accepts_env_alias(monkeypatch) -> None:
    config = RAGConfig(_env_file=None)
    assert config.rag_redis_cache_enabled is False
    assert config.rag_redis_url == "redis://localhost:6379"

    monkeypatch.setenv("RAG_REDIS_CACHE_ENABLED", "true")
    monkeypatch.setenv("RAG_REDIS_URL", "redis://cache.example:6379/2")
    config = RAGConfig(_env_file=None)

    assert config.rag_redis_cache_enabled is True
    assert config.rag_redis_url == "redis://cache.example:6379/2"
