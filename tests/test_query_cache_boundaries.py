"""Semantic hits must preserve cache scope, expiry and capacity contracts."""

import pytest

from triple_hybrid_rag.retrieval.caching import CacheConfig, CacheStrategy, QueryCache


def semantic_cache(*, max_entries: int = 1000) -> QueryCache:
    return QueryCache(
        CacheConfig(strategy=CacheStrategy.SEMANTIC, max_entries=max_entries),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
    )


def test_semantic_hit_uses_matched_entry_and_updates_lru() -> None:
    cache = semantic_cache(max_entries=2)
    cache.set("first", ["first result"])
    cache.set("second", ["second result"])
    assert cache.get("equivalent paraphrase") == ["first result"]
    cache.set("third", ["third result"])
    assert cache.invalidate(query="first", namespace="default") == 1
    assert cache.invalidate(query="second", namespace="default") == 0


def test_semantic_lookup_and_invalidation_require_exact_namespace() -> None:
    cache = semantic_cache()
    cache.set("private", ["private result"], namespace="tenant:child")
    assert cache.get("paraphrase", namespace="tenant") is None
    assert cache.invalidate(namespace="tenant") == 0
    assert cache.get("private", namespace="tenant:child") == ["private result"]


def test_expired_semantic_entry_does_not_hide_fresh_match(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr("triple_hybrid_rag.retrieval.caching.time.time", lambda: clock[0])
    cache = semantic_cache()
    cache.set("old", ["old result"], ttl_seconds=1)
    clock[0] += 2
    cache.set("new", ["new result"])
    assert cache.get("paraphrase") == ["new result"]
    assert cache.get_stats().total_entries == 1


def test_replacing_existing_key_does_not_evict_unrelated_entry() -> None:
    cache = QueryCache(CacheConfig(max_entries=2))
    cache.set("first", ["first result"])
    cache.set("second", ["second result"])
    cache.set("second", ["updated result"])
    assert cache.get("first") == ["first result"]
    assert cache.get("second") == ["updated result"]
    assert cache.get_stats().evictions == 0


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_capacity_fails_without_entering_eviction_loop(limit: int) -> None:
    with pytest.raises(ValueError, match="max_entries"):
        QueryCache(CacheConfig(max_entries=limit))


def test_oversized_entry_is_not_stored_or_allowed_to_evict_other_entries() -> None:
    cache = QueryCache(CacheConfig(max_memory_mb=1))
    cache.set("small", "small result")
    cache.set("large", "x" * (2 * 1024 * 1024))
    assert cache.get("large") is None
    assert cache.get("small") == "small result"
    assert cache.get_stats().memory_used_bytes <= 1024 * 1024


def test_zero_ttl_does_not_restore_default_lifetime() -> None:
    cache = QueryCache()
    cache.set("query", ["old result"])
    cache.set("query", ["new result"], ttl_seconds=0)
    assert cache.get("query") is None
