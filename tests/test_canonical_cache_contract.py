"""Cache compatibility must retain tenant and evaluation boundaries."""

from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import SubjectContext
from triple_hybrid_rag.retrieval.service import (
    RetrievalServiceRequest,
    _cache_get,
    _cache_set,
    _retrieval_cache_namespace,
)
from triple_hybrid_rag.types import RetrievalResult


class LegacyCache:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def get(self, key: str) -> Any:
        return self.values.get(key)

    def set(self, key: str, value: Any) -> None:
        self.values[key] = value


def test_legacy_cache_retains_namespace_and_does_not_store_query_text() -> None:
    cache = LegacyCache()
    query = "private source text"
    result = RetrievalResult(query=query, results=[])
    _cache_set(cache, query, result, namespace="tenant-a", ttl_seconds=60, metadata={})

    assert _cache_get(cache, query, namespace="tenant-a") is result
    assert _cache_get(cache, query, namespace="tenant-b") is None
    assert all(query not in key for key in cache.values)


def test_internal_type_error_is_not_retried_without_namespace() -> None:
    class BrokenCache:
        calls = 0

        def get(self, query: str, *, namespace: str = "") -> None:
            self.calls += 1
            raise TypeError("invalid stored value")

        def set(self, query: str, value: Any, **kwargs: Any) -> None:
            self.calls += 1
            raise TypeError("invalid serialization")

    cache = BrokenCache()
    with pytest.raises(TypeError, match="invalid stored value"):
        _cache_get(cache, "query", namespace="tenant-a")
    assert cache.calls == 1
    with pytest.raises(TypeError, match="invalid serialization"):
        _cache_set(
            cache,
            "query",
            RetrievalResult(query="query", results=[]),
            namespace="tenant-a",
            ttl_seconds=60,
            metadata={},
        )
    assert cache.calls == 2


@pytest.mark.parametrize(
    "change",
    ["hyde", "policy", "gate", "override", "subject", "corpus", "explain", "model"],
)
def test_cached_results_are_invalidated_when_effective_runtime_changes(change: str) -> None:
    config = RAGConfig(_env_file=None)
    request = RetrievalServiceRequest(query="query", tenant_id="tenant-a")
    context: dict[str, Any] = {
        "request": request,
        "tenant_id": "tenant-a",
        "top_k": 5,
        "subject": SubjectContext(subject_id="user-a", allowed_tenant_ids=("tenant-a",)),
        "corpus_revision": 1,
        "policy_scope": {"allow_remote_providers": True},
        "eval_gate_status": {"hyde_quality": {"status": "passing", "run_id": "old"}},
        "tenant_overrides": {"hyde": True},
    }
    previous = _retrieval_cache_namespace(config, **context)
    if change == "hyde":
        config = config.model_copy(update={"rag_hyde_enabled": not config.rag_hyde_enabled})
    elif change == "policy":
        context["policy_scope"] = {"allow_remote_providers": False}
    elif change == "gate":
        context["eval_gate_status"] = {"hyde_quality": {"status": "failed", "run_id": "new"}}
    elif change == "override":
        context["tenant_overrides"] = {"hyde": False}
    elif change == "subject":
        context["subject"] = SubjectContext(
            subject_id="user-a", allowed_tenant_ids=("tenant-a",), roles=("admin",)
        )
    elif change == "corpus":
        context["corpus_revision"] = 2
    elif change == "explain":
        context["request"] = RetrievalServiceRequest(
            query="query", tenant_id="tenant-a", explain=True
        )
    elif change == "model":
        config = config.model_copy(update={"rag_embed_model": "different-revision"})
    assert _retrieval_cache_namespace(config, **context) != previous
