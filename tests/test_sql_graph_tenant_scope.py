"""SQL graph entry points must bind raw pools and reject conflicting scopes."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind
from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter
from triple_hybrid_rag.graph.sql_fallback import SQLGraphFallback
from triple_hybrid_rag.tenant import (
    TenantContext,
    TenantScopedPool,
    TenantScopeError,
    get_current_tenant_id,
)


class ScopeCheckingPool:
    def __init__(self):
        self.queries = 0
        self.observed_tenants = []

    @asynccontextmanager
    async def acquire(self):
        yield self

    async def fetch(self, query, *args):
        self.queries += 1
        self.observed_tenants.append(get_current_tenant_id())
        return []


async def _invoke(method, pool, tenant_id):
    adapter = SQLGraphStoreAdapter(pool)
    fallback = SQLGraphFallback(pool, config=RAGConfig(_env_file=None))
    entity_id = uuid4()
    if method == "list_nodes":
        return await adapter.list_nodes(tenant_id=tenant_id)
    if method == "neighborhood":
        return await adapter.neighborhood(str(entity_id), tenant_id=tenant_id)
    if method == "find_paths":
        return await adapter.find_paths(str(entity_id), str(uuid4()), tenant_id=tenant_id)
    if method == "temporal_slice":
        now = datetime.now(UTC)
        return await adapter.temporal_slice(tenant_id=tenant_id, start_time=now, end_time=now)
    if method == "evidence_for_owner":
        return await adapter.evidence_for_owner(
            tenant_id=tenant_id, owner_type=ArtifactKind.RELATION, owner_id=str(entity_id)
        )
    if method == "search_by_keywords":
        return await fallback.search_by_keywords(["entity"], tenant_id=tenant_id)
    if method == "traverse_relations":
        return await fallback.traverse_relations([entity_id], tenant_id=tenant_id)
    if method == "find_related_chunks":
        return await fallback.find_related_chunks(["entity"], tenant_id=tenant_id)
    raise AssertionError(method)


METHODS = (
    "list_nodes",
    "neighborhood",
    "find_paths",
    "temporal_slice",
    "evidence_for_owner",
    "search_by_keywords",
    "traverse_relations",
    "find_related_chunks",
)


@pytest.mark.parametrize("method", METHODS)
async def test_raw_pool_queries_bind_and_release_tenant(method):
    pool = ScopeCheckingPool()
    assert await _invoke(method, pool, "tenant-a") == []
    assert pool.queries == 1
    assert pool.observed_tenants == ["tenant-a"]
    assert get_current_tenant_id() is None


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("binding", ("request", "pool"))
async def test_scope_conflicts_are_not_empty_search_results(method, binding):
    pool = ScopeCheckingPool()
    with pytest.raises(TenantScopeError):
        if binding == "request":
            with TenantContext("tenant-b").use():
                await _invoke(method, pool, "tenant-a")
        else:
            await _invoke(method, TenantScopedPool(pool, "tenant-b"), "tenant-a")
    assert pool.queries == 0
    assert get_current_tenant_id() is None


@pytest.mark.parametrize("method", METHODS)
async def test_unsafe_runtime_role_is_rejected(method):
    class UnsafePool(ScopeCheckingPool):
        async def fetchval(self, query, *args):
            return True

    pool = UnsafePool()
    with pytest.raises(PermissionError, match="Content database role"):
        await _invoke(method, pool, "tenant-a")
    assert pool.queries == 0
    assert get_current_tenant_id() is None
