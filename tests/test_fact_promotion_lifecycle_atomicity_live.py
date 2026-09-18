"""Live PostgreSQL proof that canonical lifecycle mutation rolls back with candidate marking."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip("live lifecycle proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "thr_completion_graph_queue_upgrade")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.skip("live lifecycle proof requires the expected isolated database")
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=2)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=1)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


async def _provision_relation(provision_pool: asyncpg.Pool, tenant_id: str) -> str:
    relation_id = str(uuid4())
    subject_id = str(uuid4())
    object_id = str(uuid4())
    await provision_pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, is_active = true
        """,
        tenant_id,
        f"Synthetic {tenant_id}",
    )
    for entity_id, name in ((subject_id, "Acme"), (object_id, "Atlas")):
        await provision_pool.execute(
            """
            INSERT INTO rag_entities(id, tenant_id, entity_type, name, canonical_name, metadata)
            VALUES ($1::uuid, $2, 'CONCEPT', $3, $4, '{}'::jsonb)
            """,
            entity_id,
            tenant_id,
            name,
            name.lower(),
        )
    await provision_pool.execute(
        """
        INSERT INTO rag_relations(
            id, tenant_id, relation_type, subject_entity_id, object_entity_id,
            confidence, metadata
        ) VALUES ($1::uuid, $2, 'RELATED_TO', $3::uuid, $4::uuid, 0.8, $5::jsonb)
        """,
        relation_id,
        tenant_id,
        subject_id,
        object_id,
        json.dumps(
            {
                "subject": "Acme",
                "predicate": "RELATED_TO",
                "object_value": "Atlas",
                "canonical_subject": "acme",
                "canonical_predicate": "RELATED_TO",
                "canonical_object": "atlas",
            },
            sort_keys=True,
        ),
    )
    return relation_id


async def _cleanup(
    runtime_pool: asyncpg.Pool, provision_pool: asyncpg.Pool, tenant_id: str
) -> None:
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    for table in ("rag_relations", "rag_entities"):
        await scoped.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await provision_pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)


class _FailingMarkStore(AsyncPostgresGraphFactStore):
    async def _mark_candidates_for_relation(self, *_args: object, **_kwargs: object) -> None:
        raise RuntimeError("candidate lifecycle mark failed")


@pytest.mark.asyncio
async def test_live_invalidate_relation_update_rolls_back_when_candidate_mark_fails() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "id46_lifecycle_atomicity_" + uuid4().hex
        try:
            relation_id = await _provision_relation(provision_pool, tenant_id)
            store = _FailingMarkStore(TenantScopedPool(runtime_pool, tenant_id))

            with pytest.raises(RuntimeError, match="candidate lifecycle mark failed"):
                await store.invalidate_canonical_fact(relation_id, reason="fault injection")

            metadata = await TenantScopedPool(runtime_pool, tenant_id).fetchval(
                """
                SELECT metadata
                FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                relation_id,
            )
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert metadata.get("status") is None
            assert metadata.get("invalidation_reason") is None
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)
