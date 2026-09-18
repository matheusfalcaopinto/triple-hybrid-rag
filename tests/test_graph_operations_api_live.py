from __future__ import annotations

import os
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from triple_hybrid_rag.api.graph_operations import (
    AuthorizedGraphOperationsContext,
    build_graph_operations_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)


def _live_dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_GRAPH_OPERATIONS_API") != "1":
        pytest.skip(
            "set THR_RUN_LIVE_GRAPH_OPERATIONS_API=1 to run graph operations API live checks"
        )
    dsn = os.environ.get("THR_COMPLETION_DATABASE_URL", _DEFAULT_DSN)
    if ":55439/" not in dsn:
        pytest.skip("graph operations API live test only runs against the synthetic 55439 database")
    return dsn


@pytest.mark.asyncio
async def test_graph_events_api_persists_replays_after_restart_and_isolates_tenants() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    restarted_pool = None
    tenant_a = f"graph-api-a-{uuid4().hex}"
    tenant_b = f"graph-api-b-{uuid4().hex}"
    topic_id = f"topic-{uuid4().hex}"
    fact_a = f"fact-a-{uuid4().hex}"
    fact_b = f"fact-b-{uuid4().hex}"
    occurred_at = datetime(2026, 9, 8, tzinfo=UTC).isoformat()

    try:
        app = _app(raw_pool, tenant_a)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/v1/graphs/events",
                json={
                    "topic_id": topic_id,
                    "fact_id": fact_a,
                    "event_type": "FACT_ADDED",
                    "occurred_at": occurred_at,
                    "source_id": "source-a",
                    "confidence": 0.8,
                    "actor": "client-spoof",
                    "payload": {
                        "subject": "Atlas",
                        "predicate": "moves",
                        "object_value": "north",
                    },
                    "metadata": {"client_note": "preserved"},
                },
            )
            assert response.status_code == 201, response.text
            body = response.json()
            assert body["persisted"] is True
            assert body["event"]["actor"] == "server-user"
            assert body["event"]["metadata"]["claimed_actor"] == "client-spoof"
            assert body["event"]["metadata"]["client_note"] == "preserved"

        async with AsyncClient(
            transport=ASGITransport(app=_app(raw_pool, tenant_b)), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/graphs/events",
                json={
                    "topic_id": topic_id,
                    "fact_id": fact_b,
                    "event_type": "FACT_ADDED",
                    "occurred_at": occurred_at,
                    "source_id": "source-b",
                    "confidence": 0.6,
                    "payload": {
                        "subject": "Boreal",
                        "predicate": "moves",
                        "object_value": "south",
                    },
                },
            )
            assert response.status_code == 201, response.text

        await raw_pool.close()
        restarted_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
        async with AsyncClient(
            transport=ASGITransport(app=_app(restarted_pool, tenant_a)), base_url="http://test"
        ) as client:
            replay = await client.get("/v1/graphs/events/replay", params={"topic_id": topic_id})
            assert replay.status_code == 200, replay.text
            payload = replay.json()
            assert payload["tenant_id"] == tenant_a
            assert payload["projection_count"] == 1
            assert [item["fact_id"] for item in payload["projections"]] == [fact_a]
            assert payload["projections"][0]["subject"] == "Atlas"
    finally:
        pool = restarted_pool
        if pool is not None:
            for tenant in (tenant_a, tenant_b):
                async with TenantScopedPool(pool, tenant).acquire() as conn:
                    await conn.execute(
                        "DELETE FROM rag_audit_events WHERE tenant_id = $1 AND metadata->'graph_event'->>'topic_id' = $2",
                        tenant,
                        topic_id,
                    )
            await pool.close()
        elif raw_pool is not None:
            await raw_pool.close()


def _app(pool: object, tenant_id: str) -> FastAPI:
    app = FastAPI()

    async def authorize(_request: Request) -> AuthorizedGraphOperationsContext:
        return AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None, rag_graph_store_provider="postgres"),
            tenant_id=tenant_id,
            subject_id="server-user",
            pool=pool,
            roles=("member",),
            can_write=True,
        )

    app.include_router(build_graph_operations_router(authorize))
    return app
