"""Opt-in PostgreSQL proof for cascade topology, tenant isolation and rollback."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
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


def _dsn() -> str:
    if os.environ.get("THR_RUN_CASCADE_TOPOLOGY_LIVE") != "1":
        pytest.skip("set THR_RUN_CASCADE_TOPOLOGY_LIVE=1 for the synthetic PostgreSQL proof")
    value = os.environ.get("THR_CASCADE_TOPOLOGY_LIVE_DSN", "")
    database = os.environ.get("THR_CASCADE_TOPOLOGY_EXPECTED_DATABASE", "")
    if not value or not database:
        pytest.fail("explicit cascade DSN and expected database are required")
    parsed = urlparse(value)
    if (
        parsed.scheme not in {"postgres", "postgresql"}
        or parsed.hostname != "127.0.0.1"
        or parsed.port != 55439
        or parsed.path.lstrip("/") != database
        or parsed.query
        or parsed.fragment
    ):
        pytest.fail("cascade proof requires the expected database on 127.0.0.1:55439")
    return value


def _app(pool: Any, tenant_id: str) -> FastAPI:
    async def authorize(_request: Request) -> AuthorizedGraphOperationsContext:
        return AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None, rag_config_toml_path=""),
            tenant_id=tenant_id,
            subject_id="cascade-proof-user",
            pool=pool,
            roles=("member",),
            can_write=True,
        )

    app = FastAPI()
    app.include_router(build_graph_operations_router(authorize))
    return app


async def _request(pool: Any, tenant_id: str, body: dict[str, Any]) -> Any:
    async with AsyncClient(
        transport=ASGITransport(app=_app(pool, tenant_id)), base_url="http://test"
    ) as client:
        return await client.post("/v1/graphs/cascade-reevaluate", json=body)


async def _cleanup(pool: Any, tenants: tuple[str, ...]) -> None:
    for tenant in tenants:
        async with TenantScopedPool(pool, tenant).acquire() as connection:
            await connection.execute(
                "DELETE FROM rag_audit_events WHERE tenant_id=$1 AND action=ANY($2::text[])",
                tenant,
                ["graph.cascade_dependency.upserted", "graph.cascade_reevaluation.created"],
            )


@pytest.mark.asyncio
async def test_cascade_topology_survives_pool_recreation_and_isolates_tenants() -> None:
    import asyncpg

    dsn = _dsn()
    tenants = (f"cascade-a-{uuid4().hex}", f"cascade-b-{uuid4().hex}")
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        first = await _request(
            pool,
            tenants[0],
            {
                "fact_id": "root",
                "event_id": "event-one",
                "dependencies": [{"upstream_fact_id": "root", "downstream_fact_id": "child"}],
            },
        )
        assert first.status_code == 201, first.text
        assert first.json()["record_count"] == 1
        dependency_id = first.json()["records"][0]["metadata"]["last_dependency_id"]
        await pool.close()
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)

        second = await _request(pool, tenants[0], {"fact_id": "root", "event_id": "event-two"})
        assert second.status_code == 201, second.text
        assert second.json()["record_count"] == 1
        record = second.json()["records"][0]
        assert record["fact_id"] == "child"
        assert record["trigger_event_id"] == "event-two"
        assert record["metadata"]["last_dependency_id"] == dependency_id
        assert record["metadata"]["last_dependency_metadata"]["source_event_id"] == "event-one"

        other = await _request(pool, tenants[1], {"fact_id": "root", "event_id": "event-two"})
        assert other.status_code == 201, other.text
        assert other.json()["record_count"] == 0
    finally:
        if pool.is_closing():
            pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        await _cleanup(pool, tenants)
        await pool.close()


@pytest.mark.asyncio
async def test_cascade_record_failure_rolls_back_new_dependencies(monkeypatch: Any) -> None:
    import asyncpg

    from triple_hybrid_rag.graph.cascade_reeval import AuditCascadeReevaluationRepository

    pool = await asyncpg.create_pool(_dsn(), min_size=1, max_size=2)
    tenant = f"cascade-rollback-{uuid4().hex}"

    async def fail_records(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("synthetic record failure")

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(AuditCascadeReevaluationRepository, "put_records", fail_records)
            failed = await _request(
                pool,
                tenant,
                {
                    "fact_id": "root",
                    "event_id": "failed-event",
                    "dependencies": [{"upstream_fact_id": "root", "downstream_fact_id": "child"}],
                },
            )
            assert failed.status_code == 503, failed.text
        async with TenantScopedPool(pool, tenant).acquire() as connection:
            assert (
                await connection.fetchval(
                    "SELECT count(*) FROM rag_audit_events WHERE tenant_id=$1", tenant
                )
                == 0
            )
        retry = await _request(pool, tenant, {"fact_id": "root", "event_id": "retry-event"})
        assert retry.status_code == 201, retry.text
        assert retry.json()["record_count"] == 0
    finally:
        await _cleanup(pool, (tenant,))
        await pool.close()


@pytest.mark.asyncio
async def test_cascade_cli_persist_reuses_topology_in_fresh_processes(tmp_path: Path) -> None:
    import asyncpg

    dsn = _dsn()
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    tenant = f"cascade-cli-{uuid4().hex}"
    console = Path(sys.executable).with_name("thr")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "DATABASE_URL": dsn,
        "RAG_CONFIG_TOML_PATH": str(tmp_path / "no-config.toml"),
    }

    def run(event_id: str, *extra: str) -> dict[str, Any]:
        result = subprocess.run(
            [
                str(console),
                "graph-cascade-reevaluate",
                "--tenant",
                tenant,
                "--fact-id",
                "root",
                "--event-id",
                event_id,
                "--persist",
                "--json",
                *extra,
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout
        return json.loads(result.stdout)

    try:
        first = run("cli-event-one", "--dependency", "root:child")
        assert first["record_count"] == 1
        second = run("cli-event-two")
        assert second["record_count"] == 1
        assert second["records"][0]["fact_id"] == "child"
        assert (
            second["records"][0]["metadata"]["last_dependency_metadata"]["source_event_id"]
            == "cli-event-one"
        )
    finally:
        await _cleanup(pool, (tenant,))
        await pool.close()


@pytest.mark.asyncio
async def test_cascade_library_binds_dependency_provenance_to_current_trigger() -> None:
    import asyncpg

    from triple_hybrid_rag.graph.cascade_reeval import (
        AuditCascadeReevaluationRepository,
        CascadeTrigger,
        CascadeTriggerType,
        FactDependency,
    )

    pool = await asyncpg.create_pool(_dsn(), min_size=1, max_size=2)
    tenant = f"cascade-source-{uuid4().hex}"
    try:
        repository = AuditCascadeReevaluationRepository(pool)
        trigger = CascadeTrigger(
            tenant_id=tenant,
            fact_id="root",
            trigger_type=CascadeTriggerType.FACT_UPDATED,
            event_id="current-event",
            occurred_at=datetime.now(UTC),
        )
        await repository.reevaluate(
            trigger,
            dependencies=(
                FactDependency(
                    tenant_id=tenant,
                    upstream_fact_id="root",
                    downstream_fact_id="child",
                    metadata={"source_event_id": "stale-event", "note": "preserved"},
                ),
            ),
        )
        stored = await repository.dependencies_for_tenant(tenant)
        assert len(stored) == 1
        assert stored[0].metadata == {"source_event_id": "current-event", "note": "preserved"}
    finally:
        await _cleanup(pool, (tenant,))
        await pool.close()
