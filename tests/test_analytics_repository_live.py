"""Live PostgreSQL proof for durable analytics run persistence."""

from __future__ import annotations

import os
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.analytics.repository import (
    ANALYTICS_STATUS_COMPLETED,
    ANALYTICS_STATUS_FAILED,
    ANALYTICS_STATUS_RUNNING,
    AnalyticsRunConflictError,
    AnalyticsRunRepository,
)
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


@pytest.mark.asyncio
async def test_analytics_run_repository_rejects_invalid_identifiers() -> None:
    repo = AnalyticsRunRepository(object())

    with pytest.raises(ValueError, match="tenant_id must not be empty"):
        await repo.start_run(
            tenant_id=" ",
            function_name="monte-carlo",
            function_version="v1",
            input_payload={},
        )

    with pytest.raises(ValueError, match="function_version must not be empty"):
        await repo.start_run(
            tenant_id="tenant-a",
            function_name="monte-carlo",
            function_version="",
            input_payload={},
        )

    with pytest.raises(ValueError, match="run_id must not be empty"):
        await repo.complete_run(tenant_id="tenant-a", run_id="", result_payload={})


@pytest.mark.asyncio
async def test_live_postgres_analytics_runs_are_durable_and_tenant_scoped() -> None:
    dsn = os.getenv("THR_ANALYTICS_LIVE_DSN", os.getenv("THR_WORKFLOW_LIVE_DSN", "")).strip()
    if not dsn:
        pytest.skip("THR_ANALYTICS_LIVE_DSN must point at an isolated migrated runtime database")

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    tenant_a = "analytics_live_a_" + uuid4().hex
    tenant_b = "analytics_live_b_" + uuid4().hex
    try:
        repo_a = AnalyticsRunRepository(TenantScopedPool(pool, tenant_a))
        started = await repo_a.start_run(
            tenant_id=tenant_a,
            run_id="run-1",
            function_name="monte_carlo",
            function_version="2026-09-07",
            input_payload={"paths": 10, "seed": 7},
            metadata={"source": "live-test"},
        )
        completed = await repo_a.complete_run(
            tenant_id=tenant_a,
            run_id=started.run_id,
            result_payload={"mean": 1.25},
            metadata={"engine": "deterministic"},
        )

        assert started.status == ANALYTICS_STATUS_RUNNING
        assert completed.status == ANALYTICS_STATUS_COMPLETED
        assert completed.input_payload == {"paths": 10, "seed": 7}
        assert completed.result_payload == {"mean": 1.25}
        assert completed.metadata == {"source": "live-test", "engine": "deterministic"}
        assert completed.completed_at is not None

        with pytest.raises(AnalyticsRunConflictError, match="already exists"):
            await repo_a.start_run(
                tenant_id=tenant_a,
                run_id="run-1",
                function_name="different-engine",
                function_version="v2",
                input_payload={"paths": 999},
            )
        with pytest.raises(AnalyticsRunConflictError, match="already terminal"):
            await repo_a.fail_run(tenant_id=tenant_a, run_id="run-1", error="overwrite attempt")
        preserved = await repo_a.get_run(tenant_id=tenant_a, run_id="run-1")
        assert preserved == completed

        repo_b = AnalyticsRunRepository(TenantScopedPool(pool, tenant_b))
        assert await repo_b.get_run(tenant_id=tenant_b, run_id=started.run_id) is None
        failed = await repo_b.start_run(
            tenant_id=tenant_b,
            run_id="run-1",
            function_name="monte_carlo",
            function_version="2026-09-07",
            input_payload={"paths": 1},
        )
        failed = await repo_b.fail_run(
            tenant_id=tenant_b,
            run_id=failed.run_id,
            error="synthetic failure",
        )
        assert failed.status == ANALYTICS_STATUS_FAILED
        assert failed.error == "synthetic failure"
        assert failed.run_id == started.run_id

        tenant_a_runs = await repo_a.list_runs(tenant_id=tenant_a, function_name="monte_carlo")
        assert [record.run_id for record in tenant_a_runs] == ["run-1"]
    finally:
        await TenantScopedPool(pool, tenant_a).execute(
            "DELETE FROM rag_analytics_runs WHERE tenant_id = $1",
            tenant_a,
        )
        await TenantScopedPool(pool, tenant_b).execute(
            "DELETE FROM rag_analytics_runs WHERE tenant_id = $1",
            tenant_b,
        )
        await pool.close()
