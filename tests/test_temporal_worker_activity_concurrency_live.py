from __future__ import annotations

import asyncio
import os
from typing import Any
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.temporal_worker import TemporalDBWorkflowActivities
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import WorkflowDefinition, WorkflowJobState, WorkflowStep

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

CONNECT_TIMEOUT_SECONDS = 5
COMMAND_TIMEOUT_SECONDS = 10


async def _create_runtime_pool(dsn: str) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=3,
        timeout=CONNECT_TIMEOUT_SECONDS,
        command_timeout=COMMAND_TIMEOUT_SECONDS,
    )
    try:
        async with pool.acquire() as conn:
            role = await conn.fetchrow(
                """
                SELECT current_user AS current_user,
                       rolsuper AS rolsuper,
                       rolbypassrls AS rolbypassrls
                FROM pg_roles
                WHERE rolname = current_user
                """
            )
        assert role is not None
        assert role["rolsuper"] is False
        assert role["rolbypassrls"] is False
    except BaseException:
        await pool.close()
        raise
    return pool


@pytest.mark.asyncio
async def test_temporal_activity_same_job_invocation_is_fenced_by_unique_lease_owner_live_pg() -> (
    None
):
    dsn = os.getenv("THR_TEMPORAL_ACTIVITY_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_TEMPORAL_ACTIVITY_LIVE_DSN must point at an isolated migrated runtime DB")

    tenant_id = "temporal_activity_a_" + uuid4().hex
    other_tenant_id = "temporal_activity_b_" + uuid4().hex
    job_id = "temporal-activity-job-" + uuid4().hex
    pool: asyncpg.Pool | None = None
    reopened_pool: asyncpg.Pool | None = None
    release_handler = asyncio.Event()

    async def cleanup_generated_rows(cleanup_pool: asyncpg.Pool) -> None:
        scoped_cleanup = TenantScopedPool(cleanup_pool, tenant_id)
        other_cleanup = TenantScopedPool(cleanup_pool, other_tenant_id)
        await scoped_cleanup.execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id
        )
        await other_cleanup.execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", other_tenant_id
        )

    try:
        pool = await _create_runtime_pool(dsn)
        await cleanup_generated_rows(pool)
        entered_handler = asyncio.Event()
        effects: list[str] = []
        handler_owners: list[str | None] = []

        async def blocked_effect(state: WorkflowJobState, step: str) -> dict[str, Any]:
            effects.append(f"{state.tenant_id}:{state.job_id}:{step}")
            handler_owners.append(state.lease_owner)
            entered_handler.set()
            await release_handler.wait()
            return {"step": step}

        activities = TemporalDBWorkflowActivities(
            pool=pool,
            definitions=[
                WorkflowDefinition("cold_path", (WorkflowStep("effect", handler=blocked_effect),))
            ],
        )
        raw = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "workflow_name": "cold_path",
            "payload": {"source": "temporal-activity-concurrency-live"},
            "idempotency_key": "idem-" + uuid4().hex,
        }

        first = asyncio.create_task(activities.run_db_workflow(raw))
        try:
            await asyncio.wait_for(entered_handler.wait(), timeout=5)
            second = await asyncio.wait_for(activities.run_db_workflow(raw), timeout=5)
            assert second["success"] is False
            assert effects == [f"{tenant_id}:{job_id}:effect"]
            assert len(handler_owners) == 1
            assert handler_owners[0] is not None
            assert handler_owners[0].startswith("temporal-worker:")
        finally:
            release_handler.set()
            first_result = await asyncio.wait_for(first, timeout=5)

        assert first_result["success"] is True
        await pool.close()
        pool = None

        reopened_pool = await _create_runtime_pool(dsn)
        reopened_scoped = TenantScopedPool(reopened_pool, tenant_id)
        reopened_other_scoped = TenantScopedPool(reopened_pool, other_tenant_id)
        persisted = await reopened_scoped.fetchrow(
            """
            SELECT status, lease_owner, completed_steps
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            job_id,
        )
        assert persisted is not None
        assert persisted["status"] == "completed"
        assert persisted["lease_owner"] is None

        hidden_b_with_a_param = await reopened_other_scoped.fetchrow(
            "SELECT job_id FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
            tenant_id,
            job_id,
        )
        assert hidden_b_with_a_param is None
    finally:
        release_handler.set()
        cleanup_pool = reopened_pool or pool
        if cleanup_pool is None:
            cleanup_pool = await _create_runtime_pool(dsn)
            try:
                await cleanup_generated_rows(cleanup_pool)
            finally:
                await cleanup_pool.close()
        else:
            await cleanup_generated_rows(cleanup_pool)
        if reopened_pool is not None:
            await reopened_pool.close()
        if pool is not None:
            await pool.close()
