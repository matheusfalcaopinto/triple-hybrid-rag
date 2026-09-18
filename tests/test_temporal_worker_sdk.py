"""Temporal SDK worker proof for DB-backed workflows."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import timedelta
from uuid import uuid4

import asyncpg
import pytest

pytest.importorskip("temporalio")

from temporalio.testing import WorkflowEnvironment

from triple_hybrid_rag.temporal_worker import (
    ColdPathTemporalWorkflow,
    TemporalDBWorkflowActivities,
    create_temporal_db_worker,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    STEP_EFFECT_REQUIRES_RECONCILIATION,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
    current_workflow_step_idempotency_key,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


@pytest.mark.asyncio
async def test_temporal_sdk_worker_executes_db_backed_cold_path_workflow() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    tenant_id = "temporal_sdk_" + uuid4().hex
    job_id = "temporal-sdk-job-" + uuid4().hex
    task_queue = "thr-temporal-sdk-" + uuid4().hex
    activities = TemporalDBWorkflowActivities(dsn=dsn, lease_owner="temporal-sdk-test")
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1)
    try:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            async with create_temporal_db_worker(
                env.client,
                task_queue=task_queue,
                activities=activities,
            ):
                result = await env.client.execute_workflow(
                    ColdPathTemporalWorkflow.run,
                    {
                        "job_id": job_id,
                        "tenant_id": tenant_id,
                        "workflow_name": "cold_path",
                        "payload": {"document_id": "doc-temporal-sdk"},
                        "metadata": {"source": "temporal-sdk-test"},
                        "idempotency_key": "temporal-sdk-key",
                    },
                    id=job_id,
                    task_queue=task_queue,
                )

        assert result["success"] is True
        assert result["state"]["status"] == "completed"
        assert result["state"]["completed_steps"][-1] == "delete"

        persisted = await TenantScopedPool(pool, tenant_id).fetchrow(
            """
            SELECT status, completed_steps, lease_owner, checkpoint_version
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            job_id,
        )
        assert persisted is not None
        assert persisted["status"] == "completed"
        completed_steps = persisted["completed_steps"]
        if isinstance(completed_steps, str):
            completed_steps = json.loads(completed_steps)
        assert completed_steps[-1] == "delete"
        assert persisted["lease_owner"] is None
        assert persisted["checkpoint_version"] > 0
    finally:
        await activities.close()
        await TenantScopedPool(pool, tenant_id).execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1",
            tenant_id,
        )
        await pool.close()


@pytest.mark.asyncio
async def test_temporal_sdk_worker_resumes_after_interrupted_activity_without_repeating_steps() -> (
    None
):
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    tenant_id = "temporal_resume_" + uuid4().hex
    job_id = "temporal-resume-job-" + uuid4().hex
    task_queue = "thr-temporal-resume-" + uuid4().hex
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    scoped = TenantScopedPool(pool, tenant_id)
    first_embed_started = asyncio.Event()
    first_worker_release = asyncio.Event()
    first_calls: list[str] = []
    resumed_calls: list[str] = []
    external_effects: list[str] = []

    async def interrupted_handler(
        state: WorkflowJobState,
        step: str,
    ) -> dict[str, object]:
        first_calls.append(step)
        if step == "embed":
            external_effects.append(current_workflow_step_idempotency_key(state, step))
            first_embed_started.set()
            await first_worker_release.wait()
        return {"step": step, "job_id": state.job_id}

    async def resumed_handler(
        state: WorkflowJobState,
        step: str,
    ) -> dict[str, object]:
        resumed_calls.append(step)
        return {"step": step, "job_id": state.job_id}

    async def reconcile_embed(
        state: WorkflowJobState,
        step: str,
    ) -> dict[str, object]:
        resumed_calls.append(f"{step}:reconcile")
        return {
            "completed": current_workflow_step_idempotency_key(state, step) in external_effects,
            "observed_effects": len(external_effects),
        }

    first_definition = WorkflowDefinition(
        name="cold_path",
        steps=(
            WorkflowStep("parse", handler=interrupted_handler),
            WorkflowStep(
                "embed",
                handler=interrupted_handler,
                effect_mode=STEP_EFFECT_REQUIRES_RECONCILIATION,
            ),
            WorkflowStep("delete", handler=interrupted_handler),
        ),
    )
    resumed_definition = WorkflowDefinition(
        name="cold_path",
        steps=(
            WorkflowStep("parse", handler=resumed_handler),
            WorkflowStep(
                "embed",
                handler=resumed_handler,
                effect_mode=STEP_EFFECT_REQUIRES_RECONCILIATION,
                reconcile_handler=reconcile_embed,
            ),
            WorkflowStep("delete", handler=resumed_handler),
        ),
    )
    first_activities = TemporalDBWorkflowActivities(
        pool=pool,
        definitions=[first_definition],
        lease_owner="temporal-interrupted-worker",
        lease_ttl=timedelta(milliseconds=250),
    )
    resumed_activities = TemporalDBWorkflowActivities(
        pool=pool,
        definitions=[resumed_definition],
        lease_owner="temporal-resume-worker",
        lease_ttl=timedelta(seconds=1),
    )

    try:
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        async with await WorkflowEnvironment.start_time_skipping() as env:
            async with create_temporal_db_worker(
                env.client,
                task_queue=task_queue,
                activities=first_activities,
                graceful_shutdown_timeout=timedelta(milliseconds=100),
            ):
                await env.client.start_workflow(
                    ColdPathTemporalWorkflow.run,
                    {
                        "job_id": job_id,
                        "tenant_id": tenant_id,
                        "workflow_name": "cold_path",
                        "payload": {"document_id": "doc-temporal-resume"},
                        "metadata": {"source": "temporal-resume-test"},
                        "idempotency_key": "temporal-resume-key",
                        "activity_start_to_close_seconds": 1,
                        "activity_retry_initial_seconds": 0.1,
                        "activity_retry_maximum_seconds": 0.2,
                        "activity_max_attempts": 1,
                    },
                    id=job_id,
                    task_queue=task_queue,
                )
                await asyncio.wait_for(first_embed_started.wait(), timeout=5)
                await env.sleep(1.05)

            interrupted_row = await scoped.fetchrow(
                """
                SELECT status, active_step, completed_steps, lease_owner
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND job_id = $2
                """,
                tenant_id,
                job_id,
            )
            assert interrupted_row is not None
            interrupted_steps = interrupted_row["completed_steps"]
            if isinstance(interrupted_steps, str):
                interrupted_steps = json.loads(interrupted_steps)
            assert interrupted_row["status"] == "running"
            assert interrupted_row["active_step"] == "embed"
            assert interrupted_steps == ["parse"]
            assert interrupted_row["lease_owner"] == "temporal-interrupted-worker"

            await asyncio.sleep(0.8)
            async with create_temporal_db_worker(
                env.client,
                task_queue=task_queue,
                activities=resumed_activities,
            ):
                result = await env.client.execute_workflow(
                    ColdPathTemporalWorkflow.run,
                    {
                        "job_id": job_id,
                        "tenant_id": tenant_id,
                        "workflow_name": "cold_path",
                        "payload": {"document_id": "doc-temporal-resume"},
                        "metadata": {"source": "temporal-resume-test"},
                        "idempotency_key": "temporal-resume-key",
                    },
                    id=f"{job_id}-resume",
                    task_queue=task_queue,
                )

        assert result["success"] is True
        assert result["state"]["completed_steps"] == ["parse", "embed", "delete"]
        assert first_calls == ["parse", "embed"]
        assert resumed_calls == ["embed:reconcile", "delete"]
        assert external_effects == [f"{tenant_id}:cold_path:temporal-resume-key:embed"]
        persisted = await scoped.fetchrow(
            """
            SELECT status, completed_steps, lease_owner
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            job_id,
        )
        assert persisted is not None
        persisted_steps = persisted["completed_steps"]
        if isinstance(persisted_steps, str):
            persisted_steps = json.loads(persisted_steps)
        assert persisted["status"] == "completed"
        assert persisted_steps == ["parse", "embed", "delete"]
        assert persisted["lease_owner"] is None
    finally:
        first_worker_release.set()
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        await pool.close()
