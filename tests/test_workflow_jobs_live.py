"""Live PostgreSQL proof for durable workflow idempotency and resume semantics."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    STEP_EFFECT_REQUIRES_RECONCILIATION,
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
    current_workflow_step_idempotency_key,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


async def _cleanup(pool: asyncpg.Pool, tenant_id: str) -> None:
    await TenantScopedPool(pool, tenant_id).execute(
        "DELETE FROM rag_audit_events WHERE tenant_id = $1",
        tenant_id,
    )
    await TenantScopedPool(pool, tenant_id).execute(
        "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1",
        tenant_id,
    )


@pytest.mark.asyncio
async def test_live_postgres_workflow_resume_idempotency_and_tenant_scope() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    tenant_a = "workflow_live_a_" + uuid4().hex
    tenant_b = "workflow_live_b_" + uuid4().hex
    definition = WorkflowDefinition(
        name="live-idempotent",
        steps=(WorkflowStep("parse"), WorkflowStep("embed"), WorkflowStep("store")),
    )
    try:
        await _cleanup(pool, tenant_a)
        await _cleanup(pool, tenant_b)

        runner_a = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_a)),
            definitions=[definition],
        )
        artifacts = {"chunks": [], "embeddings": [], "stores": []}
        fail_embed = True

        async def crash_once_handler(
            state: WorkflowJobState,
            step: str,
        ) -> Mapping[str, object] | None:
            nonlocal fail_embed
            if step == "parse":
                artifacts["chunks"].append(state.job_id)
            if step == "embed":
                if fail_embed:
                    fail_embed = False
                    raise RuntimeError("live embed interruption")
                artifacts["embeddings"].append(state.job_id)
            if step == "store":
                artifacts["stores"].append(state.job_id)
            return {"step": step}

        failed = await runner_a.run_workflow(
            "live-idempotent",
            {"source_uri": "live-doc.md"},
            tenant_id=tenant_a,
            idempotency_key="resume-key",
            handlers={step.name: crash_once_handler for step in definition.steps},
        )
        resumed = await LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_a)),
            definitions=[definition],
        ).run_workflow(
            "live-idempotent",
            {"source_uri": "live-doc.md"},
            tenant_id=tenant_a,
            idempotency_key="resume-key",
            handlers={step.name: crash_once_handler for step in definition.steps},
        )

        assert failed.success is False
        assert resumed.success is True
        assert resumed.state.job_id == failed.state.job_id
        assert resumed.state.completed_steps == ["parse", "embed", "store"]
        assert artifacts == {
            "chunks": [failed.state.job_id],
            "embeddings": [failed.state.job_id],
            "stores": [failed.state.job_id],
        }
        runner_b_probe = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_b)),
            definitions=[definition],
        )
        assert await runner_b_probe.get_status(failed.state.job_id, tenant_id=tenant_b) is None
        with pytest.raises(PermissionError):
            await runner_a.get_status(failed.state.job_id, tenant_id=tenant_b)

        started = asyncio.Event()
        release = asyncio.Event()
        concurrent_calls: list[str] = []

        async def slow_handler(
            state: WorkflowJobState,
            step: str,
        ) -> Mapping[str, object] | None:
            concurrent_calls.append(f"{state.job_id}:{step}")
            started.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            return {"step": step}

        first_task = asyncio.create_task(
            runner_a.run_workflow(
                "live-idempotent",
                {"source_uri": "concurrent.md"},
                tenant_id=tenant_a,
                idempotency_key="concurrent-key",
                handlers={step.name: slow_handler for step in definition.steps},
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        second = await LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_a)),
            definitions=[definition],
        ).run_workflow(
            "live-idempotent",
            {"source_uri": "concurrent.md"},
            tenant_id=tenant_a,
            idempotency_key="concurrent-key",
            handlers={step.name: slow_handler for step in definition.steps},
        )
        assert second.state.status == "running"
        assert len(concurrent_calls) == 1
        release.set()
        first = await first_task
        assert first.success is True
        assert second.state.job_id == first.state.job_id

        runner_b = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_b)),
            definitions=[definition],
        )
        tenant_b_result = await runner_b.run_workflow(
            "live-idempotent",
            {"source_uri": "tenant-b.md"},
            tenant_id=tenant_b,
            idempotency_key="concurrent-key",
        )
        assert tenant_b_result.success is True
        assert tenant_b_result.state.job_id != first.state.job_id

        expired_runner = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_a)),
            definitions=[definition],
            lease_owner="recovery-runner",
            lease_ttl=timedelta(minutes=5),
        )
        stale = await expired_runner.submit_workflow(
            "live-idempotent",
            {"source_uri": "expired.md"},
            tenant_id=tenant_a,
            job_id="expired-lease-job",
            idempotency_key="expired-lease-key",
        )
        await TenantScopedPool(pool, tenant_a).execute(
            """
            UPDATE rag_workflow_jobs
            SET status = 'running',
                active_step = 'embed',
                completed_steps = $3::jsonb,
                attempts = $4::jsonb,
                lease_owner = 'dead-worker',
                lease_expires_at = TIMEZONE('utc', NOW()) - INTERVAL '1 minute',
                last_heartbeat_at = TIMEZONE('utc', NOW()) - INTERVAL '2 minutes'
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_a,
            stale.job_id,
            '["parse"]',
            '{"parse":1}',
        )
        recovered_steps: list[str] = []

        async def recovery_handler(
            state: WorkflowJobState,
            step: str,
        ) -> Mapping[str, object] | None:
            recovered_steps.append(step)
            return {"step": step}

        recovered = await expired_runner.run_workflow(
            "live-idempotent",
            {"source_uri": "expired.md"},
            tenant_id=tenant_a,
            idempotency_key="expired-lease-key",
            handlers={step.name: recovery_handler for step in definition.steps},
        )

        assert recovered.success is True
        assert recovered.state.job_id == stale.job_id
        assert recovered.state.completed_steps == ["parse", "embed", "store"]
        assert recovered_steps == ["embed", "store"]
        assert recovered.state.lease_owner is None
        assert recovered.state.checkpoint_version > 0
    finally:
        await _cleanup(pool, tenant_a)
        await _cleanup(pool, tenant_b)
        await pool.close()


@pytest.mark.asyncio
async def test_live_postgres_dashboard_processing_legacy_claim_scope() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    tenant_a = "workflow_live_processing_a_" + uuid4().hex
    tenant_b = "workflow_live_processing_b_" + uuid4().hex
    try:
        await _cleanup(pool, tenant_a)
        await _cleanup(pool, tenant_b)
        scoped_a = TenantScopedPool(pool, tenant_a)
        scoped_b = TenantScopedPool(pool, tenant_b)
        store_a = AsyncDBWorkflowJobStore(scoped_a)
        store_b = AsyncDBWorkflowJobStore(scoped_b)
        expired_at = datetime.now(UTC) - timedelta(seconds=5)
        future_at = datetime.now(UTC) + timedelta(seconds=30)

        dashboard_a = WorkflowJobState(
            job_id="legacy-dashboard-processing",
            tenant_id=tenant_a,
            workflow_name="dashboard_ingestion",
            status="processing",
            lease_owner="dead-worker",
            lease_expires_at=expired_at,
            metadata={"source": "tenant-a"},
        )
        await store_a.save(dashboard_a)
        active_dashboard = WorkflowJobState(
            job_id="active-dashboard-processing",
            tenant_id=tenant_a,
            workflow_name="dashboard_ingestion",
            status="processing",
            lease_owner="live-worker",
            lease_expires_at=future_at,
        )
        await store_a.save(active_dashboard)
        other_workflow = WorkflowJobState(
            job_id="other-processing",
            tenant_id=tenant_a,
            workflow_name="doc_ingest",
            status="processing",
            lease_owner="dead-worker",
            lease_expires_at=expired_at,
        )
        await store_a.save(other_workflow)
        tenant_b_dashboard = WorkflowJobState(
            job_id="legacy-dashboard-processing",
            tenant_id=tenant_b,
            workflow_name="dashboard_ingestion",
            status="processing",
            lease_owner="dead-worker",
            lease_expires_at=expired_at,
            metadata={"source": "tenant-b"},
        )
        await store_b.save(tenant_b_dashboard)

        claimed_a = await store_a.claim_lease(
            dashboard_a,
            lease_owner="recovery-worker-a",
            lease_ttl=timedelta(seconds=30),
        )
        assert claimed_a is not None
        assert claimed_a.tenant_id == tenant_a
        assert claimed_a.status == "processing"
        assert claimed_a.lease_owner == "recovery-worker-a"
        assert claimed_a.metadata == {"source": "tenant-a"}

        second_claim = await store_a.claim_lease(
            dashboard_a,
            lease_owner="second-worker",
            lease_ttl=timedelta(seconds=30),
        )
        assert second_claim is None
        assert (
            await store_a.claim_lease(
                active_dashboard,
                lease_owner="recovery-worker-a",
                lease_ttl=timedelta(seconds=30),
            )
            is None
        )
        assert (
            await store_a.claim_lease(
                other_workflow,
                lease_owner="recovery-worker-a",
                lease_ttl=timedelta(seconds=30),
            )
            is None
        )

        claimed_b = await store_b.claim_lease(
            tenant_b_dashboard,
            lease_owner="recovery-worker-b",
            lease_ttl=timedelta(seconds=30),
        )
        assert claimed_b is not None
        assert claimed_b.tenant_id == tenant_b
        assert claimed_b.lease_owner == "recovery-worker-b"

        unchanged_other = await store_a.get(other_workflow.job_id, tenant_id=tenant_a)
        assert unchanged_other is not None
        assert unchanged_other.workflow_name == "doc_ingest"
        assert unchanged_other.status == "processing"
        assert unchanged_other.lease_owner == "dead-worker"
    finally:
        await _cleanup(pool, tenant_a)
        await _cleanup(pool, tenant_b)
        await pool.close()


@pytest.mark.asyncio
async def test_live_postgres_renews_long_step_and_fences_cancelled_worker() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    tenant_id = "workflow_live_fencing_" + uuid4().hex
    definition = WorkflowDefinition(
        name="live-fencing",
        steps=(WorkflowStep("parse"), WorkflowStep("embed"), WorkflowStep("store")),
    )
    scoped = TenantScopedPool(pool, tenant_id)
    try:
        await _cleanup(pool, tenant_id)

        long_step_started = asyncio.Event()
        release_long_step = asyncio.Event()
        long_step_calls: list[str] = []
        renewing_runner = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(scoped),
            definitions=[definition],
            lease_owner="renewing-worker",
            lease_ttl=timedelta(milliseconds=250),
        )

        async def long_step_handler(
            state: WorkflowJobState,
            step: str,
        ) -> Mapping[str, object] | None:
            long_step_calls.append(step)
            if step == "parse":
                long_step_started.set()
                await asyncio.wait_for(release_long_step.wait(), timeout=5)
            return {"step": step}

        long_task = asyncio.create_task(
            renewing_runner.run_workflow(
                "live-fencing",
                {"source_uri": "long-step.md"},
                tenant_id=tenant_id,
                job_id="long-step-job",
                handlers={step.name: long_step_handler for step in definition.steps},
            )
        )
        await asyncio.wait_for(long_step_started.wait(), timeout=5)
        first_heartbeat = await scoped.fetchrow(
            """
            SELECT lease_owner, last_heartbeat_at, lease_expires_at
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            "long-step-job",
        )
        await asyncio.sleep(0.45)
        renewed_heartbeat = await scoped.fetchrow(
            """
            SELECT lease_owner, last_heartbeat_at, lease_expires_at
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            "long-step-job",
        )
        assert first_heartbeat is not None
        assert renewed_heartbeat is not None
        assert renewed_heartbeat["lease_owner"] == "renewing-worker"
        assert renewed_heartbeat["last_heartbeat_at"] > first_heartbeat["last_heartbeat_at"]
        assert renewed_heartbeat["lease_expires_at"] > first_heartbeat["lease_expires_at"]

        blocked_result = await LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(scoped),
            definitions=[definition],
            lease_owner="blocked-worker",
            lease_ttl=timedelta(seconds=1),
        ).run_workflow(
            "live-fencing",
            {"source_uri": "long-step.md"},
            tenant_id=tenant_id,
            job_id="long-step-job",
            handlers={step.name: long_step_handler for step in definition.steps},
        )
        assert blocked_result.success is False
        assert blocked_result.state.status == "running"
        assert long_step_calls == ["parse"]
        release_long_step.set()
        long_result = await asyncio.wait_for(long_task, timeout=5)
        assert long_result.success is True

        interrupted_embed = asyncio.Event()
        interrupted_runner = LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(scoped),
            definitions=[definition],
            lease_owner="interrupted-worker",
            lease_ttl=timedelta(milliseconds=250),
        )
        interrupted_calls: list[str] = []

        async def interrupted_handler(
            state: WorkflowJobState,
            step: str,
        ) -> Mapping[str, object] | None:
            interrupted_calls.append(step)
            if step == "embed":
                interrupted_embed.set()
                await asyncio.Event().wait()
            return {"step": step}

        interrupted_task = asyncio.create_task(
            interrupted_runner.run_workflow(
                "live-fencing",
                {"source_uri": "interrupted.md"},
                tenant_id=tenant_id,
                job_id="interrupted-job",
                idempotency_key="interrupted-key",
                handlers={step.name: interrupted_handler for step in definition.steps},
            )
        )
        await asyncio.wait_for(interrupted_embed.wait(), timeout=5)
        interrupted_task.cancel()
        with suppress(asyncio.CancelledError):
            await interrupted_task

        after_cancel = await scoped.fetchrow(
            """
            SELECT status, active_step, completed_steps, attempts, lease_owner
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            "interrupted-job",
        )
        assert after_cancel is not None
        completed_steps = after_cancel["completed_steps"]
        if isinstance(completed_steps, str):
            completed_steps = json.loads(completed_steps)
        assert after_cancel["status"] == "running"
        assert after_cancel["active_step"] == "embed"
        assert completed_steps == ["parse"]
        assert after_cancel["lease_owner"] == "interrupted-worker"

        await asyncio.sleep(0.35)
        resumed_calls: list[str] = []

        async def resumed_handler(
            state: WorkflowJobState,
            step: str,
        ) -> Mapping[str, object] | None:
            resumed_calls.append(step)
            return {"step": step}

        resumed = await LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(scoped),
            definitions=[definition],
            lease_owner="recovery-worker",
            lease_ttl=timedelta(seconds=1),
        ).run_workflow(
            "live-fencing",
            {"source_uri": "interrupted.md"},
            tenant_id=tenant_id,
            job_id="interrupted-job",
            idempotency_key="interrupted-key",
            handlers={step.name: resumed_handler for step in definition.steps},
        )
        assert resumed.success is True
        assert resumed.state.completed_steps == ["parse", "embed", "store"]
        assert resumed_calls == ["embed", "store"]

        stale_state = WorkflowJobState(
            job_id="interrupted-job",
            tenant_id=tenant_id,
            workflow_name="live-fencing",
            status="running",
            active_step="embed",
            completed_steps=["parse", "embed"],
            payload={"source_uri": "interrupted.md"},
            metadata={"idempotency_key": "interrupted-key"},
            attempts={"parse": 1, "embed": 1},
            lease_owner="interrupted-worker",
        )
        with pytest.raises(RuntimeError, match="lease was lost"):
            await AsyncDBWorkflowJobStore(scoped).save(stale_state)
    finally:
        await _cleanup(pool, tenant_id)
        await pool.close()


@pytest.mark.asyncio
async def test_pg_workflow_job_store_rejects_same_owner_expired_save_and_renew() -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1)
    tenant_id = "workflow_live_expired_owner_" + uuid4().hex
    job_id = "workflow-live-expired-same-owner-save"
    try:
        await _cleanup(pool, tenant_id)
        scoped = TenantScopedPool(pool, tenant_id)
        store = AsyncDBWorkflowJobStore(scoped)
        expired_at = datetime.now(UTC) - timedelta(seconds=5)
        state = WorkflowJobState(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name="doc_ingest",
            status="running",
            active_step="parse",
            lease_owner="worker-a",
            lease_expires_at=expired_at,
            last_heartbeat_at=expired_at,
        )
        await store.save(state)
        before = await store.get(job_id, tenant_id=tenant_id)
        assert before is not None

        with pytest.raises(RuntimeError, match="lease was lost"):
            await store.renew_lease(
                state,
                lease_owner="worker-a",
                lease_ttl=timedelta(seconds=30),
            )

        stale = WorkflowJobState(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name="doc_ingest",
            status="completed",
            completed_steps=["parse"],
            lease_owner="worker-a",
            lease_expires_at=expired_at,
            last_heartbeat_at=expired_at,
        )

        with pytest.raises(RuntimeError, match="lease was lost"):
            await store.save(stale)

        after = await store.get(job_id, tenant_id=tenant_id)
        assert after is not None
        assert after.status == before.status
        assert after.lease_owner == before.lease_owner
        assert after.lease_expires_at == before.lease_expires_at
        assert after.completed_steps == before.completed_steps
    finally:
        await _cleanup(pool, tenant_id)
        await pool.close()


@pytest.mark.asyncio
async def test_live_postgres_killed_effectful_step_requires_reconciliation_without_duplicate(
    tmp_path: Any,
) -> None:
    dsn = os.getenv("THR_WORKFLOW_LIVE_DSN", "").strip()
    if not dsn:
        pytest.skip("THR_WORKFLOW_LIVE_DSN must point at an isolated migrated runtime database")

    tenant_id = "workflow_live_effect_" + uuid4().hex
    job_id = "killed-effect-job"
    idempotency_key = "killed-effect-key"
    script_path = tmp_path / "kill_after_effect.py"
    script_path.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import asyncio
            import json
            import os
            import signal
            from collections.abc import Mapping
            from datetime import timedelta

            import asyncpg

            from triple_hybrid_rag.tenant import TenantScopedPool
            from triple_hybrid_rag.workflows import (
                STEP_EFFECT_REQUIRES_RECONCILIATION,
                AsyncDBWorkflowJobStore,
                LocalDBWorkflowRunner,
                WorkflowDefinition,
                WorkflowJobState,
                WorkflowStep,
                current_workflow_step_idempotency_key,
            )


            async def main() -> None:
                pool = await asyncpg.create_pool(os.environ["THR_WORKFLOW_LIVE_DSN"], min_size=1, max_size=1)
                tenant_id = os.environ["THR_TEST_TENANT_ID"]
                job_id = os.environ["THR_TEST_JOB_ID"]
                idempotency_key = os.environ["THR_TEST_IDEMPOTENCY_KEY"]
                scoped = TenantScopedPool(pool, tenant_id)

                async def publish_then_die(state: WorkflowJobState, step: str) -> Mapping[str, object]:
                    step_key = current_workflow_step_idempotency_key(state, step)
                    await scoped.execute(
                        '''
                        INSERT INTO rag_audit_events (
                            tenant_id, event_id, action, resource_type, resource_id, outcome, metadata
                        )
                        VALUES ($1, $2, 'workflow.synthetic_effect', 'workflow_step', $3, 'ok', $4::jsonb)
                        ON CONFLICT (tenant_id, event_id) DO NOTHING
                        ''',
                        tenant_id,
                        step_key,
                        job_id,
                        json.dumps({"step": step, "job_id": state.job_id}),
                    )
                    os.kill(os.getpid(), signal.SIGKILL)
                    return {"unreachable": True}

                definition = WorkflowDefinition(
                    name="effectful-live",
                    steps=(WorkflowStep("publish", effect_mode=STEP_EFFECT_REQUIRES_RECONCILIATION),),
                )
                try:
                    await LocalDBWorkflowRunner(
                        job_store=AsyncDBWorkflowJobStore(scoped),
                        definitions=[definition],
                        lease_owner="killed-worker",
                        lease_ttl=timedelta(milliseconds=250),
                    ).run_workflow(
                        "effectful-live",
                        {"source_uri": "effect.md"},
                        tenant_id=tenant_id,
                        job_id=job_id,
                        idempotency_key=idempotency_key,
                        handlers={"publish": publish_then_die},
                    )
                finally:
                    await pool.close()


            asyncio.run(main())
            """
        )
    )

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    scoped = TenantScopedPool(pool, tenant_id)
    definition = WorkflowDefinition(
        name="effectful-live",
        steps=(WorkflowStep("publish", effect_mode=STEP_EFFECT_REQUIRES_RECONCILIATION),),
    )
    try:
        await _cleanup(pool, tenant_id)
        env = {
            **os.environ,
            "THR_WORKFLOW_LIVE_DSN": dsn,
            "THR_TEST_TENANT_ID": tenant_id,
            "THR_TEST_JOB_ID": job_id,
            "THR_TEST_IDEMPOTENCY_KEY": idempotency_key,
        }
        completed = subprocess.run(
            [sys.executable, str(script_path)],
            env=env,
            check=False,
            text=True,
            capture_output=True,
            timeout=10,
        )
        assert completed.returncode < 0

        step_key = f"{tenant_id}:effectful-live:{idempotency_key}:publish"
        count_after_kill = await scoped.fetchval(
            """
            SELECT COUNT(*) FROM rag_audit_events
            WHERE tenant_id = $1 AND event_id = $2
            """,
            tenant_id,
            step_key,
        )
        assert count_after_kill == 1

        row_after_kill = await scoped.fetchrow(
            """
            SELECT status, active_step, completed_steps, metadata, lease_owner
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2
            """,
            tenant_id,
            job_id,
        )
        assert row_after_kill is not None
        assert row_after_kill["status"] == "running"
        assert row_after_kill["active_step"] == "publish"
        assert row_after_kill["lease_owner"] == "killed-worker"
        metadata = row_after_kill["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert metadata["step_effects"]["publish"]["status"] == "intent"

        await asyncio.sleep(0.35)
        unsafe_calls: list[str] = []

        async def unsafe_publish(state: WorkflowJobState, step: str) -> Mapping[str, object]:
            unsafe_calls.append(current_workflow_step_idempotency_key(state, step))
            return {"duplicated": True}

        unsafe_retry = await LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(scoped),
            definitions=[definition],
            lease_owner="unsafe-retry-worker",
            lease_ttl=timedelta(seconds=1),
        ).run_workflow(
            "effectful-live",
            {"source_uri": "effect.md"},
            tenant_id=tenant_id,
            job_id=job_id,
            idempotency_key=idempotency_key,
            handlers={"publish": unsafe_publish},
        )

        assert unsafe_retry.success is False
        assert "reconciliation or explicit intervention is required" in str(unsafe_retry.error)
        assert unsafe_calls == []
        count_after_unsafe_retry = await scoped.fetchval(
            """
            SELECT COUNT(*) FROM rag_audit_events
            WHERE tenant_id = $1 AND event_id = $2
            """,
            tenant_id,
            step_key,
        )
        assert count_after_unsafe_retry == 1

        async def reconcile_publish(state: WorkflowJobState, step: str) -> Mapping[str, object]:
            found = await scoped.fetchval(
                """
                SELECT COUNT(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND event_id = $2
                """,
                tenant_id,
                current_workflow_step_idempotency_key(state, step),
            )
            return {"completed": found == 1, "observed_effects": int(found)}

        recovered = await LocalDBWorkflowRunner(
            job_store=AsyncDBWorkflowJobStore(scoped),
            definitions=[definition],
            lease_owner="reconcile-worker",
            lease_ttl=timedelta(seconds=1),
        ).run_workflow(
            "effectful-live",
            {"source_uri": "effect.md"},
            tenant_id=tenant_id,
            job_id=job_id,
            idempotency_key=idempotency_key,
            handlers={
                "publish": unsafe_publish,
                "publish:reconcile": reconcile_publish,
            },
        )

        assert recovered.success is True
        assert recovered.state.completed_steps == ["publish"]
        assert recovered.state.metadata["step_effects"]["publish"]["status"] == "reconciled"
        assert unsafe_calls == []
        count_after_reconcile = await scoped.fetchval(
            """
            SELECT COUNT(*) FROM rag_audit_events
            WHERE tenant_id = $1 AND event_id = $2
            """,
            tenant_id,
            step_key,
        )
        assert count_after_reconcile == 1
    finally:
        await _cleanup(pool, tenant_id)
        await pool.close()
