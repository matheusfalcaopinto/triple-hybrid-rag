from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any

import pytest

from triple_hybrid_rag import temporal_worker
from triple_hybrid_rag.temporal_worker import TemporalDBWorkflowActivities
from triple_hybrid_rag.workflows import (
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowJobStore,
    WorkflowStep,
)


class MemoryWorkflowJobStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.jobs: dict[tuple[str, str], WorkflowJobState] = {}

    @staticmethod
    def _clone(state: WorkflowJobState) -> WorkflowJobState:
        copied = deepcopy(state)
        copied.claimed_existing = state.claimed_existing
        return copied

    async def get(self, job_id: str, *, tenant_id: str | None = None) -> WorkflowJobState | None:
        assert tenant_id is not None
        state = self.jobs.get((tenant_id, job_id))
        return self._clone(state) if state is not None else None

    async def save(self, state: WorkflowJobState) -> None:
        self.jobs[(state.tenant_id, state.job_id)] = self._clone(state)

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        for state in self.jobs.values():
            if (
                state.tenant_id == tenant_id
                and state.workflow_name == workflow_name
                and state.metadata.get("idempotency_key") == idempotency_key
            ):
                return self._clone(state)
        return None


class FakeTenantScopedPool:
    def __init__(self, pool: object, tenant_id: str) -> None:
        self.pool = pool
        self.tenant_id = tenant_id


@pytest.mark.asyncio
async def test_temporal_activity_invocations_use_distinct_default_lease_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryWorkflowJobStore()
    entered_handler = asyncio.Event()
    release_handler = asyncio.Event()
    effect_calls: list[str] = []
    observed_handler_owners: list[str | None] = []

    async def blocked_effect(state: WorkflowJobState, step: str) -> dict[str, Any]:
        effect_calls.append(f"{state.job_id}:{step}")
        observed_handler_owners.append(state.lease_owner)
        entered_handler.set()
        await release_handler.wait()
        return {"step": step}

    monkeypatch.setattr(temporal_worker, "TenantScopedPool", FakeTenantScopedPool)
    monkeypatch.setattr(temporal_worker, "AsyncDBWorkflowJobStore", lambda _pool: store)

    activities = TemporalDBWorkflowActivities(
        pool=object(),
        definitions=[
            WorkflowDefinition("cold_path", (WorkflowStep("effect", handler=blocked_effect),))
        ],
    )
    raw = {
        "job_id": "job-1",
        "tenant_id": "tenant-a",
        "workflow_name": "cold_path",
        "payload": {},
        "idempotency_key": "idem-1",
    }

    first = asyncio.create_task(activities.run_db_workflow(raw))
    try:
        await asyncio.wait_for(entered_handler.wait(), timeout=2)
        second = await asyncio.wait_for(activities.run_db_workflow(raw), timeout=2)
        assert second["success"] is False
        assert effect_calls == ["job-1:effect"]
        assert len(observed_handler_owners) == 1
        assert observed_handler_owners[0] is not None
        assert observed_handler_owners[0].startswith("temporal-worker:")
    finally:
        release_handler.set()
        first_result = await asyncio.wait_for(first, timeout=2)
    assert first_result["success"] is True


@pytest.mark.asyncio
async def test_temporal_activity_invocations_preserve_explicit_prefix_but_use_distinct_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owners: list[str] = []

    class CapturingRunner:
        def __init__(self, **kwargs: Any) -> None:
            owners.append(kwargs["lease_owner"])

        async def run_workflow(self, *args: Any, **kwargs: Any):
            state = WorkflowJobState(
                job_id=kwargs["job_id"],
                tenant_id=kwargs["tenant_id"],
                workflow_name=args[0],
                status="completed",
            )
            return type("Result", (), {"success": True, "error": None, "state": state})()

    monkeypatch.setattr(temporal_worker, "TenantScopedPool", FakeTenantScopedPool)
    monkeypatch.setattr(temporal_worker, "AsyncDBWorkflowJobStore", lambda _pool: object())
    monkeypatch.setattr(temporal_worker, "LocalDBWorkflowRunner", CapturingRunner)

    default_activities = TemporalDBWorkflowActivities(pool=object())
    explicit_activities = TemporalDBWorkflowActivities(pool=object(), lease_owner="explicit-worker")
    raw = {
        "job_id": "job-1",
        "tenant_id": "tenant-a",
        "workflow_name": "cold_path",
        "payload": {},
    }

    await default_activities.run_db_workflow(raw)
    await default_activities.run_db_workflow(raw)
    await explicit_activities.run_db_workflow(raw)
    await explicit_activities.run_db_workflow(raw)

    assert len(owners) == 4
    assert len(set(owners)) == 4
    assert all(owner.startswith("temporal-worker:") for owner in owners[:2])
    assert all(owner.startswith("explicit-worker:") for owner in owners[2:])
