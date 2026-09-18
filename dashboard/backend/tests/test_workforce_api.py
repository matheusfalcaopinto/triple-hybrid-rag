from __future__ import annotations

import copy
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.workforce import (
    WorkforceAgentResult,
    WorkforceRunResult,
    WorkforceTask,
)
from triple_hybrid_rag.api.workforce import (
    WORKFORCE_WORKFLOW_NAME,
    AuthorizedWorkforceContext,
    _executor_for_context,
    _runner_for_context,
    build_workforce_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.workflows import (
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowJobStore,
    WorkflowStep,
)


class MemoryWorkflowJobStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.states: dict[tuple[str, str], WorkflowJobState] = {}

    async def get(self, job_id: str, *, tenant_id: str | None = None) -> WorkflowJobState | None:
        if tenant_id is None:
            for (_stored_tenant, stored_job), state in self.states.items():
                if stored_job == job_id:
                    return copy.deepcopy(state)
            return None
        tenant_state = self.states.get((tenant_id, job_id))
        return copy.deepcopy(tenant_state) if tenant_state is not None else None

    async def save(self, state: WorkflowJobState) -> None:
        self.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        for (stored_tenant, _job_id), state in self.states.items():
            if stored_tenant != tenant_id or state.workflow_name != workflow_name:
                continue
            if state.metadata.get("idempotency_key") == idempotency_key:
                return copy.deepcopy(state)
        return None


class FakeExecutor:
    def __init__(self, *, fail_task_once: str | None = None) -> None:
        self.fail_task_once = fail_task_once
        self.failed_tasks: set[str] = set()
        self.calls = 0
        self.seen: list[tuple[str, tuple[str, ...]]] = []

    async def run(
        self,
        tasks: Sequence[WorkforceTask],
        *,
        run_id: str,
        completed_results: Mapping[str, Mapping[str, object]] | None = None,
        on_task_result: Callable[[WorkforceAgentResult], None | Awaitable[None]] | None = None,
        budget_state: Mapping[str, int] | None = None,
        on_budget_update: Callable[[Mapping[str, int]], None | Awaitable[None]] | None = None,
    ) -> WorkforceRunResult:
        del budget_state
        self.calls += 1
        completed_results = completed_results or {}
        self.seen.append((run_id, tuple(task.normalized_task_id for task in tasks)))
        if on_budget_update is not None:
            callback_result = on_budget_update({"llm_calls": self.calls, "tool_calls": 0})
            if inspect.isawaitable(callback_result):
                await cast(Awaitable[None], callback_result)
        results: list[WorkforceAgentResult] = []
        for task in tasks:
            task_id = task.normalized_task_id
            if completed_results.get(task_id, {}).get("success") is True:
                previous = completed_results[task_id]
                results.append(
                    WorkforceAgentResult(
                        task_id=str(previous.get("task_id") or task_id),
                        task_type=str(previous.get("task_type") or task.normalized_type.value),
                        agent_id=str(previous.get("agent_id") or "search"),
                        output=str(previous.get("output") or ""),
                        tool_names=tuple(
                            str(item)
                            for item in cast(Sequence[object], previous.get("tool_names", ()))
                        ),
                        metadata=dict(cast(Mapping[str, object], previous.get("metadata") or {})),
                        success=True,
                        error=None,
                    )
                )
                continue
            if self.fail_task_once == task_id and task_id not in self.failed_tasks:
                self.failed_tasks.add(task_id)
                result = WorkforceAgentResult(
                    task_id=task_id,
                    task_type=task.normalized_type,
                    agent_id="search",
                    output="",
                    tool_names=("hybrid_search",),
                    success=False,
                    error=f"forced executor failure for {task_id}",
                )
            else:
                result = WorkforceAgentResult(
                    task_id=task_id,
                    task_type=task.normalized_type,
                    agent_id="search",
                    output=f"handled:{task.objective}",
                    tool_names=("hybrid_search",),
                    metadata={"run_id": run_id},
                )
            if on_task_result is not None:
                callback_result = on_task_result(result)
                if inspect.isawaitable(callback_result):
                    await cast(Awaitable[None], callback_result)
            results.append(result)
        return WorkforceRunResult(results=tuple(results), metadata={"attempt": self.calls})


def _workforce_runner(store: WorkflowJobStore) -> LocalDBWorkflowRunner:
    return LocalDBWorkflowRunner(
        job_store=store,
        definitions=[
            WorkflowDefinition(
                name=WORKFORCE_WORKFLOW_NAME,
                steps=(WorkflowStep("execute_workforce"),),
            )
        ],
    )


def _config(enabled: bool = True) -> RAGConfig:
    return cast(
        RAGConfig,
        cast(Any, RAGConfig)(
            _env_file=None, rag_config_toml_path="", rag_agentic_rag_enabled=enabled
        ),
    )


def _app(
    *,
    store: MemoryWorkflowJobStore | None = None,
    executor: FakeExecutor | None = None,
    tenant_id: str = "tenant-a",
    enabled: bool = True,
) -> tuple[TestClient, MemoryWorkflowJobStore, FakeExecutor]:
    active_store = store or MemoryWorkflowJobStore()
    active_executor = executor or FakeExecutor()
    runner = _workforce_runner(active_store)

    async def authorize(_request: Any) -> AuthorizedWorkforceContext:
        return AuthorizedWorkforceContext(
            config=_config(enabled),
            tenant_id=tenant_id,
            subject_id="user-a",
            runner=runner,
            executor=active_executor,
        )

    app = FastAPI()
    app.include_router(build_workforce_router(authorize))
    return TestClient(app), active_store, active_executor


def test_workforce_runner_uses_workflow_pool_without_replacing_content_pool() -> None:
    content_pool = object()
    workflow_pool = object()
    context = AuthorizedWorkforceContext(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=content_pool,
        workflow_pool=workflow_pool,
    )

    runner = _runner_for_context(context)

    store = cast(Any, runner.job_store)
    assert store.pool is workflow_pool


@pytest.mark.asyncio
async def test_workforce_executor_factory_receives_content_pool_when_workflow_pool_is_separate() -> (
    None
):
    content_pool = object()
    workflow_pool = object()
    seen: dict[str, Any] = {}

    def factory(**kwargs: Any) -> FakeExecutor:
        seen.update(kwargs)
        return FakeExecutor()

    context = AuthorizedWorkforceContext(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=content_pool,
        workflow_pool=workflow_pool,
        executor_factory=factory,
    )

    await _executor_for_context(context, None)

    assert seen["pool"] is content_pool
    assert seen["tenant_id"] == "tenant-a"
    assert seen["subject_id"] == "user-a"


def test_workforce_post_runs_durable_workflow_with_authorized_context() -> None:
    client, store, executor = _app()

    response = client.post(
        "/v1/agents/workforce",
        json={
            "collection": "docs",
            "job_id": "wf-job-1",
            "idempotency_key": "wf-key-1",
            "tasks": [
                {"task_id": "search-1", "task_type": "search", "objective": "Find Aurora docs"}
            ],
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert payload["job"]["job_id"] == "wf-job-1"
    assert payload["job"]["workflow_name"] == WORKFORCE_WORKFLOW_NAME
    assert payload["job"]["status"] == "completed"
    assert payload["metadata"]["collection"] == "docs"
    assert payload["result"]["success"] is True
    assert payload["result"]["results"][0]["output"] == "handled:Find Aurora docs"
    assert executor.seen == [("wf-job-1", ("search-1",))]
    assert store.states[("tenant-a", "wf-job-1")].metadata["idempotency_key"] == "wf-key-1"


def test_workforce_post_rejects_foreign_workflow_job_id_without_executor() -> None:
    store = MemoryWorkflowJobStore()
    store.states[("tenant-a", "wf-foreign")] = WorkflowJobState(
        job_id="wf-foreign",
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
        metadata={},
    )
    client, _store, executor = _app(store=store)

    response = client.post(
        "/v1/agents/workforce",
        json={
            "collection": "docs",
            "job_id": "wf-foreign",
            "tasks": [{"task_id": "search-1", "task_type": "search", "objective": "Do not run"}],
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": "wf-foreign",
        "workflow_name": "other_workflow",
    }
    assert executor.calls == 0
    assert store.states[("tenant-a", "wf-foreign")].workflow_name == "other_workflow"


def test_workforce_get_is_read_only_and_post_resume_skips_completed_tasks() -> None:
    executor = FakeExecutor(fail_task_once="s2")
    client, store, _ = _app(executor=executor)

    first = client.post(
        "/v1/agents/workforce",
        json={
            "collection": "docs",
            "job_id": "wf-job-resume",
            "tasks": [
                {"task_id": "s1", "task_type": "search", "objective": "Keep me"},
                {"task_id": "s2", "task_type": "search", "objective": "Retry me"},
            ],
        },
    )
    assert first.status_code == 503
    state = store.states[("tenant-a", "wf-job-resume")]
    assert state.status == "failed"
    assert state.metadata["workforce_task_results"]["s1"]["success"] is True
    assert state.metadata["workforce_task_results"]["s2"]["success"] is False

    before_get_calls = executor.calls
    lookup = client.get("/v1/agents/workforce/wf-job-resume")

    assert lookup.status_code == 200
    payload = lookup.json()
    assert payload["job"]["status"] == "failed"
    assert payload["result"]["success"] is False
    assert [item["task_id"] for item in payload["result"]["results"]] == ["s1", "s2"]
    assert executor.calls == before_get_calls

    resumed = client.post("/v1/agents/workforce/wf-job-resume/resume")

    assert resumed.status_code == 200
    payload = resumed.json()
    assert payload["job"]["status"] == "completed"
    assert payload["result"]["success"] is True
    assert [item["task_id"] for item in payload["result"]["results"]] == ["s1", "s2"]
    assert executor.seen == [("wf-job-resume", ("s1", "s2")), ("wf-job-resume", ("s1", "s2"))]


@pytest.mark.parametrize("interrupted", [False, True])
def test_workforce_resume_cannot_reset_spent_time(interrupted: bool) -> None:
    executor = FakeExecutor(fail_task_once="task")
    client, store, _ = _app(executor=executor)
    response = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "spent",
            "tasks": [{"task_id": "task", "task_type": "search", "objective": "Find"}],
        },
    )
    assert response.status_code == 503
    state = store.states[("tenant-a", "spent")]
    if interrupted:
        state.metadata["workforce_started_at"] = (
            datetime.now(UTC) - timedelta(seconds=30)
        ).isoformat()
        state.metadata["workforce_started_elapsed_ms"] = 0
    else:
        state.metadata["workforce_budget_state"]["elapsed_ms"] = (
            _config().rag_runtime_max_latency_ms
        )
    resumed = client.post("/v1/agents/workforce/spent/resume")
    assert resumed.status_code == 503
    assert "latency budget exhausted" in resumed.text
    assert executor.calls == 1


@pytest.mark.parametrize("missing", [None, "llm_calls", "tool_calls", "elapsed_ms"])
def test_workforce_resume_rejects_missing_budget_evidence(missing: str | None) -> None:
    executor = FakeExecutor(fail_task_once="task")
    client, store, _ = _app(executor=executor)
    assert (
        client.post(
            "/v1/agents/workforce",
            json={
                "job_id": "missing-budget",
                "tasks": [{"task_id": "task", "task_type": "search", "objective": "Find"}],
            },
        ).status_code
        == 503
    )
    metadata = store.states[("tenant-a", "missing-budget")].metadata
    if missing is None:
        metadata.pop("workforce_budget_state")
    else:
        metadata["workforce_budget_state"].pop(missing)
    resumed = client.post("/v1/agents/workforce/missing-budget/resume")
    assert resumed.status_code == 503
    assert "durable budget is incomplete" in resumed.text
    assert executor.calls == 1


def test_workforce_rejects_same_job_id_with_different_payload() -> None:
    client, _, _ = _app()
    created = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-conflict",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "Original"}],
        },
    )
    assert created.status_code == 201

    response = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-conflict",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "Changed"}],
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "job_id_conflict"


def test_workforce_rejects_same_idempotency_key_with_different_payload() -> None:
    client, _, _ = _app()
    created = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-key-original",
            "idempotency_key": "wf-key-conflict",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "Original"}],
        },
    )
    assert created.status_code == 201

    response = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-key-changed",
            "idempotency_key": "wf-key-conflict",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "Changed"}],
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "idempotency_key_conflict"


def test_workforce_flag_disabled_rejects_before_execution() -> None:
    client, store, executor = _app(enabled=False)

    response = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-disabled",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "No run"}],
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Workforce API requires rag_agentic_rag_enabled"
    assert executor.calls == 0
    assert ("tenant-a", "wf-disabled") not in store.states


def test_workforce_missing_executor_fails_closed_and_persists_job_state() -> None:
    store = MemoryWorkflowJobStore()
    runner = _workforce_runner(store)

    async def authorize(_request: Any) -> AuthorizedWorkforceContext:
        return AuthorizedWorkforceContext(
            config=_config(True), tenant_id="tenant-a", subject_id="user-a", runner=runner
        )

    app = FastAPI()
    app.include_router(build_workforce_router(authorize))
    client = TestClient(app)

    response = client.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-no-executor",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "No executor"}],
        },
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["job"]["status"] == "failed"
    assert "workforce executor is not configured" in detail["error"]
    assert store.states[("tenant-a", "wf-no-executor")].status == "failed"


def test_workforce_job_lookup_is_tenant_scoped() -> None:
    shared_store = MemoryWorkflowJobStore()
    client_a, _, _ = _app(store=shared_store, tenant_id="tenant-a")
    client_b, _, _ = _app(store=shared_store, tenant_id="tenant-b")
    created = client_a.post(
        "/v1/agents/workforce",
        json={
            "job_id": "wf-tenant-a",
            "tasks": [{"task_id": "s1", "task_type": "search", "objective": "Tenant A"}],
        },
    )
    assert created.status_code == 201

    response = client_b.get("/v1/agents/workforce/wf-tenant-a")

    assert response.status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/v1/agents/workforce",
        "/v1/agents/workforce/{job_id}",
        "/v1/agents/workforce/{job_id}/resume",
    ],
)
def test_workforce_openapi_exposes_v1_contract(path: str) -> None:
    client, _, _ = _app()

    openapi = client.get("/openapi.json").json()

    assert path in openapi["paths"]
