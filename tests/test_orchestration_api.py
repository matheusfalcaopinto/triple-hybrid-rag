from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Awaitable, Coroutine, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.budgeted_provider import LLMGenerationResult, LLMGenerationUsage
from triple_hybrid_rag.agents.orchestration_loop import (
    OrchestrationGap,
    OrchestrationWorkItem,
    _coerce_follow_ups,
)
from triple_hybrid_rag.agents.orchestration_runtime import (
    DurableOrchestrationRuntime,
    _insert_candidate_fact,
)
from triple_hybrid_rag.api.orchestration import (
    ORCHESTRATION_WORKFLOW_NAME,
    AuthorizedOrchestrationContext,
    _context_with_collection,
    _runner_for_context,
    _runtime_for_context,
    build_orchestration_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.types import RetrievalResult, SearchResult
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


class FakeLoopRuntime:
    def __init__(self, *, fail_iteration_once: int | None = None) -> None:
        self.fail_iteration_once = fail_iteration_once
        self.failed: set[int] = set()
        self.calls: list[int] = []

    async def run_iteration(
        self, state: WorkflowJobState, *, iteration_index: int
    ) -> Mapping[str, Any]:
        self.calls.append(iteration_index)
        if iteration_index == self.fail_iteration_once and iteration_index not in self.failed:
            self.failed.add(iteration_index)
            raise RuntimeError(f"forced iteration failure {iteration_index}")
        results = list(state.metadata.get("orchestration_results") or [])
        if len(results) < iteration_index:
            item = {
                "item": {
                    "item_id": f"item-{iteration_index}",
                    "objective": state.payload["objectives"][iteration_index - 1],
                    "tenant_id": state.tenant_id,
                },
                "success": True,
            }
            results.append(item)
            state.metadata["orchestration_results"] = results
            state.metadata["orchestration_queue"] = []
        return {"iteration": iteration_index, "result": results[iteration_index - 1]}


def _runner(store: WorkflowJobStore, *, max_iterations: int = 2) -> LocalDBWorkflowRunner:
    return LocalDBWorkflowRunner(
        job_store=store,
        definitions=[
            WorkflowDefinition(
                name=ORCHESTRATION_WORKFLOW_NAME,
                steps=tuple(
                    WorkflowStep(f"loop_iteration_{index}")
                    for index in range(1, max_iterations + 1)
                ),
            )
        ],
    )


def _config(enabled: bool = True) -> RAGConfig:
    return RAGConfig.model_validate({}).model_copy(update={"rag_loop_enabled": enabled})


def _app(
    *,
    store: MemoryWorkflowJobStore | None = None,
    runtime: FakeLoopRuntime | None = None,
    tenant_id: str = "tenant-a",
    enabled: bool = True,
    prepare_execution: Any | None = None,
) -> tuple[TestClient, MemoryWorkflowJobStore, FakeLoopRuntime]:
    active_store = store or MemoryWorkflowJobStore()
    active_runtime = runtime or FakeLoopRuntime()
    runner = _runner(active_store)

    async def authorize(_request: Any) -> AuthorizedOrchestrationContext:
        return AuthorizedOrchestrationContext(
            config=_config(enabled),
            tenant_id=tenant_id,
            subject_id="user-a",
            runner=runner,
            runtime_factory=lambda **_kwargs: active_runtime,  # type: ignore[arg-type]
        )

    app = FastAPI()
    app.include_router(build_orchestration_router(authorize, prepare_execution=prepare_execution))
    return TestClient(app), active_store, active_runtime


def test_orchestration_loop_post_get_resume_and_stop_are_durable() -> None:
    runtime = FakeLoopRuntime(fail_iteration_once=2)
    client, store, _ = _app(runtime=runtime)

    first = client.post(
        "/v1/agents/loop",
        json={
            "job_id": "loop-job-1",
            "idempotency_key": "loop-key-1",
            "collection": "docs",
            "max_iterations": 2,
            "objectives": ["Verify Alpha", "Verify Beta"],
        },
    )

    assert first.status_code == 503
    failed = store.states[("tenant-a", "loop-job-1")]
    assert failed.status == "failed"
    assert failed.completed_steps == ["loop_iteration_1"]
    assert len(failed.metadata["orchestration_results"]) == 1
    assert runtime.calls == [1, 2]

    before_get = list(runtime.calls)
    lookup = client.get("/v1/agents/loop/loop-job-1")

    assert lookup.status_code == 200
    assert lookup.json()["job"]["status"] == "failed"
    assert runtime.calls == before_get

    resumed = client.post("/v1/agents/loop/loop-job-1/resume")

    assert resumed.status_code == 200
    payload = resumed.json()
    assert payload["job"]["status"] == "completed"
    assert payload["metadata"]["checkpoint_count"] == 2
    assert runtime.calls == [1, 2, 2]

    stopped = client.post("/v1/agents/loop/loop-job-1/stop")

    assert stopped.status_code == 200
    assert stopped.json()["job"]["status"] == "completed"
    assert stopped.json()["reason"] == "already_completed"


def _stale_loop_status() -> dict[str, Any]:
    return {
        "state": "running",
        "iteration_count": 1,
        "processed_count": 1,
        "queued_followups": 0,
        "queue_depth": 0,
        "stop_requested": False,
        "last_error": None,
    }


def _terminal_loop_state(*, job_id: str, status: str, error: str | None = None) -> WorkflowJobState:
    return WorkflowJobState(
        job_id=job_id,
        tenant_id="tenant-a",
        workflow_name=ORCHESTRATION_WORKFLOW_NAME,
        status=status,
        completed_steps=["loop_iteration_1"],
        payload={
            "tenant_id": "tenant-a",
            "subject_id": "user-a",
            "collection": "docs",
            "objectives": ["Verify Alpha"],
            "max_iterations": 1,
        },
        metadata={
            "subject_id": "user-a",
            "collection": "docs",
            "orchestration_results": [{"success": status == "completed"}],
            "orchestration_status": _stale_loop_status(),
        },
        error=error,
    )


def test_orchestration_get_and_resume_normalize_completed_stale_loop_status_without_mutation() -> (
    None
):
    client, store, runtime = _app()
    state = _terminal_loop_state(job_id="legacy-completed", status="completed")
    store.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)
    before_metadata = copy.deepcopy(store.states[(state.tenant_id, state.job_id)].metadata)

    lookup = client.get("/v1/agents/loop/legacy-completed")
    resumed = client.post("/v1/agents/loop/legacy-completed/resume")

    assert lookup.status_code == 200
    assert resumed.status_code == 200
    for response in (lookup.json(), resumed.json()):
        assert response["job"]["status"] == "completed"
        assert response["result"]["success"] is True
        assert response["result"]["status"] == {**_stale_loop_status(), "state": "stopped"}
        assert response["metadata"]["checkpoint_count"] == 1
    assert store.states[(state.tenant_id, state.job_id)].metadata == before_metadata
    assert runtime.calls == []


def test_orchestration_get_normalizes_failed_and_cancelled_stale_loop_status() -> None:
    client, store, runtime = _app()
    for workflow_status, error in (("failed", "forced failure"), ("cancelled", None)):
        state = _terminal_loop_state(
            job_id=f"legacy-{workflow_status}",
            status=workflow_status,
            error=error,
        )
        store.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)
        before_metadata = copy.deepcopy(store.states[(state.tenant_id, state.job_id)].metadata)

        response = client.get(f"/v1/agents/loop/legacy-{workflow_status}")

        assert response.status_code == 200
        payload = response.json()
        assert payload["job"]["status"] == workflow_status
        assert payload["result"]["status"] == {**_stale_loop_status(), "state": "stopped"}
        assert payload["error"] == error
        assert store.states[(state.tenant_id, state.job_id)].metadata == before_metadata
    assert runtime.calls == []


def test_orchestration_get_preserves_active_running_loop_status() -> None:
    client, store, _ = _app()
    state = _terminal_loop_state(job_id="active-running", status="running")
    state.completed_steps = []
    store.states[(state.tenant_id, state.job_id)] = state

    response = client.get("/v1/agents/loop/active-running")

    assert response.status_code == 200
    assert response.json()["job"]["status"] == "running"
    assert response.json()["result"]["status"] == _stale_loop_status()


@pytest.mark.parametrize("workflow_status", ["completed", "cancelled"])
def test_orchestration_resume_terminal_job_skips_execution_preparer(
    workflow_status: str,
) -> None:
    prepare_calls: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepare_calls.append(context.tenant_id)
        raise HTTPException(status_code=503, detail={"reason": "profile_readiness_not_fresh"})

    client, store, runtime = _app(prepare_execution=prepare_execution)
    state = _terminal_loop_state(
        job_id=f"legacy-{workflow_status}-preflight", status=workflow_status
    )
    store.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)

    response = client.post(f"/v1/agents/loop/legacy-{workflow_status}-preflight/resume")

    assert response.status_code == 200
    assert response.json()["job"]["status"] == workflow_status
    assert response.json()["result"]["status"] == {**_stale_loop_status(), "state": "stopped"}
    assert prepare_calls == []
    assert runtime.calls == []


@pytest.mark.parametrize("workflow_status", ["running", "failed"])
def test_orchestration_resume_work_needed_requires_execution_preparer_before_runtime(
    workflow_status: str,
) -> None:
    prepare_calls: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepare_calls.append(context.tenant_id)
        raise HTTPException(status_code=503, detail={"reason": "profile_readiness_not_fresh"})

    client, store, runtime = _app(prepare_execution=prepare_execution)
    state = _terminal_loop_state(job_id=f"{workflow_status}-stale-profile", status=workflow_status)
    if workflow_status == "running":
        state.completed_steps = []
    store.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)

    response = client.post(f"/v1/agents/loop/{workflow_status}-stale-profile/resume")

    assert response.status_code == 503
    assert response.json()["detail"] == {"reason": "profile_readiness_not_fresh"}
    assert prepare_calls == ["tenant-a"]
    assert runtime.calls == []


def test_orchestration_new_submission_requires_execution_preparer_before_runtime() -> None:
    prepare_calls: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepare_calls.append(context.tenant_id)
        raise HTTPException(status_code=503, detail={"reason": "profile_readiness_not_fresh"})

    client, store, runtime = _app(prepare_execution=prepare_execution)

    response = client.post(
        "/v1/agents/loop", json={"job_id": "new-stale-profile", "objectives": ["New"]}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == {"reason": "profile_readiness_not_fresh"}
    assert prepare_calls == ["tenant-a"]
    assert ("tenant-a", "new-stale-profile") not in store.states
    assert runtime.calls == []


def test_orchestration_idempotent_completed_post_skips_execution_preparer() -> None:
    shared_store = MemoryWorkflowJobStore()
    client_a, _, runtime_a = _app(store=shared_store)
    created = client_a.post(
        "/v1/agents/loop",
        json={
            "job_id": "completed-idempotent",
            "idempotency_key": "completed-key",
            "objectives": ["New"],
        },
    )
    assert created.status_code == 201
    assert runtime_a.calls == [1]

    prepare_calls: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepare_calls.append(context.tenant_id)
        raise HTTPException(status_code=503, detail={"reason": "profile_readiness_not_fresh"})

    client_b, _, runtime_b = _app(store=shared_store, prepare_execution=prepare_execution)

    replayed = client_b.post(
        "/v1/agents/loop",
        json={
            "job_id": "completed-idempotent",
            "idempotency_key": "completed-key",
            "objectives": ["New"],
        },
    )

    assert replayed.status_code == 201
    assert replayed.json()["job"]["status"] == "completed"
    assert replayed.json()["metadata"]["checkpoint_count"] == 1
    assert prepare_calls == []
    assert runtime_b.calls == []


def test_orchestration_execution_preparer_keeps_non_general_collection() -> None:
    prepared_collections: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepared_collections.append(context.collection)
        return context

    client, store, runtime = _app(prepare_execution=prepare_execution)

    response = client.post(
        "/v1/agents/loop",
        json={"job_id": "docs-collection", "collection": "docs", "objectives": ["New"]},
    )

    assert response.status_code == 201
    assert prepared_collections == ["docs"]
    state = store.states[("tenant-a", "docs-collection")]
    assert state.payload["collection"] == "docs"
    assert state.metadata["collection"] == "docs"
    assert runtime.calls == [1]


def test_orchestration_execution_preparer_rejects_context_collection_change() -> None:
    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        return _context_with_collection(context, "general")

    client, store, runtime = _app(prepare_execution=prepare_execution)

    response = client.post(
        "/v1/agents/loop",
        json={"job_id": "collection-change", "collection": "docs", "objectives": ["New"]},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Orchestration execution context changed during preparation"
    assert ("tenant-a", "collection-change") not in store.states
    assert runtime.calls == []


def test_orchestration_resume_rejects_prepared_disabled_loop_flag_before_runtime() -> None:
    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        disabled_config = context.config.model_copy(update={"rag_loop_enabled": False})
        return AuthorizedOrchestrationContext(
            config=disabled_config,
            tenant_id=context.tenant_id,
            subject_id=context.subject_id,
            runner=context.runner,
            runtime_factory=context.runtime_factory,
            collection=context.collection,
        )

    client, store, runtime = _app(prepare_execution=prepare_execution)
    state = _terminal_loop_state(job_id="resume-disabled-after-preflight", status="failed")
    store.states[(state.tenant_id, state.job_id)] = copy.deepcopy(state)

    response = client.post("/v1/agents/loop/resume-disabled-after-preflight/resume")

    assert response.status_code == 403
    assert response.json()["detail"] == "Orchestration API requires rag_loop_enabled"
    assert runtime.calls == []


def test_orchestration_foreign_resume_404s_before_execution_preparer() -> None:
    shared_store = MemoryWorkflowJobStore()
    prepare_calls: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepare_calls.append(context.tenant_id)
        raise HTTPException(status_code=503, detail={"reason": "profile_readiness_not_fresh"})

    client_a, _, _ = _app(store=shared_store, tenant_id="tenant-a")
    client_b, _, runtime_b = _app(
        store=shared_store, tenant_id="tenant-b", prepare_execution=prepare_execution
    )
    created = client_a.post(
        "/v1/agents/loop",
        json={"job_id": "tenant-a-only-loop", "objectives": ["Tenant A"]},
    )
    assert created.status_code == 201

    response = client_b.post("/v1/agents/loop/tenant-a-only-loop/resume")

    assert response.status_code == 404
    assert response.json()["detail"] == "Orchestration job not found"
    assert prepare_calls == []
    assert runtime_b.calls == []


def test_orchestration_post_rejects_existing_foreign_workflow_job_id_before_preflight() -> None:
    shared_store = MemoryWorkflowJobStore()
    foreign = WorkflowJobState(
        job_id="foreign-workflow-id",
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
        metadata={"payload_hash": "foreign"},
        status="completed",
    )
    shared_store.states[(foreign.tenant_id, foreign.job_id)] = copy.deepcopy(foreign)
    prepare_calls: list[str] = []

    async def prepare_execution(
        _request: Any, context: AuthorizedOrchestrationContext
    ) -> AuthorizedOrchestrationContext:
        prepare_calls.append(context.tenant_id)
        return context

    client, store, runtime = _app(store=shared_store, prepare_execution=prepare_execution)

    response = client.post(
        "/v1/agents/loop",
        json={"job_id": "foreign-workflow-id", "objectives": ["Should not run"]},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": "foreign-workflow-id",
        "workflow_name": "other_workflow",
    }
    assert prepare_calls == []
    assert runtime.calls == []
    assert store.states[("tenant-a", "foreign-workflow-id")].workflow_name == "other_workflow"


def test_orchestration_loop_rejects_disabled_flag_and_tenant_cross_read() -> None:
    shared_store = MemoryWorkflowJobStore()
    client_a, _, _ = _app(store=shared_store, tenant_id="tenant-a")
    client_b, _, runtime_b = _app(store=shared_store, tenant_id="tenant-b")

    created = client_a.post(
        "/v1/agents/loop",
        json={"job_id": "loop-tenant-a", "objectives": ["Tenant A"]},
    )
    assert created.status_code == 201

    missing = client_b.get("/v1/agents/loop/loop-tenant-a")
    assert missing.status_code == 404
    assert runtime_b.calls == []

    disabled_client, disabled_store, disabled_runtime = _app(enabled=False)
    disabled = disabled_client.post(
        "/v1/agents/loop",
        json={"job_id": "loop-disabled", "objectives": ["No run"]},
    )

    assert disabled.status_code == 403
    assert disabled.json()["detail"] == "Orchestration API requires rag_loop_enabled"
    assert ("tenant-a", "loop-disabled") not in disabled_store.states
    assert disabled_runtime.calls == []


def test_orchestration_loop_rejects_idempotent_payload_conflicts() -> None:
    client, _, _ = _app()
    created = client.post(
        "/v1/agents/loop",
        json={
            "job_id": "loop-original",
            "idempotency_key": "loop-same-key",
            "objectives": ["Original"],
        },
    )
    assert created.status_code == 201

    response = client.post(
        "/v1/agents/loop",
        json={
            "job_id": "loop-changed",
            "idempotency_key": "loop-same-key",
            "objectives": ["Changed"],
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "idempotency_key_conflict"


def test_orchestration_loop_persists_execution_binding_on_submission() -> None:
    client, store, _ = _app()

    response = client.post(
        "/v1/agents/loop",
        json={
            "job_id": "loop-binding",
            "collection": "docs",
            "objectives": ["Bind immediately"],
        },
    )

    assert response.status_code == 201
    state = store.states[("tenant-a", "loop-binding")]
    assert isinstance(state.metadata.get("execution_binding"), str)
    assert len(state.metadata["execution_binding"]) == 64


def test_pending_legacy_loop_without_binding_cannot_adopt_configuration_on_first_attempt() -> None:
    client, store, runtime = _app()
    assert (
        client.post(
            "/v1/agents/loop", json={"job_id": "pending-legacy", "objectives": ["Alpha"]}
        ).status_code
        == 201
    )
    state = store.states[("tenant-a", "pending-legacy")]
    state.status = "pending"
    state.completed_steps.clear()
    state.attempts.clear()
    for key in ("execution_binding", "orchestration_results", "orchestration_budget"):
        state.metadata.pop(key, None)
    calls = list(runtime.calls)
    response = client.post("/v1/agents/loop/pending-legacy/resume")
    assert response.status_code == 503
    assert "execution binding is missing" in response.text
    assert runtime.calls == calls


def test_orchestration_loop_rejects_foreign_tenant_follow_up_before_enqueue() -> None:
    parent = OrchestrationWorkItem(
        item_id="parent-1",
        objective="Parent",
        tenant_id="tenant-a",
        source="test",
    )

    try:
        _coerce_follow_ups([OrchestrationGap("Foreign", tenant_id="tenant-b")], parent)
    except ValueError as exc:
        assert "tenant_id must match" in str(exc)
    else:
        raise AssertionError("expected foreign tenant gap rejection")

    try:
        _coerce_follow_ups(
            [
                OrchestrationWorkItem(
                    item_id="foreign-1",
                    objective="Foreign",
                    tenant_id="tenant-b",
                    source="test",
                )
            ],
            parent,
        )
    except ValueError as exc:
        assert "tenant_id must match" in str(exc)
    else:
        raise AssertionError("expected foreign tenant work item rejection")


class FakeLLMProvider:
    provider_name: str | None
    model: str | None

    def __init__(
        self, *, extractor_output: str | None = None, planner_output: str | None = None
    ) -> None:
        self.provider_name = None
        self.model = None
        self.prompts: list[str] = []
        self.extractor_output = extractor_output
        self.planner_output = planner_output

    async def generate(self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()) -> str:
        self.prompts.append(f"{tenant_id}:{':'.join(context)}:{prompt[:20]}")
        if "Create a compact JSON plan" in prompt:
            return (
                self.planner_output or '{"objective":"Verify Alpha","steps":["retrieve","extract"]}'
            )
        if self.extractor_output is not None:
            return self.extractor_output
        return (
            '{"answer":"Alpha is verified","tenant_id":"attacker",'
            '"collection":"wrong","autopromoted":true,"claims":[{"subject":"Alpha",'
            '"predicate":"status","object_value":"verified","confidence":0.8,'
            '"evidence_ids":["22222222-2222-2222-2222-222222222222"],"evidence":"fake free text"}],"follow_ups":[]}'
        )


class FakeUsageLLMProvider:
    __supports_budget_invocations__ = True

    def __init__(self, *, extractor_output: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.extractor_output = extractor_output

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int,
        json_schema: Mapping[str, object] | None = None,
        invocation_id: str | None = None,
    ) -> LLMGenerationResult:
        self.calls.append(
            {
                "tenant_id": tenant_id,
                "context": tuple(context),
                "max_output_tokens": max_output_tokens,
                "json_schema": json_schema,
                "invocation_id": invocation_id,
            }
        )
        if "Create a compact JSON plan" in prompt:
            text = '{"objective":"Verify Alpha","steps":["retrieve","extract"]}'
        else:
            text = self.extractor_output or (
                '{"answer":"Alpha is verified","claims":[{"subject":"Alpha",'
                '"predicate":"status","object_value":"verified","confidence":0.8,'
                '"evidence_ids":["22222222-2222-2222-2222-222222222222"]}],'
                '"follow_ups":[]}'
            )
        return LLMGenerationResult(
            text=text,
            usage=LLMGenerationUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                model="fake-json-schema",
                provider="fake",
            ),
        )


class FakeRetrievalService:
    requests: list[Any] = []

    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def retrieve(self, request: Any) -> RetrievalResult:
        self.requests.append(request)
        return RetrievalResult(
            query=request.query,
            results=[
                SearchResult(
                    chunk_id=UUID("11111111-1111-1111-1111-111111111111"),
                    occurrence_id=UUID("22222222-2222-2222-2222-222222222222"),
                    document_id=UUID("33333333-3333-3333-3333-333333333333"),
                    text="Alpha is verified in Doc",
                    title="Doc",
                    final_score=0.9,
                    metadata={"source_kind": "document", "citation_id": "ev-alpha"},
                )
            ],
            metadata={"trace_id": "trace-1"},
        )

    async def close(self) -> None:
        return None


class FailingRetrievalService:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def retrieve(self, _request: Any) -> RetrievalResult:
        raise RuntimeError("forced retrieval failure")


class FakeTransaction:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> None:
        self.connection.transaction_events.append("begin")

    async def __aexit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.connection.transaction_events.append("rollback" if exc_type is not None else "commit")


class FakeConnection:
    def __init__(self, *, fail_checkpoint_at: int | None = None) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.transaction_events: list[str] = []
        self.fail_checkpoint_at = fail_checkpoint_at
        self.checkpoint_version = 0
        self.checkpoint_calls = 0
        self.occurrence_rows: dict[tuple[str, str], Mapping[str, Any]] = {
            (
                "tenant-a",
                "22222222-2222-2222-2222-222222222222",
            ): {
                "document_id": "33333333-3333-3333-3333-333333333333",
                "parent_id": "44444444-4444-4444-4444-444444444444",
                "chunk_id": "11111111-1111-1111-1111-111111111111",
            }
        }
        self.child_rows: dict[tuple[str, str], Mapping[str, Any]] = {
            (
                "tenant-a",
                "11111111-1111-1111-1111-111111111111",
            ): {"document_id": "33333333-3333-3333-3333-333333333333"}
        }

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append((sql, args))
        return "INSERT 0 1"

    async def fetchrow(self, sql: str, *args: Any) -> Mapping[str, Any] | None:
        self.calls.append((sql, args))
        normalized_sql = " ".join(sql.lower().split())
        if "from rag_chunk_occurrences" in normalized_sql:
            return self.occurrence_rows.get((str(args[0]), str(args[1])))
        if "from rag_child_chunks" in normalized_sql:
            return self.child_rows.get((str(args[0]), str(args[1])))
        if "from rag_evidence_links" in normalized_sql:
            return None
        if "update rag_workflow_jobs" in normalized_sql:
            self.checkpoint_calls += 1
            if self.fail_checkpoint_at == self.checkpoint_calls:
                return None
        self.checkpoint_version += 1
        return {"checkpoint_version": self.checkpoint_version}

    def transaction(self) -> FakeTransaction:
        return FakeTransaction(self)


class FakeAcquire:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, *_args: Any) -> None:
        return None


class FakePool:
    def __init__(self, *, fail_checkpoint_at: int | None = None) -> None:
        self.connection = FakeConnection(fail_checkpoint_at=fail_checkpoint_at)

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


def test_orchestration_runner_uses_workflow_pool_while_runtime_uses_content_pool() -> None:
    content_pool = object()
    workflow_pool = object()
    factory_calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> DurableOrchestrationRuntime:
        factory_calls.append(kwargs)
        return cast(DurableOrchestrationRuntime, object())

    context = AuthorizedOrchestrationContext(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=content_pool,
        workflow_pool=workflow_pool,
        runtime_factory=factory,
    )

    runner = _runner_for_context(context, max_iterations=1)
    _runtime_for_context(context, None)

    assert cast(Any, runner.job_store).pool._pool is workflow_pool
    assert factory_calls[0]["pool"]._pool is content_pool
    assert factory_calls[0]["workflow_pool"]._pool is workflow_pool


def test_orchestration_collection_context_preserves_workflow_pool() -> None:
    workflow_pool = object()
    context = AuthorizedOrchestrationContext(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=object(),
        workflow_pool=workflow_pool,
    )

    updated = _context_with_collection(context, "docs")

    assert updated.workflow_pool is workflow_pool


def test_orchestration_context_provider_factory_reaches_default_runtime() -> None:
    calls: list[Mapping[str, Any]] = []

    def provider_factory(**kwargs: Any) -> FakeLLMProvider:
        calls.append(kwargs)
        return FakeLLMProvider()

    context = AuthorizedOrchestrationContext(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=FakePool(),
        provider_factory=provider_factory,
    )
    runtime = _runtime_for_context(context, None)

    assert isinstance(runtime.llm_provider, FakeLLMProvider)
    assert calls[0]["config"] is context.config
    assert calls[0]["tenant_id"] == "tenant-a"
    rebound = _context_with_collection(context, "private")
    assert rebound.provider_factory is provider_factory


def test_durable_runtime_uses_llm_retrieval_and_persists_candidate_fact() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = WorkflowJobState(
        job_id="loop-runtime",
        tenant_id="tenant-a",
        workflow_name=ORCHESTRATION_WORKFLOW_NAME,
        payload={
            "tenant_id": "tenant-a",
            "subject_id": "user-a",
            "collection": "docs",
            "objectives": ["Verify Alpha"],
            "initial_queue": [
                {
                    "item_id": "item-1",
                    "objective": "Verify Alpha",
                    "tenant_id": "tenant-a",
                    "source": "test",
                    "metadata": {"collection": "docs"},
                }
            ],
        },
        metadata={},
    )
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    result = _run(runtime.run_iteration(state, iteration_index=1))

    assert result["iteration"] == 1
    assert result["status"]["state"] == "stopped"
    assert len(state.metadata["orchestration_results"]) == 1
    assert state.metadata["orchestration_status"]["state"] == "stopped"
    assert state.metadata["orchestration_status"]["iteration_count"] == 1
    assert FakeRetrievalService.requests[-1].tenant_id == "tenant-a"
    assert FakeRetrievalService.requests[-1].collection == "docs"
    assert FakeRetrievalService.requests[-1].subject.subject_id == "user-a"
    assert any("orchestration_planner" in item for item in llm.prompts)
    assert any("orchestration_extractor" in item for item in llm.prompts)
    candidate_calls = [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    evidence_calls = [
        call for call in pool.connection.calls if "INSERT INTO rag_evidence_links" in call[0]
    ]
    assert len(evidence_calls) == 1
    assert evidence_calls[0][1][12] == "22222222-2222-2222-2222-222222222222"
    assert evidence_calls[0][1][1:4] == (
        "tenant-a",
        "33333333-3333-3333-3333-333333333333",
        "11111111-1111-1111-1111-111111111111",
    )
    assert evidence_calls[0][1][23] == "22222222-2222-2222-2222-222222222222"
    assert evidence_calls[0][1][6] == "Alpha is verified in Doc"
    persisted_metadata = json.loads(candidate_calls[0][1][14])
    assert persisted_metadata["evidence_links"][0]["evidence_id"] == evidence_calls[0][1][12]
    assert persisted_metadata["evidence_links"][0]["occurrence_id"] == evidence_calls[0][1][23]
    assert len(candidate_calls) == 1
    assert candidate_calls[0][1][1] == "tenant-a"
    assert candidate_calls[0][1][2:5] == (
        "33333333-3333-3333-3333-333333333333",
        "11111111-1111-1111-1111-111111111111",
        "22222222-2222-2222-2222-222222222222",
    )
    assert candidate_calls[0][1][5:8] == ("Alpha", "status", "verified")
    extracted = state.metadata["orchestration_results"][0]["extracted"]
    assert extracted["tenant_id"] == "tenant-a"
    assert extracted["collection"] == "docs"
    assert extracted["autopromoted"] is False
    assert extracted["claims"][0]["evidence_ids"] == ["22222222-2222-2222-2222-222222222222"]


def _reviewed_candidate_row() -> dict[str, Any]:
    return {
        "fact_id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "tenant_id": "tenant-a",
        "document_id": "33333333-3333-3333-3333-333333333333",
        "chunk_id": "11111111-1111-1111-1111-111111111111",
        "occurrence_id": "22222222-2222-2222-2222-222222222222",
        "subject": "Alpha",
        "predicate": "status",
        "object_value": "verified",
        "confidence": 0.8,
        "evidence_ids": ["22222222-2222-2222-2222-222222222222", "source-b"],
        "metadata": {
            "evidence": [
                {
                    "evidence_id": "22222222-2222-2222-2222-222222222222",
                    "document_id": "33333333-3333-3333-3333-333333333333",
                    "chunk_id": "11111111-1111-1111-1111-111111111111",
                    "occurrence_id": "22222222-2222-2222-2222-222222222222",
                    "content": "Alpha first source",
                },
                {
                    "evidence_id": "source-b",
                    "document_id": "77777777-7777-7777-7777-777777777777",
                    "chunk_id": "88888888-8888-8888-8888-888888888888",
                    "occurrence_id": "99999999-9999-9999-9999-999999999999",
                    "content": "Alpha second source",
                },
            ]
        },
    }


def test_reviewed_candidates_bind_each_evidence_source_and_share_stable_owner() -> None:
    conn = FakeConnection()
    conn.occurrence_rows[("tenant-a", "99999999-9999-9999-9999-999999999999")] = {
        "document_id": "77777777-7777-7777-7777-777777777777",
        "chunk_id": "88888888-8888-8888-8888-888888888888",
    }
    row = _reviewed_candidate_row()
    _run(_insert_candidate_fact(conn, row))
    _run(_insert_candidate_fact(conn, row | {"fact_id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"}))

    writes = [args for sql, args in conn.calls if "INSERT INTO rag_evidence_links" in sql]
    assert len(writes) == 4
    assert writes[0][1:4] == (
        "tenant-a",
        "33333333-3333-3333-3333-333333333333",
        "11111111-1111-1111-1111-111111111111",
    )
    assert writes[1][1:4] == (
        "tenant-a",
        "77777777-7777-7777-7777-777777777777",
        "88888888-8888-8888-8888-888888888888",
    )
    assert writes[0][6] == "Alpha first source"
    assert writes[1][6] == "Alpha second source"
    assert writes[0][7] == writes[1][7] == "chunk"
    assert writes[0][13] == writes[2][13] == "22222222-2222-2222-2222-222222222222"
    assert (
        writes[1][12:14] == writes[3][12:14] == ("source-b", "99999999-9999-9999-9999-999999999999")
    )


@pytest.mark.parametrize("binding", ["missing_record", "missing_occurrence", "other_tenant"])
def test_reviewed_candidate_rejects_unproven_secondary_evidence_before_writes(binding: str) -> None:
    conn = FakeConnection()
    row = _reviewed_candidate_row()
    if binding == "missing_record":
        row["metadata"]["evidence"].pop()
    elif binding == "other_tenant":
        conn.occurrence_rows[("tenant-b", "99999999-9999-9999-9999-999999999999")] = {
            "document_id": "77777777-7777-7777-7777-777777777777",
            "chunk_id": "88888888-8888-8888-8888-888888888888",
        }
    with pytest.raises(RuntimeError, match="source records|not present for tenant"):
        _run(_insert_candidate_fact(conn, row))
    assert not any("INSERT INTO" in sql for sql, _args in conn.calls)


def test_durable_runtime_rejects_duplicate_fallback_chunk_evidence_ids() -> None:
    class DuplicateChunkRetrievalService(FakeRetrievalService):
        async def retrieve(self, request: Any) -> RetrievalResult:
            return RetrievalResult(
                query=request.query,
                results=[
                    SearchResult(
                        chunk_id=UUID("11111111-1111-1111-1111-111111111111"),
                        document_id=UUID("33333333-3333-3333-3333-333333333333"),
                        text="Alpha first source",
                        title="Doc A",
                        final_score=0.9,
                        metadata={"source_kind": "document"},
                    ),
                    SearchResult(
                        chunk_id=UUID("11111111-1111-1111-1111-111111111111"),
                        document_id=UUID("55555555-5555-5555-5555-555555555555"),
                        text="Alpha second source",
                        title="Doc B",
                        final_score=0.8,
                        metadata={"source_kind": "document"},
                    ),
                ],
                metadata={"trace_id": "trace-duplicate-chunk"},
            )

    llm = FakeLLMProvider(
        extractor_output=(
            '{"answer":"Alpha is verified","claims":[{"subject":"Alpha",'
            '"predicate":"status","object_value":"verified","confidence":0.8,'
            '"evidence_ids":["11111111-1111-1111-1111-111111111111"]}],'
            '"follow_ups":[]}'
        )
    )
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=DuplicateChunkRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "duplicate evidence_ids" in str(exc)
        assert "11111111-1111-1111-1111-111111111111" in str(exc)
    else:
        raise AssertionError("expected duplicate fallback chunk evidence rejection")

    assert not [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_rejects_duplicate_occurrence_evidence_ids() -> None:
    class DuplicateOccurrenceRetrievalService(FakeRetrievalService):
        async def retrieve(self, request: Any) -> RetrievalResult:
            return RetrievalResult(
                query=request.query,
                results=[
                    SearchResult(
                        chunk_id=UUID("11111111-1111-1111-1111-111111111111"),
                        occurrence_id=UUID("22222222-2222-2222-2222-222222222222"),
                        document_id=UUID("33333333-3333-3333-3333-333333333333"),
                        text="Alpha first occurrence hit",
                        title="Doc A",
                        final_score=0.9,
                        metadata={"source_kind": "document"},
                    ),
                    SearchResult(
                        chunk_id=UUID("66666666-6666-6666-6666-666666666666"),
                        occurrence_id=UUID("22222222-2222-2222-2222-222222222222"),
                        document_id=UUID("33333333-3333-3333-3333-333333333333"),
                        text="Alpha duplicate occurrence hit",
                        title="Doc A repeated",
                        final_score=0.8,
                        metadata={"source_kind": "document"},
                    ),
                ],
                metadata={"trace_id": "trace-duplicate-occurrence"},
            )

    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=DuplicateOccurrenceRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "duplicate evidence_ids" in str(exc)
        assert "22222222-2222-2222-2222-222222222222" in str(exc)
    else:
        raise AssertionError("expected duplicate occurrence evidence rejection")

    assert not [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_accepts_unique_evidence_records_unchanged() -> None:
    class UniqueEvidenceRetrievalService(FakeRetrievalService):
        async def retrieve(self, request: Any) -> RetrievalResult:
            return RetrievalResult(
                query=request.query,
                results=[
                    SearchResult(
                        chunk_id=UUID("11111111-1111-1111-1111-111111111111"),
                        occurrence_id=UUID("22222222-2222-2222-2222-222222222222"),
                        document_id=UUID("33333333-3333-3333-3333-333333333333"),
                        text="Alpha is verified in Doc A",
                        title="Doc A",
                        final_score=0.9,
                        metadata={"source_kind": "document"},
                    ),
                    SearchResult(
                        chunk_id=UUID("77777777-7777-7777-7777-777777777777"),
                        occurrence_id=UUID("88888888-8888-8888-8888-888888888888"),
                        document_id=UUID("99999999-9999-9999-9999-999999999999"),
                        text="Alpha has independent support",
                        title="Doc B",
                        final_score=0.8,
                        metadata={"source_kind": "document"},
                    ),
                ],
                metadata={"trace_id": "trace-unique"},
            )

    llm = FakeLLMProvider()
    pool = FakePool()
    pool.connection.occurrence_rows[
        (
            "tenant-a",
            "88888888-8888-8888-8888-888888888888",
        )
    ] = {
        "document_id": "99999999-9999-9999-9999-999999999999",
        "parent_id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "chunk_id": "77777777-7777-7777-7777-777777777777",
    }
    pool.connection.child_rows[
        (
            "tenant-a",
            "77777777-7777-7777-7777-777777777777",
        )
    ] = {"document_id": "99999999-9999-9999-9999-999999999999"}
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=UniqueEvidenceRetrievalService,
    )

    _run(runtime.run_iteration(state, iteration_index=1))

    candidate_calls = [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert len(candidate_calls) == 1
    extracted = state.metadata["orchestration_results"][0]["extracted"]
    assert extracted["claims"][0]["evidence_ids"] == ["22222222-2222-2222-2222-222222222222"]


def test_durable_runtime_resolves_occurrence_to_child_chunk_before_candidate_insert() -> None:
    class ParentChunkRetrievalService(FakeRetrievalService):
        async def retrieve(self, request: Any) -> RetrievalResult:
            return RetrievalResult(
                query=request.query,
                results=[
                    SearchResult(
                        chunk_id=UUID("44444444-4444-4444-4444-444444444444"),
                        occurrence_id=UUID("22222222-2222-2222-2222-222222222222"),
                        document_id=UUID("33333333-3333-3333-3333-333333333333"),
                        text="Alpha is verified in Doc",
                        title="Doc",
                        final_score=0.9,
                        metadata={"source_kind": "document"},
                    )
                ],
                metadata={"trace_id": "trace-1"},
            )

    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=ParentChunkRetrievalService,
    )

    _run(runtime.run_iteration(state, iteration_index=1))

    candidate_calls = [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert len(candidate_calls) == 1
    assert candidate_calls[0][1][2:5] == (
        "33333333-3333-3333-3333-333333333333",
        "11111111-1111-1111-1111-111111111111",
        "22222222-2222-2222-2222-222222222222",
    )
    metadata = json.loads(candidate_calls[0][1][14])
    assert metadata["retrieval_chunk_id"] == "44444444-4444-4444-4444-444444444444"


def test_durable_runtime_candidate_identity_uses_configured_ollama_model() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True).model_copy(
            update={"rag_llm_provider": "ollama", "rag_ollama_model": "qwen2.5:1.5b"}
        ),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    result = _run(runtime.run_iteration(state, iteration_index=1))

    plan_metadata = result["result"]["plan"]["metadata"]
    assert plan_metadata["provider"] == "ollama"
    assert plan_metadata["model"] == "qwen2.5:1.5b"
    extracted_metadata = state.metadata["orchestration_results"][0]["extracted"]["metadata"]
    assert extracted_metadata["provider"] == "ollama"
    assert extracted_metadata["model_id"] == "qwen2.5:1.5b"
    candidate_calls = [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert candidate_calls[0][1][9:11] == ("qwen2.5:1.5b", "ollama")


def test_durable_runtime_candidate_identity_prefers_instantiated_provider_profile() -> None:
    llm = FakeLLMProvider()
    llm.provider_name = "ollama-profile"
    llm.model = "profile-qwen"
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True).model_copy(
            update={"rag_llm_provider": "ollama", "rag_ollama_model": "qwen2.5:1.5b"}
        ),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    result = _run(runtime.run_iteration(state, iteration_index=1))

    plan_metadata = result["result"]["plan"]["metadata"]
    assert plan_metadata["provider"] == "ollama-profile"
    assert plan_metadata["model"] == "profile-qwen"
    candidate_calls = [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert candidate_calls[0][1][9:11] == ("profile-qwen", "ollama-profile")


def test_durable_runtime_rejects_candidate_occurrence_missing_from_tenant() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    pool.connection.occurrence_rows.clear()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "occurrence_id is not present for tenant" in str(exc)
    else:
        raise AssertionError("expected missing occurrence rejection")

    assert not [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_does_not_checkpoint_failed_iteration() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = WorkflowJobState(
        job_id="loop-runtime-failure",
        tenant_id="tenant-a",
        workflow_name=ORCHESTRATION_WORKFLOW_NAME,
        payload={
            "tenant_id": "tenant-a",
            "subject_id": "user-a",
            "collection": "docs",
            "objectives": ["Verify Alpha"],
            "initial_queue": [
                {
                    "item_id": "item-1",
                    "objective": "Verify Alpha",
                    "tenant_id": "tenant-a",
                    "source": "test",
                    "metadata": {},
                }
            ],
        },
        metadata={},
    )
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FailingRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "forced retrieval failure" in str(exc)
    else:
        raise AssertionError("expected retrieval failure")

    assert state.metadata.get("orchestration_results") is None


def _runtime_state(
    *, collection: str = "docs", metadata: Mapping[str, Any] | None = None
) -> WorkflowJobState:
    return WorkflowJobState(
        job_id="loop-runtime-extra",
        tenant_id="tenant-a",
        workflow_name=ORCHESTRATION_WORKFLOW_NAME,
        payload={
            "tenant_id": "tenant-a",
            "subject_id": "user-a",
            "collection": collection,
            "objectives": ["Verify Alpha"],
            "initial_queue": [
                {
                    "item_id": "item-1",
                    "objective": "Verify Alpha",
                    "tenant_id": "tenant-a",
                    "source": "test",
                    "metadata": {"collection": collection},
                }
            ],
        },
        metadata=dict(metadata or {}),
    )


def test_durable_runtime_rejects_resumed_state_without_execution_binding() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    state.attempts["loop_iteration_1"] = 2
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "execution binding is required for resume" in str(exc)
    else:
        raise AssertionError("expected missing binding resume rejection")

    assert llm.prompts == []
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_rejects_invalid_extractor_output_without_checkpoint() -> None:
    llm = FakeLLMProvider(
        extractor_output=(
            '{"answer":"bad","claims":[{"subject":"Alpha","predicate":"status",'
            '"object_value":"verified","confidence":0.8,"evidence_ids":["made-up"]}]}'
        )
    )
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "unknown evidence_ids" in str(exc)
    else:
        raise AssertionError("expected evidence binding failure")

    assert state.metadata.get("orchestration_results") is None
    assert not [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]


def test_durable_runtime_requests_json_schema_for_planner_and_extractor() -> None:
    llm = FakeUsageLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True).model_copy(update={"rag_runtime_max_agent_steps": 4}),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    result = _run(runtime.run_iteration(state, iteration_index=1))

    assert result["result"]["write_result"]["metadata"]["candidate_fact_ids"]
    assert len(llm.calls) == 2
    planner_call, extractor_call = llm.calls
    planner_schema = planner_call["json_schema"]
    extractor_schema = extractor_call["json_schema"]
    assert isinstance(planner_schema, Mapping)
    assert isinstance(extractor_schema, Mapping)
    assert "anyOf" not in json.dumps(planner_schema)
    assert planner_schema["properties"]["steps"]["maxItems"] == 4  # type: ignore[index]
    assert planner_schema["properties"]["steps"]["items"]["type"] == "string"  # type: ignore[index]
    claim_schema = extractor_schema["properties"]["claims"]["items"]  # type: ignore[index]
    confidence_schema = claim_schema["properties"]["confidence"]
    assert confidence_schema == {"type": "number", "minimum": 0, "maximum": 1}
    evidence_schema = claim_schema["properties"]["evidence_ids"]["items"]
    assert evidence_schema["enum"] == ["22222222-2222-2222-2222-222222222222"]
    assert planner_call["invocation_id"]
    assert extractor_call["invocation_id"]


def test_durable_runtime_rejects_structured_extractor_string_confidence() -> None:
    llm = FakeUsageLLMProvider(
        extractor_output=(
            '{"answer":"bad","claims":[{"subject":"Alpha","predicate":"status",'
            '"object_value":"verified","confidence":"0.8",'
            '"evidence_ids":["22222222-2222-2222-2222-222222222222"]}],'
            '"follow_ups":[]}'
        )
    )
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "json_schema" in str(exc) or "structured output" in str(exc)
    else:
        raise AssertionError("expected structured confidence validation failure")

    assert len(llm.calls) == 2
    assert state.metadata.get("orchestration_results") is None
    assert not [
        call for call in pool.connection.calls if "INSERT INTO rag_candidate_facts" in call[0]
    ]


def test_durable_runtime_rejects_usage_provider_without_schema_before_budget_charge() -> None:
    class UsageWithoutSchemaProvider:
        async def generate_with_usage(
            self,
            prompt: str,
            *,
            tenant_id: str,
            context: Sequence[str] = (),
            max_output_tokens: int,
        ) -> LLMGenerationResult:
            raise AssertionError("provider should not be called without json_schema support")

        async def generate(
            self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()
        ) -> str:
            raise AssertionError("legacy fallback should not mask unsupported structured usage")

    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, UsageWithoutSchemaProvider()),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "does not accept json_schema" in str(exc)
    else:
        raise AssertionError("expected structured provider capability failure")

    assert state.metadata.get("orchestration_budget") is None
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_accepts_documented_object_planner_steps_from_local_model() -> None:
    FakeRetrievalService.requests.clear()
    llm = FakeLLMProvider(
        planner_output=(
            '{"objective":"Verify Alpha","steps":['
            '{"step":"retrieve evidence"},'
            '{"description":"extract grounded claims"},'
            '{"action":"write candidate facts"},'
            '{"query":"identify follow ups"}'
            "]}"
        )
    )
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    result = _run(runtime.run_iteration(state, iteration_index=1))

    plan = result["result"]["plan"]
    assert plan["steps"] == [
        "retrieve evidence",
        "extract grounded claims",
        "write candidate facts",
        "identify follow ups",
    ]
    assert FakeRetrievalService.requests


def test_durable_runtime_rejects_undocumented_object_planner_steps() -> None:
    FakeRetrievalService.requests.clear()
    llm = FakeLLMProvider(planner_output='{"objective":"Verify Alpha","steps":[{"title":"bad"}]}')
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "object steps must include" in str(exc)
    else:
        raise AssertionError("expected planner validation failure")

    assert FakeRetrievalService.requests == []


def test_durable_runtime_rejects_invalid_planner_output_without_default_plan() -> None:
    FakeRetrievalService.requests.clear()
    llm = FakeLLMProvider(planner_output='{"objective":{"bad":true},"steps":["retrieve"]}')
    pool = FakePool()
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "planner objective must be a string" in str(exc)
    else:
        raise AssertionError("expected planner validation failure")

    assert len(llm.prompts) == 1
    assert FakeRetrievalService.requests == []
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_passes_stable_provider_invocation_id_when_supported() -> None:
    pool = FakePool()
    state = _runtime_state()
    seen: list[str | None] = []

    class InvocationAwareProvider:
        __supports_budget_invocations__ = True

        async def generate(
            self,
            prompt: str,
            *,
            tenant_id: str,
            context: Sequence[str] = (),
            invocation_id: str | None = None,
        ) -> str:
            seen.append(invocation_id)
            active = state.metadata["orchestration_budget"]["active_operation"]
            assert active["invocation_id"] == invocation_id
            assert active["context"] == list(context[:3])
            assert tenant_id == "tenant-a"
            return '{"objective":"Verify Alpha","steps":["retrieve","extract"]}'

    runtime = DurableOrchestrationRuntime(
        config=_config(True).model_copy(update={"rag_runtime_max_llm_calls": 3}),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, InvocationAwareProvider()),
        retrieval_service_factory=FakeRetrievalService,
    )
    state.metadata["execution_binding"] = runtime.binding
    runtime._active_state = state

    first = asyncio.run(
        runtime._generate(
            "Create a compact JSON plan",
            context=("orchestration_planner", "docs", state.job_id),
        )
    )
    second = asyncio.run(
        runtime._generate(
            "Create a compact JSON plan",
            context=("orchestration_planner", "docs", state.job_id),
        )
    )

    assert first == second
    assert seen[0] is not None
    assert seen == [seen[0], seen[0]]
    assert "active_operation" not in state.metadata["orchestration_budget"]


def test_durable_runtime_charges_interrupted_active_provider_operation_on_resume() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    config = _config(True).model_copy(update={"rag_runtime_max_latency_ms": 50})
    runtime = DurableOrchestrationRuntime(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )
    state.metadata["execution_binding"] = runtime.binding
    state.metadata["orchestration_budget"] = {
        "binding": runtime.binding,
        "tenant_id": "tenant-a",
        "subject_id": "user-a",
        "collection": "docs",
        "llm_calls": 0,
        "api_calls": 0,
        "latency_ms": 0.0,
        "budget_exhausted": False,
        "exhaustion_reasons": [],
        "active_operation": {
            "kind": "llm",
            "context": ["orchestration_planner", "docs", state.job_id],
            "started_at": (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
            "started_elapsed_ms": 0,
        },
    }

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "elapsed budget exhausted" in str(exc)
    else:
        raise AssertionError("expected interrupted budget failure")

    budget = state.metadata["orchestration_budget"]
    assert budget["latency_ms"] >= 50
    assert budget["budget_exhausted"] is True
    assert "latency_budget_exhausted" in budget["exhaustion_reasons"]
    assert "active_operation" not in budget
    assert llm.prompts == []
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_persists_budget_before_provider_and_blocks_replay() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state()
    config = _config(True).model_copy(update={"rag_runtime_max_llm_calls": 1})
    runtime = DurableOrchestrationRuntime(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "LLM call budget exhausted" in str(exc)
    else:
        raise AssertionError("expected budget failure")

    assert len(llm.prompts) == 1
    assert state.metadata["orchestration_budget"]["llm_calls"] == 1
    assert (
        "llm_call_budget_exhausted" in state.metadata["orchestration_budget"]["exhaustion_reasons"]
    )
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_candidate_and_checkpoint_share_transaction_boundary() -> None:
    llm = FakeLLMProvider()
    pool = FakePool(fail_checkpoint_at=5)
    state = _runtime_state()
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "checkpoint failed" in str(exc)
    else:
        raise AssertionError("expected checkpoint failure")

    assert pool.connection.transaction_events[-1] == "rollback"
    assert state.metadata.get("orchestration_results") is None


def test_durable_runtime_rejects_scope_mismatch_before_provider_call() -> None:
    llm = FakeLLMProvider()
    pool = FakePool()
    state = _runtime_state(collection="other")
    runtime = DurableOrchestrationRuntime(
        config=_config(True),
        tenant_id="tenant-a",
        subject_id="user-a",
        collection="docs",
        pool=pool,
        llm_provider=cast(Any, llm),
        retrieval_service_factory=FakeRetrievalService,
    )

    try:
        _run(runtime.run_iteration(state, iteration_index=1))
    except RuntimeError as exc:
        assert "scope mismatch" in str(exc)
    else:
        raise AssertionError("expected scope mismatch")

    assert llm.prompts == []


def _run(awaitable: Awaitable[Mapping[str, Any]]) -> Mapping[str, Any]:
    return asyncio.run(cast(Coroutine[Any, Any, Mapping[str, Any]], awaitable))
