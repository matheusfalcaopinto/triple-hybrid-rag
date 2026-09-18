from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.adversarial import AdversarialPhase, AdversarialPhaseOutput
from triple_hybrid_rag.agents.adversarial_runtime import (
    AdversarialPhaseCheckpoint,
    AdversarialRuntimeRequest,
)
from triple_hybrid_rag.api.adversarial import (
    ADVERSARIAL_WORKFLOW_NAME,
    AuthorizedAdversarialContext,
    _runner_for_context,
    build_adversarial_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.workflows import LocalDBWorkflowRunner, WorkflowJobState, WorkflowJobStore


class MemoryWorkflowJobStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.states: dict[tuple[str, str], WorkflowJobState] = {}

    async def get(self, job_id: str, *, tenant_id: str | None = None) -> WorkflowJobState | None:
        if tenant_id is not None:
            return self.states.get((tenant_id, job_id))
        for (_tenant, stored_job_id), state in self.states.items():
            if stored_job_id == job_id:
                return state
        return None

    async def save(self, state: WorkflowJobState) -> None:
        self.states[(state.tenant_id, state.job_id)] = state

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        for (stored_tenant, _job_id), state in self.states.items():
            if (
                stored_tenant == tenant_id
                and state.workflow_name == workflow_name
                and state.metadata.get("idempotency_key") == idempotency_key
            ):
                return state
        return None

    async def claim_or_get_by_idempotency_key(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str,
    ) -> WorkflowJobState:
        existing = await self.find_by_idempotency_key(
            tenant_id=state.tenant_id,
            workflow_name=state.workflow_name,
            idempotency_key=idempotency_key,
        )
        if existing is not None:
            existing.claimed_existing = True
            return existing
        state.metadata["idempotency_key"] = idempotency_key
        await self.save(state)
        return state


class PhasedExecutor:
    def __init__(self, *, fail_phase_once: AdversarialPhase | None = None) -> None:
        self.fail_phase_once = fail_phase_once
        self.failed = False
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    async def run_phase(
        self,
        phase: AdversarialPhase,
        request: AdversarialRuntimeRequest,
        *,
        previous_checkpoints: Sequence[AdversarialPhaseCheckpoint] = (),
        run_id: str,
    ) -> AdversarialPhaseOutput:
        del run_id
        self.calls.append(
            (
                request.tenant_id,
                phase.value,
                tuple(item.phase.value for item in previous_checkpoints),
            )
        )
        if self.fail_phase_once is phase and not self.failed:
            self.failed = True
            raise RuntimeError("synthetic phase interruption")
        metadata: dict[str, Any] = {"tenant_id": request.tenant_id}
        if phase is AdversarialPhase.PRESENT:
            metadata["claims"] = [{"text": "claim", "evidence_ids": ["ev-1"]}]
            metadata["evidence"] = [{"evidence_id": "ev-1", "tenant_id": request.tenant_id}]
        if phase is AdversarialPhase.CHALLENGE:
            metadata["counterarguments"] = ["counter"]
        return AdversarialPhaseOutput(
            phase=phase,
            role=phase.value,
            input=previous_checkpoints[-1].content if previous_checkpoints else request.query,
            content=f"{phase.value}:{request.query}",
            metadata=metadata,
        )


def _config(enabled: bool = True) -> RAGConfig:
    return RAGConfig.model_validate(
        {"rag_adversarial_synthesis_enabled": enabled, "rag_runtime_max_llm_calls": 8}
    )


def _runner(store: WorkflowJobStore) -> LocalDBWorkflowRunner:
    from triple_hybrid_rag.api.adversarial import _workflow_definition

    return LocalDBWorkflowRunner(job_store=store, definitions=[_workflow_definition()])


def _app(
    *,
    tenant_id: str = "tenant-a",
    store: MemoryWorkflowJobStore | None = None,
    executor: PhasedExecutor | None = None,
    enabled: bool = True,
    config: RAGConfig | None = None,
) -> tuple[TestClient, MemoryWorkflowJobStore, PhasedExecutor]:
    active_store = store or MemoryWorkflowJobStore()
    active_executor = executor or PhasedExecutor()

    async def authorize(_request: object) -> AuthorizedAdversarialContext:
        return AuthorizedAdversarialContext(
            config=config or _config(enabled),
            tenant_id=tenant_id,
            subject_id="user-1",
            runner=_runner(active_store),
            executor=active_executor,
        )

    app = FastAPI()
    app.include_router(build_adversarial_router(authorize))
    return TestClient(app), active_store, active_executor


def test_adversarial_failed_attempts_consume_durable_budget_on_resume() -> None:
    config = _config().model_copy(update={"rag_runtime_max_llm_calls": 2})
    executor = PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE)
    client, store, _ = _app(config=config, executor=executor)
    response = client.post("/v1/agents/adversarial", json={"query": "Alpha", "job_id": "limited"})
    assert response.status_code == 503
    assert store.states[("tenant-a", "limited")].metadata["adversarial_phase_calls"] == 2
    resumed = client.post("/v1/agents/adversarial/limited/resume")
    assert resumed.status_code == 503
    assert "budget exhausted" in resumed.json()["detail"]["error"]
    assert [call[1] for call in executor.calls] == ["present", "challenge"]


def test_adversarial_post_rejects_foreign_workflow_job_id_without_executor() -> None:
    store = MemoryWorkflowJobStore()
    store.states[("tenant-a", "adv-foreign")] = WorkflowJobState(
        job_id="adv-foreign",
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
        metadata={},
    )
    client, _store, executor = _app(store=store)

    response = client.post(
        "/v1/agents/adversarial",
        json={"query": "Should not run", "job_id": "adv-foreign"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": "adv-foreign",
        "workflow_name": "other_workflow",
    }
    assert executor.calls == []
    assert store.states[("tenant-a", "adv-foreign")].workflow_name == "other_workflow"


@pytest.mark.parametrize("missing", ["adversarial_phase_calls", "adversarial_elapsed_ms"])
def test_adversarial_resume_rejects_missing_budget_evidence(missing: str) -> None:
    executor = PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE)
    client, store, _ = _app(executor=executor)
    assert (
        client.post(
            "/v1/agents/adversarial", json={"query": "Alpha", "job_id": "missing-budget"}
        ).status_code
        == 503
    )
    store.states[("tenant-a", "missing-budget")].metadata.pop(missing)
    calls = list(executor.calls)
    resumed = client.post("/v1/agents/adversarial/missing-budget/resume")
    assert resumed.status_code == 503
    assert "durable budget is incomplete" in resumed.text
    assert executor.calls == calls


def test_adversarial_resume_rejects_changed_effective_configuration() -> None:
    client, store, _ = _app(executor=PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE))
    response = client.post(
        "/v1/agents/adversarial", json={"query": "Alpha", "job_id": "configured"}
    )
    assert response.status_code == 503
    new_config = _config().model_copy(update={"rag_ollama_model": "different-model"})
    resumed, _, executor = _app(store=store, config=new_config)
    result = resumed.post("/v1/agents/adversarial/configured/resume")
    assert result.status_code == 503
    assert "configuration changed" in result.json()["detail"]["error"]
    assert executor.calls == []


def test_adversarial_recovers_checkpoint_saved_before_workflow_step_marker() -> None:
    client, store, _ = _app(executor=PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE))
    response = client.post(
        "/v1/agents/adversarial", json={"query": "Alpha", "job_id": "crash-window"}
    )
    assert response.status_code == 503
    state = store.states[("tenant-a", "crash-window")]
    assert len(state.metadata["adversarial_checkpoints"]) == 1
    state.completed_steps.clear()
    resumed, _, executor = _app(store=store)
    result = resumed.post("/v1/agents/adversarial/crash-window/resume")
    assert result.status_code == 200, result.text
    assert [call[1] for call in executor.calls] == ["challenge", "bridge", "synthesize"]
    assert state.metadata["adversarial_phase_calls"] == 5


def test_legacy_unbound_job_cannot_infer_its_original_configuration_on_resume() -> None:
    client, store, _ = _app(executor=PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE))
    client.post("/v1/agents/adversarial", json={"query": "Alpha", "job_id": "legacy"})
    state = store.states[("tenant-a", "legacy")]
    state.metadata.pop("configuration_fingerprint")
    resumed, _, executor = _app(store=store)
    result = resumed.post("/v1/agents/adversarial/legacy/resume")
    assert result.status_code == 503
    assert "no configuration binding" in result.json()["detail"]["error"]
    assert executor.calls == []


def test_adversarial_runner_uses_workflow_pool_without_replacing_content_pool() -> None:
    content_pool = object()
    workflow_pool = object()
    context = AuthorizedAdversarialContext(
        config=_config(),
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=content_pool,
        workflow_pool=workflow_pool,
    )

    runner = _runner_for_context(context)

    assert cast(Any, runner.job_store).pool is workflow_pool


def test_adversarial_factory_internal_typeerror_is_not_retried() -> None:
    from triple_hybrid_rag.api.adversarial import _executor_for_context

    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise TypeError("internal factory bug")

    context = AuthorizedAdversarialContext(
        config=_config(), tenant_id="tenant-a", subject_id="user-1", executor_factory=factory
    )
    with pytest.raises(TypeError, match="internal factory bug"):
        _executor_for_context(context, None)
    assert len(calls) == 1 and calls[0]["subject_id"] == "user-1"


def test_adversarial_post_get_and_idempotency_conflict_contract() -> None:
    client, _store, executor = _app()

    created = client.post(
        "/v1/agents/adversarial",
        json={
            "query": "Explain alpha",
            "collection": "docs",
            "job_id": "adv-1",
            "idempotency_key": "idem-1",
        },
    )

    assert created.status_code == 201
    payload = created.json()
    assert payload["job"]["workflow_name"] == ADVERSARIAL_WORKFLOW_NAME
    assert payload["job"]["status"] == "completed"
    assert payload["result"]["answer"] == "synthesize:Explain alpha"
    assert payload["result"]["claims"] == [
        {"text": "claim", "evidence_ids": ["ev-1"], "phase": "present"}
    ]
    assert payload["result"]["counterarguments"] == [{"phase": "challenge", "text": "counter"}]
    assert payload["result"]["metadata"]["verified"] is False
    assert [call[1] for call in executor.calls] == ["present", "challenge", "bridge", "synthesize"]

    calls_before_get = list(executor.calls)
    read = client.get("/v1/agents/adversarial/adv-1")
    assert read.status_code == 200
    assert executor.calls == calls_before_get

    conflict = client.post(
        "/v1/agents/adversarial",
        json={
            "query": "Different alpha",
            "collection": "docs",
            "job_id": "adv-2",
            "idempotency_key": "idem-1",
        },
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["reason"] == "idempotency_key_conflict"


def test_adversarial_resume_skips_completed_phase_after_interruption() -> None:
    store = MemoryWorkflowJobStore()
    failing = PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE)
    client, _store, _executor = _app(store=store, executor=failing)

    first = client.post(
        "/v1/agents/adversarial",
        json={"query": "Resume alpha", "collection": "docs", "job_id": "adv-resume"},
    )

    assert first.status_code == 503
    detail = first.json()["detail"]
    assert detail["job"]["status"] == "failed"
    assert detail["metadata"]["checkpoint_count"] == 1
    assert [call[1] for call in failing.calls] == ["present", "challenge"]

    resumed_executor = PhasedExecutor()
    resumed_client, _store, _executor = _app(store=store, executor=resumed_executor)
    resumed = resumed_client.post("/v1/agents/adversarial/adv-resume/resume")

    assert resumed.status_code == 200
    assert resumed.json()["job"]["status"] == "completed"
    assert [call[1] for call in resumed_executor.calls] == ["challenge", "bridge", "synthesize"]
    assert resumed.json()["metadata"]["checkpoint_count"] == 4


def test_adversarial_tenant_context_is_server_resolved() -> None:
    store = MemoryWorkflowJobStore()
    client_a, _store, _executor = _app(tenant_id="tenant-a", store=store)
    client_b, _store, _executor_b = _app(tenant_id="tenant-b", store=store)

    created = client_a.post(
        "/v1/agents/adversarial",
        json={"query": "Tenant alpha", "collection": "docs", "job_id": "adv-tenant"},
    )
    assert created.status_code == 201

    missing = client_b.get("/v1/agents/adversarial/adv-tenant")
    assert missing.status_code == 404


def test_adversarial_hard_interruption_cannot_renew_elapsed_budget() -> None:
    executor = PhasedExecutor(fail_phase_once=AdversarialPhase.CHALLENGE)
    client, store, _ = _app(executor=executor)
    response = client.post(
        "/v1/agents/adversarial",
        json={"query": "Interrupted run", "job_id": "spent"},
    )
    assert response.status_code == 503
    state = store.states[("tenant-a", "spent")]
    state.metadata["adversarial_started_at"] = (
        datetime.now(UTC) - timedelta(seconds=30)
    ).isoformat()
    state.metadata["adversarial_started_elapsed_ms"] = 0
    calls = list(executor.calls)
    resumed = client.post("/v1/agents/adversarial/spent/resume")
    assert resumed.status_code == 503
    assert "latency budget exhausted" in resumed.text
    assert executor.calls == calls


def test_adversarial_disabled_flag_blocks_execution() -> None:
    client, _store, executor = _app(enabled=False)

    response = client.post(
        "/v1/agents/adversarial",
        json={"query": "Blocked", "collection": "docs", "job_id": "adv-disabled"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Adversarial API requires rag_adversarial_synthesis_enabled"
    assert executor.calls == []
