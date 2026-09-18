"""No-network tests for the optional Temporal workflow adapter."""

from __future__ import annotations

import importlib
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import ProviderConfigurationError, create_workflow_provider
from triple_hybrid_rag.workflows import (
    STEP_EFFECT_REQUIRES_RECONCILIATION,
    STEP_EFFECT_STATUS_REQUIRES_INTERVENTION,
    WORKFLOW_STATUS_COMPLETED,
    WORKFLOW_STATUS_FAILED,
    WORKFLOW_STATUS_PENDING,
    WORKFLOW_STATUS_RUNNING,
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    TemporalWorkflowAdapter,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
    current_workflow_step_idempotency_key,
)


class FakeUniqueViolationError(Exception):
    sqlstate = "23505"


class FakeWorkflowConn:
    """Async connection fake for ``rag_workflow_jobs`` rows."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if normalized.startswith("update rag_workflow_jobs"):
            tenant_id, job_id, lease_owner = map(str, args[:3])
            row = self.rows.get(job_id)
            if row is None or row["tenant_id"] != tenant_id:
                return None
            now = datetime.now(UTC)
            if "set lease_owner = $3" in normalized:
                expires_at = row.get("lease_expires_at")
                active_foreign = (
                    row.get("lease_owner") not in {None, lease_owner}
                    and expires_at is not None
                    and expires_at > now
                )
                if active_foreign or row["status"] not in {"pending", "running", "failed"}:
                    return None
                row["lease_owner"] = lease_owner
                row["lease_expires_at"] = now + cast(timedelta, args[3])
            elif "set lease_expires_at" in normalized:
                if row.get("lease_owner") != lease_owner:
                    return None
                row["lease_expires_at"] = now + cast(timedelta, args[3])
            elif "set lease_owner = null" in normalized:
                if row.get("lease_owner") not in {None, lease_owner}:
                    return None
                row["lease_owner"] = None
                row["lease_expires_at"] = None
            row["last_heartbeat_at"] = now
            row["checkpoint_version"] = int(row.get("checkpoint_version") or 0) + 1
            return dict(row)
        if normalized.startswith("insert into rag_workflow_jobs") and "returning" in normalized:
            tenant_id, workflow_name, idempotency_key = map(str, (args[1], args[2], args[11]))
            if (
                "on conflict (tenant_id, workflow_name, idempotency_key)" in normalized
                and idempotency_key
            ):
                for row in self.rows.values():
                    if (
                        row["tenant_id"] == tenant_id
                        and row["workflow_name"] == workflow_name
                        and row.get("idempotency_key") == idempotency_key
                    ):
                        return None
            existing = self.rows.get(str(args[0]))
            if (
                existing is not None
                and "on conflict (tenant_id, workflow_name, idempotency_key)" in normalized
                and existing["tenant_id"] == tenant_id
                and existing["workflow_name"] != workflow_name
            ):
                raise FakeUniqueViolationError
            if existing is not None and "on conflict (tenant_id, job_id)" in normalized:
                if (
                    "rag_workflow_jobs.workflow_name = excluded.workflow_name" in normalized
                    and existing.get("workflow_name") != workflow_name
                ):
                    return None
                incoming_owner = args[12] if len(args) > 12 else None
                existing_owner = existing.get("lease_owner")
                expires_at = existing.get("lease_expires_at")
                now = datetime.now(UTC)
                incoming_unowned_allowed = incoming_owner is None and (
                    existing_owner is None or (expires_at is not None and expires_at <= now)
                )
                incoming_owned_allowed = (
                    incoming_owner is not None and existing_owner == incoming_owner
                )
                if not (incoming_unowned_allowed or incoming_owned_allowed):
                    return None
            await self.execute(query, *args)
            return dict(self.rows[str(args[0])])
        if (
            "idempotency_key = $3" in normalized
            and "metadata->>'idempotency_key'" not in normalized
        ):
            tenant_id, workflow_name, idempotency_key = map(str, args[:3])
            for row in reversed(list(self.rows.values())):
                if (
                    row["tenant_id"] == tenant_id
                    and row["workflow_name"] == workflow_name
                    and row.get("idempotency_key") == idempotency_key
                ):
                    return dict(row)
            return None
        if "metadata->>'idempotency_key'" in normalized:
            rows = await self.fetch(query, *args)
            return dict(rows[0]) if rows else None

        if "where tenant_id = $1 and job_id = $2" in normalized:
            tenant_id, job_id = map(str, args[:2])
            row = self.rows.get(job_id)
            if row is None or row["tenant_id"] != tenant_id:
                return None
            return dict(row)

        row = self.rows.get(str(args[0]))
        return dict(row) if row is not None else None

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        if "metadata->>'idempotency_key'" not in normalized:
            return []
        tenant_id, workflow_name, idempotency_key = map(str, args[:3])
        matches = []
        for row in reversed(list(self.rows.values())):
            metadata = row.get("metadata")
            if (
                isinstance(metadata, str)
                and f'"idempotency_key":"{idempotency_key}"' not in metadata
            ):
                continue
            if (
                row["tenant_id"] == tenant_id
                and row["workflow_name"] == workflow_name
                and row.get("idempotency_key") is None
            ):
                matches.append(dict(row))
        return matches[:2]

    async def execute(self, _query: str, *args: Any) -> None:
        self.rows[str(args[0])] = {
            "job_id": args[0],
            "tenant_id": args[1],
            "workflow_name": args[2],
            "status": args[3],
            "active_step": args[4],
            "completed_steps": args[5],
            "payload": args[6],
            "metadata": args[7],
            "attempts": args[8],
            "error": args[9],
            "max_attempts": args[10],
            "idempotency_key": args[11] if len(args) > 11 else None,
            "lease_owner": args[12] if len(args) > 12 else None,
            "lease_expires_at": args[13] if len(args) > 13 else None,
            "last_heartbeat_at": args[14] if len(args) > 14 else None,
            "checkpoint_version": int(args[15]) if len(args) > 15 else 0,
        }


class FakeWorkflowPool:
    """Async pool fake consumed by ``AsyncDBWorkflowJobStore``."""

    def __init__(self) -> None:
        self.conn = FakeWorkflowConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeWorkflowConn]:
        yield self.conn


class FakeTemporalHandle:
    def __init__(self, workflow_id: str, result_payload: Mapping[str, Any]) -> None:
        self.workflow_id = workflow_id
        self.run_id = f"run-{workflow_id}"
        self.result_payload = dict(result_payload)
        self.status_name = "COMPLETED"
        self.cancelled = False

    async def result(self) -> dict[str, Any]:
        return dict(self.result_payload)

    async def describe(self) -> SimpleNamespace:
        return SimpleNamespace(status=SimpleNamespace(name=self.status_name))

    async def cancel(self) -> None:
        self.cancelled = True
        self.status_name = "CANCELED"


class FakeTemporalClient:
    def __init__(self, result_payload: Mapping[str, Any] | None = None) -> None:
        self.result_payload = dict(result_payload or {"ok": True})
        self.started: list[dict[str, Any]] = []
        self.handles: dict[str, FakeTemporalHandle] = {}

    async def start_workflow(
        self, workflow_name: Any, payload: Mapping[str, Any], **kwargs: Any
    ) -> FakeTemporalHandle:
        workflow_id = str(kwargs["id"])
        handle = FakeTemporalHandle(workflow_id, self.result_payload)
        self.handles[workflow_id] = handle
        self.started.append(
            {
                "workflow_name": workflow_name,
                "payload": dict(payload),
                "kwargs": dict(kwargs),
            }
        )
        return handle

    def get_workflow_handle(self, workflow_id: str) -> FakeTemporalHandle:
        return self.handles[workflow_id]


@pytest.mark.asyncio
async def test_local_db_runner_run_workflow_is_idempotent_by_key() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    runner = LocalDBWorkflowRunner(
        job_store=store,
        definitions=[WorkflowDefinition(name="local-idempotent", steps=(WorkflowStep("parse"),))],
    )
    calls: list[tuple[str, str]] = []

    async def handler(state: WorkflowJobState, step: str) -> dict[str, Any]:
        calls.append((state.job_id, step))
        return {"parsed": True}

    first = await runner.run_workflow(
        "local-idempotent",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="local-job-1",
        idempotency_key="idem-local-1",
        handlers={"parse": handler},
    )
    second = await runner.run_workflow(
        "local-idempotent",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="local-job-2",
        idempotency_key="idem-local-1",
        handlers={"parse": handler},
    )

    assert first.success is True
    assert second.success is True
    assert second.state.job_id == "local-job-1"
    assert calls == [("local-job-1", "parse")]
    assert await store.get("local-job-2") is None
    assert await store.get("local-job-1", tenant_id="tenant-b") is None
    assert second.state.metadata["idempotency_key"] == "idem-local-1"


@pytest.mark.asyncio
async def test_effectful_step_intent_blocks_unsafe_retry_until_reconciled() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    definition = WorkflowDefinition(
        name="effectful",
        steps=(WorkflowStep("publish", effect_mode=STEP_EFFECT_REQUIRES_RECONCILIATION),),
    )
    external_effects: list[str] = []

    async def publish_then_crash(state: WorkflowJobState, step: str) -> dict[str, Any]:
        external_effects.append(current_workflow_step_idempotency_key(state, step))
        raise RuntimeError("process died before checkpoint")

    first = await LocalDBWorkflowRunner(job_store=store, definitions=[definition]).run_workflow(
        "effectful",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="effect-job",
        idempotency_key="effect-idem",
        handlers={"publish": publish_then_crash},
    )
    unsafe_retry = await LocalDBWorkflowRunner(
        job_store=store,
        definitions=[definition],
    ).run_workflow(
        "effectful",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="effect-job",
        idempotency_key="effect-idem",
        handlers={"publish": publish_then_crash},
    )

    assert first.success is False
    assert unsafe_retry.success is False
    assert unsafe_retry.state.status == WORKFLOW_STATUS_FAILED
    assert unsafe_retry.state.metadata["step_effects"]["publish"]["status"] == (
        STEP_EFFECT_STATUS_REQUIRES_INTERVENTION
    )
    assert external_effects == ["tenant-a:effectful:effect-idem:publish"]

    async def reconcile_publish(state: WorkflowJobState, step: str) -> dict[str, Any]:
        return {
            "completed": current_workflow_step_idempotency_key(state, step) in external_effects,
            "observed_effects": len(external_effects),
        }

    recovered = await LocalDBWorkflowRunner(
        job_store=store,
        definitions=[definition],
    ).run_workflow(
        "effectful",
        {"document_id": "doc-1"},
        tenant_id="tenant-a",
        job_id="effect-job",
        idempotency_key="effect-idem",
        handlers={
            "publish": publish_then_crash,
            "publish:reconcile": reconcile_publish,
        },
    )

    assert recovered.success is True
    assert recovered.state.completed_steps == ["publish"]
    assert recovered.state.metadata["step_effects"]["publish"]["status"] == "reconciled"
    assert external_effects == ["tenant-a:effectful:effect-idem:publish"]


@pytest.mark.asyncio
async def test_workflow_completes_and_persists_result_without_temporal_sdk() -> None:
    pool = FakeWorkflowPool()
    store = AsyncDBWorkflowJobStore(pool)
    client = FakeTemporalClient(result_payload={"document_id": "doc-1", "status": "indexed"})
    adapter = TemporalWorkflowAdapter(
        job_store=store,
        client=client,
        namespace="tenant-workflows",
        task_queue="rag-workflows",
        api_key="temporal-secret-value",
    )

    result = await adapter.run_workflow(
        "cold_path",
        {
            "document_id": "doc-1",
            "temporal_api_key": "temporal-secret-value",
            "nested": {"token": "temporal-secret-value"},
        },
        tenant_id="tenant-a",
        job_id="temporal-job-1",
        idempotency_key="idem-1",
    )
    persisted = await store.get("temporal-job-1")

    assert result.success is True
    assert result.state.status == WORKFLOW_STATUS_COMPLETED
    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_COMPLETED
    assert persisted.metadata["result"] == {"document_id": "doc-1", "status": "indexed"}
    assert persisted.metadata["temporal"]["run_id"] == "run-temporal-job-1"
    assert client.started[0]["payload"]["payload"]["temporal_api_key"] == "[REDACTED]"
    assert persisted.payload["nested"]["token"] == "[REDACTED]"
    assert "temporal-secret-value" not in str(pool.conn.rows)
    assert "temporal-secret-value" not in str(client.started)


@pytest.mark.asyncio
async def test_submit_refreshes_status_from_temporal_handle() -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    client = FakeTemporalClient(result_payload={"ok": True, "chunks": 3})
    adapter = TemporalWorkflowAdapter(job_store=store, client=client)

    submitted = await adapter.submit_workflow(
        "cold_path",
        {"document_id": "doc-2"},
        tenant_id="tenant-a",
        job_id="temporal-job-2",
    )
    refreshed = await adapter.get_status(submitted.job_id)

    assert submitted.status == WORKFLOW_STATUS_RUNNING
    assert refreshed is not None
    assert refreshed.status == WORKFLOW_STATUS_COMPLETED
    assert refreshed.metadata["result"] == {"ok": True, "chunks": 3}


@pytest.mark.asyncio
async def test_local_db_runner_rejects_existing_job_id_for_different_workflow() -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    runner = LocalDBWorkflowRunner(
        job_store=store,
        definitions=[
            WorkflowDefinition(name="workflow-a", steps=(WorkflowStep("a"),)),
            WorkflowDefinition(name="workflow-b", steps=(WorkflowStep("b"),)),
        ],
    )
    calls: list[str] = []

    async def handler(_state: WorkflowJobState, step: str) -> dict[str, Any]:
        calls.append(step)
        return {"step": step}

    created = await runner.run_workflow(
        "workflow-a",
        {"payload": "a"},
        tenant_id="tenant-a",
        job_id="shared-job-id",
        handlers={"a": handler},
    )
    assert created.success is True

    with pytest.raises(WorkflowConflictError) as exc_info:
        await runner.run_workflow(
            "workflow-b",
            {"payload": "b"},
            tenant_id="tenant-a",
            job_id="shared-job-id",
            handlers={"b": handler},
        )

    assert exc_info.value.reason == "job_id_conflict"
    assert exc_info.value.job_id == "shared-job-id"
    assert exc_info.value.existing_workflow_name == "workflow-a"
    assert calls == ["a"]
    persisted = await store.get("shared-job-id", tenant_id="tenant-a")
    assert persisted is not None
    assert persisted.workflow_name == "workflow-a"
    assert persisted.payload == {"payload": "a"}


@pytest.mark.asyncio
async def test_local_db_runner_submit_rejects_existing_job_id_for_different_workflow() -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    runner = LocalDBWorkflowRunner(
        job_store=store,
        definitions=[
            WorkflowDefinition(name="workflow-a", steps=(WorkflowStep("a"),)),
            WorkflowDefinition(name="workflow-b", steps=(WorkflowStep("b"),)),
        ],
    )

    await runner.submit_workflow(
        "workflow-a", {"payload": "a"}, tenant_id="tenant-a", job_id="shared-submit-id"
    )

    with pytest.raises(WorkflowConflictError) as exc_info:
        await runner.submit_workflow(
            "workflow-b", {"payload": "b"}, tenant_id="tenant-a", job_id="shared-submit-id"
        )

    assert exc_info.value.reason == "job_id_conflict"
    persisted = await store.get("shared-submit-id", tenant_id="tenant-a")
    assert persisted is not None
    assert persisted.workflow_name == "workflow-a"
    assert persisted.status == WORKFLOW_STATUS_PENDING


@pytest.mark.asyncio
async def test_async_db_store_save_rejects_raced_job_id_workflow_conflict() -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    existing = WorkflowJobState(
        job_id="raced-job-id",
        tenant_id="tenant-a",
        workflow_name="workflow-a",
        payload={"payload": "a"},
        metadata={},
    )
    await store.save(existing)

    with pytest.raises(WorkflowConflictError) as exc_info:
        await store.save(
            WorkflowJobState(
                job_id="raced-job-id",
                tenant_id="tenant-a",
                workflow_name="workflow-b",
                payload={"payload": "b"},
                metadata={},
            )
        )

    assert exc_info.value.reason == "job_id_conflict"
    persisted = await store.get("raced-job-id", tenant_id="tenant-a")
    assert persisted is not None
    assert persisted.workflow_name == "workflow-a"
    assert persisted.payload == {"payload": "a"}


@pytest.mark.asyncio
async def test_async_db_store_idempotency_claim_rejects_raced_job_id_workflow_conflict() -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    await store.save(
        WorkflowJobState(
            job_id="raced-idempotent-id",
            tenant_id="tenant-a",
            workflow_name="workflow-a",
            payload={"payload": "a"},
            metadata={},
        )
    )

    with pytest.raises(WorkflowConflictError) as exc_info:
        await store.claim_or_get_by_idempotency_key(
            WorkflowJobState(
                job_id="raced-idempotent-id",
                tenant_id="tenant-a",
                workflow_name="workflow-b",
                payload={"payload": "b"},
                metadata={},
            ),
            idempotency_key="workflow-b-key",
        )

    assert exc_info.value.reason == "job_id_conflict"
    persisted = await store.get("raced-idempotent-id", tenant_id="tenant-a")
    assert persisted is not None
    assert persisted.workflow_name == "workflow-a"
    assert persisted.payload == {"payload": "a"}


@pytest.mark.asyncio
async def test_local_db_runner_allows_same_workflow_resume_existing_job_id() -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    runner = LocalDBWorkflowRunner(
        job_store=store,
        definitions=[WorkflowDefinition(name="workflow-a", steps=(WorkflowStep("a"),))],
    )
    calls: list[str] = []

    async def handler(_state: WorkflowJobState, step: str) -> dict[str, Any]:
        calls.append(step)
        return {"step": step}

    first = await runner.run_workflow(
        "workflow-a",
        {"payload": "a"},
        tenant_id="tenant-a",
        job_id="same-workflow-id",
        handlers={"a": handler},
    )
    second = await runner.run_workflow(
        "workflow-a",
        {"payload": "ignored-on-resume"},
        tenant_id="tenant-a",
        job_id="same-workflow-id",
        handlers={"a": handler},
    )

    assert first.success is True
    assert second.success is True
    assert second.state.payload == {"payload": "a"}
    assert calls == ["a"]


def test_disabled_or_fallback_default_provider_is_db_baseline() -> None:
    config = RAGConfig.model_validate({})
    provider = create_workflow_provider(config=config, metadata={"pool": FakeWorkflowPool()})

    assert config.rag_workflow_provider == "db"
    assert isinstance(provider, LocalDBWorkflowRunner)


def test_disabled_or_fallback_temporal_refuses_without_address_or_fake_client() -> None:
    config = RAGConfig.model_validate({}).model_copy(update={"rag_workflow_provider": "temporal"})

    with pytest.raises(ProviderConfigurationError) as exc_info:
        create_workflow_provider(config=config, metadata={"pool": FakeWorkflowPool()})

    message = str(exc_info.value)
    assert "temporal_address or an injected client/client_factory" in message
    assert "api_key" not in message.lower()


@pytest.mark.asyncio
async def test_missing_temporal_sdk_fails_safely_without_secret_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = AsyncDBWorkflowJobStore(FakeWorkflowPool())
    adapter = TemporalWorkflowAdapter(
        job_store=store,
        address="localhost:7233",
        api_key="temporal-secret-value",
    )
    real_import_module = importlib.import_module

    def fake_import_module(module_name: str, package: str | None = None) -> Any:
        if module_name == "temporalio.client":
            raise ImportError("temporalio unavailable for no-network test")
        return real_import_module(module_name, package)

    monkeypatch.setattr("triple_hybrid_rag.workflows.importlib.import_module", fake_import_module)

    with pytest.raises(RuntimeError, match="Temporal SDK is not installed"):
        await adapter.submit_workflow(
            "cold_path",
            {"document_id": "doc-3"},
            tenant_id="tenant-a",
            job_id="temporal-job-3",
        )
    persisted = await store.get("temporal-job-3")

    assert persisted is not None
    assert persisted.status == WORKFLOW_STATUS_FAILED
    assert persisted.error is not None
    assert "Temporal SDK is not installed" in persisted.error
    assert "temporal-secret-value" not in str(persisted)


def test_temporal_workflow_capability_tracks_scaffold_until_integration_proof() -> None:
    capability = CAPABILITY_REGISTRY["temporal_workflows"]
    research = CAPABILITY_REGISTRY["research.dag_execution_plans"]

    assert capability.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert capability.default_enabled is False
    assert capability.requires_eval_gate is True
    assert capability.rollback_state == CapabilityLifecycle.ABSENT
    assert capability.config_flag == "rag_workflow_provider"
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "152"
    assert capability.metadata["safe_default"] == "optional_not_default_workflow_provider"
    assert capability.metadata["baseline_provider"] == "db"
    assert capability.metadata["provider_family"] == "temporal"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-5.12-temporal.txt"

    assert research.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert research.metadata is not None
    assert "ledger_feature_id" not in research.metadata
    assert capability.eval_gate is not None
    assert research.eval_gate is not None
    assert capability.eval_gate.gate_id == "eval.temporal_workflows.workflow_quality"
    assert research.eval_gate.gate_id == "eval.research.dag_execution_plans.orchestration_quality"
