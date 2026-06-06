"""No-network tests for the optional Temporal workflow adapter."""

from __future__ import annotations

import importlib
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import ProviderConfigurationError, create_workflow_provider
from triple_hybrid_rag.workflows import (
    WORKFLOW_STATUS_COMPLETED,
    WORKFLOW_STATUS_FAILED,
    WORKFLOW_STATUS_RUNNING,
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    TemporalWorkflowAdapter,
)


class FakeWorkflowConn:
    """Async connection fake for ``rag_workflow_jobs`` rows."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if "metadata->>'idempotency_key'" in normalized:
            tenant_id, workflow_name, idempotency_key = map(str, args[:3])
            for row in reversed(list(self.rows.values())):
                metadata = row.get("metadata")
                if isinstance(metadata, str) and f'"idempotency_key":"{idempotency_key}"' not in metadata:
                    continue
                if row["tenant_id"] == tenant_id and row["workflow_name"] == workflow_name:
                    return dict(row)
            return None

        row = self.rows.get(str(args[0]))
        return dict(row) if row is not None else None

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

    async def start_workflow(self, workflow_name: str, payload: Mapping[str, Any], **kwargs: Any) -> FakeTemporalHandle:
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
    assert client.started[0]["payload"]["temporal_api_key"] == "[REDACTED]"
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


def test_disabled_or_fallback_default_provider_is_db_baseline() -> None:
    config = RAGConfig(_env_file=None)
    provider = create_workflow_provider(config=config, metadata={"pool": FakeWorkflowPool()})

    assert config.rag_workflow_provider == "db"
    assert isinstance(provider, LocalDBWorkflowRunner)


def test_disabled_or_fallback_temporal_refuses_without_address_or_fake_client() -> None:
    config = RAGConfig(_env_file=None, rag_workflow_provider="temporal")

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


def test_temporal_workflow_capability_is_production_ready_with_db_rollback() -> None:
    capability = CAPABILITY_REGISTRY["research.dag_execution_plans"]

    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.default_enabled is False
    assert capability.requires_eval_gate is False
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "152"
    assert capability.metadata["safe_default"] == "optional_not_default_workflow_provider"
    assert capability.metadata["baseline_provider"] == "db"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-5.12-temporal.txt"
