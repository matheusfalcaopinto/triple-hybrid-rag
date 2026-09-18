from __future__ import annotations

import argparse
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig


class AcquireCapablePool:
    def acquire(self) -> None:
        raise AssertionError("test should not acquire the fake root pool")


class ResultStatus:
    def __init__(self, value: str) -> None:
        self.value = value


class QueueApplyResult:
    def __init__(self, status: str, *, accepted: bool = True) -> None:
        self.entry = SimpleNamespace(status=ResultStatus(status))
        self.accepted = accepted
        self.reason = status
        self.result = {"status": status}


async def _identity_effective_config(
    pool: Any, *, tenant_id: str, base_config: RAGConfig
) -> RAGConfig:
    return base_config


class CloseTrackingPool:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class RecordingQueue:
    instances: list[RecordingQueue] = []

    def __init__(self, pool: Any, enabled: bool = True) -> None:
        self.pool = pool
        self.enabled = enabled
        self.executions: list[dict[str, Any]] = []
        RecordingQueue.instances.append(self)

    async def execute(
        self,
        operation: Any,
        handler: Any,
        *,
        owner_id: str = "graph-write-queue",
        deadline_seconds: float = 5.0,
    ) -> Any:
        self.executions.append(
            {
                "operation": operation,
                "handler": handler,
                "owner_id": owner_id,
                "deadline_seconds": deadline_seconds,
            }
        )
        routed = SimpleNamespace(status="queued", candidate=SimpleNamespace(metadata={}))
        promoted = SimpleNamespace(
            promoted=True,
            candidate=SimpleNamespace(metadata={"keep_both": False}),
        )
        return SimpleNamespace(
            status="completed",
            result={"route": routed, "promotion": promoted},
        )


@pytest.fixture
def config() -> RAGConfig:
    return cast(Any, RAGConfig)(_env_file=None)


def test_create_canonical_writer_uses_direct_postgres_writer_when_flag_off(
    config: RAGConfig,
) -> None:
    from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
    from triple_hybrid_rag.graph.queued_writer import create_canonical_graph_writer

    pool = object()
    config.rag_graph_write_queue_enabled = False

    writer = create_canonical_graph_writer(pool, config)

    assert isinstance(writer, PostgresCanonicalGraphWriter)
    assert writer.pool is pool


def test_create_canonical_writer_uses_durable_queue_when_flag_on(config: RAGConfig) -> None:
    from triple_hybrid_rag.graph.queued_writer import (
        DurableQueuedCanonicalGraphWriter,
        create_canonical_graph_writer,
    )

    pool = object()
    queue = RecordingQueue(pool)
    config.rag_graph_write_queue_enabled = True

    writer = create_canonical_graph_writer(pool, config, queue=queue)

    assert isinstance(writer, DurableQueuedCanonicalGraphWriter)
    assert writer.pool is pool
    assert writer.queue is queue
    assert writer.config is config


def test_puppygraph_provider_receives_tenant_scoped_queued_writer_when_flag_on(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    import triple_hybrid_rag.providers as providers

    captured: dict[str, Any] = {}

    class FakePuppyGraphClient:
        def __init__(
            self,
            config_arg: RAGConfig,
            *,
            session_factory: Any = None,
            canonical_writer: Any = None,
        ) -> None:
            captured["client_config"] = config_arg
            captured["canonical_writer"] = canonical_writer

    class FakeAdapter:
        def __init__(self, client: Any, *, fallback_store: Any = None) -> None:
            captured["client"] = client
            captured["fallback_store"] = fallback_store

    class FakeSQLStore:
        def __init__(self, pool: Any) -> None:
            captured["fallback_pool"] = pool

    monkeypatch.setattr("triple_hybrid_rag.graph.puppygraph.PuppyGraphClient", FakePuppyGraphClient)
    monkeypatch.setattr("triple_hybrid_rag.graph.backends.PuppyGraphStoreAdapter", FakeAdapter)
    monkeypatch.setattr("triple_hybrid_rag.graph.backends.SQLGraphStoreAdapter", FakeSQLStore)

    config.rag_graph_write_queue_enabled = True
    config.rag_graph_store_provider = "puppygraph"
    raw_pool = object()

    store = providers.create_graph_store(
        provider_name="puppygraph",
        config=config,
        tenant_id="tenant-a",
        metadata={"pool": raw_pool},
    )

    assert isinstance(store, FakeAdapter)
    writer = captured["canonical_writer"]
    assert writer.config is config
    assert writer.pool.raw_pool is raw_pool
    assert writer.pool.tenant_id == "tenant-a"
    assert captured["fallback_pool"].tenant_id == "tenant-a"


@pytest.mark.asyncio
async def test_graph_fact_promote_queues_atomic_command_once_and_preserves_injected_pool_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    monkeypatch.setattr(cli_graph, "effective_tenant_runtime_config", _identity_effective_config)
    calls: list[dict[str, Any]] = []
    injected_pool = CloseTrackingPool()

    async def fake_queued_fact_promote_command(**kwargs: Any) -> tuple[Any, Any]:
        calls.append(kwargs)
        raise RuntimeError("queue apply failed")

    class UnusedService:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "direct promotion service must not be constructed when queue flag is enabled"
            )

    class UnusedStore:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "direct fact store must not be constructed when queue flag is enabled"
            )

    monkeypatch.setattr(
        "triple_hybrid_rag.graph.fact_promotion.GraphFactPromotionService", UnusedService
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.graph.fact_promotion_db.AsyncPostgresGraphFactStore", UnusedStore
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.graph.queued_writer.queued_fact_promote_command",
        fake_queued_fact_promote_command,
    )

    config.rag_graph_write_queue_enabled = True
    candidate = {
        "fact_id": "fact-a",
        "tenant_id": "tenant-a",
        "document_id": "11111111-1111-4111-8111-111111111111",
        "chunk_id": "chunk-a",
        "subject": "subject-a",
        "predicate": "supports",
        "object_value": "object-a",
        "confidence": 0.92,
        "evidence": [
            {
                "evidence_id": "evidence-a",
                "tenant_id": "tenant-a",
                "document_id": "11111111-1111-4111-8111-111111111111",
                "chunk_id": "chunk-a",
                "quote": "evidence",
            }
        ],
        "metadata": {"source": "test"},
    }
    args = argparse.Namespace(
        tenant="tenant-a",
        candidate_json=json.dumps(candidate),
        manual_review_approved=True,
        operation_id="op-id-45",
    )

    payload = await cli_graph.graph_fact_promote_payload(args, pool=injected_pool, config=config)

    assert payload["status"] == "error"
    assert payload["error"]["type"] == "RuntimeError"
    assert payload["error"]["message"] == "queue apply failed"
    assert injected_pool.closed is False
    assert len(calls) == 1
    call = calls[0]
    assert call["created_at_from_queue"] is True
    assert call["queue"].pool.tenant_id == "tenant-a"
    assert call["pool"].tenant_id == "tenant-a"
    assert call["config"] is config
    assert call["candidate"].tenant_id == "tenant-a"
    assert call["manual_review_approved"] is True
    assert call["operation_id"] == "op-id-45"


@pytest.mark.asyncio
async def test_backend_queue_payloads_keep_status_readable_and_guard_writes(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    from triple_hybrid_rag.api.graph_operations import (
        AuthorizedGraphOperationsContext,
        graph_write_queue_recover_payload,
        graph_write_queue_status_payload,
    )
    from triple_hybrid_rag.graph.write_queue import GraphWriteQueueState

    events: list[Any] = []

    class FakeStatusReader:
        def __init__(self, pool: Any) -> None:
            events.append(("legacy_status_pool", getattr(pool, "tenant_id", None)))

        async def status(self, tenant_id: str, *, limit: int) -> GraphWriteQueueState:
            events.append(("legacy_status", tenant_id, limit))
            return GraphWriteQueueState(
                enabled=False,
                pending_count=2,
                running_count=0,
                completed_count=0,
                failed_count=0,
                active_scopes=(),
                entries=(),
                limit=limit,
            )

    async def deny_guard(pool: Any, cfg: RAGConfig, tenant_id: str) -> None:
        events.append(("guard", type(pool).__name__, cfg is config, tenant_id))
        raise PermissionError("graph write gate closed")

    monkeypatch.setattr(
        "triple_hybrid_rag.api.graph_operations.AuditGraphWriteQueueStatusReader", FakeStatusReader
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.api.graph_operations.ensure_graph_write_allowed", deny_guard
    )

    config.rag_graph_write_queue_enabled = False
    context = AuthorizedGraphOperationsContext(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=AcquireCapablePool(),
        roles=("member",),
        can_write=True,
    )

    status_payload = await graph_write_queue_status_payload(context, limit=5)

    assert status_payload["operation"] == "graph_write_queue_status"
    assert status_payload["queue"]["enabled"] is False
    assert status_payload["queue"]["pending_count"] == 2
    assert ("legacy_status", "tenant-a", 5) in events

    with pytest.raises(PermissionError):
        await graph_write_queue_recover_payload(context, limit=1)
    assert ("guard", "TenantScopedPool", True, "tenant-a") in events


def test_backend_router_enforces_existing_write_context_before_recover(config: RAGConfig) -> None:
    from triple_hybrid_rag.api.graph_operations import (
        AuthorizedGraphOperationsContext,
        build_graph_write_queue_router,
    )

    app = FastAPI()

    def authorize(_request: Any) -> AuthorizedGraphOperationsContext:
        return AuthorizedGraphOperationsContext(
            config=config,
            tenant_id="tenant-a",
            subject_id="user-a",
            pool=object(),
            roles=("viewer",),
            can_write=False,
        )

    app.include_router(build_graph_write_queue_router(authorize))
    client = TestClient(app)

    response = client.get("/v1/graph/write-queue")
    assert response.status_code != 403

    response = client.post("/v1/graph/write-queue/recover", json={"limit": 1})
    assert response.status_code == 403
    assert response.json()["detail"] == "Graph operation requires tenant write membership"


@pytest.mark.asyncio
async def test_api_queue_status_rejects_invalid_limit_before_clamping(config: RAGConfig) -> None:
    from triple_hybrid_rag.api.graph_operations import (
        AuthorizedGraphOperationsContext,
        graph_write_queue_status_payload,
    )

    context = AuthorizedGraphOperationsContext(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=AcquireCapablePool(),
        roles=("member",),
        can_write=True,
    )

    with pytest.raises(ValueError, match="between 1 and 100"):
        await graph_write_queue_status_payload(context, limit=101)
    for bad_limit in cast(tuple[Any, ...], (True, 1.5)):
        with pytest.raises(ValueError, match="integer"):
            await graph_write_queue_status_payload(context, limit=bad_limit)


@pytest.mark.asyncio
async def test_api_queue_recover_reports_failed_apply_result(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    from triple_hybrid_rag.api.graph_operations import (
        AuthorizedGraphOperationsContext,
        graph_write_queue_recover_payload,
    )

    async def allow_guard(_pool: Any, _config: RAGConfig, tenant_id: str) -> None:
        assert tenant_id == "tenant-a"

    class FakeQueue:
        def __init__(self, _pool: Any) -> None:
            self.claims = 0

        async def claim(
            self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
        ) -> Any:
            assert tenant_id == "tenant-a"
            assert owner_id == "graph-write-queue-api:user-a"
            self.claims += 1
            return (
                SimpleNamespace(operation=SimpleNamespace(tenant_id="tenant-a"))
                if self.claims == 1
                else None
            )

        async def apply(self, _claim: Any, _handler: Any) -> QueueApplyResult:
            return QueueApplyResult("failed", accepted=False)

    monkeypatch.setattr(
        "triple_hybrid_rag.api.graph_operations.ensure_graph_write_allowed", allow_guard
    )
    monkeypatch.setattr("triple_hybrid_rag.api.graph_operations.PostgresGraphWriteQueue", FakeQueue)
    config.rag_graph_write_queue_enabled = True
    context = AuthorizedGraphOperationsContext(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=AcquireCapablePool(),
        roles=("member",),
        can_write=True,
    )

    payload = await graph_write_queue_recover_payload(context, limit=2)

    assert payload["status"] == "error"
    assert payload["recovered_count"] == 0
    assert payload["completed_count"] == 0
    assert payload["failed_count"] == 1


@pytest.mark.asyncio
async def test_api_queue_recover_counts_malformed_apply_result_as_failure(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    from triple_hybrid_rag.api.graph_operations import (
        AuthorizedGraphOperationsContext,
        graph_write_queue_recover_payload,
    )

    async def allow_guard(_pool: Any, _config: RAGConfig, tenant_id: str) -> None:
        assert tenant_id == "tenant-a"

    class FakeQueue:
        def __init__(self, _pool: Any) -> None:
            self.claims = 0

        async def claim(
            self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
        ) -> Any:
            assert tenant_id == "tenant-a"
            self.claims += 1
            return (
                SimpleNamespace(operation=SimpleNamespace(tenant_id="tenant-a"))
                if self.claims == 1
                else None
            )

        async def apply(self, _claim: Any, _handler: Any) -> dict[str, Any]:
            return {"result": {"status": "completed without explicit accepted entry"}}

    monkeypatch.setattr(
        "triple_hybrid_rag.api.graph_operations.ensure_graph_write_allowed", allow_guard
    )
    monkeypatch.setattr("triple_hybrid_rag.api.graph_operations.PostgresGraphWriteQueue", FakeQueue)
    config.rag_graph_write_queue_enabled = True
    context = AuthorizedGraphOperationsContext(
        config=config,
        tenant_id="tenant-a",
        subject_id="user-a",
        pool=AcquireCapablePool(),
        roles=("member",),
        can_write=True,
    )

    payload = await graph_write_queue_recover_payload(context, limit=2)

    assert payload["status"] == "error"
    assert payload["recovered_count"] == 0
    assert payload["completed_count"] == 0
    assert payload["failed_count"] == 1


@pytest.mark.asyncio
async def test_cli_queue_status_rejects_invalid_limit_without_clamping(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    monkeypatch.setattr(cli_graph, "get_settings", lambda: config)
    monkeypatch.setattr(cli_graph, "effective_tenant_runtime_config", _identity_effective_config)
    payload = await cli_graph.graph_queue_status_payload(
        argparse.Namespace(tenant="tenant-a", limit=101), pool=AcquireCapablePool()
    )

    assert payload["status"] == "error"
    assert payload["error"]["type"] == "ValueError"
    assert "between 1 and 100" in payload["error"]["message"]

    for bad_limit in (True, 1.5):
        payload = await cli_graph.graph_queue_status_payload(
            argparse.Namespace(tenant="tenant-a", limit=bad_limit), pool=AcquireCapablePool()
        )

        assert payload["status"] == "error"
        assert payload["error"]["type"] == "ValueError"
        assert "integer" in payload["error"]["message"]


@pytest.mark.asyncio
async def test_cli_queue_retry_reports_failed_apply_result(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    async def allow_guard(_pool: Any, _config: RAGConfig, tenant_id: str) -> None:
        assert tenant_id == "tenant-a"

    class FakeQueue:
        def __init__(self, _pool: Any) -> None:
            pass

        async def retry_failed(self, tenant_id: str, operation_id: str) -> dict[str, str]:
            assert tenant_id == "tenant-a"
            assert operation_id == "op-failed"
            return {"status": "retryable"}

        async def claim(
            self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
        ) -> Any:
            assert tenant_id == "tenant-a"
            assert owner_id == "graph-queue-retry"
            assert operation_id == "op-failed"
            return SimpleNamespace(operation=SimpleNamespace(tenant_id="tenant-a"))

        async def apply(self, _claim: Any, _handler: Any) -> QueueApplyResult:
            return QueueApplyResult("failed", accepted=False)

    monkeypatch.setattr(cli_graph, "get_settings", lambda: config)
    monkeypatch.setattr(cli_graph, "effective_tenant_runtime_config", _identity_effective_config)
    monkeypatch.setattr(cli_graph, "ensure_graph_write_allowed", allow_guard)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", FakeQueue)
    config.rag_graph_write_queue_enabled = True

    payload = await cli_graph.graph_queue_retry_payload(
        argparse.Namespace(tenant="tenant-a", operation_id="op-failed"), pool=AcquireCapablePool()
    )

    assert payload["status"] == "error"
    assert payload["completed_count"] == 0
    assert payload["failed_count"] == 1


@pytest.mark.asyncio
async def test_cli_queue_retry_counts_malformed_apply_result_as_failure(
    monkeypatch: pytest.MonkeyPatch,
    config: RAGConfig,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    async def allow_guard(_pool: Any, _config: RAGConfig, tenant_id: str) -> None:
        assert tenant_id == "tenant-a"

    class FakeQueue:
        def __init__(self, _pool: Any) -> None:
            pass

        async def retry_failed(self, tenant_id: str, operation_id: str) -> dict[str, str]:
            assert tenant_id == "tenant-a"
            assert operation_id == "op-malformed"
            return {"status": "retryable"}

        async def claim(
            self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
        ) -> Any:
            assert tenant_id == "tenant-a"
            assert owner_id == "graph-queue-retry"
            assert operation_id == "op-malformed"
            return SimpleNamespace(operation=SimpleNamespace(tenant_id="tenant-a"))

        async def apply(self, _claim: Any, _handler: Any) -> dict[str, Any]:
            return {"result": {"status": "completed without explicit accepted entry"}}

    monkeypatch.setattr(cli_graph, "get_settings", lambda: config)
    monkeypatch.setattr(cli_graph, "effective_tenant_runtime_config", _identity_effective_config)
    monkeypatch.setattr(cli_graph, "ensure_graph_write_allowed", allow_guard)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", FakeQueue)
    config.rag_graph_write_queue_enabled = True

    payload = await cli_graph.graph_queue_retry_payload(
        argparse.Namespace(tenant="tenant-a", operation_id="op-malformed"),
        pool=AcquireCapablePool(),
    )

    assert payload["status"] == "error"
    assert payload["completed_count"] == 0
    assert payload["failed_count"] == 1


@pytest.mark.asyncio
async def test_cli_retry_identity_ignores_only_generated_creation_timestamps() -> None:
    from dataclasses import replace
    from datetime import timedelta

    from triple_hybrid_rag.cli_graph import _candidate_fact_from_payload
    from triple_hybrid_rag.graph.durable_queue import operation_payload_hash
    from triple_hybrid_rag.graph.queued_writer import queued_fact_promote_command

    class CapturedCommandError(Exception):
        pass

    class CaptureQueue:
        def __init__(self) -> None:
            self.operations: list[Any] = []

        async def execute(self, operation: Any, handler: Any, **kwargs: Any) -> Any:
            self.operations.append(operation)
            raise CapturedCommandError

    async def allow(*args: Any) -> None:
        pass

    data = {
        "subject": "Alpha",
        "predicate": "supports",
        "object_value": "Beta",
        "document_id": "document-a",
        "chunk_id": "chunk-a",
        "confidence": 0.9,
        "evidence": [{"document_id": "document-a", "chunk_id": "chunk-a"}],
    }
    queue = CaptureQueue()
    config = cast(Any, RAGConfig)(_env_file=None)
    for index in range(3):
        candidate = _candidate_fact_from_payload(data, tenant_id="tenant-a")
        candidate.created_at += timedelta(days=index)
        candidate.evidence_links[0] = replace(
            candidate.evidence_links[0],
            created_at=candidate.evidence_links[0].created_at + timedelta(days=index),
        )
        if index == 2:
            candidate.confidence = 0.8
        with pytest.raises(CapturedCommandError):
            await queued_fact_promote_command(
                queue=queue,
                pool=object(),
                config=config,
                candidate=candidate,
                manual_review_approved=True,
                operation_id="same-cli-request",
                created_at_from_queue=True,
                execution_guard=allow,
            )
    assert operation_payload_hash(queue.operations[0]) == operation_payload_hash(
        queue.operations[1]
    )
    assert operation_payload_hash(queue.operations[0]) != operation_payload_hash(
        queue.operations[2]
    )
