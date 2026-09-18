from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import anyio
import pytest
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.graph_operations import (
    AuthorizedGraphOperationsContext,
    build_graph_write_queue_router,
)
from triple_hybrid_rag.graph.write_queue import (
    AuditGraphWriteQueueStatusReader as RealAuditGraphWriteQueueStatusReader,
)
from triple_hybrid_rag.graph.write_queue import (
    GraphWriteQueueState,
)


class _Config:
    rag_graph_write_queue_enabled = True


class _Pool:
    pass


class _AuditPool:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.calls.append((query, args))
        assert "FROM rag_audit_events" in query
        assert "FROM rag_graph_write_queue" not in query
        return [
            {
                "event_id": "audit-event-1",
                "action": "graph.write_queue.operation",
                "outcome": "pending",
                "metadata": {
                    "graph_write_queue": {
                        "operation": {
                            "operation_id": "legacy-op-1",
                            "tenant_id": "tenant-a",
                            "topic_id": "default",
                            "entity_id": "entity-a",
                            "operation_type": "upsert_relation",
                            "payload": {},
                            "metadata": {"source": "legacy-audit"},
                            "created_at": "2026-09-11T20:00:00Z",
                        },
                        "status": "pending",
                        "attempts": 0,
                        "updated_at": "2026-09-11T20:00:01Z",
                    }
                },
                "payload": {},
                "resource_id": "legacy-op-1",
                "created_at": datetime(2026, 9, 11, 20, 0, tzinfo=UTC),
            }
        ]


class _AuditReader:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def status(self, tenant_id: str, *, limit: int = 100) -> GraphWriteQueueState:
        return GraphWriteQueueState(
            enabled=False,
            pending_count=1,
            running_count=0,
            completed_count=0,
            failed_count=0,
            active_scopes=(tenant_id,),
            entries=(),
            limit=limit,
        )


class _Queue:
    instances: list[_Queue] = []

    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.claims = ["claim-a", None]
        self.retry_calls: list[tuple[str, str]] = []
        self.claim_calls: list[tuple[str, str, str | None]] = []
        self.apply_calls: list[tuple[str, Any]] = []
        self.instances.append(self)

    async def status(self, tenant_id: str, *, limit: int = 100) -> GraphWriteQueueState:
        return GraphWriteQueueState(
            enabled=True,
            pending_count=0,
            running_count=0,
            completed_count=1,
            failed_count=0,
            active_scopes=(),
            entries=(),
            limit=limit,
        )

    async def claim(
        self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
    ) -> SimpleNamespace | None:
        self.claim_calls.append((tenant_id, owner_id, operation_id))
        claim = self.claims.pop(0)
        if claim is None:
            return None
        return SimpleNamespace(operation_id=claim, tenant_id=tenant_id)

    async def apply(self, claim: SimpleNamespace, handler: Any) -> dict[str, Any]:
        self.apply_calls.append((claim.operation_id, handler))
        conn = SimpleNamespace(label="queue-conn")
        handled = handler(claim, conn)
        if hasattr(handled, "__await__"):
            handled = await handled
        return {
            "accepted": True,
            "entry": {"status": "completed"},
            "result": {"claim": claim.operation_id, "handled": handled},
        }

    async def retry_failed(self, tenant_id: str, operation_id: str) -> dict[str, str]:
        self.retry_calls.append((tenant_id, operation_id))
        self.claims = ["retry-claim"]
        return {"operation_id": operation_id, "status": "pending"}


def _context(
    *, tenant_id: str = "tenant-a", can_write: bool = True
) -> AuthorizedGraphOperationsContext:
    return AuthorizedGraphOperationsContext(
        config=cast(Any, _Config()),
        tenant_id=tenant_id,
        subject_id="user-a",
        pool=_Pool(),
        roles=("member",),
        can_write=can_write,
    )


def _client(context: AuthorizedGraphOperationsContext | None) -> TestClient:
    async def authorize(request: Request) -> AuthorizedGraphOperationsContext:
        if context is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="login required")
        return context

    app = FastAPI()
    app.include_router(build_graph_write_queue_router(authorize))
    return TestClient(app)


@pytest.fixture(autouse=True)
def _patch_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    import triple_hybrid_rag.api.graph_operations as graph_operations

    _Queue.instances.clear()

    async def allow(pool: Any, config: Any, tenant_id: str) -> None:
        if not getattr(config, "rag_graph_write_queue_enabled", False):
            raise PermissionError("graph write queue is disabled")

    async def handle(operation: Any, conn: Any, *, config: Any) -> dict[str, Any]:
        return {
            "operation_id": operation.operation_id,
            "config_forwarded": getattr(config, "rag_graph_write_queue_enabled", None),
            "conn_label": conn.label,
            "tenant_id": operation.tenant_id,
        }

    monkeypatch.setattr(graph_operations, "PostgresGraphWriteQueue", _Queue)
    monkeypatch.setattr(graph_operations, "AuditGraphWriteQueueStatusReader", _AuditReader)
    monkeypatch.setattr(graph_operations, "ensure_graph_write_allowed", allow)
    monkeypatch.setattr(graph_operations, "handle_graph_write", handle)


def test_status_uses_durable_queue_for_selected_authorized_tenant() -> None:
    response = _client(_context(tenant_id="tenant-a")).get("/v1/graph/write-queue?limit=5")

    assert response.status_code == 200
    body = response.json()
    assert body["tenant_id"] == "tenant-a"
    assert body["status"] == "completed"
    assert body["queue"]["enabled"] is True
    assert body["queue"]["limit"] == 5


def test_status_flag_off_preserves_legacy_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    import triple_hybrid_rag.api.graph_operations as graph_operations

    audit_pool = _AuditPool()
    context = _context()
    context = AuthorizedGraphOperationsContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=audit_pool,
        roles=context.roles,
        can_write=context.can_write,
    )
    cast(Any, context.config).rag_graph_write_queue_enabled = False
    monkeypatch.setattr(
        graph_operations,
        "AuditGraphWriteQueueStatusReader",
        RealAuditGraphWriteQueueStatusReader,
    )

    response = _client(context).get("/v1/graph/write-queue?limit=7")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "active"
    assert body["queue"]["enabled"] is False
    assert body["queue"]["pending_count"] == 1
    assert body["queue"]["limit"] == 7
    assert body["queue"]["entries"][0]["operation_id"] == "legacy-op-1"
    assert audit_pool.calls
    assert audit_pool.calls[0][1][0] == "tenant-a"


def test_status_missing_pool_is_unavailable() -> None:
    context = _context()
    context = AuthorizedGraphOperationsContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=None,
        roles=context.roles,
        can_write=context.can_write,
    )

    response = _client(context).get("/v1/graph/write-queue")

    assert response.status_code == 503
    assert response.json()["detail"] == "graph write queue status requires a durable pool"


def test_recover_requires_authenticated_context() -> None:
    response = _client(None).post("/v1/graph/write-queue/recover", json={"limit": 1})

    assert response.status_code == 401


def test_recover_requires_write_membership() -> None:
    response = _client(_context(can_write=False)).post(
        "/v1/graph/write-queue/recover", json={"limit": 1}
    )

    assert response.status_code == 403


def test_recover_requires_runtime_gate_and_flag() -> None:
    context = _context()
    cast(Any, context.config).rag_graph_write_queue_enabled = False

    response = _client(context).post("/v1/graph/write-queue/recover", json={"limit": 1})

    assert response.status_code == 409
    assert response.json()["detail"] == "graph write queue is disabled"


def test_recover_claims_and_applies_bounded_operations() -> None:
    response = _client(_context(tenant_id="tenant-b")).post(
        "/v1/graph/write-queue/recover", json={"limit": 2}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["tenant_id"] == "tenant-b"
    assert body["recovered_count"] == 1
    assert body["results"][0]["result"]["handled"] == {
        "operation_id": "claim-a",
        "config_forwarded": True,
        "conn_label": "queue-conn",
        "tenant_id": "tenant-b",
    }
    assert _Queue.instances[0].claim_calls == [
        ("tenant-b", "graph-write-queue-api:user-a", None),
        ("tenant-b", "graph-write-queue-api:user-a", None),
    ]


def test_recover_counts_malformed_apply_result_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.api.graph_operations as graph_operations

    class MalformedQueue(_Queue):
        async def apply(self, claim: SimpleNamespace, handler: Any) -> dict[str, Any]:
            self.apply_calls.append((claim.operation_id, handler))
            return {"result": {"claim": claim.operation_id}}

    monkeypatch.setattr(graph_operations, "PostgresGraphWriteQueue", MalformedQueue)

    response = _client(_context()).post("/v1/graph/write-queue/recover", json={"limit": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error"
    assert body["recovered_count"] == 0
    assert body["completed_count"] == 0
    assert body["failed_count"] == 1


def test_status_rejects_bool_and_nonintegral_float_limits_directly() -> None:
    from triple_hybrid_rag.api.graph_operations import graph_write_queue_status_payload

    async def call_with_limit(bad_limit: Any) -> None:
        await graph_write_queue_status_payload(_context(), limit=bad_limit)

    for bad_limit in cast(tuple[Any, ...], (True, 1.5)):
        with pytest.raises(ValueError, match="integer"):
            anyio.run(call_with_limit, bad_limit)


def test_recover_rejects_foreign_tenant_claim_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.api.graph_operations as graph_operations

    class ForeignTenantQueue(_Queue):
        async def claim(
            self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
        ) -> SimpleNamespace | None:
            self.claim_calls.append((tenant_id, owner_id, operation_id))
            return SimpleNamespace(operation_id="foreign-op", tenant_id="tenant-b")

    handle_calls: list[Any] = []

    async def handle(operation: Any, conn: Any, *, config: Any) -> dict[str, Any]:
        handle_calls.append((operation, conn, config))
        return {"unexpected": True}

    monkeypatch.setattr(graph_operations, "PostgresGraphWriteQueue", ForeignTenantQueue)
    monkeypatch.setattr(graph_operations, "handle_graph_write", handle)

    response = _client(_context(tenant_id="tenant-a")).post(
        "/v1/graph/write-queue/recover", json={"limit": 1}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "queued graph write tenant does not match authorized tenant"
    assert handle_calls == []


def test_recover_rejects_unbounded_limit() -> None:
    response = _client(_context()).post("/v1/graph/write-queue/recover", json={"limit": 101})

    assert response.status_code == 422
    assert not _Queue.instances


def test_retry_marks_failed_then_claims_specific_operation() -> None:
    response = _client(_context()).post(
        "/v1/graph/write-queue/retry", json={"operation_id": "op-a"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["operation_id"] == "op-a"
    assert body["result"]["result"]["handled"] == {
        "operation_id": "retry-claim",
        "config_forwarded": True,
        "conn_label": "queue-conn",
        "tenant_id": "tenant-a",
    }
    assert _Queue.instances[0].retry_calls == [("tenant-a", "op-a")]
    assert _Queue.instances[0].claim_calls == [("tenant-a", "graph-write-queue-api:user-a", "op-a")]
