from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any

import pytest

from triple_hybrid_rag.cli_graph import (
    graph_queue_recover_payload,
    graph_queue_retry_payload,
    graph_queue_status_payload,
    register_graph_commands,
)
from triple_hybrid_rag.graph.write_queue import GraphWriteQueueState


class _Settings:
    rag_graph_write_queue_enabled = False


class _Pool:
    pass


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
            active_scopes=(f"{tenant_id}:topic:entity",),
            entries=(),
            limit=limit,
        )


class _DurableQueue:
    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.claims = ["claim-a", None]
        self.retry_calls: list[tuple[str, str]] = []
        self.claim_calls: list[tuple[str, str, str | None]] = []
        self.apply_calls: list[tuple[str, Any]] = []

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


@pytest.fixture(autouse=True)
def _patch_effective_config_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    async def identity_loader(pool: Any, *, tenant_id: str, base_config: Any) -> Any:
        return base_config

    monkeypatch.setattr(cli_graph, "effective_tenant_runtime_config", identity_loader)


def _args(command: str, **overrides: Any) -> argparse.Namespace:
    values = {"command": command, "tenant": "tenant-a", "limit": 100, "json": True}
    values.update(overrides)
    return argparse.Namespace(**values)


def test_register_graph_queue_recover_and_retry_commands() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    register_graph_commands(subparsers)

    recover = parser.parse_args(
        ["graph-queue-recover", "--tenant", "tenant-a", "--limit", "5", "--json"]
    )
    retry = parser.parse_args(
        ["graph-queue-retry", "--tenant", "tenant-a", "--operation-id", "op-a", "--json"]
    )
    assert recover.command == "graph-queue-recover"
    assert recover.tenant == "tenant-a"
    assert recover.limit == 5
    assert retry.command == "graph-queue-retry"
    assert retry.operation_id == "op-a"


@pytest.mark.asyncio
async def test_status_flag_off_preserves_legacy_audit_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    monkeypatch.setattr(cli_graph, "get_settings", lambda: _Settings())
    monkeypatch.setattr(cli_graph, "AuditGraphWriteQueueStatusReader", _AuditReader)

    payload = await graph_queue_status_payload(_args("graph-queue-status"), pool=_Pool())

    assert set(payload) == {"command", "external_services_used", "tenant_id", "status", "queue"}
    assert payload["status"] == "active"
    assert payload["queue"]["enabled"] is False


@pytest.mark.asyncio
async def test_status_flag_on_reads_durable_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    settings = _Settings()
    settings.rag_graph_write_queue_enabled = True
    monkeypatch.setattr(cli_graph, "get_settings", lambda: settings)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", _DurableQueue)

    payload = await graph_queue_status_payload(_args("graph-queue-status"), pool=_Pool())

    assert payload["status"] == "completed"
    assert payload["queue"]["enabled"] is True


@pytest.mark.asyncio
async def test_recover_checks_runtime_guard_then_claims_and_applies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    settings = _Settings()
    guard_calls: list[tuple[Any, Any, str]] = []

    async def allow(pool: Any, config: Any, tenant_id: str) -> None:
        guard_calls.append((pool, config, tenant_id))

    async def handle(operation: Any, conn: Any, *, config: Any) -> dict[str, Any]:
        return {
            "operation_id": operation.operation_id,
            "config_forwarded": config is settings,
            "conn_label": conn.label,
            "tenant_id": operation.tenant_id,
        }

    monkeypatch.setattr(cli_graph, "get_settings", lambda: settings)
    monkeypatch.setattr(cli_graph, "ensure_graph_write_allowed", allow)
    monkeypatch.setattr(cli_graph, "handle_graph_write", handle)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", _DurableQueue)

    payload = await graph_queue_recover_payload(_args("graph-queue-recover", limit=5), pool=_Pool())

    assert guard_calls[0][1] is settings
    assert guard_calls[0][2] == "tenant-a"
    assert payload["status"] == "pass"
    assert payload["recovered_count"] == 1
    assert payload["results"][0]["result"]["handled"] == {
        "operation_id": "claim-a",
        "config_forwarded": True,
        "conn_label": "queue-conn",
        "tenant_id": "tenant-a",
    }


@pytest.mark.asyncio
async def test_retry_marks_failed_then_claims_specific_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    queues: list[_DurableQueue] = []

    class Queue(_DurableQueue):
        def __init__(self, pool: Any) -> None:
            super().__init__(pool)
            queues.append(self)

    settings = _Settings()

    async def allow(pool: Any, config: Any, tenant_id: str) -> None:
        return None

    async def handle(operation: Any, conn: Any, *, config: Any) -> dict[str, Any]:
        return {
            "operation_id": operation.operation_id,
            "config_forwarded": config is settings,
            "conn_label": conn.label,
            "tenant_id": operation.tenant_id,
        }

    monkeypatch.setattr(cli_graph, "get_settings", lambda: settings)
    monkeypatch.setattr(cli_graph, "ensure_graph_write_allowed", allow)
    monkeypatch.setattr(cli_graph, "handle_graph_write", handle)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", Queue)

    payload = await graph_queue_retry_payload(
        _args("graph-queue-retry", operation_id="op-a"), pool=_Pool()
    )

    assert payload["status"] == "pass"
    assert payload["result"]["result"]["handled"] == {
        "operation_id": "retry-claim",
        "config_forwarded": True,
        "conn_label": "queue-conn",
        "tenant_id": "tenant-a",
    }
    assert queues[0].retry_calls == [("tenant-a", "op-a")]
    assert queues[0].claim_calls == [("tenant-a", "graph-queue-retry", "op-a")]


@pytest.mark.asyncio
async def test_recover_counts_malformed_apply_result_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    class MalformedQueue(_DurableQueue):
        async def apply(self, claim: SimpleNamespace, handler: Any) -> dict[str, Any]:
            self.apply_calls.append((claim.operation_id, handler))
            return {"result": {"claim": claim.operation_id}}

    async def allow(pool: Any, config: Any, tenant_id: str) -> None:
        return None

    monkeypatch.setattr(cli_graph, "get_settings", lambda: _Settings())
    monkeypatch.setattr(cli_graph, "ensure_graph_write_allowed", allow)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", MalformedQueue)

    payload = await graph_queue_recover_payload(_args("graph-queue-recover", limit=1), pool=_Pool())

    assert payload["status"] == "error"
    assert payload["recovered_count"] == 0
    assert payload["completed_count"] == 0
    assert payload["failed_count"] == 1


@pytest.mark.asyncio
async def test_recover_rejects_bool_and_nonintegral_float_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    monkeypatch.setattr(cli_graph, "get_settings", lambda: _Settings())

    for bad_limit in (True, 1.5):
        payload = await graph_queue_recover_payload(
            _args("graph-queue-recover", limit=bad_limit), pool=_Pool()
        )

        assert payload["status"] == "error"
        assert payload["error"]["type"] == "ValueError"
        assert "integer" in payload["error"]["message"]


@pytest.mark.asyncio
async def test_recover_rejects_foreign_tenant_claim_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    class ForeignTenantQueue(_DurableQueue):
        async def claim(
            self, tenant_id: str, *, owner_id: str, operation_id: str | None = None
        ) -> SimpleNamespace | None:
            self.claim_calls.append((tenant_id, owner_id, operation_id))
            return SimpleNamespace(operation_id="foreign-op", tenant_id="tenant-b")

    handle_calls: list[Any] = []

    async def allow(pool: Any, config: Any, tenant_id: str) -> None:
        return None

    async def handle(operation: Any, conn: Any, *, config: Any) -> dict[str, Any]:
        handle_calls.append((operation, conn, config))
        return {"unexpected": True}

    monkeypatch.setattr(cli_graph, "get_settings", lambda: _Settings())
    monkeypatch.setattr(cli_graph, "ensure_graph_write_allowed", allow)
    monkeypatch.setattr(cli_graph, "handle_graph_write", handle)
    monkeypatch.setattr(cli_graph, "PostgresGraphWriteQueue", ForeignTenantQueue)

    payload = await graph_queue_recover_payload(_args("graph-queue-recover", limit=1), pool=_Pool())

    assert payload["status"] == "error"
    assert payload["error"]["type"] == "ValueError"
    assert handle_calls == []


@pytest.mark.asyncio
async def test_recover_rejects_unbounded_limit_before_queue_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.cli_graph as cli_graph

    monkeypatch.setattr(cli_graph, "get_settings", lambda: _Settings())

    payload = await graph_queue_recover_payload(
        _args("graph-queue-recover", limit=101), pool=_Pool()
    )

    assert payload["status"] == "error"
    assert payload["error"]["type"] == "ValueError"
