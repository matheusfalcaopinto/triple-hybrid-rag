"""Task 14 backend contract regression coverage across repaired dashboard surfaces."""

# pyright: reportImplicitRelativeImport=false, reportPrivateUsage=false
# ruff: noqa: E402,I001

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TESTS_ROOT = Path(__file__).resolve().parent
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from test_api_contracts import (
    FakeConnection,
    FakePool,
    FakeRetrievalService,
    TENANT_HEADERS,
    _clear_app,
    _configure_app,
    _load_dashboard_main,
    _sse_events,
)
from test_analytics_api import HAPPY_PAYLOADS
from test_pipeline_wizard_actions import (
    TENANT_HEADERS as WIZARD_ADMIN_HEADERS,
    _pipeline_payload,
    _wizard_payload,
)


class _TenantStrictConnection(FakeConnection):
    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        sql = str(args[0]).lower()
        if "select id, tenant_id, file_name, collection, title" in sql and args[2] != "tenant-a":
            return None
        if "select e.id, e.name, e.entity_type, e.tenant_id" in sql and args[2] != "tenant-a":
            return None
        return cast(dict[str, Any] | None, await super().fetchrow(*args))


class _TenantStrictPool(FakePool):
    def __init__(self) -> None:
        super().__init__()
        self.connection = _TenantStrictConnection()


class _AsyncWrongTenantDocumentConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[Any, ...]] = []
        self.closed = False

    async def fetchrow(self, *_args: Any) -> dict[str, Any]:
        return {
            "tenant_id": "tenant-a",
            "file_name": "contract.txt",
            "file_path": None,
            "id": "00000000-0000-0000-0000-000000000001",
            "collection": "general",
            "title": "Contract Doc",
            "ingestion_status": "completed",
            "created_at": datetime(2026, 6, 3, 12, 0, 0),
            "updated_at": datetime(2026, 6, 3, 12, 1, 0),
        }

    async def fetch(self, *_args: Any) -> list[dict[str, Any]]:
        return []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "DELETE 0"

    async def close(self) -> None:
        self.closed = True


def _install_asyncpg_document_connection(
    monkeypatch: Any, connection: _AsyncWrongTenantDocumentConnection
) -> None:
    fake_asyncpg = ModuleType("asyncpg")

    async def connect(_database_url: str) -> _AsyncWrongTenantDocumentConnection:
        return connection

    fake_asyncpg_any = cast(Any, fake_asyncpg)
    fake_asyncpg_any.connect = connect
    monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)


class _ForbiddenAsyncClient:
    def __init__(self, **_kwargs: Any) -> None:
        raise AssertionError("provider readiness attempted a real network client")


def test_task_14_provider_readiness_no_key_does_not_probe_network(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default", rag_embed_provider="jina", jina_api_key="")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config,
        tenant_configs={"default": {}, "tenant-a": {}},
    )
    main.app.state.allow_header_auth_fallback = True
    monkeypatch.setattr(main.httpx, "AsyncClient", _ForbiddenAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={"provider_kind": "embedding", "provider_name": "jina"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is False
    assert readiness["status"] == "not_ready"
    assert readiness["connection_attempted"] is False
    assert readiness["condition_status"]["Configured"] is False
    assert readiness["condition_status"]["Reachable"] is False


def test_task_14_analytics_invalid_payloads_return_structured_422_for_each_engine() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    for endpoint, payload in HAPPY_PAYLOADS.items():
        malformed = dict(payload)
        first_key = next(iter(malformed))
        malformed[first_key] = {"not": "the declared type"}
        response = client.post(endpoint, json=malformed)
        assert response.status_code == 422, (endpoint, response.text)
        detail = response.json()["detail"]
        assert isinstance(detail, list)
        assert any("body" in item["loc"] for item in detail)
        assert all("loc" in item and "msg" in item and "type" in item for item in detail)


def test_task_14_pipeline_and_wizard_invalid_inputs_have_exact_error_contracts() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    pipeline = _pipeline_payload()
    pipeline["edges"] = [{"id": "self", "source": "1", "target": "1"}]
    pipeline_response = client.post("/v1/pipelines/export", json=pipeline)

    wizard = _wizard_payload()
    wizard["retrieval"]["fusionMethod"] = "unsupported"
    wizard["reranking"]["rerankProvider"] = ""
    wizard_response = client.post("/v1/wizard/deploy", json=wizard, headers=WIZARD_ADMIN_HEADERS)
    runtime_overrides = dict(cast(Any, main)._runtime_config_overrides)

    _clear_app(main)

    assert pipeline_response.status_code == 422
    pipeline_detail = pipeline_response.json()["detail"]
    assert pipeline_detail["reason"] == "invalid_pipeline_graph"
    assert pipeline_detail["source"] == "dashboard-pipeline-editor"
    assert pipeline_detail["errors"] == [
        {"field": "edges", "message": "Edge self cannot connect a node to itself"}
    ]

    assert wizard_response.status_code == 422
    wizard_detail = wizard_response.json()["detail"]
    assert wizard_detail["reason"] == "invalid_wizard_deploy_draft"
    assert {tuple(error.items()) for error in wizard_detail["errors"]} == {
        tuple(
            {"field": "retrieval.fusionMethod", "message": "Fusion method is not supported"}.items()
        ),
        tuple(
            {
                "field": "reranking.rerankProvider",
                "message": "Reranking provider is required when reranking is enabled",
            }.items()
        ),
    }
    assert runtime_overrides == {}


def test_task_14_query_and_chat_stream_error_frames_are_terminal(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    async def fail_query(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("contract stream failure")

    monkeypatch.setattr(main, "_run_canonical_query", fail_query)
    client = TestClient(main.app)

    try:
        query_response = client.get("/v1/query/stream?query=smoke", headers=TENANT_HEADERS)
        chat_response = client.get(
            "/v1/chat/stream?query=smoke&agent=critic",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert query_response.status_code == 200
    assert query_response.headers["content-type"].startswith("text/event-stream")
    query_events = _sse_events(query_response.text)
    assert [name for name, _payload in query_events] == ["error"]
    query_payload = query_events[0][1]
    assert query_payload["event"] == "error"
    assert query_payload["done"] is True
    assert query_payload["complete"] is False
    assert query_payload["reason"] == "RuntimeError"
    assert "contract stream failure" not in query_response.text
    assert query_payload["discard_partial"] is True
    assert query_payload["stream_metadata"] == {"terminal": True}

    assert chat_response.status_code == 200
    assert chat_response.headers["content-type"].startswith("text/event-stream")
    chat_events = _sse_events(chat_response.text)
    assert [name for name, _payload in chat_events] == ["metadata", "error"]
    metadata_payload = chat_events[0][1]
    assert metadata_payload == {
        "agent": "critic",
        "event": "metadata",
        "reason": "agent_disabled",
        "surface": "bidirectional_chat",
        "tenant_id": "tenant-a",
    }
    chat_payload = chat_events[1][1]
    assert chat_payload["event"] == "error"
    assert chat_payload["done"] is True
    assert chat_payload["complete"] is False
    assert chat_payload["reason"] == "agent_disabled"
    assert chat_payload["stream_metadata"] == {
        "agent": "critic",
        "reason": "agent_disabled",
        "surface": "bidirectional_chat",
        "tenant_id": "tenant-a",
        "terminal": True,
    }


def test_task_14_history_crud_returns_stable_shapes() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)
    cast(Any, main).query_history.clear()

    created = client.post(
        "/v1/history",
        json={
            "query": "task 14 history",
            "results_count": 2,
            "timestamp": "2026-06-03T00:00:00+00:00",
        },
    )
    listed = client.get("/v1/history?limit=1")
    entry_id = created.json()["id"]
    deleted = client.delete(f"/v1/history/{entry_id}")
    missing = client.delete(f"/v1/history/{entry_id}")
    cleared = client.delete("/v1/history")

    assert created.status_code == 200
    assert set(created.json()) == {"id", "query", "results_count", "timestamp"}
    assert created.json()["timestamp"] == "2026-06-03T00:00:00+00:00"
    assert listed.status_code == 200
    assert listed.json()["entries"] == [created.json()]
    assert listed.json()["total"] == 1
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": entry_id, "status": "deleted"}
    assert missing.status_code == 404
    assert missing.json()["detail"] == "History entry not found"
    assert cleared.status_code == 200
    assert cleared.json() == {"cleared": 0, "status": "cleared"}


def test_task_14_gpu_telemetry_disabled_error_frame_is_single_terminal_event(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(_env_file=None, rag_gpu_telemetry_enabled=False),  # type: ignore[call-arg]
    )

    with TestClient(main.app).stream("GET", "/v1/telemetry/gpu") as response:
        body = next(response.iter_text())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert body.startswith("event: error\n")
    assert body.endswith("\n\n")
    payload = json.loads(body.split("data: ", 1)[1])
    assert payload == {"available": False, "reason": "GPU telemetry disabled in config"}


def test_task_14_v1_document_and_entity_routes_reject_wrong_tenant_before_destructive_work(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _TenantStrictPool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(main, "DOCUMENT_STORAGE_DIR", tmp_path)
    async_connection = _AsyncWrongTenantDocumentConnection()
    _install_asyncpg_document_connection(monkeypatch, async_connection)
    monkeypatch.setattr(
        main, "get_settings", lambda: SimpleNamespace(database_url="postgresql://fixture")
    )
    client = TestClient(main.app)
    document_id = "00000000-0000-0000-0000-000000000001"
    entity_id = "00000000-0000-0000-0000-000000000011"
    wrong_headers = {
        "X-Tenant-ID": "tenant-b",
        "X-Subject-ID": "bob",
        "X-Subject-Tenants": "tenant-b",
    }

    try:
        document_detail = client.get(f"/v1/documents/{document_id}/details", headers=wrong_headers)
        document_delete = client.delete(f"/v1/documents/{document_id}", headers=wrong_headers)
        entity_detail = client.get(f"/v1/graphs/entities/{entity_id}", headers=wrong_headers)
    finally:
        _clear_app(main)

    assert document_detail.status_code == 404
    assert document_detail.json()["detail"] == "Document not found"
    assert entity_detail.status_code == 404
    assert entity_detail.json()["detail"] == "Entity not found"
    assert document_delete.status_code == 404
    assert document_delete.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert async_connection.execute_calls == []
    assert not any(
        "delete from rag_documents" in str(call[0]).lower()
        for call in pool.connection.execute_calls
    )
