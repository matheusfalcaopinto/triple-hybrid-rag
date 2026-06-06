"""Task 12 dashboard runtime surface contracts."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        fake_python_multipart.__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("task_12_dashboard_main", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Task12Connection:
    def __init__(self, tenant_id: str = "tenant-a") -> None:
        self.tenant_id = tenant_id
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []
        self.closed = False

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_documents" in sql:
            return {
                "id": args[1],
                "tenant_id": self.tenant_id,
                "file_name": "contract.txt",
                "file_path": None,
                "collection": "general",
                "title": "Contract Doc",
                "ingestion_status": "completed",
                "created_at": datetime(2026, 6, 3, 12, 0, 0),
                "updated_at": datetime(2026, 6, 3, 12, 1, 0),
            }
        if "from rag_entities" in sql:
            return {
                "id": args[1],
                "name": "Entity A",
                "entity_type": "ORG",
                "tenant_id": self.tenant_id,
            }
        return None

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = str(args[0]).lower()
        if "select id from rag_child_chunks" in sql:
            return []
        if "from rag_parent_chunks" in sql or "from rag_child_chunks" in sql:
            return []
        if "from rag_entities e" in sql and "join rag_entity_mentions" not in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "name": "Entity A",
                    "entity_type": "ORG",
                    "mention_count": 1,
                }
            ]
        if "from rag_relations" in sql:
            return []
        return []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "DELETE 0"

    async def close(self) -> None:
        self.closed = True


def _install_asyncpg(monkeypatch: Any, connection: Task12Connection) -> None:
    fake_asyncpg = ModuleType("asyncpg")

    async def connect(_database_url: str) -> Task12Connection:
        return connection

    fake_asyncpg.connect = connect
    monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)


def test_htmx_search_returns_explicit_degraded_html_without_fake_hits(monkeypatch: Any) -> None:
    from dashboard.htmx import routes

    async def fake_retrieve(_request: Any, _query: str) -> tuple[list[dict[str, Any]], str]:
        return [], "Search backend unavailable: fixture"

    monkeypatch.setattr(routes, "_retrieve_results", fake_retrieve)
    app = FastAPI()
    app.include_router(routes.htmx_router)
    response = TestClient(app).get("/htmx/search?q=smoke")

    assert response.status_code == 200
    assert "Search backend unavailable: fixture" in response.text
    assert "Triple-hybrid RAG combines lexical search" not in response.text


def test_document_detail_delete_and_download_reject_wrong_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    connection = Task12Connection(tenant_id="tenant-a")
    _install_asyncpg(monkeypatch, connection)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(database_url="postgresql://fixture"))
    client = TestClient(main.app)
    doc_id = "00000000-0000-0000-0000-000000000001"

    detail_response = client.get(
        f"/api/database/documents/{doc_id}/details",
        headers={"X-Tenant-ID": "tenant-b"},
    )
    delete_response = client.delete(
        f"/api/database/documents/{doc_id}",
        headers={"X-Tenant-ID": "tenant-b"},
    )
    download_response = client.get(
        f"/api/documents/{doc_id}/download",
        headers={"X-Tenant-ID": "tenant-b"},
    )

    assert detail_response.status_code == 404
    assert detail_response.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert delete_response.status_code == 404
    assert delete_response.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert download_response.status_code == 404
    assert download_response.json()["detail"]["reason"] == "document_not_found_for_tenant"
    assert connection.execute_calls == []


def test_graph_data_and_entity_detail_are_tenant_scoped(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    connection = Task12Connection(tenant_id="tenant-a")
    _install_asyncpg(monkeypatch, connection)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(database_url="postgresql://fixture"))
    client = TestClient(main.app)

    graph_response = client.get("/api/graph/data", headers={"X-Tenant-ID": "tenant-a"})
    entity_response = client.get(
        "/api/graph/entity/00000000-0000-0000-0000-000000000011",
        headers={"X-Tenant-ID": "tenant-b"},
    )

    assert graph_response.status_code == 200
    assert graph_response.json()["nodes"][0]["id"] == "00000000-0000-0000-0000-000000000011"
    assert any("tenant-a" in {str(arg) for arg in call[1:]} for call in connection.fetch_calls)
    assert entity_response.status_code == 404
    assert entity_response.json()["detail"]["reason"] == "entity_not_found_for_tenant"


def test_gpu_telemetry_stream_reports_unavailable_without_gpu(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(rag_gpu_telemetry_enabled=False),
    )
    client = TestClient(main.app)

    with client.stream("GET", "/v1/telemetry/gpu") as response:
        body = next(response.iter_text())

    assert response.status_code == 200
    assert '"available": false' in body
    assert "GPU telemetry disabled in config" in body
