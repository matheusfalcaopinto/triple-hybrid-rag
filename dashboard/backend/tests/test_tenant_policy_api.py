"""Dashboard API tests for tenant policy resolution."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_A_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}
DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
PARENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")
CHILD_ID = uuid.UUID("00000000-0000-0000-0000-000000000003")
ENTITY_ID = uuid.UUID("00000000-0000-0000-0000-000000000004")
RELATED_ENTITY_ID = uuid.UUID("00000000-0000-0000-0000-000000000005")
RELATION_ID = uuid.UUID("00000000-0000-0000-0000-000000000006")


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("dashboard_backend_main_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeConnection:
    def __init__(self) -> None:
        self.fetchval_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []

    async def fetchval(self, *args: Any) -> int:
        self.fetchval_calls.append(args)
        return 0

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        sql = _sql(args)
        if "from rag_documents" in sql:
            return {
                "id": DOCUMENT_ID,
                "tenant_id": "tenant-a",
                "file_name": None,
                "file_path": None,
                "collection": "general",
                "title": "Tenant A document",
                "ingestion_status": "completed",
                "created_at": datetime(2026, 4, 28, 12, 0, 0),
                "updated_at": datetime(2026, 4, 28, 12, 0, 0),
            }
        if "from rag_entities" in sql:
            return {
                "id": ENTITY_ID,
                "name": "Tenant A Entity",
                "entity_type": "ORG",
                "tenant_id": "tenant-a",
                "metadata": {},
            }
        return None

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = _sql(args)
        if "from rag_parent_chunks" in sql:
            return [
                {
                    "id": PARENT_ID,
                    "index_in_document": 0,
                    "text": "parent text",
                    "token_count": 2,
                    "page_start": 1,
                    "section_heading": "Intro",
                }
            ]
        if "from rag_child_chunks" in sql and "select id" in sql:
            return [{"id": CHILD_ID}]
        if "from rag_child_chunks" in sql:
            return [
                {
                    "id": CHILD_ID,
                    "parent_id": PARENT_ID,
                    "index_in_parent": 0,
                    "text": "child text",
                    "token_count": 2,
                    "page": 1,
                    "modality": "text",
                    "content_hash": "hash",
                    "has_image": False,
                }
            ]
        if "from rag_entities e" in sql and "join rag_entity_mentions" in sql:
            return [
                {
                    "id": ENTITY_ID,
                    "name": "Tenant A Entity",
                    "entity_type": "ORG",
                    "child_chunk_id": CHILD_ID,
                    "char_start": 0,
                    "char_end": 4,
                    "confidence": 1.0,
                }
            ]
        if "from rag_entities e" in sql:
            return [
                {
                    "id": ENTITY_ID,
                    "name": "Tenant A Entity",
                    "entity_type": "ORG",
                    "mention_count": 1,
                    "metadata": {},
                },
                {
                    "id": RELATED_ENTITY_ID,
                    "name": "Related Entity",
                    "entity_type": "ORG",
                    "mention_count": 1,
                    "metadata": {},
                },
            ]
        if "from rag_entity_mentions m" in sql:
            return [
                {
                    "child_chunk_id": CHILD_ID,
                    "char_start": 0,
                    "char_end": 4,
                    "confidence": 1.0,
                    "chunk_text": "child text",
                    "file_name": "tenant-a.txt",
                }
            ]
        if "from rag_relations r" in sql and "target_id" in sql:
            return [
                {
                    "id": RELATION_ID,
                    "relation_type": "mentions",
                    "confidence": 1.0,
                    "target_id": RELATED_ENTITY_ID,
                    "target_name": "Related Entity",
                    "target_type": "ORG",
                    "metadata": {},
                }
            ]
        if "from rag_relations r" in sql and "source_id" in sql:
            return [
                {
                    "id": RELATION_ID,
                    "relation_type": "mentions",
                    "confidence": 1.0,
                    "source_id": RELATED_ENTITY_ID,
                    "source_name": "Related Entity",
                    "source_type": "ORG",
                    "metadata": {},
                }
            ]
        if "from rag_relations r" in sql:
            return [
                {
                    "id": RELATION_ID,
                    "subject_entity_id": ENTITY_ID,
                    "object_entity_id": RELATED_ENTITY_ID,
                    "relation_type": "mentions",
                    "confidence": 1.0,
                    "source_name": "Tenant A Entity",
                    "source_type": "ORG",
                    "target_name": "Related Entity",
                    "target_type": "ORG",
                    "metadata": {},
                }
            ]
        return []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "DELETE 1"


def _sql(call_args: tuple[Any, ...]) -> str:
    return str(call_args[0]).lower()


class FakeAcquire(AbstractAsyncContextManager[FakeConnection]):
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


def _configure_app(monkeypatch: Any, main_module: Any, pool: FakePool) -> None:
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config,
        tenant_configs={"default": {}, "tenant-a": {}},
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None


def _assert_tenant_bound(calls: list[tuple[Any, ...]], tenant_id: str) -> None:
    assert calls
    assert all(tenant_id in call[1:] for call in calls)


def test_x_tenant_header_without_subject_context_is_denied(monkeypatch: Any) -> None:
    main = _load_dashboard_main()

    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            "/api/database/stats",
            headers={"X-Tenant-ID": "tenant-a"},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "subject_tenant_not_allowed"
    assert pool.connection.fetchval_calls == []


def test_authorized_subject_header_resolves_tenant_through_policy(monkeypatch: Any) -> None:
    main = _load_dashboard_main()

    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            "/api/database/stats",
            headers={
                **TENANT_A_HEADERS,
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json()["documents"] == 0
    assert pool.connection.fetchval_calls
    assert all(call[1] == "tenant-a" for call in pool.connection.fetchval_calls)


def test_document_details_secondary_queries_include_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            f"/api/database/documents/{DOCUMENT_ID}/details",
            headers=TENANT_A_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    _assert_tenant_bound(pool.connection.fetchrow_calls, "tenant-a")
    _assert_tenant_bound(pool.connection.fetch_calls, "tenant-a")


def test_graph_data_relation_fetch_includes_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get("/api/graph/data", headers=TENANT_A_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    relation_calls = [
        call for call in pool.connection.fetch_calls if "from rag_relations" in _sql(call)
    ]
    _assert_tenant_bound(relation_calls, "tenant-a")


def test_graph_entity_secondary_queries_include_tenant(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            f"/api/graph/entity/{ENTITY_ID}",
            headers=TENANT_A_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    _assert_tenant_bound(pool.connection.fetchrow_calls, "tenant-a")
    _assert_tenant_bound(pool.connection.fetch_calls, "tenant-a")


def test_delete_document_cleanup_queries_are_tenant_scoped(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).delete(
            f"/api/database/documents/{DOCUMENT_ID}",
            headers=TENANT_A_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    _assert_tenant_bound(pool.connection.fetchrow_calls, "tenant-a")
    _assert_tenant_bound(pool.connection.fetch_calls, "tenant-a")
    _assert_tenant_bound(pool.connection.execute_calls, "tenant-a")
