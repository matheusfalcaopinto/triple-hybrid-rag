"""RAG studio dashboard API tests."""

from __future__ import annotations

import importlib.util
import sys
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}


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
    spec = importlib.util.spec_from_file_location("dashboard_rag_studio_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[Any, ...]] = []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "INSERT 0 1"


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


class MissingFeedbackTableError(Exception):
    sqlstate = "42P01"


class MissingFeedbackTableConnection(FakeConnection):
    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        raise MissingFeedbackTableError("relation rag_dashboard_feedback does not exist")


class MissingFeedbackTablePool(FakePool):
    def __init__(self) -> None:
        self.connection = MissingFeedbackTableConnection()


def _configure_app(monkeypatch: Any, main_module: Any, pool: FakePool) -> None:
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main_module.app.state.allow_header_auth_fallback = True
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    if hasattr(main_module.app.state, "allow_header_auth_fallback"):
        delattr(main_module.app.state, "allow_header_auth_fallback")
    cast(Any, main_module)._policy_service = None


def test_feedback_records_all_studio_target_kinds_with_redacted_comments(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)
    raw_comment = "raw user note with provider token sk-test-secret"

    try:
        responses = [
            client.post(
                "/v1/feedback",
                json={
                    "trace_id": "trace-studio",
                    "subject": "alice",
                    "target_kind": target_kind,
                    "target_id": f"{target_kind}-1",
                    "rating": 1,
                    "outcome": "helpful",
                    "comment": raw_comment,
                },
                headers=TENANT_HEADERS,
            )
            for target_kind in ["answer", "citation", "entity", "relation"]
        ]
    finally:
        _clear_app(main)

    for response in responses:
        assert response.status_code == 201
        body = response.json()
        feedback = body["feedback"]
        assert feedback["tenant_id"] == "tenant-a"
        assert feedback["trace_id"] == "trace-studio"
        assert feedback["subject"] == "dashboard-user"
        assert feedback["target_id"] == f"{feedback['target_kind']}-1"
        assert feedback["rating"] == 1
        assert feedback["comment"].startswith("sha256:")
        assert feedback["persistence"] == {
            "status": "persisted",
            "target": "rag_dashboard_feedback",
            "reason": "ok",
        }
        assert raw_comment not in str(body)

    writes = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_dashboard_feedback" in str(call[0]).lower()
    ]
    assert len(writes) == 4
    assert {call[5] for call in writes} == {"answer", "citation", "entity", "relation"}
    for write in writes:
        assert write[2] == "tenant-a"
        assert write[3] == "trace-studio"
        assert write[4] == "dashboard-user"
        assert write[5] in {"answer", "citation", "entity", "relation"}
        assert write[6] == f"{write[5]}-1"
        assert str(write[9]).startswith("sha256:")
        assert raw_comment not in str(write)


def test_feedback_reports_deferred_persistence_when_table_is_absent(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = MissingFeedbackTablePool()
    _configure_app(monkeypatch, main, pool)
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/feedback",
            json={
                "trace_id": "trace-studio",
                "target_kind": "answer",
                "target_id": "answer-1",
                "rating": 1,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail == {
        "reason": "feedback_persistence_unavailable",
        "persistence": {
            "status": "deferred",
            "target": "rag_dashboard_feedback",
            "reason": "feedback_table_not_in_schema",
        },
    }
    assert len(pool.connection.execute_calls) == 1


def test_dashboard_schema_hook_defers_feedback_table_migrations() -> None:
    main = _load_dashboard_main()
    pool = FakePool()

    import asyncio

    asyncio.run(main._ensure_dashboard_schema(pool))

    assert pool.connection.execute_calls == []


def test_feedback_route_has_one_runtime_implementation() -> None:
    main = _load_dashboard_main()

    feedback_routes = [
        route
        for route in main.app.routes
        if getattr(route, "path", None) == "/v1/feedback"
        and "POST" in (getattr(route, "methods", None) or set())
    ]

    assert [route.name for route in feedback_routes] == ["v1_feedback"]
