"""LLM provider profile contract tests for the dashboard backend."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
    "X-Subject-Roles": "owner",
}
FOREIGN_TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-b",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-b",
    "X-Subject-Roles": "owner",
}
RAW_SECRET = "test-secret-key"
EXPECTED_PROVIDER_TYPES = {
    "openai_compatible",
    "local_vrag",
    "ollama",
    "anthropic",
}


def _json_arg(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    return {}


EXPECTED_READ_FIELDS = {
    "id",
    "tenant_id",
    "provider_type",
    "provider_kind",
    "display_name",
    "base_url",
    "model",
    "config",
    "has_api_key",
    "secret_updated_at",
    "is_active",
    "readiness_status",
    "readiness_checked_at",
    "dimensions",
    "task_query",
    "task_passage",
    "top_n",
    "created_at",
    "updated_at",
}


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


class _FakeProfileConn:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.operation_log: list[tuple[str, tuple[Any, ...]]] = []
        self.bootstrap_calls = 0

    def seed_profile(self, profile: dict[str, Any]) -> None:
        self.rows[str(profile["id"])] = dict(profile)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        self.operation_log.append(("BEGIN", ()))
        try:
            yield
        except Exception:
            self.operation_log.append(("ROLLBACK", ()))
            raise
        self.operation_log.append(("COMMIT", ()))

    def _rows_for_tenant(self, tenant_id: str) -> list[dict[str, Any]]:
        rows = [
            row
            for row in self.rows.values()
            if row["tenant_id"] == tenant_id and row.get("deleted_at") is None
        ]
        return sorted(rows, key=lambda row: (str(row.get("created_at") or ""), row["display_name"]))

    async def execute(self, query: str, *args: Any) -> str:
        self.operation_log.append((query, args))
        normalized = " ".join(query.lower().split())
        if "rag_llm_provider_profiles" not in normalized:
            return "OK"
        if "insert into rag_llm_provider_profiles" in normalized:
            self.bootstrap_calls += 1
            profile_id = str(args[0]) if args else str(UUID(int=0))
            tenant_id = str(args[1]) if len(args) > 1 else "tenant-a"
            provider_type = str(args[2]) if len(args) > 2 else "openai_compatible"
            display_name = str(args[3]) if len(args) > 3 else "Bootstrap OpenAI-compatible"
            if "provider_kind" in normalized:
                has_api_key = bool(args[9]) if len(args) > 9 else False
                secret_updated_at = args[10] if len(args) > 10 else None
                is_active = False
                readiness_status = str(args[12]) if len(args) > 12 else "not_ready"
                readiness_checked_at = None
                created_at = args[11] if len(args) > 11 else "2026-05-08T00:00:00+00:00"
                updated_at = created_at
                api_key = args[7] if len(args) > 7 else None
                provider_kind = str(args[13]) if len(args) > 13 else "llm"
                dimensions = args[14] if len(args) > 14 else None
                task_query = str(args[15]) if len(args) > 15 and args[15] is not None else None
                task_passage = str(args[16]) if len(args) > 16 and args[16] is not None else None
                top_n = args[17] if len(args) > 17 else None
            else:
                has_api_key = bool(args[7]) if len(args) > 7 else False
                secret_updated_at = args[8] if len(args) > 8 else None
                is_active = bool(args[9]) if len(args) > 9 else False
                readiness_status = str(args[10]) if len(args) > 10 else "not_ready"
                readiness_checked_at = args[11] if len(args) > 11 else None
                created_at = args[12] if len(args) > 12 else "2026-05-08T00:00:00+00:00"
                updated_at = args[13] if len(args) > 13 else created_at
                api_key = args[14] if len(args) > 14 else None
                provider_kind = "llm"
                dimensions = None
                task_query = None
                task_passage = None
                top_n = None
            inserted_row: dict[str, Any] = {
                "id": profile_id,
                "tenant_id": tenant_id,
                "provider_type": provider_type,
                "display_name": display_name,
                "base_url": str(args[4]) if len(args) > 4 else "https://api.openai.com/v1",
                "model": str(args[5]) if len(args) > 5 else "gpt-4.1-mini",
                "config": _json_arg(args[6]) if len(args) > 6 else {},
                "has_api_key": has_api_key,
                "secret_updated_at": secret_updated_at,
                "is_active": is_active,
                "readiness_status": readiness_status,
                "readiness_checked_at": readiness_checked_at,
                "created_at": created_at,
                "updated_at": updated_at,
                "deleted_at": None,
                "api_key": api_key,
                "provider_kind": provider_kind,
                "dimensions": dimensions,
                "task_query": task_query,
                "task_passage": task_passage,
                "top_n": top_n,
            }
            self.rows[profile_id] = inserted_row
            return "INSERT 0 1"
        if normalized.startswith("delete") and "rag_llm_provider_profiles" in normalized:
            profile_id = str(args[0]) if args else ""
            row = self.rows.get(profile_id)
            if row is None:
                return "DELETE 0"
            row["deleted_at"] = "2026-05-08T00:00:00+00:00"
            row["is_active"] = False
            return "DELETE 1"
        if "update" in normalized and "rag_llm_provider_profiles" in normalized:
            if "readiness_payload" in normalized and "provider_type = $1" not in normalized:
                profile_id = str(args[-1]) if args else ""
                row = self.rows.get(profile_id)
                if row is None:
                    return "UPDATE 0"
                row["readiness_status"] = str(args[0])
                row["readiness_payload"] = _json_arg(args[1])
                row["readiness_checked_at"] = args[2]
                row["updated_at"] = args[2]
                return "UPDATE 1"
            if "set deleted_at =" in normalized:
                profile_id = str(args[0]) if args else ""
                tenant_id = str(args[1]) if len(args) > 1 else ""
                row = self.rows.get(profile_id)
                if row is None or row["tenant_id"] != tenant_id:
                    return "UPDATE 0"
                row["deleted_at"] = "2026-05-08T00:00:00+00:00"
                row["is_active"] = False
                return "UPDATE 1"
            if "set is_active = false" in normalized:
                tenant_id = str(args[0]) if args else ""
                profile_id = str(args[1]) if len(args) > 1 else ""
                deactivate_provider_kind = (
                    str(args[3]) if "id !=" in normalized and len(args) > 3 else None
                )
                for existing_id, existing in self.rows.items():
                    if (
                        existing["tenant_id"] == tenant_id
                        and existing.get("deleted_at") is None
                        and (
                            ("id !=" in normalized and existing_id != profile_id)
                            or ("id !=" not in normalized and existing_id == profile_id)
                        )
                        and (
                            deactivate_provider_kind is None
                            or existing.get("provider_kind", "llm") == deactivate_provider_kind
                        )
                    ):
                        existing["is_active"] = False
                return "UPDATE 1"
            if "set is_active = true" in normalized:
                tenant_id = str(args[0]) if args else ""
                profile_id = str(args[1]) if len(args) > 1 else ""
                row = self.rows.get(profile_id)
                if (
                    row is None
                    or row["tenant_id"] != tenant_id
                    or row.get("deleted_at") is not None
                ):
                    return "UPDATE 0"
                provider_kind = str(row.get("provider_kind") or "llm")
                for existing in self.rows.values():
                    if (
                        existing["tenant_id"] == tenant_id
                        and existing.get("deleted_at") is None
                        and existing.get("provider_kind", "llm") == provider_kind
                    ):
                        existing["is_active"] = False
                row["is_active"] = True
                return "UPDATE 1"
            profile_id = str(args[-1]) if args else ""
            row = self.rows.get(profile_id)
            if row is None:
                return "UPDATE 0"
            if "provider_type = $1" in normalized:
                row.update(
                    {
                        "provider_type": str(args[0]),
                        "display_name": str(args[1]),
                        "base_url": str(args[2]),
                        "model": str(args[3]),
                        "config": _json_arg(args[4]),
                        "has_api_key": bool(args[7]),
                        "secret_updated_at": None
                        if bool(args[5])
                        else (args[8] or row.get("secret_updated_at")),
                        "is_active": bool(args[9]),
                        "readiness_status": str(args[10]),
                        "readiness_checked_at": args[11],
                        "updated_at": args[13],
                    }
                )
                if args[12] is not None:
                    row["readiness_payload"] = _json_arg(args[12])
                if bool(args[5]):
                    row["api_key"] = None
                elif args[6] is not None:
                    row["api_key"] = "encrypted-secret"
            return "UPDATE 1"
        return "OK"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.operation_log.append((query, args))
        normalized = " ".join(query.lower().split())
        if "rag_llm_provider_profiles" not in normalized:
            return []
        if "provider_kind = $2" in normalized:
            tenant_id, kind = str(args[0]), str(args[1])
            return [
                dict(row)
                for row in self.rows.values()
                if row["tenant_id"] == tenant_id
                and row.get("provider_kind", "llm") == kind
                and row.get("deleted_at") is None
            ]
        if "where tenant_id = $1" in normalized:
            return [dict(row) for row in self._rows_for_tenant(str(args[0]))]
        return [dict(row) for row in self.rows.values()]

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.operation_log.append((query, args))
        normalized = " ".join(query.lower().split())
        if "rag_llm_provider_profiles" not in normalized:
            return None
        if "where tenant_id = $1 and id = $2" in normalized:
            tenant_id, profile_id = str(args[0]), str(args[1])
            row = self.rows.get(profile_id)
            if row and row["tenant_id"] == tenant_id and row.get("deleted_at") is None:
                return dict(row)
            return None
        if "where tenant_id = $1 and display_name = $2" in normalized:
            tenant_id, display_name = str(args[0]), str(args[1])
            for row in self.rows.values():
                if (
                    row["tenant_id"] == tenant_id
                    and row["display_name"] == display_name
                    and row.get("deleted_at") is None
                ):
                    return dict(row)
            return None
        if "where tenant_id = $1" in normalized:
            tenant_id = str(args[0])
            rows = self._rows_for_tenant(tenant_id)
            return dict(rows[0]) if rows else None
        return None


class _FakeProfilePool:
    def __init__(self) -> None:
        self.conn = _FakeProfileConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeProfileConn]:
        yield self.conn


class _FailingProfileConn:
    async def execute(self, _query: str, *_args: Any) -> str:
        raise RuntimeError("synthetic write failure")


class _FailingProfilePool:
    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FailingProfileConn]:
        yield _FailingProfileConn()


class _MockResponse:
    def __init__(self, status_code: int, json_payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._json_payload = json_payload or {}

    def json(self) -> dict[str, Any]:
        return self._json_payload


class _MockAsyncClient:
    status_code = 200
    exception: Exception | None = None
    json_payload: dict[str, Any] | None = None
    calls: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> _MockAsyncClient:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def get(self, url: str, **kwargs: Any) -> _MockResponse:
        self.calls.append(
            {"method": "GET", "url": url, "kwargs": kwargs, "client_kwargs": self.kwargs}
        )
        if self.exception is not None:
            raise self.exception
        return _MockResponse(self.status_code, self.json_payload)

    async def post(self, url: str, **kwargs: Any) -> _MockResponse:
        self.calls.append(
            {"method": "POST", "url": url, "kwargs": kwargs, "client_kwargs": self.kwargs}
        )
        if self.exception is not None:
            raise self.exception
        return _MockResponse(self.status_code, self.json_payload)


class _HttpsTimeoutThenHttpSuccessClient:
    calls: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> _HttpsTimeoutThenHttpSuccessClient:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def post(self, url: str, **kwargs: Any) -> _MockResponse:
        self.calls.append(
            {"method": "POST", "url": url, "kwargs": kwargs, "client_kwargs": self.kwargs}
        )
        if url.startswith("https://"):
            raise httpx.TimeoutException("local server is plain HTTP")
        return _MockResponse(
            200,
            {"choices": [{"message": {"content": "ok"}}]},
        )


def _install_local_vrag_ocr_mock_transport(
    monkeypatch: Any,
    *,
    response_model: str | None,
    text: str = "readiness text from configured local OCR profile",
) -> list[Any]:
    """Run the real LocalVisualRAGOCR against an in-process HTTPX transport."""

    from triple_hybrid_rag.core import local_vrag_ocr as local_vrag_ocr_module

    requests: list[Any] = []
    async_client_factory = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload: dict[str, Any] = {"text": text}
        if response_model is not None:
            payload["model"] = response_model
        return httpx.Response(200, json=payload, request=request)

    transport = httpx.MockTransport(handler)

    def client_factory(**kwargs: Any) -> httpx.AsyncClient:
        return async_client_factory(transport=transport, **kwargs)

    monkeypatch.setattr(local_vrag_ocr_module.httpx, "AsyncClient", client_factory)
    return requests


def _multipart_contains(requests: list[Any], value: str) -> bool:
    return any(value.encode() in request.content for request in requests)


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
    spec = importlib.util.spec_from_file_location(
        "dashboard_llm_provider_profiles_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _configure_app(monkeypatch: Any, main_module: Any) -> None:
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config,
        tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}},
    )
    main_module.app.state.allow_header_auth_fallback = True


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._db_pool = None
    cast(Any, main_module)._policy_service = None
    cast(Any, main_module)._runtime_config_overrides.clear()
    _MockAsyncClient.status_code = 200
    _MockAsyncClient.exception = None
    _MockAsyncClient.json_payload = None
    _MockAsyncClient.calls = []
    main_module.app.state.allow_header_auth_fallback = False


def _install_profile_pool(main_module: Any) -> _FakeProfilePool:
    pool = _FakeProfilePool()
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    main_module.app.dependency_overrides[main_module.get_optional_db_pool] = lambda: pool
    return pool


def _assert_redacted_profile_shape(payload: dict[str, Any]) -> None:
    assert set(payload) == EXPECTED_READ_FIELDS
    assert "api_key" not in payload


def _assert_redacted_profile_subset(payload: dict[str, Any]) -> None:
    assert EXPECTED_READ_FIELDS.issubset(payload)
    assert "api_key" not in payload


def _profile_payload() -> dict[str, Any]:
    return {
        "id": "11111111-1111-1111-1111-111111111111",
        "tenant_id": "tenant-a",
        "provider_type": "openai_compatible",
        "display_name": "Bootstrap OpenAI-compatible",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "config": {"temperature": 0.2},
        "has_api_key": True,
        "secret_updated_at": "2026-05-08T00:00:00+00:00",
        "is_active": False,
        "readiness_status": "ready",
        "readiness_checked_at": "2026-05-08T00:00:00+00:00",
        "readiness_payload": {"ready": True},
        "created_at": "2026-05-08T00:00:00+00:00",
        "updated_at": "2026-05-08T00:00:00+00:00",
        "deleted_at": None,
        "api_key": "write-only-secret",
    }


def _ready_payload(checked_at: datetime) -> dict[str, Any]:
    return {
        "ready": True,
        "status": "ready",
        "checked_at": checked_at.isoformat(),
        "connection_attempted": True,
        "condition_status": {"Ready": True},
        "conditions": [],
        "details": {},
        "warnings": [],
    }


def test_llm_profile_catalog_lists_four_presets_and_no_non_llm_providers(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).get("/v1/llm-profiles", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    assert payload["api_version"] == "v1"
    assert set(payload["catalog"]) == EXPECTED_PROVIDER_TYPES
    assert all(
        item["provider_type"] in EXPECTED_PROVIDER_TYPES for item in payload["catalog"].values()
    )
    assert {item["provider_name"] for item in payload["catalog"].values()} == {
        "openai",
        "local_vrag",
        "ollama",
        "anthropic",
    }
    local_qwen = payload["catalog"]["local_vrag"]
    assert local_qwen["default_base_url"] == "https://localhost:8087/v1"
    assert local_qwen["default_model"] == "Qwen3.5-4B-Q4_K_M.gguf"
    assert local_qwen["requires_api_key"] is False
    assert "retrieval_only" not in payload["catalog"]
    assert "fake" not in str(payload["catalog"]).lower()


def test_llm_provider_registry_exposes_only_launch_llm_capabilities(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        from triple_hybrid_rag.providers import FACTORY_LLM, get_default_provider_registry

        registry = get_default_provider_registry()
        llm_providers = set(registry.allowed_values(FACTORY_LLM))
    finally:
        _clear_app(main)

    assert {"openai", "local_vrag", "ollama", "anthropic"}.issubset(llm_providers)
    assert not any(provider.startswith("fake") for provider in llm_providers)


def test_create_llm_profile_redacts_secret_and_preserves_read_contract(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_profile_pool(main)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles",
            headers=TENANT_HEADERS,
            json={
                "provider_type": "openai_compatible",
                "display_name": "Primary OpenAI",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4.1-mini",
                "config": {"temperature": 0.2},
                "api_key": RAW_SECRET,
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code in {200, 201}
    payload = response.json()
    assert RAW_SECRET not in str(payload)
    _assert_redacted_profile_shape(payload)
    assert payload["has_api_key"] is False
    assert payload["provider_type"] == "openai_compatible"


def test_create_llm_profile_strips_secret_keys_from_config(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles",
            headers=TENANT_HEADERS,
            json={
                "provider_type": "openai_compatible",
                "display_name": "Config Secret Attempt",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4.1-mini",
                "config": {
                    "temperature": 0.2,
                    "api_key": "config-secret-value",
                    "nested": {"token": "nested-secret", "mode": "safe"},
                },
            },
        )
        profile_id = response.json()["id"]
        stored_config = pool.conn.rows[profile_id]["config"]
    finally:
        _clear_app(main)

    assert response.status_code == 201, response.json()
    assert response.json()["config"] == {"temperature": 0.2, "nested": {"mode": "safe"}}
    assert stored_config == {"temperature": 0.2, "nested": {"mode": "safe"}}
    assert "config-secret-value" not in str(response.json())
    assert "nested-secret" not in str(response.json())


def test_create_llm_profile_ignores_is_active_without_readiness(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)

    try:
        client = TestClient(main.app)
        created = client.post(
            "/v1/llm-profiles",
            headers=TENANT_HEADERS,
            json={
                "provider_type": "local_vrag",
                "display_name": "Local VRAG bypass attempt",
                "base_url": "https://localhost:8087/v1",
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "is_active": True,
            },
        )
        profile_id = created.json()["id"]
        listed = client.get("/v1/llm-profiles", headers=TENANT_HEADERS)
        activated = client.post(
            f"/v1/llm-profiles/{profile_id}/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert created.status_code == 201, created.json()
    assert created.json()["is_active"] is False
    assert created.json()["base_url"] == "https://localhost:8087/v1"
    assert pool.conn.rows[profile_id]["is_active"] is False
    assert listed.status_code == 200
    assert listed.json()["active_profile_id"] is None
    assert activated.status_code == 400
    assert activated.json()["detail"]["reason"] == "profile_readiness_not_fresh"


def test_llm_profile_read_returns_redacted_fields_only(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    pool.conn.seed_profile(_profile_payload())

    try:
        response = TestClient(main.app).get(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    _assert_redacted_profile_shape(payload)
    assert payload["display_name"] == "Bootstrap OpenAI-compatible"
    assert RAW_SECRET not in str(payload)


def test_patch_llm_profile_preserves_replaces_and_clears_secret(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    pool.conn.seed_profile(_profile_payload())

    try:
        client = TestClient(main.app)
        preserved = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"display_name": "Primary OpenAI v2"},
        )
        replaced = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"api_key": "replacement-secret"},
        )
        cleared = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"clear_api_key": True},
        )
    finally:
        _clear_app(main)

    for response in (preserved, replaced, cleared):
        assert response.status_code == 200
        _assert_redacted_profile_shape(response.json())
    assert preserved.json()["display_name"] == "Primary OpenAI v2"
    assert replaced.json()["has_api_key"] is False
    assert cleared.json()["has_api_key"] is False
    assert RAW_SECRET not in str(cleared.json())


def test_patch_llm_profile_strips_secret_keys_from_config(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    pool.conn.seed_profile(_profile_payload())

    try:
        response = TestClient(main.app).patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={
                "config": {
                    "temperature": 0.3,
                    "api_key": "patch-config-secret",
                    "nested": {"password": "nested-password", "mode": "safe"},
                }
            },
        )
        stored_config = pool.conn.rows["11111111-1111-1111-1111-111111111111"]["config"]
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    assert response.json()["config"] == {"temperature": 0.3, "nested": {"mode": "safe"}}
    assert stored_config == {"temperature": 0.3, "nested": {"mode": "safe"}}
    assert "patch-config-secret" not in str(response.json())
    assert "nested-password" not in str(response.json())


def test_patch_invalidates_readiness_for_profile_config_and_secret_changes(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile["readiness_checked_at"] = datetime.now(UTC)
    pool.conn.seed_profile(profile)

    try:
        client = TestClient(main.app)
        renamed = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"display_name": "Primary OpenAI v2"},
        )
        api_key_after_rename = pool.conn.rows["11111111-1111-1111-1111-111111111111"]["api_key"]
        endpoint_changed = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"base_url": "https://llm.example.com/v1"},
        )
        profile_after_endpoint_change = dict(pool.conn.rows["11111111-1111-1111-1111-111111111111"])
        pool.conn.rows["11111111-1111-1111-1111-111111111111"].update(
            {
                "readiness_status": "ready",
                "readiness_checked_at": datetime.now(UTC),
                "readiness_payload": {"ready": True},
                "has_api_key": True,
                "api_key": "write-only-secret",
            }
        )
        secret_replaced = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"api_key": "replacement-secret"},
        )
        pool.conn.rows["11111111-1111-1111-1111-111111111111"].update(
            {
                "readiness_status": "ready",
                "readiness_checked_at": datetime.now(UTC),
                "readiness_payload": {"ready": True},
                "has_api_key": True,
                "api_key": "write-only-secret",
            }
        )
        secret_cleared = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"clear_api_key": True},
        )
        profile_after_secret_clear = pool.conn.rows["11111111-1111-1111-1111-111111111111"]
    finally:
        _clear_app(main)

    assert renamed.status_code == 200, renamed.json()
    assert renamed.json()["readiness_status"] == "ready"
    assert api_key_after_rename == "write-only-secret"
    assert endpoint_changed.status_code == 200, endpoint_changed.json()
    assert endpoint_changed.json()["readiness_status"] == "not_ready"
    assert profile_after_endpoint_change["readiness_checked_at"] is None
    assert profile_after_endpoint_change["readiness_payload"] == {}
    assert secret_replaced.status_code == 200, secret_replaced.json()
    assert secret_replaced.json()["readiness_status"] == "not_ready"
    assert secret_cleared.status_code == 200, secret_cleared.json()
    assert secret_cleared.json()["readiness_status"] == "not_ready"
    assert profile_after_secret_clear["readiness_checked_at"] is None
    assert profile_after_secret_clear["readiness_payload"] == {}


@pytest.mark.parametrize("serialized", [False, True])
def test_patch_display_name_only_preserves_no_key_cached_readiness(
    monkeypatch: Any, serialized: bool
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    checked_at = datetime.now(UTC)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "ollama",
            "display_name": "Ready No-Key Ollama",
            "base_url": "https://localhost:8087/v1",
            "has_api_key": False,
            "api_key": None,
            "is_active": False,
            "readiness_status": "ready",
            "readiness_checked_at": checked_at,
            "readiness_payload": json.dumps({"ready": True, "status": "ready"})
            if serialized
            else {"ready": True, "status": "ready"},
        }
    )
    pool.conn.seed_profile(profile)

    try:
        patched = TestClient(main.app).patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"display_name": "Ready No-Key Ollama v2"},
        )
        persisted = pool.conn.rows["11111111-1111-1111-1111-111111111111"]
    finally:
        _clear_app(main)

    assert patched.status_code == 200, patched.json()
    payload = patched.json()
    assert payload["display_name"] == "Ready No-Key Ollama v2"
    assert payload["has_api_key"] is False
    assert payload["is_active"] is False
    assert payload["readiness_status"] == "ready"
    assert payload["readiness_checked_at"] is not None
    assert persisted["readiness_status"] == "ready"
    assert persisted["readiness_checked_at"] == checked_at
    assert persisted["readiness_payload"] == {"ready": True, "status": "ready"}
    assert persisted["is_active"] is False


def test_patch_readiness_gate_ignores_is_active_without_readiness(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "local_vrag",
            "base_url": "https://localhost:8087/v1",
            "has_api_key": False,
            "api_key": None,
            "readiness_status": "not_ready",
            "readiness_checked_at": None,
            "readiness_payload": {},
        }
    )
    pool.conn.seed_profile(profile)

    try:
        client = TestClient(main.app)
        patched = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"is_active": True},
        )
        activated = client.post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert patched.status_code == 200, patched.json()
    assert patched.json()["is_active"] is False
    assert pool.conn.rows["11111111-1111-1111-1111-111111111111"]["is_active"] is False
    assert activated.status_code == 400
    assert activated.json()["detail"]["reason"] == "profile_readiness_not_fresh"


def test_activate_requires_current_readiness_after_patch_mutation(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile["readiness_checked_at"] = datetime.now(UTC)
    pool.conn.seed_profile(profile)

    try:
        client = TestClient(main.app)
        patched = client.patch(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
            json={"model": "gpt-4.1"},
        )
        activated = client.post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert patched.status_code == 200, patched.json()
    assert patched.json()["readiness_status"] == "not_ready"
    assert patched.json()["readiness_checked_at"] is None
    assert activated.status_code == 400
    assert activated.json()["detail"]["reason"] == "profile_readiness_not_fresh"
    assert pool.conn.rows["11111111-1111-1111-1111-111111111111"]["is_active"] is False


def test_delete_llm_profile_soft_deletes_and_clears_active_profile_id(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile["is_active"] = True
    pool.conn.seed_profile(profile)

    try:
        response = TestClient(main.app).delete(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    assert payload["active_profile_id"] is None
    assert payload["deleted"] is True


@pytest.mark.parametrize(
    "contract_probe", [None, {"ready": False}, {"ready": "true"}, {"ready": True}]
)
def test_activate_llm_requires_inference_snapshot(monkeypatch: Any, contract_probe: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        provider_kind="llm",
        readiness_checked_at=datetime.now(UTC),
        readiness_payload={"ready": True, "details": {"contract_probe": contract_probe}},
    )
    pool.conn.seed_profile(profile)
    try:
        response = TestClient(main.app).post(
            f"/v1/llm-profiles/{profile['id']}/activate", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    valid = isinstance(contract_probe, dict) and contract_probe.get("ready") is True
    assert response.status_code == (200 if valid else 400)
    assert pool.conn.rows[profile["id"]]["is_active"] is valid
    if not valid:
        assert response.json()["detail"]["reason"] == "profile_readiness_not_fresh"


def test_deactivate_llm_profile_uses_lifecycle_route(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile["is_active"] = True
    pool.conn.seed_profile(profile)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/deactivate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    assert response.json()["is_active"] is False
    assert pool.conn.rows["11111111-1111-1111-1111-111111111111"]["is_active"] is False


def test_llm_profile_readiness_returns_cached_snapshot_without_api_key(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    pool.conn.seed_profile(_profile_payload())
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"choices": [{"message": {"content": "ok"}}]}

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    _assert_redacted_profile_subset(payload)
    assert payload["readiness_status"] == "ready"
    assert payload["readiness_checked_at"] is not None
    readiness = payload["readiness"]
    assert list(readiness["condition_status"]) == [
        "Configured",
        "PolicyAllowed",
        "EndpointSafe",
        "Reachable",
        "Authenticated",
        "ModelCompatible",
        "Ready",
    ]
    assert readiness["connection_attempted"] is True
    assert RAW_SECRET not in str(payload)


@pytest.mark.parametrize(
    ("provider_kind", "kind_fields"),
    [
        ("embedding", {"dimensions": 1024}),
        (
            "reranker",
            {"task_query": "retrieval.query", "task_passage": "retrieval.passage", "top_n": 12},
        ),
    ],
)
def test_profile_readiness_preserves_kind_specific_fields_in_redacted_response(
    monkeypatch: Any,
    provider_kind: str,
    kind_fields: dict[str, Any],
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "ollama",
            "provider_kind": provider_kind,
            "display_name": f"Native Ollama {provider_kind}",
            "base_url": "http://127.0.0.1:11435/v1",
            "model": "mxbai-embed-large:latest"
            if provider_kind == "embedding"
            else "bge-reranker-v2",
            "has_api_key": False,
            "api_key": None,
            "is_active": True,
            **kind_fields,
        }
    )
    pool.conn.seed_profile(profile)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = (
        {"data": [{"embedding": [0.1] * int(kind_fields["dimensions"])}]}
        if provider_kind == "embedding"
        else {"results": [{"index": 0, "relevance_score": 0.9}]}
    )

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    payload = response.json()
    _assert_redacted_profile_subset(payload)
    assert payload["provider_kind"] == provider_kind
    assert payload["dimensions"] == kind_fields.get("dimensions")
    assert payload["task_query"] == kind_fields.get("task_query")
    assert payload["task_passage"] == kind_fields.get("task_passage")
    assert payload["top_n"] == kind_fields.get("top_n")
    assert payload["readiness_status"] == "ready"
    assert payload["readiness"]["ready"] is True
    assert RAW_SECRET not in str(payload)


@pytest.mark.asyncio
async def test_profile_readiness_persistence_requires_database_pool(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    now = datetime.now(UTC)

    try:
        with pytest.raises(main.HTTPException) as excinfo:
            await main._persist_readiness_and_return(
                None,
                RAGConfig(default_tenant_id="default"),
                "11111111-1111-1111-1111-111111111111",
                "tenant-a",
                now,
                "ready",
                _ready_payload(now),
                _profile_payload(),
            )
    finally:
        _clear_app(main)

    assert excinfo.value.status_code == 503
    assert excinfo.value.detail == "Database unavailable"


@pytest.mark.asyncio
async def test_profile_readiness_persistence_fails_closed_on_write_error(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    now = datetime.now(UTC)

    try:
        with pytest.raises(main.HTTPException) as excinfo:
            await main._persist_readiness_and_return(
                _FailingProfilePool(),
                RAGConfig(default_tenant_id="default"),
                "11111111-1111-1111-1111-111111111111",
                "tenant-a",
                now,
                "ready",
                _ready_payload(now),
                _profile_payload(),
            )
    finally:
        _clear_app(main)

    assert excinfo.value.status_code == 503
    assert excinfo.value.detail == "Readiness persistence unavailable"


@pytest.mark.asyncio
async def test_profile_readiness_persistence_detects_concurrent_profile_delete(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _FakeProfilePool()
    now = datetime.now(UTC)

    try:
        with pytest.raises(main.HTTPException) as excinfo:
            await main._persist_readiness_and_return(
                pool,
                RAGConfig(default_tenant_id="default"),
                "11111111-1111-1111-1111-111111111111",
                "tenant-a",
                now,
                "ready",
                _ready_payload(now),
                _profile_payload(),
            )
    finally:
        _clear_app(main)

    assert excinfo.value.status_code == 404
    assert excinfo.value.detail == "LLM provider profile not found"
    assert "11111111-1111-1111-1111-111111111111" not in pool.conn.rows


@pytest.mark.asyncio
async def test_profile_readiness_persistence_updates_synthetic_postgres_profile(
    monkeypatch: Any,
) -> None:
    if os.environ.get("THR_RUN_LIVE_PROVIDER_PROFILE_READINESS_DB") != "1":
        pytest.skip("set THR_RUN_LIVE_PROVIDER_PROFILE_READINESS_DB=1 for synthetic PG proof")
    dsn = os.environ.get("THR_COMPLETION_DATABASE_URL")
    if not dsn:
        pytest.skip("THR_COMPLETION_DATABASE_URL is required for synthetic PG proof")

    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    profile_id = "11111111-1111-4111-8111-111111111143"
    tenant_id = "tenant-readiness-helper"
    now = datetime.now(UTC)

    raw_pool = await main.asyncpg.create_pool(dsn=dsn, min_size=1, max_size=1)
    pool = main._content_pool_for_tenant(raw_pool, tenant_id)
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM rag_llm_provider_profiles WHERE tenant_id = $1",
                tenant_id,
            )
            await conn.execute(
                """
                INSERT INTO rag_llm_provider_profiles (
                    id, tenant_id, provider_type, provider_kind, display_name,
                    base_url, model, config, has_api_key, is_active,
                    readiness_status, readiness_payload, created_at, updated_at
                )
                VALUES (
                    $1::uuid, $2, 'ollama', 'llm', 'Synthetic readiness profile',
                    'http://127.0.0.1:11435/v1', 'synthetic-model', '{}'::jsonb,
                    FALSE, FALSE, 'not_ready', '{}'::jsonb, $3, $3
                )
                """,
                profile_id,
                tenant_id,
                now,
            )

        result = await main._persist_readiness_and_return(
            pool,
            RAGConfig(default_tenant_id="default"),
            profile_id,
            tenant_id,
            now,
            "ready",
            _ready_payload(now),
            {
                **_profile_payload(),
                "id": profile_id,
                "tenant_id": tenant_id,
                "provider_type": "ollama",
                "provider_kind": "llm",
                "display_name": "Synthetic readiness profile",
                "base_url": "http://127.0.0.1:11435/v1",
                "model": "synthetic-model",
                "has_api_key": False,
                "api_key": None,
                "is_active": False,
            },
        )

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT readiness_status, readiness_payload, readiness_checked_at
                FROM rag_llm_provider_profiles
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                profile_id,
            )
            await conn.execute(
                "DELETE FROM rag_llm_provider_profiles WHERE tenant_id = $1",
                tenant_id,
            )
    finally:
        await raw_pool.close()
        _clear_app(main)

    assert result["readiness_status"] == "ready"
    assert result["readiness"]["ready"] is True
    assert row is not None
    assert row["readiness_status"] == "ready"
    assert _json_arg(row["readiness_payload"])["ready"] is True
    assert row["readiness_checked_at"] == now


def test_llm_profile_readiness_rejects_unsafe_endpoint_before_probe(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile["base_url"] = "http://169.254.169.254/v1"
    pool.conn.seed_profile(profile)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["condition_status"]["EndpointSafe"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_local_llm_profile_readiness_requires_loopback_before_probe(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "ollama",
            "base_url": "http://192.168.1.50:11434/v1",
            "has_api_key": False,
            "api_key": None,
        }
    )
    pool.conn.seed_profile(profile)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["condition_status"]["EndpointSafe"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_anthropic_readiness_uses_anthropic_headers(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "anthropic",
            "base_url": "https://api.anthropic.com/v1",
            "model": "claude-3-5-sonnet-latest",
            "api_key": RAW_SECRET,
        }
    )
    pool.conn.seed_profile(profile)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"content": [{"type": "text", "text": "ok"}]}

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
        calls = list(_MockAsyncClient.calls)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json()["readiness"]["connection_attempted"] is True
    call = calls[0]
    assert response.json()["readiness"]["ready"] is True
    assert call["method"] == "POST"
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["kwargs"]["headers"]["x-api-key"] == RAW_SECRET
    assert call["kwargs"]["headers"]["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in call["kwargs"]["headers"]


def test_openai_compatible_ollama_and_local_vrag_readiness_use_inference_probe(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    cases = [
        (
            "openai_compatible",
            "https://api.openai.com/v1",
            "https://api.openai.com/v1/chat/completions",
            True,
        ),
        ("ollama", "https://localhost:8087/v1", "https://localhost:8087/api/chat", False),
        (
            "local_vrag",
            "https://localhost:8087/v1",
            "https://localhost:8087/v1/chat/completions",
            False,
        ),
    ]
    try:
        client = TestClient(main.app)
        for index, (provider_type, base_url, expected_url, has_api_key) in enumerate(
            cases, start=1
        ):
            pool = _install_profile_pool(main)
            profile = _profile_payload()
            profile.update(
                {
                    "id": f"11111111-1111-1111-1111-11111111111{index}",
                    "provider_type": provider_type,
                    "base_url": base_url,
                    "has_api_key": has_api_key,
                    "api_key": RAW_SECRET if has_api_key else None,
                }
            )
            pool.conn.seed_profile(profile)
            _MockAsyncClient.json_payload = (
                {"message": {"content": "ok"}}
                if provider_type == "ollama"
                else {"choices": [{"message": {"content": "ok"}}]}
            )
            response = client.post(
                f"/v1/llm-profiles/{profile['id']}/readiness",
                headers=TENANT_HEADERS,
                json={},
            )
            assert response.status_code == 200
            assert response.json()["readiness"]["ready"] is True
            assert _MockAsyncClient.calls[-1]["url"] == expected_url
            assert _MockAsyncClient.calls[-1]["method"] == "POST"
            assert _MockAsyncClient.calls[-1]["kwargs"]["json"]["model"] == profile["model"]
    finally:
        _clear_app(main)


@pytest.mark.parametrize(
    "provider_type", ["openai_compatible", "ollama", "local_vrag", "anthropic"]
)
@pytest.mark.parametrize("generation_available", [True, False])
def test_saved_llm_readiness_requires_generation(
    monkeypatch: Any, provider_type: str, generation_available: bool
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    local = provider_type in {"ollama", "local_vrag"}
    profile.update(
        provider_type=provider_type,
        provider_kind="llm",
        model="configured-model",
        base_url="http://127.0.0.1:11435/v1"
        if local
        else f"https://api.{'anthropic' if provider_type == 'anthropic' else 'openai'}.com/v1",
        has_api_key=not local,
        api_key=None if local else RAW_SECRET,
    )
    pool.conn.seed_profile(profile)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    generations: dict[str, dict[str, Any]] = {
        "ollama": {"message": {"content": "ok"}},
        "anthropic": {"content": [{"type": "text", "text": "ok"}]},
        "openai_compatible": {"choices": [{"message": {"content": "ok"}}]},
        "local_vrag": {"choices": [{"message": {"content": "ok"}}]},
    }
    _MockAsyncClient.json_payload = (
        generations[provider_type]
        if generation_available
        else {"data": [{"id": "configured-model"}]}
    )
    try:
        client = TestClient(main.app)
        response = client.post(
            f"/v1/llm-profiles/{profile['id']}/readiness", headers=TENANT_HEADERS
        )
        payload = response.json()
        assert response.status_code == 200, payload
        assert payload["readiness"]["ready"] is generation_available
        assert payload["readiness"]["details"]["contract_probe"]["ready"] is generation_available
        assert pool.conn.rows[profile["id"]]["readiness_payload"]["ready"] is generation_available
        assert len(_MockAsyncClient.calls) == 1
        call = _MockAsyncClient.calls[0]
        assert call["method"] == "POST"
        assert call["kwargs"]["json"]["model"] == "configured-model"
        expected_suffix = (
            "/api/chat"
            if provider_type == "ollama"
            else "/v1/messages"
            if provider_type == "anthropic"
            else "/v1/chat/completions"
        )
        assert call["url"].endswith(expected_suffix)
        assert RAW_SECRET not in str(payload)
        if not generation_available:
            activate = client.post(
                f"/v1/llm-profiles/{profile['id']}/activate", headers=TENANT_HEADERS
            )
            assert activate.status_code == 400
            assert not pool.conn.rows[profile["id"]]["is_active"]
    finally:
        _clear_app(main)


@pytest.mark.parametrize(
    ("response_model", "expected_ready"),
    [
        ("ocr_glm", False),
        (None, False),
        ("lighton-ocr", True),
    ],
)
def test_local_vrag_ocr_profile_readiness_enforces_configured_model_family(
    monkeypatch: Any,
    response_model: str | None,
    expected_ready: bool,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "local_vrag",
            "provider_kind": "ocr",
            "display_name": "Local LightOn OCR",
            "base_url": "http://127.0.0.1:8000",
            "model": "ocr_lighton",
            "has_api_key": False,
            "api_key": None,
        }
    )
    pool.conn.seed_profile(profile)
    requests = _install_local_vrag_ocr_mock_transport(
        monkeypatch,
        response_model=response_model,
    )

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    payload = response.json()
    readiness = payload["readiness"]
    assert payload["readiness_status"] == ("ready" if expected_ready else "not_ready")
    assert readiness["ready"] is expected_ready
    assert readiness["condition_status"]["Reachable"] is expected_ready
    assert readiness["condition_status"]["ModelCompatible"] is expected_ready
    assert readiness["connection_attempted"] is True
    assert _multipart_contains(requests, "ocr_lighton")
    assert _multipart_contains(requests, "max_new_tokens")
    if expected_ready:
        assert readiness["warnings"] == []
    else:
        assert "ModelCompatible:inference_probe_failed" in readiness["warnings"]
        assert "missing or mismatched" in readiness["details"]["reasons"]["ModelCompatible"]


def test_activate_local_vrag_ocr_profile_remains_blocked_after_model_mismatch_readiness(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "local_vrag",
            "provider_kind": "ocr",
            "display_name": "Local LightOn OCR",
            "base_url": "http://127.0.0.1:8000",
            "model": "ocr_lighton",
            "has_api_key": False,
            "api_key": None,
        }
    )
    pool.conn.seed_profile(profile)
    _install_local_vrag_ocr_mock_transport(monkeypatch, response_model="ocr_glm")

    try:
        client = TestClient(main.app)
        readiness_response = client.post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
        activate_response = client.post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert readiness_response.status_code == 200, readiness_response.json()
    assert readiness_response.json()["readiness_status"] == "not_ready"
    assert pool.conn.rows["11111111-1111-1111-1111-111111111111"]["readiness_status"] == "not_ready"
    assert activate_response.status_code == 400
    assert activate_response.json()["detail"]["reason"] == "profile_readiness_not_fresh"
    assert pool.conn.rows["11111111-1111-1111-1111-111111111111"]["is_active"] is False


def test_ocr_profile_readiness_fails_closed_for_unsupported_provider(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "openai_compatible",
            "provider_kind": "ocr",
            "display_name": "Unsupported OCR Provider",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4.1-mini",
            "has_api_key": True,
            "api_key": RAW_SECRET,
        }
    )
    pool.conn.seed_profile(profile)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    payload = response.json()
    readiness = payload["readiness"]
    assert payload["readiness_status"] == "not_ready"
    assert readiness["ready"] is False
    assert readiness["connection_attempted"] is False
    assert readiness["condition_status"]["Reachable"] is False
    assert readiness["condition_status"]["ModelCompatible"] is False
    assert readiness["details"]["reasons"]["ModelCompatible"] == "ocr_probe_unsupported"
    assert "ModelCompatible:ocr_probe_unsupported" in readiness["warnings"]
    assert _MockAsyncClient.calls == []


def test_local_vrag_llm_readiness_retries_loopback_https_as_http_for_llama_cpp(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        {
            "provider_type": "local_vrag",
            "base_url": "https://127.0.0.1:8087/v1",
            "model": "Qwen3.5-4B-Q4_K_M.gguf",
            "has_api_key": False,
            "api_key": None,
        }
    )
    pool.conn.seed_profile(profile)
    _HttpsTimeoutThenHttpSuccessClient.calls = []
    monkeypatch.setattr(main.httpx, "AsyncClient", _HttpsTimeoutThenHttpSuccessClient)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    payload = response.json()
    readiness = payload["readiness"]
    assert payload["readiness_status"] == "ready"
    assert readiness["ready"] is True
    assert readiness["condition_status"] == {
        "Configured": True,
        "PolicyAllowed": True,
        "EndpointSafe": True,
        "Reachable": True,
        "Authenticated": True,
        "ModelCompatible": True,
        "Ready": True,
    }
    assert readiness["warnings"] == []
    assert [call["url"] for call in _HttpsTimeoutThenHttpSuccessClient.calls] == [
        "https://127.0.0.1:8087/v1/chat/completions",
        "http://127.0.0.1:8087/v1/chat/completions",
    ]
    assert pool.conn.rows[profile["id"]]["readiness_payload"]["ready"] is True


def test_activate_llm_profile_blocks_foreign_tenant_without_leaking_existence(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    foreign = _profile_payload()
    foreign["tenant_id"] = "tenant-b"
    foreign["display_name"] = "Foreign Profile"
    pool.conn.seed_profile(foreign)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code in {403, 404}
    assert "Foreign Profile" not in str(response.json())
    assert RAW_SECRET not in str(response.json())


def test_create_and_activate_llm_profile_requires_fresh_readiness_and_updates_active_list(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    existing = _profile_payload()
    existing["id"] = "22222222-2222-2222-2222-222222222222"
    existing["display_name"] = "Existing Active"
    existing["is_active"] = True
    pool.conn.seed_profile(existing)
    foreign = _profile_payload()
    foreign["id"] = "33333333-3333-3333-3333-333333333333"
    foreign["tenant_id"] = "tenant-b"
    foreign["display_name"] = "Foreign Active"
    foreign["is_active"] = True
    pool.conn.seed_profile(foreign)
    other_kind = _embedding_profile_payload()
    other_kind["id"] = "44444444-4444-4444-4444-444444444444"
    other_kind["display_name"] = "Embedding Active"
    other_kind["is_active"] = True
    other_kind["readiness_status"] = "ready"
    other_kind["readiness_checked_at"] = datetime.now(UTC)
    pool.conn.seed_profile(other_kind)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"choices": [{"message": {"content": "ok"}}]}

    try:
        client = TestClient(main.app)
        created = client.post(
            "/v1/llm-profiles",
            headers=TENANT_HEADERS,
            json={
                "provider_type": "local_vrag",
                "provider_kind": "llm",
                "display_name": "Local VRAG Profile",
                "base_url": "https://localhost:8087/v1",
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
                "config": {"temperature": 0.1},
            },
        )
        profile_id = created.json()["id"]
        readiness = client.post(
            f"/v1/llm-profiles/{profile_id}/readiness",
            headers=TENANT_HEADERS,
            json={},
        )
        assert readiness.status_code == 200, readiness.json()
        assert readiness.json()["readiness_status"] == "ready", readiness.json()
        assert pool.conn.rows[profile_id]["readiness_status"] == "ready"
        assert pool.conn.rows[profile_id]["readiness_checked_at"] is not None
        activated = client.post(
            f"/v1/llm-profiles/{profile_id}/activate",
            headers=TENANT_HEADERS,
        )
        listed = client.get("/v1/llm-profiles", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert created.status_code == 201
    assert readiness.status_code == 200
    assert readiness.json()["readiness_status"] == "ready"
    assert activated.status_code == 200, activated.json()
    assert activated.json()["id"] == profile_id
    assert activated.json()["is_active"] is True
    assert listed.status_code == 200
    payload = listed.json()
    assert payload["active_profile_id"] == profile_id
    assert payload["warnings"] == []
    assert pool.conn.rows["22222222-2222-2222-2222-222222222222"]["is_active"] is False
    assert pool.conn.rows["33333333-3333-3333-3333-333333333333"]["is_active"] is True
    assert pool.conn.rows["44444444-4444-4444-4444-444444444444"]["is_active"] is True
    operations = [entry[0] for entry in pool.conn.operation_log]
    assert "BEGIN" in operations
    assert "COMMIT" in operations


def test_activate_ocr_profile_only_deactivates_same_tenant_ocr_siblings(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    now = datetime.now(UTC)

    active_llm = _profile_payload()
    active_llm.update(id="10000000-0000-0000-0000-000000000001", is_active=True)
    active_embedding = _embedding_profile_payload()
    active_embedding.update(id="10000000-0000-0000-0000-000000000002", is_active=True)
    active_reranker = _reranker_profile_payload()
    active_reranker.update(id="10000000-0000-0000-0000-000000000003", is_active=True)
    active_ocr_sibling = _profile_payload()
    active_ocr_sibling.update(
        id="10000000-0000-0000-0000-000000000004",
        provider_type="local_vrag",
        provider_kind="ocr",
        display_name="Old Tenant A OCR",
        base_url="http://127.0.0.1:7000",
        model="old-ocr-model",
        has_api_key=False,
        api_key=None,
        is_active=True,
        readiness_status="ready",
        readiness_checked_at=now,
    )
    target_ocr = _profile_payload()
    target_ocr.update(
        id="10000000-0000-0000-0000-000000000005",
        provider_type="local_vrag",
        provider_kind="ocr",
        display_name="New Tenant A OCR",
        base_url="http://127.0.0.1:8000",
        model="lightonai/LightOnOCR-2-1B",
        has_api_key=False,
        api_key=None,
        is_active=False,
        readiness_status="ready",
        readiness_checked_at=now,
    )
    foreign_ocr = _profile_payload()
    foreign_ocr.update(
        id="10000000-0000-0000-0000-000000000006",
        tenant_id="tenant-b",
        provider_type="local_vrag",
        provider_kind="ocr",
        display_name="Tenant B OCR",
        base_url="http://127.0.0.1:8001",
        model="lightonai/LightOnOCR-2-1B",
        has_api_key=False,
        api_key=None,
        is_active=True,
        readiness_status="ready",
        readiness_checked_at=now,
    )
    for profile in (
        active_llm,
        active_embedding,
        active_reranker,
        active_ocr_sibling,
        target_ocr,
        foreign_ocr,
    ):
        pool.conn.seed_profile(profile)

    try:
        response = TestClient(main.app).post(
            "/v1/llm-profiles/10000000-0000-0000-0000-000000000005/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    assert pool.conn.rows["10000000-0000-0000-0000-000000000001"]["is_active"] is True
    assert pool.conn.rows["10000000-0000-0000-0000-000000000002"]["is_active"] is True
    assert pool.conn.rows["10000000-0000-0000-0000-000000000003"]["is_active"] is True
    assert pool.conn.rows["10000000-0000-0000-0000-000000000004"]["is_active"] is False
    assert pool.conn.rows["10000000-0000-0000-0000-000000000005"]["is_active"] is True
    assert pool.conn.rows["10000000-0000-0000-0000-000000000006"]["is_active"] is True


def test_activate_llm_profile_denies_stale_or_not_ready_cache(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    stale = _profile_payload()
    stale["readiness_status"] = "ready"
    stale["readiness_checked_at"] = datetime.now(UTC) - timedelta(minutes=16)
    not_ready = _profile_payload()
    not_ready["id"] = "22222222-2222-2222-2222-222222222222"
    not_ready["display_name"] = "Fresh but Not Ready"
    not_ready["readiness_status"] = "not_ready"
    not_ready["readiness_checked_at"] = datetime.now(UTC)
    pool.conn.seed_profile(stale)
    pool.conn.seed_profile(not_ready)

    try:
        client = TestClient(main.app)
        stale_response = client.post(
            "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/activate",
            headers=TENANT_HEADERS,
        )
        not_ready_response = client.post(
            "/v1/llm-profiles/22222222-2222-2222-2222-222222222222/activate",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert stale_response.status_code == 400
    assert stale_response.json()["detail"]["reason"] == "profile_readiness_not_fresh"
    assert not_ready_response.status_code == 400
    assert not_ready_response.json()["detail"]["reason"] == "profile_readiness_not_fresh"
    assert pool.conn.rows["11111111-1111-1111-1111-111111111111"]["is_active"] is False
    assert pool.conn.rows["22222222-2222-2222-2222-222222222222"]["is_active"] is False


def test_llm_profile_list_is_current_tenant_only_with_warnings(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    tenant_profile = _profile_payload()
    tenant_profile["is_active"] = True
    pool.conn.seed_profile(tenant_profile)
    foreign = _profile_payload()
    foreign["id"] = "22222222-2222-2222-2222-222222222222"
    foreign["tenant_id"] = "tenant-b"
    foreign["display_name"] = "Foreign Profile"
    foreign["is_active"] = True
    pool.conn.seed_profile(foreign)

    try:
        response = TestClient(main.app).get("/v1/llm-profiles", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert payload["active_profile_id"] == "11111111-1111-1111-1111-111111111111"
    assert payload["warnings"] == []
    assert [profile["tenant_id"] for profile in payload["profiles"]] == ["tenant-a"]
    assert "Foreign Profile" not in str(payload)


def test_llm_profile_openapi_includes_route_contract(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        paths = main.app.openapi()["paths"]
    finally:
        _clear_app(main)

    assert set(paths["/v1/llm-profiles"]) == {"get", "post"}
    assert {"get", "patch", "delete"}.issubset(paths["/v1/llm-profiles/{profile_id}"])
    assert "post" in paths["/v1/llm-profiles/{profile_id}/readiness"]
    assert "post" in paths["/v1/llm-profiles/{profile_id}/activate"]
    assert "post" in paths["/v1/llm-profiles/{profile_id}/deactivate"]


def test_migration_idempotent_for_same_natural_key(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="openai",
        local_vrag_api_base="",
        local_vrag_llm_model="",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)

    try:
        migrate = main.ensure_bootstrap_llm_profiles
        asyncio.run(migrate(pool, config, "tenant-a"))
        asyncio.run(migrate(pool, config, "tenant-a"))
    finally:
        _clear_app(main)

    profiles = [row for row in pool.conn.rows.values() if row["tenant_id"] == "tenant-a"]
    natural_keys = {
        (row["tenant_id"], row["provider_type"], row["display_name"]) for row in profiles
    }
    assert len(profiles) == len(natural_keys)
    assert {row["display_name"] for row in profiles} == {"Bootstrap OpenAI-compatible"}


def test_migration_creates_profiles_from_bootstrap_fields_when_provider_blank(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="",
        openai_api_key=RAW_SECRET,
        openai_base_url="https://api.openai.example/v1",
        openai_model="gpt-field-bootstrap",
        local_vrag_api_base="https://127.0.0.1:9443/v1",
        local_vrag_llm_model="local-field-bootstrap",
        provider_secret_key="",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)

    try:
        asyncio.run(main.ensure_bootstrap_llm_profiles(pool, config, "tenant-a"))
        asyncio.run(main.ensure_bootstrap_llm_profiles(pool, config, "tenant-a"))
    finally:
        _clear_app(main)

    profiles = [row for row in pool.conn.rows.values() if row["tenant_id"] == "tenant-a"]
    names = {row["display_name"] for row in profiles}
    natural_keys = {
        (row["tenant_id"], row["provider_type"], row["display_name"]) for row in profiles
    }
    local_vrag = next(row for row in profiles if row["display_name"] == "Bootstrap Local VRAG")
    assert names == {"Bootstrap OpenAI-compatible", "Bootstrap Local VRAG"}
    assert len(profiles) == len(natural_keys)
    assert local_vrag["base_url"] == "https://localhost:8087/v1"
    assert local_vrag["model"] == "Qwen3.5-4B-Q4_K_M.gguf"
    assert RAW_SECRET not in str(profiles)


def test_bootstrap_migration_missing_secret_key_fails_closed(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    config = RAGConfig(
        default_tenant_id="default",
        rag_llm_provider="openai",
        openai_api_key=RAW_SECRET,
        provider_secret_key="",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)

    try:
        asyncio.run(main.ensure_bootstrap_llm_profiles(pool, config, "tenant-a"))
    finally:
        _clear_app(main)

    profiles = [row for row in pool.conn.rows.values() if row["tenant_id"] == "tenant-a"]
    profile = next(row for row in profiles if row["display_name"] == "Bootstrap OpenAI-compatible")
    assert profile["has_api_key"] is False
    assert profile["readiness_status"] == "not_ready"
    assert profile["api_key"] is None
    assert RAW_SECRET not in str(profiles)


def test_llm_profile_list_exposes_catalog_and_redacted_profiles(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_profile_pool(main)
    pool.conn.seed_profile(_profile_payload())

    try:
        response = TestClient(main.app).get("/v1/llm-profiles", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    assert payload["active_profile_id"] is None
    assert set(payload["catalog"]) == EXPECTED_PROVIDER_TYPES
    profiles = payload["profiles"]
    assert isinstance(profiles, list)
    if profiles:
        _assert_redacted_profile_shape(profiles[0])


# ── Helper payloads for embedding / reranker profiles ────────────────────────────


def _embedding_profile_payload(dimensions: int | None = 1024) -> dict[str, Any]:
    """Return a seed profile dict for a provider_kind='embedding' profile."""
    base = _profile_payload()
    base["provider_kind"] = "embedding"
    base["dimensions"] = dimensions
    base["task_query"] = "retrieval.query"
    base["task_passage"] = "retrieval.passage"
    base["top_n"] = None
    return base


def _reranker_profile_payload(top_n: int = 20) -> dict[str, Any]:
    """Return a seed profile dict for a provider_kind='reranker' profile."""
    base = _profile_payload()
    base["provider_kind"] = "reranker"
    base["dimensions"] = None
    base["task_query"] = None
    base["task_passage"] = None
    base["top_n"] = top_n
    base["provider_type"] = "openai_compatible"
    base["model"] = "gpt-4.1-mini"
    return base


# ═══════════════════════════════════════════════════════════════════════════════════
#  TestEmbeddingProfileCRUD
# ═══════════════════════════════════════════════════════════════════════════════════


class TestEmbeddingProfileCRUD:
    def test_create_embedding_profile(self, monkeypatch: Any) -> None:
        """POST with provider_kind='embedding', dimensions=1024 → 201 with dimensions in response."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_profile_pool(main)

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles",
                headers=TENANT_HEADERS,
                json={
                    "provider_type": "openai_compatible",
                    "provider_kind": "embedding",
                    "display_name": "Test Embedding",
                    "base_url": "https://api.openai.com/v1",
                    "model": "text-embedding-3-small",
                    "dimensions": 1024,
                    "task_query": "retrieval.query",
                    "task_passage": "retrieval.passage",
                },
            )
        finally:
            _clear_app(main)

        assert response.status_code == 201, response.json()
        payload = response.json()
        _assert_redacted_profile_shape(payload)
        assert payload["provider_kind"] == "embedding"
        assert payload["dimensions"] == 1024
        assert payload["task_query"] == "retrieval.query"
        assert payload["task_passage"] == "retrieval.passage"
        assert payload["provider_type"] == "openai_compatible"

    def test_create_embedding_missing_dimensions(self, monkeypatch: Any) -> None:
        """POST provider_kind='embedding' without dimensions → 422."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_profile_pool(main)

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles",
                headers=TENANT_HEADERS,
                json={
                    "provider_type": "openai_compatible",
                    "provider_kind": "embedding",
                    "display_name": "No Dims",
                    "base_url": "https://api.openai.com/v1",
                    "model": "text-embedding-3-small",
                },
            )
        finally:
            _clear_app(main)

        assert response.status_code == 422, response.json()
        detail = response.json()["detail"]
        assert "dimensions" in str(detail).lower()

    def test_update_embedding_dimensions(self, monkeypatch: Any) -> None:
        """PATCH dimensions=2048 → 200 with updated dimensions."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        pool.conn.seed_profile(_embedding_profile_payload(dimensions=1024))

        try:
            response = TestClient(main.app).patch(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
                headers=TENANT_HEADERS,
                json={"dimensions": 2048},
            )
        finally:
            _clear_app(main)

        assert response.status_code == 200, response.json()
        payload = response.json()
        _assert_redacted_profile_shape(payload)
        assert payload["dimensions"] == 2048

    def test_delete_embedding_profile(self, monkeypatch: Any) -> None:
        """DELETE embedding profile → 204."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        pool.conn.seed_profile(_embedding_profile_payload())

        try:
            response = TestClient(main.app).delete(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
                headers=TENANT_HEADERS,
            )
        finally:
            _clear_app(main)

        assert response.status_code == 204


# ═══════════════════════════════════════════════════════════════════════════════════
#  TestRerankerProfileCRUD
# ═══════════════════════════════════════════════════════════════════════════════════


class TestRerankerProfileCRUD:
    def test_create_reranker_profile(self, monkeypatch: Any) -> None:
        """POST with provider_kind='reranker', top_n=20 → 201."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_profile_pool(main)

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles",
                headers=TENANT_HEADERS,
                json={
                    "provider_type": "openai_compatible",
                    "provider_kind": "reranker",
                    "display_name": "Test Reranker",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4.1-mini",
                    "top_n": 20,
                },
            )
        finally:
            _clear_app(main)

        assert response.status_code == 201, response.json()
        payload = response.json()
        _assert_redacted_profile_shape(payload)
        assert payload["provider_kind"] == "reranker"
        assert payload["top_n"] == 20
        assert payload["dimensions"] is None

    def test_update_reranker_top_n(self, monkeypatch: Any) -> None:
        """PATCH top_n=30 → 200."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        pool.conn.seed_profile(_reranker_profile_payload(top_n=20))

        try:
            response = TestClient(main.app).patch(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
                headers=TENANT_HEADERS,
                json={"top_n": 30},
            )
        finally:
            _clear_app(main)

        assert response.status_code == 200, response.json()
        payload = response.json()
        _assert_redacted_profile_shape(payload)
        assert payload["top_n"] == 30

    def test_delete_reranker_profile(self, monkeypatch: Any) -> None:
        """DELETE reranker profile → 204."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        pool.conn.seed_profile(_reranker_profile_payload())

        try:
            response = TestClient(main.app).delete(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
                headers=TENANT_HEADERS,
            )
        finally:
            _clear_app(main)

        assert response.status_code == 204


# ═══════════════════════════════════════════════════════════════════════════════════
#  TestKindAwareValidation
# ═══════════════════════════════════════════════════════════════════════════════════


class TestKindAwareValidation:
    def test_llm_profile_rejects_embedding_fields(self, monkeypatch: Any) -> None:
        """POST provider_kind='llm' with dimensions → 422."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_profile_pool(main)

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles",
                headers=TENANT_HEADERS,
                json={
                    "provider_type": "openai_compatible",
                    "provider_kind": "llm",
                    "display_name": "LLM with Dims",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4.1-mini",
                    "dimensions": 1024,
                },
            )
        finally:
            _clear_app(main)

        assert response.status_code == 422, response.json()
        detail = response.json()["detail"]
        assert "provider_kind='llm'" in str(detail) or "llm" in str(detail).lower()

    def test_embedding_profile_requires_dimensions(self, monkeypatch: Any) -> None:
        """POST provider_kind='embedding' without dimensions → 422."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_profile_pool(main)

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles",
                headers=TENANT_HEADERS,
                json={
                    "provider_type": "openai_compatible",
                    "provider_kind": "embedding",
                    "display_name": "No Dimensions",
                    "base_url": "https://api.openai.com/v1",
                    "model": "text-embedding-3-small",
                },
            )
        finally:
            _clear_app(main)

        assert response.status_code == 422, response.json()
        detail = response.json()["detail"]
        assert "dimensions" in str(detail).lower()

    def test_cannot_change_provider_kind(self, monkeypatch: Any) -> None:
        """PATCH provider_kind on existing profile → 422 (kind is immutable)."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        pool.conn.seed_profile(_embedding_profile_payload())

        try:
            response = TestClient(main.app).patch(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111",
                headers=TENANT_HEADERS,
                json={"provider_kind": "reranker"},
            )
        finally:
            _clear_app(main)

        assert response.status_code == 422, response.json()
        detail = response.json()["detail"]
        assert "provider_kind" in str(detail).lower() or "kind" in str(detail).lower()

    def test_reranker_accepts_top_n_only(self, monkeypatch: Any) -> None:
        """POST provider_kind='reranker' with top_n (no dimensions) → 201."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_profile_pool(main)

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles",
                headers=TENANT_HEADERS,
                json={
                    "provider_type": "openai_compatible",
                    "provider_kind": "reranker",
                    "display_name": "Reranker Only",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4.1-mini",
                    "top_n": 15,
                },
            )
        finally:
            _clear_app(main)

        assert response.status_code == 201, response.json()
        payload = response.json()
        assert payload["provider_kind"] == "reranker"
        assert payload["top_n"] == 15
        assert payload["dimensions"] is None


# ═══════════════════════════════════════════════════════════════════════════════════
#  TestKindFilteredListing
# ═══════════════════════════════════════════════════════════════════════════════════


class TestKindFilteredListing:
    def test_filter_by_embedding_kind(self, monkeypatch: Any) -> None:
        """GET ?kind=embedding → only embedding profiles."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        emb = _embedding_profile_payload()
        emb["display_name"] = "Embedding Profile"
        pool.conn.seed_profile(emb)
        llm = _profile_payload()
        llm["id"] = "22222222-2222-2222-2222-222222222222"
        llm["display_name"] = "LLM Profile"
        llm["provider_kind"] = "llm"
        pool.conn.seed_profile(llm)

        try:
            response = TestClient(main.app).get(
                "/v1/llm-profiles?kind=embedding", headers=TENANT_HEADERS
            )
        finally:
            _clear_app(main)

        assert response.status_code == 200
        payload = response.json()
        profiles = payload["profiles"]
        assert len(profiles) == 1
        assert profiles[0]["provider_kind"] == "embedding"
        assert profiles[0]["display_name"] == "Embedding Profile"

    def test_empty_filter_returns_all(self, monkeypatch: Any) -> None:
        """GET without kind → all profiles for the tenant."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        emb = _embedding_profile_payload()
        emb["display_name"] = "Embedding Profile"
        pool.conn.seed_profile(emb)
        rerank = _reranker_profile_payload()
        rerank["id"] = "22222222-2222-2222-2222-222222222222"
        rerank["display_name"] = "Reranker Profile"
        pool.conn.seed_profile(rerank)
        llm = _profile_payload()
        llm["id"] = "33333333-3333-3333-3333-333333333333"
        llm["display_name"] = "LLM Profile"
        llm["provider_kind"] = "llm"
        pool.conn.seed_profile(llm)

        try:
            response = TestClient(main.app).get("/v1/llm-profiles", headers=TENANT_HEADERS)
        finally:
            _clear_app(main)

        assert response.status_code == 200
        payload = response.json()
        profiles = payload["profiles"]
        assert len(profiles) >= 3
        display_names = {p["display_name"] for p in profiles}
        assert "Embedding Profile" in display_names
        assert "Reranker Profile" in display_names
        assert "LLM Profile" in display_names


# ═══════════════════════════════════════════════════════════════════════════════════
#  TestEmbeddingReadinessProbe
# ═══════════════════════════════════════════════════════════════════════════════════


class TestEmbeddingReadinessProbe:
    def test_embedding_readiness_probe(self, monkeypatch: Any) -> None:
        """Mock embedding response, verify readiness conditions include DimensionsCompatible."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        profile = _embedding_profile_payload(dimensions=1024)
        profile.update(
            {
                "provider_type": "openai_compatible",
                "base_url": "https://api.openai.com/v1",
                "model": "text-embedding-3-small",
                "api_key": RAW_SECRET,
                "has_api_key": True,
            }
        )
        pool.conn.seed_profile(profile)
        monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
        _MockAsyncClient.json_payload = {"data": [{"embedding": [0.1] * 1024}]}

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
                headers=TENANT_HEADERS,
                json={},
            )
            calls = list(_MockAsyncClient.calls)
        finally:
            _clear_app(main)

        assert response.status_code == 200, response.json()
        payload = response.json()
        _assert_redacted_profile_subset(payload)
        assert payload["readiness_status"] in ("ready", "not_ready", "degraded")
        readiness = payload["readiness"]
        condition_names = list(readiness["condition_status"])
        assert "DimensionsCompatible" in condition_names, (
            f"Expected DimensionsCompatible in {condition_names}"
        )
        assert readiness["connection_attempted"] is True
        assert readiness["condition_status"]["Configured"] is True
        assert readiness["condition_status"]["Ready"] is True
        call = calls[0]
        assert call["method"] == "POST"
        assert call["url"] == "https://api.openai.com/v1/embeddings"
        assert call["kwargs"]["json"]["input"] == "triple hybrid rag readiness probe"

    def test_embedding_readiness_rejects_invalid_embedding_response(self, monkeypatch: Any) -> None:
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        profile = _embedding_profile_payload(dimensions=3)
        profile.update(
            {
                "provider_type": "openai_compatible",
                "base_url": "https://api.openai.com/v1",
                "model": "text-embedding-3-small",
                "api_key": RAW_SECRET,
                "has_api_key": True,
            }
        )
        pool.conn.seed_profile(profile)
        monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
        _MockAsyncClient.json_payload = {"data": [{"embedding": [0.0, 0.0, 0.0]}]}

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
                headers=TENANT_HEADERS,
                json={},
            )
        finally:
            _clear_app(main)

        assert response.status_code == 200, response.json()
        readiness = response.json()["readiness"]
        assert readiness["ready"] is False
        assert readiness["condition_status"]["Reachable"] is True
        assert readiness["condition_status"]["ModelCompatible"] is False
        assert readiness["condition_status"]["DimensionsCompatible"] is False
        assert readiness["details"]["reasons"]["ModelCompatible"] == "invalid_response_shape"


# ═══════════════════════════════════════════════════════════════════════════════════
#  TestRerankerReadinessProbe
# ═══════════════════════════════════════════════════════════════════════════════════


class TestRerankerReadinessProbe:
    def test_reranker_readiness_probe(self, monkeypatch: Any) -> None:
        """Mock /rerank response, verify readiness conditions include ModelCompatible."""
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        pool = _install_profile_pool(main)
        profile = _reranker_profile_payload(top_n=20)
        profile.update(
            {
                "provider_type": "openai_compatible",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4.1-mini",
                "api_key": RAW_SECRET,
                "has_api_key": True,
            }
        )
        pool.conn.seed_profile(profile)
        monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
        _MockAsyncClient.json_payload = {"results": [{"relevance_score": 0.7}]}

        try:
            response = TestClient(main.app).post(
                "/v1/llm-profiles/11111111-1111-1111-1111-111111111111/readiness",
                headers=TENANT_HEADERS,
                json={},
            )
            calls = list(_MockAsyncClient.calls)
        finally:
            _clear_app(main)

        assert response.status_code == 200, response.json()
        payload = response.json()
        _assert_redacted_profile_subset(payload)
        assert payload["readiness_status"] in ("ready", "not_ready", "degraded")
        readiness = payload["readiness"]
        condition_names = list(readiness["condition_status"])
        assert "ModelCompatible" in condition_names, (
            f"Expected ModelCompatible in {condition_names}"
        )
        assert readiness["connection_attempted"] is True
        assert readiness["condition_status"]["Configured"] is True
        assert readiness["condition_status"]["Ready"] is True
        call = calls[0]
        assert call["method"] == "POST"
        assert call["url"] == "https://api.openai.com/v1/rerank"
        assert call["kwargs"]["json"]["documents"] == ["readiness document"]


@pytest.mark.parametrize(("tenant_id", "expected_ready"), [("tenant-a", False), ("tenant-b", True)])
def test_ocr_profile_readiness_uses_persisted_tenant_backend(
    monkeypatch: Any, tenant_id: str, expected_ready: bool
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: cast(Any, RAGConfig)(_env_file=None, rag_ocr_backend="local_vrag"),
    )
    pool = _install_profile_pool(main)
    profile = _profile_payload()
    profile.update(
        tenant_id=tenant_id,
        provider_type="local_vrag",
        provider_kind="ocr",
        base_url="http://127.0.0.1:8000",
        model="ocr_glm",
        has_api_key=False,
        api_key=None,
    )
    pool.conn.seed_profile(profile)
    loaded_tenants: list[str] = []

    async def persisted_overrides(_pool: Any, *, tenant_id: str, **_kwargs: Any) -> dict[str, Any]:
        loaded_tenants.append(tenant_id)
        return {"rag_ocr_backend": "lighton" if tenant_id == "tenant-a" else "glm"}

    monkeypatch.setattr(main, "_load_runtime_config_overrides", persisted_overrides)
    requests = _install_local_vrag_ocr_mock_transport(monkeypatch, response_model="ocr_glm")
    headers = {**TENANT_HEADERS, "X-Tenant-ID": tenant_id, "X-Subject-Tenants": tenant_id}
    try:
        response = TestClient(main.app).post(
            f"/v1/llm-profiles/{profile['id']}/readiness", headers=headers, json={}
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    readiness = response.json()["readiness"]
    assert readiness["ready"] is expected_ready
    if expected_ready:
        assert readiness["details"]["core_health_check"]["inference"]["ok"] is True
        assert len(requests) == 1
    else:
        assert readiness["details"]["core_health_check"]["error"] == "ocr_model_mismatch"
        assert requests == []
    assert loaded_tenants == [tenant_id]
