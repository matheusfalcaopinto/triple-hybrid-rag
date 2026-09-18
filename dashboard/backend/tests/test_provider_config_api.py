"""Provider configuration dashboard API tests."""

from __future__ import annotations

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

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
    "X-Subject-Roles": "owner",
}
RAW_SECRET = "jina_super-secret-provider-token"


class _FakeReadinessConn:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.profiles: list[dict[str, Any]] = []
        self.raw_snapshot_args: list[tuple[Any, ...]] = []

    async def execute(self, query: str, *args: Any) -> None:
        if "rag_provider_readiness_snapshots" not in query:
            return
        self.raw_snapshot_args.append(args)
        payload = json.loads(args[8]) if isinstance(args[8], str) else args[8]
        metadata = json.loads(args[9]) if isinstance(args[9], str) else args[9]
        self.rows.append(
            {
                "snapshot_id": args[0],
                "tenant_id": args[1],
                "provider_kind": args[2],
                "provider_name": args[3],
                "collection": args[4],
                "ready": args[5],
                "status": args[6],
                "endpoint_url": args[7],
                "payload": payload,
                "metadata": metadata,
                "created_at": "2026-05-07T00:00:00+00:00",
            }
        )

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "rag_llm_provider_profiles" in query:
            normalized = " ".join(query.lower().split())
            if "provider_kind = any" in normalized:
                tenant_id = str(args[0])
                kinds = {str(kind) for kind in args[1]}
            else:
                kind, tenant_id = str(args[0]), str(args[1])
                kinds = {kind}
            return [
                dict(row)
                for row in self.profiles
                if row["tenant_id"] == tenant_id
                and row["provider_kind"] in kinds
                and row.get("is_active") is True
                and row.get("deleted_at") is None
                and (
                    "readiness_status = 'ready'" not in normalized
                    or row.get("readiness_status") == "ready"
                )
            ]
        return []

    async def fetchrow(self, _query: str, *args: Any) -> dict[str, Any] | None:
        tenant_id, provider_kind, provider_name, collection = args[:4]
        for row in reversed(self.rows):
            if (
                row["tenant_id"] == tenant_id
                and row["provider_kind"] == provider_kind
                and row["provider_name"] == provider_name
                and row["collection"] == collection
            ):
                return {
                    "snapshot_id": row["snapshot_id"],
                    "payload": row["payload"],
                    "created_at": row["created_at"],
                }
        return None


class _FakeReadinessPool:
    def __init__(self) -> None:
        self.conn = _FakeReadinessConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeReadinessConn]:
        yield self.conn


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


class _MockLocalVRAGProbe:
    payload: dict[str, Any] = {
        "ready": True,
        "status": "ready",
        "inference": {"ok": True, "operation": "embed_query", "dimensions": 1024},
    }
    instances: list[_MockLocalVRAGProbe] = []

    def __init__(self, config: RAGConfig) -> None:
        self.config = config
        self.closed = False
        self.instances.append(self)

    async def health_check(self) -> dict[str, Any]:
        return dict(self.payload)

    async def close(self) -> None:
        self.closed = True


def _install_local_vrag_probe(
    monkeypatch: Any,
    main: Any,
    *,
    payload: dict[str, Any] | None = None,
) -> type[_MockLocalVRAGProbe]:
    class Probe(_MockLocalVRAGProbe):
        pass

    Probe.payload = payload or dict(_MockLocalVRAGProbe.payload)
    Probe.instances = []
    monkeypatch.setattr(main, "LocalVisualRAGEmbedder", Probe)
    monkeypatch.setattr(main, "LocalVisualRAGReranker", Probe)
    monkeypatch.setattr(main, "LocalVisualRAGOCR", Probe)
    return Probe


def _install_local_vrag_ocr_mock_transport(
    monkeypatch: Any,
    *,
    response_model: str | None,
    text: str = "readiness text from configured local OCR model",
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
    spec = importlib.util.spec_from_file_location(
        "dashboard_provider_config_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _configure_app(monkeypatch: Any, main_module: Any) -> None:
    config = RAGConfig(
        default_tenant_id="default",
        rag_embed_provider="jina",
        jina_api_key=RAW_SECRET,
        jina_api_base="https://api.jina.ai/v1",
        rag_embed_dim_store=1536,
    )
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config,
        tenant_configs={
            "default": {},
            "tenant-a": {
                "policy": {
                    "sensitive_collections": ["restricted"],
                }
            },
        },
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
    main_module.app.state.allow_header_auth_fallback = False


def _install_readiness_pool(main_module: Any) -> _FakeReadinessPool:
    _MockAsyncClient.calls.clear()
    pool = _FakeReadinessPool()
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    main_module.app.dependency_overrides[main_module.get_optional_db_pool] = lambda: pool
    return pool


def _mock_public_dns(monkeypatch: Any, main_module: Any) -> None:
    monkeypatch.setattr(
        main_module.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(main_module.socket.AF_INET, 0, 0, "", ("93.184.216.34", 0))],
    )


def test_provider_config_redacts_secrets_and_surfaces_dimension_warning(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    rendered = str(payload)
    assert RAW_SECRET not in rendered
    embedding = payload["providers"]["embedding"]
    selected = [item for item in embedding["options"] if item["selected"]][0]
    assert selected["provider_name"] == "jina"
    assert selected["configuration"]["api_key"] == "<redacted>"
    assert "jina" not in selected["configuration"]["api_key"]
    assert "..." not in selected["configuration"]["api_key"]
    assert selected["readiness"]["connection_attempted"] is False
    assert selected["readiness"]["checked_without_lifecycle"] is True
    assert [condition["name"] for condition in selected["readiness"]["conditions"]] == [
        "Configured",
        "PolicyAllowed",
        "EndpointSafe",
        "Reachable",
        "Authenticated",
        "ModelCompatible",
        "DimensionsCompatible",
        "Ready",
    ]
    assert selected["readiness"]["warnings"]
    assert selected["readiness"]["condition_status"]["DimensionsCompatible"] is False
    assert payload["lifecycle_controls"] == {"start": False, "stop": False, "restart": False}


def test_provider_capabilities_endpoint_excludes_runtime_fake_options() -> None:
    main = _load_dashboard_main()

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).get("/v1/providers")
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    provider_names = [
        option["provider_name"] for options in payload["providers"].values() for option in options
    ]
    assert "fake" not in provider_names
    assert all(
        option["test_only"] is False
        for options in payload["providers"].values()
        for option in options
    )


def test_provider_config_excludes_runtime_fake_choices(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    options = [
        option
        for provider_group in payload["providers"].values()
        for option in provider_group["options"]
    ]
    assert all(option["provider_name"] != "fake" for option in options)
    assert all(not option["selected"] for option in options if option["provider_name"] == "fake")
    assert all(option["capabilities"]["test_only"] is False for option in options)


def test_provider_config_surfaces_real_baseline_selections(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        rag_embed_provider="fake",
        rag_rerank_provider="fake",
        rag_llm_provider="fake",
        rag_ocr_provider="fake",
        rag_parser_provider="fake",
        rag_vector_store_provider="fake",
        rag_lexical_store_provider="fake",
        rag_graph_store_provider="fake",
        rag_memory_store_provider="fake",
        rag_web_search_provider="fake",
        rag_object_storage_provider="fake",
        rag_workflow_provider="fake",
        rag_observability_provider="fake",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    providers = response.json()["providers"]
    expected = {
        "embedding": "local_vrag",
        "reranker": "local_vrag",
        "ocr": "local_vrag",
        "parser": "document_loader",
        "vector_store": "postgres",
        "lexical_store": "postgres",
        "graph_store": "postgres",
        "memory_store": "postgres",
        "web_search": "disabled",
        "object_storage": "local",
        "workflow": "db",
        "observability": "db_otel",
    }
    for provider_kind, provider_name in expected.items():
        assert providers[provider_kind]["selected"] == provider_name
        selected = [option for option in providers[provider_kind]["options"] if option["selected"]]
        assert [option["provider_name"] for option in selected] == [provider_name]
        assert selected[0]["capabilities"]["test_only"] is False


def test_local_vrag_config_uses_kind_and_legacy_loopback_endpoints(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        local_vrag_api_base="https://example.invalid",
        rag_embed_provider="local_vrag",
        rag_rerank_provider="local_vrag",
        rag_ocr_provider="local_vrag",
        rag_llm_provider="local_vrag",
        rag_embed_api_base="http://127.0.0.1:8000/v1",
        rag_rerank_api_base="http://127.0.0.1:8000/v1",
        rag_ocr_api_base="",
        local_vrag_llm_model="local-vrag-chat",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    cast(Any, main)._runtime_config_overrides["openai_base_url"] = "https://127.0.0.1:8087/v1"
    cast(Any, main)._runtime_config_overrides["openai_model"] = "Qwen3.5-4B-Q4_K_M.gguf"

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    providers = response.json()["providers"]
    expected_endpoints = {
        "embedding": "http://127.0.0.1:8000",
        "reranker": "http://127.0.0.1:8000",
        "ocr": "https://127.0.0.1:9443",
    }
    for provider_kind, endpoint_url in expected_endpoints.items():
        selected = [option for option in providers[provider_kind]["options"] if option["selected"]][
            0
        ]
        assert selected["provider_name"] == "local_vrag"
        assert selected["configuration"]["endpoint_url"] == endpoint_url
        assert selected["readiness"]["condition_status"]["EndpointSafe"] is True
    llm_selected = [option for option in providers["llm"]["options"] if option["selected"]][0]
    assert llm_selected["provider_name"] == "local_vrag"
    assert llm_selected["configuration"]["endpoint_url"] == "https://127.0.0.1:8087/v1"
    assert llm_selected["configuration"]["model"] == "local-vrag-chat"
    assert llm_selected["readiness"]["condition_status"]["EndpointSafe"] is True


def test_local_vrag_config_uses_explicit_per_kind_endpoints_without_default_leak(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        local_vrag_api_base="https://legacy-local.example.test/v1",
        rag_embed_provider="local_vrag",
        rag_rerank_provider="local_vrag",
        rag_ocr_provider="local_vrag",
        rag_llm_provider="local_vrag",
        rag_embed_api_base="https://embed-local.example.test/v1",
        rag_rerank_api_base="https://default-rerank.example.test/v1",
        rag_ocr_api_base="https://ocr-local.example.test/v1",
        local_vrag_llm_model="local-chat-model",
        openai_model="openai-chat-model",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main)._runtime_config_overrides["rag_rerank_api_base"] = (
        "https://rerank-local.example.test/v1"
    )

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    providers = response.json()["providers"]
    embedding = [option for option in providers["embedding"]["options"] if option["selected"]][0]
    reranker = [option for option in providers["reranker"]["options"] if option["selected"]][0]
    ocr = [option for option in providers["ocr"]["options"] if option["selected"]][0]
    llm = [option for option in providers["llm"]["options"] if option["selected"]][0]

    assert embedding["configuration"]["endpoint_url"] == "https://embed-local.example.test"
    assert reranker["configuration"]["endpoint_url"] == "https://rerank-local.example.test"
    assert ocr["configuration"]["endpoint_url"] == "https://ocr-local.example.test"
    assert llm["configuration"]["model"] == "local-chat-model"


def test_local_vrag_config_uses_legacy_shared_endpoint_when_kind_base_is_blank(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        local_vrag_api_base="https://legacy-local.example.test/v1",
        rag_embed_provider="local_vrag",
        rag_rerank_provider="local_vrag",
        rag_ocr_provider="local_vrag",
        rag_embed_api_base="",
        rag_rerank_api_base="",
        rag_ocr_api_base="",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    providers = response.json()["providers"]
    for provider_kind in ("embedding", "reranker", "ocr"):
        selected = [option for option in providers[provider_kind]["options"] if option["selected"]][
            0
        ]
        assert selected["configuration"]["endpoint_url"] == "https://legacy-local.example.test"


def test_local_vrag_readiness_uses_explicit_kind_endpoint_in_runtime_probe(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        local_vrag_api_base="https://127.0.0.1:9443/v1",
        rag_embed_provider="local_vrag",
        rag_embed_api_base="https://127.0.0.1:9555/v1",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    probe = _install_local_vrag_probe(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={"provider_kind": "embedding", "provider_name": "local_vrag"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is True
    assert readiness["endpoint_url"] == "https://127.0.0.1:9555"
    assert probe.instances[0].config.rag_embed_api_base == "https://127.0.0.1:9555"
    assert probe.instances[0].config.local_vrag_api_base == "https://127.0.0.1:9443"
    assert _MockAsyncClient.calls == []


def test_local_vrag_readiness_allows_loopback_https_and_probes_health(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        local_vrag_api_base="https://example.invalid",
        rag_embed_provider="local_vrag",
        rag_embed_api_base="",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    cast(Any, main)._runtime_config_overrides["openai_base_url"] = "https://127.0.0.1:8087/v1"
    _install_readiness_pool(main)
    probe = _install_local_vrag_probe(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={"provider_kind": "embedding", "provider_name": "local_vrag"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is True
    assert readiness["endpoint_url"] == "https://127.0.0.1:9443"
    assert readiness["condition_status"]["EndpointSafe"] is True
    assert readiness["connection_attempted"] is True
    assert readiness["core_health_check"]["inference"]["operation"] == "embed_query"
    assert probe.instances[0].config.rag_embed_api_base == "https://127.0.0.1:9443"
    assert probe.instances[0].closed is True
    assert _MockAsyncClient.calls == []


def test_local_vrag_llm_readiness_uses_chat_model_status(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        local_vrag_api_base="https://example.invalid",
        rag_llm_provider="local_vrag",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    cast(Any, main)._runtime_config_overrides["openai_base_url"] = "https://127.0.0.1:8087/v1"
    cast(Any, main)._runtime_config_overrides["openai_model"] = "Qwen3.5-4B-Q4_K_M.gguf"
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"choices": [{"message": {"content": "ok"}}]}

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={"provider_kind": "llm", "provider_name": "local_vrag"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is True
    assert readiness["endpoint_url"] == "https://127.0.0.1:8087/v1"
    assert readiness["condition_status"]["ModelCompatible"] is True
    assert _MockAsyncClient.calls[0]["method"] == "POST"
    assert _MockAsyncClient.calls[0]["url"] == "https://127.0.0.1:8087/v1/chat/completions"
    assert _MockAsyncClient.calls[0]["kwargs"]["json"]["messages"]
    assert _MockAsyncClient.calls[0]["client_kwargs"]["verify"] is False


@pytest.mark.parametrize(
    ("response_model", "expected_ready"),
    [
        ("ocr_glm", False),
        (None, False),
        ("lightonai/LightOnOCR-2-1B", True),
    ],
)
def test_local_vrag_ocr_readiness_enforces_named_backend_response_model(
    monkeypatch: Any,
    response_model: str | None,
    expected_ready: bool,
) -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_ocr_provider="local_vrag",
        rag_ocr_backend="lighton",
        rag_ocr_model="ocr_lighton",
        rag_ocr_api_base="http://127.0.0.1:8000",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    requests = _install_local_vrag_ocr_mock_transport(
        monkeypatch,
        response_model=response_model,
    )

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={"provider_kind": "ocr", "provider_name": "local_vrag"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    readiness = response.json()["readiness"]
    assert readiness["ready"] is expected_ready
    assert readiness["condition_status"]["Reachable"] is expected_ready
    assert readiness["condition_status"]["ModelCompatible"] is expected_ready
    assert readiness["endpoint_url"] == "http://127.0.0.1:8000"
    assert readiness["connection_attempted"] is True
    assert _multipart_contains(requests, "ocr_lighton")
    if expected_ready:
        assert readiness["warnings"] == []
    else:
        assert "ModelCompatible:inference_probe_failed" in readiness["warnings"]
        assert "missing or mismatched" in readiness["error"]


@pytest.mark.parametrize(
    ("age_minutes", "endpoint_url"),
    [(0, None), (30, None), (0, "http://127.0.0.1:9000")],
)
def test_provider_readiness_uses_active_saved_ocr_profile_when_no_explicit_endpoint(
    monkeypatch: Any,
    age_minutes: int,
    endpoint_url: str | None,
) -> None:
    """Generic readiness should probe the same active OCR profile upload will use."""

    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_ocr_provider="local_vrag",
        rag_ocr_backend="lighton",
        rag_ocr_model="base-unselected-ocr-model",
        rag_ocr_api_base="http://127.0.0.1:7000",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}}
    )
    main.app.state.allow_header_auth_fallback = True

    now = datetime.now(UTC)
    pool = _FakeReadinessPool()
    pool.conn.profiles.append(
        {
            "id": "00000000-0000-0000-0000-000000000901",
            "tenant_id": "tenant-a",
            "provider_kind": "ocr",
            "provider_type": "local_vrag",
            "provider_name": "local_vrag",
            "display_name": "Tenant A LightOn OCR",
            "base_url": "http://127.0.0.1:8000",
            "model": "lightonai/LightOnOCR-2-1B",
            "config": {},
            "has_api_key": False,
            "is_active": True,
            "readiness_status": "ready",
            "readiness_checked_at": now - timedelta(minutes=age_minutes),
            "created_at": now,
            "updated_at": now,
            "deleted_at": None,
        }
    )
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: pool
    requests = _install_local_vrag_ocr_mock_transport(
        monkeypatch,
        response_model="lightonai/LightOnOCR-2-1B",
    )

    try:
        client = TestClient(main.app)
        tenant_a = client.post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "ocr",
                "provider_name": "local_vrag",
                "endpoint_url": endpoint_url,
            },
            headers=TENANT_HEADERS,
        )
        tenant_b = client.post(
            "/v1/providers/readiness",
            json={"provider_kind": "ocr", "provider_name": "local_vrag"},
            headers={**TENANT_HEADERS, "X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-b"},
        )
    finally:
        _clear_app(main)

    assert tenant_b.status_code == 200, tenant_b.json()
    assert tenant_b.json()["readiness"]["endpoint_url"] == "http://127.0.0.1:7000"
    assert tenant_b.json()["readiness"]["ready"] is False
    assert tenant_b.json()["readiness"]["core_health_check"]["error"] == "ocr_model_mismatch"
    if age_minutes:
        assert tenant_a.status_code == 503
        assert tenant_a.json()["detail"]["reason"] == "profile_readiness_not_fresh"
        assert requests == []
    elif endpoint_url:
        assert tenant_a.status_code == 200
        assert tenant_a.json()["readiness"]["endpoint_url"] == endpoint_url
        assert tenant_a.json()["readiness"]["ready"] is False
        assert requests == []
    else:
        assert tenant_a.status_code == 200, tenant_a.json()
        assert tenant_a.json()["readiness"]["ready"] is True
        assert tenant_a.json()["readiness"]["endpoint_url"] == "http://127.0.0.1:8000"
        assert len(requests) == 1
        assert str(requests[0].url) == "http://127.0.0.1:8000/v1/ocr"
        assert _multipart_contains(requests, "lightonai/LightOnOCR-2-1B")
        assert not _multipart_contains(requests, "base-unselected-ocr-model")


def test_local_vrag_readiness_reports_unloaded_model_as_not_ready(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        local_vrag_api_base="https://example.invalid",
        rag_embed_provider="local_vrag",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    _install_readiness_pool(main)
    _install_local_vrag_probe(
        monkeypatch,
        main,
        payload={
            "ready": False,
            "status": "unhealthy",
            "error": "model_unloaded",
            "inference": {"ok": False, "operation": "embed_query"},
        },
    )
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={"provider_kind": "embedding", "provider_name": "local_vrag"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is False
    assert readiness["condition_status"]["Reachable"] is False
    assert readiness["condition_status"]["ModelCompatible"] is False
    assert readiness["conditions"][5]["reason"] == "inference_probe_failed"
    assert readiness["warnings"] == [
        "Reachable:core_health_check_failed",
        "Authenticated:core_health_check_failed",
        "ModelCompatible:inference_probe_failed",
    ]


def test_local_vrag_readiness_normalizes_explicit_v1_endpoint(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default", rag_embed_provider="local_vrag")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    probe = _install_local_vrag_probe(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "local_vrag",
                "endpoint_url": "https://127.0.0.1:9443/v1",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is True
    assert readiness["endpoint_url"] == "https://127.0.0.1:9443"
    assert probe.instances[0].config.rag_embed_api_base == "https://127.0.0.1:9443"
    assert _MockAsyncClient.calls == []


def test_local_vrag_readiness_rejects_external_endpoint_before_connection(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default", rag_embed_provider="local_vrag")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "local_vrag",
                "endpoint_url": "https://attacker.example/v1",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is False
    assert readiness["condition_status"]["EndpointSafe"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_provider_config_surfaces_latest_matching_readiness_snapshot(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        local_vrag_api_base="https://example.invalid",
        rag_embed_provider="local_vrag",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    pool = _install_readiness_pool(main)
    _install_local_vrag_probe(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        client = TestClient(main.app)
        readiness_response = client.post(
            "/v1/providers/readiness",
            json={"provider_kind": "embedding", "provider_name": "local_vrag"},
            headers=TENANT_HEADERS,
        )
        config_response = client.get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert readiness_response.status_code == 200
    assert config_response.status_code == 200
    providers = config_response.json()["providers"]
    selected = [option for option in providers["embedding"]["options"] if option["selected"]][0]
    readiness = selected["readiness"]
    assert selected["provider_name"] == "local_vrag"
    assert readiness["snapshot_id"]
    assert readiness["ready"] is True
    assert readiness["status"] == "ready"
    assert readiness["connection_attempted"] is True
    assert readiness["condition_status"]["Reachable"] is True
    raw_args = pool.conn.raw_snapshot_args[-1]
    assert isinstance(raw_args[8], str)
    assert isinstance(raw_args[9], str)
    assert raw_args[3] == "local_vrag"
    assert json.loads(raw_args[8])["ready"] is True
    assert isinstance(json.loads(raw_args[9]), dict)
    assert pool.conn.rows[-1]["provider_name"] == "local_vrag"
    assert pool.conn.rows[-1]["payload"]["ready"] is True
    assert isinstance(pool.conn.rows[-1]["metadata"], dict)
    assert _MockAsyncClient.calls == []


def test_provider_config_keeps_current_static_conditions_when_snapshot_is_stale(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    cast(Any, main)._runtime_config_overrides["rag_embed_dim_store"] = 1024

    try:
        client = TestClient(main.app)
        readiness_response = client.post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "collection": "general",
                "api_key": RAW_SECRET,
                "endpoint_url": "https://api.jina.ai/v1",
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
        assert readiness_response.status_code == 200
        assert pool.conn.rows

        cast(Any, main)._policy_service = TenantPolicyService(
            config=main.get_settings(),
            tenant_configs={
                "default": {},
                "tenant-a": {"policy": {"sensitive_collections": ["general"]}},
            },
        )
        config_response = client.get(
            "/v1/providers/config?collection=general", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert config_response.status_code == 200
    selected = [
        option
        for option in config_response.json()["providers"]["embedding"]["options"]
        if option["selected"]
    ][0]
    readiness = selected["readiness"]
    assert readiness["snapshot_id"]
    assert readiness["ready"] is False
    assert readiness["condition_status"]["Reachable"] is True
    assert readiness["condition_status"]["PolicyAllowed"] is False
    assert "PolicyAllowed:sensitive_external_provider_blocked" in readiness["warnings"]


def test_provider_config_keeps_current_model_condition_for_non_local_snapshot(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    cast(Any, main)._runtime_config_overrides["rag_embed_dim_store"] = 1024

    try:
        client = TestClient(main.app)
        readiness_response = client.post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "collection": "general",
                "api_key": RAW_SECRET,
                "endpoint_url": "https://api.jina.ai/v1",
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
        assert readiness_response.status_code == 200

        cast(Any, main)._runtime_config_overrides["jina_embed_model"] = ""
        config_response = client.get(
            "/v1/providers/config?collection=general", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert config_response.status_code == 200
    selected = [
        option
        for option in config_response.json()["providers"]["embedding"]["options"]
        if option["selected"]
    ][0]
    readiness = selected["readiness"]
    assert "snapshot_id" not in readiness
    assert readiness["ready"] is False
    assert readiness["condition_status"]["Reachable"] is False
    assert readiness["condition_status"]["ModelCompatible"] is False
    assert readiness["conditions"][5]["reason"] == "missing_model"


def test_provider_config_ignores_snapshot_after_api_key_changes(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    cast(Any, main)._runtime_config_overrides["rag_embed_dim_store"] = 1024

    try:
        client = TestClient(main.app)
        readiness_response = client.post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "collection": "general",
                "api_key": RAW_SECRET,
                "endpoint_url": "https://api.jina.ai/v1",
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
        assert readiness_response.status_code == 200

        cast(Any, main)._runtime_config_overrides["jina_api_key"] = "jina_changed-token-value"
        config_response = client.get(
            "/v1/providers/config?collection=general", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert config_response.status_code == 200
    selected = [
        option
        for option in config_response.json()["providers"]["embedding"]["options"]
        if option["selected"]
    ][0]
    readiness = selected["readiness"]
    assert "snapshot_id" not in readiness
    assert readiness["ready"] is False
    assert readiness["connection_attempted"] is False
    assert readiness["condition_status"]["Reachable"] is False
    assert readiness["conditions"][3]["reason"] == "not_checked"


def test_provider_config_preserves_persisted_secrets_shape(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    cast(Any, main)._runtime_config_overrides["rag_embed_dim_store"] = 1024

    try:
        client = TestClient(main.app)
        readiness_response = client.post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "collection": "general",
                "api_key": RAW_SECRET,
                "endpoint_url": "https://api.jina.ai/v1",
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
        config_response = client.get(
            "/v1/providers/config?collection=general", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert readiness_response.status_code == 200
    assert config_response.status_code == 200
    selected = [
        option
        for option in config_response.json()["providers"]["embedding"]["options"]
        if option["selected"]
    ][0]
    secrets = selected["readiness"]["secrets"]
    assert isinstance(secrets, dict)
    assert secrets["api_key"] != RAW_SECRET
    assert RAW_SECRET not in str(config_response.json())


def test_provider_config_surfaces_optional_langfuse_with_redacted_secrets(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    raw_secret = "sk-langfuse-secret-provider-token"
    config = RAGConfig(
        rag_observability_provider="langfuse",
        langfuse_host="https://langfuse.example.test",
        langfuse_public_key="pk-langfuse-public-key",
        langfuse_secret_key=raw_secret,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._runtime_config_overrides["langfuse_host"] = (
        "https://tenant-langfuse.example.test"
    )
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    rendered = str(payload)
    observability = payload["providers"]["observability"]
    selected = [option for option in observability["options"] if option["selected"]][0]
    assert observability["selected"] == "langfuse"
    assert selected["provider_name"] == "langfuse"
    assert selected["capabilities"]["requires_configuration"] is True
    assert selected["capabilities"]["requires_network"] is True
    assert selected["configuration"]["api_key"] != raw_secret
    assert selected["configuration"]["endpoint_url"] == "https://tenant-langfuse.example.test"
    assert raw_secret not in rendered
    assert selected["readiness"]["connection_attempted"] is False
    assert selected["readiness"]["condition_status"]["Reachable"] is False


def test_provider_config_replaces_fake_selected_values_with_runtime_defaults(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        rag_embed_provider="fake",
        rag_rerank_provider="fake",
        rag_vector_store_provider="fake",
        rag_lexical_store_provider="fake",
        rag_graph_store_provider="fake",
        rag_memory_store_provider="fake",
        rag_web_search_provider="fake",
        rag_object_storage_provider="fake",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    selected_values = [group["selected"] for group in payload["providers"].values()]
    assert "fake" not in selected_values
    assert payload["providers"]["embedding"]["selected"] == "local_vrag"
    assert payload["providers"]["vector_store"]["selected"] == "postgres"
    assert payload["providers"]["web_search"]["selected"] == "disabled"


class _FakeRuntimeConfigConn:
    def __init__(self) -> None:
        self.overrides: dict[tuple[str, str], dict[str, Any]] = {}
        self.audit: list[dict[str, Any]] = []

    async def execute(self, query: str, *args: Any) -> str:
        normalized = " ".join(query.lower().split())
        if "insert into rag_runtime_config_overrides" in normalized:
            tenant_id, key, value_json, metadata, actor, expires_at = args[:6]
            self.overrides[(str(tenant_id), str(key))] = {
                "tenant_id": str(tenant_id),
                "config_key": str(key),
                "value_json": value_json,
                "metadata": metadata,
                "set_by": actor,
                "updated_at": datetime.now(UTC),
                "expires_at": expires_at,
            }
            return "INSERT 0 1"
        if "insert into rag_audit_events" in normalized:
            payload = json.loads(args[5]) if isinstance(args[5], str) else args[5]
            metadata = json.loads(args[12]) if isinstance(args[12], str) else args[12]
            self.audit.append(
                {
                    "id": args[0],
                    "tenant_id": args[1],
                    "event_type": args[2],
                    "target_table": args[3],
                    "actor": args[4],
                    "payload": payload,
                    "set_at": args[6],
                    "event_id": args[7],
                    "action": args[8],
                    "resource_type": args[9],
                    "resource_id": args[10],
                    "outcome": args[11],
                    "metadata": metadata,
                }
            )
            return "INSERT 0 1"
        return "OK"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        tenant_id = str(args[0]) if args else "tenant-a"
        if "delete from rag_runtime_config_overrides" in normalized:
            keys = {str(key) for key in args[1]}
            deleted: list[dict[str, Any]] = []
            for key in list(keys):
                if self.overrides.pop((tenant_id, key), None) is not None:
                    deleted.append({"config_key": key})
            return deleted
        if "from rag_audit_events" in normalized:
            return [
                row
                for row in reversed(self.audit)
                if row["tenant_id"] == tenant_id
                and row.get("target_table") == "rag_runtime_config_overrides"
            ]
        if "from rag_runtime_config_overrides" in normalized:
            return [
                dict(row)
                for (row_tenant, _), row in self.overrides.items()
                if row_tenant == tenant_id
            ]
        return []

    async def fetchrow(self, _query: str, *_args: Any) -> dict[str, Any] | None:
        return {"role": "admin"}


class _FakeRuntimeConfigPool:
    def __init__(self) -> None:
        self.conn = _FakeRuntimeConfigConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeRuntimeConfigConn]:
        yield self.conn


class _TransactionalRuntimeConfigConn(_FakeRuntimeConfigConn):
    def __init__(self, *, fail_key: str = "", fail_audit: bool = False) -> None:
        super().__init__()
        self.fail_key = fail_key
        self.fail_audit = fail_audit

    def transaction(self) -> Any:
        @asynccontextmanager
        async def _transaction() -> AsyncIterator[None]:
            overrides_snapshot = dict(self.overrides)
            audit_snapshot = list(self.audit)
            try:
                yield
            except Exception:
                self.overrides = overrides_snapshot
                self.audit = audit_snapshot
                raise

        return _transaction()

    async def execute(self, query: str, *args: Any) -> str:
        normalized = " ".join(query.lower().split())
        if "insert into rag_runtime_config_overrides" in normalized and args[1] == self.fail_key:
            raise RuntimeError("injected override failure")
        if "insert into rag_audit_events" in normalized and self.fail_audit:
            raise RuntimeError("injected audit failure")
        return await super().execute(query, *args)


class _TransactionalRuntimeConfigPool:
    def __init__(self, conn: _TransactionalRuntimeConfigConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_TransactionalRuntimeConfigConn]:
        yield self.conn


@pytest.mark.asyncio
async def test_runtime_config_persist_rolls_back_when_second_key_fails() -> None:
    main = _load_dashboard_main()
    conn = _TransactionalRuntimeConfigConn(fail_key="rag_ollama_timeout")
    pool = _TransactionalRuntimeConfigPool(conn)

    result = await main._persist_runtime_config_overrides(
        pool,
        tenant_id="tenant-a",
        overrides={"rag_ollama_model": "model-a", "rag_ollama_timeout": 2.0},
        actor="alice",
    )

    assert result["persisted"] is False
    assert result["durable"] is False
    assert conn.overrides == {}
    assert conn.audit == []


@pytest.mark.asyncio
async def test_runtime_config_persist_rolls_back_when_audit_fails() -> None:
    main = _load_dashboard_main()
    conn = _TransactionalRuntimeConfigConn(fail_audit=True)
    pool = _TransactionalRuntimeConfigPool(conn)

    result = await main._persist_runtime_config_overrides(
        pool,
        tenant_id="tenant-a",
        overrides={"rag_ollama_model": "model-a"},
        actor="alice",
    )

    assert result["persisted"] is False
    assert result["durable"] is False
    assert conn.overrides == {}
    assert conn.audit == []


@pytest.mark.asyncio
async def test_runtime_config_load_rejects_invalid_persisted_override() -> None:
    main = _load_dashboard_main()
    conn = _TransactionalRuntimeConfigConn()
    conn.overrides[("tenant-a", "database_url")] = {
        "tenant_id": "tenant-a",
        "config_key": "database_url",
        "value_json": '"postgresql://unsafe.example/db"',
        "metadata": "{}",
    }
    pool = _TransactionalRuntimeConfigPool(conn)

    with pytest.raises(HTTPException) as exc_info:
        await main._load_runtime_config_overrides(pool, tenant_id="tenant-a")

    assert exc_info.value.status_code == 503
    assert (
        cast(dict[str, Any], exc_info.value.detail)["reason"] == "invalid_runtime_config_overrides"
    )


class _FailingRuntimeConfigPool:
    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        raise RuntimeError("injected runtime config db failure")
        yield


@pytest.mark.asyncio
async def test_effective_tenant_config_fails_closed_when_runtime_config_unavailable(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    base_config = cast(Any, RAGConfig)(_env_file=None, rag_ollama_model="base-model")
    monkeypatch.setattr(main, "get_settings", lambda: base_config)

    with pytest.raises(HTTPException) as exc_info:
        await main._effective_tenant_config(_FailingRuntimeConfigPool(), "tenant-a")

    assert exc_info.value.status_code == 503
    assert cast(dict[str, Any], exc_info.value.detail)["reason"] == "runtime_config_unavailable"


class _RuntimeAndProfileConfigConn(_FakeRuntimeConfigConn):
    def __init__(self, profiles: list[dict[str, Any]]) -> None:
        super().__init__()
        self.profiles = profiles

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        if "from rag_llm_provider_profiles" not in normalized:
            return await super().fetch(query, *args)
        tenant_id = str(args[0])
        kinds = {str(kind) for kind in args[1]}
        rows = [
            dict(row)
            for row in self.profiles
            if row.get("tenant_id") == tenant_id
            and row.get("provider_kind") in kinds
            and row.get("is_active") is True
            and row.get("deleted_at") is None
        ]
        rows.sort(key=lambda row: (row.get("updated_at"), row.get("created_at")), reverse=True)
        return rows


class _RuntimeAndProfileConfigPool:
    def __init__(self, conn: _RuntimeAndProfileConfigConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_RuntimeAndProfileConfigConn]:
        yield self.conn


@pytest.mark.asyncio
async def test_effective_tenant_config_materializes_default_planner_model_as_local_value(
    monkeypatch: Any,
) -> None:
    from triple_hybrid_rag.core.query_planner import QueryPlanner

    main = _load_dashboard_main()
    monkeypatch.delenv("RAG_QUERY_PLANNER_MODEL", raising=False)
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="local_vrag",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="tenant-local-model",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    cast(dict[str, Any], main._runtime_config_overrides).clear()

    effective = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(_RuntimeAndProfileConfigConn([])),
        "tenant-a",
        provider_kinds=(),
    )

    assert "rag_query_planner_model" not in effective.model_fields_set
    assert effective.rag_query_planner_model == "tenant-local-model"
    planner = QueryPlanner(effective)
    assert planner.model == "tenant-local-model"
    assert planner.api_key == ""


@pytest.mark.asyncio
async def test_effective_tenant_config_preserves_explicit_default_planner_model(
    monkeypatch: Any,
) -> None:
    from triple_hybrid_rag.core.query_planner import QueryPlanner

    main = _load_dashboard_main()
    monkeypatch.delenv("RAG_QUERY_PLANNER_MODEL", raising=False)
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="local_vrag",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="tenant-local-model",
        rag_query_planner_model="gpt-5",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    cast(dict[str, Any], main._runtime_config_overrides).clear()

    effective = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(_RuntimeAndProfileConfigConn([])),
        "tenant-a",
        provider_kinds=(),
    )

    assert "rag_query_planner_model" in effective.model_fields_set
    planner = QueryPlanner(effective)
    assert planner.model == "gpt-5"
    assert planner.api_key == ""


@pytest.mark.asyncio
async def test_effective_tenant_config_local_vrag_llm_profile_sets_actual_planner_model(
    monkeypatch: Any,
) -> None:
    from triple_hybrid_rag.core.query_planner import QueryPlanner

    main = _load_dashboard_main()
    monkeypatch.delenv("RAG_QUERY_PLANNER_MODEL", raising=False)
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="local_vrag",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="base-local-model",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    cast(dict[str, Any], main._runtime_config_overrides).clear()
    now = datetime.now(UTC)
    conn = _RuntimeAndProfileConfigConn(
        [
            {
                "id": "00000000-0000-0000-0000-000000000701",
                "tenant_id": "tenant-a",
                "provider_kind": "llm",
                "provider_type": "local_vrag",
                "provider_name": "local_vrag",
                "base_url": "http://127.0.0.1:19087/v1",
                "model": "profile-local-model",
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "readiness_payload": {
                    "ready": True,
                    "details": {"contract_probe": {"ready": True}},
                },
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
        ]
    )

    effective = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(conn), "tenant-a", provider_kinds=("llm",)
    )

    assert effective.rag_llm_provider == "local_vrag"
    assert effective.openai_base_url == "http://127.0.0.1:19087/v1"
    assert effective.local_vrag_llm_model == "profile-local-model"
    assert "rag_query_planner_model" not in effective.model_fields_set
    assert effective.rag_query_planner_model == "profile-local-model"
    assert "local_vrag_llm_model" in effective.model_fields_set
    planner = QueryPlanner(effective)
    assert planner.model == "profile-local-model"
    assert planner.api_base == "http://127.0.0.1:19087/v1"


@pytest.mark.asyncio
async def test_effective_tenant_config_rehydrated_local_vrag_profile_updates_derived_planner_model(
    monkeypatch: Any,
) -> None:
    from dashboard.backend.provider_runtime import hydrate_effective_provider_profiles
    from triple_hybrid_rag.core.query_planner import QueryPlanner

    main = _load_dashboard_main()
    monkeypatch.delenv("RAG_QUERY_PLANNER_MODEL", raising=False)
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="local_vrag",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="base-local-model",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    cast(dict[str, Any], main._runtime_config_overrides).clear()
    now = datetime.now(UTC)
    first = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(
            _RuntimeAndProfileConfigConn(
                [
                    {
                        "id": "00000000-0000-0000-0000-000000000711",
                        "tenant_id": "tenant-a",
                        "provider_kind": "llm",
                        "provider_type": "local_vrag",
                        "provider_name": "local_vrag",
                        "base_url": "http://127.0.0.1:19087/v1",
                        "model": "old-profile-local-model",
                        "config": {},
                        "has_api_key": False,
                        "is_active": True,
                        "readiness_status": "ready",
                        "readiness_checked_at": now,
                        "readiness_payload": {
                            "ready": True,
                            "details": {"contract_probe": {"ready": True}},
                        },
                        "created_at": now,
                        "updated_at": now,
                        "deleted_at": None,
                    }
                ]
            )
        ),
        "tenant-a",
        provider_kinds=("llm",),
    )

    assert first.rag_query_planner_model == "old-profile-local-model"
    assert "rag_query_planner_model" not in first.model_fields_set

    second = await hydrate_effective_provider_profiles(
        first,
        _RuntimeAndProfileConfigPool(
            _RuntimeAndProfileConfigConn(
                [
                    {
                        "id": "00000000-0000-0000-0000-000000000712",
                        "tenant_id": "tenant-a",
                        "provider_kind": "llm",
                        "provider_type": "local_vrag",
                        "provider_name": "local_vrag",
                        "base_url": "http://127.0.0.1:20087/v1",
                        "model": "new-profile-local-model",
                        "config": {},
                        "has_api_key": False,
                        "is_active": True,
                        "readiness_status": "ready",
                        "readiness_checked_at": now,
                        "readiness_payload": {
                            "ready": True,
                            "details": {"contract_probe": {"ready": True}},
                        },
                        "created_at": now,
                        "updated_at": now,
                        "deleted_at": None,
                    }
                ]
            )
        ),
        "tenant-a",
        provider_kinds=("llm",),
    )

    assert second.local_vrag_llm_model == "new-profile-local-model"
    assert second.rag_query_planner_model == "new-profile-local-model"
    assert "rag_query_planner_model" not in second.model_fields_set
    assert QueryPlanner(second).model == "new-profile-local-model"


@pytest.mark.asyncio
async def test_effective_tenant_config_rehydrated_local_vrag_profile_preserves_explicit_planner_model(
    monkeypatch: Any,
) -> None:
    from dashboard.backend.provider_runtime import hydrate_effective_provider_profiles
    from triple_hybrid_rag.core.query_planner import QueryPlanner

    main = _load_dashboard_main()
    monkeypatch.delenv("RAG_QUERY_PLANNER_MODEL", raising=False)
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_llm_provider="local_vrag",
        openai_base_url="http://127.0.0.1:18087/v1",
        local_vrag_llm_model="base-local-model",
        rag_query_planner_model="gpt-5",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    cast(dict[str, Any], main._runtime_config_overrides).clear()
    now = datetime.now(UTC)
    first = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(
            _RuntimeAndProfileConfigConn(
                [
                    {
                        "id": "00000000-0000-0000-0000-000000000713",
                        "tenant_id": "tenant-a",
                        "provider_kind": "llm",
                        "provider_type": "local_vrag",
                        "provider_name": "local_vrag",
                        "base_url": "http://127.0.0.1:19087/v1",
                        "model": "old-profile-local-model",
                        "config": {},
                        "has_api_key": False,
                        "is_active": True,
                        "readiness_status": "ready",
                        "readiness_checked_at": now,
                        "readiness_payload": {
                            "ready": True,
                            "details": {"contract_probe": {"ready": True}},
                        },
                        "created_at": now,
                        "updated_at": now,
                        "deleted_at": None,
                    }
                ]
            )
        ),
        "tenant-a",
        provider_kinds=("llm",),
    )

    assert first.rag_query_planner_model == "gpt-5"
    assert "rag_query_planner_model" in first.model_fields_set

    second = await hydrate_effective_provider_profiles(
        first,
        _RuntimeAndProfileConfigPool(
            _RuntimeAndProfileConfigConn(
                [
                    {
                        "id": "00000000-0000-0000-0000-000000000714",
                        "tenant_id": "tenant-a",
                        "provider_kind": "llm",
                        "provider_type": "local_vrag",
                        "provider_name": "local_vrag",
                        "base_url": "http://127.0.0.1:20087/v1",
                        "model": "new-profile-local-model",
                        "config": {},
                        "has_api_key": False,
                        "is_active": True,
                        "readiness_status": "ready",
                        "readiness_checked_at": now,
                        "readiness_payload": {
                            "ready": True,
                            "details": {"contract_probe": {"ready": True}},
                        },
                        "created_at": now,
                        "updated_at": now,
                        "deleted_at": None,
                    }
                ]
            )
        ),
        "tenant-a",
        provider_kinds=("llm",),
    )

    assert second.local_vrag_llm_model == "new-profile-local-model"
    assert second.rag_query_planner_model == "gpt-5"
    assert "rag_query_planner_model" in second.model_fields_set
    assert QueryPlanner(second).model == "gpt-5"


@pytest.mark.asyncio
async def test_effective_tenant_config_hydrates_active_embedding_and_rerank_profiles_after_overrides(
    monkeypatch: Any,
) -> None:
    from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint

    main = _load_dashboard_main()
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_embed_provider="local_vrag",
        rag_embed_model="base-embed",
        rag_embed_dim_store=1024,
        rag_rerank_provider="local",
        rag_rerank_model="base-rerank",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    cast(dict[str, Any], main._runtime_config_overrides).clear()
    cast(dict[str, Any], main._runtime_config_overrides).update(
        {
            "rag_embed_provider": "jina",
            "rag_rerank_provider": "jina",
            "rag_rerank_model": "override-rerank",
        }
    )
    now = datetime.now(UTC)
    conn = _RuntimeAndProfileConfigConn(
        [
            {
                "id": "00000000-0000-0000-0000-000000000301",
                "tenant_id": "tenant-a",
                "provider_kind": "embedding",
                "provider_type": "ollama",
                "provider_name": "ollama",
                "base_url": "http://127.0.0.1:11435",
                "model": "tenant-embed",
                "dimensions": 768,
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
            {
                "id": "00000000-0000-0000-0000-000000000302",
                "tenant_id": "tenant-a",
                "provider_kind": "reranker",
                "provider_type": "local_vrag",
                "provider_name": "local_vrag",
                "base_url": "https://127.0.0.1:9444",
                "model": "tenant-rerank",
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
        ]
    )

    effective = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(conn), "tenant-a", provider_kinds=None
    )

    assert effective.rag_embed_provider == "ollama"
    assert effective.rag_embed_model == "tenant-embed"
    assert effective.rag_ollama_embed_model == "tenant-embed"
    assert effective.rag_embed_dim_store == 768
    assert effective.rag_rerank_provider == "local_vrag"
    assert effective.rag_rerank_model == "tenant-rerank"
    assert effective.rag_rerank_api_base == "https://127.0.0.1:9444"
    assert configuration_fingerprint(effective) != configuration_fingerprint(base_config)


@pytest.mark.asyncio
async def test_effective_tenant_config_management_does_not_block_on_stale_active_llm(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_llm_provider="ollama",
        rag_ollama_model="base-chat",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    now = datetime.now(UTC)
    conn = _RuntimeAndProfileConfigConn(
        [
            {
                "id": "00000000-0000-0000-0000-000000000401",
                "tenant_id": "tenant-a",
                "provider_kind": "llm",
                "provider_type": "ollama",
                "provider_name": "ollama",
                "base_url": "http://127.0.0.1:11435",
                "model": "stale-chat",
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now - timedelta(minutes=16),
                "readiness_payload": {
                    "ready": True,
                    "details": {"contract_probe": {"ready": True}},
                },
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
        ]
    )

    effective = await main._effective_tenant_config(_RuntimeAndProfileConfigPool(conn), "tenant-a")

    assert effective.rag_llm_provider == "ollama"
    assert effective.rag_ollama_model == "base-chat"


@pytest.mark.asyncio
async def test_effective_tenant_config_runtime_infers_enabled_provider_kinds(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_semantic_enabled=True,
        rag_rerank_enabled=False,
        rag_embed_provider="jina",
        rag_embed_model="base-embed",
        rag_rerank_provider="local_vrag",
        rag_rerank_model="base-rerank",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    now = datetime.now(UTC)
    conn = _RuntimeAndProfileConfigConn(
        [
            {
                "id": "00000000-0000-0000-0000-000000000501",
                "tenant_id": "tenant-a",
                "provider_kind": "embedding",
                "provider_type": "ollama",
                "provider_name": "ollama",
                "base_url": "http://127.0.0.1:11435",
                "model": "fresh-embed",
                "dimensions": 768,
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
            {
                "id": "00000000-0000-0000-0000-000000000502",
                "tenant_id": "tenant-a",
                "provider_kind": "reranker",
                "provider_type": "local_vrag",
                "provider_name": "local_vrag",
                "base_url": "https://127.0.0.1:9444",
                "model": "stale-rerank",
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now - timedelta(minutes=16),
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
        ]
    )

    effective = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(conn), "tenant-a", provider_kinds=None
    )

    assert effective.rag_embed_provider == "ollama"
    assert effective.rag_embed_model == "fresh-embed"
    assert effective.rag_rerank_enabled is False
    assert effective.rag_rerank_model == "base-rerank"


def test_config_value_uses_effective_config_without_implicit_global_override() -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(_env_file=None, rag_llm_provider="tenant-local")
    cast(dict[str, Any], main._runtime_config_overrides).clear()
    cast(dict[str, Any], main._runtime_config_overrides).update(
        {"rag_llm_provider": "other-tenant"}
    )

    assert main._config_value(config, "rag_llm_provider", "fallback") == "tenant-local"
    assert (
        main._config_value(config, "rag_llm_provider", "fallback", {"rag_llm_provider": "explicit"})
        == "explicit"
    )


class _ProviderRuntimeRequest:
    def __init__(self, method: str, path: str) -> None:
        self.method = method
        self.url = type("Url", (), {"path": path})()


def test_agent_runtime_request_detection_is_limited_to_run_and_resume_paths() -> None:
    main = _load_dashboard_main()

    assert main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("POST", "/v1/agents/workforce"))
    )
    assert main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("POST", "/v1/agents/dual-platform/runs"))
    )
    assert not main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("GET", "/v1/agents/dual-platform/platforms"))
    )
    assert main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("POST", "/v1/agents/adversarial/job-1/resume"))
    )
    assert main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("POST", "/v1/agents/loop/job-1/resume"))
    )
    assert not main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("GET", "/v1/agents/workforce/job-1"))
    )
    assert not main._request_executes_agent_runtime(
        cast(Any, _ProviderRuntimeRequest("POST", "/v1/agents/loop/job-1/stop"))
    )


@pytest.mark.asyncio
async def test_effective_tenant_config_agent_runtime_hydrates_llm_for_binding(
    monkeypatch: Any,
) -> None:
    from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint

    main = _load_dashboard_main()
    base_config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_semantic_enabled=True,
        rag_rerank_enabled=False,
        rag_embed_provider="jina",
        rag_embed_model="base-embed",
        rag_llm_provider="ollama",
        rag_ollama_model="base-chat",
    )
    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    now = datetime.now(UTC)
    conn = _RuntimeAndProfileConfigConn(
        [
            {
                "id": "00000000-0000-0000-0000-000000000601",
                "tenant_id": "tenant-a",
                "provider_kind": "embedding",
                "provider_type": "ollama",
                "provider_name": "ollama",
                "base_url": "http://127.0.0.1:11435",
                "model": "agent-embed",
                "dimensions": 768,
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
            {
                "id": "00000000-0000-0000-0000-000000000602",
                "tenant_id": "tenant-a",
                "provider_kind": "llm",
                "provider_type": "openai_compatible",
                "provider_name": "openai_compatible",
                "base_url": "http://127.0.0.1:9999/v1",
                "model": "agent-chat",
                "config": {},
                "has_api_key": False,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "readiness_payload": {
                    "ready": True,
                    "details": {"contract_probe": {"ready": True}},
                },
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
        ]
    )

    effective = await main._effective_tenant_config(
        _RuntimeAndProfileConfigPool(conn),
        "tenant-a",
        provider_kinds=main._agent_runtime_provider_profile_kinds(base_config),
    )

    assert effective.rag_embed_provider == "ollama"
    assert effective.rag_embed_model == "agent-embed"
    assert effective.rag_llm_provider == "openai"
    assert effective.openai_model == "agent-chat"
    assert effective.openai_base_url == "http://127.0.0.1:9999/v1"
    assert configuration_fingerprint(effective) != configuration_fingerprint(base_config)


def _configure_legacy_config_api_app(monkeypatch: Any, main_module: Any) -> _FakeRuntimeConfigPool:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_ollama_model="base-model",
        rag_ollama_timeout=2.5,
        rag_workforce_visual_enabled=False,
        rag_workforce_ollama_visual_model="",
    )
    pool = _FakeRuntimeConfigPool()
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module.app.state.allow_header_auth_fallback = True
    main_module.app.dependency_overrides[main_module.get_optional_db_pool] = lambda: pool
    return pool


def _configure_legacy_config_api_app_without_pool(monkeypatch: Any, main_module: Any) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        default_tenant_id="default",
        rag_ollama_model="base-model",
        rag_ollama_timeout=2.5,
        rag_workforce_visual_enabled=False,
        rag_workforce_ollama_visual_model="",
    )
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}}
    )
    main_module.app.state.allow_header_auth_fallback = True
    main_module.app.dependency_overrides[main_module.get_optional_db_pool] = lambda: None


def test_legacy_config_api_exposes_safe_metadata_without_host_secrets(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)

    try:
        response = client.get("/api/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.text
    config = response.json()["config"]
    assert "rag_ollama_model" in config
    assert "rag_ollama_timeout" in config
    assert "rag_workforce_visual_enabled" in config
    assert "rag_workforce_ollama_visual_base_url" in config
    assert "rag_loop_enabled" in config
    assert "rag_web_search_enabled" in config
    assert "rag_changedetection_profiles_secret" not in config
    assert "rag_runtime_provider_timeout_ms" in config
    for key, field_type in {
        "rag_answer_streaming_enabled": "boolean",
        "rag_ollama_embed_model": "string",
        "rag_embed_model_revision": "string",
        "rag_runtime_max_latency_ms": "integer",
    }.items():
        assert config[key]["type"] == field_type
        assert config[key]["mutable"] is (key in main._TENANT_OWNER_CONFIG_KEYS)
        assert config[key]["default"] == RAGConfig.model_fields[key].default
    assert config["database_url"]["value"] == "<redacted>"
    assert config["database_url"]["mutable"] is False
    assert "auth_database_url" not in config
    assert "rag_config_toml_path" not in config
    assert config["jina_api_key"]["value"] in {None, "<redacted>"}
    assert config["jina_api_key"]["mutable"] is False
    assert config["jina_api_key"]["secret"] is True


def test_legacy_config_api_treats_ner_max_output_tokens_as_safe_owner_config(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    owner_headers = {**TENANT_HEADERS, "X-Subject-Roles": "owner"}

    try:
        metadata_response = client.get("/api/config", headers=owner_headers)
        update_response = client.post(
            "/api/config",
            headers=owner_headers,
            json={
                "updates": {"rag_ner_max_output_tokens": 4096, "jina_api_key": "must-not-persist"}
            },
        )
    finally:
        _clear_app(main)

    assert main._is_secret_config_key("rag_ner_max_output_tokens") is False
    assert main._is_secret_config_key("jina_api_key") is True
    assert main._is_secret_config_key("database_url") is True
    assert metadata_response.status_code == 200, metadata_response.text
    config = metadata_response.json()["config"]
    assert config["rag_ner_max_output_tokens"]["value"] == 2048
    assert config["rag_ner_max_output_tokens"]["default"] == 2048
    assert config["rag_ner_max_output_tokens"]["type"] == "integer"
    assert config["rag_ner_max_output_tokens"]["mutable"] is True
    assert "secret" not in config["rag_ner_max_output_tokens"]
    assert config["jina_api_key"]["secret"] is True
    assert config["jina_api_key"]["mutable"] is False

    assert update_response.status_code == 200, update_response.text
    payload = update_response.json()
    assert payload["updated_keys"] == ["rag_ner_max_output_tokens"]
    assert payload["rejected_keys"] == ["jina_api_key"]
    assert "jina_api_key" in payload["errors"]
    assert pool.conn.overrides[("tenant-a", "rag_ner_max_output_tokens")]["value_json"] == "4096"
    assert ("tenant-a", "jina_api_key") not in pool.conn.overrides


def _metadata_option_values(item: dict[str, Any]) -> list[str]:
    return [str(option["value"]) for option in item.get("options", [])]


def test_legacy_config_api_exposes_ocr_mode_and_backend_metadata(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)

    try:
        response = client.get("/api/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.text
    config = response.json()["config"]
    assert config["rag_ocr_mode"]["category"] == "OCR"
    assert config["rag_ocr_mode"]["type"] == "select"
    assert config["rag_ocr_mode"]["mutable"] is True
    assert _metadata_option_values(config["rag_ocr_mode"]) == [
        "auto",
        "qwen",
        "deepseek",
        "off",
    ]
    assert config["rag_ocr_backend"]["category"] == "OCR"
    assert config["rag_ocr_backend"]["type"] == "select"
    assert config["rag_ocr_backend"]["mutable"] is True
    assert _metadata_option_values(config["rag_ocr_backend"]) == [
        "local_vrag",
        "lighton",
        "nemotron",
        "glm",
        "auto",
    ]
    assert config["rag_ocr_provider"]["category"] == "Provider Selection"


def test_legacy_config_api_persists_ocr_mode_and_backend_by_tenant(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    tenant_a_admin = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    tenant_b_admin = {
        "X-Tenant-ID": "tenant-b",
        "X-Subject-ID": "alice",
        "X-Subject-Tenants": "tenant-b",
        "X-Subject-Roles": "admin",
    }

    try:
        update = client.post(
            "/api/config",
            headers=tenant_a_admin,
            json={"updates": {"rag_ocr_mode": "deepseek", "rag_ocr_backend": "lighton"}},
        )
        tenant_a = client.get("/api/config", headers=tenant_a_admin)
        tenant_b = client.get("/api/config", headers=tenant_b_admin)
    finally:
        _clear_app(main)

    assert update.status_code == 200, update.text
    assert update.json()["updated_keys"] == ["rag_ocr_mode", "rag_ocr_backend"]
    assert tenant_a.json()["config"]["rag_ocr_mode"]["value"] == "deepseek"
    assert tenant_a.json()["config"]["rag_ocr_backend"]["value"] == "lighton"
    assert tenant_b.json()["config"]["rag_ocr_mode"]["value"] == "auto"
    assert tenant_b.json()["config"]["rag_ocr_backend"]["value"] == "local_vrag"
    assert pool.conn.overrides[("tenant-a", "rag_ocr_mode")]["value_json"] == '"deepseek"'
    assert pool.conn.overrides[("tenant-a", "rag_ocr_backend")]["value_json"] == '"lighton"'


def test_legacy_config_api_rejects_invalid_ocr_backend_without_persisting(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        response = client.post(
            "/api/config",
            headers=admin_headers,
            json={"updates": {"rag_ocr_backend": "unsupported-ocr"}},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["reason"] == "invalid_config_updates"
    assert "rag_ocr_backend" in detail["errors"]
    assert pool.conn.overrides == {}


@pytest.mark.asyncio
async def test_effective_tenant_config_preserves_persisted_ocr_fields_set() -> None:
    main = _load_dashboard_main()
    conn = _RuntimeAndProfileConfigConn([])
    conn.overrides[("tenant-a", "rag_ocr_mode")] = {
        "tenant_id": "tenant-a",
        "config_key": "rag_ocr_mode",
        "value_json": '"qwen"',
        "metadata": {},
        "set_by": "admin",
        "updated_at": datetime.now(UTC),
        "expires_at": None,
    }
    conn.overrides[("tenant-a", "rag_ocr_backend")] = {
        "tenant_id": "tenant-a",
        "config_key": "rag_ocr_backend",
        "value_json": '"nemotron"',
        "metadata": {},
        "set_by": "admin",
        "updated_at": datetime.now(UTC),
        "expires_at": None,
    }

    try:
        effective = await main._effective_tenant_config(
            _RuntimeAndProfileConfigPool(conn),
            "tenant-a",
            provider_kinds=(),
        )
    finally:
        _clear_app(main)

    assert effective.rag_ocr_mode == "qwen"
    assert effective.rag_ocr_backend == "nemotron"
    assert "rag_ocr_mode" in effective.model_fields_set
    assert "rag_ocr_backend" in effective.model_fields_set


def test_legacy_config_api_rejects_invalid_without_persisting(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        response = client.post(
            "/api/config",
            headers=admin_headers,
            json={"updates": {"rag_ollama_timeout": -1, "unknown_config_key": True}},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["reason"] == "invalid_config_updates"
    assert "rag_ollama_timeout" in detail["errors"]
    assert "unknown_config_key" in detail["errors"]
    assert pool.conn.overrides == {}


def test_legacy_config_api_rejects_changedetection_profiles_secret_override(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        response = client.post(
            "/api/config",
            headers=admin_headers,
            json={
                "updates": {
                    "rag_changedetection_profiles_secret": {
                        "local": {"api_key": "must-not-persist"}
                    }
                }
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["updated_keys"] == []
    assert "rag_changedetection_profiles_secret" in payload["rejected_keys"]
    assert "rag_changedetection_profiles_secret" in payload["errors"]
    assert pool.conn.overrides == {}


def test_legacy_config_api_persists_by_tenant_and_resets_with_audit(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    tenant_a_admin = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    tenant_b_headers = {
        "X-Tenant-ID": "tenant-b",
        "X-Subject-ID": "alice",
        "X-Subject-Tenants": "tenant-b",
        "X-Subject-Roles": "admin",
    }

    try:
        update = client.post(
            "/api/config",
            headers=tenant_a_admin,
            json={
                "updates": {
                    "rag_ollama_model": "moondream:1.8b",
                    "rag_workforce_visual_enabled": True,
                }
            },
        )
        tenant_a = client.get("/api/config", headers=tenant_a_admin)
        tenant_b = client.get("/api/config", headers=tenant_b_headers)
        reset = client.post(
            "/api/config/reset",
            headers=tenant_a_admin,
            json={"keys": ["rag_ollama_model"]},
        )
        tenant_a_after_reset = client.get("/api/config", headers=tenant_a_admin)
    finally:
        _clear_app(main)

    assert update.status_code == 200, update.text
    assert update.json()["updated_keys"] == ["rag_ollama_model", "rag_workforce_visual_enabled"]
    assert update.json()["persistence"]["persisted"] is True
    assert tenant_a.json()["config"]["rag_ollama_model"]["value"] == "moondream:1.8b"
    assert tenant_a.json()["config"]["rag_workforce_visual_enabled"]["value"] is True
    tenant_a_audit = tenant_a.json()["audit_history"]
    assert {record["action"] for record in tenant_a_audit} == {"runtime_config_update"}
    assert {record["tenant_id"] for record in tenant_a_audit} == {"tenant-a"}
    assert tenant_b.json()["config"]["rag_ollama_model"]["value"] == "base-model"
    assert tenant_b.json()["audit_history"] == []
    assert reset.status_code == 200, reset.text
    assert reset.json()["reset_keys"] == ["rag_ollama_model"]
    tenant_a_after_payload = tenant_a_after_reset.json()
    assert tenant_a_after_payload["config"]["rag_ollama_model"]["value"] == "base-model"
    audit_actions = [record["action"] for record in tenant_a_after_payload["audit_history"]]
    assert audit_actions.count("runtime_config_update") == 2
    assert "runtime_config_reset" in audit_actions
    reset_records = [
        record
        for record in tenant_a_after_payload["audit_history"]
        if record["action"] == "runtime_config_reset"
    ]
    assert reset_records[0]["config_key"] == "rag_ollama_model"
    assert {record["tenant_id"] for record in tenant_a_after_payload["audit_history"]} == {
        "tenant-a"
    }
    assert pool.conn.overrides[("tenant-a", "rag_workforce_visual_enabled")]["value_json"] == "true"


def test_legacy_config_reset_rejects_unknown_payload_without_mutation(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        update = client.post(
            "/api/config",
            headers=admin_headers,
            json={"updates": {"rag_ollama_model": "keep-this-model"}},
        )
        reset = client.post(
            "/api/config/reset",
            headers=admin_headers,
            json={"config_keys": ["rag_ollama_model"]},
        )
        after = client.get("/api/config", headers=admin_headers)
    finally:
        _clear_app(main)

    assert update.status_code == 200, update.text
    assert reset.status_code == 422, reset.text
    assert reset.json()["detail"][0]["type"] == "extra_forbidden"
    assert after.json()["config"]["rag_ollama_model"]["value"] == "keep-this-model"
    assert all(event["action"] != "runtime_config_reset" for event in after.json()["audit_history"])
    assert ("tenant-a", "rag_ollama_model") in pool.conn.overrides


def test_legacy_config_api_fails_closed_when_update_has_no_durable_pool(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_legacy_config_api_app_without_pool(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        response = client.post(
            "/api/config",
            headers=admin_headers,
            json={"updates": {"rag_ollama_model": "must-not-pretend-persisted"}},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"] == {"reason": "config_persistence_unavailable"}


def test_legacy_config_api_fails_closed_when_reset_has_no_durable_pool(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_legacy_config_api_app_without_pool(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        response = client.post(
            "/api/config/reset",
            headers=admin_headers,
            json={"keys": ["rag_ollama_model"]},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"] == {"reason": "config_persistence_unavailable"}


def test_legacy_config_api_requires_owner_or_admin_for_mutation(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    member_headers = {**TENANT_HEADERS, "X-Subject-Roles": "member"}

    try:
        response = client.post(
            "/api/config",
            headers=member_headers,
            json={"updates": {"rag_ocr_mode": "off"}},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"] == {"reason": "admin_or_owner_role_required"}
    assert pool.conn.overrides == {}


def test_legacy_config_reload_requires_admin_and_does_not_mutate_overrides(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}

    try:
        denied = client.post("/api/config/reload", headers=TENANT_HEADERS)
        allowed = client.post("/api/config/reload", headers=admin_headers)
    finally:
        _clear_app(main)

    assert denied.status_code == 403
    assert denied.json()["detail"] == {"reason": "admin_role_required"}
    assert allowed.status_code == 200, allowed.text
    assert allowed.json() == {"status": "reloaded", "env_mutated": False}
    assert pool.conn.overrides == {}


def test_legacy_config_api_masks_secrets_and_does_not_mutate_env_file(
    monkeypatch: Any, tmp_path: Path
) -> None:
    main = _load_dashboard_main()
    env_file = tmp_path / ".env"
    original_env = "JINA_API_KEY=existing-secret\n"
    _ = env_file.write_text(original_env, encoding="utf-8")
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        jina_api_key=RAW_SECRET,
        rag_embed_provider="local_vrag",
    )
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)

    persisted: dict[str, Any] = {}

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> dict[str, Any]:
        _ = (pool, tenant_id, actor, expires_at)
        persisted.update(overrides)
        return {"mode": "postgres_runtime_overrides", "persisted": bool(overrides)}

    async def fake_get_runtime_config_audit_history(
        *args: object, **kwargs: object
    ) -> list[object]:
        _ = (args, kwargs)
        return []

    monkeypatch.setattr(
        main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides
    )

    async def fake_load_runtime_config_overrides(*args: object, **kwargs: object) -> dict[str, Any]:
        _ = (args, kwargs)
        return dict(persisted)

    monkeypatch.setattr(
        main, "_get_runtime_config_audit_history", fake_get_runtime_config_audit_history
    )
    monkeypatch.setattr(main, "_load_runtime_config_overrides", fake_load_runtime_config_overrides)
    monkeypatch.setattr(main, "_runtime_config_overrides", {})

    client = TestClient(main.app)
    admin_headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    get_response = client.get("/api/config", headers=admin_headers)
    post_response = client.post(
        "/api/config",
        headers=admin_headers,
        json={"updates": {"jina_api_key": RAW_SECRET, "rag_embed_provider": "jina"}},
    )
    provider_config_response = client.get("/v1/providers/config", headers=admin_headers)

    assert get_response.status_code == 200
    assert post_response.status_code == 200, post_response.text
    assert provider_config_response.status_code == 200
    assert RAW_SECRET not in str(get_response.json())
    assert RAW_SECRET not in str(post_response.json())
    assert RAW_SECRET not in str(provider_config_response.json())
    assert env_file.read_text(encoding="utf-8") == original_env
    post_payload = post_response.json()
    provider_config_payload = provider_config_response.json()
    assert post_payload["persistence"] == {
        "mode": "postgres_runtime_overrides",
        "persisted": True,
        "env_mutated": False,
        "message": "Runtime overrides applied in memory; .env was not modified",
    }
    assert post_payload["updated_keys"] == ["rag_embed_provider"]
    assert post_payload["rejected_keys"] == ["jina_api_key"]
    assert "Secret-like runtime overrides are rejected" in post_payload["errors"]["jina_api_key"]
    assert cast(Any, main)._runtime_config_overrides == {}
    assert persisted == {"rag_embed_provider": "jina"}
    embedding = provider_config_payload["providers"]["embedding"]
    selected = [item for item in embedding["options"] if item["selected"]][0]
    assert embedding["selected"] == "jina"
    assert selected["provider_name"] == "jina"
    assert selected["configuration"]["provider"] == "jina"
    assert selected["configuration"]["api_key"] == "<redacted>"
    assert "jina" not in selected["configuration"]["api_key"]
    assert "..." not in selected["configuration"]["api_key"]
    _clear_app(main)


def test_provider_readiness_ollama_embedding_uses_local_inference_contract(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        rag_embed_provider="ollama",
        rag_ollama_base_url="http://127.0.0.1:11435",
        rag_ollama_embed_model="mxbai-embed-large",
        rag_embed_dim_store=3,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"embedding": [0.1, 0.2, 0.3]}

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "ollama",
                "expected_dimensions": 3,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    readiness = response.json()["readiness"]
    assert readiness["ready"] is True
    assert readiness["observed_dimensions"] == 3
    assert readiness["condition_status"]["DimensionsCompatible"] is True
    call = _MockAsyncClient.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "http://127.0.0.1:11435/api/embeddings"
    assert call["kwargs"]["json"] == {
        "model": "mxbai-embed-large",
        "prompt": "triple hybrid rag readiness probe",
    }
    assert call["kwargs"].get("headers") is None


def test_provider_readiness_openai_compatible_embedding_uses_embed_key_and_string_input(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        rag_embed_provider="openai_compatible",
        rag_embed_api_base="https://api.openai.com/v1",
        rag_embed_api_key="configured-embed-key",
        openai_api_key="wrong-llm-key",
        rag_embed_model="text-embedding-3-small",
        rag_embed_dim_store=3,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}

    try:
        config_response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
        readiness_response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "openai_compatible",
                "endpoint_url": "https://api.openai.com/v1",
                "api_key": RAW_SECRET,
                "expected_dimensions": 3,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert config_response.status_code == 200
    selected = [
        option
        for option in config_response.json()["providers"]["embedding"]["options"]
        if option["selected"]
    ][0]
    assert selected["provider_name"] == "openai_compatible"
    assert selected["configuration"]["api_key"] == "<redacted>"
    assert "wrong-llm-key" not in str(config_response.json())
    assert readiness_response.status_code == 200, readiness_response.json()
    readiness = readiness_response.json()["readiness"]
    assert readiness["ready"] is True
    call = _MockAsyncClient.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://api.openai.com/v1/embeddings"
    assert call["kwargs"]["headers"] == {"Authorization": f"Bearer {RAW_SECRET}"}
    assert call["kwargs"]["json"]["input"] == "triple hybrid rag readiness probe"


def test_provider_readiness_openai_compatible_without_key_skips_network(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        rag_embed_provider="openai_compatible",
        rag_embed_api_base="https://api.openai.com/v1",
        rag_embed_api_key="",
        rag_embed_model="text-embedding-3-small",
        rag_embed_dim_store=3,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "openai_compatible",
                "endpoint_url": "https://api.openai.com/v1",
                "expected_dimensions": 3,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is False
    assert readiness["condition_status"]["Configured"] is False
    assert readiness["condition_status"]["Authenticated"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_provider_readiness_dimension_mismatch_uses_observed_vector_not_static_guess(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"embedding": [0.1, 0.2]}]}

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "https://api.jina.ai/v1",
                "api_key": RAW_SECRET,
                "expected_dimensions": 3,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    readiness = response.json()["readiness"]
    assert readiness["ready"] is False
    assert readiness["connection_attempted"] is True
    assert readiness["observed_dimensions"] == 2
    assert readiness["condition_status"]["Reachable"] is True
    assert readiness["condition_status"]["DimensionsCompatible"] is False
    assert readiness["conditions"][6]["reason"] == "dimension_mismatch"


@pytest.mark.integration
def test_live_ollama_provider_readiness_endpoint_opt_in(monkeypatch: Any) -> None:
    if os.environ.get("THR_RUN_LIVE_PROVIDER_READINESS") != "1":
        pytest.skip("set THR_RUN_LIVE_PROVIDER_READINESS=1 for local Ollama readiness endpoint")
    main = _load_dashboard_main()
    endpoint = os.environ.get("THR_OLLAMA_BASE_URL", "http://127.0.0.1:11435")
    embed_model = os.environ.get("THR_OLLAMA_EMBED_MODEL", "mxbai-embed-large:latest")
    llm_model = os.environ.get("THR_OLLAMA_LLM_MODEL", "qwen2.5:1.5b")
    config = RAGConfig(
        default_tenant_id="default",
        rag_embed_provider="ollama",
        rag_llm_provider="ollama",
        rag_ollama_base_url=endpoint,
        rag_ollama_embed_model=embed_model,
        rag_ollama_model=llm_model,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True
    _install_readiness_pool(main)

    try:
        client = TestClient(main.app)
        embedding = client.post(
            "/v1/providers/readiness",
            json={"provider_kind": "embedding", "provider_name": "ollama"},
            headers=TENANT_HEADERS,
        )
        llm = client.post(
            "/v1/providers/readiness",
            json={"provider_kind": "llm", "provider_name": "ollama"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert embedding.status_code == 200, embedding.json()
    assert llm.status_code == 200, llm.json()
    assert embedding.json()["readiness"]["ready"] is True
    assert embedding.json()["readiness"].get("observed_dimensions", 0) > 0
    assert llm.json()["readiness"]["ready"] is True


def test_provider_readiness_denies_sensitive_external_provider(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "collection": "restricted",
                "endpoint_url": "https://api.jina.ai/v1",
                "api_key": RAW_SECRET,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    rendered = str(body)
    assert RAW_SECRET not in rendered
    readiness = body["readiness"]
    assert readiness["ready"] is False
    assert readiness["connection_attempted"] is False
    assert readiness["condition_status"]["PolicyAllowed"] is False
    assert readiness["policy"]["decision"] == "deny"
    assert readiness["policy"]["reason"] == "sensitive_external_provider_blocked"
    assert pool.conn.rows


def test_provider_readiness_success_attempts_safe_live_probe(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"embedding": [0.1] * 1024}]}

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "api_key": RAW_SECRET,
                "endpoint_url": "https://api.jina.ai/v1",
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert RAW_SECRET not in str(body)
    readiness = body["readiness"]
    assert readiness["ready"] is True
    assert readiness["status"] == "ready"
    assert readiness["connection_attempted"] is True
    assert readiness["checked_without_lifecycle"] is True
    assert readiness["condition_status"]["Reachable"] is True
    assert readiness["condition_status"]["Authenticated"] is True
    assert _MockAsyncClient.calls[0]["method"] == "POST"
    assert _MockAsyncClient.calls[0]["url"] == "https://api.jina.ai/v1/embeddings"
    assert (
        _MockAsyncClient.calls[0]["kwargs"]["json"]["input"] == "triple hybrid rag readiness probe"
    )


def test_provider_readiness_anthropic_uses_native_messages_auth(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"content": [{"type": "text", "text": "ok"}]}

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "llm",
                "provider_name": "anthropic",
                "api_key": RAW_SECRET,
                "endpoint_url": "https://api.anthropic.com/v1",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.json()["readiness"]["ready"] is True
    assert len(_MockAsyncClient.calls) == 1
    call = _MockAsyncClient.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["kwargs"]["headers"] == {
        "x-api-key": RAW_SECRET,
        "anthropic-version": "2023-06-01",
    }
    assert call["kwargs"]["json"]["max_tokens"] == 4
    assert RAW_SECRET not in str(response.json())
    assert RAW_SECRET not in str(pool.conn.rows)


def test_provider_readiness_rejects_unsafe_endpoint_before_connection(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "http://169.254.169.254/latest/meta-data",
                "api_key": RAW_SECRET,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    readiness = body["readiness"]
    assert readiness["ready"] is False
    assert readiness["condition_status"]["EndpointSafe"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []
    assert RAW_SECRET not in str(body)
    assert pool.conn.rows


def test_provider_readiness_rejects_unapproved_external_probe_host(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "https://attacker.example/v1",
                "api_key": RAW_SECRET,
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["ready"] is False
    assert readiness["condition_status"]["EndpointSafe"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_provider_readiness_missing_key_skips_network(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        default_tenant_id="default",
        rag_embed_provider="jina",
        jina_api_key="",
        jina_api_base="https://api.jina.ai/v1",
        rag_embed_dim_store=1024,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        main.app.state.allow_header_auth_fallback = True
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "https://api.jina.ai/v1",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["condition_status"]["Configured"] is False
    assert readiness["condition_status"]["Authenticated"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_provider_readiness_invalid_expected_dimension_skips_network(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "https://api.jina.ai/v1",
                "api_key": RAW_SECRET,
                "expected_dimensions": 0,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["condition_status"]["DimensionsCompatible"] is False
    assert readiness["ready"] is False
    assert readiness["connection_attempted"] is False
    assert _MockAsyncClient.calls == []


def test_provider_readiness_invalid_key_reports_auth_condition(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    _MockAsyncClient.status_code = 401
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "https://api.jina.ai/v1",
                "api_key": RAW_SECRET,
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert RAW_SECRET not in str(body)
    readiness = body["readiness"]
    assert readiness["connection_attempted"] is True
    assert readiness["condition_status"]["Authenticated"] is False
    assert readiness["conditions"][4]["reason"] == "invalid_credentials"


def test_provider_readiness_timeout_reports_reachable_condition(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    pool = _install_readiness_pool(main)
    _mock_public_dns(monkeypatch, main)
    _MockAsyncClient.exception = main.httpx.TimeoutException("timed out")
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

    try:
        response = TestClient(main.app).post(
            "/v1/providers/readiness",
            json={
                "provider_kind": "embedding",
                "provider_name": "jina",
                "endpoint_url": "https://api.jina.ai/v1",
                "api_key": RAW_SECRET,
                "expected_dimensions": 1024,
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    readiness = response.json()["readiness"]
    assert readiness["condition_status"]["Reachable"] is False
    assert readiness["conditions"][3]["reason"] == "timeout"
    assert readiness["connection_attempted"] is True
    assert pool.conn.rows[0]["ready"] is False


def test_provider_readiness_rate_limit_and_server_errors_are_not_ready(monkeypatch: Any) -> None:
    for status_code, reason in [(429, "rate_limited"), (503, "provider_error")]:
        main = _load_dashboard_main()
        _configure_app(monkeypatch, main)
        _install_readiness_pool(main)
        _mock_public_dns(monkeypatch, main)
        _MockAsyncClient.status_code = status_code
        monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)

        try:
            response = TestClient(main.app).post(
                "/v1/providers/readiness",
                json={
                    "provider_kind": "embedding",
                    "provider_name": "jina",
                    "endpoint_url": "https://api.jina.ai/v1",
                    "api_key": RAW_SECRET,
                    "expected_dimensions": 1024,
                },
                headers=TENANT_HEADERS,
            )
        finally:
            _clear_app(main)

        assert response.status_code == 200
        readiness = response.json()["readiness"]
        assert readiness["ready"] is False
        assert readiness["connection_attempted"] is True
        assert readiness["condition_status"]["Reachable"] is True
        assert readiness["conditions"][5]["reason"] == reason


def test_provider_config_surfaces_zep_memory_store_with_authenticated_subject(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    raw_secret = "zep-secret-provider-token"
    config = RAGConfig(
        rag_memory_store_provider="zep",
        rag_zep_enabled=True,
        rag_zep_api_url="https://zep.example.test",
        rag_zep_api_key=raw_secret,
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main.app.state.allow_header_auth_fallback = True

    try:
        response = TestClient(main.app).get("/v1/providers/config", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    payload = response.json()
    rendered = str(payload)
    memory_store = payload["providers"]["memory_store"]
    selected = [option for option in memory_store["options"] if option["selected"]][0]
    assert memory_store["selected"] == "zep"
    assert selected["provider_name"] == "zep"
    assert selected["capabilities"]["requires_configuration"] is True
    assert selected["capabilities"]["requires_network"] is True
    assert selected["configuration"]["api_key"] == "<redacted>"
    assert selected["configuration"]["endpoint_url"] == "https://zep.example.test"
    assert selected["configuration"]["subject_scoped"] is True
    assert selected["configuration"]["subject_id"] == "alice"
    assert raw_secret not in rendered
    assert selected["readiness"]["connection_attempted"] is False
    assert selected["readiness"]["condition_status"]["Configured"] is True
    assert selected["readiness"]["condition_status"]["Reachable"] is False


class _FakeProfileConn:
    def __init__(self, *, fail_fetch: bool = False) -> None:
        now = datetime.now(UTC)
        self.fail_fetch = fail_fetch
        self.executed: list[str] = []
        self.profiles: dict[str, dict[str, Any]] = {
            "00000000-0000-0000-0000-00000000abcd": {
                "id": "00000000-0000-0000-0000-00000000abcd",
                "tenant_id": "tenant-a",
                "provider_type": "ollama",
                "provider_kind": "llm",
                "display_name": "Tenant Ollama",
                "base_url": "http://127.0.0.1:11435",
                "model": "qwen",
                "config": {},
                "secret_ciphertext": None,
                "secret_key_id": None,
                "has_api_key": False,
                "secret_updated_at": None,
                "is_active": True,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "readiness_payload": {
                    "ready": True,
                    "details": {"contract_probe": {"ready": True}},
                },
                "dimensions": None,
                "task_query": None,
                "task_passage": None,
                "top_n": None,
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
            "00000000-0000-0000-0000-00000000abce": {
                "id": "00000000-0000-0000-0000-00000000abce",
                "tenant_id": "tenant-a",
                "provider_type": "ollama",
                "provider_kind": "llm",
                "display_name": "Other Ollama",
                "base_url": "http://127.0.0.1:11435",
                "model": "qwen2",
                "config": {},
                "secret_ciphertext": None,
                "secret_key_id": None,
                "has_api_key": False,
                "secret_updated_at": None,
                "is_active": False,
                "readiness_status": "ready",
                "readiness_checked_at": now,
                "readiness_payload": {
                    "ready": True,
                    "details": {"contract_probe": {"ready": True}},
                },
                "dimensions": None,
                "task_query": None,
                "task_passage": None,
                "top_n": None,
                "created_at": now,
                "updated_at": now,
                "deleted_at": None,
            },
        }

    def transaction(self) -> Any:
        @asynccontextmanager
        async def _transaction() -> AsyncIterator[None]:
            snapshot = {key: dict(value) for key, value in self.profiles.items()}
            executed_snapshot = list(self.executed)
            try:
                yield
            except Exception:
                self.profiles = snapshot
                self.executed = executed_snapshot
                raise

        return _transaction()

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if self.fail_fetch:
            raise RuntimeError("injected provider profiles failure")
        normalized = " ".join(query.lower().split())
        if "from rag_llm_provider_profiles" in normalized:
            kind, tenant_id = str(args[0]), str(args[1])
            return [
                dict(profile)
                for profile in self.profiles.values()
                if profile["tenant_id"] == tenant_id
                and profile["provider_kind"] == kind
                and profile["is_active"] is True
                and profile["deleted_at"] is None
                and profile["readiness_status"] == "ready"
            ]
        return []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if "from rag_llm_provider_profiles" not in normalized:
            return None
        tenant_id = str(args[0])
        profile_id = str(args[1])
        profile = self.profiles.get(profile_id)
        if (
            profile is None
            or profile["tenant_id"] != tenant_id
            or profile["deleted_at"] is not None
        ):
            return None
        if "select provider_kind" in normalized:
            return {"provider_kind": profile["provider_kind"]}
        return dict(profile)

    async def execute(self, query: str, *args: Any) -> str:
        normalized = " ".join(query.lower().split())
        self.executed.append(normalized)
        if "insert into rag_llm_provider_profiles" in normalized:
            profile_id = str(args[0])
            self.profiles[profile_id] = {
                "id": profile_id,
                "tenant_id": str(args[1]),
                "provider_type": args[2],
                "display_name": args[3],
                "base_url": args[4],
                "model": args[5],
                "config": json.loads(args[6]),
                "secret_ciphertext": args[7],
                "secret_key_id": args[8],
                "has_api_key": bool(args[9]),
                "secret_updated_at": args[10],
                "is_active": False,
                "readiness_status": args[12],
                "readiness_checked_at": None,
                "readiness_payload": {},
                "provider_kind": args[13],
                "dimensions": args[14],
                "task_query": args[15],
                "task_passage": args[16],
                "top_n": args[17],
                "created_at": args[11],
                "updated_at": args[11],
                "deleted_at": None,
            }
            return "INSERT 0 1"
        if "set deleted_at" in normalized:
            profile = self.profiles.get(str(args[0]))
            if profile is None or profile["tenant_id"] != str(args[1]):
                return "UPDATE 0"
            profile["deleted_at"] = datetime.now(UTC)
            profile["is_active"] = False
            return "UPDATE 1"
        if "id != $2::uuid" in normalized:
            tenant_id, profile_id, provider_kind = str(args[0]), str(args[1]), str(args[3])
            for item in self.profiles.values():
                if (
                    item["tenant_id"] == tenant_id
                    and item["id"] != profile_id
                    and item["provider_kind"] == provider_kind
                    and item["deleted_at"] is None
                ):
                    item["is_active"] = False
            return "UPDATE 1"
        if "set is_active = true" in normalized:
            profile = self.profiles.get(str(args[1]))
            if profile is None or profile["tenant_id"] != str(args[0]):
                return "UPDATE 0"
            profile["is_active"] = True
            profile["updated_at"] = args[2]
            return "UPDATE 1"
        if "set is_active = false" in normalized:
            profile = self.profiles.get(str(args[1]))
            if profile is None or profile["tenant_id"] != str(args[0]):
                return "UPDATE 0"
            profile["is_active"] = False
            profile["updated_at"] = args[2]
            return "UPDATE 1"
        if "set provider_type" in normalized:
            profile = self.profiles.get(str(args[15]))
            if profile is None or profile["tenant_id"] != str(args[14]):
                return "UPDATE 0"
            profile.update(
                {
                    "provider_type": args[0],
                    "display_name": args[1],
                    "base_url": args[2],
                    "model": args[3],
                    "config": json.loads(args[4]),
                    "secret_ciphertext": args[5],
                    "secret_key_id": args[6],
                    "has_api_key": bool(args[7]),
                    "secret_updated_at": args[8],
                    "is_active": bool(args[9]),
                    "readiness_status": args[10],
                    "readiness_checked_at": args[11],
                    "readiness_payload": json.loads(args[12]) if args[12] else {},
                    "updated_at": args[13],
                    "dimensions": args[16],
                    "task_query": args[17],
                    "task_passage": args[18],
                    "top_n": args[19],
                }
            )
            return "UPDATE 1"
        return "OK"


class _FakeProfilePool:
    def __init__(self, conn: _FakeProfileConn | None = None) -> None:
        self.conn = conn or _FakeProfileConn()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeProfileConn]:
        yield self.conn


def _profile_client(
    monkeypatch: Any, *, conn: _FakeProfileConn | None = None
) -> tuple[Any, TestClient, _FakeProfileConn]:
    main = _load_dashboard_main()
    _configure_app(monkeypatch, main)
    profile_conn = conn or _FakeProfileConn()
    pool = _FakeProfilePool(profile_conn)
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: pool
    return main, TestClient(main.app), profile_conn


def _role_headers(role: str) -> dict[str, str]:
    headers = dict(TENANT_HEADERS)
    headers["X-Subject-Roles"] = role
    return headers


def _request_profile_mutation(
    client: TestClient,
    method: str,
    path: str,
    headers: dict[str, str],
    json_body: dict[str, Any] | None,
) -> Any:
    request = getattr(client, method)
    if json_body is None:
        return request(path, headers=headers)
    return request(path, headers=headers, json=json_body)


@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        (
            "post",
            "/v1/llm-profiles",
            {
                "provider_type": "ollama",
                "display_name": "New",
                "base_url": "http://127.0.0.1:11435",
                "model": "qwen",
            },
        ),
        (
            "patch",
            "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd",
            {"display_name": "Updated"},
        ),
        ("delete", "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd", None),
        ("post", "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd/activate", None),
        ("post", "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd/deactivate", None),
    ],
)
def test_llm_profile_mutations_require_admin_or_owner_role(
    monkeypatch: Any, method: str, path: str, json_body: dict[str, Any] | None
) -> None:
    main, client, conn = _profile_client(monkeypatch)

    try:
        response = _request_profile_mutation(
            client, method, path, _role_headers("member"), json_body
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert response.json()["detail"]["reason"] == "admin_or_owner_role_required"
    assert conn.executed == []


@pytest.mark.parametrize(
    ("role", "method", "path", "json_body", "expected_status"),
    [
        (
            "owner",
            "post",
            "/v1/llm-profiles",
            {
                "provider_type": "ollama",
                "display_name": "New",
                "base_url": "http://127.0.0.1:11435",
                "model": "qwen",
            },
            201,
        ),
        (
            "admin",
            "patch",
            "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd",
            {"display_name": "Updated"},
            200,
        ),
        (
            "owner",
            "post",
            "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd/activate",
            None,
            200,
        ),
        (
            "admin",
            "post",
            "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd/deactivate",
            None,
            200,
        ),
        ("owner", "delete", "/v1/llm-profiles/00000000-0000-0000-0000-00000000abcd", None, 200),
    ],
)
def test_llm_profile_mutations_allow_admin_or_owner_after_server_tenant_resolution(
    monkeypatch: Any,
    role: str,
    method: str,
    path: str,
    json_body: dict[str, Any] | None,
    expected_status: int,
) -> None:
    main, client, conn = _profile_client(monkeypatch)

    try:
        response = _request_profile_mutation(client, method, path, _role_headers(role), json_body)
    finally:
        _clear_app(main)

    assert response.status_code == expected_status, response.json() if response.content else None
    assert conn.executed


@pytest.mark.parametrize("inference_ready", [False, True])
def test_legacy_llm_readiness_cannot_be_reactivated_or_selected(
    monkeypatch: Any, inference_ready: bool
) -> None:
    main, client, conn = _profile_client(monkeypatch)
    profile_id = "00000000-0000-0000-0000-00000000abcd"
    profile = conn.profiles[profile_id]
    profile["readiness_payload"] = (
        {"ready": True, "details": {"contract_probe": {"ready": True}}}
        if inference_ready
        else {"ready": True}
    )
    try:
        selected = client.get("/v1/provider-profiles/active?kind=llm", headers=TENANT_HEADERS)
        profile["is_active"] = False
        patched = client.patch(
            f"/v1/llm-profiles/{profile_id}",
            headers=TENANT_HEADERS,
            json={"is_active": True},
        )
    finally:
        _clear_app(main)

    assert selected.status_code == 200
    assert [row["id"] for row in selected.json()["profiles"]] == (
        [profile_id] if inference_ready else []
    )
    assert patched.status_code == 200
    assert patched.json()["is_active"] is inference_ready
    assert conn.profiles[profile_id]["is_active"] is inference_ready


def test_active_provider_profiles_db_error_returns_503_without_legacy_fallback(
    monkeypatch: Any,
) -> None:
    main, client, _conn = _profile_client(monkeypatch, conn=_FakeProfileConn(fail_fetch=True))

    try:
        response = client.get("/v1/provider-profiles/active?kind=llm", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "provider_profiles_unavailable"


@pytest.mark.parametrize("tenant_id", ["tenant-a", "tenant-b"])
def test_active_ocr_profiles_are_tenant_scoped_without_legacy_fallback(
    monkeypatch: Any, tenant_id: str
) -> None:
    main, client, conn = _profile_client(monkeypatch)
    template = next(iter(conn.profiles.values()))
    for index, tenant in enumerate(("tenant-a", "tenant-b"), start=1):
        profile_id = f"00000000-0000-0000-0000-{index:012d}"
        conn.profiles[profile_id] = {
            **template,
            "id": profile_id,
            "tenant_id": tenant,
            "provider_kind": "ocr",
            "provider_type": "local_vrag",
            "display_name": f"OCR {tenant}",
            "model": "lightonai/LightOnOCR-2-1B",
        }
    headers = {**TENANT_HEADERS, "X-Tenant-ID": tenant_id, "X-Subject-Tenants": tenant_id}
    try:
        response = client.get("/v1/provider-profiles/active?kind=ocr", headers=headers)
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.json()
    assert response.json() == {
        "profiles": [
            {
                "id": "00000000-0000-0000-0000-000000000001"
                if tenant_id == "tenant-a"
                else "00000000-0000-0000-0000-000000000002",
                "display_name": f"OCR {tenant_id}",
                "provider_kind": "ocr",
                "model": "lightonai/LightOnOCR-2-1B",
                "readiness_status": "ready",
            }
        ],
        "legacy_options": [],
    }


def test_active_ocr_profiles_empty_and_invalid_kind_remain_explicit(monkeypatch: Any) -> None:
    main, client, _conn = _profile_client(monkeypatch)
    try:
        empty = client.get("/v1/provider-profiles/active?kind=ocr", headers=TENANT_HEADERS)
        invalid = client.get("/v1/provider-profiles/active?kind=parser", headers=TENANT_HEADERS)
        legacy = client.get("/v1/provider-profiles/active?kind=llm", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert empty.status_code == 200, empty.json()
    assert empty.json() == {"profiles": [], "legacy_options": []}
    assert invalid.status_code == 400
    assert legacy.status_code == 200
    assert {item["value"] for item in legacy.json()["legacy_options"]} == {"jina", "local"}


@pytest.mark.asyncio
async def test_named_ocr_readiness_rejects_mismatched_config_before_transport(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_ocr_backend="lighton",
        rag_ocr_model="ocr_glm",
        rag_ocr_api_base="http://127.0.0.1:8000",
    )
    requests = _install_local_vrag_ocr_mock_transport(monkeypatch, response_model="ocr_glm")
    result = await main._local_vrag_core_health_check("ocr", config)
    assert result["ready"] is False
    assert result["error"] == "ocr_model_mismatch"
    assert requests == []


def test_named_ocr_config_api_persists_model_endpoint_and_resets_by_tenant(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers_a = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    headers_b = {**headers_a, "X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-b"}
    updates = {
        "rag_ocr_backend": "lighton",
        "rag_ocr_model": "lightonai/LightOnOCR-2-1B",
        "rag_ocr_api_base": "http://127.0.0.1:8000",
    }
    try:
        before = client.get("/api/config", headers=headers_a).json()["config"]
        update = client.post("/api/config", headers=headers_a, json={"updates": updates})
        after = client.get("/api/config", headers=headers_a).json()
        other = client.get("/api/config", headers=headers_b).json()
        reset = client.post("/api/config/reset", headers=headers_a, json={"keys": list(updates)})
        restored = client.get("/api/config", headers=headers_a).json()
    finally:
        _clear_app(main)

    assert update.status_code == 200, update.text
    assert update.json()["persistence"]["persisted"] is True
    assert set(update.json()["updated_keys"]) == set(updates)
    for key, value in updates.items():
        assert after["config"][key]["value"] == value
        assert other["config"][key]["value"] == before[key]["value"]
        assert restored["config"][key]["value"] == before[key]["value"]
    assert reset.status_code == 200, reset.text
    assert {item["action"] for item in restored["audit_history"]} == {
        "runtime_config_update",
        "runtime_config_reset",
    }
    assert other["audit_history"] == []
    assert pool.conn.overrides == {}


@pytest.mark.parametrize("key", ["rag_ocr_model", "rag_ocr_api_base"])
def test_named_ocr_config_api_rejects_non_string_values(monkeypatch: Any, key: str) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    try:
        response = client.post(
            "/api/config",
            headers={**TENANT_HEADERS, "X-Subject-Roles": "admin"},
            json={"updates": {key: {"invalid": "object"}}},
        )
    finally:
        _clear_app(main)
    assert response.status_code == 422, response.text
    assert "valid string" in response.json()["detail"]["errors"][key]
    assert pool.conn.overrides == {}


@pytest.mark.parametrize("timeout", [300, 10.5])
def test_ocr_config_roundtrip_keeps_fractional_timeout_and_legacy_mode(
    monkeypatch: Any, timeout: float
) -> None:
    main = _load_dashboard_main()
    _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    try:
        update = client.post(
            "/api/config",
            headers=headers,
            json={"updates": {"local_vrag_timeout": timeout, "rag_image_ingestion_mode": "ocr"}},
        )
        readback = client.get("/api/config", headers=headers)
    finally:
        _clear_app(main)
    assert update.status_code == 200, update.text
    assert readback.status_code == 200, readback.text
    config = readback.json()["config"]
    assert config["local_vrag_timeout"]["value"] == timeout
    assert config["rag_ocr_mode"]["value"] == "qwen"


def test_analytics_runtime_flags_roundtrip_through_legacy_config_api(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers_a = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    headers_b = {**headers_a, "X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-b"}
    flags = ("rag_brier_calibration_enabled", "rag_evidence_chain_confidence_enabled")

    try:
        before_a = client.get("/api/config", headers=headers_a)
        before_b = client.get("/api/config", headers=headers_b)
        invalid = client.post(
            "/api/config",
            headers=headers_a,
            json={"updates": {"rag_brier_calibration_enabled": "true"}},
        )
        after_invalid = client.get("/api/config", headers=headers_a)
        update = client.post(
            "/api/config",
            headers=headers_a,
            json={"updates": dict.fromkeys(flags, True)},
        )
        after_a = client.get("/api/config", headers=headers_a)
        after_b = client.get("/api/config", headers=headers_b)
        reset = client.post("/api/config/reset", headers=headers_a, json={"keys": list(flags)})
        restored_a = client.get("/api/config", headers=headers_a)
    finally:
        _clear_app(main)

    assert before_a.status_code == 200, before_a.text
    assert before_b.status_code == 200, before_b.text
    before_a_config = before_a.json()["config"]
    before_b_config = before_b.json()["config"]
    for flag in flags:
        assert before_a_config[flag]["value"] is False
        assert before_a_config[flag]["mutable"] is True
        assert before_a_config[flag]["type"] == "boolean"
        assert before_b_config[flag]["value"] is False

    assert invalid.status_code == 422, invalid.text
    assert invalid.json()["detail"]["errors"] == {
        "rag_brier_calibration_enabled": "Value must be boolean"
    }
    assert after_invalid.status_code == 200, after_invalid.text
    assert all(after_invalid.json()["config"][flag]["value"] is False for flag in flags)
    assert after_invalid.json()["audit_history"] == []

    assert update.status_code == 200, update.text
    assert set(update.json()["updated_keys"]) == set(flags)
    assert update.json()["persistence"]["persisted"] is True
    after_a_config = after_a.json()["config"]
    after_b_config = after_b.json()["config"]
    for flag in flags:
        assert after_a_config[flag]["value"] is True
        assert after_b_config[flag]["value"] is False

    assert reset.status_code == 200, reset.text
    assert set(reset.json()["reset_keys"]) == set(flags)
    restored_payload = restored_a.json()
    for flag in flags:
        assert restored_payload["config"][flag]["value"] is False
    tenant_a_audit = restored_payload["audit_history"]
    assert {record["tenant_id"] for record in tenant_a_audit} == {"tenant-a"}
    assert [record["action"] for record in tenant_a_audit].count("runtime_config_update") == 2
    assert [record["action"] for record in tenant_a_audit].count("runtime_config_reset") == 2
    assert {record["config_key"] for record in tenant_a_audit} == set(flags)
    assert pool.conn.overrides == {}


def test_local_rag_runtime_settings_roundtrip_through_legacy_config_api(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers_a = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    headers_b = {**headers_a, "X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-b"}
    updates = {
        "rag_answer_streaming_enabled": True,
        "rag_ollama_embed_model": "tenant-embedding-model",
        "rag_embed_model_revision": "verified-model-digest",
        "rag_runtime_max_latency_ms": 120000,
    }

    try:
        before = client.get("/api/config", headers=headers_a)
        update = client.post("/api/config", headers=headers_a, json={"updates": updates})
        after_a = client.get("/api/config", headers=headers_a)
        after_b = client.get("/api/config", headers=headers_b)
        reset = client.post("/api/config/reset", headers=headers_a, json={"keys": list(updates)})
        restored = client.get("/api/config", headers=headers_a)
    finally:
        _clear_app(main)

    assert update.status_code == 200, update.text
    assert set(update.json()["updated_keys"]) == set(updates)
    assert update.json()["persistence"]["persisted"] is True
    for response in (before, after_a, after_b, restored):
        assert response.status_code == 200, response.text
    for key, value in updates.items():
        original = before.json()["config"][key]["value"]
        assert after_a.json()["config"][key]["value"] == value
        assert after_b.json()["config"][key]["value"] == original
        assert restored.json()["config"][key]["value"] == original
    assert after_b.json()["audit_history"] == []
    assert reset.status_code == 200, reset.text
    assert set(reset.json()["reset_keys"]) == set(updates)
    audit = restored.json()["audit_history"]
    assert {record["tenant_id"] for record in audit} == {"tenant-a"}
    assert {record["config_key"] for record in audit} == set(updates)
    assert [record["action"] for record in audit].count("runtime_config_update") == len(updates)
    assert [record["action"] for record in audit].count("runtime_config_reset") == len(updates)
    assert pool.conn.overrides == {}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rag_answer_streaming_enabled", "true"),
        ("rag_ollama_embed_model", 123),
        ("rag_embed_model_revision", 123),
        ("rag_runtime_max_latency_ms", 0),
        ("rag_runtime_max_latency_ms", True),
        ("rag_runtime_max_latency_ms", "120000"),
        ("rag_runtime_max_latency_ms", 1.5),
        ("rag_runtime_max_latency_ms", None),
    ],
)
def test_local_rag_runtime_settings_reject_invalid_updates_without_mutation(
    monkeypatch: Any, key: str, value: Any
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    try:
        before = client.get("/api/config", headers=headers)
        response = client.post("/api/config", headers=headers, json={"updates": {key: value}})
        after = client.get("/api/config", headers=headers)
    finally:
        _clear_app(main)
    assert response.status_code == 422, response.text
    assert key in response.json()["detail"]["errors"]
    assert response.json()["detail"]["errors"][key] != "Unknown or immutable configuration field"
    assert before.status_code == after.status_code == 200
    assert after.json()["config"] == before.json()["config"]
    assert after.json()["audit_history"] == []
    assert pool.conn.overrides == {}


def _memory_store_provider_values() -> set[str]:
    from triple_hybrid_rag.providers import (  # noqa: PLC0415
        FACTORY_MEMORY_STORE,
        build_default_provider_registry,
    )

    return {
        provider_name
        for provider_name in build_default_provider_registry().allowed_values(FACTORY_MEMORY_STORE)
        if provider_name != "fake"
    }


def test_memory_config_fields_surface_roundtrip_reset_and_tenant_isolation(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers_a = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    headers_b = {**headers_a, "X-Tenant-ID": "tenant-b", "X-Subject-Tenants": "tenant-b"}
    provider_values = _memory_store_provider_values()
    selected_provider = "zep" if "zep" in provider_values else "postgres"
    updates = {
        "rag_temporal_memory_enabled": True,
        "rag_memory_store_provider": selected_provider,
        "rag_memory_compression_enabled": True,
    }

    try:
        before_a = client.get("/api/config", headers=headers_a)
        before_b = client.get("/api/config", headers=headers_b)
        update = client.post("/api/config", headers=headers_a, json={"updates": updates})
        after_a = client.get("/api/config", headers=headers_a)
        after_b = client.get("/api/config", headers=headers_b)
        reset = client.post("/api/config/reset", headers=headers_a, json={"keys": list(updates)})
        restored_a = client.get("/api/config", headers=headers_a)
    finally:
        _clear_app(main)

    assert before_a.status_code == 200, before_a.text
    assert before_b.status_code == 200, before_b.text
    before_a_config = before_a.json()["config"]
    before_b_config = before_b.json()["config"]
    for flag in ("rag_temporal_memory_enabled", "rag_memory_compression_enabled"):
        assert before_a_config[flag]["value"] is False
        assert before_a_config[flag]["type"] == "boolean"
        assert before_a_config[flag]["mutable"] is True
        assert before_a_config[flag]["category"] == "Memory"
        assert before_b_config[flag]["value"] is False

    memory_provider = before_a_config["rag_memory_store_provider"]
    assert memory_provider["value"] == "postgres"
    assert memory_provider["type"] == "select"
    assert memory_provider["mutable"] is True
    assert memory_provider["category"] == "Memory"
    assert {option["value"] for option in memory_provider["options"]} == provider_values
    assert "fake" not in provider_values

    assert update.status_code == 200, update.text
    assert set(update.json()["updated_keys"]) == set(updates)
    assert update.json()["persistence"]["persisted"] is True
    after_a_config = after_a.json()["config"]
    after_b_config = after_b.json()["config"]
    for key, value in updates.items():
        assert after_a_config[key]["value"] == value
        assert after_b_config[key]["value"] == before_b_config[key]["value"]

    assert reset.status_code == 200, reset.text
    assert set(reset.json()["reset_keys"]) == set(updates)
    restored_payload = restored_a.json()
    for key in updates:
        assert restored_payload["config"][key]["value"] == before_a_config[key]["value"]
    audit = restored_payload["audit_history"]
    assert {record["tenant_id"] for record in audit} == {"tenant-a"}
    assert {record["config_key"] for record in audit} == set(updates)
    assert [record["action"] for record in audit].count("runtime_config_update") == len(updates)
    assert [record["action"] for record in audit].count("runtime_config_reset") == len(updates)
    assert after_b.json()["audit_history"] == []
    assert pool.conn.overrides == {}


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("rag_temporal_memory_enabled", "true", "Value must be boolean"),
        ("rag_memory_compression_enabled", "false", "Value must be boolean"),
        (
            "rag_memory_store_provider",
            "definitely-not-a-memory-store",
            "Value must be one of:",
        ),
        ("rag_memory_store_provider", 123, "Value must be a valid option"),
        ("rag_memory_store_provider", None, "Value must not be null"),
    ],
)
def test_memory_config_rejects_invalid_updates_without_mutation(
    monkeypatch: Any, key: str, value: Any, message: str
) -> None:
    main = _load_dashboard_main()
    pool = _configure_legacy_config_api_app(monkeypatch, main)
    client = TestClient(main.app)
    headers = {**TENANT_HEADERS, "X-Subject-Roles": "admin"}
    try:
        before = client.get("/api/config", headers=headers)
        response = client.post("/api/config", headers=headers, json={"updates": {key: value}})
        after = client.get("/api/config", headers=headers)
    finally:
        _clear_app(main)

    assert before.status_code == 200, before.text
    assert response.status_code == 422, response.text
    assert message in response.json()["detail"]["errors"][key]
    assert after.status_code == 200, after.text
    assert after.json()["config"] == before.json()["config"]
    assert after.json()["audit_history"] == []
    assert pool.conn.overrides == {}
