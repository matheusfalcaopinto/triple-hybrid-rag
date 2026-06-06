"""Provider configuration dashboard API tests."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
RAW_SECRET = "jina_super-secret-provider-token"


class _FakeReadinessConn:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def execute(self, query: str, *args: Any) -> None:
        if "rag_provider_readiness_snapshots" not in query:
            return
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
                "payload": args[8],
                "metadata": args[9],
                "created_at": "2026-05-07T00:00:00+00:00",
            }
        )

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
        self.calls.append({"url": url, "kwargs": kwargs, "client_kwargs": self.kwargs})
        if self.exception is not None:
            raise self.exception
        return _MockResponse(self.status_code, self.json_payload)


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


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._db_pool = None
    cast(Any, main_module)._policy_service = None
    cast(Any, main_module)._runtime_config_overrides.clear()
    _MockAsyncClient.status_code = 200
    _MockAsyncClient.exception = None
    _MockAsyncClient.json_payload = None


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


def test_local_vrag_config_uses_shared_loopback_endpoint(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(
        local_vrag_api_base="https://example.invalid",
        rag_embed_provider="local_vrag",
        rag_rerank_provider="local_vrag",
        rag_ocr_provider="local_vrag",
        rag_llm_provider="local_vrag",
        rag_embed_api_base="http://127.0.0.1:8000/v1",
        rag_rerank_api_base="http://127.0.0.1:8000/v1",
    )
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    cast(Any, main)._runtime_config_overrides["openai_base_url"] = "https://127.0.0.1:8087/v1"
    cast(Any, main)._runtime_config_overrides["openai_model"] = "Qwen3.5-4B-Q4_K_M.gguf"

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
        assert selected["provider_name"] == "local_vrag"
        assert selected["configuration"]["endpoint_url"] == "https://127.0.0.1:9443"
        assert selected["readiness"]["condition_status"]["EndpointSafe"] is True
    llm_selected = [option for option in providers["llm"]["options"] if option["selected"]][0]
    assert llm_selected["provider_name"] == "local_vrag"
    assert llm_selected["configuration"]["endpoint_url"] == "https://127.0.0.1:8087/v1"
    assert llm_selected["configuration"]["model"] == "Qwen3.5-4B-Q4_K_M.gguf"
    assert llm_selected["readiness"]["condition_status"]["EndpointSafe"] is True


def test_local_vrag_readiness_allows_loopback_https_and_probes_health(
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
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    cast(Any, main)._runtime_config_overrides["openai_base_url"] = "https://127.0.0.1:8087/v1"
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"id": "embed", "type": "embedding:ready"}]}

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
    assert _MockAsyncClient.calls[0]["url"] == "https://127.0.0.1:9443/v1/models"
    assert _MockAsyncClient.calls[0]["client_kwargs"]["verify"] is False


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
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    cast(Any, main)._runtime_config_overrides["openai_base_url"] = "https://127.0.0.1:8087/v1"
    cast(Any, main)._runtime_config_overrides["openai_model"] = "Qwen3.5-4B-Q4_K_M.gguf"
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {
        "data": [
            {"id": "embed", "type": "embedding:ready"},
            {"id": "Qwen3.5-4B-Q4_K_M.gguf", "type": "chat:ready"},
        ]
    }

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
    assert _MockAsyncClient.calls[0]["url"] == "https://127.0.0.1:8087/v1/models"
    assert _MockAsyncClient.calls[0]["client_kwargs"]["verify"] is False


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
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"id": "embed", "type": "embedding:unloaded"}]}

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
    assert readiness["condition_status"]["Reachable"] is True
    assert readiness["condition_status"]["ModelCompatible"] is False
    assert readiness["conditions"][5]["reason"] == "model_unloaded"
    assert readiness["warnings"] == ["ModelCompatible:model_unloaded"]


def test_local_vrag_readiness_normalizes_explicit_v1_endpoint(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default", rag_embed_provider="local_vrag")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"id": "embed", "type": "embedding:ready"}]}

    try:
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
    assert _MockAsyncClient.calls[0]["url"] == "https://127.0.0.1:9443/v1/models"


def test_local_vrag_readiness_rejects_external_endpoint_before_connection(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default", rag_embed_provider="local_vrag")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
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
    cast(Any, main)._runtime_config_overrides["local_vrag_api_base"] = "https://127.0.0.1:9443/v1"
    _install_readiness_pool(main)
    monkeypatch.setattr(main.httpx, "AsyncClient", _MockAsyncClient)
    _MockAsyncClient.json_payload = {"data": [{"id": "embed", "type": "embedding:ready"}]}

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
    assert len(_MockAsyncClient.calls) == 1
    assert _MockAsyncClient.calls[0]["url"] == "https://127.0.0.1:9443/v1/models"
    assert _MockAsyncClient.calls[0]["client_kwargs"]["verify"] is False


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
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )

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


def test_legacy_config_api_masks_secrets_and_does_not_mutate_env_file(
    monkeypatch: Any, tmp_path: Path
) -> None:
    main = _load_dashboard_main()
    env_file = tmp_path / ".env"
    original_env = "JINA_API_KEY=existing-secret\n"
    _ = env_file.write_text(original_env, encoding="utf-8")
    config = RAGConfig(jina_api_key=RAW_SECRET, rag_embed_provider="local_vrag")
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}}
    )
    _install_readiness_pool(main)

    persisted: dict[str, Any] = {}

    async def fake_persist_runtime_config_overrides(
        pool: object,
        *,
        tenant_id: str,
        overrides: dict[str, Any],
        actor: str = "dashboard-admin",
        expires_at: object | None = None,
    ) -> None:
        _ = (pool, tenant_id, actor, expires_at)
        persisted.update(overrides)

    async def fake_get_runtime_config_audit_history(
        *args: object, **kwargs: object
    ) -> list[object]:
        _ = (args, kwargs)
        return []

    monkeypatch.setattr(main, "_persist_runtime_config_overrides", fake_persist_runtime_config_overrides)
    monkeypatch.setattr(main, "_get_runtime_config_audit_history", fake_get_runtime_config_audit_history)
    monkeypatch.setattr(main, "_runtime_config_overrides", {})

    client = TestClient(main.app)
    get_response = client.get("/api/config")
    post_response = client.post(
        "/api/config",
        json={"updates": {"jina_api_key": RAW_SECRET, "rag_embed_provider": "jina"}},
    )
    provider_config_response = client.get("/v1/providers/config")

    assert get_response.status_code == 200
    assert post_response.status_code == 200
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
    assert cast(Any, main)._runtime_config_overrides == {"rag_embed_provider": "jina"}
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
    assert _MockAsyncClient.calls[0]["url"] == "https://api.jina.ai/v1/models"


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


def test_provider_readiness_dimension_mismatch_skips_network(monkeypatch: Any) -> None:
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
                "expected_dimensions": 1536,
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
        assert readiness["conditions"][3]["reason"] == reason
