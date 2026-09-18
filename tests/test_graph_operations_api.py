from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import triple_hybrid_rag.api.graph_operations as graph_operations
from triple_hybrid_rag.api.graph_operations import (
    AuthorizedGraphOperationsContext,
    build_graph_operations_router,
)
from triple_hybrid_rag.config import RAGConfig


class FakeGraphStore:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def list_nodes(self, *, tenant_id: str, limit: int, filters: dict[str, Any]) -> list[Any]:
        self.calls.append({"tenant_id": tenant_id, "limit": limit, "filters": filters})
        return []

    async def close(self) -> None:
        self.closed = True


def _app(context: AuthorizedGraphOperationsContext) -> FastAPI:
    app = FastAPI()

    async def authorize(_request: Request) -> AuthorizedGraphOperationsContext:
        return context

    app.include_router(build_graph_operations_router(authorize))
    return app


def test_provider_status_uses_server_context_and_real_configured_provider() -> None:
    store = FakeGraphStore()
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeGraphStore:
        calls.append(kwargs)
        return store

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None, rag_graph_store_provider="networkx"),
            tenant_id="tenant-a",
            subject_id="server-user",
            pool=object(),
            roles=("viewer",),
            graph_store_factory=factory,
        )
    )

    response = TestClient(app).get(
        "/v1/graphs/provider-status?limit=2",
        headers={"X-Tenant-ID": "evil", "X-Subject-ID": "evil"},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert payload["subject_id"] == "server-user"
    assert payload["provider"] == "networkx"
    assert payload["status"] == "ready"
    assert calls[0]["tenant_id"] == "tenant-a"
    assert calls[0]["provider_name"] == "networkx"
    assert calls[0]["no_network"] is False
    assert store.calls == [{"tenant_id": "tenant-a", "limit": 2, "filters": {}}]
    assert store.closed is True


def test_provider_status_keeps_external_provider_no_network_until_opted_in() -> None:
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeGraphStore:
        calls.append(kwargs)
        return FakeGraphStore()

    base_context = {
        "config": RAGConfig(_env_file=None, rag_graph_store_provider="neo4j"),
        "tenant_id": "tenant-a",
        "subject_id": "server-user",
        "pool": object(),
        "roles": ("viewer",),
        "graph_store_factory": factory,
    }

    response = TestClient(_app(AuthorizedGraphOperationsContext(**base_context))).get(
        "/v1/graphs/provider-status"
    )
    assert response.status_code == 200, response.text
    assert calls[-1]["provider_name"] == "neo4j"
    assert calls[-1]["no_network"] is True

    response = TestClient(
        _app(
            AuthorizedGraphOperationsContext(
                **base_context,
                allow_external_graph_provider_checks=True,
            )
        )
    ).get("/v1/graphs/provider-status")
    assert response.status_code == 200, response.text
    assert calls[-1]["no_network"] is False


def test_provenance_url_health_is_syntax_policy_validation_not_reachability() -> None:
    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source", "file:///etc/passwd"],
            "allow_hosts": ["example.test"],
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["operation"] == "url_validation"
    assert payload["reachable"] is None
    assert payload["reachability_status"] == "not_checked"
    assert payload["external_services_used"] is False
    assert payload["status"] == "failed"
    assert payload["invalid_count"] == 1
    assert payload["results"][0]["validation_type"] == "url_validation"
    assert payload["results"][0]["reachable"] is None
    assert payload["results"][0]["reachability_status"] == "not_checked"


def test_http_url_check_requires_explicit_deployment_opt_in() -> None:
    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=False,
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={"urls": ["https://example.test/source"], "fetch_http": True},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "HTTP URL checks are disabled for this deployment"


def test_http_url_check_fetches_with_injected_transport_after_policy_validation() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(204, request=request)

    def client_factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_http_client_factory=client_factory,
            url_resolver=lambda _host: ("93.184.216.34",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert requests == ["https://example.test/source"]
    assert payload["status"] == "pass"
    assert payload["reachable"] is True
    assert payload["reachability_status"] == "checked"
    assert payload["external_services_used"] is True
    assert payload["results"][0]["reachable"] is True
    assert payload["results"][0]["http_status"] == 204
    assert payload["results"][0]["request_attempted"] is True


def test_http_url_check_streams_and_truncates_injected_response_body() -> None:
    class ChunkedStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.yielded = 0

        async def __aiter__(self) -> Any:
            for chunk in (b"a" * 1024, b"b" * 2048, b"c" * 1024):
                self.yielded += 1
                yield chunk

    stream = ChunkedStream()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, stream=stream)

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_http_client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
            url_resolver=lambda _host: ("93.184.216.34",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["bytes_read"] == 2048
    assert result["truncated"] is True
    assert stream.yielded == 2


def test_http_url_check_blocks_private_resolved_addresses_before_transport_use() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(204, request=request)

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_http_client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
            url_resolver=lambda _host: ("127.0.0.1",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert requests == []
    assert payload["status"] == "failed"
    assert payload["reachable"] is False
    assert payload["external_services_used"] is False
    assert payload["http_attempted_count"] == 0
    assert payload["results"][0]["reachable"] is False
    assert payload["results"][0]["request_attempted"] is False
    assert payload["results"][0]["failure_reason"] == "URL resolved to a blocked address"


def test_http_url_check_fails_closed_when_resolver_returns_no_addresses() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(204, request=request)

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_http_client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
            url_resolver=lambda _host: (),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert requests == []
    assert payload["status"] == "failed"
    assert payload["external_services_used"] is False
    assert payload["results"][0]["request_attempted"] is False
    assert payload["results"][0]["failure_reason"] == "URL host did not resolve"


def test_http_url_check_rejects_url_credentials_before_transport_use() -> None:
    requests: list[str] = []

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_http_client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: requests.append(str(request.url))
                    or httpx.Response(204, request=request)
                )
            ),
            url_resolver=lambda _host: ("93.184.216.34",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://user:pass@example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert requests == []
    assert payload["status"] == "failed"
    assert payload["external_services_used"] is False
    assert payload["invalid_count"] == 1
    assert "credentials are not allowed in URL" in payload["results"][0]["reasons"]
    assert payload["results"][0]["reachability_status"] == "not_checked"


def test_http_url_check_revalidates_redirect_host_against_allow_list() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://evil.test/x"}, request=request)

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_http_client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ),
            url_resolver=lambda _host: ("93.184.216.34",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert requests == ["https://example.test/source"]
    assert payload["status"] == "failed"
    assert payload["external_services_used"] is True
    assert payload["http_attempted_count"] == 1
    assert payload["results"][0]["request_attempted"] is True
    assert payload["results"][0]["failure_reason"] == "URL host is not in allow list"


def test_http_url_check_pins_connection_to_validated_ip_and_preserves_host_sni(
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}

    class FakeReader:
        def __init__(self) -> None:
            self._chunks = [
                b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n",
                b"",
            ]

        async def read(self, _limit: int) -> bytes:
            return self._chunks.pop(0)

    class FakeWriter:
        def __init__(self) -> None:
            self.request = b""

        def write(self, data: bytes) -> None:
            self.request += data

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    writer = FakeWriter()

    async def fake_open_connection(*args: Any, **kwargs: Any) -> tuple[FakeReader, FakeWriter]:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeReader(), writer

    monkeypatch.setattr(graph_operations, "open_connection", fake_open_connection)

    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
            allow_http_url_checks=True,
            url_resolver=lambda _host: ("93.184.216.34",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/provenance-url-health",
        json={
            "urls": ["https://example.test/source"],
            "allow_hosts": ["example.test"],
            "fetch_http": True,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] == "pass"
    assert payload["external_services_used"] is True
    assert captured["args"][0] == "93.184.216.34"
    assert captured["args"][1] == 443
    assert captured["kwargs"]["server_hostname"] == "example.test"
    assert b"Host: example.test\r\n" in writer.request


def test_graph_write_endpoints_require_server_write_role_before_pool_use() -> None:
    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            pool=None,
            roles=("viewer",),
            can_write=False,
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/events",
        headers={"X-Subject-Roles": "owner"},
        json={
            "topic_id": "topic-a",
            "fact_id": "fact-a",
            "event_type": "FACT_ADDED",
            "occurred_at": "2026-09-08T00:00:00+00:00",
            "source_id": "source-a",
            "confidence": 0.8,
            "payload": {"subject": "A", "predicate": "relates_to", "object_value": "B"},
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Graph operation requires tenant write membership"


def test_temporal_decay_endpoint_runs_without_write_role() -> None:
    app = _app(
        AuthorizedGraphOperationsContext(
            config=RAGConfig(_env_file=None),
            tenant_id="tenant-a",
            subject_id="server-user",
            roles=("viewer",),
        )
    )

    response = TestClient(app).post(
        "/v1/graphs/temporal-decay",
        json={
            "confidence": 0.8,
            "information_type": "market_data",
            "fact_timestamp": "2026-09-07T00:00:00+00:00",
            "reference_timestamp": "2026-09-08T00:00:00+00:00",
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["decayed_confidence"] == 0.4


async def _noop_authorize_tenant(request: Request, *, pool: Any) -> str:
    assert pool == "raw-pool"
    request.state.auth_user = SimpleNamespace(user_id="server-user", roles=["member"])
    return "tenant-a"


async def _effective_config(pool: Any, tenant_id: str) -> RAGConfig:
    assert pool == "raw-pool" and tenant_id == "tenant-a"
    return RAGConfig(_env_file=None, rag_graph_store_provider="networkx")


def _content_pool(pool: Any, tenant_id: str) -> object:
    assert pool == "raw-pool" and tenant_id == "tenant-a"
    return object()


def _load_graph_operations_runtime() -> ModuleType:
    path = Path("dashboard/backend/graph_operations_runtime.py")
    spec = importlib.util.spec_from_file_location("graph_operations_runtime_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dashboard_runtime_builds_authorized_context_from_server_callbacks() -> None:
    runtime = _load_graph_operations_runtime()

    app = FastAPI()

    @app.get("/ctx")
    async def endpoint(request: Request) -> dict[str, Any]:
        context = await runtime.build_graph_operations_context(
            request,
            db_pool="raw-pool",
            authorize_tenant=_noop_authorize_tenant,
            effective_config_for_tenant=_effective_config,
            content_pool_for_tenant=_content_pool,
        )
        return {
            "tenant_id": context.tenant_id,
            "subject_id": context.subject_id,
            "roles": list(context.roles),
            "can_write": context.can_write,
            "provider": context.config.rag_graph_store_provider,
        }

    response = TestClient(app).get("/ctx", headers={"X-Tenant-ID": "evil"})

    assert response.status_code == 200, response.text
    assert response.json() == {
        "tenant_id": "tenant-a",
        "subject_id": "server-user",
        "roles": ["member"],
        "can_write": True,
        "provider": "networkx",
    }


def test_dashboard_runtime_derives_graph_operation_probe_flags_from_effective_config() -> None:
    runtime = _load_graph_operations_runtime()

    async def effective_config(pool: Any, tenant_id: str) -> SimpleNamespace:
        assert pool == "raw-pool" and tenant_id == "tenant-a"
        return SimpleNamespace(
            rag_graph_store_provider="networkx",
            rag_provenance_http_checks_enabled=True,
            rag_graph_provider_probes_enabled=True,
        )

    app = FastAPI()

    @app.get("/ctx")
    async def endpoint(request: Request) -> dict[str, Any]:
        context = await runtime.build_graph_operations_context(
            request,
            db_pool="raw-pool",
            authorize_tenant=_noop_authorize_tenant,
            effective_config_for_tenant=effective_config,
            content_pool_for_tenant=_content_pool,
        )
        return {
            "allow_http_url_checks": context.allow_http_url_checks,
            "allow_external_graph_provider_checks": context.allow_external_graph_provider_checks,
        }

    response = TestClient(app).get("/ctx")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "allow_http_url_checks": True,
        "allow_external_graph_provider_checks": True,
    }
