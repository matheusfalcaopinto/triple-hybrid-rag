from __future__ import annotations

from typing import Any

import httpx
import pytest

from triple_hybrid_rag.capabilities import CapabilityLifecycle, capability_matrix
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import (
    FACTORY_WEB_SEARCH,
    ProviderConfigurationError,
    create_provider,
)
from triple_hybrid_rag.web_search import (
    DisabledWebSearchProvider,
    SafeSearXNGWebSearchProvider,
    WebSearchSecurityError,
    WebSearchURLPolicy,
)


class _FakeHTTPClient:
    def __init__(self, *, payload: Any | None = None, status_code: int = 200) -> None:
        self.payload = payload if payload is not None else {}
        self.status_code = status_code
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append({"method": "GET", "url": url, **kwargs})
        request = httpx.Request("GET", url)
        return httpx.Response(self.status_code, json=self.payload, request=request)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append({"method": "POST", "url": url, **kwargs})
        request = httpx.Request("POST", url)
        return httpx.Response(self.status_code, json=self.payload, request=request)

    async def aclose(self) -> None:
        self.closed = True


def _searxng_payload() -> dict[str, Any]:
    return {
        "results": [
            {
                "title": "First SearXNG result",
                "url": "https://docs.example/searxng-one?ref=ok#fragment",
                "content": "Primary SearXNG snippet",
                "score": 0.93,
            },
            {
                "title": "Metadata trap",
                "url": "http://169.254.169.254/latest/meta-data",
                "content": "This unsafe result must be omitted",
            },
            {
                "title": "Second SearXNG result",
                "url": "https://docs.example/searxng-two",
                "content": "Secondary SearXNG snippet",
            },
        ]
    }


@pytest.mark.asyncio
async def test_searxng_enabled_search_returns_parsed_safe_results() -> None:
    client = _FakeHTTPClient(payload=_searxng_payload())
    provider = SafeSearXNGWebSearchProvider(
        base_url="https://search.example",
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("search.example", "docs.example")),
    )

    results = await provider.search("private query", tenant_id="tenant-a", top_k=5)

    assert [result.title for result in results] == [
        "First SearXNG result",
        "Second SearXNG result",
    ]
    assert results[0].url == "https://docs.example/searxng-one?ref=ok"
    assert results[0].provider == "searxng"
    assert results[0].tenant_id == "tenant-a"
    assert results[0].metadata["source_uri"] == "https://docs.example/searxng-one?ref=ok"
    assert results[0].metadata["policy"]["url_validated"] is True
    assert results[0].metadata["query_hash"].startswith("sha256:")
    assert client.requests == [
        {
            "method": "GET",
            "url": "https://search.example/search",
            "params": {"q": "private query", "format": "json", "categories": "general"},
        }
    ]
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 2
    assert "private query" not in str(provider.last_audit)


def test_searxng_base_url_rejects_ssrf_targets_before_request() -> None:
    with pytest.raises(WebSearchSecurityError):
        SafeSearXNGWebSearchProvider(
            base_url="http://127.0.0.1:8080",
            policy=WebSearchURLPolicy(allow_http=True),
        )


@pytest.mark.asyncio
async def test_searxng_result_url_ssrf_targets_are_omitted() -> None:
    client = _FakeHTTPClient(
        payload={
            "results": [
                {"title": "bad", "url": "file:///etc/passwd", "content": "bad"},
                {"title": "also bad", "url": "https://localhost/admin", "content": "bad"},
                {"title": "good", "url": "https://docs.example/good", "content": "good"},
            ]
        }
    )
    provider = SafeSearXNGWebSearchProvider(
        base_url="https://search.example",
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("search.example", "docs.example")),
    )

    results = await provider.search("query", tenant_id="tenant-a", top_k=5)

    assert [result.url for result in results] == ["https://docs.example/good"]
    assert "localhost" not in str([result.to_dict() for result in results])


@pytest.mark.asyncio
async def test_searxng_disabled_or_fallback_returns_empty_without_network() -> None:
    provider = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="disabled",
        config=RAGConfig(),
        no_network=True,
    )

    assert isinstance(provider, DisabledWebSearchProvider)
    assert await provider.search("query", tenant_id="tenant-a") == []
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 0


def test_searxng_disabled_or_fallback_blocks_network_provider_creation() -> None:
    with pytest.raises(ProviderConfigurationError, match="disabled by default"):
        create_provider(
            FACTORY_WEB_SEARCH,
            provider_name="searxng",
            config=RAGConfig(rag_web_search_provider="searxng"),
            no_network=False,
            metadata={"base_url": "https://search.example", "http_client": _FakeHTTPClient()},
        )


@pytest.mark.asyncio
async def test_searxng_factory_scopes_enabled_provider_to_tenant() -> None:
    client = _FakeHTTPClient(payload=_searxng_payload())
    provider = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="searxng",
        config=RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="searxng",
            rag_web_search_searxng_base_url="https://search.example",
            rag_web_search_allowed_hosts="search.example,docs.example",
        ),
        tenant_id="tenant-a",
        no_network=False,
        metadata={"http_client": client},
    )

    assert isinstance(provider, SafeSearXNGWebSearchProvider)
    assert await provider.search("query", tenant_id="tenant-b") == []
    assert client.requests == []
    results = await provider.search("query", tenant_id="tenant-a")
    assert len(results) == 2
    assert all(result.tenant_id == "tenant-a" for result in results)


def test_searxng_capability_metadata_tracks_scaffold_until_integration_proof() -> None:
    capability = capability_matrix()["searxng_provider"]

    assert capability["lifecycle_state"] == CapabilityLifecycle.SCAFFOLD_ONLY.value
    assert capability["requires_eval_gate"] is True
    assert capability["metadata"]["safe_default"] == "optional_not_default_web_search_provider"
    assert capability["metadata"]["eval_gate_evidence_source"] == "tests/test_searxng_search.py"
