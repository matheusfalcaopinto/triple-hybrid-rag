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
    BraveWebSearchProvider,
    DisabledWebSearchProvider,
    WebSearchConfigurationError,
    WebSearchRateLimitError,
    WebSearchSecurityError,
    WebSearchURLPolicy,
)


class _FakeHTTPClient:
    def __init__(
        self,
        *,
        payload: Any | None = None,
        status_code: int = 200,
        status_codes: list[int] | None = None,
    ) -> None:
        self.payload = payload if payload is not None else {}
        self.status_code = status_code
        self.status_codes = status_codes or [status_code]
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append({"method": "GET", "url": url, **kwargs})
        request = httpx.Request("GET", url)
        return httpx.Response(self._status_code(), json=self.payload, request=request)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append({"method": "POST", "url": url, **kwargs})
        request = httpx.Request("POST", url)
        return httpx.Response(self.status_code, json=self.payload, request=request)

    async def aclose(self) -> None:
        self.closed = True

    def _status_code(self) -> int:
        index = min(len(self.requests) - 1, len(self.status_codes) - 1)
        return self.status_codes[index]


def _brave_payload() -> dict[str, Any]:
    return {
        "web": {
            "results": [
                {
                    "title": "First Brave result",
                    "url": "https://docs.example/brave-one?ref=ok#fragment",
                    "description": "Primary Brave snippet",
                    "score": 0.91,
                },
                {
                    "title": "Metadata trap",
                    "url": "http://169.254.169.254/latest/meta-data",
                    "description": "This unsafe result must be omitted",
                },
                {
                    "title": "Second Brave result",
                    "url": "https://docs.example/brave-two",
                    "description": "Secondary Brave snippet",
                },
            ]
        }
    }


@pytest.mark.asyncio
async def test_brave_enabled_search_returns_parsed_safe_results() -> None:
    client = _FakeHTTPClient(payload=_brave_payload())
    provider = BraveWebSearchProvider(
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.search.brave.com", "docs.example")),
    )

    results = await provider.search("private query", tenant_id="tenant-a", top_k=5)

    assert [result.title for result in results] == ["First Brave result", "Second Brave result"]
    assert results[0].url == "https://docs.example/brave-one?ref=ok"
    assert results[0].provider == "brave"
    assert results[0].tenant_id == "tenant-a"
    assert results[0].metadata["source_uri"] == "https://docs.example/brave-one?ref=ok"
    assert results[0].metadata["policy"]["url_validated"] is True
    assert results[0].metadata["query_hash"].startswith("sha256:")
    assert "private query" not in str(results[0].metadata)
    assert client.requests == [
        {
            "method": "GET",
            "url": "https://api.search.brave.com/res/v1/web/search",
            "params": {"q": "private query", "count": 5},
            "headers": {"Accept": "application/json", "X-Subscription-Token": ""},
        }
    ]
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 2
    assert "private query" not in str(provider.last_audit)


def test_brave_enabled_without_key_rejects_when_no_client_is_injected() -> None:
    with pytest.raises(WebSearchConfigurationError, match="requires an API key"):
        BraveWebSearchProvider(api_key="")


def test_brave_base_url_rejects_ssrf_targets_before_request() -> None:
    client = _FakeHTTPClient(payload=_brave_payload())

    with pytest.raises(WebSearchSecurityError):
        BraveWebSearchProvider(
            base_url="http://127.0.0.1:8080/search",
            http_client=client,
            policy=WebSearchURLPolicy(allow_http=True),
        )

    assert client.requests == []


@pytest.mark.asyncio
async def test_brave_result_url_ssrf_targets_are_omitted() -> None:
    client = _FakeHTTPClient(
        payload={
            "web": {
                "results": [
                    {"title": "bad", "url": "file:///etc/passwd", "description": "bad"},
                    {"title": "also bad", "url": "https://localhost/admin", "description": "bad"},
                    {"title": "good", "url": "https://docs.example/good", "description": "good"},
                ]
            }
        }
    )
    provider = BraveWebSearchProvider(
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.search.brave.com", "docs.example")),
    )

    results = await provider.search("query", tenant_id="tenant-a", top_k=5)

    assert [result.url for result in results] == ["https://docs.example/good"]
    assert "localhost" not in str([result.to_dict() for result in results])


@pytest.mark.asyncio
async def test_brave_rate_limit_maps_to_deterministic_error() -> None:
    client = _FakeHTTPClient(payload={"error": "rate limited"}, status_code=429)
    provider = BraveWebSearchProvider(
        api_key="test-key",
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.search.brave.com",)),
    )

    with pytest.raises(WebSearchRateLimitError, match="rate limit exceeded"):
        await provider.search("query", tenant_id="tenant-a")

    assert provider.last_audit is not None
    assert provider.last_audit.error == "WebSearchRateLimitError"
    assert len(client.requests) == 2


@pytest.mark.asyncio
async def test_brave_rate_limit_retries_once_then_returns_safe_results() -> None:
    client = _FakeHTTPClient(payload=_brave_payload(), status_codes=[429, 200])
    provider = BraveWebSearchProvider(
        api_key="test-key",
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.search.brave.com", "docs.example")),
    )

    results = await provider.search("private query", tenant_id="tenant-a", top_k=5)

    assert [result.title for result in results] == ["First Brave result", "Second Brave result"]
    assert len(client.requests) == 2
    assert client.requests[0] == client.requests[1]
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 2
    assert "private query" not in str(provider.last_audit)


@pytest.mark.asyncio
async def test_brave_top_k_and_result_cap_are_bounded() -> None:
    payload = {
        "web": {
            "results": [
                {"title": f"Result {index}", "url": f"https://docs.example/{index}"}
                for index in range(12)
            ]
        }
    }
    client = _FakeHTTPClient(payload=payload)
    provider = BraveWebSearchProvider(
        http_client=client,
        result_cap=3,
        policy=WebSearchURLPolicy(allowed_hosts=("api.search.brave.com", "docs.example")),
    )

    results = await provider.search("query", tenant_id="tenant-a", top_k=99)

    assert len(results) == 3
    assert client.requests[0]["params"] == {"q": "query", "count": 3}


@pytest.mark.asyncio
async def test_brave_disabled_or_fallback_returns_empty_without_network() -> None:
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


def test_brave_disabled_or_fallback_blocks_network_provider_creation() -> None:
    with pytest.raises(ProviderConfigurationError, match="disabled by default"):
        create_provider(
            FACTORY_WEB_SEARCH,
            provider_name="brave",
            config=RAGConfig(rag_web_search_provider="brave"),
            no_network=False,
            metadata={"http_client": _FakeHTTPClient()},
        )


@pytest.mark.asyncio
async def test_brave_factory_scopes_enabled_provider_to_tenant() -> None:
    client = _FakeHTTPClient(payload=_brave_payload())
    provider = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="brave",
        config=RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="brave",
            rag_web_search_allowed_hosts="api.search.brave.com,docs.example",
        ),
        tenant_id="tenant-a",
        no_network=False,
        metadata={"http_client": client},
    )

    assert isinstance(provider, BraveWebSearchProvider)
    assert await provider.search("query", tenant_id="tenant-b") == []
    assert client.requests == []
    results = await provider.search("query", tenant_id="tenant-a")
    assert len(results) == 2
    assert all(result.tenant_id == "tenant-a" for result in results)


def test_brave_capability_metadata_tracks_scaffold_until_integration_proof() -> None:
    capability = capability_matrix()["brave_search_provider"]

    assert capability["lifecycle_state"] == CapabilityLifecycle.SCAFFOLD_ONLY.value
    assert capability["requires_eval_gate"] is True
    assert capability["metadata"]["safe_default"] == "optional_not_default_web_search_provider"
    assert capability["metadata"]["eval_gate_evidence_source"] == "tests/test_brave_search.py"
