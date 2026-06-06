from __future__ import annotations

import os
from typing import Any

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import FACTORY_WEB_SEARCH, create_provider
from triple_hybrid_rag.web_search import (
    BraveWebSearchProvider,
    ExaWebSearchProvider,
    WebSearchConfigurationError,
    WebSearchRateLimitError,
    WebSearchURLPolicy,
)


class _FakeHTTPClient:
    def __init__(
        self,
        *,
        status_code: int = 200,
        payload: Any | None = None,
        exception: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.payload = payload if payload is not None else {}
        self.exception = exception
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append({"method": "GET", "url": url, **kwargs})
        return self._response(url)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append({"method": "POST", "url": url, **kwargs})
        return self._response(url)

    async def aclose(self) -> None:
        self.closed = True

    def _response(self, url: str) -> httpx.Response:
        if self.exception is not None:
            raise self.exception
        request = httpx.Request("GET", url)
        if isinstance(self.payload, str):
            return httpx.Response(self.status_code, text=self.payload, request=request)
        return httpx.Response(self.status_code, json=self.payload, request=request)


def _brave_payload(url: str = "https://docs.example/brave") -> dict[str, Any]:
    return {
        "web": {
            "results": [
                {
                    "title": "Brave title",
                    "url": url,
                    "description": "Brave snippet",
                    "score": 0.91,
                }
            ]
        }
    }


def _exa_payload(url: str = "https://docs.example/exa") -> dict[str, Any]:
    return {
        "results": [
            {
                "title": "Exa title",
                "url": url,
                "text": "Exa snippet",
                "score": 0.82,
            }
        ]
    }


@pytest.mark.asyncio
async def test_brave_search_success_normalizes_results_and_request() -> None:
    client = _FakeHTTPClient(payload=_brave_payload())
    provider = BraveWebSearchProvider(api_key="brave-key", http_client=client)

    results = await provider.search("private query", tenant_id="tenant-a", top_k=3)

    assert len(results) == 1
    assert results[0].provider == "brave"
    assert results[0].url == "https://docs.example/brave"
    assert results[0].metadata["source_uri"] == "https://docs.example/brave"
    assert results[0].metadata["citation"]["label"] == "[W1]"
    assert results[0].metadata["policy"]["url_validated"] is True
    assert client.requests[0]["method"] == "GET"
    assert client.requests[0]["params"] == {"q": "private query", "count": 3}
    assert client.requests[0]["headers"]["X-Subscription-Token"] == "brave-key"
    assert "private query" not in str(provider.last_audit)


@pytest.mark.asyncio
async def test_exa_search_success_normalizes_results_and_request() -> None:
    client = _FakeHTTPClient(payload=_exa_payload())
    provider = ExaWebSearchProvider(api_key="exa-key", http_client=client)

    results = await provider.search("private query", tenant_id="tenant-a", top_k=2)

    assert len(results) == 1
    assert results[0].provider == "exa"
    assert results[0].url == "https://docs.example/exa"
    assert results[0].metadata["source_uri"] == "https://docs.example/exa"
    assert results[0].metadata["citation"]["source_uri"] == "https://docs.example/exa"
    assert results[0].metadata["policy"]["source_host"] == "docs.example"
    assert client.requests[0]["method"] == "POST"
    assert client.requests[0]["json"] == {"query": "private query", "numResults": 2}
    assert client.requests[0]["headers"]["Authorization"] == "Bearer exa-key"
    assert "private query" not in str(provider.last_audit)


@pytest.mark.parametrize("provider_cls", [BraveWebSearchProvider, ExaWebSearchProvider])
def test_network_web_search_providers_require_key_without_injected_client(
    provider_cls: type[BraveWebSearchProvider],
) -> None:
    with pytest.raises(WebSearchConfigurationError):
        provider_cls()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_cls", "payload"),
    [(BraveWebSearchProvider, _brave_payload()), (ExaWebSearchProvider, _exa_payload())],
)
async def test_network_web_search_providers_report_invalid_key(
    provider_cls: type[BraveWebSearchProvider], payload: dict[str, Any]
) -> None:
    provider = provider_cls(
        api_key="bad-key", http_client=_FakeHTTPClient(status_code=401, payload=payload)
    )

    with pytest.raises(WebSearchConfigurationError, match="rejected configured credentials"):
        await provider.search("query", tenant_id="tenant-a")

    assert provider.last_audit is not None
    assert provider.last_audit.error == "WebSearchConfigurationError"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_cls", [BraveWebSearchProvider, ExaWebSearchProvider])
async def test_network_web_search_providers_surface_timeout(
    provider_cls: type[BraveWebSearchProvider],
) -> None:
    provider = provider_cls(
        api_key="key",
        http_client=_FakeHTTPClient(exception=httpx.TimeoutException("timed out")),
    )

    with pytest.raises(httpx.TimeoutException):
        await provider.search("query", tenant_id="tenant-a")

    assert provider.last_audit is not None
    assert provider.last_audit.error == "TimeoutException"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_cls", [BraveWebSearchProvider, ExaWebSearchProvider])
async def test_network_web_search_providers_report_rate_limit(
    provider_cls: type[BraveWebSearchProvider],
) -> None:
    provider = provider_cls(api_key="key", http_client=_FakeHTTPClient(status_code=429))

    with pytest.raises(WebSearchRateLimitError):
        await provider.search("query", tenant_id="tenant-a")

    assert provider.last_audit is not None
    assert provider.last_audit.error == "WebSearchRateLimitError"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_cls", [BraveWebSearchProvider, ExaWebSearchProvider])
async def test_network_web_search_providers_treat_malformed_response_as_empty_results(
    provider_cls: type[BraveWebSearchProvider],
) -> None:
    provider = provider_cls(api_key="key", http_client=_FakeHTTPClient(payload="not-json"))

    results = await provider.search("query", tenant_id="tenant-a")

    assert results == []
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_cls", "payload"),
    [
        (BraveWebSearchProvider, _brave_payload("https://blocked.example/page")),
        (ExaWebSearchProvider, _exa_payload("https://blocked.example/page")),
    ],
)
async def test_network_web_search_providers_block_unsafe_result_hosts(
    provider_cls: type[BraveWebSearchProvider], payload: dict[str, Any]
) -> None:
    provider = provider_cls(
        api_key="key",
        http_client=_FakeHTTPClient(payload=payload),
        policy=WebSearchURLPolicy(blocked_hosts=("blocked.example",)),
    )

    results = await provider.search("query", tenant_id="tenant-a")

    assert results == []
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 0
    assert provider.last_audit.error is None
    assert "blocked.example" not in str([result.to_dict() for result in results])


def test_registry_constructs_brave_and_exa_with_configured_policy_and_keys() -> None:
    config = RAGConfig(
        rag_web_search_enabled=True,
        rag_web_search_allowed_hosts="api.search.brave.com,api.exa.ai,docs.example",
        brave_api_key="brave-key",
        exa_api_key="exa-key",
    )

    brave = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="brave",
        config=config,
        no_network=False,
        metadata={"http_client": _FakeHTTPClient(payload=_brave_payload())},
    )
    exa = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="exa",
        config=config,
        no_network=False,
        metadata={"http_client": _FakeHTTPClient(payload=_exa_payload())},
    )

    assert isinstance(brave, BraveWebSearchProvider)
    assert isinstance(exa, ExaWebSearchProvider)


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("BRAVE_API_KEY"), reason="BRAVE_API_KEY is not set")
async def test_brave_live_search_smoke() -> None:
    provider = BraveWebSearchProvider(api_key=os.environ["BRAVE_API_KEY"])
    try:
        results = await provider.search("Triple Hybrid RAG", tenant_id="live", top_k=1)
    finally:
        await provider.close()

    assert len(results) <= 1
    assert all(result.provider == "brave" for result in results)


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("EXA_API_KEY"), reason="EXA_API_KEY is not set")
async def test_exa_live_search_smoke() -> None:
    provider = ExaWebSearchProvider(api_key=os.environ["EXA_API_KEY"])
    try:
        results = await provider.search("Triple Hybrid RAG", tenant_id="live", top_k=1)
    finally:
        await provider.close()

    assert len(results) <= 1
    assert all(result.provider == "exa" for result in results)
