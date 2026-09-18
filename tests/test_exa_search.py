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
    ExaWebSearchProvider,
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
    ) -> None:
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


def _exa_search_payload() -> dict[str, Any]:
    return {
        "results": [
            {
                "title": "First Exa result",
                "url": "https://docs.example/exa-one?ref=ok#fragment",
                "text": "Primary Exa snippet",
                "score": 0.92,
            },
            {
                "title": "Metadata trap",
                "url": "http://169.254.169.254/latest/meta-data",
                "text": "This unsafe result must be omitted",
            },
            {
                "title": "Second Exa result",
                "url": "https://docs.example/exa-two",
                "snippet": "Secondary Exa snippet",
            },
        ]
    }


def _exa_contents_payload() -> dict[str, Any]:
    return {
        "results": [
            {
                "title": "Extracted page",
                "url": "https://docs.example/page-one#section",
                "text": "Extracted text from Exa contents.",
                "summary": "Short summary",
            },
            {
                "title": "Unsafe page",
                "url": "https://localhost/admin",
                "text": "This provider-returned URL must be omitted.",
            },
        ]
    }


@pytest.mark.asyncio
async def test_exa_enabled_search_returns_parsed_safe_results() -> None:
    client = _FakeHTTPClient(payload=_exa_search_payload())
    provider = ExaWebSearchProvider(
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.exa.ai", "docs.example")),
    )

    results = await provider.search("private query", tenant_id="tenant-a", top_k=5)

    assert [result.title for result in results] == ["First Exa result", "Second Exa result"]
    assert results[0].url == "https://docs.example/exa-one?ref=ok"
    assert results[0].provider == "exa"
    assert results[0].tenant_id == "tenant-a"
    assert results[0].metadata["source_uri"] == "https://docs.example/exa-one?ref=ok"
    assert results[0].metadata["policy"]["url_validated"] is True
    assert results[0].metadata["query_hash"].startswith("sha256:")
    assert "private query" not in str(results[0].metadata)
    assert client.requests == [
        {
            "method": "POST",
            "url": "https://api.exa.ai/search",
            "json": {"query": "private query", "numResults": 5},
            "headers": {"Accept": "application/json", "Authorization": "Bearer "},
        }
    ]
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 2
    assert "private query" not in str(provider.last_audit)


@pytest.mark.asyncio
async def test_exa_get_contents_returns_validated_extracted_records() -> None:
    client = _FakeHTTPClient(payload=_exa_contents_payload())
    provider = ExaWebSearchProvider(
        api_key="test-key",
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.exa.ai", "docs.example")),
    )

    records = await provider.get_contents(
        [
            "https://docs.example/page-one#section",
            "file:///etc/passwd",
            "https://localhost/admin",
        ],
        tenant_id="tenant-a",
    )

    assert records == [
        {
            "content_id": records[0]["content_id"],
            "url": "https://docs.example/page-one",
            "title": "Extracted page",
            "text": "Extracted text from Exa contents.",
            "summary": "Short summary",
            "provider": "exa",
            "tenant_id": "tenant-a",
            "metadata": {
                "cache_policy": "no-store",
                "source_uri": "https://docs.example/page-one",
                "policy": {
                    "provider": "exa",
                    "url_validated": True,
                    "source_host": "docs.example",
                },
            },
        }
    ]
    assert records[0]["content_id"].startswith("exa-content-")
    assert client.requests == [
        {
            "method": "POST",
            "url": "https://api.exa.ai/contents",
            "json": {"urls": ["https://docs.example/page-one"]},
            "headers": {"Accept": "application/json", "Authorization": "Bearer test-key"},
        }
    ]
    assert provider.last_audit is not None
    assert provider.last_audit.query_hash.startswith("sha256:")
    assert "page-one" not in str(provider.last_audit)


@pytest.mark.asyncio
async def test_exa_get_contents_omits_unsafe_inputs_before_request() -> None:
    client = _FakeHTTPClient(payload=_exa_contents_payload())
    provider = ExaWebSearchProvider(
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.exa.ai", "docs.example")),
    )

    records = await provider.get_contents(
        ["http://169.254.169.254/latest/meta-data", "https://localhost/admin"],
        tenant_id="tenant-a",
    )

    assert records == []
    assert client.requests == []
    assert provider.last_audit is not None
    assert provider.last_audit.result_count == 0


def test_exa_enabled_without_key_rejects_when_no_client_is_injected() -> None:
    with pytest.raises(WebSearchConfigurationError, match="requires an API key"):
        ExaWebSearchProvider(api_key="")


def test_exa_base_url_rejects_ssrf_targets_before_request() -> None:
    client = _FakeHTTPClient(payload=_exa_search_payload())

    with pytest.raises(WebSearchSecurityError):
        ExaWebSearchProvider(
            base_url="http://127.0.0.1:8080/search",
            http_client=client,
            policy=WebSearchURLPolicy(allow_http=True),
        )

    assert client.requests == []


@pytest.mark.asyncio
async def test_exa_result_url_ssrf_targets_are_omitted() -> None:
    client = _FakeHTTPClient(
        payload={
            "results": [
                {"title": "bad", "url": "file:///etc/passwd", "text": "bad"},
                {"title": "also bad", "url": "https://localhost/admin", "text": "bad"},
                {"title": "good", "url": "https://docs.example/good", "text": "good"},
            ]
        }
    )
    provider = ExaWebSearchProvider(
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.exa.ai", "docs.example")),
    )

    results = await provider.search("query", tenant_id="tenant-a", top_k=5)

    assert [result.url for result in results] == ["https://docs.example/good"]
    assert "localhost" not in str([result.to_dict() for result in results])


@pytest.mark.asyncio
async def test_exa_rate_limit_maps_to_deterministic_error() -> None:
    client = _FakeHTTPClient(payload={"error": "rate limited"}, status_code=429)
    provider = ExaWebSearchProvider(
        api_key="test-key",
        http_client=client,
        policy=WebSearchURLPolicy(allowed_hosts=("api.exa.ai",)),
    )

    with pytest.raises(WebSearchRateLimitError, match="rate limit exceeded"):
        await provider.search("query", tenant_id="tenant-a")

    assert provider.last_audit is not None
    assert provider.last_audit.error == "WebSearchRateLimitError"


@pytest.mark.asyncio
async def test_exa_top_k_and_result_cap_are_bounded() -> None:
    payload = {
        "results": [
            {"title": f"Result {index}", "url": f"https://docs.example/{index}"}
            for index in range(12)
        ]
    }
    client = _FakeHTTPClient(payload=payload)
    provider = ExaWebSearchProvider(
        http_client=client,
        result_cap=3,
        policy=WebSearchURLPolicy(allowed_hosts=("api.exa.ai", "docs.example")),
    )

    results = await provider.search("query", tenant_id="tenant-a", top_k=99)

    assert len(results) == 3
    assert client.requests[0]["json"] == {"query": "query", "numResults": 3}


@pytest.mark.asyncio
async def test_exa_disabled_or_fallback_returns_empty_without_network() -> None:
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


def test_exa_disabled_or_fallback_blocks_network_provider_creation() -> None:
    with pytest.raises(ProviderConfigurationError, match="disabled by default"):
        create_provider(
            FACTORY_WEB_SEARCH,
            provider_name="exa",
            config=RAGConfig(rag_web_search_provider="exa"),
            no_network=False,
            metadata={"http_client": _FakeHTTPClient()},
        )


@pytest.mark.asyncio
async def test_exa_factory_scopes_enabled_provider_to_tenant() -> None:
    client = _FakeHTTPClient(payload=_exa_search_payload())
    provider = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="exa",
        config=RAGConfig(
            rag_web_search_enabled=True,
            rag_web_search_provider="exa",
            rag_web_search_allowed_hosts="api.exa.ai,docs.example",
        ),
        tenant_id="tenant-a",
        no_network=False,
        metadata={"http_client": client},
    )

    assert isinstance(provider, ExaWebSearchProvider)
    assert await provider.search("query", tenant_id="tenant-b") == []
    assert (
        await provider.get_contents(["https://docs.example/page-one"], tenant_id="tenant-b") == []
    )
    assert client.requests == []
    results = await provider.search("query", tenant_id="tenant-a")
    assert len(results) == 2
    assert all(result.tenant_id == "tenant-a" for result in results)


def test_exa_capability_metadata_tracks_scaffold_until_integration_proof() -> None:
    capability = capability_matrix()["exa_search_provider"]

    assert capability["lifecycle_state"] == CapabilityLifecycle.SCAFFOLD_ONLY.value
    assert capability["requires_eval_gate"] is True
    assert capability["metadata"]["safe_default"] == "optional_not_default_web_search_provider"
    assert capability["metadata"]["eval_gate_evidence_source"] == "tests/test_exa_search.py"
    assert capability["metadata"]["evidence_file"] == ".sisyphus/evidence/task-5.10-exa.txt"
    assert capability["metadata"]["disabled_evidence_file"] == (
        ".sisyphus/evidence/task-5.10-exa-disabled.txt"
    )
    assert capability["metadata"]["rollback_path"] == (
        "Keep rag_web_search_enabled=false or rag_web_search_provider=disabled."
    )
