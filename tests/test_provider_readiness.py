"""Provider readiness contract probes."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pytest

from triple_hybrid_rag.core.provider_readiness import probe_provider_readiness


def _mock_client(handler: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=handler)


@pytest.mark.asyncio
async def test_openai_compatible_embedding_probe_uses_string_input_and_validates_vector() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2, 0.3]}]})

    async with _mock_client(httpx.MockTransport(handler)) as client:
        result = await probe_provider_readiness(
            client=client,
            provider_kind="embedding",
            provider_name="openai_compatible",
            endpoint_url="https://provider.example/v1",
            model="text-embedding-3-small",
            expected_dimensions=3,
            headers={"Authorization": "Bearer test-key"},
        )

    assert result["ready"] is True
    assert result["observed_dimensions"] == 3
    assert requests[0].url == "https://provider.example/v1/embeddings"
    assert requests[0].headers["authorization"] == "Bearer test-key"
    assert requests[0].read() == (
        b'{"model":"text-embedding-3-small",'
        b'"input":"triple hybrid rag readiness probe",'
        b'"encoding_format":"float"}'
    )


@pytest.mark.asyncio
async def test_embedding_probe_rejects_non_finite_or_zero_vectors() -> None:
    async def run(payload: dict[str, Any], *, raw_content: bytes | None = None) -> dict[str, Any]:
        def handler(_request: httpx.Request) -> httpx.Response:
            if raw_content is not None:
                return httpx.Response(200, content=raw_content)
            return httpx.Response(200, json=payload)

        async with _mock_client(httpx.MockTransport(handler)) as client:
            return await probe_provider_readiness(
                client=client,
                provider_kind="embedding",
                provider_name="openai_compatible",
                endpoint_url="https://provider.example/v1",
                model="text-embedding-3-small",
                expected_dimensions=3,
            )

    zero = await run({"data": [{"embedding": [0.0, 0.0, 0.0]}]})
    non_finite = await run({}, raw_content=b'{"data":[{"embedding":[0.1,NaN,0.3]}]}')

    for result in (zero, non_finite):
        assert result["ready"] is False
        assert result["reachable"] is True
        assert result["model_compatible"] is False
        assert result["dimensions_compatible"] is False
        assert result["reason"] == "invalid_response_shape"


@pytest.mark.asyncio
async def test_ollama_embedding_and_llm_probes_use_ollama_contracts() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "ok"}})
        return httpx.Response(404, json={"error": "unexpected"})

    async with _mock_client(httpx.MockTransport(handler)) as client:
        embedding = await probe_provider_readiness(
            client=client,
            provider_kind="embedding",
            provider_name="ollama",
            endpoint_url="http://127.0.0.1:11435/v1",
            model="mxbai-embed-large",
            expected_dimensions=3,
        )
        llm = await probe_provider_readiness(
            client=client,
            provider_kind="llm",
            provider_name="ollama",
            endpoint_url="http://127.0.0.1:11435/v1",
            model="llama3.2",
        )

    assert embedding["ready"] is True
    assert llm["ready"] is True
    assert [str(request.url) for request in requests] == [
        "http://127.0.0.1:11435/api/embeddings",
        "http://127.0.0.1:11435/api/chat",
    ]
    assert requests[0].read() == (
        b'{"model":"mxbai-embed-large","prompt":"triple hybrid rag readiness probe"}'
    )
    assert b'"stream":false' in requests[1].read()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["openai_compatible", "ollama", "anthropic"])
@pytest.mark.parametrize(
    "status,content",
    [(200, "ok"), (400, "ok"), (404, "ok"), (200, {"error": "unavailable"}), (200, "")],
)
async def test_llm_probe_requires_successful_text_generation(
    provider_name: str, status: int, content: Any
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if provider_name == "ollama":
            payload = {"message": {"content": content}}
        elif provider_name == "anthropic":
            payload = {"content": [{"type": "text", "text": content}]}
        else:
            payload = {"choices": [{"message": {"content": content}}]}
        return httpx.Response(status, json=payload)

    async with _mock_client(httpx.MockTransport(handler)) as client:
        result = await probe_provider_readiness(
            client=client,
            provider_kind="llm",
            provider_name=provider_name,
            endpoint_url="https://provider.example/v1",
            model="configured-model",
            headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
            if provider_name == "anthropic"
            else None,
        )
    assert result["ready"] is (status == 200 and content == "ok")
    assert len(requests) == 1 and requests[0].method == "POST"
    if provider_name == "anthropic":
        assert requests[0].url.path == "/v1/messages"
        assert requests[0].headers["x-api-key"] == "test-key"
    assert "unavailable" not in str(result)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_ollama_readiness_probe_opt_in() -> None:
    if os.environ.get("THR_RUN_LIVE_PROVIDER_READINESS") != "1":
        pytest.skip("set THR_RUN_LIVE_PROVIDER_READINESS=1 for local Ollama readiness probe")
    endpoint = os.environ.get("THR_OLLAMA_BASE_URL", "http://127.0.0.1:11435")
    embed_model = os.environ.get("THR_OLLAMA_EMBED_MODEL", "mxbai-embed-large:latest")
    llm_model = os.environ.get("THR_OLLAMA_LLM_MODEL", "qwen2.5:1.5b")

    async with httpx.AsyncClient(timeout=30.0) as client:
        embedding = await probe_provider_readiness(
            client=client,
            provider_kind="embedding",
            provider_name="ollama",
            endpoint_url=endpoint,
            model=embed_model,
        )
        llm = await probe_provider_readiness(
            client=client,
            provider_kind="llm",
            provider_name="ollama",
            endpoint_url=endpoint,
            model=llm_model,
        )

    assert embedding["ready"] is True, embedding
    assert embedding.get("observed_dimensions", 0) > 0
    assert llm["ready"] is True, llm
