"""Tests for MultimodalEmbedder module."""

from __future__ import annotations

import json

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.embedder import MultimodalEmbedder


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["local", "ollama", "jina", "local_vrag"])
async def test_query_embedding_propagates_errors_and_rejects_empty_vectors(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    from unittest.mock import AsyncMock

    from triple_hybrid_rag.core.embedder import get_embedder

    embedder = get_embedder(RAGConfig(_env_file=None, rag_embed_provider=provider))
    call = AsyncMock(side_effect=RuntimeError("provider unavailable"))
    monkeypatch.setattr(embedder, "embed_texts", call)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await embedder.embed_query("query")
    query_options = {
        "jina": {"task": embedder.task_query, "normalize": True} if provider == "jina" else {},
        "local_vrag": {"is_query": True, "normalize": True},
    }.get(provider, {})
    call.assert_awaited_once_with(["query"], raise_on_error=True, **query_options)
    call.side_effect = None
    for invalid in (
        [],
        [[]],
        [[0.0, 0.0]],
        [[1.0], [2.0]],
        [[float("nan")]],
        [[float("inf")]],
        [[True]],
        [["1"]],
    ):
        call.return_value = invalid
        with pytest.raises(ValueError, match="one nonzero vector"):
            await embedder.embed_query("query")
    await embedder.close()


def test_truncate_embedding_applies_matryoshka() -> None:
    config = RAGConfig(
        rag_matryoshka_embeddings=True,
        rag_embed_dim_store=4,
    )
    embedder = MultimodalEmbedder(config)

    embedding = [1.0, 0.0, 0.0, 0.0, 999.0, 999.0]
    truncated = embedder._truncate_embedding(embedding)

    assert len(truncated) == 4
    # Should be normalized, first value is 1 after normalize
    assert truncated[0] == pytest.approx(1.0, rel=1e-3)


def test_truncate_embedding_skips_when_disabled() -> None:
    config = RAGConfig(
        rag_matryoshka_embeddings=False,
        rag_embed_dim_store=4,
    )
    embedder = MultimodalEmbedder(config)

    embedding = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    result = embedder._truncate_embedding(embedding)

    assert result == embedding  # Unchanged


@pytest.mark.asyncio
async def test_embed_texts_returns_zero_embeddings_on_api_failure() -> None:
    config = RAGConfig(
        rag_embed_api_base="http://bad-url:9999/v1",
        rag_embed_dim_store=4,
    )
    embedder = MultimodalEmbedder(config)

    result = await embedder.embed_texts(["hello", "world"])

    assert len(result) == 2
    assert result[0] == [0.0] * 4
    assert result[1] == [0.0] * 4


@pytest.mark.asyncio
async def test_embed_texts_empty_input_returns_empty() -> None:
    config = RAGConfig()
    embedder = MultimodalEmbedder(config)

    result = await embedder.embed_texts([])

    assert result == []


class _FakeOllamaAdapter:
    def __init__(self, *, vectors=None, exc: Exception | None = None) -> None:
        self.embed_model = "ollama-embed-test"
        self.vectors = vectors or [[3.0, 4.0, 0.0]]
        self.exc = exc
        self.calls: list[list[str]] = []
        self.closed = False

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if self.exc is not None:
            raise self.exc
        return self.vectors

    async def close(self) -> None:
        self.closed = True


def test_factory_function_returns_ollama_embedder() -> None:
    from triple_hybrid_rag.core.embedder import OllamaEmbedder, get_embedder

    config = RAGConfig(
        _env_file=None,
        rag_embed_provider="ollama",
        rag_ollama_embed_model="nomic-test",
    )

    embedder = get_embedder(config)

    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.provider == "ollama"
    assert embedder.model == "nomic-test"


@pytest.mark.parametrize("provider", ["local", "openai", "openai-compatible", "openai_compatible"])
def test_factory_function_returns_openai_compatible_embedder_aliases(provider: str) -> None:
    from triple_hybrid_rag.core.embedder import MultimodalEmbedder, get_embedder

    embedder = get_embedder(RAGConfig(_env_file=None, rag_embed_provider=provider))

    assert isinstance(embedder, MultimodalEmbedder)


def test_factory_function_rejects_unknown_embed_provider() -> None:
    from triple_hybrid_rag.core.embedder import get_embedder

    with pytest.raises(ValueError, match="Unsupported embedding provider 'mystery'"):
        get_embedder(RAGConfig(_env_file=None, rag_embed_provider="mystery"))


@pytest.mark.asyncio
async def test_ollama_embedder_uses_native_ollama_adapter_and_normalizes() -> None:
    from triple_hybrid_rag.core.embedder import OllamaEmbedder

    adapter = _FakeOllamaAdapter(vectors=[[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    embedder = OllamaEmbedder(RAGConfig(_env_file=None, rag_embed_dim_store=3), adapter=adapter)

    vectors = await embedder.embed_texts(["alpha", "beta"])

    assert adapter.calls == [["alpha", "beta"]]
    assert vectors == [pytest.approx([0.6, 0.8, 0.0]), pytest.approx([0.0, 0.0, 1.0])]


@pytest.mark.asyncio
async def test_ollama_embedder_propagates_failure_when_ingestor_requests_raise() -> None:
    from triple_hybrid_rag.core.embedder import OllamaEmbedder

    adapter = _FakeOllamaAdapter(exc=RuntimeError("ollama down"))
    embedder = OllamaEmbedder(RAGConfig(_env_file=None, rag_embed_dim_store=3), adapter=adapter)

    with pytest.raises(RuntimeError, match="ollama down"):
        await embedder.embed_texts(["alpha"], raise_on_error=True)


@pytest.mark.asyncio
async def test_ollama_embedder_returns_zero_vectors_without_raise_on_error() -> None:
    from triple_hybrid_rag.core.embedder import OllamaEmbedder

    adapter = _FakeOllamaAdapter(exc=RuntimeError("ollama down"))
    embedder = OllamaEmbedder(RAGConfig(_env_file=None, rag_embed_dim_store=3), adapter=adapter)

    assert await embedder.embed_texts(["alpha", "beta"]) == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_posts_configured_model_and_endpoint() -> None:
    import httpx

    from triple_hybrid_rag.core.embedder import MultimodalEmbedder

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content.decode())
        assert payload == {
            "model": "openai-compatible-embed",
            "input": "alpha",
            "encoding_format": "float",
        }
        return httpx.Response(200, json={"data": [{"embedding": [3.0, 4.0, 0.0]}]})

    config = RAGConfig(
        _env_file=None,
        rag_embed_provider="openai-compatible",
        rag_embed_api_base="http://local-provider.test/v1",
        rag_embed_model="openai-compatible-embed",
        rag_embed_batch_size=1,
        rag_embed_dim_store=3,
        rag_matryoshka_embeddings=False,
    )
    embedder = MultimodalEmbedder(config)
    embedder._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    try:
        vectors = await embedder.embed_texts(["alpha"])
    finally:
        await embedder.close()

    assert str(requests[0].url) == "http://local-provider.test/v1/embeddings"
    assert vectors == [pytest.approx([0.6, 0.8, 0.0])]


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


class _FakeHTTPAsyncClient:
    responses: list[_FakeHTTPResponse] = []
    requests: list[dict[str, object]] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> _FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def post(self, url: str, **kwargs: object) -> _FakeHTTPResponse:
        self.requests.append({"url": url, "kwargs": kwargs, "client": self.kwargs})
        return self.responses.pop(0)


@pytest.mark.asyncio
async def test_ollama_embedder_posts_native_http_request_with_configured_model() -> None:
    from triple_hybrid_rag.core.embedder import OllamaEmbedder
    from triple_hybrid_rag.core.ollama_adapter import OllamaAdapter

    _FakeHTTPAsyncClient.requests = []
    _FakeHTTPAsyncClient.responses = [_FakeHTTPResponse({"embedding": [3.0, 4.0, 0.0]})]
    config = RAGConfig(
        _env_file=None,
        rag_embed_provider="ollama",
        rag_ollama_base_url="http://127.0.0.1:11435",
        rag_ollama_embed_model="nomic-contract",
        rag_ollama_timeout=1.25,
        rag_embed_dim_store=3,
    )
    adapter = OllamaAdapter(config, http_client_factory=_FakeHTTPAsyncClient)
    embedder = OllamaEmbedder(config, adapter=adapter)

    vectors = await embedder.embed_texts(["alpha"], raise_on_error=True)

    assert vectors == [pytest.approx([0.6, 0.8, 0.0])]
    assert _FakeHTTPAsyncClient.requests == [
        {
            "url": "http://127.0.0.1:11435/api/embeddings",
            "kwargs": {"json": {"model": "nomic-contract", "prompt": "alpha"}},
            "client": {"timeout": 1.25},
        }
    ]
