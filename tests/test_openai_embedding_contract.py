"""OpenAI-compatible embedding wire contracts without external provider calls."""

import json

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.embedder import get_embedder
from triple_hybrid_rag.providers import (
    config_with_profile_overrides,
    create_embedding_provider,
)


@pytest.mark.parametrize("provider", ["openai", "openai-compatible", "openai_compatible"])
async def test_openai_embedding_batch_wire_contract(provider, monkeypatch):
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_embed_provider=provider,
        rag_embed_api_base="https://embedding.invalid/v1",
        rag_embed_api_key="synthetic-embedding-key",
        openai_api_key="synthetic-llm-key",
        rag_embed_model="synthetic-embedding",
        rag_embed_batch_size=2,
        rag_matryoshka_embeddings=False,
    )
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer synthetic-embedding-key"
        assert payload["model"] == "synthetic-embedding"
        calls.append(payload["input"])
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(index + 1), 1.0]}
                    for index in reversed(range(len(payload["input"])))
                ]
            },
        )

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs),
    )
    embedder = get_embedder(config)
    try:
        assert await embedder.embed_texts(
            ["alpha", "beta", "gamma"], normalize=False, raise_on_error=True
        ) == [[1.0, 1.0], [2.0, 1.0], [1.0, 1.0]]
        assert calls == [["alpha", "beta"], ["gamma"]]
    finally:
        await embedder.close()
    adapter = create_embedding_provider(
        provider_name=provider, config=config, tenant_id="synthetic-tenant", no_network=False
    )
    assert adapter._provider._standard_api is True
    await adapter.close()


def test_embedding_profile_preserves_llm_credentials_and_configuration():
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        openai_api_key="llm-secret",
        openai_model="llm-model",
        openai_base_url="https://llm.invalid/v1",
    )
    effective = config_with_profile_overrides(
        config,
        "embedding",
        {
            "provider_name": "openai",
            "api_key": "embedding-secret",
            "api_base": "https://embeddings.invalid/v1",
            "model": "embed-model",
            "dimensions": 128,
        },
    )
    assert effective.rag_embed_api_key == "embedding-secret"
    assert effective.rag_embed_api_base == "https://embeddings.invalid/v1"
    assert effective.rag_embed_model == "embed-model" and effective.rag_embed_dim_store == 128
    assert effective.openai_api_key == config.openai_api_key
    assert effective.openai_model == config.openai_model
    assert effective.openai_base_url == config.openai_base_url
    assert config.rag_embed_api_key == ""


@pytest.mark.parametrize(
    "invalid",
    [
        [[float("nan"), 1.0]],
        [[float("inf"), 1.0]],
        [[1.0], [1.0, 2.0]],
        [[True]],
        [["0.5"]],
        [[0.0]],
    ],
)
async def test_ollama_rejects_invalid_vectors_before_normalization(invalid):
    from unittest.mock import AsyncMock

    from triple_hybrid_rag.core.embedder import OllamaEmbedder

    embedder = OllamaEmbedder(
        RAGConfig(_env_file=None), adapter=AsyncMock(embed_texts=AsyncMock(return_value=invalid))
    )
    with pytest.raises(ValueError, match="Embedding"):
        await embedder.embed_texts(["query"] * len(invalid), raise_on_error=True)
