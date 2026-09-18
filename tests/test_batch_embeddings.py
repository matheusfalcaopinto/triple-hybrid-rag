"""Deterministic batch-vs-single embedding endpoint tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig


def _load_module(module_name: str, relative_path: str) -> ModuleType:
    module_path = Path(__file__).parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_jina_module() -> ModuleType:
    module_key = "triple_hybrid_rag.core.rate_limiter"
    previous_rate_limiter_module = sys.modules.get(module_key)
    rate_limiter_module = ModuleType("triple_hybrid_rag.core.rate_limiter")

    class RateLimiter:
        def __init__(self, rpm_limit: int, tpm_limit: int) -> None:
            self.rpm_limit = rpm_limit
            self.tpm_limit = tpm_limit
            self.tokens = 0

        async def acquire(self, tokens: int = 0) -> None:
            self.tokens = tokens

    rate_limiter_module.__dict__["RateLimiter"] = RateLimiter
    sys.modules[module_key] = rate_limiter_module
    try:
        return _load_module(
            "test_batch_jina_embedder_module",
            "src/triple_hybrid_rag/core/jina_embedder.py",
        )
    finally:
        if previous_rate_limiter_module is None:
            sys.modules.pop(module_key, None)
        else:
            sys.modules[module_key] = previous_rate_limiter_module


embedder_module = _load_module(
    "test_batch_local_embedder_module",
    "src/triple_hybrid_rag/core/embedder.py",
)
jina_module = _load_jina_module()
local_vrag_module = _load_module(
    "test_batch_local_vrag_embedder_module",
    "src/triple_hybrid_rag/core/local_vrag_embedder.py",
)

MultimodalEmbedder = vars(embedder_module)["MultimodalEmbedder"]
JinaEmbedder = vars(jina_module)["JinaEmbedder"]
LocalVisualRAGEmbedder = vars(local_vrag_module)["LocalVisualRAGEmbedder"]


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeHTTPClient:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads
        self.calls: list[dict[str, Any]] = []

    async def post(self, url: str, **kwargs: Any) -> FakeHTTPResponse:
        self.calls.append({"url": url, **kwargs})
        return FakeHTTPResponse(self.payloads.pop(0))


class FakeAioHTTPResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.payload = payload
        self.status = status

    async def __aenter__(self) -> FakeAioHTTPResponse:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return self.payload

    async def text(self) -> str:
        return "forced failure"


class FakeAioHTTPSession:
    def __init__(self, responses: list[FakeAioHTTPResponse]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def post(self, url: str, **kwargs: Any) -> FakeAioHTTPResponse:
        self.calls.append({"url": url, **kwargs})
        return self.responses.pop(0)


def _core_config(batch_size: int) -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_embed_api_base="https://provider.example/v1",
        rag_embed_batch_size=batch_size,
        rag_embed_dim_store=4,
        rag_matryoshka_embeddings=False,
    )


@pytest.mark.asyncio
async def test_core_embedder_uses_batch_endpoint_when_batch_size_gt_one() -> None:
    embedder = MultimodalEmbedder(_core_config(batch_size=2))
    client = FakeHTTPClient(
        [
            {
                "data": [
                    {"index": 1, "embedding": [2.0, 0.0, 0.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                ]
            }
        ]
    )

    async def get_client() -> FakeHTTPClient:
        return client

    embedder._get_client = get_client

    result = await embedder.embed_texts(["alpha", "beta"], normalize=False)

    assert client.calls[0]["url"] == "https://provider.example/v1/embeddings/batch"
    assert client.calls[0]["json"]["input"] == ["alpha", "beta"]
    assert result == [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_core_embedder_uses_single_endpoint_when_batch_size_lte_one() -> None:
    embedder = MultimodalEmbedder(_core_config(batch_size=1))
    client = FakeHTTPClient(
        [
            {"data": [{"embedding": [1.0, 0.0, 0.0, 0.0]}]},
            {"data": [{"embedding": [2.0, 0.0, 0.0, 0.0]}]},
        ]
    )

    async def get_client() -> FakeHTTPClient:
        return client

    embedder._get_client = get_client

    result = await embedder.embed_texts(["alpha", "beta"], normalize=False)

    assert [call["url"] for call in client.calls] == [
        "https://provider.example/v1/embeddings",
        "https://provider.example/v1/embeddings",
    ]
    assert [call["json"]["input"] for call in client.calls] == ["alpha", "beta"]
    assert result == [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_core_embedder_returns_zero_vectors_on_partial_provider_response() -> None:
    embedder = MultimodalEmbedder(_core_config(batch_size=2))
    client = FakeHTTPClient([{"data": [{"embedding": [1.0, 0.0, 0.0, 0.0]}]}])

    async def get_client() -> FakeHTTPClient:
        return client

    embedder._get_client = get_client

    result = await embedder.embed_texts(["alpha", "beta"], normalize=False)

    assert result == [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_jina_embedder_uses_rag_batch_size_for_batch_endpoint() -> None:
    embedder = JinaEmbedder(
        RAGConfig(
            _env_file=None,
            jina_api_key="test-key",
            jina_api_base="https://api.jina.ai/v1",
            jina_embed_dimensions=4,
            jina_embed_batch_size=100,
            rag_embed_batch_size=2,
        )
    )
    client = FakeHTTPClient(
        [
            {
                "data": [
                    {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                    {"index": 1, "embedding": [2.0, 0.0, 0.0, 0.0]},
                ]
            }
        ]
    )

    async def get_client() -> FakeHTTPClient:
        return client

    embedder._get_client = get_client

    result = await embedder.embed_texts(["alpha", "beta"], normalize=False)

    assert client.calls[0]["url"] == "https://api.jina.ai/v1/embeddings"
    assert client.calls[0]["json"]["input"] == [{"text": "alpha"}, {"text": "beta"}]
    assert result == [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_jina_embedder_uses_single_endpoint_when_rag_batch_size_lte_one() -> None:
    embedder = JinaEmbedder(
        RAGConfig(
            _env_file=None,
            jina_api_key="test-key",
            jina_api_base="https://api.jina.ai/v1",
            jina_embed_dimensions=4,
            rag_embed_batch_size=0,
        )
    )
    client = FakeHTTPClient([{"data": [{"embedding": [1.0, 0.0, 0.0, 0.0]}]}])

    async def get_client() -> FakeHTTPClient:
        return client

    embedder._get_client = get_client

    result = await embedder.embed_texts(["alpha"], normalize=False)

    assert client.calls[0]["url"] == "https://api.jina.ai/v1/embeddings"
    assert client.calls[0]["json"]["input"] == [{"text": "alpha"}]
    assert result == [[1.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_local_vrag_embedder_uses_json_embeddings_endpoint_for_batch_and_single() -> None:
    batch_embedder = LocalVisualRAGEmbedder(
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            local_vrag_api_base="https://localhost:9443",
            rag_embed_api_base="https://localhost:9443",
            rag_embed_model="legacy-local-embed",
            rag_embed_batch_size=2,
            rag_embed_dim_model=4,
            rag_embed_dim_store=4,
        )
    )
    batch_session = FakeAioHTTPSession(
        [
            FakeAioHTTPResponse(
                {
                    "data": [
                        {"index": 1, "embedding": [2.0, 0.0, 0.0, 0.0]},
                        {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                    ]
                }
            )
        ]
    )

    async def get_batch_session() -> FakeAioHTTPSession:
        return batch_session

    batch_embedder._get_session = get_batch_session
    batch_result = await batch_embedder.embed_texts(["alpha", "beta"], normalize=False)

    single_embedder = LocalVisualRAGEmbedder(
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            local_vrag_api_base="https://localhost:9443",
            rag_embed_api_base="https://localhost:9443",
            rag_embed_model="legacy-local-embed",
            rag_embed_batch_size=1,
            rag_embed_dim_model=4,
            rag_embed_dim_store=4,
        )
    )
    single_session = FakeAioHTTPSession([FakeAioHTTPResponse({"embedding": [3.0, 0.0, 0.0, 0.0]})])

    async def get_single_session() -> FakeAioHTTPSession:
        return single_session

    single_embedder._get_session = get_single_session
    single_result = await single_embedder.embed_texts(["gamma"], normalize=False)

    assert batch_session.calls[0]["url"] == "https://localhost:9443/v1/embeddings"
    assert batch_session.calls[0]["json"]["input"] == ["alpha", "beta"]
    assert batch_result == [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]
    assert single_session.calls[0]["url"] == "https://localhost:9443/v1/embeddings"
    assert single_session.calls[0]["json"]["input"] == ["gamma"]
    assert single_result == [[3.0, 0.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_empty_input_returns_empty_for_all_text_embedders() -> None:
    core_embedder = MultimodalEmbedder(_core_config(batch_size=2))
    jina_embedder = JinaEmbedder(
        RAGConfig(_env_file=None, jina_api_key="test-key", jina_embed_dimensions=4)
    )
    local_vrag_embedder = LocalVisualRAGEmbedder(
        RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_embed_model="legacy-local-embed",
            rag_embed_dim_model=4,
            rag_embed_dim_store=4,
        )
    )

    assert await core_embedder.embed_texts([]) == []
    assert await jina_embedder.embed_texts([]) == []
    assert await local_vrag_embedder.embed_texts([]) == []
