from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.config import RAGConfig


def _load_ollama_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "core"
        / "ollama_adapter.py"
    )
    spec = importlib.util.spec_from_file_location("ollama_adapter_for_tests", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ollama_module = _load_ollama_module()
OllamaAdapter = ollama_module.OllamaAdapter
OllamaAdapterError = ollama_module.OllamaAdapterError


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any], *, status_error: Exception | None = None) -> None:
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeHTTPAsyncClient:
    responses: list[FakeHTTPResponse] = []
    requests: list[dict[str, Any]] = []
    exception: Exception | None = None

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def post(self, url: str, **kwargs: Any) -> FakeHTTPResponse:
        self.requests.append({"method": "POST", "url": url, "kwargs": kwargs, "client": self.kwargs})
        if self.exception is not None:
            raise self.exception
        return self.responses.pop(0)

    async def get(self, url: str, **kwargs: Any) -> FakeHTTPResponse:
        self.requests.append({"method": "GET", "url": url, "kwargs": kwargs, "client": self.kwargs})
        if self.exception is not None:
            raise self.exception
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def reset_fake_client() -> None:
    FakeHTTPAsyncClient.responses = []
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.exception = None


def _config(**overrides: Any) -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_ollama_base_url="http://127.0.0.1:11434",
        rag_ollama_model="llama-local",
        rag_ollama_embed_model="embed-local",
        rag_embed_dim_store=3,
        **overrides,
    )


@pytest.mark.asyncio
async def test_ollama_chat_posts_non_streaming_chat_payload() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"message": {"role": "assistant", "content": "local answer"}})
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    answer = await adapter.generate("What is RAG?", tenant_id="tenant-a", context=("Be brief",))

    assert answer == "local answer"
    assert FakeHTTPAsyncClient.requests == [
        {
            "method": "POST",
            "url": "http://127.0.0.1:11434/api/chat",
            "kwargs": {
                "json": {
                    "model": "llama-local",
                    "messages": [
                        {"role": "system", "content": "Be brief"},
                        {"role": "user", "content": "What is RAG?"},
                    ],
                    "stream": False,
                }
            },
            "client": {"timeout": 2.5},
        }
    ]


@pytest.mark.asyncio
async def test_ollama_embeddings_preserve_dimensions_and_model() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"embedding": [0.1, 0.2, 0.3]}),
        FakeHTTPResponse({"embedding": [0.4, 0.5, 0.6]}),
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    vectors = await adapter.embed_texts(["alpha", "beta"])

    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    payloads = [request["kwargs"]["json"] for request in FakeHTTPAsyncClient.requests]
    assert payloads == [
        {"model": "embed-local", "prompt": "alpha"},
        {"model": "embed-local", "prompt": "beta"},
    ]


@pytest.mark.asyncio
async def test_ollama_embedding_dimension_mismatch_fails_clearly() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"embedding": [0.1, 0.2, 0.3]}),
        FakeHTTPResponse({"embedding": [0.4, 0.5]}),
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    with pytest.raises(OllamaAdapterError, match="dimensions changed"):
        await adapter.embed_texts(["alpha", "beta"])


@pytest.mark.asyncio
async def test_ollama_lists_models_from_tags_endpoint() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "models": [
                    {"name": "llama-local:latest", "model": "llama-local:latest"},
                    {"name": "embed-local:latest", "model": "embed-local:latest"},
                ]
            }
        )
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    models = await adapter.list_models()

    assert [model["name"] for model in models] == ["llama-local:latest", "embed-local:latest"]
    assert FakeHTTPAsyncClient.requests[0]["url"] == "http://127.0.0.1:11434/api/tags"


@pytest.mark.asyncio
async def test_ollama_unreachable_endpoint_reports_actionable_error() -> None:
    FakeHTTPAsyncClient.exception = OSError("connection refused")
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    with pytest.raises(OllamaAdapterError, match="unreachable"):
        await adapter.list_models()


@pytest.mark.asyncio
async def test_ollama_missing_embedding_payload_reports_clear_error() -> None:
    FakeHTTPAsyncClient.responses = [FakeHTTPResponse({"model": "embed-local"})]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    with pytest.raises(OllamaAdapterError, match="embedding list"):
        await adapter.embed_texts(["alpha"])


def test_ollama_provider_factory_uses_configured_adapter_without_core_package_import() -> None:
    import triple_hybrid_rag.providers as providers

    sys.modules["triple_hybrid_rag.core.ollama_adapter"] = ollama_module
    registry = providers.build_default_provider_registry()
    config = _config(rag_llm_provider="ollama", rag_embed_provider="ollama")

    llm = providers.create_llm_provider(config=config, registry=registry, no_network=False)
    embedding = providers.create_embedding_provider(config=config, registry=registry, no_network=False)

    assert isinstance(llm, OllamaAdapter)
    assert cast(Any, llm).base_url == "http://127.0.0.1:11434"
    assert cast(Any, llm).model == "llama-local"
    assert cast(Any, embedding).capabilities.provider_name == "ollama"
    assert registry.capabilities_for(providers.FACTORY_EMBEDDING, "ollama").requires_network is True


def test_ollama_config_defaults_are_overrideable() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_ollama_base_url="http://localhost:11555",
        rag_ollama_model="custom-chat",
        rag_ollama_embed_model="custom-embed",
    )

    assert config.rag_ollama_base_url == "http://localhost:11555"
    assert config.rag_ollama_model == "custom-chat"
    assert config.rag_ollama_embed_model == "custom-embed"
