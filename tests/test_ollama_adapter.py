from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.structured_output import StructuredOutputError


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
        self.requests.append(
            {"method": "POST", "url": url, "kwargs": kwargs, "client": self.kwargs}
        )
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
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_ollama_base_url": "http://127.0.0.1:11434",
        "rag_ollama_model": "llama-local",
        "rag_ollama_embed_model": "embed-local",
        "rag_embed_dim_store": 3,
    }
    values.update(overrides)
    return cast(RAGConfig, cast(Any, RAGConfig)(**values))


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
    embedding = providers.create_embedding_provider(
        config=config, registry=registry, no_network=False
    )

    assert isinstance(llm, OllamaAdapter)
    assert cast(Any, llm).base_url == "http://127.0.0.1:11434"
    assert cast(Any, llm).model == "llama-local"
    assert cast(Any, embedding).capabilities.provider_name == "ollama"
    assert registry.capabilities_for(providers.FACTORY_EMBEDDING, "ollama").requires_network is True


def test_ollama_config_defaults_are_overrideable() -> None:
    config = _config(
        rag_ollama_base_url="http://localhost:11555",
        rag_ollama_model="custom-chat",
        rag_ollama_embed_model="custom-embed",
    )

    assert config.rag_ollama_base_url == "http://localhost:11555"
    assert config.rag_ollama_model == "custom-chat"
    assert config.rag_ollama_embed_model == "custom-embed"


@pytest.mark.asyncio
async def test_ollama_chat_rejects_structured_content() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"message": {"role": "assistant", "content": {"text": "not plain"}}})
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    with pytest.raises(OllamaAdapterError, match="must be a string"):
        await adapter.generate("What is RAG?", tenant_id="tenant-a")


@pytest.mark.asyncio
async def test_ollama_profile_factory_normalizes_v1_base_and_uses_mock_transport() -> None:
    import triple_hybrid_rag.providers as providers

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"models": [{"name": "llama-local:latest"}]})

    transport = httpx.MockTransport(handler)

    provider = providers.create_llm_provider_for_profile(
        provider_type="ollama",
        provider_name="ollama",
        model="llama-local",
        base_url="http://127.0.0.1:11434/v1",
        api_key=None,
        config=_config(),
        http_client_factory=lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs),
    )

    models = await cast(Any, provider).list_models()

    assert cast(Any, provider).base_url == "http://127.0.0.1:11434"
    assert [model["name"] for model in models] == ["llama-local:latest"]
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/api/tags"


@pytest.mark.asyncio
async def test_ollama_generate_json_schema_uses_native_format_and_validates() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "model": "llama-local",
                "message": {"role": "assistant", "content": '{"answer":"local"}'},
                "prompt_eval_count": 7,
                "eval_count": 3,
            }
        )
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    result = await adapter.generate_json_schema(
        "What is RAG?", schema, tenant_id="tenant-a", max_output_tokens=12
    )

    assert result == {"answer": "local"}
    payload = FakeHTTPAsyncClient.requests[-1]["kwargs"]["json"]
    assert payload["format"] == schema
    assert payload["options"] == {"num_predict": 12}


@pytest.mark.asyncio
async def test_ollama_generate_with_usage_accepts_json_schema_format() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "model": "llama-local",
                "message": {"role": "assistant", "content": '{"answer":"local"}'},
                "prompt_eval_count": 7,
                "eval_count": 3,
            }
        )
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    await adapter.generate_with_usage(
        "What is RAG?", tenant_id="tenant-a", max_output_tokens=12, json_schema=schema
    )

    payload = FakeHTTPAsyncClient.requests[-1]["kwargs"]["json"]
    assert payload["format"] == schema


@pytest.mark.asyncio
@pytest.mark.parametrize("bound,value", [("maxLength", "x" * 2001), ("minLength", "x")])
async def test_ollama_validates_original_length_bounds_after_grammar_normalization(
    bound: str, value: str
) -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string", bound: 2000}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"message": {"content": json.dumps({"answer": value})}})
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    with pytest.raises(StructuredOutputError):
        await adapter.generate_json_schema(
            "Return an answer", schema, tenant_id="tenant-a", max_output_tokens=1024
        )

    request_schema = FakeHTTPAsyncClient.requests[-1]["kwargs"]["json"]["format"]
    assert bound not in request_schema["properties"]["answer"]
    assert schema["properties"]["answer"][bound] == 2000


@pytest.mark.asyncio
async def test_ollama_json_schema_format_strips_large_string_repetition_limits_for_grammar() -> (
    None
):
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "maxLength": 4000},
            "short_answer": {"type": "string", "maxLength": 1999},
            "maxLength": {"type": "string", "const": "literal maxLength property"},
            "maxItems": {
                "type": "object",
                "properties": {"value": {"const": {"maxLength": 4000}}},
            },
            "claims": {
                "type": "array",
                "minItems": 0,
                "maxItems": 120,
                "items": {
                    "type": "object",
                    "required": ["confidence", "evidence_ids"],
                    "properties": {
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "evidence_ids": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 8,
                            "items": {"type": "string", "enum": ["ev-1"]},
                        },
                    },
                },
            },
        },
        "required": ["answer", "short_answer", "maxLength", "maxItems", "claims"],
        "additionalProperties": False,
    }
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "model": "llama-local",
                "message": {"role": "assistant", "content": '{"answer":"local","claims":[]}'},
                "prompt_eval_count": 7,
                "eval_count": 3,
            }
        )
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    await adapter.generate_with_usage(
        "Extract", tenant_id="tenant-a", max_output_tokens=1, json_schema=schema
    )

    payload = FakeHTTPAsyncClient.requests[-1]["kwargs"]["json"]
    request_schema = payload["format"]
    assert "maxLength" in request_schema["properties"]
    assert "maxItems" in request_schema["properties"]
    assert "maxLength" not in request_schema["properties"]["answer"]
    assert request_schema["properties"]["short_answer"]["maxLength"] == 1999
    assert request_schema["properties"]["maxLength"]["const"] == "literal maxLength property"
    assert request_schema["properties"]["maxItems"]["properties"]["value"]["const"] == {
        "maxLength": 4000
    }
    assert request_schema["properties"]["claims"]["minItems"] == 0
    assert request_schema["properties"]["claims"]["maxItems"] == 120
    claim_schema = request_schema["properties"]["claims"]["items"]
    assert claim_schema["properties"]["confidence"] == {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
    }
    assert claim_schema["properties"]["evidence_ids"]["items"]["enum"] == ["ev-1"]
    assert claim_schema["properties"]["evidence_ids"]["maxItems"] == 8
    assert schema["properties"]["answer"]["maxLength"] == 4000
    assert schema["properties"]["claims"]["maxItems"] == 120


@pytest.mark.asyncio
async def test_ollama_chat_generate_with_usage_sets_output_limit_and_parses_counts() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "model": "llama-local",
                "message": {"role": "assistant", "content": "bounded answer"},
                "prompt_eval_count": 7,
                "eval_count": 3,
            }
        )
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    result = await adapter.generate_with_usage(
        "What is RAG?", tenant_id="tenant-a", context=("Be brief",), max_output_tokens=12
    )

    assert result.text == "bounded answer"
    assert result.usage.prompt_tokens == 7
    assert result.usage.completion_tokens == 3
    assert result.usage.total_tokens == 10
    assert result.usage.provider == "ollama"
    payload = FakeHTTPAsyncClient.requests[-1]["kwargs"]["json"]
    assert payload["options"] == {"num_predict": 12}


@pytest.mark.asyncio
async def test_ollama_chat_generate_with_usage_requires_observed_usage() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"message": {"role": "assistant", "content": "missing usage"}})
    ]
    adapter = OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)

    with pytest.raises(OllamaAdapterError, match="prompt_eval_count"):
        await adapter.generate_with_usage(
            "What is RAG?", tenant_id="tenant-a", max_output_tokens=12
        )
