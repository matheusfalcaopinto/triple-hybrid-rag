from __future__ import annotations

import sys
from types import ModuleType
from typing import Any, cast

import pytest

import triple_hybrid_rag.providers as providers


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeHTTPAsyncClient:
    requests: list[dict[str, Any]] = []
    responses: list[FakeHTTPResponse] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def __aenter__(self) -> FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def post(self, url: str, **kwargs: Any) -> FakeHTTPResponse:
        self.requests.append({"url": url, "kwargs": kwargs, "client": self.kwargs})
        return self.responses.pop(0)


def _provider(monkeypatch: pytest.MonkeyPatch) -> providers.OpenAICompatibleLLMProvider:
    fake_httpx = ModuleType("httpx")
    fake_httpx.AsyncClient = FakeHTTPAsyncClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    registry = providers.build_default_provider_registry()
    config = cast(
        providers.RAGConfig,
        cast(Any, providers.RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            openai_base_url="https://api.example.invalid/v1",
            openai_model="unit-chat",
            openai_api_key="unit-key",
            rag_runtime_provider_timeout_ms=2000,
        ),
    )
    return providers.OpenAICompatibleLLMProvider(
        config,
        registry.capabilities_for(providers.FACTORY_LLM, "openai"),
    )


@pytest.mark.asyncio
async def test_openai_compatible_generate_with_usage_sets_limit_and_parses_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "model": "unit-chat",
                "choices": [{"message": {"content": "bounded answer"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            }
        )
    ]
    provider = _provider(monkeypatch)

    result = await provider.generate_with_usage(
        "hello", tenant_id="tenant-a", context=("system",), max_output_tokens=16
    )

    assert result.text == "bounded answer"
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 4
    assert result.usage.total_tokens == 15
    assert result.usage.provider == "openai"
    payload = FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]
    assert payload["max_tokens"] == 16
    assert payload["metadata"] == {"tenant_id": "tenant-a"}


@pytest.mark.asyncio
async def test_openai_compatible_generate_with_usage_accepts_json_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse(
            {
                "model": "unit-chat",
                "choices": [{"message": {"content": '{"answer":"bounded"}'}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            }
        )
    ]
    provider = _provider(monkeypatch)

    result = await provider.generate_with_usage(
        "hello",
        tenant_id="tenant-a",
        max_output_tokens=16,
        json_schema=schema,
    )

    assert result.text == '{"answer":"bounded"}'
    payload = FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_output",
            "strict": True,
            "schema": schema,
        },
    }


@pytest.mark.asyncio
async def test_openai_compatible_generate_with_usage_requires_backend_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"choices": [{"message": {"content": "missing usage"}}]})
    ]
    provider = _provider(monkeypatch)

    with pytest.raises(ValueError, match="must include usage"):
        await provider.generate_with_usage("hello", tenant_id="tenant-a", max_output_tokens=16)


@pytest.mark.asyncio
async def test_openai_compatible_public_generate_keeps_legacy_payload_without_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeHTTPResponse({"choices": [{"message": {"content": "legacy answer"}}]})
    ]
    provider = _provider(monkeypatch)

    answer = await provider.generate("hello", tenant_id="tenant-a")

    assert answer == "legacy answer"
    payload = cast(dict[str, Any], FakeHTTPAsyncClient.requests[0]["kwargs"]["json"])
    assert "max_tokens" not in payload
