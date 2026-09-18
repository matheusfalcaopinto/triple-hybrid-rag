from __future__ import annotations

import asyncio
import sys
from types import ModuleType
from typing import Any, cast

import pytest

import triple_hybrid_rag.providers as providers


class FakeStreamResponse:
    def __init__(self, lines: list[str], *, status_error: Exception | None = None) -> None:
        self.lines = lines
        self.status_error = status_error
        self.entered = False
        self.exited = False
        self.exit_exc_type: object | None = None

    async def __aenter__(self) -> FakeStreamResponse:
        self.entered = True
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.exited = True
        self.exit_exc_type = exc_type

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    async def aiter_lines(self) -> Any:
        for line in self.lines:
            await asyncio.sleep(0)
            yield line


class FakeHTTPAsyncClient:
    requests: list[dict[str, Any]] = []
    responses: list[FakeStreamResponse] = []
    instances: list[FakeHTTPAsyncClient] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.__class__.instances.append(self)

    async def __aenter__(self) -> FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.closed = True

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        self.requests.append(
            {"method": method, "url": url, "kwargs": kwargs, "client": self.kwargs}
        )
        return self.responses.pop(0)


def _provider(monkeypatch: pytest.MonkeyPatch) -> providers.OpenAICompatibleLLMProvider:
    fake_httpx = ModuleType("httpx")
    fake_httpx.AsyncClient = FakeHTTPAsyncClient  # type: ignore[attr-defined]
    fake_httpx.HTTPStatusError = RuntimeError  # type: ignore[attr-defined]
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
async def test_stream_payload_omits_metadata_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local OpenAI-compatible servers reject unknown fields; metadata is opt-in."""

    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                'data: {"choices":[{"delta":{"content":"ok"},"index":0,"finish_reason":"stop"}]}',
                "data: [DONE]",
            ]
        )
    ]
    provider = _provider(monkeypatch)
    provider.send_metadata = False

    stream = await provider.stream_generate("hello", tenant_id="tenant-a")

    assert [token async for token in stream] == ["ok"]
    payload = FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]
    assert "metadata" not in payload


@pytest.mark.asyncio
async def test_stream_strips_qwen_reasoning_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                'data: {"choices":[{"delta":{"content":"<think>rascunho "},"index":0,"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"interno</think>"},"index":0,"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"Resposta final"},"index":0,"finish_reason":"stop"}]}',
                "data: [DONE]",
            ]
        )
    ]
    provider = _provider(monkeypatch)
    provider.reasoning_format = "qwen3"

    stream = await provider.stream_generate("hello", tenant_id="tenant-a")
    tokens = [token async for token in stream]

    assert tokens == ["Resposta final"]


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_sends_stream_payload_and_yields_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                'data: {"choices":[{"delta":{"role":"assistant"},"index":0,"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"Alpha "},"index":0,"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"Beta"},"index":0,"finish_reason":"stop"}]}',
                'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}',
                "data: [DONE]",
            ]
        )
    ]
    provider = _provider(monkeypatch)

    stream = await provider.stream_generate(
        "hello", tenant_id="tenant-a", context=("system",), max_output_tokens=9
    )
    tokens = [token async for token in stream]

    assert tokens == ["Alpha ", "Beta"]
    request = FakeHTTPAsyncClient.requests[0]
    assert request["method"] == "POST"
    assert request["url"] == "https://api.example.invalid/v1/chat/completions"
    assert request["client"] == {"timeout": 2.0, "verify": True}
    payload = request["kwargs"]["json"]
    assert payload["stream"] is True
    assert payload["model"] == "unit-chat"
    assert payload["max_tokens"] == 9
    assert payload["metadata"] == {"tenant_id": "tenant-a"}
    assert payload["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "hello"},
    ]
    assert request["kwargs"]["headers"]["Authorization"] == "Bearer unit-key"


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_accepts_query_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                'data: {"choices":[{"delta":{"content":"Alias"},"index":0,"finish_reason":"stop"}]}',
                "data: [DONE]",
            ]
        )
    ]
    provider = _provider(monkeypatch)

    stream = await provider.stream_generate(query="hello", tenant_id="tenant-a")
    tokens = [token async for token in stream]

    assert tokens == ["Alias"]
    assert FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]["messages"][-1] == {
        "role": "user",
        "content": "hello",
    }


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_rejects_missing_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(monkeypatch)

    with pytest.raises(ValueError, match="prompt or query is required"):
        await provider.stream_generate(tenant_id="tenant-a")


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_rejects_missing_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(monkeypatch)

    with pytest.raises(ValueError, match="tenant_id is required"):
        await provider.stream_generate("hello", tenant_id="")


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_rejects_malformed_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [FakeStreamResponse(["data: not-json"])]
    provider = _provider(monkeypatch)

    with pytest.raises(ValueError, match="malformed OpenAI-compatible stream chunk"):
        stream = await provider.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_rejects_error_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(['data: {"error":{"message":"private document text"}}'])
    ]
    provider = _provider(monkeypatch)

    with pytest.raises(ValueError, match="reported a provider error") as caught:
        stream = await provider.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass
    assert "private document text" not in str(caught.value)


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_rejects_truncated_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            ['data: {"choices":[{"delta":{"content":"partial"},"index":0,"finish_reason":null}]}']
        )
    ]
    provider = _provider(monkeypatch)

    with pytest.raises(ValueError, match="ended before terminal marker"):
        stream = await provider.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_propagates_http_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.responses = [FakeStreamResponse([], status_error=RuntimeError("HTTP 503"))]
    provider = _provider(monkeypatch)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        stream = await provider.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass


@pytest.mark.asyncio
async def test_openai_compatible_stream_generate_cancellation_closes_response_and_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHTTPAsyncClient.requests = []
    response = FakeStreamResponse(
        [
            'data: {"choices":[{"delta":{"content":"first"},"index":0,"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"second"},"index":0,"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]
    )
    FakeHTTPAsyncClient.responses = [response]
    provider = _provider(monkeypatch)

    stream = await provider.stream_generate("hello", tenant_id="tenant-a")
    assert await anext(stream) == "first"
    await stream.aclose()

    assert response.exited is True
    assert FakeHTTPAsyncClient.instances[-1].closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [None, [], "", False])
async def test_stream_rejects_malformed_empty_delta(
    monkeypatch: pytest.MonkeyPatch, delta: Any
) -> None:
    import json

    response = FakeStreamResponse(
        ["data: " + json.dumps({"choices": [{"delta": delta}]}), "data: [DONE]"]
    )
    FakeHTTPAsyncClient.responses = [response]
    provider = _provider(monkeypatch)
    stream = await provider.stream_generate("hello", tenant_id="tenant-a")
    with pytest.raises(ValueError, match="delta must be an object"):
        await anext(stream)
    assert response.exited and FakeHTTPAsyncClient.instances[-1].closed


@pytest.mark.asyncio
@pytest.mark.parametrize("maximum", [0, -1, True, 1.2])
async def test_stream_invalid_output_limit_does_not_open_client(
    monkeypatch: pytest.MonkeyPatch, maximum: Any
) -> None:
    provider = _provider(monkeypatch)
    before = len(FakeHTTPAsyncClient.instances)
    with pytest.raises(ValueError, match="positive integer"):
        await provider.stream_generate("hello", tenant_id="tenant-a", max_output_tokens=maximum)
    assert len(FakeHTTPAsyncClient.instances) == before


@pytest.mark.asyncio
async def test_stream_task_cancellation_during_read_closes_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waiting = asyncio.Event()

    class WaitingResponse(FakeStreamResponse):
        async def aiter_lines(self) -> Any:
            waiting.set()
            await asyncio.Event().wait()
            yield "data: [DONE]"

    response = WaitingResponse([])
    FakeHTTPAsyncClient.responses = [response]
    provider = _provider(monkeypatch)
    stream = await provider.stream_generate("hello", tenant_id="tenant-a")
    task = asyncio.create_task(anext(stream))
    await asyncio.wait_for(waiting.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert response.exited and FakeHTTPAsyncClient.instances[-1].closed
    assert response.exit_exc_type is asyncio.CancelledError
