from __future__ import annotations

from typing import Any, cast

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.ollama_adapter import OllamaAdapter, OllamaAdapterError


class FakeStreamResponse:
    def __init__(
        self,
        lines: list[str],
        *,
        status_error: Exception | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self.lines = lines
        self.status_error = status_error
        self.stream_error = stream_error
        self.exited = False

    async def __aenter__(self) -> FakeStreamResponse:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        self.exited = True

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    async def aiter_lines(self):
        for index, line in enumerate(self.lines):
            yield line
            if self.stream_error is not None and index == 0:
                raise self.stream_error


class FakeHTTPAsyncClient:
    responses: list[FakeStreamResponse] = []
    requests: list[dict[str, Any]] = []
    instances: list[FakeHTTPAsyncClient] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.instances.append(self)

    async def __aenter__(self) -> FakeHTTPAsyncClient:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        self.closed = True

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStreamResponse:
        self.requests.append(
            {"method": method, "url": url, "kwargs": kwargs, "client": self.kwargs}
        )
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def reset_fake_client() -> None:
    FakeHTTPAsyncClient.responses = []
    FakeHTTPAsyncClient.requests = []
    FakeHTTPAsyncClient.instances = []


def _config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_ollama_base_url": "http://127.0.0.1:11434",
        "rag_ollama_model": "llama-local",
        "rag_ollama_embed_model": "embed-local",
        "rag_ollama_timeout": 2.5,
        "rag_embed_dim_store": 3,
    }
    values.update(overrides)
    return cast(RAGConfig, cast(Any, RAGConfig)(**values))


def _adapter() -> Any:
    return OllamaAdapter(_config(), http_client_factory=FakeHTTPAsyncClient)


@pytest.mark.asyncio
async def test_ollama_stream_generate_posts_native_chat_payload_and_yields_content() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                '{"model":"llama-local","message":{"role":"assistant","content":"Alpha "},"done":false}',
                '{"model":"llama-local","message":{"role":"assistant","content":"Beta"},"done":false}',
                '{"model":"llama-local","message":{"role":"assistant","content":" final"},"done":true,"done_reason":"stop","eval_count":2}',
            ]
        )
    ]
    adapter = _adapter()

    stream = await adapter.stream_generate(
        "hello", tenant_id="tenant-a", context=("system",), max_output_tokens=11
    )
    tokens = [token async for token in stream]

    assert tokens == ["Alpha ", "Beta", " final"]
    assert FakeHTTPAsyncClient.requests == [
        {
            "method": "POST",
            "url": "http://127.0.0.1:11434/api/chat",
            "kwargs": {
                "json": {
                    "model": "llama-local",
                    "messages": [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "hello"},
                    ],
                    "stream": True,
                    "options": {"num_predict": 11},
                }
            },
            "client": {"timeout": 2.5},
        }
    ]


@pytest.mark.asyncio
async def test_ollama_stream_generate_accepts_query_alias() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                '{"message":{"role":"assistant","content":"Alias"},"done":false}',
                '{"done":true}',
            ]
        )
    ]
    adapter = _adapter()

    stream = await adapter.stream_generate(query="hello", tenant_id="tenant-a")
    tokens = [token async for token in stream]

    assert tokens == ["Alias"]
    payload = FakeHTTPAsyncClient.requests[0]["kwargs"]["json"]
    assert payload["messages"][-1] == {"role": "user", "content": "hello"}
    assert "options" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"tenant_id": "tenant-a"}, "prompt or query is required"),
        ({"prompt": "hello", "query": "different", "tenant_id": "tenant-a"}, "must match"),
        ({"prompt": "hello", "tenant_id": ""}, "tenant_id is required"),
        ({"prompt": "hello", "tenant_id": "tenant-a", "max_output_tokens": 0}, "positive integer"),
        (
            {"prompt": "hello", "tenant_id": "tenant-a", "max_output_tokens": True},
            "positive integer",
        ),
    ],
)
async def test_ollama_stream_generate_rejects_invalid_arguments(
    kwargs: dict[str, Any], match: str
) -> None:
    adapter = _adapter()

    with pytest.raises(OllamaAdapterError, match=match):
        await adapter.stream_generate(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "line,match",
    [
        ("not-json", "malformed Ollama stream chunk"),
        ("[]", "must be an object"),
        ('{"message":{"content":"missing done"}}', "done must be a boolean"),
        ('{"message":{"content":"wrong done"},"done":"false"}', "done must be a boolean"),
        ('{"message":[],"done":false}', "message must be an object"),
        ('{"message":{"role":"assistant"},"done":false}', "content is required"),
        ('{"message":{"content":null},"done":false}', "content must be a string"),
        ('{"message":{"content":null},"done":true}', "content must be a string"),
        ('{"message":{"content":{}},"done":false}', "content must be a string"),
        ('{"error":"boom","done":false}', "returned an error"),
    ],
)
async def test_ollama_stream_generate_rejects_malformed_or_error_chunks(
    line: str, match: str
) -> None:
    FakeHTTPAsyncClient.responses = [FakeStreamResponse([line])]
    adapter = _adapter()

    with pytest.raises(OllamaAdapterError, match=match):
        stream = await adapter.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass


@pytest.mark.asyncio
async def test_ollama_stream_generate_rejects_truncated_stream() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(['{"message":{"role":"assistant","content":"partial"},"done":false}'])
    ]
    adapter = _adapter()

    with pytest.raises(OllamaAdapterError, match="ended before done=true"):
        stream = await adapter.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass


@pytest.mark.asyncio
async def test_ollama_stream_generate_yields_terminal_content_before_done() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse(
            [
                '{"message":{"role":"assistant","content":"body"},"done":false}',
                '{"message":{"role":"assistant","content":" tail"},"done":true}',
            ]
        )
    ]
    adapter = _adapter()

    stream = await adapter.stream_generate("hello", tenant_id="tenant-a")
    tokens = [token async for token in stream]

    assert tokens == ["body", " tail"]


@pytest.mark.asyncio
async def test_ollama_stream_generate_reports_http_status_without_fallback() -> None:
    FakeHTTPAsyncClient.responses = [
        FakeStreamResponse([], status_error=RuntimeError("HTTP 503 secret-token"))
    ]
    adapter = _adapter()

    with pytest.raises(OllamaAdapterError, match="HTTP error") as excinfo:
        stream = await adapter.stream_generate("hello", tenant_id="tenant-a")
        async for _token in stream:
            pass
    assert "secret-token" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_ollama_stream_generate_reports_disconnect_after_first_token_without_retry() -> None:
    response = FakeStreamResponse(
        ['{"message":{"role":"assistant","content":"first"},"done":false}'],
        stream_error=OSError("socket closed secret-token"),
    )
    FakeHTTPAsyncClient.responses = [response]
    adapter = _adapter()

    stream = await adapter.stream_generate("hello", tenant_id="tenant-a")
    assert await anext(stream) == "first"
    with pytest.raises(OllamaAdapterError, match="stream failed") as excinfo:
        await anext(stream)

    assert len(FakeHTTPAsyncClient.requests) == 1
    assert response.exited is True
    assert FakeHTTPAsyncClient.instances[-1].closed is True
    assert "secret-token" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_ollama_stream_generate_cancellation_closes_response_and_client() -> None:
    response = FakeStreamResponse(
        [
            '{"message":{"role":"assistant","content":"first"},"done":false}',
            '{"message":{"role":"assistant","content":"second"},"done":false}',
            '{"done":true}',
        ]
    )
    FakeHTTPAsyncClient.responses = [response]
    adapter = _adapter()

    stream = await adapter.stream_generate("hello", tenant_id="tenant-a")
    assert await anext(stream) == "first"
    await stream.aclose()

    assert response.exited is True
    assert FakeHTTPAsyncClient.instances[-1].closed is True
