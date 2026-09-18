from __future__ import annotations

import base64
import json
import os
from typing import Any

import httpx
import pytest

from dashboard.backend.workforce_multimodal import WorkforceMultimodalError
from dashboard.backend.workforce_visual_provider import (
    OllamaVisualProvider,
    build_ollama_visual_provider,
    list_ollama_models,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _client_factory(handler: httpx.MockTransport) -> Any:
    def factory(*, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=handler, timeout=timeout)

    return factory


@pytest.mark.asyncio
async def test_ollama_visual_provider_posts_chat_with_image_and_strict_json() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        payload = json.loads(request.content.decode())
        captured["payload"] = payload
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {"description": "A small white fixture image", "confidence": 0.77}
                    ),
                }
            },
        )

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        timeout=4.0,
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    description = await provider.describe_image(
        PNG_BYTES,
        question="Describe the synthetic image",
        tenant_id="tenant-a",
        document_id="doc-a",
        page=2,
        mime_type="image/png",
        metadata={"image": {"source": "chunk"}},
    )

    assert captured["url"] == "http://127.0.0.1:11435/api/chat"
    payload = captured["payload"]
    assert payload["model"] == "llava:local"
    assert payload["stream"] is False
    assert payload["format"] == "json"
    assert payload["messages"][0]["role"] == "user"
    assert payload["messages"][0]["images"] == [base64.b64encode(PNG_BYTES).decode("ascii")]
    assert "Describe the synthetic image" in payload["messages"][0]["content"]
    assert description.text == "A small white fixture image"
    assert description.provider == "ollama_vision"
    assert description.model == "llava:local"
    assert description.confidence == 0.77


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "ftp://127.0.0.1:11435",
        "http://example.com:11435",
        "http://user:pass@127.0.0.1:11435",
        "http://127.0.0.1:11435?x=1",
    ],
)
def test_ollama_visual_provider_rejects_nonlocal_or_unsafe_base_url(base_url: str) -> None:
    with pytest.raises(WorkforceMultimodalError):
        OllamaVisualProvider(base_url=base_url, model="llava:local")


def test_ollama_visual_provider_requires_explicit_model() -> None:
    with pytest.raises(WorkforceMultimodalError, match="model is required"):
        OllamaVisualProvider(base_url="http://127.0.0.1:11435", model="")


@pytest.mark.asyncio
async def test_ollama_visual_provider_rejects_oversized_image_before_http() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        max_image_bytes=1,
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="image byte limit"):
        await provider.describe_image(
            PNG_BYTES,
            question="describe",
            tenant_id="tenant-a",
            document_id="doc-a",
        )

    assert calls == 0


@pytest.mark.asyncio
async def test_ollama_visual_provider_rejects_non_json_or_extra_fields() -> None:
    responses = iter(
        [
            httpx.Response(200, json={"message": {"content": "not json"}}),
            httpx.Response(
                200,
                json={"message": {"content": json.dumps({"description": "ok", "extra": True})}},
            ),
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return next(responses)

    provider = OllamaVisualProvider(
        base_url="http://localhost:11435",
        model="llava:local",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="response must be a JSON object"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )
    with pytest.raises(WorkforceMultimodalError, match="unexpected response field"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


@pytest.mark.asyncio
async def test_ollama_visual_provider_propagates_http_failures_clearly() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "busy"})

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="Ollama chat request failed"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


@pytest.mark.asyncio
async def test_list_ollama_models_uses_tags_without_inference() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        return httpx.Response(
            200,
            json={"models": [{"name": "llava:local"}, {"name": "qwen2.5vl:7b"}, {"bad": True}]},
        )

    models = await list_ollama_models(
        base_url="http://127.0.0.1:11435",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    assert seen == ["GET /api/tags"]
    assert models == ["llava:local", "qwen2.5vl:7b"]


def test_factory_signature_uses_explicit_endpoint_model_and_timeout() -> None:
    provider = build_ollama_visual_provider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        timeout=12.0,
        response_format="text",
    )

    assert provider.config.base_url == "http://127.0.0.1:11435"
    assert provider.config.model == "llava:local"
    assert provider.config.timeout == 12.0
    assert provider.config.response_format == "text"


def test_ollama_visual_provider_accepts_ipv6_loopback_base_url() -> None:
    provider = OllamaVisualProvider(base_url="http://[::1]:11435", model="llava:local")

    assert provider.config.base_url == "http://[::1]:11435"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "match"),
    [
        (json.dumps({"description": ""}), "missing description"),
        ('{"description":"ok","confidence":NaN}', "invalid confidence"),
    ],
)
async def test_ollama_visual_provider_rejects_empty_or_nonfinite_model_output(
    content: str, match: str
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": content}})

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match=match):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


@pytest.mark.asyncio
async def test_ollama_visual_provider_reports_html_http_error_without_parsing() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, content=b"<html>bad gateway</html>")

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="Ollama chat request failed"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


@pytest.mark.asyncio
async def test_ollama_visual_provider_reports_timeout_clearly() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("request timed out")

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="Ollama chat request failed"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


@pytest.mark.asyncio
async def test_ollama_visual_provider_bounds_http_response_before_json_parse() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{" + (b'"x":' + b'"' + b"a" * 256 + b'"') + b"}")

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="llava:local",
        max_http_response_bytes=32,
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="HTTP response exceeds size limit"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


@pytest.mark.asyncio
async def test_ollama_visual_provider_text_mode_accepts_explicit_plain_description() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        captured["payload"] = payload
        return httpx.Response(
            200,
            json={"message": {"content": "A tiny synthetic image with one bright pixel."}},
        )

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="moondream:1.8b",
        response_format="text",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    description = await provider.describe_image(
        PNG_BYTES, question="describe", tenant_id="t", document_id="d"
    )

    assert "format" not in captured["payload"]
    assert description.text == "A tiny synthetic image with one bright pixel."
    assert description.provider == "ollama_vision"
    assert description.model == "moondream:1.8b"
    assert description.confidence is None
    assert description.metadata["response_format"] == "text"


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["", "<html>bad gateway</html>", '{"description":"ok"}'])
async def test_ollama_visual_provider_text_mode_rejects_non_description_text(
    content: str,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": content}})

    provider = OllamaVisualProvider(
        base_url="http://127.0.0.1:11435",
        model="moondream:1.8b",
        response_format="text",
        http_client_factory=_client_factory(httpx.MockTransport(handler)),
    )

    with pytest.raises(WorkforceMultimodalError, match="visual_provider_malformed"):
        await provider.describe_image(
            PNG_BYTES, question="describe", tenant_id="t", document_id="d"
        )


def test_ollama_visual_provider_rejects_unknown_response_format() -> None:
    with pytest.raises(WorkforceMultimodalError, match="response_format"):
        OllamaVisualProvider(
            base_url="http://127.0.0.1:11435",
            model="moondream:1.8b",
            response_format="yaml",
        )


@pytest.mark.asyncio
async def test_ollama_visual_provider_live_opt_in_describes_synthetic_image() -> None:
    if os.environ.get("THR_RUN_WORKFORCE_OLLAMA_VISION_LIVE") != "1":
        pytest.skip("set THR_RUN_WORKFORCE_OLLAMA_VISION_LIVE=1 for real local Ollama vision")
    base_url = os.environ.get("THR_WORKFORCE_OLLAMA_VISUAL_BASE_URL", "").strip()
    model = os.environ.get("THR_WORKFORCE_OLLAMA_VISUAL_MODEL", "").strip()
    if not base_url or not model:
        pytest.skip("set explicit workforce visual base URL and model")
    if ":11434" in base_url:
        pytest.skip("refusing to use original Ollama endpoint 11434 for workforce vision smoke")

    response_format = os.environ.get("THR_WORKFORCE_OLLAMA_VISUAL_RESPONSE_FORMAT", "json")
    provider = OllamaVisualProvider(
        base_url=base_url, model=model, timeout=120.0, response_format=response_format
    )
    description = await provider.describe_image(
        PNG_BYTES,
        question="Describe this tiny synthetic PNG in one sentence.",
        tenant_id="tenant-synthetic",
        document_id="00000000-0000-0000-0000-000000000001",
        mime_type="image/png",
    )

    assert description.provider
    assert description.model
    assert description.text
