"""Local visual-description providers for workforce multimodal tools."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from dashboard.backend.workforce_multimodal import VisualDescription, WorkforceMultimodalError

DEFAULT_OLLAMA_VISUAL_TIMEOUT = 30.0
MAX_OLLAMA_IMAGE_BYTES = 10 * 1024 * 1024
MAX_OLLAMA_RESPONSE_CHARS = 12_000
MAX_OLLAMA_PROMPT_CHARS = 1_200
MAX_OLLAMA_HTTP_RESPONSE_BYTES = 64 * 1024
_RESPONSE_FORMATS = frozenset({"json", "text"})


@dataclass(frozen=True)
class OllamaVisualProviderConfig:
    """Explicit runtime config for local Ollama image description."""

    base_url: str
    model: str
    timeout: float = DEFAULT_OLLAMA_VISUAL_TIMEOUT
    max_image_bytes: int = MAX_OLLAMA_IMAGE_BYTES
    max_response_chars: int = MAX_OLLAMA_RESPONSE_CHARS
    max_http_response_bytes: int = MAX_OLLAMA_HTTP_RESPONSE_BYTES
    response_format: str = "json"
    system_prompt: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


class OllamaVisualProvider:
    """Vision-capable local Ollama provider using ``/api/chat`` with image input."""

    provider_name = "ollama_vision"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout: float = DEFAULT_OLLAMA_VISUAL_TIMEOUT,
        max_image_bytes: int = MAX_OLLAMA_IMAGE_BYTES,
        max_response_chars: int = MAX_OLLAMA_RESPONSE_CHARS,
        max_http_response_bytes: int = MAX_OLLAMA_HTTP_RESPONSE_BYTES,
        response_format: str = "json",
        system_prompt: str = "",
        http_client_factory: Any | None = None,
    ) -> None:
        normalized_response_format = _response_format(response_format)
        self.config = OllamaVisualProviderConfig(
            base_url=_normalize_local_base_url(base_url),
            model=_non_empty_config("model", model),
            timeout=_positive_float("timeout", timeout),
            max_image_bytes=_positive_int("max_image_bytes", max_image_bytes),
            max_response_chars=_positive_int("max_response_chars", max_response_chars),
            max_http_response_bytes=_positive_int(
                "max_http_response_bytes", max_http_response_bytes
            ),
            response_format=normalized_response_format,
            system_prompt=str(system_prompt or "").strip(),
        )
        self._http_client_factory = http_client_factory

    async def describe_image(
        self,
        image: bytes,
        *,
        question: str,
        tenant_id: str,
        document_id: str,
        page: int | None = None,
        mime_type: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> VisualDescription:
        if len(image) > self.config.max_image_bytes:
            raise WorkforceMultimodalError(
                "visual_provider_input_too_large: image byte limit exceeded"
            )
        prompt = _visual_prompt(
            question=question,
            mime_type=mime_type,
            page=page,
            response_format=self.config.response_format,
        )
        messages: list[dict[str, Any]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append(
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image).decode("ascii")],
            }
        )
        request_payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }
        if self.config.response_format == "json":
            request_payload["format"] = "json"
        payload = await self._post_chat(request_payload)
        content = _ollama_message_content(payload)
        if self.config.response_format == "json":
            parsed = _parse_strict_visual_json(content, max_chars=self.config.max_response_chars)
            text = _required_text(parsed, "description")
            provider = _optional_text(parsed, "provider") or self.provider_name
            model = _optional_text(parsed, "model") or self.config.model
            confidence = _optional_confidence(parsed.get("confidence"))
        else:
            text = _plain_visual_text(content, max_chars=self.config.max_response_chars)
            provider = self.provider_name
            model = self.config.model
            confidence = None
        return VisualDescription(
            text=text,
            provider=provider,
            model=model,
            confidence=confidence,
            metadata={
                "tenant_id": tenant_id,
                "document_id": document_id,
                "page": page,
                "mime_type": mime_type,
                "model": self.config.model,
                "response_format": self.config.response_format,
                "request_metadata_keys": sorted((metadata or {}).keys()),
            },
        )

    async def _post_chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        try:
            import httpx
        except ModuleNotFoundError as exc:
            raise WorkforceMultimodalError("dependency_unavailable: httpx is required") from exc
        client_factory = self._http_client_factory or httpx.AsyncClient
        url = f"{self.config.base_url}/api/chat"
        try:
            async with client_factory(timeout=self.config.timeout) as client:
                response = await client.post(url, json=dict(payload))
                response.raise_for_status()
                if len(response.content) > self.config.max_http_response_bytes:
                    raise WorkforceMultimodalError(
                        "visual_provider_malformed: HTTP response exceeds size limit"
                    )
                data = response.json()
        except WorkforceMultimodalError:
            raise
        except Exception as exc:
            raise WorkforceMultimodalError(
                f"visual_provider_failed: Ollama chat request failed: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise WorkforceMultimodalError(
                "visual_provider_malformed: Ollama response is not an object"
            )
        return data


def build_ollama_visual_provider(
    *,
    base_url: str,
    model: str,
    timeout: float = DEFAULT_OLLAMA_VISUAL_TIMEOUT,
    max_http_response_bytes: int = MAX_OLLAMA_HTTP_RESPONSE_BYTES,
    response_format: str = "json",
    http_client_factory: Any | None = None,
) -> OllamaVisualProvider:
    """Factory root can call after resolving tenant-effective config."""

    return OllamaVisualProvider(
        base_url=base_url,
        model=model,
        timeout=timeout,
        max_http_response_bytes=max_http_response_bytes,
        response_format=response_format,
        http_client_factory=http_client_factory,
    )


async def list_ollama_models(
    *, base_url: str, timeout: float = 5.0, http_client_factory: Any | None = None
) -> list[str]:
    """List local Ollama model names without running inference."""

    try:
        import httpx
    except ModuleNotFoundError as exc:
        raise WorkforceMultimodalError("dependency_unavailable: httpx is required") from exc
    normalized = _normalize_local_base_url(base_url)
    client_factory = http_client_factory or httpx.AsyncClient
    try:
        async with client_factory(timeout=_positive_float("timeout", timeout)) as client:
            response = await client.get(f"{normalized}/api/tags")
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        raise WorkforceMultimodalError(f"ollama_model_discovery_failed: {exc}") from exc
    models = payload.get("models") if isinstance(payload, Mapping) else None
    if not isinstance(models, list):
        raise WorkforceMultimodalError("ollama_model_discovery_failed: response missing models")
    names: list[str] = []
    for item in models:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            names.append(str(item["name"]))
    return sorted(names)


def _visual_prompt(
    *,
    question: str,
    mime_type: str | None,
    page: int | None,
    response_format: str,
) -> str:
    normalized_question = (
        str(question or "").strip() or "Describe the visible content in this image."
    )
    if len(normalized_question) > MAX_OLLAMA_PROMPT_CHARS:
        raise WorkforceMultimodalError(
            "visual_provider_input_too_large: question exceeds prompt limit"
        )
    scope = []
    if page is not None:
        scope.append(f"page={page}")
    if mime_type:
        scope.append(f"mime_type={mime_type}")
    scope_text = f" ({', '.join(scope)})" if scope else ""
    if response_format == "json":
        return (
            "Answer only as a strict JSON object with keys: description, confidence. "
            "Do not include markdown or OCR-only transcription. "
            f"Task{scope_text}: {normalized_question}"
        )
    return (
        "Describe the visible content directly in plain text. "
        "Do not include markdown, HTML, or OCR-only transcription. "
        f"Task{scope_text}: {normalized_question}"
    )


def _ollama_message_content(payload: Mapping[str, Any]) -> str:
    message = payload.get("message")
    if isinstance(message, Mapping) and isinstance(message.get("content"), str):
        return str(message["content"])
    if isinstance(payload.get("response"), str):
        return str(payload["response"])
    raise WorkforceMultimodalError(
        "visual_provider_malformed: Ollama response missing message content"
    )


def _parse_strict_visual_json(content: str, *, max_chars: int) -> dict[str, Any]:
    if len(content) > max_chars:
        raise WorkforceMultimodalError("visual_provider_malformed: response exceeds size limit")
    stripped = content.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise WorkforceMultimodalError("visual_provider_malformed: response must be a JSON object")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise WorkforceMultimodalError("visual_provider_malformed: invalid JSON response") from exc
    if not isinstance(parsed, dict):
        raise WorkforceMultimodalError("visual_provider_malformed: response must be a JSON object")
    allowed = {"description", "confidence", "provider", "model"}
    extra = sorted(set(parsed) - allowed)
    if extra:
        raise WorkforceMultimodalError(
            f"visual_provider_malformed: unexpected response field(s): {', '.join(extra)}"
        )
    return parsed


def _plain_visual_text(content: str, *, max_chars: int) -> str:
    if len(content) > max_chars:
        raise WorkforceMultimodalError("visual_provider_malformed: response exceeds size limit")
    text = content.strip()
    if not text:
        raise WorkforceMultimodalError("visual_provider_malformed: missing description")
    lowered = text.lower()
    if lowered.startswith("<!doctype") or lowered.startswith("<html") or "</html>" in lowered:
        raise WorkforceMultimodalError(
            "visual_provider_malformed: HTML response is not visual text"
        )
    if text.startswith("{") or text.startswith("["):
        raise WorkforceMultimodalError(
            "visual_provider_malformed: plain text response must not be structured JSON"
        )
    return text


def _required_text(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise WorkforceMultimodalError(f"visual_provider_malformed: missing {key}")
    return value.strip()


def _optional_text(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise WorkforceMultimodalError(f"visual_provider_malformed: invalid {key}")
    return value.strip()


def _optional_confidence(value: Any) -> float | None:
    if value is None:
        return None
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise WorkforceMultimodalError("visual_provider_malformed: invalid confidence")
    confidence = float(value)
    if not math.isfinite(confidence):
        raise WorkforceMultimodalError("visual_provider_malformed: invalid confidence")
    if not 0.0 <= confidence <= 1.0:
        raise WorkforceMultimodalError("visual_provider_malformed: confidence outside [0, 1]")
    return confidence


def _response_format(value: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in _RESPONSE_FORMATS:
        raise WorkforceMultimodalError("visual provider response_format must be json or text")
    return normalized


def _normalize_local_base_url(base_url: str) -> str:
    normalized = _non_empty_config("base_url", base_url).rstrip("/")
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise WorkforceMultimodalError("visual provider base_url must be an HTTP URL")
    host = parsed.hostname.lower()
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise WorkforceMultimodalError(
            "visual provider base_url must target a local Ollama endpoint"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise WorkforceMultimodalError(
            "visual provider base_url must not include credentials/query/fragment"
        )
    return normalized


def _non_empty_config(name: str, value: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise WorkforceMultimodalError(f"visual provider {name} is required")
    return text


def _positive_float(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise WorkforceMultimodalError(f"visual provider {name} must be positive")
    return number


def _positive_int(name: str, value: int) -> int:
    number = int(value)
    if number <= 0:
        raise WorkforceMultimodalError(f"visual provider {name} must be positive")
    return number


__all__ = [
    "OllamaVisualProvider",
    "OllamaVisualProviderConfig",
    "build_ollama_visual_provider",
    "list_ollama_models",
]
