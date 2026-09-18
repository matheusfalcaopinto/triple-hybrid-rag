"""Ollama REST adapter for local chat, embeddings, and model discovery."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from copy import deepcopy
from math import isfinite
from typing import Any, cast
from urllib.parse import urlsplit, urlunsplit

from triple_hybrid_rag.agents.budgeted_provider import LLMGenerationResult, LLMGenerationUsage
from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)

# Upstream guard (including the boundary case):
# https://github.com/ggml-org/llama.cpp/issues/27087
_LLAMA_GRAMMAR_REPETITION_LIMIT = 2000


class OllamaAdapterError(RuntimeError):
    """Actionable Ollama adapter failure."""


class OllamaAdapter:
    """Small async adapter around Ollama's stable REST endpoints.

    Args:
        config: Optional RAG settings. Defaults to the process settings.
        base_url: Optional Ollama API root URL.
        model: Optional chat model override.
        embed_model: Optional embedding model override.
        http_client_factory: Optional async client factory used by tests.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        embed_model: str | None = None,
        http_client_factory: Any | None = None,
    ) -> None:
        self.config: RAGConfig = config or get_settings()
        self.base_url: str = _normalize_ollama_api_base(base_url or self.config.rag_ollama_base_url)
        self.model: str = model or self.config.rag_ollama_model
        self.embed_model: str = embed_model or self.config.rag_ollama_embed_model
        self._http_client_factory: Any | None = http_client_factory

    async def generate(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
    ) -> str:
        """Generate a chat completion through ``/api/chat``.

        Args:
            prompt: User prompt to send to Ollama.
            tenant_id: Tenant identifier retained for provider interface parity.
            context: Optional system-context messages.

        Returns:
            The first response message content, or an empty string for empty responses.
        """

        del tenant_id
        payload = await self._chat_payload(prompt, context=context, max_output_tokens=None)
        return _ollama_content(payload)

    async def stream_generate(
        self,
        prompt: str | None = None,
        *,
        query: str | None = None,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Return a text-delta stream from Ollama's native ``/api/chat`` endpoint."""

        if prompt is None:
            prompt = query
        elif query is not None and query != prompt:
            raise OllamaAdapterError("prompt and query must match when both are provided")
        if not isinstance(prompt, str) or not prompt.strip():
            raise OllamaAdapterError("prompt or query is required for streaming generation")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise OllamaAdapterError("tenant_id is required for streaming generation")
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise OllamaAdapterError("max_output_tokens must be a positive integer")

        del tenant_id
        messages: list[dict[str, str]] = []
        if context:
            messages.append({"role": "system", "content": "\n\n".join(context)})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True}
        if max_output_tokens is not None:
            request["options"] = {"num_predict": max_output_tokens}
        return self._stream_chat_payload(request)

    async def _stream_chat_payload(self, payload: Mapping[str, Any]) -> AsyncIterator[str]:
        import httpx

        client_factory = self._http_client_factory or httpx.AsyncClient
        path = "/api/chat"
        saw_done = False
        try:
            async with client_factory(timeout=self.config.rag_ollama_timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}{path}", json=dict(payload)
                ) as response:
                    try:
                        response.raise_for_status()
                    except Exception as exc:
                        raise OllamaAdapterError(
                            f"Ollama endpoint {self.base_url} returned an HTTP error for {path}"
                        ) from exc
                    async for line in response.aiter_lines():
                        content, done = _ollama_stream_delta(line)
                        if content:
                            yield content
                        if done:
                            saw_done = True
                            break
        except OllamaAdapterError:
            raise
        except Exception as exc:
            raise OllamaAdapterError(
                f"Ollama stream failed for {path}: {type(exc).__name__}"
            ) from exc
        if not saw_done:
            raise OllamaAdapterError("Ollama stream ended before done=true")

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int,
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMGenerationResult:
        del tenant_id
        payload = await self._chat_payload(
            prompt, context=context, max_output_tokens=max_output_tokens, json_schema=json_schema
        )
        return LLMGenerationResult(
            text=_ollama_content(payload),
            usage=_ollama_usage(payload, model=self.model),
            raw_usage={
                key: payload[key]
                for key in ("prompt_eval_count", "eval_count", "model")
                if key in payload
            },
        )

    async def _chat_payload(
        self,
        prompt: str,
        *,
        context: Sequence[str],
        max_output_tokens: int | None,
        json_schema: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise OllamaAdapterError("max_output_tokens must be a positive integer")
        messages: list[dict[str, str]] = []
        if context:
            messages.append({"role": "system", "content": "\n\n".join(context)})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False}
        if json_schema is not None:
            from triple_hybrid_rag.core.structured_output import validate_json_schema

            request["format"] = _ollama_generation_schema(validate_json_schema(json_schema))
        if max_output_tokens is not None:
            request["options"] = {"num_predict": max_output_tokens}
        return await self._post_json("/api/chat", request)

    async def generate_json_schema(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
    ) -> Mapping[str, Any]:
        del tenant_id
        from triple_hybrid_rag.core.structured_output import (
            validate_json_schema,
            validate_json_schema_output,
        )

        normalized_schema = validate_json_schema(schema)
        payload = await self._chat_payload(
            prompt,
            context=context,
            max_output_tokens=max_output_tokens,
            json_schema=normalized_schema,
        )
        return validate_json_schema_output(_ollama_content(payload), normalized_schema)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts through ``/api/embeddings``.

        Args:
            texts: Texts to embed. Ollama embeds one prompt per request.

        Returns:
            Embedding vectors in input order.

        Raises:
            OllamaAdapterError: If Ollama returns malformed vectors or dimensions differ.
        """

        vectors: list[list[float]] = []
        expected_dimensions: int | None = None
        for text in texts:
            payload = await self._post_json(
                "/api/embeddings",
                {"model": self.embed_model, "prompt": text},
            )
            raw_embedding = payload.get("embedding")
            if not isinstance(raw_embedding, list):
                raise OllamaAdapterError(
                    "Ollama embedding response did not include an embedding list"
                )
            vector: list[float] = []
            for value in raw_embedding:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise OllamaAdapterError(
                        "Ollama embedding vectors must contain finite numeric values"
                    )
                numeric = float(value)
                if not isfinite(numeric):
                    raise OllamaAdapterError(
                        "Ollama embedding vectors must contain finite numeric values"
                    )
                vector.append(numeric)
            if expected_dimensions is None:
                expected_dimensions = len(vector)
            elif len(vector) != expected_dimensions:
                raise OllamaAdapterError(
                    "Ollama embedding dimensions changed within the batch: "
                    f"expected {expected_dimensions}, got {len(vector)}"
                )
            self._check_store_dimensions(vector)
            vectors.append(vector)
        return vectors

    async def list_models(self) -> list[dict[str, Any]]:
        """List local Ollama models through ``/api/tags``."""

        payload = await self._get_json("/api/tags")
        models = payload.get("models")
        if not isinstance(models, list):
            raise OllamaAdapterError("Ollama tags response did not include a models list")
        return [dict(model) for model in models if isinstance(model, Mapping)]

    async def close(self) -> None:
        """Close hook for provider lifecycle compatibility."""

        return None

    def _check_store_dimensions(self, vector: Sequence[float]) -> None:
        store_dimensions = int(self.config.rag_embed_dim_store)
        if store_dimensions <= 0 or len(vector) == store_dimensions:
            return
        logger.warning(
            "Ollama embedding dimension %s does not match configured store dimension %s",
            len(vector),
            store_dimensions,
        )

    async def _post_json(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return await self._request_json("POST", path, json=dict(payload))

    async def _get_json(self, path: str) -> dict[str, Any]:
        return await self._request_json("GET", path)

    async def _request_json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        import httpx

        client_factory = self._http_client_factory or httpx.AsyncClient
        url = f"{self.base_url}{path}"
        try:
            async with client_factory(timeout=self.config.rag_ollama_timeout) as client:
                request = getattr(client, method.lower())
                response = await request(url, **kwargs)
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:
            logger.error("Ollama request to %s failed: %s", url, exc)
            raise OllamaAdapterError(
                f"Ollama endpoint {self.base_url} is unreachable or returned an error for {path}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise OllamaAdapterError(f"Ollama endpoint {path} returned a non-object JSON payload")
        return payload


def _ollama_stream_delta(line: str) -> tuple[str | None, bool]:
    stripped = line.strip()
    if not stripped:
        return None, False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise OllamaAdapterError("malformed Ollama stream chunk") from exc
    if not isinstance(payload, Mapping):
        raise OllamaAdapterError("Ollama stream chunk must be an object")
    if payload.get("error") is not None:
        raise OllamaAdapterError("Ollama stream returned an error")
    done = payload.get("done")
    if type(done) is not bool:
        raise OllamaAdapterError("Ollama stream done must be a boolean")
    content: str | None = None
    if "message" in payload:
        content = _validate_ollama_stream_message(payload)
    elif not done:
        raise OllamaAdapterError("Ollama stream message must be an object")
    return content, done


def _validate_ollama_stream_message(payload: Mapping[str, Any]) -> str | None:
    message = payload.get("message")
    if not isinstance(message, Mapping):
        raise OllamaAdapterError("Ollama stream message must be an object")
    if "content" not in message:
        raise OllamaAdapterError("Ollama stream message content is required")
    content = message.get("content")
    if content is None:
        raise OllamaAdapterError("Ollama stream message content must be a string")
    if content == "":
        return None
    if not isinstance(content, str):
        raise OllamaAdapterError("Ollama stream message content must be a string")
    return content


def _ollama_content(payload: Mapping[str, Any]) -> str:
    message = payload.get("message") if isinstance(payload, Mapping) else None
    if isinstance(message, Mapping):
        content = message.get("content")
        if content is None:
            return ""
        if not isinstance(content, str):
            raise OllamaAdapterError("Ollama chat response content must be a string")
        return content
    response = payload.get("response")
    if response is None:
        return ""
    if not isinstance(response, str):
        raise OllamaAdapterError("Ollama chat response content must be a string")
    return response


def _ollama_usage(payload: Mapping[str, Any], *, model: str) -> LLMGenerationUsage:
    prompt_tokens = _ollama_usage_int(payload, "prompt_eval_count")
    completion_tokens = _ollama_usage_int(payload, "eval_count")
    return LLMGenerationUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        model=str(payload.get("model") or model),
        provider="ollama",
    )


def _ollama_generation_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return an Ollama grammar-safe generation schema.

    Ollama converts JSON Schema ``format`` values into a llama.cpp grammar
    before inference. llama.cpp rejects repetitions of 2000 or more, so very
    large string length bounds can fail before generation starts. The original
    schema is still used by callers for post-generation validation; this
    request schema preserves property names, literal enum/const data, numeric
    bounds, object requirements, array bounds, and small string length bounds.
    """

    return cast(dict[str, Any], _ollama_schema_node_for_generation(schema))


def _ollama_schema_node_for_generation(value: Any) -> Any:
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key in {"const", "default", "enum", "examples"}:
                output[key] = deepcopy(item)
                continue
            if key in {"maxLength", "minLength"} and _exceeds_llama_repetition_limit(item):
                continue
            if key in {"properties", "patternProperties", "$defs"} and isinstance(item, Mapping):
                output[key] = {
                    str(property_name): _ollama_schema_node_for_generation(property_schema)
                    for property_name, property_schema in item.items()
                }
                continue
            output[key] = _ollama_schema_node_for_generation(item)
        return output
    if isinstance(value, list):
        return [_ollama_schema_node_for_generation(item) for item in value]
    return deepcopy(value)


def _exceeds_llama_repetition_limit(value: Any) -> bool:
    return type(value) is int and value >= _LLAMA_GRAMMAR_REPETITION_LIMIT


def _ollama_usage_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int or value < 0:
        raise OllamaAdapterError(f"Ollama chat response must include nonnegative {key}")
    return value


def _normalize_ollama_api_base(url: str) -> str:
    """Normalize an Ollama server root, stripping OpenAI-style path suffixes."""

    url_str = str(url).strip().rstrip("/")
    if not url_str:
        return ""
    parsed = urlsplit(url_str)
    if not parsed.scheme or not parsed.netloc:
        msg = "Ollama base URL must include scheme and host"
        raise ValueError(msg)
    path = parsed.path.rstrip("/")
    while path.endswith("/v1"):
        path = path.removesuffix("/v1").rstrip("/")
    while path.endswith("/api"):
        path = path.removesuffix("/api").rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


__all__ = ["OllamaAdapter", "OllamaAdapterError"]
