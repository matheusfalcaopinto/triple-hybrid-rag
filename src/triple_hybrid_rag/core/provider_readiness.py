"""Provider readiness probes that exercise real inference contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import httpx

from triple_hybrid_rag.core.embedding_validation import validate_query_embedding
from triple_hybrid_rag.core.reranker import _parse_rerank_scores

READINESS_TEXT = "triple hybrid rag readiness probe"


def provider_probe_endpoint(provider_kind: str, provider_name: str, endpoint_url: str) -> str:
    """Return the inference endpoint for a provider readiness probe."""

    base = endpoint_url.rstrip("/")
    normalized_provider = provider_name.strip().lower().replace("-", "_")
    normalized_kind = provider_kind.strip().lower()
    if normalized_provider == "ollama":
        base = base.removesuffix("/v1")
        if normalized_kind == "embedding":
            return f"{base}/api/embeddings"
        if normalized_kind == "llm":
            return f"{base}/api/chat"
    if normalized_kind == "embedding":
        return f"{base}/embeddings"
    if normalized_kind == "reranker":
        return f"{base}/rerank"
    if normalized_kind == "llm":
        if normalized_provider == "anthropic":
            return f"{base}/messages"
        return f"{base}/chat/completions"
    raise ValueError(f"unsupported readiness provider kind: {provider_kind}")


async def probe_provider_readiness(
    *,
    client: httpx.AsyncClient,
    provider_kind: str,
    provider_name: str,
    endpoint_url: str,
    model: str | None,
    expected_dimensions: int | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run a small provider operation and return sanitized readiness details."""

    normalized_kind = provider_kind.strip().lower()
    normalized_provider = provider_name.strip().lower().replace("-", "_")
    url = provider_probe_endpoint(normalized_kind, normalized_provider, endpoint_url)
    request_headers = dict(headers or {})
    if normalized_kind == "embedding":
        return await _probe_embedding(
            client=client,
            url=url,
            provider_name=normalized_provider,
            model=model,
            expected_dimensions=expected_dimensions,
            headers=request_headers,
        )
    if normalized_kind == "reranker":
        return await _probe_reranker(
            client=client,
            url=url,
            model=model,
            headers=request_headers,
        )
    if normalized_kind == "llm":
        return await _probe_llm(
            client=client,
            url=url,
            provider_name=normalized_provider,
            model=model,
            headers=request_headers,
        )
    raise ValueError(f"unsupported readiness provider kind: {provider_kind}")


async def _probe_embedding(
    *,
    client: httpx.AsyncClient,
    url: str,
    provider_name: str,
    model: str | None,
    expected_dimensions: int | None,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    payload: dict[str, Any]
    if provider_name == "ollama":
        payload = {"model": model or "", "prompt": READINESS_TEXT}
    else:
        payload = {"model": model or "", "input": READINESS_TEXT, "encoding_format": "float"}
    response = await client.post(url, json=payload, headers=dict(headers) or None)
    status = response.status_code
    if status in {401, 403}:
        return _status(
            False,
            reachable=True,
            authenticated=False,
            reason="invalid_credentials",
            status_code=status,
        )
    if status == 429:
        return _status(False, reachable=True, reason="rate_limited", status_code=status)
    if status >= 500:
        return _status(False, reachable=True, reason="provider_error", status_code=status)
    try:
        vector = _extract_embedding_vector(response.json(), provider_name=provider_name)
        validate_query_embedding([vector])
    except Exception as exc:
        return _status(
            False,
            reachable=True,
            model_compatible=False,
            dimensions_compatible=False,
            reason="invalid_response_shape",
            error=str(exc),
            status_code=status,
        )
    observed_dimensions = len(vector)
    dimensions_compatible = (
        expected_dimensions is None or observed_dimensions == expected_dimensions
    )
    return _status(
        dimensions_compatible,
        reachable=True,
        observed_dimensions=observed_dimensions,
        dimensions_compatible=dimensions_compatible,
        reason=None if dimensions_compatible else "dimension_mismatch",
        status_code=status,
    )


async def _probe_reranker(
    *,
    client: httpx.AsyncClient,
    url: str,
    model: str | None,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    response = await client.post(
        url,
        json={"model": model or "", "query": READINESS_TEXT, "documents": ["readiness document"]},
        headers=dict(headers) or None,
    )
    status = response.status_code
    if status in {401, 403}:
        return _status(
            False,
            reachable=True,
            authenticated=False,
            reason="invalid_credentials",
            status_code=status,
        )
    if status == 429:
        return _status(False, reachable=True, reason="rate_limited", status_code=status)
    if status >= 500:
        return _status(False, reachable=True, reason="provider_error", status_code=status)
    try:
        scores = _parse_rerank_scores(response.json(), 1, strict=True)
        score = scores[0]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError("non-finite rerank score")
    except Exception as exc:
        return _status(
            False,
            reachable=True,
            model_compatible=False,
            reason="invalid_response_shape",
            error=str(exc),
            status_code=status,
        )
    return _status(True, status_code=status)


async def _probe_llm(
    *,
    client: httpx.AsyncClient,
    url: str,
    provider_name: str,
    model: str | None,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    messages = [{"role": "user", "content": "Reply with ok for readiness."}]
    if provider_name == "ollama":
        payload = {
            "model": model or "",
            "messages": messages,
            "stream": False,
            "options": {"num_predict": 4, "temperature": 0},
        }
    else:
        payload = {
            "model": model or "",
            "messages": messages,
            "max_tokens": 4,
            "temperature": 0,
            "stream": False,
        }
    response = await client.post(url, json=payload, headers=dict(headers) or None)
    status = response.status_code
    if status in {401, 403}:
        return _status(
            False,
            reachable=True,
            authenticated=False,
            reason="invalid_credentials",
            status_code=status,
        )
    if status == 429:
        return _status(False, reachable=True, reason="rate_limited", status_code=status)
    if status >= 500:
        return _status(False, reachable=True, reason="provider_error", status_code=status)
    if not 200 <= status < 300:
        return _status(False, reachable=True, reason="provider_error", status_code=status)
    try:
        text = _extract_llm_text(response.json(), provider_name=provider_name)
        if not text.strip():
            raise ValueError("empty generation response")
    except Exception as exc:
        return _status(
            False,
            reachable=True,
            model_compatible=False,
            reason="invalid_response_shape",
            error=str(exc),
            status_code=status,
        )
    return _status(True, status_code=status)


def _extract_embedding_vector(payload: Any, *, provider_name: str) -> list[float]:
    if not isinstance(payload, Mapping):
        raise ValueError("embedding response must be an object")
    if provider_name == "ollama" and isinstance(payload.get("embedding"), list):
        return [float(value) for value in payload["embedding"]]
    data = payload.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], Mapping):
        raise ValueError("embedding response missing data[0]")
    vector = data[0].get("embedding")
    if not isinstance(vector, list):
        raise ValueError("embedding response missing embedding vector")
    return [float(value) for value in vector]


def _extract_llm_text(payload: Any, *, provider_name: str) -> str:
    if not isinstance(payload, Mapping):
        raise ValueError("LLM response must be an object")
    if provider_name == "ollama":
        message = payload.get("message")
        if isinstance(message, Mapping):
            return _text_content(message.get("content"))
        return _text_content(payload.get("response"))
    if provider_name == "anthropic":
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            raise ValueError("Anthropic response missing content blocks")
        return "".join(
            _text_content(block.get("text"))
            for block in blocks
            if isinstance(block, Mapping) and block.get("type") == "text"
        )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM response missing choices")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("LLM response choice must be an object")
    message = first.get("message")
    if isinstance(message, Mapping):
        return _text_content(message.get("content"))
    return _text_content(first.get("text"))


def _text_content(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("LLM response text must be a string")
    return value


def _status(
    ready: bool,
    *,
    authenticated: bool = True,
    reachable: bool | None = None,
    model_compatible: bool | None = None,
    dimensions_compatible: bool | None = None,
    observed_dimensions: int | None = None,
    reason: str | None = None,
    error: str | None = None,
    status_code: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ready": ready,
        "reachable": ready if reachable is None else reachable,
        "authenticated": authenticated,
        "model_compatible": ready if model_compatible is None else model_compatible,
        "reason": reason,
    }
    if dimensions_compatible is not None:
        result["dimensions_compatible"] = dimensions_compatible
    if observed_dimensions is not None:
        result["observed_dimensions"] = observed_dimensions
    if error:
        result["error"] = error
    if status_code is not None:
        result["status_code"] = status_code
    return result
