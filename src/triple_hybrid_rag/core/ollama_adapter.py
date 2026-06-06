"""Ollama REST adapter for local chat, embeddings, and model discovery."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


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
        self.base_url: str = (base_url or self.config.rag_ollama_base_url).strip().rstrip("/")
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
        messages: list[dict[str, str]] = []
        if context:
            messages.append({"role": "system", "content": "\n\n".join(context)})
        messages.append({"role": "user", "content": prompt})
        payload = await self._post_json(
            "/api/chat",
            {"model": self.model, "messages": messages, "stream": False},
        )
        message = payload.get("message") if isinstance(payload, Mapping) else None
        if isinstance(message, Mapping):
            return str(message.get("content") or "")
        return str(payload.get("response") or "")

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
                raise OllamaAdapterError("Ollama embedding response did not include an embedding list")
            vector = [float(value) for value in raw_embedding]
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
            async with client_factory(timeout=self.config.rag_runtime_provider_timeout_ms / 1000) as client:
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


__all__ = ["OllamaAdapter", "OllamaAdapterError"]
