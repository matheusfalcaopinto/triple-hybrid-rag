"""
Reranker for Triple-Hybrid-RAG

Uses a Qwen3-VL-Reranker endpoint to score (query, document) pairs.
Prefers the native /rerank endpoint and falls back gracefully if unavailable.
"""

from __future__ import annotations

import logging
import math

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


def get_reranker(config: RAGConfig | None = None):
    """
    Factory function to get the appropriate reranker based on configuration.

    Supports legacy provider strings (``"jina"``, ``"local"``) and
    provider profile UUIDs resolved through :func:`resolve_profile_uuid`.
    When a profile resolves, its fields override the corresponding
    ``jina_rerank_*`` / ``jina_api_*`` config values.

    Args:
        config: Optional RAG configuration

    Returns:
        The configured reranker. Unknown providers fail before any request.
    """
    config = config or get_settings()

    from triple_hybrid_rag.providers import config_with_profile_overrides, resolve_profile_uuid

    resolved = resolve_profile_uuid(config.rag_rerank_provider, "reranker", config)
    if resolved:
        config = config_with_profile_overrides(config, "reranker", resolved)

    provider_name = config.rag_rerank_provider.strip().lower().replace("-", "_")
    if provider_name == "local_vrag":
        from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker

        return LocalVisualRAGReranker(config)

    if provider_name == "jina":
        from triple_hybrid_rag.core.jina_reranker import JinaReranker

        return JinaReranker(config)

    if provider_name == "local":
        return Reranker(config)
    raise ValueError(f"Unsupported reranker provider: {config.rag_rerank_provider}")


class Reranker:
    """
    Reranker client using a Qwen3-VL-Reranker OpenAI-compatible API.

    Expected /rerank payload:
    {
        "model": "qwen3-vl-reranker-2b",
        "query": "...",
        "documents": ["doc1", "doc2", ...]
    }
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_settings()
        self.api_base = self.config.rag_rerank_api_base.rstrip("/")
        self.model = self.config.rag_rerank_model
        self.timeout = self.config.rag_rerank_timeout
        self.enabled = self.config.rag_rerank_enabled
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def rerank(
        self, query: str, documents: list[str], *, raise_on_error: bool = False
    ) -> list[float]:
        """Return relevance scores aligned to the documents list."""
        if not self.enabled or not documents:
            return [0.0 for _ in documents]

        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.api_base}/rerank",
                json={
                    "model": self.model,
                    "query": query,
                    "documents": documents,
                },
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            payload = response.json()
            scores = _parse_rerank_scores(payload, len(documents), strict=raise_on_error)
            if scores:
                return scores
            logger.warning("Rerank response missing scores; falling back to zeros")
        except httpx.HTTPError as exc:
            if raise_on_error:
                raise
            logger.error(f"Rerank API error: {exc}")
        except Exception as exc:  # noqa: BLE001 - defensive guard
            if raise_on_error:
                raise
            logger.error(f"Unexpected rerank error: {exc}")

        return [0.0 for _ in documents]


def _parse_rerank_scores(payload: dict, expected_len: int, *, strict: bool = False) -> list[float]:
    """Parse scores from common rerank response formats."""
    if strict:
        items = payload.get("results", payload.get("data")) if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError("Reranker response missing results list")
        if len(items) != expected_len:
            raise ValueError("Reranker must return one score for every document")
        indexed: dict[int, float] = {}
        for position, item in enumerate(items):
            index = item.get("index", position) if isinstance(item, dict) else None
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < expected_len
            ):
                raise ValueError("Reranker returned an invalid document index")
            if index in indexed:
                raise ValueError("Reranker returned a duplicate document index")
            value = item.get("relevance_score", item.get("score"))
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError("Reranker scores must be finite numbers")
            indexed[index] = float(value)
        return [indexed[index] for index in range(expected_len)]
    if not isinstance(payload, dict):
        return []

    if "results" in payload:
        results = payload.get("results") or []
        scores = [0.0] * expected_len
        for item in results:
            try:
                idx = int(item.get("index"))
                score = float(item.get("relevance_score", item.get("score", 0.0)))
            except (TypeError, ValueError):
                continue
            if 0 <= idx < expected_len:
                scores[idx] = score
        return scores

    if "data" in payload:
        results = payload.get("data") or []
        scores = [0.0] * expected_len
        for i, item in enumerate(results):
            try:
                score = float(item.get("score", item.get("relevance_score", 0.0)))
            except (TypeError, ValueError):
                score = 0.0
            if i < expected_len:
                scores[i] = score
        return scores

    return []
