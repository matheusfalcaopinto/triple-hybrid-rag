"""
Local Visual RAG Reranker

Reranker using the local Visual RAG API server:
- Text reranking via Nemotron-Rerank-VL-1B
- Multimodal reranking (text + images)
- No rate limits (local deployment)
"""

import asyncio
import logging
from typing import Any, cast

import httpx

from triple_hybrid_rag.config import (
    RAGConfig,
    get_settings,
    normalize_local_vrag_api_base,
    should_verify_tls_for_url,
)

logger = logging.getLogger(__name__)
RETRYABLE_RERANK_STATUS_CODES = {408, 429, 500, 502, 503, 504}
RERANK_RETRY_ATTEMPTS = 3


class LocalVisualRAGReranker:
    """
    Local Visual RAG API reranker.

    Uses the local Visual RAG server for:
    - Text-only reranking
    - Image-only reranking
    - Multimodal reranking (text + images together)

    API uses multipart/form-data format.
    """

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the local Visual RAG reranker with configuration."""
        self.config = config or get_settings()

        # Local Visual RAG API settings
        self.api_base = normalize_local_vrag_api_base(
            getattr(self.config, "local_vrag_api_base", "https://localhost:9443")
        )
        self.verify_tls = should_verify_tls_for_url(self.api_base)

        self.timeout = getattr(self.config, "local_vrag_timeout", 120.0)

        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={"Accept": "application/json"},
                verify=self.verify_tls,
            )
        return self._client

    async def close(self):
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int | None = None,
    ) -> list[float]:
        """
        Rerank documents by relevance to query.

        Args:
            query: Search query string
            documents: List of document texts to rerank
            top_k: Optional limit on returned results (not used, returns all)

        Returns:
            List of relevance scores (same order as input documents)
        """
        if not documents:
            return []

        for attempt in range(RERANK_RETRY_ATTEMPTS):
            try:
                # Build multipart form data with repeated keys
                form_data = {"query": query}
                files_list = [("texts", (None, doc)) for doc in documents]

                async with httpx.AsyncClient(
                    timeout=self.timeout, verify=self.verify_tls
                ) as client:
                    response = await client.post(
                        f"{self.api_base}/v1/rerank",
                        data=form_data,
                        files=files_list,
                    )
                    _ = response.raise_for_status()

                result = response.json()

                # Results are sorted by relevance, need to map back to original order
                # Response: {"results": [{"index": 2, "relevance_score": 0.893, ...}, ...]}
                scores = [0.0] * len(documents)
                for item in result["results"]:
                    idx = item["index"]
                    score = item["relevance_score"]
                    if 0 <= idx < len(scores):
                        scores[idx] = score

                return scores

            except httpx.HTTPStatusError as exc:
                if is_retryable_rerank_error(exc) and attempt < RERANK_RETRY_ATTEMPTS - 1:
                    logger.warning(f"Retryable Local Visual RAG Rerank API error: {exc}")
                    await asyncio.sleep(rerank_retry_delay(attempt))
                    continue
                logger.error(f"Local Visual RAG Rerank API error: {exc}")
                return [0.0] * len(documents)
            except httpx.HTTPError as e:
                logger.error(f"Local Visual RAG Rerank API error: {e}")
                # Return zero scores on error
                return [0.0] * len(documents)

        return [0.0] * len(documents)

    async def rerank_with_images(
        self,
        query: str,
        images: list[bytes],
        texts: list[str] | None = None,
    ) -> list[float]:
        """
        Rerank images (with optional text) by relevance to query.

        Args:
            query: Search query string
            images: List of image bytes to rerank
            texts: Optional list of texts (must match images count)

        Returns:
            List of relevance scores (same order as input images)
        """
        if not images:
            return []

        try:
            client = await self._get_client()

            # Build multipart form data
            data: dict[str, Any] = {"query": query}
            files = [
                ("files", (f"image_{i}.png", img, "image/png")) for i, img in enumerate(images)
            ]

            if texts:
                if len(texts) != len(images):
                    raise ValueError("texts count must match images count")
                data["texts"] = list(texts)

            response = await client.post(
                f"{self.api_base}/v1/rerank",
                data=data,
                files=files,
            )
            _ = response.raise_for_status()

            result = response.json()

            # Map results back to original order
            scores = [0.0] * len(images)
            for item in result["results"]:
                idx = item["index"]
                score = item["relevance_score"]
                if 0 <= idx < len(scores):
                    scores[idx] = score

            return scores

        except httpx.HTTPError as e:
            logger.error(f"Local Visual RAG Image Rerank API error: {e}")
            return [0.0] * len(images)

    async def rerank_mixed(
        self,
        query: str,
        documents: list[dict[Any, Any]],
    ) -> list[float]:
        """
        Rerank mixed text and image documents.

        Args:
            query: Search query string
            documents: List of dicts with 'text' and/or 'image' keys

        Returns:
            List of relevance scores (same order as input)
        """
        if not documents:
            return []

        # Separate text-only and image documents
        text_only: list[tuple[int, str]] = []
        image_docs: list[tuple[int, dict[Any, Any]]] = []

        for i, doc in enumerate(documents):
            if "image" in doc and doc["image"]:
                image_docs.append((i, doc))
            else:
                text_only.append((i, doc.get("text", "")))

        # Get scores for each type
        scores: list[float] = [0.0] * len(documents)

        # Rerank text-only documents
        if text_only:
            indices: list[int] = [item[0] for item in text_only]
            texts: list[str] = [item[1] for item in text_only]
            text_scores = await self.rerank(query, list(texts))
            for idx, score in zip(indices, text_scores, strict=False):
                scores[idx] = score

        # Rerank image documents
        if image_docs:
            indices = [i for i, _ in image_docs]
            images = [cast(bytes, doc["image"]) for _, doc in image_docs]
            image_texts: list[str | None] = [
                cast(str | None, doc.get("text")) for _, doc in image_docs
            ]

            # Only pass texts if at least one has text
            if any(image_texts):
                image_scores = await self.rerank_with_images(
                    query, images, cast(list[str], image_texts)
                )
            else:
                image_scores = await self.rerank_with_images(query, images)

            for idx, score in zip(indices, image_scores, strict=False):
                scores[idx] = score

        return scores


def is_retryable_rerank_error(exc: httpx.HTTPStatusError) -> bool:
    """Return whether a Local Visual RAG rerank HTTP error should be retried."""

    return exc.response.status_code in RETRYABLE_RERANK_STATUS_CODES


def rerank_retry_delay(attempt: int) -> float:
    """Return exponential backoff delay in seconds for a retry attempt."""

    return float(min(0.25 * (2**attempt), 1.0))
