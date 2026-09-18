"""
Local Visual RAG Reranker

Reranker using the local Visual RAG API server:
- Text reranking via Nemotron-Rerank-VL-1B
- Multimodal reranking (text + images)
- No rate limits (local deployment)
"""

import asyncio
import base64
import logging
from typing import Any

import httpx

from triple_hybrid_rag.config import (
    RAGConfig,
    get_settings,
    normalize_local_vrag_api_base,
    should_verify_tls_for_url,
)

logger = logging.getLogger(__name__)
AI_LOCAL_MAX_DATA_URL_BYTES = 10 * 1024 * 1024
AI_LOCAL_MAX_RETRIEVAL_BATCH_SIZE = 32
NEMOTRON_RERANK_EXACT_MODEL = "nvidia/llama-nemotron-rerank-vl-1b-v2"
RETRYABLE_RERANK_STATUS_CODES = {408, 429, 500, 502, 503, 504}
RERANK_RETRY_ATTEMPTS = 3


class LocalVisualRAGRerankerError(RuntimeError):
    """Raised when the Local Visual RAG reranker cannot produce real scores."""


def _explicit_config_value(config: RAGConfig, field_name: str) -> str | None:
    fields_set: set[str] = set(getattr(config, "model_fields_set", set()))
    if field_name not in fields_set:
        return None
    value = getattr(config, field_name, None)
    if value is None:
        return None
    value_text = str(value).strip()
    return value_text or None


def _local_vrag_service_base(value: str) -> str:
    base = normalize_local_vrag_api_base(value).rstrip("/")
    while base.endswith("/v1"):
        base = base.removesuffix("/v1").rstrip("/")
    return base


class LocalVisualRAGReranker:
    """
    Local Visual RAG API reranker.

    Uses the local Visual RAG server for:
    - Text-only reranking
    - Image-only reranking
    - Multimodal reranking (text + images together)

    API uses ai-local JSON rerank requests.
    """

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the local Visual RAG reranker with configuration."""
        self.config = config or get_settings()

        # Local Visual RAG API settings
        fallback_base = getattr(self.config, "local_vrag_api_base", "https://localhost:9443")
        api_base = _explicit_config_value(self.config, "rag_rerank_api_base")
        if api_base is None:
            api_base = str(fallback_base or "https://localhost:9443")
        self.api_base = _local_vrag_service_base(api_base)
        self.verify_tls = should_verify_tls_for_url(self.api_base)
        self.model = self.config.rag_rerank_model

        self.timeout = getattr(self.config, "local_vrag_timeout", 120.0)
        self.batch_size = min(
            max(1, int(getattr(self.config, "local_vrag_rerank_batch_size", 2) or 2)),
            AI_LOCAL_MAX_RETRIEVAL_BATCH_SIZE,
        )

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

    def _rerank_payload(
        self,
        query: str,
        documents: list[str | dict[str, Any]],
    ) -> dict[str, Any]:
        return {"model": self.model, "query": query, "documents": documents}

    def _validate_response_model(self, result: dict[str, Any]) -> None:
        if self.model == NEMOTRON_RERANK_EXACT_MODEL and result.get("model") != self.model:
            raise ValueError("Local Visual RAG rerank response model does not match request")

    def _image_document(self, image: bytes, text: str | None) -> dict[str, str]:
        document: dict[str, str] = {"image": _image_data_url(image)}
        if text:
            document["text"] = text
        return document

    async def health_check(self) -> dict[str, Any]:
        """Verify the rerank endpoint can score a synthetic document."""
        try:
            scores = await self.rerank(
                "triple hybrid rag rerank readiness probe",
                ["readiness probe document"],
            )
            if len(scores) != 1:
                raise LocalVisualRAGRerankerError(
                    f"rerank probe returned {len(scores)} scores for 1 document"
                )
            return {
                "status": "ready",
                "ready": True,
                "inference": {
                    "ok": True,
                    "operation": "rerank",
                    "documents": 1,
                },
            }
        except Exception as exc:
            logger.error("Local Visual RAG reranker readiness failed: %s", exc)
            return {
                "status": "unhealthy",
                "ready": False,
                "error": str(exc),
                "inference": {"ok": False, "operation": "rerank"},
            }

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

        return await self._rerank_documents(query, list(documents), operation="rerank")

    async def _rerank_documents(
        self,
        query: str,
        documents: list[str | dict[str, Any]],
        *,
        operation: str,
    ) -> list[float]:
        client = await self._get_client()
        scores: list[float] = []

        for offset in range(0, len(documents), self.batch_size):
            document_batch = documents[offset : offset + self.batch_size]
            batch_scores: list[float] | None = None
            last_error: Exception | None = None
            for attempt in range(RERANK_RETRY_ATTEMPTS):
                try:
                    response = await client.post(
                        f"{self.api_base}/v1/rerank",
                        json=self._rerank_payload(query, document_batch),
                    )
                    _ = response.raise_for_status()

                    result = response.json()
                    self._validate_response_model(result)
                    from triple_hybrid_rag.core.reranker import _parse_rerank_scores

                    batch_scores = _parse_rerank_scores(result, len(document_batch), strict=True)
                    break
                except httpx.HTTPStatusError as exc:
                    last_error = LocalVisualRAGRerankerError(
                        "Local Visual RAG rerank request failed for "
                        f"model {self.model!r}: HTTP {exc.response.status_code}"
                    )
                    if is_retryable_rerank_error(exc) and attempt < RERANK_RETRY_ATTEMPTS - 1:
                        logger.warning(
                            "Retryable Local Visual RAG Rerank API error: %s", last_error
                        )
                        await asyncio.sleep(rerank_retry_delay(attempt))
                        continue
                    logger.error("Local Visual RAG Rerank API error: %s", last_error)
                    break
                except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                    last_error = exc
                    logger.error("Local Visual RAG %s API error: %s", operation, exc)
                    break
            if batch_scores is None:
                detail = f": {last_error}" if last_error is not None else ""
                raise LocalVisualRAGRerankerError(
                    f"Local Visual RAG {operation} failed to produce scores{detail}"
                ) from last_error
            scores.extend(batch_scores)

        return scores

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

        if texts and len(texts) != len(images):
            raise ValueError("texts count must match images count")

        documents: list[str | dict[str, Any]] = [
            self._image_document(image, texts[index] if texts else None)
            for index, image in enumerate(images)
        ]
        return await self._rerank_documents(query, documents, operation="image rerank")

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

        request_documents: list[str | dict[str, Any]] = []
        for doc in documents:
            image = doc.get("image")
            if image:
                if not isinstance(image, bytes):
                    raise ValueError("image documents must provide bytes image data")
                request_documents.append(
                    self._image_document(
                        image, doc.get("text") if isinstance(doc.get("text"), str) else None
                    )
                )
            else:
                request_documents.append(str(doc.get("text", "")))

        return await self._rerank_documents(query, request_documents, operation="mixed rerank")


def is_retryable_rerank_error(exc: httpx.HTTPStatusError) -> bool:
    """Return whether a Local Visual RAG rerank HTTP error should be retried."""

    return exc.response.status_code in RETRYABLE_RERANK_STATUS_CODES


def rerank_retry_delay(attempt: int) -> float:
    """Return exponential backoff delay in seconds for a retry attempt."""

    return float(min(0.25 * (2**attempt), 1.0))


def _image_data_url(image: bytes) -> str:
    media_type = _image_media_type(image)
    data_url = f"data:{media_type};base64,{base64.b64encode(image).decode('ascii')}"
    if len(data_url.encode("utf-8")) > AI_LOCAL_MAX_DATA_URL_BYTES:
        raise ValueError("Local Visual RAG rerank image payload exceeds ai-local data URL limit")
    return data_url


def _image_media_type(image: bytes) -> str:
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image.startswith(b"RIFF") and image[8:12] == b"WEBP":
        return "image/webp"
    if image.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if image.startswith(b"BM"):
        return "image/bmp"
    return "image/png"
