"""
Multimodal Embedder for Triple-Hybrid-RAG

Supports:
- Text embeddings via OpenAI-compatible API (Qwen3-VL-Embedding-2B)
- Image embeddings for direct multimodal retrieval
- Mixed text+image embeddings
- Matryoshka truncation (2048d → 1024d)

Optimizations:
- Concurrent batch embedding with aiohttp connection pooling
- Configurable concurrency (default: 8 parallel batches)
- Progress callback support for long-running operations
"""

import asyncio
import base64
import logging
from collections.abc import Callable, Sequence
from typing import Any, cast

import aiohttp
import httpx
import numpy as np

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.core.embedding_validation import (
    validate_embedding_batch,
    validate_query_embedding,
)
from triple_hybrid_rag.types import ChildChunk

logger = logging.getLogger(__name__)


_embedder_instance: "MultimodalEmbedder | None" = None


def get_embedder(config: RAGConfig | None = None):
    """
    Factory function to get the appropriate embedder based on configuration.

    Supports legacy provider strings (``"jina"``, ``"local"``) and
    provider profile UUIDs resolved through :func:`resolve_profile_uuid`.
    When a profile resolves, its fields override the corresponding
    ``jina_embed_*`` / ``jina_api_*`` config values.

    Args:
        config: Optional RAG configuration

    Returns:
        JinaEmbedder if provider is 'jina' or a resolved profile UUID,
        MultimodalEmbedder otherwise.
    """
    config = config or get_settings()

    from triple_hybrid_rag.providers import config_with_profile_overrides, resolve_profile_uuid

    resolved = resolve_profile_uuid(config.rag_embed_provider, "embedding", config)
    if resolved:
        config = config_with_profile_overrides(config, "embedding", resolved)

    provider_name = config.rag_embed_provider.strip().lower().replace("-", "_")
    if provider_name == "local_vrag":
        from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder

        return LocalVisualRAGEmbedder(config)

    if provider_name == "jina":
        from triple_hybrid_rag.core.jina_embedder import JinaEmbedder

        return JinaEmbedder(config)

    if provider_name == "ollama":
        return OllamaEmbedder(config)

    if provider_name in {"local", "openai", "openai_compatible"}:
        return MultimodalEmbedder(config)

    raise ValueError(
        "Unsupported embedding provider "
        f"{config.rag_embed_provider!r}; expected local_vrag, local, jina, ollama, "
        "openai, openai-compatible, or openai_compatible"
    )


def reset_embedder() -> None:
    """Reset the embedder singleton (useful for testing and config reload)."""
    global _embedder_instance
    _embedder_instance = None


class OllamaEmbedder:
    """Embedding interface adapter for Ollama's native REST API.

    ``Ingestor`` calls embedders with ``embed_texts(..., raise_on_error=True)``.
    ``OllamaAdapter`` intentionally exposes a smaller provider interface, so this
    wrapper adds the legacy embedder signature without routing Ollama through the
    OpenAI-compatible endpoint.
    """

    provider = "ollama"

    def __init__(self, config: RAGConfig | None = None, *, adapter: Any | None = None) -> None:
        self.config = config or get_settings()
        if adapter is None:
            from triple_hybrid_rag.core.ollama_adapter import OllamaAdapter

            adapter = OllamaAdapter(self.config)
        self._adapter = adapter
        self.model = getattr(adapter, "embed_model", self.config.rag_ollama_embed_model)
        self.dim_store = int(self.config.rag_embed_dim_store)

    async def close(self) -> None:
        close = getattr(self._adapter, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result

    async def embed_texts(
        self,
        texts: list[str],
        normalize: bool = True,
        raise_on_error: bool = False,
    ) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = await self._adapter.embed_texts(texts)
            validate_embedding_batch(vectors, len(texts))
            normalized = [self._coerce_vector(vector) for vector in vectors]
            if normalize:
                normalized = [self._normalize(vector) for vector in normalized]
            validate_embedding_batch(normalized, len(texts))
            return normalized
        except Exception:
            if raise_on_error:
                raise
            logger.exception("Ollama embedding API error")
            return [[0.0] * self.dim_store for _ in texts]

    async def embed_text(self, text: str, normalize: bool = True) -> list[float]:
        embeddings = await self.embed_texts([text], normalize=normalize)
        return embeddings[0] if embeddings else [0.0] * self.dim_store

    async def embed_query(self, text: str) -> list[float]:
        """Query failures must reach retrieval tracing instead of becoming zero vectors."""
        vectors = await self.embed_texts([text], raise_on_error=True)
        validate_query_embedding(vectors)
        return vectors[0]

    async def embed_chunks(
        self,
        chunks: list[ChildChunk],
        include_images: bool = True,
    ) -> list[ChildChunk]:
        del include_images
        text_chunks = [chunk for chunk in chunks if chunk.text]
        if text_chunks:
            embeddings = await self.embed_texts([chunk.text for chunk in text_chunks])
            for chunk, embedding in zip(text_chunks, embeddings, strict=False):
                chunk.embedding = embedding
        return chunks

    def _coerce_vector(self, vector: Sequence[float]) -> list[float]:
        return [float(value) for value in vector]

    def _normalize(self, embedding: list[float]) -> list[float]:
        arr = np.array(embedding)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return cast(list[float], arr.tolist())


class MultimodalEmbedder:
    """
    Multimodal embedder supporting text and image inputs.

    Uses Qwen3-VL-Embedding via OpenAI-compatible API for:
    - Text embeddings
    - Image embeddings (direct vision encoding)
    - Mixed text+image embeddings
    """

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the embedder with configuration."""
        self.config = config or get_settings()
        self.api_base = self.config.rag_embed_api_base.rstrip("/")
        self.model = self.config.rag_embed_model
        self._standard_api = self.config.rag_embed_provider.lower().replace("-", "_") in {
            "openai",
            "openai_compatible",
        }
        self.batch_size = self.config.rag_embed_batch_size
        self.timeout = self.config.rag_embed_timeout
        self.dim_model = self.config.rag_embed_dim_model
        self.dim_store = self.config.rag_embed_dim_store
        self.use_matryoshka = self.config.rag_matryoshka_embeddings

        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers=(
                    {
                        "Authorization": f"Bearer {self.config.rag_embed_api_key or self.config.openai_api_key}"
                    }
                    if self._standard_api
                    and (self.config.rag_embed_api_key or self.config.openai_api_key)
                    else {}
                ),
            )
        return self._client

    async def close(self):
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _truncate_embedding(self, embedding: list[float]) -> list[float]:
        """
        Truncate embedding using Matryoshka property.

        Matryoshka embeddings maintain semantic meaning when truncated
        to smaller dimensions (2048 → 1024).
        """
        if not self.use_matryoshka:
            return embedding

        if len(embedding) <= self.dim_store:
            return embedding

        # Truncate and normalize
        truncated = embedding[: self.dim_store]
        norm = np.linalg.norm(truncated)
        if norm > 0:
            truncated = (np.array(truncated) / norm).tolist()

        return truncated

    async def embed_texts(
        self,
        texts: list[str],
        normalize: bool = True,
        raise_on_error: bool = False,
    ) -> list[list[float]]:
        """
        Embed a list of texts.

        Args:
            texts: List of text strings to embed
            normalize: Whether to L2 normalize embeddings

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        client = await self._get_client()
        all_embeddings = []

        effective_batch_size = max(1, self.batch_size)

        # Process in batches
        for i in range(0, len(texts), effective_batch_size):
            batch = texts[i : i + effective_batch_size]
            use_batch_endpoint = self.batch_size > 1
            endpoint = (
                "embeddings/batch"
                if use_batch_endpoint and not self._standard_api
                else "embeddings"
            )
            request_input: str | list[str] = batch if use_batch_endpoint else batch[0]

            try:
                response = await client.post(
                    f"{self.api_base}/{endpoint}",
                    json={
                        "model": self.model,
                        "input": request_input,
                        "encoding_format": "float",
                    },
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()

                data = response.json()
                raw_items = data["data"]
                if use_batch_endpoint:
                    raw_items = sorted(raw_items, key=lambda item: item.get("index", 0))
                if len(raw_items) != len(batch):
                    raise ValueError(
                        f"Embedding API returned {len(raw_items)} vectors for {len(batch)} inputs"
                    )
                batch_embeddings = [item["embedding"] for item in raw_items]

                validate_embedding_batch(batch_embeddings, len(batch))

                # Apply Matryoshka truncation
                batch_embeddings = [self._truncate_embedding(e) for e in batch_embeddings]

                if normalize:
                    batch_embeddings = [self._normalize(e) for e in batch_embeddings]

                validate_embedding_batch(batch_embeddings, len(batch))
                all_embeddings.extend(batch_embeddings)

            except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
                logger.error(f"Embedding API error: {e}")
                if raise_on_error:
                    raise
                # Return zero embeddings for failed batch
                all_embeddings.extend([[0.0] * self.dim_store] * len(batch))

        return all_embeddings

    async def embed_text(self, text: str, normalize: bool = True) -> list[float]:
        """Embed a single text string."""
        embeddings = await self.embed_texts([text], normalize=normalize)
        return embeddings[0] if embeddings else [0.0] * self.dim_store

    async def embed_query(self, text: str) -> list[float]:
        """Embed a retrieval query and propagate provider errors to the caller."""
        vectors = await self.embed_texts([text], raise_on_error=True)
        validate_query_embedding(vectors)
        return vectors[0]

    async def embed_images(
        self,
        images: list[bytes],
        normalize: bool = True,
    ) -> list[list[float]]:
        """
        Embed a list of images directly (multimodal).

        Args:
            images: List of image bytes (PNG/JPEG)
            normalize: Whether to L2 normalize embeddings

        Returns:
            List of embedding vectors
        """
        if not images:
            return []

        if not self.config.rag_multimodal_embedding_enabled:
            logger.warning("Multimodal embeddings disabled, returning zero vectors")
            return [[0.0] * self.dim_store] * len(images)

        client = await self._get_client()
        all_embeddings = []

        for image_bytes in images:
            try:
                # Encode image as base64
                b64_image = base64.b64encode(image_bytes).decode("utf-8")

                # Use vision-compatible endpoint
                response = await client.post(
                    f"{self.api_base}/embeddings",
                    json={
                        "model": self.model,
                        "input": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                            }
                        ],
                        "encoding_format": "float",
                    },
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()

                data = response.json()
                embedding = data["data"][0]["embedding"]
                embedding = self._truncate_embedding(embedding)

                if normalize:
                    embedding = self._normalize(embedding)

                all_embeddings.append(embedding)

            except httpx.HTTPError as e:
                logger.error(f"Image embedding API error: {e}")
                all_embeddings.append([0.0] * self.dim_store)

        return all_embeddings

    async def embed_image(self, image: bytes, normalize: bool = True) -> list[float]:
        """Embed a single image."""
        embeddings = await self.embed_images([image], normalize=normalize)
        return embeddings[0] if embeddings else [0.0] * self.dim_store

    async def embed_mixed(
        self,
        text: str,
        image: bytes,
        normalize: bool = True,
    ) -> list[float]:
        """
        Embed text and image together (joint representation).

        Uses multimodal model to create a unified embedding
        that captures both textual and visual information.
        """
        if not self.config.rag_multimodal_embedding_enabled:
            return await self.embed_text(text, normalize=normalize)

        client = await self._get_client()

        try:
            b64_image = base64.b64encode(image).decode("utf-8")

            response = await client.post(
                f"{self.api_base}/embeddings",
                json={
                    "model": self.model,
                    "input": [
                        {"type": "text", "text": text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                        },
                    ],
                    "encoding_format": "float",
                },
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            data = response.json()
            embedding = data["data"][0]["embedding"]
            embedding = self._truncate_embedding(embedding)

            if normalize:
                embedding = self._normalize(embedding)

            return embedding

        except httpx.HTTPError as e:
            logger.error(f"Mixed embedding API error: {e}")
            return [0.0] * self.dim_store

    async def embed_chunks(
        self,
        chunks: list[ChildChunk],
        include_images: bool = True,
    ) -> list[ChildChunk]:
        """
        Embed a list of child chunks (text and optionally images).

        Args:
            chunks: List of ChildChunk objects
            include_images: Whether to embed images separately

        Returns:
            Chunks with embeddings populated
        """
        # Separate text and image chunks
        text_chunks = []
        image_chunks = []

        for chunk in chunks:
            if chunk.image_data and include_images:
                image_chunks.append(chunk)
            else:
                text_chunks.append(chunk)

        # Embed text chunks
        if text_chunks:
            texts = [c.text for c in text_chunks]
            text_embeddings = await self.embed_texts(texts)

            for chunk, embedding in zip(text_chunks, text_embeddings, strict=False):
                chunk.embedding = embedding

        # Embed image chunks
        if image_chunks and self.config.rag_multimodal_embedding_enabled:
            images = [c.image_data for c in image_chunks if c.image_data is not None]
            image_embeddings = await self.embed_images(images)

            for chunk, embedding in zip(image_chunks, image_embeddings, strict=False):
                chunk.image_embedding = embedding
                # Also embed alt text if available
                if chunk.text and chunk.text != "[Image]":
                    chunk.embedding = await self.embed_text(chunk.text)

        return chunks

    def _normalize(self, embedding: list[float]) -> list[float]:
        """L2 normalize an embedding vector."""
        arr = np.array(embedding)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return cast(list[float], arr.tolist())

    def cosine_similarity(
        self,
        embedding1: list[float],
        embedding2: list[float],
    ) -> float:
        """Compute cosine similarity between two embeddings."""
        arr1 = np.array(embedding1)
        arr2 = np.array(embedding2)

        norm1 = np.linalg.norm(arr1)
        norm2 = np.linalg.norm(arr2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(arr1, arr2) / (norm1 * norm2))

    # ═══════════════════════════════════════════════════════════════════════════
    # CONCURRENT EMBEDDING (OPTIMIZATION)
    # ═══════════════════════════════════════════════════════════════════════════

    async def _embed_batch_aiohttp(
        self,
        session: aiohttp.ClientSession,
        batch: list[str],
        batch_index: int,
    ) -> tuple[int, list[list[float]]]:
        """
        Embed a single batch using aiohttp (for concurrent processing).

        Returns:
            Tuple of (batch_index, embeddings) for ordered reconstruction
        """
        try:
            async with session.post(
                f"{self.api_base}/embeddings",
                json={
                    "model": self.model,
                    "input": batch,
                    "encoding_format": "float",
                },
                headers={"Content-Type": "application/json"},
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"Embedding batch {batch_index} failed: {error_text}")
                    return (batch_index, [[0.0] * self.dim_store] * len(batch))

                data = await response.json()
                items = sorted(data["data"], key=lambda item: item.get("index", 0))
                embeddings = [item["embedding"] for item in items]

                validate_embedding_batch(embeddings, len(batch))

                # Apply Matryoshka truncation and normalization
                embeddings = [self._truncate_embedding(e) for e in embeddings]
                embeddings = [self._normalize(e) for e in embeddings]
                validate_embedding_batch(embeddings, len(batch))

                return (batch_index, embeddings)

        except Exception as e:
            logger.error(f"Embedding batch {batch_index} error: {e}")
            return (batch_index, [[0.0] * self.dim_store] * len(batch))

    async def embed_texts_concurrent(
        self,
        texts: list[str],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """
        Embed texts with concurrent batch processing using aiohttp.

        OPTIMIZATION: Sends multiple batches in parallel to maximize GPU utilization.
        Uses connection pooling for efficient HTTP handling.

        Args:
            texts: List of text strings to embed
            progress_callback: Optional callback(completed, total) for progress tracking

        Returns:
            List of embedding vectors (in same order as input)
        """
        if not texts:
            return []

        concurrent_batches = self.config.rag_embed_concurrent_batches

        # Create batches
        batches: list[tuple[int, list[str]]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batches.append((len(batches), batch))

        total_batches = len(batches)
        logger.info(
            f"Embedding {len(texts)} texts in {total_batches} batches "
            f"({concurrent_batches} concurrent)"
        )

        # Connection pooling for efficiency
        connector = aiohttp.TCPConnector(limit=concurrent_batches * 2)
        timeout = aiohttp.ClientTimeout(total=self.timeout)

        all_results: list[tuple[int, list[list[float]]]] = []
        completed = 0

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers=(
                {
                    "Authorization": f"Bearer {self.config.rag_embed_api_key or self.config.openai_api_key}"
                }
                if self._standard_api
                and (self.config.rag_embed_api_key or self.config.openai_api_key)
                else {}
            ),
        ) as session:
            # Process batches in groups of concurrent_batches
            for group_start in range(0, total_batches, concurrent_batches):
                group_end = min(group_start + concurrent_batches, total_batches)
                current_group = batches[group_start:group_end]

                # Fire all concurrent requests
                tasks = [
                    self._embed_batch_aiohttp(session, batch, idx) for idx, batch in current_group
                ]

                # Wait for group to complete
                group_results = await asyncio.gather(*tasks, return_exceptions=True)

                # Process results
                for result in group_results:
                    if isinstance(result, BaseException):
                        logger.error(f"Batch failed with exception: {result}")
                        continue
                    # Type-safe append after exception check
                    all_results.append(result)  # type: ignore[arg-type]

                completed += len(current_group)
                if progress_callback:
                    progress_callback(completed, total_batches)

        # Sort by batch index and flatten
        all_results.sort(key=lambda x: x[0])
        embeddings = []
        for _, batch_embeddings in all_results:
            embeddings.extend(batch_embeddings)

        return embeddings

    async def embed_chunks_concurrent(
        self,
        chunks: list[ChildChunk],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[ChildChunk]:
        """
        Embed chunks with concurrent batch processing.

        OPTIMIZATION: Uses concurrent embedding for text chunks.

        Args:
            chunks: List of ChildChunk objects
            progress_callback: Optional callback for progress tracking

        Returns:
            Chunks with embeddings populated
        """
        # Separate text and image chunks
        text_chunks = []
        image_chunks = []

        for chunk in chunks:
            if chunk.image_data:
                image_chunks.append(chunk)
            else:
                text_chunks.append(chunk)

        # Embed text chunks concurrently
        if text_chunks:
            texts = [c.text for c in text_chunks]
            text_embeddings = await self.embed_texts_concurrent(texts, progress_callback)

            for chunk, embedding in zip(text_chunks, text_embeddings, strict=False):
                chunk.embedding = embedding

        # Embed image chunks (sequential, usually fewer)
        if image_chunks and self.config.rag_multimodal_embedding_enabled:
            images = [c.image_data for c in image_chunks if c.image_data is not None]
            image_embeddings = await self.embed_images(images)

            for chunk, embedding in zip(image_chunks, image_embeddings, strict=False):
                chunk.image_embedding = embedding

        return chunks
