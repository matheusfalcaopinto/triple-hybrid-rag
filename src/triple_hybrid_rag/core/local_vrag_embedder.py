"""
Local Visual RAG Embedder

Multimodal embedder using the local Visual RAG API server:
- Text embeddings via Nemotron-Embed-VL-1B (2048-dim)
- Image embeddings (direct multimodal support)
- No rate limits (local deployment)
- L2 normalization for cosine similarity

Uses aiohttp for async HTTP requests (httpx has issues with form data).
"""

import asyncio
import logging
from collections.abc import Callable
from typing import Any, cast

import aiohttp
import numpy as np

from triple_hybrid_rag.config import (
    RAGConfig,
    get_settings,
    normalize_local_vrag_api_base,
    should_verify_tls_for_url,
)
from triple_hybrid_rag.types import ChildChunk

logger = logging.getLogger(__name__)


class LocalVisualRAGEmbedder:
    """
    Local Visual RAG API embedder using aiohttp.

    Uses the local Visual RAG server for:
    - Text embeddings (nvidia/llama-nemotron-embed-vl-1b-v2)
    - Image embeddings (multimodal support)
    - Mixed text+image embeddings

    API uses multipart/form-data format.
    """

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the local Visual RAG embedder with configuration."""
        self.config = config or get_settings()

        # Local Visual RAG API settings
        self.api_base = normalize_local_vrag_api_base(
            getattr(self.config, "local_vrag_api_base", "https://localhost:9443")
        )
        self.verify_tls = should_verify_tls_for_url(self.api_base)

        # Native dimension is 2048, storage dimension from config
        self.native_dimensions = 2048
        self.storage_dimensions = self.config.rag_embed_dim_store  # Usually 1024

        # Batch settings
        self.batch_size = self.config.rag_embed_batch_size
        self.timeout = aiohttp.ClientTimeout(
            total=getattr(self.config, "local_vrag_timeout", 120.0)
        )

        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(ssl=self.verify_tls)
            self._session = aiohttp.ClientSession(timeout=self.timeout, connector=connector)
        return self._session

    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _text_embeddings_endpoint(self) -> str:
        endpoint = "embeddings/batch" if self.batch_size > 1 else "embeddings"
        return f"{self.api_base}/v1/{endpoint}"

    def _effective_batch_size(self) -> int:
        return max(1, self.batch_size)

    def _build_text_form(self, batch: list[str], is_query: bool) -> aiohttp.FormData:
        form = aiohttp.FormData()
        form.add_field("is_query", str(is_query).lower())
        if self.batch_size > 1:
            for text in batch:
                form.add_field("texts", text)
        else:
            form.add_field("text", batch[0])
        return form

    def _extract_text_embeddings(
        self,
        result: dict[Any, Any],
        expected_count: int,
    ) -> list[list[float]]:
        if self.batch_size <= 1:
            embedding = result.get("embedding")
            if not isinstance(embedding, list):
                raise ValueError("Local Visual RAG single embedding response missing embedding")
            return [embedding]

        raw_items = result.get("data")
        if not isinstance(raw_items, list):
            raise ValueError("Local Visual RAG batch embedding response missing data list")
        items = sorted(
            raw_items,
            key=lambda item: item.get("index", raw_items.index(item))
            if isinstance(item, dict)
            else raw_items.index(item),
        )
        embeddings = [item["embedding"] for item in items if isinstance(item, dict)]
        if len(embeddings) != expected_count:
            raise ValueError(
                "Local Visual RAG embedding response returned "
                f"{len(embeddings)} vectors for {expected_count} inputs"
            )
        return embeddings

    async def health_check(self) -> dict[Any, Any]:
        """Check server health status."""
        try:
            session = await self._get_session()
            async with session.get(f"{self.api_base}/health") as response:
                if response.status == 200:
                    return cast(dict[Any, Any], await response.json())
                return {"status": "unhealthy", "error": f"HTTP {response.status}"}
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {"status": "unhealthy", "error": str(e)}

    async def embed_texts(
        self,
        texts: list[str],
        is_query: bool = False,
        normalize: bool = True,
        raise_on_error: bool = False,
    ) -> list[list[float]]:
        """
        Embed a list of texts using local Visual RAG API.

        Args:
            texts: List of text strings to embed
            is_query: True for query embedding, False for document embedding
            normalize: Whether to L2 normalize embeddings
            raise_on_error: Raise exception on API error

        Returns:
            List of embedding vectors (truncated to storage_dimensions)
        """
        if not texts:
            return []

        all_embeddings = []
        session = await self._get_session()

        # Process in batches using the configured text embedding endpoint
        effective_batch_size = self._effective_batch_size()
        for i in range(0, len(texts), effective_batch_size):
            batch = texts[i : i + effective_batch_size]

            try:
                form = self._build_text_form(batch, is_query)

                async with session.post(
                    self._text_embeddings_endpoint(),
                    data=form,
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        logger.error(f"Embedding API error: {response.status} - {error_text}")
                        if raise_on_error:
                            raise RuntimeError(f"Embedding API error: {response.status}")
                        all_embeddings.extend([[0.0] * self.storage_dimensions] * len(batch))
                        continue

                    result = await response.json()

                batch_embeddings = self._extract_text_embeddings(result, len(batch))

                # Normalize and truncate
                for emb in batch_embeddings:
                    if normalize:
                        emb = self._normalize(emb)
                    # Truncate to storage dimensions
                    emb = emb[: self.storage_dimensions]
                    all_embeddings.append(emb)

            except (aiohttp.ClientError, TimeoutError, KeyError, TypeError, ValueError) as e:
                logger.error(f"Local Visual RAG Embedding API error: {e}")
                if raise_on_error:
                    raise
                # Return zero embeddings for failed batch
                all_embeddings.extend([[0.0] * self.storage_dimensions] * len(batch))

        return all_embeddings

    async def embed_text(
        self,
        text: str,
        is_query: bool = False,
        normalize: bool = True,
    ) -> list[float]:
        """Embed a single text string."""
        embeddings = await self.embed_texts([text], is_query=is_query, normalize=normalize)
        return embeddings[0] if embeddings else [0.0] * self.storage_dimensions

    async def embed_query(self, query: str, normalize: bool = True) -> list[float]:
        """
        Embed a query string using query-specific mode.

        Uses is_query=true for optimal query embeddings.
        """
        return await self.embed_text(query, is_query=True, normalize=normalize)

    async def embed_image(
        self,
        image: bytes,
        text: str | None = None,
        normalize: bool = True,
    ) -> list[float]:
        """
        Embed an image, optionally with associated text.

        Args:
            image: Image bytes (PNG/JPEG)
            text: Optional text to embed together with image
            normalize: Whether to L2 normalize embedding

        Returns:
            Embedding vector (truncated to storage_dimensions)
        """
        try:
            session = await self._get_session()

            # Build multipart form data
            form = aiohttp.FormData()
            form.add_field("is_query", "false")
            form.add_field("file", image, filename="image.png", content_type="image/png")
            if text:
                form.add_field("text", text)

            async with session.post(
                f"{self.api_base}/v1/embeddings",
                data=form,
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"Image embedding API error: {response.status} - {error_text}")
                    return [0.0] * self.storage_dimensions

                result = await response.json()

            embedding = result["embedding"]

            if normalize:
                embedding = self._normalize(embedding)

            # Truncate to storage dimensions
            return cast(list[float], embedding[: self.storage_dimensions])

        except (aiohttp.ClientError, TimeoutError) as e:
            logger.error(f"Local Visual RAG Image Embedding API error: {e}")
            return [0.0] * self.storage_dimensions

    async def embed_images(
        self,
        images: list[bytes],
        normalize: bool = True,
    ) -> list[list[float]]:
        """
        Embed multiple images.

        Note: Images are processed individually since batch endpoint
        doesn't support images.

        Args:
            images: List of image bytes (PNG/JPEG)
            normalize: Whether to L2 normalize embeddings

        Returns:
            List of embedding vectors
        """
        if not images:
            return []

        # Process images concurrently with semaphore
        semaphore = asyncio.Semaphore(4)  # Limit concurrency

        async def embed_single(img: bytes) -> list[float]:
            async with semaphore:
                return await self.embed_image(img, normalize=normalize)

        tasks = [embed_single(img) for img in images]
        return await asyncio.gather(*tasks)

    async def embed_mixed(
        self,
        text: str,
        image: bytes,
        normalize: bool = True,
    ) -> list[float]:
        """
        Embed text and image together.

        The API natively supports text+image combined embedding.
        """
        return await self.embed_image(image, text=text, normalize=normalize)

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

        # Embed text chunks (document mode)
        if text_chunks:
            texts = [c.text for c in text_chunks]
            text_embeddings = await self.embed_texts(texts, is_query=False)

            for chunk, embedding in zip(text_chunks, text_embeddings, strict=False):
                chunk.embedding = embedding

        # Embed image chunks
        if image_chunks:
            images = [cast(bytes, c.image_data) for c in image_chunks]
            image_embeddings = await self.embed_images(images)

            for chunk, embedding in zip(image_chunks, image_embeddings, strict=False):
                chunk.image_embedding = embedding
                # Also embed alt text if available
                if chunk.text and chunk.text not in ("[Image]", f"[Image from page {chunk.page}]"):
                    chunk.embedding = await self.embed_text(chunk.text, is_query=False)

        return chunks

    async def embed_texts_concurrent(
        self,
        texts: list[str],
        is_query: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """
        Embed texts with concurrent batch processing.

        Args:
            texts: List of text strings to embed
            is_query: True for query embedding
            progress_callback: Optional callback(completed, total)

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        # Create batches
        batches = []
        effective_batch_size = self._effective_batch_size()
        for i in range(0, len(texts), effective_batch_size):
            batches.append((i // effective_batch_size, texts[i : i + effective_batch_size]))

        total_batches = len(batches)
        logger.info(f"Local Visual RAG: Embedding {len(texts)} texts in {total_batches} batches")

        # Process batches concurrently with semaphore
        semaphore = asyncio.Semaphore(4)
        completed = 0

        async def process_batch(batch_idx: int, batch: list[str]) -> tuple[int, list[list[float]]]:
            nonlocal completed
            async with semaphore:
                embeddings = await self.embed_texts(batch, is_query=is_query)
                completed += 1
                if progress_callback:
                    progress_callback(completed, total_batches)
                return batch_idx, embeddings

        tasks = [process_batch(idx, batch) for idx, batch in batches]
        batch_results = await asyncio.gather(*tasks)

        # Sort by batch index and flatten
        batch_results = sorted(batch_results, key=lambda x: x[0])
        embeddings = []
        for _, batch_embeddings in batch_results:
            embeddings.extend(batch_embeddings)

        return embeddings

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
