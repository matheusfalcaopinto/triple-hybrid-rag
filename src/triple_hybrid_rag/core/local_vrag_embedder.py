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
import base64
import logging
from collections.abc import Callable, Mapping
from typing import Any, cast

import aiohttp
import numpy as np

from triple_hybrid_rag.config import (
    RAGConfig,
    get_settings,
    normalize_local_vrag_api_base,
    should_verify_tls_for_url,
)
from triple_hybrid_rag.core.embedding_validation import (
    validate_embedding_batch,
    validate_query_embedding,
)
from triple_hybrid_rag.types import ChildChunk

logger = logging.getLogger(__name__)
AI_LOCAL_MAX_DATA_URL_BYTES = 10 * 1024 * 1024
AI_LOCAL_MAX_RETRIEVAL_BATCH_SIZE = 32
NEMOTRON_EMBED_EXACT_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"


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


class LocalVisualRAGEmbedder:
    """
    Local Visual RAG API embedder using aiohttp.

    Uses the local Visual RAG server for:
    - Text embeddings (nvidia/llama-nemotron-embed-vl-1b-v2)
    - Image embeddings (multimodal support)
    - Mixed text+image embeddings

    API uses ai-local JSON embedding requests.
    """

    def __init__(self, config: RAGConfig | None = None):
        """Initialize the local Visual RAG embedder with configuration."""
        self.config = config or get_settings()

        # Local Visual RAG API settings
        fallback_base = getattr(self.config, "local_vrag_api_base", "https://localhost:9443")
        api_base = _explicit_config_value(self.config, "rag_embed_api_base")
        if api_base is None:
            api_base = str(fallback_base or "https://localhost:9443")
        self.api_base = _local_vrag_service_base(api_base)
        self.verify_tls = should_verify_tls_for_url(self.api_base)
        self.model = self.config.rag_embed_model

        self.storage_dimensions = self.config.rag_embed_dim_store
        self.native_dimensions = self._expected_native_dimensions()
        self._validate_dimension_config()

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

    def _embeddings_endpoint(self) -> str:
        return f"{self.api_base}/v1/embeddings"

    def _models_endpoint(self) -> str:
        return f"{self.api_base}/v1/models"

    def _embedding_index_mode(self) -> str:
        return (
            str(getattr(self.config, "rag_embedding_index_mode", "legacy") or "legacy")
            .strip()
            .lower()
        )

    def _requires_loaded_revision_validation(self) -> bool:
        return self._embedding_index_mode() == "artifacts"

    def _expected_model_revision(self) -> str:
        return str(getattr(self.config, "rag_embed_model_revision", "") or "").strip()

    def _effective_batch_size(self) -> int:
        return min(max(1, int(self.batch_size or 1)), AI_LOCAL_MAX_RETRIEVAL_BATCH_SIZE)

    def _expected_native_dimensions(self) -> int:
        if self.model == NEMOTRON_EMBED_EXACT_MODEL:
            return 2048
        explicit_model_dimension = _explicit_config_value(self.config, "rag_embed_dim_model")
        if explicit_model_dimension is not None:
            return int(explicit_model_dimension)
        return int(self.storage_dimensions)

    def _validate_dimension_config(self) -> None:
        if self.storage_dimensions != self.native_dimensions:
            raise ValueError(
                "Local Visual RAG embedding dimension configuration is incompatible for "
                f"model {self.model!r}: model dimension {self.native_dimensions}, "
                f"storage dimension {self.storage_dimensions}"
            )

    def _build_text_payload(self, batch: list[str], is_query: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "input": batch,
            "task": "retrieval.query" if is_query else "retrieval.passage",
            "encoding_format": "float",
        }

    def _build_image_payload(self, image: bytes, text: str | None) -> dict[str, Any]:
        item: dict[str, str] = {"image": _image_data_url(image)}
        if text:
            item["text"] = text
        return {
            "model": self.model,
            "input": [item],
            "task": "retrieval.passage",
            "encoding_format": "float",
        }

    def _validate_response_model(self, result: dict[Any, Any]) -> None:
        if self.model == NEMOTRON_EMBED_EXACT_MODEL and result.get("model") != self.model:
            raise ValueError("Local Visual RAG embedding response model does not match request")

    def _catalog_entry_matches_model(self, entry: Mapping[str, Any]) -> bool:
        if entry.get("id") == self.model or entry.get("model") == self.model:
            return True
        aliases = entry.get("aliases")
        return isinstance(aliases, list) and self.model in aliases

    def _extract_loaded_revision(self, catalog: Mapping[str, Any]) -> str | None:
        raw_items = catalog.get("data")
        if raw_items is None:
            raw_items = catalog.get("models")
        if not isinstance(raw_items, list):
            raise ValueError("Local Visual RAG model catalog response missing data list")

        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                continue
            if not self._catalog_entry_matches_model(raw_item):
                continue
            loaded_revision = raw_item.get("loaded_revision")
            if loaded_revision is None:
                metadata = raw_item.get("metadata")
                if isinstance(metadata, dict):
                    loaded_revision = metadata.get("loaded_revision")
            if loaded_revision is None:
                return None
            loaded_revision_text = str(loaded_revision).strip()
            return loaded_revision_text or None
        return None

    async def _validate_loaded_revision(self, session: aiohttp.ClientSession) -> None:
        if not self._requires_loaded_revision_validation():
            return

        expected_revision = self._expected_model_revision()
        if not expected_revision:
            raise ValueError(
                "Local Visual RAG embedding artifacts mode requires "
                f"rag_embed_model_revision for model {self.model!r}"
            )

        async with session.get(self._models_endpoint()) as response:
            if response.status != 200:
                raise RuntimeError(
                    "Local Visual RAG model catalog request failed while validating "
                    f"model {self.model!r}: HTTP {response.status}"
                )
            catalog = await response.json()

        if not isinstance(catalog, dict):
            raise ValueError("Local Visual RAG model catalog response is malformed")
        loaded_revision = self._extract_loaded_revision(catalog)
        if loaded_revision is None:
            raise ValueError(
                f"Local Visual RAG model catalog missing loaded_revision for model {self.model!r}"
            )
        if loaded_revision != expected_revision:
            raise ValueError(
                "Local Visual RAG model revision mismatch for "
                f"model {self.model!r}: expected {expected_revision!r}, "
                f"loaded {loaded_revision!r}"
            )

    def _validate_embedding_dimensions(self, vectors: list[list[float]]) -> None:
        for vector in vectors:
            if len(vector) != self.native_dimensions:
                raise ValueError(
                    "Local Visual RAG embedding response returned "
                    f"{len(vector)} dimensions; expected {self.native_dimensions}"
                )

    def _extract_text_embeddings(
        self,
        result: dict[Any, Any],
        expected_count: int,
    ) -> list[list[float]]:
        raw_items = result.get("data")
        if isinstance(raw_items, list):
            if len(raw_items) != expected_count:
                raise ValueError(
                    "Local Visual RAG embedding response returned "
                    f"{len(raw_items)} vectors for {expected_count} inputs"
                )
            indexed: dict[int, list[float]] = {}
            for item in raw_items:
                if not isinstance(item, dict):
                    raise ValueError("Local Visual RAG embedding response item is malformed")
                index = item.get("index")
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or not 0 <= index < expected_count
                ):
                    raise ValueError("Local Visual RAG embedding response returned invalid index")
                if index in indexed:
                    raise ValueError("Local Visual RAG embedding response returned duplicate index")
                embedding = item.get("embedding")
                if not isinstance(embedding, list):
                    raise ValueError("Local Visual RAG embedding response item missing embedding")
                indexed[index] = embedding
            return [indexed[index] for index in range(expected_count)]

        if expected_count == 1:
            embedding = result.get("embedding")
            if not isinstance(embedding, list):
                raise ValueError("Local Visual RAG single embedding response missing embedding")
            return [embedding]

        raise ValueError("Local Visual RAG batch embedding response missing data list")

    async def health_check(self) -> dict[Any, Any]:
        """Check server health and verify text embedding inference works."""
        health: dict[Any, Any] = {}
        try:
            session = await self._get_session()
            async with session.get(f"{self.api_base}/health") as response:
                if response.status != 200:
                    return {
                        "status": "unhealthy",
                        "ready": False,
                        "error": f"HTTP {response.status}",
                        "inference": {"ok": False, "reason": "health_endpoint_failed"},
                    }
                health = cast(dict[Any, Any], await response.json())

            embeddings = await self.embed_texts(
                ["triple hybrid rag embedding readiness probe"],
                is_query=True,
                normalize=False,
                raise_on_error=True,
            )
            vector = embeddings[0] if embeddings else []
            if not vector or all(float(value) == 0.0 for value in vector):
                raise RuntimeError("embedding probe returned an empty or zero vector")
            health.update(
                {
                    "status": "ready",
                    "ready": True,
                    "inference": {
                        "ok": True,
                        "operation": "embed_query",
                        "dimensions": len(vector),
                    },
                }
            )
            return health
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "ready": False,
                "error": str(e),
                "health": health,
                "inference": {"ok": False, "operation": "embed_query"},
            }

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
            List of native-dimension embedding vectors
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
                payload = self._build_text_payload(batch, is_query)

                async with session.post(
                    self._embeddings_endpoint(),
                    json=payload,
                ) as response:
                    if response.status != 200:
                        logger.error(
                            "Embedding API error for model %r: HTTP %s",
                            self.model,
                            response.status,
                        )
                        raise RuntimeError(
                            "Local Visual RAG embedding request failed for "
                            f"model {self.model!r}: HTTP {response.status}"
                        )

                    result = await response.json()

                self._validate_response_model(result)
                batch_embeddings = self._extract_text_embeddings(result, len(batch))

                validate_embedding_batch(batch_embeddings, len(batch))
                self._validate_embedding_dimensions(batch_embeddings)
                await self._validate_loaded_revision(session)

                for emb in batch_embeddings:
                    if normalize:
                        emb = self._normalize(emb)
                    validate_embedding_batch([emb], 1)
                    self._validate_embedding_dimensions([emb])
                    all_embeddings.append(emb)

            except (
                aiohttp.ClientError,
                TimeoutError,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
            ) as e:
                logger.error("Local Visual RAG Embedding API error: %s", e)
                raise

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
        vectors = await self.embed_texts(
            [query], is_query=True, normalize=normalize, raise_on_error=True
        )
        validate_query_embedding(vectors)
        return vectors[0]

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
            Native-dimension embedding vector
        """
        try:
            session = await self._get_session()

            payload = self._build_image_payload(image, text)

            async with session.post(
                self._embeddings_endpoint(),
                json=payload,
            ) as response:
                if response.status != 200:
                    logger.error(
                        "Image embedding API error for model %r: HTTP %s",
                        self.model,
                        response.status,
                    )
                    raise RuntimeError(
                        "Local Visual RAG image embedding request failed for "
                        f"model {self.model!r}: HTTP {response.status}"
                    )

                result = await response.json()

            self._validate_response_model(result)
            embedding = self._extract_text_embeddings(result, 1)[0]
            validate_embedding_batch([embedding], 1)
            self._validate_embedding_dimensions([embedding])
            await self._validate_loaded_revision(session)

            if normalize:
                embedding = self._normalize(embedding)
                validate_embedding_batch([embedding], 1)
                self._validate_embedding_dimensions([embedding])

            return cast(list[float], embedding)

        except (
            aiohttp.ClientError,
            TimeoutError,
            KeyError,
            TypeError,
            ValueError,
            RuntimeError,
        ) as e:
            logger.error("Local Visual RAG Image Embedding API error: %s", e)
            raise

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


def _image_data_url(image: bytes) -> str:
    media_type = _image_media_type(image)
    data_url = f"data:{media_type};base64,{base64.b64encode(image).decode('ascii')}"
    if len(data_url.encode("utf-8")) > AI_LOCAL_MAX_DATA_URL_BYTES:
        raise ValueError("Local Visual RAG image payload exceeds ai-local data URL limit")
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
