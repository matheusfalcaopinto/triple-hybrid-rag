"""Retrieval store adapters for vector, lexical, and hybrid candidates.

The Postgres adapters wrap the existing pgvector and FTS RPCs without making a
new database backend mandatory. Optional external vector stores construct
SDK-free HTTP clients lazily while preserving injected-client test seams.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg

from triple_hybrid_rag.capabilities import GateEvidenceValue, resolve_capability
from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import EmbeddingArtifact
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.types import Modality, SearchChannel, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_POSTGRES_VECTOR_DIMENSIONS = 1024


class StoreCompatibilityError(ValueError):
    """Raised before a store call would cross incompatible namespaces/models."""


@dataclass(frozen=True)
class StoreCompatibility:
    """Compatibility envelope checked before store IO."""

    tenant_id: str
    dimensions: int | None = None
    model_id: str | None = None
    namespace: str | None = None


@dataclass(frozen=True)
class HybridSearchResult:
    """Dense and lexical candidates generated under one tenant namespace."""

    dense: list[SearchResult]
    lexical: list[SearchResult]

    @property
    def all_candidates(self) -> list[SearchResult]:
        """Return candidates in channel order for callers that do their own fusion."""

        return [*self.dense, *self.lexical]


@dataclass(frozen=True)
class _BM25Document:
    key: object
    text: str
    tenant_id: str
    tokens: list[str]
    metadata: dict[str, Any]
    page: int | None = None
    collection: str | None = None
    parent_id: object | None = None
    document_id: object | None = None
    modality: Modality = Modality.TEXT


class PostgresVectorStore:
    """pgvector-backed adapter around the existing Postgres semantic RPC."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        config: RAGConfig | None = None,
        expected_dimensions: int | None = None,
        expected_model_id: str | None = None,
        namespace_prefix: str = "tenant",
    ) -> None:
        self.pool = pool
        self.config = config or get_settings()
        self.expected_dimensions = expected_dimensions or self.config.rag_embed_dim_store
        self.expected_model_id = expected_model_id or _configured_embedding_model_id(self.config)
        self.namespace_prefix = namespace_prefix

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        """Update existing child chunk vectors for compatible embedding artifacts."""

        if not embeddings:
            return
        for embedding in embeddings:
            self._assert_embedding_compatible(embedding)
            if embedding.vector is None:
                raise StoreCompatibilityError("postgres pgvector upsert requires inline vectors")
            if embedding.chunk_id is None:
                raise StoreCompatibilityError("postgres pgvector upsert requires chunk_id")
        rows = [
            (
                _vector_literal(list(embedding.vector or [])),
                embedding.model_id,
                embedding.dimensions,
                embedding.chunk_id,
                embedding.tenant_id,
            )
            for embedding in embeddings
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(
                """
                UPDATE rag_child_chunks
                SET embedding_1024 = $1::vector,
                    metadata = COALESCE(metadata, '{}'::jsonb) || jsonb_build_object(
                        'embedding_model_id', $2,
                        'embedding_dimensions', $3
                    )
                WHERE id = $4::uuid AND tenant_id = $5
                """,
                rows,
            )

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search pgvector after fail-fast tenant/model/dimension validation."""

        compatibility = StoreCompatibility(
            tenant_id=tenant_id,
            dimensions=_filter_int(filters, "dimensions") or self.expected_dimensions,
            model_id=_filter_str(filters, "model_id") or _filter_str(filters, "embedding_model_id"),
            namespace=_filter_str(filters, "namespace"),
        )
        self.assert_query_compatible(query_vector, compatibility=compatibility, filters=filters)
        collection = _filter_str(filters, "collection")
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM rag_semantic_search($1, $2::vector, $3, $4)",
                tenant_id,
                _vector_literal([float(value) for value in query_vector]),
                top_k,
                collection,
            )
        return [
            _row_to_result(row, SearchChannel.SEMANTIC, "similarity", tenant_id=tenant_id)
            for row in rows
        ]

    def assert_query_compatible(
        self,
        query_vector: Sequence[float],
        *,
        compatibility: StoreCompatibility,
        filters: Mapping[str, Any] | None = None,
    ) -> None:
        """Reject incompatible query vectors before any SQL is attempted."""

        _assert_tenant_namespace(
            tenant_id=compatibility.tenant_id,
            namespace=compatibility.namespace,
            namespace_prefix=self.namespace_prefix,
            filters=filters,
        )
        expected_dimensions = compatibility.dimensions or self.expected_dimensions
        if expected_dimensions <= 0:
            raise StoreCompatibilityError("expected vector dimensions must be greater than zero")
        if len(query_vector) != expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"query has {len(query_vector)}, expected {expected_dimensions}"
            )
        if expected_dimensions != self.expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"store expects {self.expected_dimensions}, request expects {expected_dimensions}"
            )
        if compatibility.model_id is not None and compatibility.model_id != self.expected_model_id:
            raise StoreCompatibilityError(
                "embedding model mismatch: "
                f"store expects {self.expected_model_id}, request provided {compatibility.model_id}"
            )

    def _assert_embedding_compatible(self, embedding: EmbeddingArtifact) -> None:
        if embedding.dimensions != self.expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"artifact has {embedding.dimensions}, store expects {self.expected_dimensions}"
            )
        if embedding.model_id != self.expected_model_id:
            raise StoreCompatibilityError(
                "embedding model mismatch: "
                f"artifact has {embedding.model_id}, store expects {self.expected_model_id}"
            )
        _assert_tenant_namespace(
            tenant_id=embedding.tenant_id,
            namespace=f"{self.namespace_prefix}:{embedding.tenant_id}",
            namespace_prefix=self.namespace_prefix,
            filters=None,
        )


class PostgresLexicalStore:
    """Postgres FTS adapter around the existing lexical RPC."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        namespace_prefix: str = "tenant",
    ) -> None:
        self.pool = pool
        self.namespace_prefix = namespace_prefix

    async def search_text(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search Postgres FTS with tenant namespace validation."""

        _assert_tenant_namespace(
            tenant_id=tenant_id,
            namespace=_filter_str(filters, "namespace"),
            namespace_prefix=self.namespace_prefix,
            filters=filters,
        )
        collection = _filter_str(filters, "collection")
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM rag_lexical_search($1, $2, $3, $4)",
                tenant_id,
                query,
                top_k,
                collection,
            )
        return [
            _row_to_result(row, SearchChannel.LEXICAL, "rank", tenant_id=tenant_id) for row in rows
        ]


class BM25LexicalStore:
    """In-memory BM25 lexical adapter gated by config and eval evidence."""

    def __init__(
        self,
        *,
        documents: Sequence[SearchResult | Mapping[str, Any]] = (),
        config: RAGConfig | None = None,
        eval_gate_status: Mapping[str, GateEvidenceValue] | None = None,
        bm25_factory: Any | None = None,
        eval_gate_binding: EvalGateBinding | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.eval_gate_status = eval_gate_status
        self._bm25_factory = bm25_factory
        self.eval_gate_binding = eval_gate_binding
        self._documents = [_bm25_document(document) for document in documents]
        self._ranker: Any | None = None

    async def replace_documents(
        self, documents: Sequence[SearchResult | Mapping[str, Any]]
    ) -> None:
        """Replace the in-memory BM25 corpus used by subsequent searches."""

        self._documents = [_bm25_document(document) for document in documents]
        self._ranker = None

    async def search_text(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return BM25-ranked lexical results or an empty safe fallback."""

        _assert_tenant_namespace(
            tenant_id=tenant_id,
            namespace=_filter_str(filters, "namespace"),
            filters=filters,
        )
        if top_k <= 0:
            return []
        resolution = resolve_capability(
            "bm25",
            config=self.config,
            eval_gate_status=self.eval_gate_status,
            eval_gate_binding=self.eval_gate_binding,
        )
        if not resolution.enabled:
            logger.info(
                "BM25 lexical backend disabled; falling back to empty results: %s (%s=%s)",
                resolution.reason,
                resolution.gate_id,
                resolution.gate_status,
            )
            return []
        query_tokens = _bm25_tokenize(query)
        if not query_tokens or not self._documents:
            return []
        ranker = self._get_ranker()
        if ranker is None:
            return []
        try:
            raw_scores = ranker.get_scores(query_tokens)
        except Exception as exc:
            logger.error("BM25 scoring failed; falling back to empty results: %s", _safe_error(exc))
            return []
        collection = _filter_str(filters, "collection")
        scored: list[tuple[float, _BM25Document]] = []
        for score, document in zip(raw_scores, self._documents, strict=False):
            score_value = _score_float(score)
            if score_value <= 0.0 or document.tenant_id != tenant_id:
                continue
            if collection is not None and document.collection != collection:
                continue
            scored.append((score_value, document))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [_bm25_result(document, score, tenant_id) for score, document in scored[:top_k]]

    def _get_ranker(self) -> Any | None:
        if self._ranker is not None:
            return self._ranker
        if not self._documents:
            return None
        factory = self._bm25_factory or _load_bm25_factory()
        if factory is None:
            return None
        try:
            self._ranker = factory([document.tokens for document in self._documents])
        except Exception as exc:
            logger.error(
                "BM25 index creation failed; falling back to empty results: %s", _safe_error(exc)
            )
            self._ranker = None
        return self._ranker


class HybridRetrievalStore:
    """Generate dense and lexical candidates under one tenant namespace."""

    def __init__(self, vector_store: Any, lexical_store: Any) -> None:
        self.vector_store = vector_store
        self.lexical_store = lexical_store

    async def search(
        self,
        *,
        query: str,
        query_vector: Sequence[float],
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> HybridSearchResult:
        """Return tenant-filtered dense and lexical candidates."""

        dense = await _maybe_await(
            self.vector_store.search_vector(
                query_vector,
                tenant_id=tenant_id,
                top_k=top_k,
                filters=filters,
            )
        )
        lexical = await _maybe_await(
            self.lexical_store.search_text(
                query,
                tenant_id=tenant_id,
                top_k=top_k,
                filters=filters,
            )
        )
        return HybridSearchResult(dense=list(dense), lexical=list(lexical))


class ExternalVectorStoreScaffold:
    """SDK-free scaffold for optional external vector backends."""

    def __init__(
        self,
        *,
        provider_name: str,
        client: Any | None = None,
        collection: str | None = None,
        expected_dimensions: int = DEFAULT_POSTGRES_VECTOR_DIMENSIONS,
        expected_model_id: str | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.client = client
        self.collection = collection
        self.expected_dimensions = expected_dimensions
        self.expected_model_id = expected_model_id

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        """Delegate to an injected client when a caller opts into the scaffold."""

        client = self._client()
        upsert = getattr(client, "upsert_embeddings", None) or getattr(client, "upsert", None)
        if upsert is None:
            raise StoreCompatibilityError(f"{self.provider_name} client does not expose upsert")
        await _maybe_await(upsert(embeddings, collection=self.collection))

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Delegate vector search to an injected client after local checks."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        if len(query_vector) != self.expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"query has {len(query_vector)}, expected {self.expected_dimensions}"
            )
        requested_model = _filter_str(filters, "model_id") or _filter_str(
            filters, "embedding_model_id"
        )
        if self.expected_model_id and requested_model and requested_model != self.expected_model_id:
            raise StoreCompatibilityError(
                "embedding model mismatch: "
                f"store expects {self.expected_model_id}, request provided {requested_model}"
            )
        client = self._client()
        search = getattr(client, "search_vector", None) or getattr(client, "search", None)
        if search is None:
            raise StoreCompatibilityError(
                f"{self.provider_name} client does not expose vector search"
            )
        raw = await _maybe_await(
            search(
                query_vector,
                tenant_id=tenant_id,
                top_k=top_k,
                filters=dict(filters or {}),
                collection=self.collection,
            )
        )
        return [_coerce_result(result, SearchChannel.SEMANTIC, tenant_id) for result in raw]

    def _client(self) -> Any:
        if self.client is None:
            raise StoreCompatibilityError(
                f"{self.provider_name} vector store requires an injected SDK client"
            )
        return self.client


class ExternalVectorStoreError(StoreCompatibilityError):
    """Raised when an external vector provider reports an operation failure."""


@dataclass(frozen=True)
class VectorStoreHealth:
    """Side-effect-free provider health/readiness summary."""

    provider_name: str
    ready: bool
    status: str
    conditions: dict[str, bool]
    message: str = ""


class _HttpVectorClient:
    def __init__(self, *, base_url: str, api_key: str = "", timeout: float = 10.0) -> None:
        import httpx

        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers=_auth_headers(api_key),
            follow_redirects=False,
        )

    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self._client.request(method, path, **kwargs)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json() if response.content else {}

    async def close(self) -> None:
        await self._client.aclose()


class _ExternalHttpVectorStore:
    def __init__(
        self,
        *,
        provider_name: str,
        client: Any | None = None,
        url: str = "",
        api_key: str = "",
        collection: str,
        expected_dimensions: int = DEFAULT_POSTGRES_VECTOR_DIMENSIONS,
        expected_model_id: str | None = None,
        namespace_prefix: str = "tenant",
        timeout: float = 10.0,
    ) -> None:
        self.provider_name = provider_name
        self.client = client
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.collection = collection
        self.expected_dimensions = expected_dimensions
        self.expected_model_id = expected_model_id
        self.namespace_prefix = namespace_prefix
        self.timeout = timeout

    async def close(self) -> None:
        close = getattr(self.client, "close", None) or getattr(self.client, "aclose", None)
        if close is not None:
            await _maybe_await(close())

    async def health(self) -> VectorStoreHealth:
        try:
            dimensions_ok = await self.ensure_collection()
        except StoreCompatibilityError as exc:
            return VectorStoreHealth(
                provider_name=self.provider_name,
                ready=False,
                status="not_ready",
                conditions={"Reachable": False, "DimensionsCompatible": False, "Ready": False},
                message=str(exc),
            )
        return VectorStoreHealth(
            provider_name=self.provider_name,
            ready=dimensions_ok,
            status="ready" if dimensions_ok else "not_ready",
            conditions={
                "Reachable": True,
                "DimensionsCompatible": dimensions_ok,
                "Ready": dimensions_ok,
            },
        )

    async def ensure_collection(self) -> bool:
        raise ExternalVectorStoreError(
            f"{type(self).__name__} must provide an ensure_collection implementation"
        )

    def _assert_embedding_compatible(self, embedding: EmbeddingArtifact) -> None:
        if embedding.vector is None:
            raise StoreCompatibilityError(f"{self.provider_name} upsert requires inline vectors")
        if embedding.dimensions != self.expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"artifact has {embedding.dimensions}, store expects {self.expected_dimensions}"
            )
        if self.expected_model_id and embedding.model_id != self.expected_model_id:
            raise StoreCompatibilityError(
                "embedding model mismatch: "
                f"artifact has {embedding.model_id}, store expects {self.expected_model_id}"
            )

    def _assert_query_compatible(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        filters: Mapping[str, Any] | None,
    ) -> None:
        _assert_tenant_namespace(
            tenant_id=tenant_id,
            namespace=_filter_str(filters, "namespace"),
            namespace_prefix=self.namespace_prefix,
            filters=filters,
        )
        if len(query_vector) != self.expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"query has {len(query_vector)}, expected {self.expected_dimensions}"
            )
        requested_dimensions = _filter_int(filters, "dimensions")
        if requested_dimensions and requested_dimensions != self.expected_dimensions:
            raise StoreCompatibilityError(
                "embedding dimension mismatch: "
                f"store expects {self.expected_dimensions}, request expects {requested_dimensions}"
            )
        requested_model = _filter_str(filters, "model_id") or _filter_str(
            filters, "embedding_model_id"
        )
        if self.expected_model_id and requested_model and requested_model != self.expected_model_id:
            raise StoreCompatibilityError(
                "embedding model mismatch: "
                f"store expects {self.expected_model_id}, request provided {requested_model}"
            )

    def _client(self) -> Any:
        if self.client is None:
            if not self.url:
                raise StoreCompatibilityError(
                    f"{self.provider_name} vector store requires configured endpoint URL"
                )
            self.client = _HttpVectorClient(
                base_url=self.url, api_key=self.api_key, timeout=self.timeout
            )
        return self.client


class QdrantVectorStore(_ExternalHttpVectorStore):
    """Qdrant vector store with tenant-filtered collection operations."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(provider_name="qdrant", **kwargs)

    async def ensure_collection(self) -> bool:
        client = self._client()
        if hasattr(client, "ensure_collection"):
            return bool(
                await _maybe_await(
                    client.ensure_collection(self.collection, self.expected_dimensions)
                )
            )
        existing = await _provider_call(client, "get_collection", self.collection)
        if existing is None and hasattr(client, "request"):
            existing = await _maybe_await(
                client.request("GET", f"/collections/{quote(self.collection)}")
            )
        if existing:
            dimensions = _qdrant_dimensions(existing)
            if dimensions and dimensions != self.expected_dimensions:
                raise StoreCompatibilityError(
                    "embedding dimension mismatch: "
                    f"collection has {dimensions}, store expects {self.expected_dimensions}"
                )
            return True
        if hasattr(client, "create_collection"):
            await _maybe_await(
                client.create_collection(
                    self.collection,
                    vectors_config={"size": self.expected_dimensions, "distance": "Cosine"},
                )
            )
        else:
            await _maybe_await(
                client.request(
                    "PUT",
                    f"/collections/{quote(self.collection)}",
                    json={"vectors": {"size": self.expected_dimensions, "distance": "Cosine"}},
                )
            )
        return True

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        if not embeddings:
            return
        for embedding in embeddings:
            self._assert_embedding_compatible(embedding)
        await self.ensure_collection()
        points = [_qdrant_point(embedding, self.namespace_prefix) for embedding in embeddings]
        client = self._client()
        try:
            if hasattr(client, "upsert"):
                await _maybe_await(client.upsert(collection_name=self.collection, points=points))
            else:
                await _maybe_await(
                    client.request(
                        "PUT",
                        f"/collections/{quote(self.collection)}/points",
                        params={"wait": "true"},
                        json={"points": points},
                    )
                )
        except Exception as exc:
            raise ExternalVectorStoreError(f"qdrant upsert failed: {_safe_error(exc)}") from exc

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        self._assert_query_compatible(query_vector, tenant_id=tenant_id, filters=filters)
        await self.ensure_collection()
        query_filter = _qdrant_filter(tenant_id, filters)
        client = self._client()
        try:
            if hasattr(client, "search"):
                raw = await _maybe_await(
                    client.search(
                        collection_name=self.collection,
                        query_vector=[float(value) for value in query_vector],
                        limit=top_k,
                        query_filter=query_filter,
                        with_payload=True,
                    )
                )
            else:
                payload = await _maybe_await(
                    client.request(
                        "POST",
                        f"/collections/{quote(self.collection)}/points/search",
                        json={
                            "vector": [float(value) for value in query_vector],
                            "limit": top_k,
                            "filter": query_filter,
                            "with_payload": True,
                        },
                    )
                )
                raw = (payload or {}).get("result", [])
        except Exception as exc:
            raise ExternalVectorStoreError(f"qdrant search failed: {_safe_error(exc)}") from exc
        return [_external_result(result, "qdrant", tenant_id) for result in raw]

    async def delete_embeddings(
        self,
        *,
        tenant_id: str,
        ids: Sequence[str] | None = None,
        filters: Mapping[str, Any] | None = None,
    ) -> None:
        _assert_tenant_namespace(
            tenant_id=tenant_id,
            namespace=_filter_str(filters, "namespace"),
            namespace_prefix=self.namespace_prefix,
            filters=filters,
        )
        await self.ensure_collection()
        selector = {"filter": _qdrant_filter(tenant_id, filters, ids=ids)}
        client = self._client()
        try:
            if hasattr(client, "delete"):
                await _maybe_await(
                    client.delete(collection_name=self.collection, points_selector=selector)
                )
            else:
                await _maybe_await(
                    client.request(
                        "POST",
                        f"/collections/{quote(self.collection)}/points/delete",
                        params={"wait": "true"},
                        json=selector,
                    )
                )
        except Exception as exc:
            raise ExternalVectorStoreError(f"qdrant delete failed: {_safe_error(exc)}") from exc


class WeaviateVectorStore(_ExternalHttpVectorStore):
    """Weaviate vector store with tenant-filtered class operations."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(provider_name="weaviate", **kwargs)

    async def ensure_collection(self) -> bool:
        client = self._client()
        if hasattr(client, "ensure_collection"):
            return bool(
                await _maybe_await(
                    client.ensure_collection(self.collection, self.expected_dimensions)
                )
            )
        existing = await _provider_call(client, "get_collection", self.collection)
        if existing is None and hasattr(client, "request"):
            existing = await _maybe_await(
                client.request("GET", f"/v1/schema/{quote(self.collection)}")
            )
        if existing:
            dimensions = _weaviate_dimensions(existing)
            if dimensions and dimensions != self.expected_dimensions:
                raise StoreCompatibilityError(
                    "embedding dimension mismatch: "
                    f"collection has {dimensions}, store expects {self.expected_dimensions}"
                )
            return True
        if hasattr(client, "create_collection"):
            await _maybe_await(client.create_collection(self.collection, self.expected_dimensions))
        else:
            await _maybe_await(
                client.request(
                    "POST",
                    "/v1/schema",
                    json=_weaviate_schema(self.collection, self.expected_dimensions),
                )
            )
        return True

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        if not embeddings:
            return
        for embedding in embeddings:
            self._assert_embedding_compatible(embedding)
        await self.ensure_collection()
        objects = [
            _weaviate_object(embedding, self.collection, self.namespace_prefix)
            for embedding in embeddings
        ]
        client = self._client()
        try:
            if hasattr(client, "upsert"):
                await _maybe_await(client.upsert(class_name=self.collection, objects=objects))
            else:
                await _maybe_await(
                    client.request("POST", "/v1/batch/objects", json={"objects": objects})
                )
        except Exception as exc:
            raise ExternalVectorStoreError(f"weaviate upsert failed: {_safe_error(exc)}") from exc

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        self._assert_query_compatible(query_vector, tenant_id=tenant_id, filters=filters)
        await self.ensure_collection()
        client = self._client()
        try:
            if hasattr(client, "search"):
                raw = await _maybe_await(
                    client.search(
                        class_name=self.collection,
                        vector=[float(value) for value in query_vector],
                        limit=top_k,
                        where=_weaviate_where(tenant_id, filters),
                    )
                )
            else:
                payload = await _maybe_await(
                    client.request(
                        "POST",
                        "/v1/graphql",
                        json={
                            "query": _weaviate_graphql_query(
                                self.collection,
                                tenant_id,
                                [float(value) for value in query_vector],
                                top_k,
                                filters,
                            )
                        },
                    )
                )
                raw = (((payload or {}).get("data") or {}).get("Get") or {}).get(
                    self.collection, []
                )
        except Exception as exc:
            raise ExternalVectorStoreError(f"weaviate search failed: {_safe_error(exc)}") from exc
        return [_external_result(result, "weaviate", tenant_id) for result in raw]

    async def delete_embeddings(
        self,
        *,
        tenant_id: str,
        ids: Sequence[str] | None = None,
        filters: Mapping[str, Any] | None = None,
    ) -> None:
        _assert_tenant_namespace(
            tenant_id=tenant_id,
            namespace=_filter_str(filters, "namespace"),
            namespace_prefix=self.namespace_prefix,
            filters=filters,
        )
        await self.ensure_collection()
        client = self._client()
        try:
            if hasattr(client, "delete"):
                await _maybe_await(
                    client.delete(
                        class_name=self.collection,
                        ids=list(ids or []),
                        where=_weaviate_where(tenant_id, filters, ids=ids),
                    )
                )
            else:
                await _maybe_await(
                    client.request(
                        "DELETE",
                        "/v1/batch/objects",
                        json={
                            "match": {
                                "class": self.collection,
                                "where": _weaviate_where(tenant_id, filters, ids=ids),
                            }
                        },
                    )
                )
        except Exception as exc:
            raise ExternalVectorStoreError(f"weaviate delete failed: {_safe_error(exc)}") from exc


def _configured_embedding_model_id(config: RAGConfig) -> str:
    provider = config.rag_embed_provider.strip().lower()
    if provider == "jina":
        return config.jina_embed_model
    return config.rag_embed_model


def _assert_tenant_namespace(
    *,
    tenant_id: str,
    namespace: str | None,
    namespace_prefix: str = "tenant",
    filters: Mapping[str, Any] | None = None,
) -> None:
    if not tenant_id.strip():
        raise StoreCompatibilityError("tenant_id is required for retrieval store calls")
    requested_tenant = _filter_str(filters, "tenant_id")
    if requested_tenant is not None and requested_tenant != tenant_id:
        raise StoreCompatibilityError(
            f"tenant namespace mismatch: request tenant {tenant_id}, filter tenant {requested_tenant}"
        )
    if namespace is None:
        return
    expected = f"{namespace_prefix}:{tenant_id}"
    if namespace != expected:
        raise StoreCompatibilityError(
            f"tenant namespace mismatch: request namespace {namespace}, expected {expected}"
        )


def _row_to_result(
    row: Mapping[str, Any],
    channel: SearchChannel,
    score_field: str,
    *,
    tenant_id: str,
) -> SearchResult:
    row_data = dict(row)
    modality_value = row_data.get("modality", "text")
    modality = (
        Modality(modality_value)
        if modality_value in [item.value for item in Modality]
        else Modality.TEXT
    )
    chunk_id = _stable_uuid(
        row_data.get("child_id") or row_data.get("chunk_id") or row_data.get("id")
    )
    parent_id = _stable_uuid(row_data.get("parent_id") or chunk_id)
    document_id = _stable_uuid(row_data.get("document_id") or parent_id)
    result = SearchResult(
        chunk_id=chunk_id,
        parent_id=parent_id,
        document_id=document_id,
        text=str(row_data.get("text") or ""),
        page=_optional_int(row_data.get("page")),
        modality=modality,
        source_channel=channel,
        metadata={"tenant_id": tenant_id, "provider": _provider_for_channel(channel)},
    )
    score = float(row_data.get(score_field, 0.0) or 0.0)
    result.final_score = score
    result.rrf_score = score
    if channel == SearchChannel.LEXICAL:
        result.lexical_score = score
    elif channel == SearchChannel.SEMANTIC:
        result.semantic_score = score
    else:
        result.graph_score = score
    return result


def _coerce_result(result: Any, channel: SearchChannel, tenant_id: str) -> SearchResult:
    if isinstance(result, SearchResult):
        result.source_channel = channel
        result.metadata.setdefault("tenant_id", tenant_id)
        return result
    if isinstance(result, Mapping):
        key = result.get("chunk_id") or result.get("id") or result.get("doc_id") or id(result)
        text = str(result.get("text") or result.get("content") or "")
        score = _score_float(result.get("score"))
    else:
        key = getattr(result, "chunk_id", None) or getattr(result, "doc_id", None) or id(result)
        text = str(getattr(result, "text", None) or getattr(result, "content", ""))
        score = _score_float(getattr(result, "score", None))
    coerced = SearchResult(
        chunk_id=_stable_uuid(key),
        parent_id=_stable_uuid(f"parent:{key}"),
        document_id=_stable_uuid(f"document:{key}"),
        text=text,
        source_channel=channel,
        metadata={"tenant_id": tenant_id, "source_object_id": str(key)},
    )
    coerced.final_score = score
    coerced.rrf_score = score
    if channel == SearchChannel.LEXICAL:
        coerced.lexical_score = score
    else:
        coerced.semantic_score = score
    return coerced


def _bm25_document(document: SearchResult | Mapping[str, Any]) -> _BM25Document:
    if isinstance(document, SearchResult):
        metadata = dict(document.metadata)
        tenant_id = str(metadata.get("tenant_id") or "")
        collection = document.collection or _metadata_str(metadata, "collection")
        return _BM25Document(
            key=document.chunk_id,
            text=document.text,
            tenant_id=tenant_id,
            tokens=_bm25_tokenize(document.text),
            metadata=metadata,
            page=document.page,
            collection=collection,
            parent_id=document.parent_id,
            document_id=document.document_id,
            modality=document.modality,
        )
    data = dict(document)
    raw_metadata = data.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    tenant_id = str(data.get("tenant_id") or metadata.get("tenant_id") or "")
    text = str(data.get("text") or data.get("content") or "")
    modality_value = str(data.get("modality") or metadata.get("modality") or Modality.TEXT.value)
    modality = (
        Modality(modality_value)
        if modality_value in [item.value for item in Modality]
        else Modality.TEXT
    )
    key = data.get("chunk_id") or data.get("id") or data.get("doc_id") or text
    return _BM25Document(
        key=key,
        text=text,
        tenant_id=tenant_id,
        tokens=_bm25_tokenize(text),
        metadata=metadata,
        page=_optional_int(data.get("page") or metadata.get("page")),
        collection=_metadata_str(data, "collection") or _metadata_str(metadata, "collection"),
        parent_id=data.get("parent_id") or metadata.get("parent_id"),
        document_id=data.get("document_id") or metadata.get("document_id"),
        modality=modality,
    )


def _bm25_result(document: _BM25Document, score: float, tenant_id: str) -> SearchResult:
    metadata = dict(document.metadata)
    metadata.setdefault("tenant_id", tenant_id)
    metadata.setdefault("provider", "rank-bm25")
    result = SearchResult(
        chunk_id=_stable_uuid(document.key),
        parent_id=_stable_uuid(document.parent_id or f"parent:{document.key}"),
        document_id=_stable_uuid(document.document_id or f"document:{document.key}"),
        text=document.text,
        page=document.page,
        modality=document.modality,
        lexical_score=score,
        rrf_score=score,
        final_score=score,
        source_channel=SearchChannel.LEXICAL,
        collection=document.collection,
        metadata=metadata,
    )
    return result


def _bm25_tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower())


def _load_bm25_factory() -> Any | None:
    try:
        module = importlib.import_module("rank_bm25")
    except ImportError:
        logger.warning("BM25 lexical backend requested but rank_bm25 is not installed")
        return None
    factory = getattr(module, "BM25Okapi", None)
    if factory is None:
        logger.warning("BM25 lexical backend requested but rank_bm25.BM25Okapi is unavailable")
    return factory


def _metadata_str(values: Mapping[str, Any], key: str) -> str | None:
    value = values.get(key)
    if value is None:
        return None
    return str(value)


def _stable_uuid(value: object) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except ValueError:
        return uuid5(NAMESPACE_URL, f"triple-hybrid-rag:store:{value}")


def _provider_for_channel(channel: SearchChannel) -> str:
    if channel == SearchChannel.LEXICAL:
        return "postgres-fts"
    if channel == SearchChannel.SEMANTIC:
        return "postgres-pgvector"
    return str(channel.value)


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(value):.6f}" for value in values) + "]"


def _filter_str(filters: Mapping[str, Any] | None, key: str) -> str | None:
    if not filters or key not in filters or filters[key] is None:
        return None
    return str(filters[key])


def _score_float(value: object) -> float:
    if isinstance(value, int | float | str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["api-key"] = api_key
    return headers


async def _provider_call(client: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    method = getattr(client, method_name, None)
    if method is None:
        return None
    try:
        return await _maybe_await(method(*args, **kwargs))
    except Exception:
        return None


def _qdrant_dimensions(collection: Any) -> int | None:
    data = _object_dict(collection)
    config = data.get("config") or data.get("result", {}).get("config") or {}
    params = config.get("params") if isinstance(config, Mapping) else None
    vectors = (params or {}).get("vectors") if isinstance(params, Mapping) else None
    if isinstance(vectors, Mapping):
        size = vectors.get("size") or next(
            (item.get("size") for item in vectors.values() if isinstance(item, Mapping)), None
        )
        return _int_value(size)
    nested = getattr(getattr(getattr(collection, "config", None), "params", None), "vectors", None)
    return _int_value(getattr(nested, "size", None))


def _weaviate_dimensions(collection: Any) -> int | None:
    data = _object_dict(collection)
    vector_config = data.get("vectorIndexConfig") or data.get("vector_index_config") or {}
    if isinstance(vector_config, Mapping):
        return _int_value(vector_config.get("dimensions"))
    return _int_value(getattr(vector_config, "dimensions", None))


def _qdrant_point(embedding: EmbeddingArtifact, namespace_prefix: str) -> dict[str, Any]:
    payload = _embedding_payload(embedding, namespace_prefix)
    return {"id": str(embedding.embedding_id), "vector": embedding.vector or [], "payload": payload}


def _weaviate_object(
    embedding: EmbeddingArtifact, class_name: str, namespace_prefix: str
) -> dict[str, Any]:
    return {
        "class": class_name,
        "id": str(embedding.embedding_id),
        "properties": _embedding_payload(embedding, namespace_prefix),
        "vector": embedding.vector or [],
    }


def _embedding_payload(embedding: EmbeddingArtifact, namespace_prefix: str) -> dict[str, Any]:
    metadata = dict(embedding.metadata)
    text = str(metadata.pop("text", metadata.pop("content", "")))
    return {
        **metadata,
        "embedding_id": embedding.embedding_id,
        "tenant_id": embedding.tenant_id,
        "namespace": f"{namespace_prefix}:{embedding.tenant_id}",
        "model_id": embedding.model_id,
        "dimensions": embedding.dimensions,
        "document_id": embedding.document_id or "",
        "chunk_id": embedding.chunk_id or embedding.owner_id,
        "text": text,
    }


def _qdrant_filter(
    tenant_id: str,
    filters: Mapping[str, Any] | None,
    *,
    ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    must: list[dict[str, Any]] = [{"key": "tenant_id", "match": {"value": tenant_id}}]
    if ids:
        must.append({"has_id": [str(item_id) for item_id in ids]})
    for key, value in (filters or {}).items():
        if key in {"tenant_id", "namespace", "dimensions", "model_id", "embedding_model_id"}:
            continue
        must.append({"key": str(key), "match": {"value": value}})
    return {"must": must}


def _weaviate_where(
    tenant_id: str,
    filters: Mapping[str, Any] | None,
    *,
    ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    operands: list[dict[str, Any]] = [
        {"path": ["tenant_id"], "operator": "Equal", "valueText": tenant_id}
    ]
    if ids:
        operands.append(
            {
                "operator": "Or",
                "operands": [
                    {"path": ["id"], "operator": "Equal", "valueText": str(item_id)}
                    for item_id in ids
                ],
            }
        )
    for key, value in (filters or {}).items():
        if key in {"tenant_id", "namespace", "dimensions", "model_id", "embedding_model_id"}:
            continue
        operands.append({"path": [str(key)], "operator": "Equal", "valueText": str(value)})
    if len(operands) == 1:
        return operands[0]
    return {"operator": "And", "operands": operands}


def _weaviate_schema(class_name: str, dimensions: int) -> dict[str, Any]:
    return {
        "class": class_name,
        "vectorizer": "none",
        "vectorIndexType": "hnsw",
        "vectorIndexConfig": {"distance": "cosine", "dimensions": dimensions},
        "properties": [
            {"name": "tenant_id", "dataType": ["text"]},
            {"name": "namespace", "dataType": ["text"]},
            {"name": "chunk_id", "dataType": ["text"]},
            {"name": "document_id", "dataType": ["text"]},
            {"name": "model_id", "dataType": ["text"]},
            {"name": "text", "dataType": ["text"]},
            {"name": "dimensions", "dataType": ["int"]},
        ],
    }


def _weaviate_graphql_query(
    class_name: str,
    tenant_id: str,
    query_vector: Sequence[float],
    top_k: int,
    filters: Mapping[str, Any] | None = None,
) -> str:
    vector_literal = ", ".join(f"{float(value):.12g}" for value in query_vector)
    where_literal = _weaviate_graphql_where(tenant_id, filters)
    return (
        "{ Get { "
        f"{class_name}(limit: {int(top_k)}, "
        f"nearVector: {{vector: [{vector_literal}]}}, "
        f"where: {where_literal}) "
        "{ _additional { id certainty distance } text chunk_id document_id tenant_id } } } }"
    )


def _weaviate_graphql_where(tenant_id: str, filters: Mapping[str, Any] | None) -> str:
    operands = [_weaviate_graphql_equal("tenant_id", tenant_id)]
    for key, value in (filters or {}).items():
        if key in {"tenant_id", "namespace", "dimensions", "model_id", "embedding_model_id"}:
            continue
        operands.append(_weaviate_graphql_equal(str(key), value))
    if len(operands) == 1:
        return operands[0]
    return "{operator: And, operands: [" + ", ".join(operands) + "]}"


def _weaviate_graphql_equal(key: str, value: Any) -> str:
    escaped_key = _graphql_string(key)
    if isinstance(value, bool):
        return f"{{path: [{escaped_key}], operator: Equal, valueBoolean: {str(value).lower()}}}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{{path: [{escaped_key}], operator: Equal, valueInt: {value}}}"
    if isinstance(value, float):
        return f"{{path: [{escaped_key}], operator: Equal, valueNumber: {value:.12g}}}"
    return f"{{path: [{escaped_key}], operator: Equal, valueText: {_graphql_string(str(value))}}}"


def _graphql_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _external_result(result: Any, provider_name: str, tenant_id: str) -> SearchResult:
    data = _object_dict(result)
    payload = data.get("payload") if isinstance(data.get("payload"), Mapping) else data
    metadata = dict(payload if isinstance(payload, Mapping) else {})
    metadata.setdefault("tenant_id", tenant_id)
    metadata.setdefault("provider", provider_name)
    additional_raw = data.get("_additional")
    additional = dict(additional_raw) if isinstance(additional_raw, Mapping) else {}
    key = metadata.get("chunk_id") or data.get("id") or additional.get("id") or id(result)
    score = _score_float(data.get("score") or additional.get("certainty"))
    if score == 0.0 and additional.get("distance") is not None:
        score = max(0.0, 1.0 - _score_float(additional.get("distance")))
    coerced = SearchResult(
        chunk_id=_stable_uuid(key),
        parent_id=_stable_uuid(metadata.get("parent_id") or f"parent:{key}"),
        document_id=_stable_uuid(metadata.get("document_id") or f"document:{key}"),
        text=str(metadata.get("text") or metadata.get("content") or data.get("text") or ""),
        source_channel=SearchChannel.SEMANTIC,
        metadata=metadata,
    )
    coerced.final_score = score
    coerced.rrf_score = score
    coerced.semantic_score = score
    return coerced


def _object_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    data = getattr(value, "dict", None)
    if callable(data):
        raw = data()
        return dict(raw) if isinstance(raw, Mapping) else {}
    raw_dict = getattr(value, "__dict__", {})
    return dict(raw_dict) if isinstance(raw_dict, Mapping) else {}


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    if len(message) > 160:
        return f"{message[:157]}..."
    return message


def _filter_int(filters: Mapping[str, Any] | None, key: str) -> int | None:
    if not filters or key not in filters or filters[key] is None:
        return None
    value = filters[key]
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


__all__ = [
    "BM25LexicalStore",
    "ExternalVectorStoreError",
    "ExternalVectorStoreScaffold",
    "HybridRetrievalStore",
    "HybridSearchResult",
    "PostgresLexicalStore",
    "PostgresVectorStore",
    "QdrantVectorStore",
    "StoreCompatibility",
    "StoreCompatibilityError",
    "VectorStoreHealth",
    "WeaviateVectorStore",
]
