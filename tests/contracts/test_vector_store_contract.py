from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EmbeddingArtifact


def _load_stores_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[2] / "src" / "triple_hybrid_rag" / "retrieval" / "stores.py"
    )
    spec = importlib.util.spec_from_file_location("test_retrieval_stores_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_stores = _load_stores_module()
HybridRetrievalStore = _stores.HybridRetrievalStore
PostgresLexicalStore = _stores.PostgresLexicalStore
PostgresVectorStore = _stores.PostgresVectorStore
QdrantVectorStore = _stores.QdrantVectorStore
StoreCompatibilityError = _stores.StoreCompatibilityError
WeaviateVectorStore = _stores.WeaviateVectorStore


class FakeConnection:
    def __init__(self, rows_by_channel: dict[str, list[dict[str, Any]]]) -> None:
        self.rows_by_channel = rows_by_channel
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((sql, args))
        tenant_id = str(args[0])
        channel = "semantic" if "rag_semantic_search" in sql else "lexical"
        return [row for row in self.rows_by_channel[channel] if row["tenant_id"] == tenant_id]


class FakeAcquire:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self, rows_by_channel: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.connection = FakeConnection(rows_by_channel or {"semantic": [], "lexical": []})

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


class FakeQdrantClient:
    def __init__(self, dimensions: int = 3, fail_on: str | None = None) -> None:
        self.dimensions = dimensions
        self.fail_on = fail_on
        self.points: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.collection = ""
        self.closed = False

    async def ensure_collection(self, collection: str, dimensions: int) -> bool:
        if self.fail_on == "ensure":
            raise RuntimeError("qdrant unavailable")
        if self.dimensions != dimensions:
            raise StoreCompatibilityError("embedding dimension mismatch")
        self.collection = collection
        return True

    async def upsert(self, *, collection_name: str, points: list[dict[str, Any]]) -> None:
        if self.fail_on == "upsert":
            raise RuntimeError("qdrant rejected upsert")
        self.collection = collection_name
        self.points.extend(points)

    async def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        if self.fail_on == "search":
            raise RuntimeError("qdrant rejected search")
        self.search_calls.append(kwargs)
        tenant_filter = kwargs["query_filter"]["must"][0]
        tenant_id = tenant_filter["match"]["value"]
        return [
            {"id": point["id"], "score": 0.91, "payload": point["payload"]}
            for point in self.points
            if point["payload"]["tenant_id"] == tenant_id
        ][: kwargs["limit"]]

    async def delete(self, *, collection_name: str, points_selector: dict[str, Any]) -> None:
        self.delete_calls.append(
            {"collection_name": collection_name, "points_selector": points_selector}
        )

    async def close(self) -> None:
        self.closed = True


class FakeWeaviateClient:
    def __init__(self, dimensions: int = 3, fail_on: str | None = None) -> None:
        self.dimensions = dimensions
        self.fail_on = fail_on
        self.objects: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.class_name = ""
        self.closed = False

    async def ensure_collection(self, class_name: str, dimensions: int) -> bool:
        if self.fail_on == "ensure":
            raise RuntimeError("weaviate unavailable")
        if self.dimensions != dimensions:
            raise StoreCompatibilityError("embedding dimension mismatch")
        self.class_name = class_name
        return True

    async def upsert(self, *, class_name: str, objects: list[dict[str, Any]]) -> None:
        if self.fail_on == "upsert":
            raise RuntimeError("weaviate rejected upsert")
        self.class_name = class_name
        self.objects.extend(objects)

    async def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        if self.fail_on == "search":
            raise RuntimeError("weaviate rejected search")
        self.search_calls.append(kwargs)
        tenant_id = _weaviate_where_tenant(kwargs["where"])
        return [
            {**item["properties"], "_additional": {"id": item["id"], "certainty": 0.89}}
            for item in self.objects
            if item["properties"]["tenant_id"] == tenant_id
        ][: kwargs["limit"]]

    async def delete(self, *, class_name: str, ids: list[str], where: dict[str, Any]) -> None:
        self.delete_calls.append({"class_name": class_name, "ids": ids, "where": where})

    async def close(self) -> None:
        self.closed = True


class FakeWeaviateHttpClient:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        self.requests.append({"method": method, "path": path, **kwargs})
        if method == "GET" and path.startswith("/v1/schema/"):
            return {"class": "RagChunk", "vectorIndexConfig": {"dimensions": 3}}
        if method == "POST" and path == "/v1/graphql":
            return {"data": {"Get": {"RagChunk": []}}}
        return {}


@pytest.mark.asyncio
async def test_pgvector_store_rejects_wrong_dimensions_before_sql() -> None:
    pool = FakePool()
    store = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=3, rag_embed_model="fake-model"),
    )

    with pytest.raises(StoreCompatibilityError, match="dimension mismatch"):
        await store.search_vector(
            [0.1, 0.2],
            tenant_id="tenant-a",
            top_k=3,
            filters={"model_id": "fake-model", "namespace": "tenant:tenant-a"},
        )

    assert pool.connection.fetch_calls == []


@pytest.mark.asyncio
async def test_pgvector_store_rejects_model_mismatch_before_sql() -> None:
    pool = FakePool()
    store = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=3, rag_embed_model="expected-model"),
    )

    with pytest.raises(StoreCompatibilityError, match="model mismatch"):
        await store.search_vector(
            [0.1, 0.2, 0.3],
            tenant_id="tenant-a",
            top_k=3,
            filters={"model_id": "other-model", "namespace": "tenant:tenant-a"},
        )

    assert pool.connection.fetch_calls == []


@pytest.mark.asyncio
async def test_pgvector_store_applies_tenant_and_collection_to_rpc() -> None:
    pool = FakePool(
        {
            "semantic": [_row("tenant-a", "semantic", 0.9), _row("tenant-b", "semantic", 0.8)],
            "lexical": [],
        }
    )
    store = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=3, rag_embed_model="fake-model"),
    )

    results = await store.search_vector(
        [0.1, 0.2, 0.3],
        tenant_id="tenant-a",
        top_k=3,
        filters={
            "model_id": "fake-model",
            "collection": "policies",
            "namespace": "tenant:tenant-a",
        },
    )

    assert [result.metadata["tenant_id"] for result in results] == ["tenant-a"]
    sql, args = pool.connection.fetch_calls[0]
    assert "rag_semantic_search" in sql
    assert args[0] == "tenant-a"
    assert args[3] == "policies"


@pytest.mark.asyncio
async def test_hybrid_store_filters_by_tenant() -> None:
    pool = FakePool(
        {
            "semantic": [_row("tenant-a", "semantic", 0.9), _row("tenant-b", "semantic", 0.8)],
            "lexical": [_row("tenant-a", "lexical", 0.7), _row("tenant-b", "lexical", 0.6)],
        }
    )
    vector = PostgresVectorStore(
        pool,
        config=RAGConfig(rag_embed_dim_store=3, rag_embed_model="fake-model"),
    )
    lexical = PostgresLexicalStore(pool)
    hybrid = HybridRetrievalStore(vector, lexical)

    result = await hybrid.search(
        query="refund policy",
        query_vector=[0.1, 0.2, 0.3],
        tenant_id="tenant-a",
        top_k=5,
        filters={"model_id": "fake-model", "namespace": "tenant:tenant-a"},
    )

    assert {candidate.metadata["tenant_id"] for candidate in result.all_candidates} == {"tenant-a"}
    assert [call[1][0] for call in pool.connection.fetch_calls] == ["tenant-a", "tenant-a"]
    assert all("tenant-b" not in candidate.text for candidate in result.all_candidates)


@pytest.mark.asyncio
async def test_qdrant_store_upsert_search_delete_health_and_close() -> None:
    client = FakeQdrantClient()
    store = QdrantVectorStore(client=client, collection="rag", expected_dimensions=3)

    await store.upsert_embeddings(
        [_embedding("tenant-a", "a", [0.1, 0.2, 0.3]), _embedding("tenant-b", "b", [0.3, 0.2, 0.1])]
    )
    results = await store.search_vector(
        [0.1, 0.2, 0.3],
        tenant_id="tenant-a",
        top_k=5,
        filters={"namespace": "tenant:tenant-a", "collection": "policies"},
    )
    await store.delete_embeddings(tenant_id="tenant-a", filters={"namespace": "tenant:tenant-a"})
    health = await store.health()
    await store.close()

    assert [result.metadata["tenant_id"] for result in results] == ["tenant-a"]
    assert client.points[0]["payload"]["namespace"] == "tenant:tenant-a"
    assert client.search_calls[0]["query_filter"]["must"][0] == {
        "key": "tenant_id",
        "match": {"value": "tenant-a"},
    }
    assert (
        client.delete_calls[0]["points_selector"]["filter"]["must"][0]["match"]["value"]
        == "tenant-a"
    )
    assert health.conditions["DimensionsCompatible"] is True
    assert client.closed is True


@pytest.mark.asyncio
async def test_qdrant_store_rejects_dimensions_and_maps_provider_errors() -> None:
    store = QdrantVectorStore(client=FakeQdrantClient(), collection="rag", expected_dimensions=3)

    with pytest.raises(StoreCompatibilityError, match="dimension mismatch"):
        await store.search_vector([0.1, 0.2], tenant_id="tenant-a", top_k=1)

    failing = QdrantVectorStore(
        client=FakeQdrantClient(fail_on="upsert"), collection="rag", expected_dimensions=3
    )
    with pytest.raises(StoreCompatibilityError, match="qdrant upsert failed"):
        await failing.upsert_embeddings([_embedding("tenant-a", "a", [0.1, 0.2, 0.3])])


@pytest.mark.asyncio
async def test_weaviate_store_upsert_search_delete_health_and_close() -> None:
    client = FakeWeaviateClient()
    store = WeaviateVectorStore(client=client, collection="RagChunk", expected_dimensions=3)

    await store.upsert_embeddings(
        [_embedding("tenant-a", "a", [0.1, 0.2, 0.3]), _embedding("tenant-b", "b", [0.3, 0.2, 0.1])]
    )
    results = await store.search_vector(
        [0.1, 0.2, 0.3],
        tenant_id="tenant-a",
        top_k=5,
        filters={"namespace": "tenant:tenant-a", "collection": "policies"},
    )
    await store.delete_embeddings(tenant_id="tenant-a", filters={"namespace": "tenant:tenant-a"})
    health = await store.health()
    await store.close()

    assert [result.metadata["tenant_id"] for result in results] == ["tenant-a"]
    assert client.objects[0]["properties"]["namespace"] == "tenant:tenant-a"
    assert _weaviate_where_tenant(client.search_calls[0]["where"]) == "tenant-a"
    assert _weaviate_where_tenant(client.delete_calls[0]["where"]) == "tenant-a"
    assert health.conditions["Ready"] is True
    assert client.closed is True


@pytest.mark.asyncio
async def test_weaviate_store_rejects_dimensions_and_maps_provider_errors() -> None:
    store = WeaviateVectorStore(
        client=FakeWeaviateClient(), collection="RagChunk", expected_dimensions=3
    )

    with pytest.raises(StoreCompatibilityError, match="dimension mismatch"):
        await store.upsert_embeddings([_embedding("tenant-a", "a", [0.1, 0.2])])

    failing = WeaviateVectorStore(
        client=FakeWeaviateClient(fail_on="search"), collection="RagChunk", expected_dimensions=3
    )
    with pytest.raises(StoreCompatibilityError, match="weaviate search failed"):
        await failing.search_vector([0.1, 0.2, 0.3], tenant_id="tenant-a", top_k=1)


@pytest.mark.asyncio
async def test_weaviate_http_fallback_search_includes_tenant_vector_and_metadata_filters() -> None:
    client = FakeWeaviateHttpClient()
    store = WeaviateVectorStore(client=client, collection="RagChunk", expected_dimensions=3)

    await store.search_vector(
        [0.1, 0.2, 0.3],
        tenant_id="tenant-a",
        top_k=2,
        filters={
            "namespace": "tenant:tenant-a",
            "collection": "policies",
            "model_id": "ignored-model",
        },
    )

    graphql_calls = [call for call in client.requests if call["path"] == "/v1/graphql"]
    assert len(graphql_calls) == 1
    query = graphql_calls[0]["json"]["query"]
    assert "nearVector: {vector: [0.1, 0.2, 0.3]}" in query
    assert 'path: ["tenant_id"], operator: Equal, valueText: "tenant-a"' in query
    assert 'path: ["collection"], operator: Equal, valueText: "policies"' in query
    assert "namespace" not in query
    assert "ignored-model" not in query


def _row(tenant_id: str, channel: str, score: float) -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "child_id": uuid5(NAMESPACE_URL, f"{tenant_id}:{channel}:child"),
        "parent_id": uuid5(NAMESPACE_URL, f"{tenant_id}:{channel}:parent"),
        "document_id": uuid5(NAMESPACE_URL, f"{tenant_id}:{channel}:document"),
        "text": f"{channel}:{tenant_id}:refund policy",
        "page": 1,
        "modality": "text",
        "similarity": score,
        "rank": score,
    }


def _embedding(tenant_id: str, suffix: str, vector: list[float]) -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embedding_id=f"embedding-{tenant_id}-{suffix}",
        owner_type=ArtifactKind.CHUNK,
        owner_id=f"chunk-{tenant_id}-{suffix}",
        tenant_id=tenant_id,
        model_id="fake-model",
        dimensions=len(vector),
        normalized=True,
        provider="fake-embedding",
        version="test-v1",
        created_at=datetime.utcnow(),
        document_id=f"document-{tenant_id}-{suffix}",
        chunk_id=f"chunk-{tenant_id}-{suffix}",
        vector=vector,
        metadata={"text": f"refund policy {tenant_id} {suffix}", "collection": "policies"},
    )


def _weaviate_where_tenant(where: dict[str, Any]) -> str:
    if where.get("path") == ["tenant_id"]:
        return str(where["valueText"])
    for operand in where.get("operands", []):
        if operand.get("path") == ["tenant_id"]:
            return str(operand["valueText"])
    return ""
