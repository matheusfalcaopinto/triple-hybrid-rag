# ruff: noqa: E402

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

pytest.importorskip("openai")

# ruff: isort: off
from triple_hybrid_rag.contracts import ArtifactKind, EmbeddingArtifact  # pyright: ignore[reportMissingTypeStubs]
from triple_hybrid_rag.retrieval.stores import QdrantVectorStore, WeaviateVectorStore  # pyright: ignore[reportMissingTypeStubs]
# ruff: isort: on

pytestmark = pytest.mark.asyncio


@pytest.mark.skipif(
    not os.getenv("QDRANT_URL"),
    reason="QDRANT_URL is not set; skipping live Qdrant integration test",
)
async def test_live_qdrant_vector_store_smoke() -> None:
    store = QdrantVectorStore(
        url=str(os.environ["QDRANT_URL"]),
        api_key=os.getenv("QDRANT_API_KEY", ""),
        collection=os.getenv("QDRANT_COLLECTION", "thr_task7_contract"),
        expected_dimensions=3,
    )
    try:
        await store.upsert_embeddings([_embedding("tenant-live-qdrant", "q", [1.0, 0.0, 0.0])])
        results = await store.search_vector(
            [1.0, 0.0, 0.0],
            tenant_id="tenant-live-qdrant",
            top_k=1,
            filters={"namespace": "tenant:tenant-live-qdrant"},
        )
        assert results
        assert results[0].metadata["tenant_id"] == "tenant-live-qdrant"
        await store.delete_embeddings(tenant_id="tenant-live-qdrant")
    finally:
        await store.close()


@pytest.mark.skipif(
    not os.getenv("WEAVIATE_URL"),
    reason="WEAVIATE_URL is not set; skipping live Weaviate integration test",
)
async def test_live_weaviate_vector_store_smoke() -> None:
    store = WeaviateVectorStore(
        url=str(os.environ["WEAVIATE_URL"]),
        api_key=os.getenv("WEAVIATE_API_KEY", ""),
        collection=os.getenv("WEAVIATE_COLLECTION", "ThrTask7Contract"),
        expected_dimensions=3,
    )
    try:
        await store.upsert_embeddings([_embedding("tenant-live-weaviate", "w", [1.0, 0.0, 0.0])])
        results = await store.search_vector(
            [1.0, 0.0, 0.0],
            tenant_id="tenant-live-weaviate",
            top_k=1,
            filters={"namespace": "tenant:tenant-live-weaviate"},
        )
        assert results
        assert results[0].metadata["tenant_id"] == "tenant-live-weaviate"
        await store.delete_embeddings(tenant_id="tenant-live-weaviate")
    finally:
        await store.close()


def _embedding(tenant_id: str, suffix: str, vector: list[float]) -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embedding_id=f"embedding-{tenant_id}-{suffix}",
        owner_type=ArtifactKind.CHUNK,
        owner_id=f"chunk-{tenant_id}-{suffix}",
        tenant_id=tenant_id,
        model_id="live-smoke-model",
        dimensions=len(vector),
        normalized=True,
        provider="live-smoke",
        version="test-v1",
        created_at=datetime.now(UTC),
        document_id=f"document-{tenant_id}-{suffix}",
        chunk_id=f"chunk-{tenant_id}-{suffix}",
        vector=vector,
        metadata={"text": f"live smoke {tenant_id}"},
    )
