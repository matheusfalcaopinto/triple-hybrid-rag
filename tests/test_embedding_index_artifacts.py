from __future__ import annotations

import json
from dataclasses import dataclass
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.query_planner import (
    AdvancedQueryIntent,
    AdvancedQueryPlan,
    AdvancedRoutePlan,
)
from triple_hybrid_rag.ingestion.ingest import IngestionEmbeddingError, Ingestor
from triple_hybrid_rag.retrieval.service import (
    CanonicalRetrievalService,
    RetrievalServiceRequest,
    _artifact_query_modalities,
    _semantic_artifact_search,
)
from triple_hybrid_rag.types import (
    ChildChunk,
    Modality,
    QueryPlan,
    SearchChannel,
    SearchResult,
)

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class UndefinedColumnError(Exception):
    sqlstate = "42703"


@dataclass
class FakeEmbedder:
    provider: str = "local-ai"
    model: str = "nemotron-embed"
    model_revision: str = "rev-2048"
    dimensions: int = 3
    storage_dimensions: int | None = None

    async def embed_query(self, _query: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class RaisingEmbedder(FakeEmbedder):
    async def embed_query(self, _query: str) -> list[float]:
        raise RuntimeError("embedding provider unavailable")


class CaptureConn:
    def __init__(
        self, *, fetchrow_result=None, fetch_rows=None, fetchrow_error: Exception | None = None
    ):
        self.fetchrow_result = fetchrow_result
        self.fetch_rows = list(fetch_rows or [])
        self.fetchrow_error = fetchrow_error
        self.fetchrow_calls: list[tuple[str, tuple[object, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[object, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[object, ...]]] = []

    async def fetchrow(self, sql: str, *args: object):
        self.fetchrow_calls.append((sql, args))
        if self.fetchrow_error is not None:
            raise self.fetchrow_error
        return self.fetchrow_result

    async def fetch(self, sql: str, *args: object):
        self.fetch_calls.append((sql, args))
        return self.fetch_rows

    async def execute(self, sql: str, *args: object) -> str:
        self.execute_calls.append((sql, args))
        return "INSERT 0 1"


class FakeAcquire:
    def __init__(self, conn: CaptureConn):
        self.conn = conn

    async def __aenter__(self) -> CaptureConn:
        return self.conn

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None


class FakePool:
    def __init__(self, conn: CaptureConn):
        self.conn = conn

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.conn)


class FakePlanner:
    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=[query],
            semantic_query_text=query,
            lexical_top_k=1,
            semantic_top_k=3,
            graph_top_k=0,
        )

    def plan_advanced(self, _query: str) -> AdvancedQueryPlan:
        return AdvancedQueryPlan(
            intent=AdvancedQueryIntent.GENERAL,
            routes={
                "dense": AdvancedRoutePlan(enabled=True, candidate_cap=3, rerank_cap=3),
                "sparse": AdvancedRoutePlan(enabled=True, candidate_cap=1, rerank_cap=1),
                "graph": AdvancedRoutePlan(enabled=False),
            },
        )


class PassthroughFusion:
    def fuse(self, *, lexical_results, semantic_results, graph_results, **_kwargs):
        return [*semantic_results, *lexical_results, *graph_results]


def config(**overrides: object) -> RAGConfig:
    values = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_embedding_index_mode": "artifacts",
        "rag_embed_provider": "local-ai",
        "rag_embed_model": "nemotron-embed",
        "rag_embed_model_revision": "rev-2048",
        "rag_embed_dim_store": 3,
        "rag_semantic_enabled": True,
        "rag_lexical_enabled": True,
        "rag_graph_enabled": False,
        "rag_rerank_enabled": False,
        "rag_query_cache_enabled": False,
        "rag_diversity_enabled": False,
        "rag_context_compression_enabled": False,
    }
    values.update(overrides)
    return RAGConfig(**values)


def text_chunk(
    *, vector: list[float] | None = None, modality: Modality = Modality.TEXT
) -> ChildChunk:
    return ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="alpha",
        token_count=1,
        modality=modality,
        content_hash="hash-alpha",
        embedding=vector if modality != Modality.IMAGE else None,
        image_embedding=vector if modality == Modality.IMAGE else None,
        image_data=b"image-bytes" if modality == Modality.IMAGE else None,
    )


@pytest.mark.asyncio
async def test_strict_artifact_persist_rejects_missing_identity_and_dimension_mismatch() -> None:
    missing_revision = Ingestor(
        tenant_id="tenant-a",
        config=config(rag_embed_model_revision=""),
        embedder=FakeEmbedder(model_revision=""),
    )
    conn = CaptureConn()
    with pytest.raises(
        IngestionEmbeddingError, match="[Aa]rtifact.*revision|revision.*[Aa]rtifact"
    ):
        await missing_revision._persist_embedding_artifacts(
            conn, [text_chunk(vector=[0.1, 0.2, 0.3])]
        )
    assert conn.execute_calls == []

    mismatched_dimensions = Ingestor(
        tenant_id="tenant-a",
        config=config(rag_embed_dim_store=4),
        embedder=FakeEmbedder(dimensions=4),
    )
    conn = CaptureConn()
    with pytest.raises(IngestionEmbeddingError, match="dimension|reindex"):
        await mismatched_dimensions._persist_embedding_artifacts(
            conn, [text_chunk(vector=[0.1, 0.2, 0.3])]
        )
    assert conn.execute_calls == []


@pytest.mark.asyncio
async def test_legacy_embedding_artifact_lookup_and_persist_do_not_require_vector_column() -> None:
    ingestor = Ingestor(
        tenant_id="tenant-a",
        config=config(rag_embedding_index_mode="legacy"),
        embedder=FakeEmbedder(),
    )
    lookup_conn = CaptureConn(fetchrow_result={"payload": json.dumps({"vector": [0.1, 0.2, 0.3]})})
    vector = await ingestor._lookup_reusable_embedding(
        lookup_conn,
        {
            "content_hash": "hash-alpha",
            "provider": "local-ai",
            "model_id": "nemotron-embed",
            "model_revision": "rev-2048",
            "dimensions": 3,
            "modality": "text",
        },
    )
    assert vector == [0.1, 0.2, 0.3]
    assert "embedding_vector" not in lookup_conn.fetchrow_calls[0][0]

    persist_conn = CaptureConn()
    await ingestor._persist_embedding_artifacts(persist_conn, [text_chunk(vector=[0.1, 0.2, 0.3])])
    assert len(persist_conn.execute_calls) == 1
    assert "embedding_vector" not in persist_conn.execute_calls[0][0]


@pytest.mark.asyncio
async def test_strict_artifact_reuse_reads_legacy_payload_without_new_vector_column() -> None:
    # Compatible cache payloads may predate V017; strict writes require V017.
    ingestor = Ingestor(tenant_id="tenant-a", config=config(), embedder=FakeEmbedder())
    conn = CaptureConn(fetchrow_result={"payload": {"vector": [0.1, 0.2, 0.3]}})
    result = await ingestor._lookup_reusable_embedding(
        conn,
        {
            "content_hash": "hash-alpha",
            "provider": "local-ai",
            "model_id": "nemotron-embed",
            "model_revision": "rev-2048",
            "dimensions": 3,
            "modality": "text",
        },
    )
    assert result == [0.1, 0.2, 0.3]
    assert "embedding_vector" not in conn.fetchrow_calls[0][0]


@pytest.mark.asyncio
async def test_strict_artifact_persist_fails_when_vector_schema_is_missing() -> None:
    ingestor = Ingestor(tenant_id="tenant-a", config=config(), embedder=FakeEmbedder())

    class MissingColumnOnExecute(CaptureConn):
        async def execute(self, sql: str, *args: object) -> str:
            await super().execute(sql, *args)
            raise UndefinedColumnError("missing embedding_vector")

    with pytest.raises(IngestionEmbeddingError, match="[Aa]rtifact.*schema|V017|embedding_vector"):
        await ingestor._persist_embedding_artifacts(
            MissingColumnOnExecute(), [text_chunk(vector=[0.1, 0.2, 0.3])]
        )


@pytest.mark.asyncio
async def test_artifact_search_binds_scope_identity_and_returns_image_bytes_for_multimodal_query() -> (
    None
):
    cfg = config(rag_multimodal_embedding_enabled=True)
    assert _artifact_query_modalities(cfg) == ("text", "table", "mixed", "image")
    assert _artifact_query_modalities(config(rag_multimodal_embedding_enabled=False)) == (
        "text",
        "table",
        "mixed",
    )
    row = {
        "child_id": uuid4(),
        "parent_id": uuid4(),
        "document_id": uuid4(),
        "text": "diagram of a red triangle",
        "page": 1,
        "modality": "image",
        "occurrence_id": uuid4(),
        "image_data": b"png-bytes",
        "embedding_id": "emb-image-red",
        "embedding_modality": "image",
        "similarity": 0.87,
    }
    conn = CaptureConn(
        fetchrow_result={"eligible_count": 1, "missing_count": 0},
        fetch_rows=[row],
    )
    results = await _semantic_artifact_search(
        FakePool(conn),
        cfg,
        "tenant-a",
        [0.1, 0.2, 0.3],
        5,
        "collection-a",
        modality="image",
    )

    assert len(results) == 1
    assert results[0].modality == Modality.IMAGE
    assert results[0].image_data == b"png-bytes"
    assert results[0].metadata["embedding_id"] == "emb-image-red"
    assert results[0].metadata["embedding_modality"] == "image"

    preflight_sql, preflight_args = conn.fetchrow_calls[0]
    search_sql, search_args = conn.fetch_calls[0]
    assert preflight_args == (
        "tenant-a",
        "local-ai",
        "nemotron-embed",
        "rev-2048",
        3,
        "image",
        "collection-a",
    )
    assert search_args == (
        "tenant-a",
        "local-ai",
        "nemotron-embed",
        "rev-2048",
        3,
        "image",
        "collection-a",
        "[0.100000,0.200000,0.300000]",
        5,
    )
    for sql in (preflight_sql, search_sql):
        assert "a.tenant_id = $1" in sql
        assert "a.model_revision = $4" in sql
        assert "a.dimensions = $5" in sql
        assert "a.modality = $6" in sql
        assert "dc.collection = $7" in sql
    assert "embedding_vector <=> $8::vector" in search_sql
    assert "c.image_data" in search_sql


@pytest.mark.asyncio
async def test_strict_semantic_provider_error_is_not_swallowed_as_lexical_only_result() -> None:
    lexical_result = SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        text="lexical fallback must not hide provider outage",
        source_channel=SearchChannel.LEXICAL,
    )

    async def lexical_search(_query: str, *, top_k: int):
        return [lexical_result]

    service = CanonicalRetrievalService(
        config=config(),
        pool=FakePool(CaptureConn()),
        embedder=RaisingEmbedder(),
        query_planner=FakePlanner(),
        fusion=PassthroughFusion(),
        lexical_search_fn=lexical_search,
    )

    with pytest.raises(RuntimeError, match="embedding provider unavailable"):
        await service.retrieve(RetrievalServiceRequest(query="alpha", tenant_id="tenant-a"))
