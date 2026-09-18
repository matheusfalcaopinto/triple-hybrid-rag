"""Live PostgreSQL checks for canonical retrieval occurrence and cache contracts."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import asyncpg
import pytest

from triple_hybrid_rag.capabilities import GateStatus
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding, build_eval_gate_binding
from triple_hybrid_rag.retrieval.caching import QueryCache
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest
from triple_hybrid_rag.types import QueryPlan

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)


def _live_dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_CANONICAL_RETRIEVAL") != "1":
        pytest.skip("set THR_RUN_LIVE_CANONICAL_RETRIEVAL=1 to run live canonical retrieval checks")
    return os.environ.get("THR_CANONICAL_RETRIEVAL_DATABASE_URL", _DEFAULT_DSN)


class _FakeBM25Okapi:
    def __init__(self, corpus: Sequence[Sequence[str]]) -> None:
        self.corpus = [list(tokens) for tokens in corpus]

    def get_scores(self, query_tokens: Sequence[str]) -> list[float]:
        return [float(sum(tokens.count(token) for token in query_tokens)) for tokens in self.corpus]


def _gate_binding(tenant_id: str, capability_id: str) -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id=tenant_id,
        config_fingerprint="config:live",
        model_fingerprint="model:live",
        corpus_fingerprint="corpus:live",
        schema_revision="schema:v012",
        code_revision="code:live",
    )


def _passing_gate(
    tenant_id: str, capability_id: str, binding: EvalGateBinding | None = None
) -> dict[str, dict[str, object]]:
    metadata: dict[str, object] = {
        "tenant_id": tenant_id,
        "capability_id": capability_id,
        "config_fingerprint": "config:live",
        "model_fingerprint": "model:live",
        "corpus_fingerprint": "corpus:live",
        "schema_revision": "schema:v012",
        "code_revision": "code:live",
        "required_metrics": ["ndcg", "mrr", "recall"],
        "threshold_version": "retrieval_quality.v1",
        "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
        "pass_explicit": True,
        "validation_tier": "candidate_runtime_real_provider",
        "real_provider_validation": True,
        "promotion_eligible": True,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
    }
    if binding is not None:
        metadata.update(binding.to_dict())
    return {
        f"eval.{capability_id}.retrieval_quality": {
            "status": GateStatus.PASSING.value,
            "metrics": {"ndcg@5": 1.0, "mrr": 1.0, "recall@10": 1.0, "pass": True},
            "metadata": metadata,
        }
    }


class _StaticPlanner:
    async def close(self) -> None:
        return None

    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=query.split(),
            semantic_query_text=query,
            lexical_top_k=10,
            semantic_top_k=0,
            graph_top_k=0,
            weights={"lexical": 1.0, "semantic": 0.0, "graph": 0.0},
        )


def _deterministic_uuid(scope: str, value: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"triple-hybrid-rag-live:{scope}:{value}")


async def _set_tenant(conn: asyncpg.Connection, tenant_id: str) -> None:
    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


async def _seed_same_child_two_occurrences(
    pool: asyncpg.Pool, *, tenant_id: str, tenant_b: str, collection: str
) -> dict[str, Any]:
    document_a = _deterministic_uuid(tenant_id, "document-a")
    document_b = _deterministic_uuid(tenant_id, "document-b")
    parent_a = _deterministic_uuid(tenant_id, "parent-a")
    parent_b = _deterministic_uuid(tenant_id, "parent-b")
    child = _deterministic_uuid(tenant_id, "shared-child")
    occurrence_a = _deterministic_uuid(tenant_id, "occurrence-a")
    occurrence_b = _deterministic_uuid(tenant_id, "occurrence-b")
    text = f"alpha retrieval occurrence proof {tenant_id} repeated shared chunk"

    async with pool.acquire() as conn:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            await conn.execute(
                """
                INSERT INTO rag_documents (
                    id, tenant_id, hash_sha256, file_name, file_path, mime_type,
                    collection, title, ingestion_status, metadata
                )
                VALUES
                    (
                        $1, $2, $3, 'doc-a.txt', 'file:///tmp/doc-a.txt', 'text/plain',
                        $6, 'Doc A', 'completed',
                        jsonb_build_object('source_uri', 'file:///tmp/doc-a.txt', 'source_uris', ARRAY['file:///tmp/doc-a.txt'])
                    ),
                    (
                        $4, $2, $5, 'doc-b.txt', 'file:///tmp/doc-b.txt', 'text/plain',
                        $6, 'Doc B', 'completed',
                        jsonb_build_object('source_uri', 'file:///tmp/doc-b.txt', 'source_uris', ARRAY['file:///tmp/doc-b.txt'])
                    )
                ON CONFLICT (tenant_id, hash_sha256) DO UPDATE
                SET updated_at = now(), file_path = EXCLUDED.file_path, metadata = EXCLUDED.metadata
                """,
                document_a,
                tenant_id,
                f"{tenant_id}:doc-a",
                document_b,
                f"{tenant_id}:doc-b",
                collection,
            )
            await conn.execute(
                """
                INSERT INTO rag_document_collections (tenant_id, document_id, collection)
                VALUES ($1, $2, $4), ($1, $3, $4)
                ON CONFLICT DO NOTHING
                """,
                tenant_id,
                document_a,
                document_b,
                collection,
            )
            await conn.execute(
                """
                INSERT INTO rag_parent_chunks (
                    id, document_id, tenant_id, index_in_document, text, token_count,
                    page_start, page_end, section_heading, metadata
                )
                VALUES
                    ($1, $2, $5, 0, $6, 8, 1, 1, 'A', '{}'),
                    ($3, $4, $5, 0, $6, 8, 2, 2, 'B', '{}')
                ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text
                """,
                parent_a,
                document_a,
                parent_b,
                document_b,
                tenant_id,
                text,
            )
            await conn.execute(
                """
                INSERT INTO rag_child_chunks (
                    id, parent_id, document_id, tenant_id, index_in_parent, text,
                    token_count, start_char_offset, end_char_offset, page, modality,
                    content_hash, metadata
                )
                VALUES ($1, $2, $3, $4, 0, $5, 8, 0, $6, 1, 'text', $7, '{}')
                ON CONFLICT (tenant_id, content_hash) DO UPDATE SET text = EXCLUDED.text
                """,
                child,
                parent_a,
                document_a,
                tenant_id,
                text,
                len(text),
                f"{tenant_id}:shared-child",
            )
            await conn.execute(
                """
                INSERT INTO rag_chunk_occurrences (
                    id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                    index_in_document, index_in_parent, chunker_version,
                    start_char_offset, end_char_offset, page, metadata
                )
                VALUES
                    ($1, $3, $4, $5, $6, $9, 0, 0, 'test/live', 7, 37, 1, '{"source":"a"}'),
                    ($2, $3, $7, $8, $10, $9, 0, 0, 'test/live', 11, 41, 2, '{"source":"b"}')
                ON CONFLICT (tenant_id, occurrence_key) DO UPDATE
                SET metadata = EXCLUDED.metadata,
                    start_char_offset = EXCLUDED.start_char_offset,
                    end_char_offset = EXCLUDED.end_char_offset,
                    page = EXCLUDED.page
                """,
                occurrence_a,
                occurrence_b,
                tenant_id,
                f"{tenant_id}:occurrence-a",
                document_a,
                parent_a,
                f"{tenant_id}:occurrence-b",
                document_b,
                child,
                parent_b,
            )
            await conn.execute(
                """
                INSERT INTO rag_corpus_revisions (tenant_id, revision)
                VALUES ($1, 1)
                ON CONFLICT (tenant_id) DO UPDATE SET revision = GREATEST(rag_corpus_revisions.revision, 1)
                """,
                tenant_id,
            )
            await _set_tenant(conn, tenant_b)
            await conn.execute(
                """
                INSERT INTO rag_corpus_revisions (tenant_id, revision)
                VALUES ($1, 1)
                ON CONFLICT (tenant_id) DO UPDATE SET revision = GREATEST(rag_corpus_revisions.revision, 1)
                """,
                tenant_b,
            )
    return {
        "text": text,
        "occurrence_ids": {occurrence_a, occurrence_b},
        "document_ids": {document_a, document_b},
        "child_id": child,
        "sources_by_document": {
            document_a: {
                "source_uri": "file:///tmp/doc-a.txt",
                "file_name": "doc-a.txt",
                "title": "Doc A",
                "char_start": 7,
                "char_end": 37,
                "page_start": 1,
                "page_end": 1,
            },
            document_b: {
                "source_uri": "file:///tmp/doc-b.txt",
                "file_name": "doc-b.txt",
                "title": "Doc B",
                "char_start": 11,
                "char_end": 41,
                "page_start": 2,
                "page_end": 2,
            },
        },
    }


async def _read_revision(pool: asyncpg.Pool, tenant_id: str) -> int:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            revision = await conn.fetchval(
                "SELECT revision FROM rag_corpus_revisions WHERE tenant_id = $1", tenant_id
            )
    assert revision is not None
    return int(revision)


async def _bump_revision(pool: asyncpg.Pool, tenant_id: str) -> None:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            await conn.execute(
                "UPDATE rag_child_chunks SET metadata = jsonb_set(metadata, '{revision_probe}', to_jsonb(now()::text), true) WHERE tenant_id = $1",
                tenant_id,
            )


async def _cleanup(pool: asyncpg.Pool, *tenant_ids: str) -> None:
    for tenant_id in tenant_ids:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await _set_tenant(conn, tenant_id)
                await conn.execute(
                    "DELETE FROM rag_entity_mentions WHERE tenant_id = $1", tenant_id
                )
                await conn.execute("DELETE FROM rag_relations WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_entities WHERE tenant_id = $1", tenant_id)
                await conn.execute(
                    "DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id
                )
                await conn.execute(
                    "DELETE FROM rag_document_collections WHERE tenant_id = $1", tenant_id
                )
                await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
                await conn.execute(
                    "DELETE FROM rag_corpus_revisions WHERE tenant_id = $1", tenant_id
                )


async def _seed_graph_entity_mention(
    pool: asyncpg.Pool, *, tenant_id: str, collection: str
) -> dict[str, Any]:
    seed = await _seed_same_child_two_occurrences(
        pool, tenant_id=tenant_id, tenant_b=f"{tenant_id}-empty", collection=collection
    )
    document_id = next(iter(seed["document_ids"]))
    child_id = seed["child_id"]
    parent_id = _deterministic_uuid(tenant_id, "parent-a")
    entity_id = _deterministic_uuid(tenant_id, "entity-alpha")
    mention_id = _deterministic_uuid(tenant_id, "mention-alpha")
    async with pool.acquire() as conn:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            await conn.execute(
                """
                INSERT INTO rag_entities (
                    id, tenant_id, document_id, entity_type, name, canonical_name, metadata
                )
                VALUES ($1, $2, $3, 'CONCEPT', 'GraphNeedle', 'graphneedle', '{}')
                ON CONFLICT (tenant_id, canonical_name) DO UPDATE
                SET name = EXCLUDED.name, document_id = EXCLUDED.document_id
                """,
                entity_id,
                tenant_id,
                document_id,
            )
            await conn.execute(
                """
                INSERT INTO rag_entity_mentions (
                    id, tenant_id, entity_id, parent_chunk_id, child_chunk_id,
                    document_id, mention_text, confidence, char_start, char_end
                )
                VALUES ($1, $2, $3, $4, $5, $6, 'GraphNeedle', 1.0, 0, 11)
                ON CONFLICT (id) DO UPDATE SET mention_text = EXCLUDED.mention_text
                """,
                mention_id,
                tenant_id,
                entity_id,
                parent_id,
                child_id,
                document_id,
            )
    return {**seed, "entity_id": entity_id, "mention_id": mention_id}


class _StaticGraphPlanner:
    async def close(self) -> None:
        return None

    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=query.split(),
            semantic_query_text=query,
            lexical_top_k=0,
            semantic_top_k=0,
            graph_top_k=5,
            weights={"lexical": 0.0, "semantic": 0.0, "graph": 1.0},
        )


@pytest.mark.asyncio
async def test_live_canonical_retrieval_occurrences_cache_revision_and_tenant_isolation() -> None:
    dsn = _live_dsn()
    suffix = uuid4().hex[:10]
    tenant_id = f"retrieval-live-{suffix}"
    tenant_b = f"retrieval-live-b-{suffix}"
    collection = "docs"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        seed = await _seed_same_child_two_occurrences(
            pool, tenant_id=tenant_id, tenant_b=tenant_b, collection=collection
        )
        initial_revision = await _read_revision(pool, tenant_id)
        cache = QueryCache()
        service = CanonicalRetrievalService(
            config=RAGConfig(
                _env_file=None,  # type: ignore[call-arg]
                rag_lexical_enabled=True,
                rag_semantic_enabled=False,
                rag_graph_enabled=False,
                rag_rerank_enabled=False,
                rag_denoise_enabled=False,
                rag_safety_threshold=0.0,
                rag_final_top_k=5,
                rag_lexical_top_k=5,
            ),
            pool=pool,
            query_planner=cast(Any, _StaticPlanner()),
            cache=cache,
        )
        request = RetrievalServiceRequest(
            query=f"alpha retrieval occurrence proof {tenant_id}",
            tenant_id=tenant_id,
            collection=collection,
            top_k=5,
        )

        first = await service.retrieve(request)
        second = await service.retrieve(request)
        await _bump_revision(pool, tenant_id)
        bumped_revision = await _read_revision(pool, tenant_id)
        after_bump = await service.retrieve(request)
        tenant_b_result = await service.retrieve(
            RetrievalServiceRequest(
                query=request.query,
                tenant_id=tenant_b,
                collection=collection,
                top_k=5,
            )
        )

        assert len(first.results) == 2
        assert {result.occurrence_id for result in first.results} == seed["occurrence_ids"]
        assert {result.document_id for result in first.results} == seed["document_ids"]
        assert {tuple(result.metadata["child_ids"]) for result in first.results} == {
            (str(seed["child_id"]),)
        }
        for result in first.results:
            expected_source = seed["sources_by_document"][result.document_id]
            assert result.title == expected_source["title"]
            assert result.metadata["source_uri"] == expected_source["source_uri"]
            assert result.metadata["file_name"] == expected_source["file_name"]
            assert result.metadata["title"] == expected_source["title"]
            assert result.metadata["char_start"] == expected_source["char_start"]
            assert result.metadata["char_end"] == expected_source["char_end"]
            assert result.metadata["page_start"] == expected_source["page_start"]
            assert result.metadata["page_end"] == expected_source["page_end"]
            assert result.metadata["source_document"]["source_uri"] == expected_source["source_uri"]
            assert expected_source["source_uri"] in result.metadata["source_uris"]
        assert first.metadata["trace"]["route_policy"]["corpus_revision"] == initial_revision
        assert second.metadata["cache_hit"] is True
        assert second.metadata["trace"]["route_policy"]["cache_hit"] is True
        assert bumped_revision > initial_revision
        assert "cache_hit" not in after_bump.metadata
        assert after_bump.metadata["trace"]["route_policy"]["corpus_revision"] == bumped_revision
        assert tenant_b_result.results == []
        assert tenant_b_result.metadata["trace"]["warnings"] == []
    finally:
        await _cleanup(pool, tenant_id, tenant_b)
        await pool.close()


@pytest.mark.asyncio
async def test_live_canonical_graph_postgres_provider_uses_occurrence_sources_and_tenant_scope() -> (
    None
):
    dsn = _live_dsn()
    suffix = uuid4().hex[:10]
    tenant_id = f"retrieval-graph-live-{suffix}"
    tenant_b = f"retrieval-graph-live-b-{suffix}"
    collection = "docs"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        seed = await _seed_graph_entity_mention(pool, tenant_id=tenant_id, collection=collection)
        config = RAGConfig(
            _env_file=None,  # type: ignore[call-arg]
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=True,
            rag_graph_store_provider="postgres",
            rag_rerank_enabled=False,
            rag_denoise_enabled=False,
            rag_safety_threshold=0.0,
            rag_final_top_k=5,
            rag_graph_top_k=5,
        )
        service = CanonicalRetrievalService(
            config=config,
            pool=pool,
            query_planner=cast(Any, _StaticGraphPlanner()),
        )

        result = await service.retrieve(
            RetrievalServiceRequest(
                query="GraphNeedle",
                tenant_id=tenant_id,
                collection=collection,
                top_k=5,
            )
        )
        tenant_b_result = await service.retrieve(
            RetrievalServiceRequest(
                query="GraphNeedle",
                tenant_id=tenant_b,
                collection=collection,
                top_k=5,
            )
        )

        assert len(result.graph_results) == 1
        graph_hit = result.graph_results[0]
        assert graph_hit.document_id in seed["document_ids"]
        assert graph_hit.metadata["provider"] == "postgres-sql-graph"
        assert graph_hit.metadata["source_uri"].startswith("file:///tmp/doc-")
        assert graph_hit.metadata["source_document"]["file_name"].startswith("doc-")
        assert tenant_b_result.graph_results == []
    finally:
        await _cleanup(pool, tenant_id, tenant_b, f"{tenant_id}-empty")
        await pool.close()


@pytest.mark.asyncio
async def test_live_public_rag_preserves_occurrences_with_runtime_credentials() -> None:
    from triple_hybrid_rag.rag import RAG

    dsn = _live_dsn()
    suffix = uuid4().hex[:10]
    tenant_id, tenant_b = f"library-live-{suffix}", f"library-live-b-{suffix}"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1)
    rag = RAG(
        RAGConfig(
            _env_file=None,  # type: ignore[call-arg]
            rag_embed_provider="local",
            rag_rerank_provider="local_vrag",
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_rerank_enabled=False,
            rag_denoise_enabled=False,
            rag_safety_threshold=0.0,
        ),
        pool=pool,
    )
    await rag.query_planner.close()
    rag.query_planner = cast(Any, _StaticPlanner())
    try:
        seed = await _seed_same_child_two_occurrences(
            pool, tenant_id=tenant_id, tenant_b=tenant_b, collection="docs"
        )
        result = await rag.retrieve("alpha retrieval occurrence proof", tenant_id, "docs")
        assert len(result.results) == 2
        assert {row.occurrence_id for row in result.results} == seed["occurrence_ids"]
        for row in result.results:
            assert (
                row.metadata["source_uri"]
                == seed["sources_by_document"][row.document_id]["source_uri"]
            )
        other = await rag.retrieve("alpha retrieval occurrence proof", tenant_b, "docs")
        assert other.results == []
        async with pool.acquire() as connection:
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 0
    finally:
        await rag.close()
        await _cleanup(pool, tenant_id, tenant_b)
        await pool.close()


@pytest.mark.asyncio
async def test_live_canonical_bm25_loads_occurrence_corpus_with_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = _live_dsn()
    suffix = uuid4().hex[:10]
    tenant_id = f"retrieval-bm25-live-{suffix}"
    tenant_b = f"retrieval-bm25-live-b-{suffix}"
    collection = "docs"

    stores_module = __import__("triple_hybrid_rag.retrieval.stores", fromlist=["unused"])
    monkeypatch.setattr(stores_module, "_load_bm25_factory", lambda: _FakeBM25Okapi)

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        seed = await _seed_same_child_two_occurrences(
            pool, tenant_id=tenant_id, tenant_b=tenant_b, collection=collection
        )
        initial_revision = await _read_revision(pool, tenant_id)
        config = RAGConfig(
            _env_file=None,  # type: ignore[call-arg]
            rag_lexical_enabled=False,
            rag_semantic_enabled=False,
            rag_graph_enabled=False,
            rag_rerank_enabled=False,
            rag_denoise_enabled=False,
            rag_safety_threshold=0.0,
            rag_final_top_k=5,
            rag_lexical_top_k=5,
            rag_bm25_enabled=True,
            rag_lexical_store_provider="bm25",
        )
        binding = build_eval_gate_binding(
            config=config,
            tenant_id=tenant_id,
            corpus_id="canonical_retrieval_corpus",
            corpus_revision=initial_revision,
        )
        service = CanonicalRetrievalService(
            config=config,
            pool=pool,
            query_planner=cast(Any, _StaticPlanner()),
            eval_gate_status=_passing_gate(tenant_id, "bm25", binding),
        )

        result = await service.retrieve(
            RetrievalServiceRequest(
                query=f"alpha retrieval occurrence proof {tenant_id}",
                tenant_id=tenant_id,
                collection=collection,
                top_k=5,
            )
        )
        tenant_b_result = await service.retrieve(
            RetrievalServiceRequest(
                query=f"alpha retrieval occurrence proof {tenant_id}",
                tenant_id=tenant_b,
                collection=collection,
                top_k=5,
            )
        )

        assert len(result.results) == 2
        assert {item.occurrence_id for item in result.results} == seed["occurrence_ids"]
        assert {item.document_id for item in result.results} == seed["document_ids"]
        assert {item.metadata["candidate_channel"] for item in result.results} == {"bm25"}
        for item in result.results:
            expected_source = seed["sources_by_document"][item.document_id]
            assert item.metadata["source_uri"] == expected_source["source_uri"]
            assert item.metadata["char_start"] == expected_source["char_start"]
            assert item.metadata["char_end"] == expected_source["char_end"]
            assert item.metadata["source_document"]["file_name"] == expected_source["file_name"]
        assert tenant_b_result.results == []
    finally:
        await _cleanup(pool, tenant_id, tenant_b)
        await pool.close()
