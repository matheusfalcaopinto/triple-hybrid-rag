"""Tests for Answer-to-Corpus ingestion module."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Iterator
from typing import Any, cast
from uuid import UUID, uuid5

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.answer_to_corpus import (
    ANSWER_TO_CORPUS_COLLECTION,
    ANSWER_TO_CORPUS_WORKFLOW,
    AnswerToCorpus,
    CorpusEntry,
)

# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def corpus() -> AnswerToCorpus:
    """Return a fresh AnswerToCorpus with default settings."""
    return AnswerToCorpus()


@pytest.fixture
def disabled_corpus() -> AnswerToCorpus:
    """Return an AnswerToCorpus configured with the feature disabled."""
    config = RAGConfig(rag_answer_corpus_enabled=False)
    return AnswerToCorpus(config=config)


@pytest.fixture
def high_threshold_corpus() -> AnswerToCorpus:
    """Return an AnswerToCorpus with a custom confidence threshold."""
    config = RAGConfig(
        rag_answer_corpus_enabled=True,
        rag_answer_corpus_confidence_threshold=0.9,
    )
    return AnswerToCorpus(config=config)


class _FakeAnswerEmbedder:
    provider = "fake-answer-embedder"
    model = "fake-answer-embedding-model"
    dim_store = 1024

    async def embed_texts(
        self, texts: list[str], *, raise_on_error: bool = False
    ) -> list[list[float]]:
        del raise_on_error
        return [[1.0, *([0.0] * 1023)] for _ in texts]

    async def close(self) -> None:
        return None


class _FakeAnswerChunker:
    def split_document(
        self, *, text: str, document_id: str, tenant_id: str
    ) -> tuple[list[Any], list[Any]]:
        from triple_hybrid_rag.types import ChildChunk, ParentChunk

        document_uuid = UUID(str(document_id))
        parent_id = uuid5(document_uuid, "answer-parent")
        child_id = uuid5(document_uuid, "answer-child")
        parent = ParentChunk(
            id=parent_id,
            document_id=document_uuid,
            tenant_id=tenant_id,
            index_in_document=0,
            text=text,
            token_count=len(text.split()),
            page_start=1,
            page_end=1,
            section_heading="Answer corpus",
        )
        child = ChildChunk(
            id=child_id,
            parent_id=parent_id,
            document_id=document_uuid,
            tenant_id=tenant_id,
            index_in_parent=0,
            text=text,
            token_count=len(text.split()),
            start_char_offset=0,
            end_char_offset=len(text),
            page=1,
            content_hash=f"answer:{document_uuid}:{hash(text)}",
        )
        parent.children = [child]
        return [parent], [child]


def _answer_ingestion_service_factory(**kwargs: Any) -> Any:
    from triple_hybrid_rag.ingestion.service import (
        CanonicalIngestionService,
        LegacyIngestorStrategy,
    )

    strategy = LegacyIngestorStrategy(
        tenant_id=kwargs["tenant_id"],
        collection=kwargs["collection"],
        config=kwargs["config"],
        pool=kwargs["pool"],
        embedder=_FakeAnswerEmbedder(),
    )
    strategy.ingestor.chunker = _FakeAnswerChunker()
    return CanonicalIngestionService(
        tenant_id=kwargs["tenant_id"],
        collection=kwargs["collection"],
        config=kwargs["config"],
        pool=kwargs["pool"],
        strategy=strategy,
    )


def _json_value(value: Any) -> Any:
    import json

    if isinstance(value, str):
        return json.loads(value)
    return value


async def _cleanup_answer_tenant(pool: Any, tenant_id: str) -> None:
    async with pool.acquire() as connection:
        await connection.execute("DELETE FROM rag_answer_citations WHERE tenant_id = $1", tenant_id)
        await connection.execute("DELETE FROM rag_claim_links WHERE tenant_id = $1", tenant_id)
        await connection.execute("DELETE FROM rag_claims WHERE tenant_id = $1", tenant_id)
        await connection.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
        await connection.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
        await connection.execute(
            "DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id
        )
        await connection.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
        await connection.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
        await connection.execute(
            "DELETE FROM rag_document_receipts WHERE tenant_id = $1", tenant_id
        )
        await connection.execute("DELETE FROM rag_document_sources WHERE tenant_id = $1", tenant_id)
        await connection.execute(
            "DELETE FROM rag_document_collections WHERE tenant_id = $1", tenant_id
        )
        await connection.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
        await connection.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)


# ── Initialization ──────────────────────────────────────────────────────────


class TestInitialization:
    """AnswerToCorpus construction and configuration."""

    def test_default_threshold(self, corpus: AnswerToCorpus) -> None:
        assert corpus.confidence_threshold == 0.7

    def test_custom_threshold(self, high_threshold_corpus: AnswerToCorpus) -> None:
        assert high_threshold_corpus.confidence_threshold == 0.9

    def test_enabled_by_default(self, corpus: AnswerToCorpus) -> None:
        assert corpus.enabled is True

    def test_disabled_via_config(self, disabled_corpus: AnswerToCorpus) -> None:
        assert disabled_corpus.enabled is False

    def test_constructor_explicit_threshold_overrides_config(self) -> None:
        config = RAGConfig(rag_answer_corpus_confidence_threshold=0.5)
        c = AnswerToCorpus(config=config, confidence_threshold=0.8)
        assert c.confidence_threshold == 0.8

    def test_empty_corpus_size(self, corpus: AnswerToCorpus) -> None:
        assert corpus.size == 0


# ── is_searchable ───────────────────────────────────────────────────────────


class TestIsSearchable:
    """Confidence threshold checks."""

    def test_above_threshold_is_searchable(self, corpus: AnswerToCorpus) -> None:
        assert corpus.is_searchable(0.95) is True
        assert corpus.is_searchable(0.71) is True

    def test_at_threshold_is_searchable(self, corpus: AnswerToCorpus) -> None:
        assert corpus.is_searchable(0.7) is True

    def test_below_threshold_is_not_searchable(self, corpus: AnswerToCorpus) -> None:
        assert corpus.is_searchable(0.69) is False
        assert corpus.is_searchable(0.0) is False

    def test_high_threshold_config(self, high_threshold_corpus: AnswerToCorpus) -> None:
        assert high_threshold_corpus.is_searchable(0.9) is True
        assert high_threshold_corpus.is_searchable(0.89) is False


# ── ingest_answer ───────────────────────────────────────────────────────────


class TestIngestAnswer:
    """Storing answers in the corpus."""

    @pytest.mark.asyncio
    async def test_returns_entry_id(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "Paris is the capital of France.",
            confidence=0.95,
        )
        assert isinstance(entry_id, str)
        assert len(entry_id) > 0

    @pytest.mark.asyncio
    async def test_increments_size(self, corpus: AnswerToCorpus) -> None:
        assert corpus.size == 0
        await corpus.ingest_answer("First fact.", confidence=0.9)
        assert corpus.size == 1
        await corpus.ingest_answer("Second fact.", confidence=0.9)
        assert corpus.size == 2

    @pytest.mark.asyncio
    async def test_stores_sources(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "Fact with sources.",
            confidence=0.9,
            sources=["doc-1", "doc-2"],
        )
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.sources == ("doc-1", "doc-2")

    @pytest.mark.asyncio
    async def test_stores_metadata(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "Fact with metadata.",
            confidence=0.9,
            metadata={"category": "geography", "source": "wikipedia"},
        )
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.metadata == {"category": "geography", "source": "wikipedia"}

    @pytest.mark.asyncio
    async def test_strips_answer_text(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "  Spaced out fact.  ",
            confidence=0.9,
        )
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.answer_text == "Spaced out fact."

    @pytest.mark.asyncio
    async def test_rejects_empty_text(self, corpus: AnswerToCorpus) -> None:
        with pytest.raises(ValueError, match="answer_text must be non-empty"):
            await corpus.ingest_answer("", confidence=0.9)
        with pytest.raises(ValueError, match="answer_text must be non-empty"):
            await corpus.ingest_answer("   ", confidence=0.9)

    @pytest.mark.asyncio
    async def test_rejects_low_confidence(self, corpus: AnswerToCorpus) -> None:
        with pytest.raises(ValueError, match="below threshold"):
            await corpus.ingest_answer("Low confidence fact.", confidence=0.3)

    @pytest.mark.asyncio
    async def test_rejects_when_disabled(self, disabled_corpus: AnswerToCorpus) -> None:
        with pytest.raises(ValueError, match="disabled"):
            await disabled_corpus.ingest_answer(
                "This will not be stored.",
                confidence=0.95,
            )


# ── search_corpus ───────────────────────────────────────────────────────────


class TestSearchCorpus:
    """Searching the corpus for relevant answers."""

    @pytest.mark.asyncio
    async def test_returns_matching_results(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Paris is the capital of France.", confidence=0.95)
        await corpus.ingest_answer("Berlin is the capital of Germany.", confidence=0.9)
        await corpus.ingest_answer("The sky is blue.", confidence=0.8)

        results = await corpus.search_corpus("capital of France", limit=10)

        assert len(results) >= 1
        texts = [r.answer_text for r in results]
        matching = [t for t in texts if "capital of France" in t or "Paris" in t]
        assert len(matching) >= 1, f"Expected a match, got texts: {texts}"

    @pytest.mark.asyncio
    async def test_results_ordered_by_relevance(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Python is a programming language.", confidence=0.95)
        await corpus.ingest_answer("Python is also a snake species.", confidence=0.9)

        results = await corpus.search_corpus("programming language", limit=5)

        assert len(results) >= 1
        best = results[0].answer_text
        assert "programming" in best

    @pytest.mark.asyncio
    async def test_respects_limit(self, corpus: AnswerToCorpus) -> None:
        for i in range(10):
            await corpus.ingest_answer(f"Fact number {i}.", confidence=0.9)

        results = await corpus.search_corpus("fact number", limit=3)
        assert len(results) <= 3

    @pytest.mark.asyncio
    async def test_empty_corpus_returns_empty(self, corpus: AnswerToCorpus) -> None:
        results = await corpus.search_corpus("anything")
        assert results == []

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Some fact.", confidence=0.9)
        results = await corpus.search_corpus("")
        assert results == []

    @pytest.mark.asyncio
    async def test_after_clear_returns_empty(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Temporary fact.", confidence=0.9)
        corpus.clear()
        results = await corpus.search_corpus("fact")
        assert results == []


# ─── Edge cases ─────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Boundary and error conditions."""

    def test_clear_empty_corpus(self, corpus: AnswerToCorpus) -> None:
        corpus.clear()
        assert corpus.size == 0

    def test_size_after_clear(self, corpus: AnswerToCorpus) -> None:
        corpus._entries["test"] = CorpusEntry(
            entry_id="test",
            answer_text="test",
            confidence=1.0,
            sources=(),
            metadata={},
            timestamp=0.0,
        )
        corpus._tokenized["test"] = frozenset({"test"})
        assert corpus.size == 1
        corpus.clear()
        assert corpus.size == 0

    @pytest.mark.asyncio
    async def test_ingest_sets_timestamp(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer("Timely fact.", confidence=0.95)
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.timestamp > 0

    @pytest.mark.asyncio
    async def test_search_results_are_corpus_entries(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Searchable fact.", confidence=0.95)
        results = await corpus.search_corpus("fact", limit=5)
        assert len(results) >= 1
        assert isinstance(results[0], CorpusEntry)


class _StaticPlanner:
    async def close(self) -> None:
        return None

    async def plan(self, query: str) -> Any:
        from triple_hybrid_rag.types import QueryPlan

        return QueryPlan(
            original_query=query,
            keywords=query.split(),
            semantic_query_text=query,
            lexical_top_k=10,
            semantic_top_k=0,
            graph_top_k=0,
            weights={"lexical": 1.0, "semantic": 0.0, "graph": 0.0},
        )


# ── Durable PostgreSQL filing ───────────────────────────────────────────────


@pytest.fixture
def live_answer_corpus_dsn() -> Iterator[str]:
    if os.getenv("THR_RUN_LIVE_ANSWER_CORPUS") != "1":
        pytest.skip("set THR_RUN_LIVE_ANSWER_CORPUS=1 to run live answer corpus checks")
    dsn = os.getenv(
        "THR_ANSWER_CORPUS_LIVE_DSN",
        "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
    )
    if ":55439/" not in dsn:
        pytest.skip("answer corpus live test only runs against the synthetic 55439 database")
    yield dsn


@pytest.mark.asyncio
async def test_durable_postgres_answer_filing_is_idempotent_restartable_and_tenant_scoped(
    live_answer_corpus_dsn: str,
) -> None:
    import asyncpg

    from triple_hybrid_rag.tenant import TenantScopedPool

    raw_pool = await asyncpg.create_pool(live_answer_corpus_dsn, min_size=1, max_size=2)
    tenant_id = f"answer-corpus-live-{uuid.uuid4().hex[:10]}"
    other_tenant_id = f"{tenant_id}-other"
    subject_id = "subject-live"
    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    other_scoped_pool = TenantScopedPool(raw_pool, other_tenant_id)
    try:
        corpus = AnswerToCorpus(
            config=RAGConfig(rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        entry_id = await corpus.ingest_answer(
            "Durable answers survive restart with cited sources.",
            confidence=0.95,
            sources=["doc-1", "chunk-2"],
            metadata={
                "source_trace_id": "trace-abc",
                "category": "qa",
                "subject_id": "spoofed-subject",
                "lifecycle": "deleted",
            },
            idempotency_key="answer-live-idempotency-key",
        )
        replay_id = await corpus.ingest_answer(
            "Durable answers survive restart with cited sources.",
            confidence=0.95,
            sources=["doc-1", "chunk-2"],
            metadata={
                "source_trace_id": "trace-abc",
                "category": "qa",
                "subject_id": "spoofed-subject",
                "lifecycle": "deleted",
            },
            idempotency_key="answer-live-idempotency-key",
        )
        assert replay_id == entry_id

        async with scoped_pool.acquire() as connection:
            count = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = 'answer_to_corpus'
                  AND idempotency_key = 'answer-live-idempotency-key'
                """,
                tenant_id,
            )
        assert count == 1

        async with scoped_pool.acquire() as connection:
            workflow_rows = await connection.fetch(
                """
                SELECT workflow_name, status, metadata
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                ORDER BY workflow_name
                """,
                tenant_id,
            )
            answer_job = next(
                row for row in workflow_rows if row["workflow_name"] == ANSWER_TO_CORPUS_WORKFLOW
            )
            canonical_job = next(
                row for row in workflow_rows if row["workflow_name"] == "canonical_ingestion"
            )
            documents = await connection.fetch(
                """
                SELECT d.file_path, d.collection, d.ingestion_status, d.metadata
                FROM rag_documents d
                JOIN rag_document_collections dc
                  ON dc.tenant_id = d.tenant_id
                 AND dc.document_id = d.id
                WHERE d.tenant_id = $1
                  AND dc.collection = $2
                """,
                tenant_id,
                ANSWER_TO_CORPUS_COLLECTION,
            )
        answer_metadata = _json_value(answer_job["metadata"])
        document_metadata = _json_value(documents[0]["metadata"])
        assert answer_job["status"] == "completed"
        assert answer_metadata["canonical_ingestion_success"] == "true"
        assert answer_metadata["collection"] == ANSWER_TO_CORPUS_COLLECTION
        assert canonical_job["status"] == "completed"
        assert len(documents) == 1
        assert documents[0]["file_path"].startswith(f"answer://{tenant_id}/{subject_id}/")
        assert documents[0]["collection"] == ANSWER_TO_CORPUS_COLLECTION
        assert documents[0]["ingestion_status"] == "completed"
        assert document_metadata["answer_source_refs"] == ["doc-1", "chunk-2"]
        assert document_metadata["answer_source_refs_verified"] is False
        assert document_metadata["claim_verified"] is False

        restarted = AnswerToCorpus(
            config=RAGConfig(rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        results = await restarted.search_corpus("restart cited", limit=5)
        assert [entry.entry_id for entry in results] == [entry_id]
        assert results[0].sources == ("doc-1", "chunk-2")
        assert results[0].metadata["source_trace_id"] == "trace-abc"
        assert "subject_id" not in results[0].metadata
        assert "lifecycle" not in results[0].metadata
        assert results[0].tenant_id == tenant_id
        assert results[0].subject_id == subject_id

        from triple_hybrid_rag.retrieval.service import (
            CanonicalRetrievalService,
            RetrievalServiceRequest,
        )

        retrieval = CanonicalRetrievalService(
            config=RAGConfig(
                _env_file=None,
                rag_lexical_enabled=True,
                rag_semantic_enabled=False,
                rag_graph_enabled=False,
                rag_rerank_enabled=False,
                rag_denoise_enabled=False,
                rag_entity_extraction_enabled=False,
                rag_safety_threshold=0.0,
                rag_final_top_k=5,
                rag_lexical_top_k=5,
            ),
            pool=raw_pool,
            query_planner=cast(Any, _StaticPlanner()),
        )
        retrieval_result = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Durable answers cited sources",
                tenant_id=tenant_id,
                collection=ANSWER_TO_CORPUS_COLLECTION,
                top_k=5,
            )
        )
        assert any(entry_id in str(hit.metadata) for hit in retrieval_result.results)
        assert any(
            "Durable answers survive restart" in hit.text for hit in retrieval_result.results
        )

        other_retrieval_result = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Durable answers cited sources",
                tenant_id=other_tenant_id,
                collection=ANSWER_TO_CORPUS_COLLECTION,
                top_k=5,
            )
        )
        assert other_retrieval_result.results == []

        other_tenant = AnswerToCorpus(
            config=RAGConfig(rag_answer_corpus_enabled=True),
            pool=other_scoped_pool,
            tenant_id=other_tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        assert await other_tenant.search_corpus("restart cited", limit=5) == []

        assert await restarted.delete_entry(entry_id) is True
        assert await corpus.search_corpus("restart cited", limit=5) == []
        after_delete_retrieval = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Durable answers cited sources",
                tenant_id=tenant_id,
                collection=ANSWER_TO_CORPUS_COLLECTION,
                top_k=5,
            )
        )
        assert after_delete_retrieval.results == []
        async with scoped_pool.acquire() as connection:
            deleted_documents = await connection.fetch(
                """
                SELECT d.ingestion_status, d.metadata
                FROM rag_documents d
                WHERE d.tenant_id = $1
                  AND d.metadata->>'answer_corpus_entry_id' = $2
                """,
                tenant_id,
                entry_id,
            )
            active_collections = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_document_collections dc
                JOIN rag_documents d
                  ON d.tenant_id = dc.tenant_id
                 AND d.id = dc.document_id
                WHERE dc.tenant_id = $1
                  AND dc.collection = $2
                  AND d.metadata->>'answer_corpus_entry_id' = $3
                """,
                tenant_id,
                ANSWER_TO_CORPUS_COLLECTION,
                entry_id,
            )
        assert deleted_documents
        assert {row["ingestion_status"] for row in deleted_documents} == {"deleted"}
        assert active_collections == 0
        after_delete = AnswerToCorpus(
            config=RAGConfig(rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        assert await after_delete.search_corpus("restart cited", limit=5) == []
        deleted_entries = await after_delete.load_durable_entries(include_deleted=True)
        assert deleted_entries[0].status == "deleted"
    finally:
        await _cleanup_answer_tenant(scoped_pool, tenant_id)
        await _cleanup_answer_tenant(other_scoped_pool, other_tenant_id)
        await raw_pool.close()


@pytest.mark.asyncio
async def test_answer_deletion_only_removes_matching_source_when_content_is_shared(
    live_answer_corpus_dsn: str,
) -> None:
    import asyncpg

    from triple_hybrid_rag.retrieval.service import (
        CanonicalRetrievalService,
        RetrievalServiceRequest,
    )
    from triple_hybrid_rag.tenant import TenantScopedPool
    from triple_hybrid_rag.types import SourceKind

    raw_pool = await asyncpg.create_pool(live_answer_corpus_dsn, min_size=1, max_size=2)
    tenant_id = f"answer-corpus-shared-{uuid.uuid4().hex[:10]}"
    subject_a = "subject-a"
    subject_b = "subject-b"
    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    answer_text = "Shared answer content survives one subject deletion."
    ordinary_source_uri = f"ordinary://{tenant_id}/shared-answer-content"
    try:
        ordinary_service = _answer_ingestion_service_factory(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            collection="general",
        )
        ordinary_result = await ordinary_service.ingest_text(
            answer_text,
            tenant_id=tenant_id,
            collection="general",
            title="Ordinary same-content document",
            source_uri=ordinary_source_uri,
            source_kind=SourceKind.TEXT,
            source_metadata={"source_uri": ordinary_source_uri, "kind": "ordinary"},
            job_id="ordinary-shared-content",
            resume=True,
        )
        assert ordinary_result.success is True

        corpus_a = AnswerToCorpus(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_a,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        corpus_b = AnswerToCorpus(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_b,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        entry_a = await corpus_a.ingest_answer(
            answer_text,
            confidence=0.96,
            sources=["source-a"],
            idempotency_key="shared-answer-subject-a",
        )
        entry_b = await corpus_b.ingest_answer(
            answer_text,
            confidence=0.97,
            sources=["source-b"],
            idempotency_key="shared-answer-subject-b",
        )
        assert entry_a != entry_b

        async with scoped_pool.acquire() as connection:
            source_rows = await connection.fetch(
                """
                SELECT document_id, source_id, canonical_source, metadata
                FROM rag_document_sources
                WHERE tenant_id = $1
                ORDER BY canonical_source
                """,
                tenant_id,
            )
        canonical_sources = {row["canonical_source"] for row in source_rows}
        source_ids_by_uri = {row["canonical_source"]: str(row["source_id"]) for row in source_rows}
        subject_a_source = next(
            source for source in canonical_sources if f"/{subject_a}/" in source
        )
        subject_b_source = next(
            source for source in canonical_sources if f"/{subject_b}/" in source
        )
        assert ordinary_source_uri in canonical_sources
        subject_a_source_id = source_ids_by_uri[subject_a_source]
        subject_b_source_id = source_ids_by_uri[subject_b_source]
        ordinary_source_id = source_ids_by_uri[ordinary_source_uri]
        assert subject_a_source != subject_b_source
        assert len({row["document_id"] for row in source_rows}) == 1

        assert await corpus_a.delete_entry(entry_a) is True
        assert await corpus_a.delete_entry(entry_a) is False

        retrieval = CanonicalRetrievalService(
            config=RAGConfig(
                _env_file=None,
                rag_lexical_enabled=True,
                rag_semantic_enabled=False,
                rag_graph_enabled=False,
                rag_rerank_enabled=False,
                rag_denoise_enabled=False,
                rag_entity_extraction_enabled=False,
                rag_safety_threshold=0.0,
                rag_final_top_k=5,
                rag_lexical_top_k=5,
            ),
            pool=raw_pool,
            query_planner=cast(Any, _StaticPlanner()),
        )
        answer_retrieval = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Shared answer subject deletion",
                tenant_id=tenant_id,
                collection=ANSWER_TO_CORPUS_COLLECTION,
                top_k=5,
            )
        )
        assert any(answer_text in hit.text for hit in answer_retrieval.results)
        source_uris = {
            source_uri
            for hit in answer_retrieval.results
            for source_uri in hit.metadata.get("source_uris", [])
        }
        assert subject_b_source in source_uris
        assert subject_a_source not in source_uris

        general_retrieval = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Shared answer subject deletion",
                tenant_id=tenant_id,
                collection="general",
                top_k=5,
            )
        )
        assert any(answer_text in hit.text for hit in general_retrieval.results)

        async with scoped_pool.acquire() as connection:
            remaining_sources = await connection.fetch(
                """
                SELECT canonical_source
                FROM rag_document_sources
                WHERE tenant_id = $1
                ORDER BY canonical_source
                """,
                tenant_id,
            )
            occurrence_metadata = await connection.fetchval(
                """
                SELECT metadata
                FROM rag_chunk_occurrences
                WHERE tenant_id = $1
                LIMIT 1
                """,
                tenant_id,
            )
        remaining_source_uris = {row["canonical_source"] for row in remaining_sources}
        occurrence_metadata_value = _json_value(occurrence_metadata)
        assert subject_a_source not in remaining_source_uris
        assert subject_b_source in remaining_source_uris
        assert ordinary_source_uri in remaining_source_uris
        occurrence_source_ids = set(occurrence_metadata_value["source_ids"])
        assert subject_a_source_id not in occurrence_source_ids
        assert subject_b_source_id in occurrence_source_ids
        assert ordinary_source_id in occurrence_source_ids

        assert await corpus_b.delete_entry(entry_b) is True
        answer_after_all_deleted = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Shared answer subject deletion",
                tenant_id=tenant_id,
                collection=ANSWER_TO_CORPUS_COLLECTION,
                top_k=5,
            )
        )
        assert answer_after_all_deleted.results == []
        general_after_answers_deleted = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="Shared answer subject deletion",
                tenant_id=tenant_id,
                collection="general",
                top_k=5,
            )
        )
        assert any(answer_text in hit.text for hit in general_after_answers_deleted.results)
        async with scoped_pool.acquire() as connection:
            status = await connection.fetchval(
                """
                SELECT ingestion_status
                FROM rag_documents
                WHERE tenant_id = $1
                """,
                tenant_id,
            )
        assert status == "completed"
    finally:
        await _cleanup_answer_tenant(scoped_pool, tenant_id)
        await raw_pool.close()


@pytest.mark.asyncio
async def test_answer_to_corpus_concurrent_same_key_does_not_duplicate_canonical_rows(
    live_answer_corpus_dsn: str,
) -> None:
    import asyncpg

    from triple_hybrid_rag.tenant import TenantScopedPool

    raw_pool = await asyncpg.create_pool(live_answer_corpus_dsn, min_size=1, max_size=4)
    tenant_id = f"answer-corpus-concurrent-{uuid.uuid4().hex[:10]}"
    subject_id = "subject-concurrent"
    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    try:
        corpus_a = AnswerToCorpus(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        corpus_b = AnswerToCorpus(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=_answer_ingestion_service_factory,
        )
        entry_ids = await asyncio.gather(
            corpus_a.ingest_answer(
                "Concurrent filing should produce one canonical answer source.",
                confidence=0.95,
                sources=["source-concurrent"],
                idempotency_key="shared-concurrent-answer-key",
            ),
            corpus_b.ingest_answer(
                "Concurrent filing should produce one canonical answer source.",
                confidence=0.95,
                sources=["source-concurrent"],
                idempotency_key="shared-concurrent-answer-key",
            ),
        )
        assert entry_ids[0] == entry_ids[1]
        async with scoped_pool.acquire() as connection:
            answer_jobs = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND idempotency_key = 'shared-concurrent-answer-key'
                """,
                tenant_id,
                ANSWER_TO_CORPUS_WORKFLOW,
            )
            canonical_jobs = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = 'canonical_ingestion'
                  AND job_id = $2
                """,
                tenant_id,
                f"{entry_ids[0]}:canonical-ingestion",
            )
            answer_sources = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_document_sources
                WHERE tenant_id = $1
                  AND metadata ? 'answer_corpus_entry_id'
                """,
                tenant_id,
            )
            answer_documents = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_documents
                WHERE tenant_id = $1
                  AND metadata->>'answer_corpus_entry_id' = $2
                """,
                tenant_id,
                entry_ids[0],
            )
        assert answer_jobs == 1
        assert canonical_jobs == 1
        assert answer_sources == 1
        assert answer_documents == 1
    finally:
        await _cleanup_answer_tenant(scoped_pool, tenant_id)
        await raw_pool.close()


@pytest.mark.asyncio
async def test_answer_to_corpus_does_not_complete_filing_job_when_canonical_ingestion_fails(
    live_answer_corpus_dsn: str,
) -> None:
    import asyncpg

    from triple_hybrid_rag.ingestion.ingest import IngestStats
    from triple_hybrid_rag.ingestion.service import IngestionServiceResult
    from triple_hybrid_rag.tenant import TenantScopedPool

    class FailingCanonicalService:
        async def ingest_text(self, *_args: Any, **_kwargs: Any) -> IngestionServiceResult:
            return IngestionServiceResult(
                success=False,
                source_document="answer://failed",
                stats=IngestStats(),
                job_id="failed-canonical",
                error="canonical store unavailable",
            )

    def failing_factory(**_kwargs: Any) -> FailingCanonicalService:
        return FailingCanonicalService()

    raw_pool = await asyncpg.create_pool(live_answer_corpus_dsn, min_size=1, max_size=2)
    tenant_id = f"answer-corpus-fail-{uuid.uuid4().hex[:10]}"
    subject_id = "subject-live"
    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    try:
        corpus = AnswerToCorpus(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            pool=scoped_pool,
            tenant_id=tenant_id,
            subject_id=subject_id,
            ingestion_service_factory=failing_factory,
        )
        with pytest.raises(RuntimeError, match="canonical store unavailable"):
            await corpus.ingest_answer(
                "This answer should not be marked filed.",
                confidence=0.95,
                idempotency_key="answer-failure-idempotency-key",
            )

        async with scoped_pool.acquire() as connection:
            count = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND idempotency_key = 'answer-failure-idempotency-key'
                """,
                tenant_id,
                ANSWER_TO_CORPUS_WORKFLOW,
            )
        assert count == 0
        assert corpus.size == 0
    finally:
        await _cleanup_answer_tenant(scoped_pool, tenant_id)
        await raw_pool.close()
