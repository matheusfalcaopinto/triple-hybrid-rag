from __future__ import annotations

import asyncio
import os
from datetime import datetime
from typing import cast
from uuid import UUID, uuid4

import asyncpg
import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    GraphFactPromotionService,
    stable_candidate_fact_id,
)
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import Relation

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _live_dsn() -> str:
    if os.getenv("THR_RUN_LIVE_REVIEW_QUEUE") != "1":
        pytest.skip("set THR_RUN_LIVE_REVIEW_QUEUE=1 to run live review queue tests")
    dsn = os.getenv("THR_COMPLETION_DATABASE_URL")
    if not dsn:
        pytest.skip("set THR_COMPLETION_DATABASE_URL to the synthetic 55439 database")
    if ":55439/" not in dsn:
        pytest.skip("graph fact promotion live test only runs against synthetic 55439 database")
    return dsn


def _evidence(
    tenant_id: str,
    evidence_id: str,
    document_id: str,
    chunk_id: str,
    *,
    quote: str,
    occurrence_id: str | None = None,
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner:{evidence_id}",
        document_id=document_id,
        chunk_id=chunk_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=len(quote)),
        weight=0.9,
        extractor_id="entity-relation-extractor",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        occurrence_id=occurrence_id,
        created_at=datetime(2026, 4, 29, 12, 0, 0),
        metadata={"quote": quote, "source_uri": f"fixture://{tenant_id}/{evidence_id}"},
    )


async def _seed_occurrence_source(
    raw_pool: asyncpg.Pool, tenant_id: str, suffix: str
) -> tuple[str, str, str, str]:
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    source_id = f"source-{suffix}-{uuid4().hex}"
    content_hash = uuid4().hex
    scoped = TenantScopedPool(raw_pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type,
            collection, source_id, source_kind, canonical_source, identity_contract,
            ingestion_status, metadata
        ) VALUES (
            $1::uuid, $2, $3, $4, $5, 'text/plain', 'graph-fixture',
            $6, 'test-fixture', $7, 'graph-occurrence-fixture/v1',
            'completed', $8::jsonb
        )
        """,
        document_id,
        tenant_id,
        content_hash,
        f"{tenant_id}-{suffix}.md",
        f"/synthetic/{tenant_id}/{suffix}.md",
        source_id,
        f"fixture://{tenant_id}/{suffix}",
        '{"synthetic": true, "fixture": "graph_occurrence"}',
    )
    await scoped.execute(
        """
        INSERT INTO rag_document_sources(
            tenant_id, document_id, source_id, source_kind, canonical_source,
            file_name, file_path, metadata
        ) VALUES ($1, $2::uuid, $3, 'test-fixture', $4, $5, $6, $7::jsonb)
        """,
        tenant_id,
        document_id,
        source_id,
        f"fixture://{tenant_id}/{suffix}",
        f"{tenant_id}-{suffix}.md",
        f"/synthetic/{tenant_id}/{suffix}.md",
        '{"synthetic": true, "fixture": "graph_occurrence"}',
    )
    await scoped.execute(
        """
        INSERT INTO rag_document_collections(tenant_id, document_id, collection)
        VALUES ($1, $2::uuid, 'graph-fixture')
        """,
        tenant_id,
        document_id,
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(
            id, document_id, tenant_id, index_in_document, text, token_count, metadata
        ) VALUES ($1::uuid, $2::uuid, $3, 0, $4, 8, $5::jsonb)
        """,
        parent_id,
        document_id,
        tenant_id,
        f"Acme supports Atlas parent text {suffix}",
        '{"synthetic": true, "fixture": "graph_occurrence"}',
    )
    await scoped.execute(
        """
        INSERT INTO rag_child_chunks(
            id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, content_hash, metadata
        ) VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, $5, 8, 0, 64, $6, $7::jsonb)
        """,
        chunk_id,
        parent_id,
        document_id,
        tenant_id,
        f"Acme supports Atlas child text {suffix}",
        uuid4().hex,
        '{"synthetic": true, "fixture": "graph_occurrence"}',
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version,
            start_char_offset, end_char_offset, metadata
        ) VALUES (
            $1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid,
            0, 0, 'graph-occurrence-fixture/v1', 0, 64, $7::jsonb
        )
        """,
        occurrence_id,
        tenant_id,
        f"graph-occurrence-fixture:{document_id}:{chunk_id}:{suffix}",
        document_id,
        parent_id,
        chunk_id,
        '{"synthetic": true, "fixture": "graph_occurrence"}',
    )
    return document_id, chunk_id, occurrence_id, source_id


async def _cleanup_test_fixtures(raw_pool: asyncpg.Pool, tenant_id: str) -> None:
    assert tenant_id.startswith("graph-promotion-")
    UUID(tenant_id.rsplit("-", 1)[1])
    scoped = TenantScopedPool(raw_pool, tenant_id)
    await scoped.execute("DELETE FROM graph_write_queue WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_claim_chains WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_claim_links WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_answer_citations WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_claims WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_relations WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_entity_mentions WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_entities WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_chunk_artifacts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_embedding_artifacts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_document_receipts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_page_artifacts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_document_collections WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_document_sources WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_corpus_revisions WHERE tenant_id = $1", tenant_id)


def _candidate(
    tenant_id: str,
    chunk_id: str,
    evidence_links: list[EvidenceLink],
    *,
    predicate: str = "RELATED_TO",
    object_value: str = "Project Atlas",
    confidence: float = 0.91,
    document_id: str | None = None,
    occurrence_id: str | None = None,
) -> CandidateFactRecord:
    fact_id = stable_candidate_fact_id(
        tenant_id=tenant_id,
        subject="Acme Corp",
        predicate=predicate,
        object_value=object_value,
        chunk_id=chunk_id,
    )
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=document_id or f"doc:{chunk_id}",
        chunk_id=chunk_id,
        subject="Acme Corp",
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        evidence_links=evidence_links,
        extractor_id="entity-relation-extractor",
        extractor_version="candidate-fact-v1",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        occurrence_id=occurrence_id,
    )


@pytest.mark.asyncio
async def test_postgres_fact_promotion_persists_restart_idempotence_and_tenant_scope() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_a = f"graph-promotion-a-{uuid4().hex}"
    tenant_b = f"graph-promotion-b-{uuid4().hex}"
    try:
        store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_a))
        service = GraphFactPromotionService(store=store)
        first = _candidate(
            tenant_a,
            "source-a",
            [_evidence(tenant_a, "ev-a", "doc-a", "source-a", quote="Acme supports Atlas.")],
        )
        second = _candidate(
            tenant_a,
            "source-b",
            [_evidence(tenant_a, "ev-b", "doc-b", "source-b", quote="Atlas cites Acme.")],
        )

        routed = await service.route_candidate(first)
        await service.submit_candidate(second)
        promoted = await service.promote_candidate(routed.candidate.fact_id)

        assert promoted.promoted_fact is not None
        assert promoted.status == CandidateFactStatus.PROMOTED
        relation_id = promoted.promoted_fact.relation_id
        assert promoted.promoted_fact.evidence_refs == ["ev-a", "ev-b"]

        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_a))
        reloaded = await restarted.get_candidate(first.fact_id)
        assert reloaded is not None
        assert reloaded.status == CandidateFactStatus.PROMOTED
        assert reloaded.promoted_relation_id == relation_id
        assert reloaded.evidence_refs == ["ev-a"]
        reloaded_relation = await restarted.get_canonical_fact(relation_id)
        assert reloaded_relation is not None
        assert reloaded_relation.evidence_refs == ["ev-a", "ev-b"]
        assert reloaded_relation.candidate_fact_ids == [first.fact_id, second.fact_id]
        audits = await restarted.audit_events_for_candidate(
            tenant_id=tenant_a, fact_id=first.fact_id
        )
        assert [event.action for event in audits] == [
            "candidate_fact.auto_approved_high_confidence",
            "candidate_fact.promoted",
        ]

        retry = await GraphFactPromotionService(store=restarted).promote_candidate(first.fact_id)
        assert retry.promoted_fact is not None
        assert retry.promoted_fact.relation_id == relation_id
        async with TenantScopedPool(raw_pool, tenant_a).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant_a,
            )
            relation_event_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = 'graph.fact_event.appended'
                  AND resource_id = $2
                """,
                tenant_a,
                relation_id,
            )
            evidence_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
                """,
                tenant_a,
                ["ev-a", "ev-b"],
            )
        assert relation_count == 1
        assert relation_event_count >= 1
        assert evidence_count == 2

        isolated = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant_b))
        assert await isolated.get_candidate(first.fact_id) is None
    finally:
        try:
            await _cleanup_test_fixtures(raw_pool, tenant_a)
            await _cleanup_test_fixtures(raw_pool, tenant_b)
        finally:
            await raw_pool.close()


@pytest.mark.asyncio
async def test_postgres_fact_promotion_preserves_occurrence_through_reload_and_canonical() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant = f"graph-promotion-occurrence-{uuid4().hex}"
    try:
        document_a, chunk_a, occurrence_a, source_a = await _seed_occurrence_source(
            raw_pool, tenant, "a"
        )
        document_b, chunk_b, _occurrence_b, _source_b = await _seed_occurrence_source(
            raw_pool, tenant, "b"
        )
        async with TenantScopedPool(raw_pool, tenant).acquire() as conn:
            seeded_occurrence = await conn.fetchrow(
                """
                SELECT o.id::text AS occurrence_id, o.document_id::text AS document_id,
                       o.chunk_id::text AS chunk_id, ds.source_id
                FROM rag_chunk_occurrences o
                JOIN rag_document_sources ds
                  ON ds.tenant_id = o.tenant_id AND ds.document_id = o.document_id
                WHERE o.tenant_id = $1 AND o.id = $2::uuid
                """,
                tenant,
                occurrence_a,
            )
        assert seeded_occurrence is not None
        assert dict(seeded_occurrence) == {
            "occurrence_id": occurrence_a,
            "document_id": document_a,
            "chunk_id": chunk_a,
            "source_id": source_a,
        }

        store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        service = GraphFactPromotionService(store=store)
        first = await service.submit_candidate(
            _candidate(
                tenant,
                chunk_a,
                [
                    _evidence(
                        tenant,
                        "ev-occurrence-a",
                        document_a,
                        chunk_a,
                        quote="Acme supports Atlas with a specific occurrence.",
                        occurrence_id=occurrence_a,
                    )
                ],
                document_id=document_a,
                occurrence_id=occurrence_a,
            )
        )
        await service.submit_candidate(
            _candidate(
                tenant,
                chunk_b,
                [
                    _evidence(
                        tenant,
                        "ev-occurrence-b",
                        document_b,
                        chunk_b,
                        quote="Another source corroborates Acme and Atlas.",
                    )
                ],
                document_id=document_b,
            )
        )

        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        reloaded = await restarted.get_candidate(first.fact_id)
        assert reloaded is not None
        assert reloaded.occurrence_id == occurrence_a
        assert reloaded.document_id == document_a
        assert reloaded.chunk_id == chunk_a
        assert reloaded.evidence_links[0].occurrence_id == occurrence_a
        assert reloaded.evidence_links[0].document_id == document_a
        assert reloaded.evidence_links[0].chunk_id == chunk_a

        promoted = await GraphFactPromotionService(store=restarted).promote_candidate(first.fact_id)

        assert promoted.promoted_fact is not None
        relation = await restarted.get_canonical_fact(promoted.promoted_fact.relation_id)
        assert relation is not None
        assert relation.metadata["document_id"] == document_a
        assert relation.metadata["chunk_id"] == chunk_a
        assert relation.metadata["occurrence_id"] == occurrence_a
        assert relation.evidence_links[0].occurrence_id == occurrence_a
    finally:
        try:
            await _cleanup_test_fixtures(raw_pool, tenant)
        finally:
            await raw_pool.close()


@pytest.mark.asyncio
async def test_postgres_fact_promotion_conflict_keeps_existing_relation_and_audits_candidate() -> (
    None
):
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant = f"graph-promotion-conflict-{uuid4().hex}"
    try:
        store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        service = GraphFactPromotionService(store=store)
        first = await service.submit_candidate(
            _candidate(
                tenant,
                "paris-a",
                [_evidence(tenant, "ev-paris-a", "doc-pa", "paris-a", quote="Acme is in Paris.")],
                predicate="LOCATED_IN",
                object_value="Paris",
            )
        )
        await service.submit_candidate(
            _candidate(
                tenant,
                "paris-b",
                [_evidence(tenant, "ev-paris-b", "doc-pb", "paris-b", quote="Acme HQ is Paris.")],
                predicate="LOCATED_IN",
                object_value="Paris",
            )
        )
        promoted = await service.promote_candidate(first.fact_id)
        assert promoted.promoted_fact is not None

        conflict = await service.submit_candidate(
            _candidate(
                tenant,
                "london-a",
                [
                    _evidence(
                        tenant, "ev-london-a", "doc-la", "london-a", quote="Acme is in London."
                    )
                ],
                predicate="LOCATED_IN",
                object_value="London",
            )
        )
        await service.submit_candidate(
            _candidate(
                tenant,
                "london-b",
                [
                    _evidence(
                        tenant, "ev-london-b", "doc-lb", "london-b", quote="Acme moved to London."
                    )
                ],
                predicate="LOCATED_IN",
                object_value="London",
            )
        )

        result = await service.promote_candidate(conflict.fact_id)

        assert result.promoted_fact is None
        assert result.status == CandidateFactStatus.CONFLICT_DETECTED
        assert result.candidate.metadata["keep_both"] is True
        assert (
            result.candidate.metadata["conflicting_relation_id"]
            == promoted.promoted_fact.relation_id
        )
        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        reloaded = await restarted.get_candidate(conflict.fact_id)
        assert reloaded is not None
        assert reloaded.status == CandidateFactStatus.CONFLICT_DETECTED
        assert reloaded.metadata["keep_both"] is True
        audits = await restarted.audit_events_for_candidate(
            tenant_id=tenant, fact_id=conflict.fact_id
        )
        assert [event.action for event in audits] == ["candidate_fact.conflict_detected"]
        async with TenantScopedPool(raw_pool, tenant).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant,
            )
        assert relation_count == 1
    finally:
        try:
            await _cleanup_test_fixtures(raw_pool, tenant)
        finally:
            await raw_pool.close()


class _ObservedCreateRelationWriter:
    def __init__(self, pool: object | None = None, stats: dict[str, int] | None = None) -> None:
        self.pool = pool
        self.stats = stats if stats is not None else {"active": 0, "max_active": 0, "calls": 0}

    def bind_pool(self, pool: object) -> _ObservedCreateRelationWriter:
        return type(self)(pool, self.stats)

    async def create_relation(self, relation: object) -> object | None:
        from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter

        self.stats["calls"] += 1
        self.stats["active"] += 1
        self.stats["max_active"] = max(self.stats["max_active"], self.stats["active"])
        try:
            await asyncio.sleep(0.1)
            return await PostgresCanonicalGraphWriter(self.pool).create_relation(
                cast(Relation, relation)
            )
        finally:
            self.stats["active"] -= 1


@pytest.mark.asyncio
async def test_postgres_fact_promotion_serializes_concurrent_same_signature_once() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=4)
    tenant = f"graph-promotion-serialized-{uuid4().hex}"
    stats = {"active": 0, "max_active": 0, "calls": 0}
    try:
        store = AsyncPostgresGraphFactStore(
            TenantScopedPool(raw_pool, tenant),
            canonical_writer=_ObservedCreateRelationWriter(stats=stats),
        )
        service = GraphFactPromotionService(store=store)
        first = await service.submit_candidate(
            _candidate(
                tenant,
                "serialized-a",
                [
                    _evidence(
                        tenant,
                        "ev-serialized-a",
                        "doc-sa",
                        "serialized-a",
                        quote="Acme supports Atlas.",
                    )
                ],
            )
        )
        second = await service.submit_candidate(
            _candidate(
                tenant,
                "serialized-b",
                [
                    _evidence(
                        tenant,
                        "ev-serialized-b",
                        "doc-sb",
                        "serialized-b",
                        quote="Atlas cites Acme.",
                    )
                ],
            )
        )

        first_result, second_result = await asyncio.gather(
            service.promote_candidate(first.fact_id),
            service.promote_candidate(second.fact_id),
        )

        assert first_result.promoted_fact is not None
        assert second_result.promoted_fact is not None
        relation_id = first_result.promoted_fact.relation_id
        assert second_result.promoted_fact.relation_id == relation_id
        assert stats["calls"] == 1
        assert stats["max_active"] == 1
        async with TenantScopedPool(raw_pool, tenant).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant,
            )
            relation_event_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = 'graph.fact_event.appended'
                  AND resource_id = $2
                """,
                tenant,
                relation_id,
            )
        assert relation_count == 1
        assert relation_event_count == 1
    finally:
        try:
            await _cleanup_test_fixtures(raw_pool, tenant)
        finally:
            await raw_pool.close()


@pytest.mark.asyncio
async def test_postgres_fact_promotion_lock_does_not_block_independent_tenants() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=4)
    tenant_a = f"graph-promotion-lock-a-{uuid4().hex}"
    tenant_b = f"graph-promotion-lock-b-{uuid4().hex}"
    stats = {"active": 0, "max_active": 0, "calls": 0}
    try:

        async def promote_for_tenant(tenant: str, suffix: str) -> str:
            store = AsyncPostgresGraphFactStore(
                TenantScopedPool(raw_pool, tenant),
                canonical_writer=_ObservedCreateRelationWriter(stats=stats),
            )
            service = GraphFactPromotionService(store=store)
            first = await service.submit_candidate(
                _candidate(
                    tenant,
                    f"independent-{suffix}-a",
                    [
                        _evidence(
                            tenant,
                            f"ev-independent-{suffix}-a",
                            f"doc-{suffix}-a",
                            f"independent-{suffix}-a",
                            quote="Acme supports Atlas.",
                        )
                    ],
                )
            )
            await service.submit_candidate(
                _candidate(
                    tenant,
                    f"independent-{suffix}-b",
                    [
                        _evidence(
                            tenant,
                            f"ev-independent-{suffix}-b",
                            f"doc-{suffix}-b",
                            f"independent-{suffix}-b",
                            quote="Atlas cites Acme.",
                        )
                    ],
                )
            )
            result = await service.promote_candidate(first.fact_id)
            assert result.promoted_fact is not None
            return result.promoted_fact.relation_id

        relation_a, relation_b = await asyncio.gather(
            promote_for_tenant(tenant_a, "a"),
            promote_for_tenant(tenant_b, "b"),
        )

        assert relation_a != relation_b
        assert stats["calls"] == 2
        assert stats["max_active"] == 2
        for tenant, relation_id in ((tenant_a, relation_a), (tenant_b, relation_b)):
            async with TenantScopedPool(raw_pool, tenant).acquire() as conn:
                relation_count = await conn.fetchval(
                    """
                    SELECT count(*) FROM rag_relations
                    WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                    """,
                    tenant,
                )
                relation_event_count = await conn.fetchval(
                    """
                    SELECT count(*) FROM rag_audit_events
                    WHERE tenant_id = $1
                      AND action = 'graph.fact_event.appended'
                      AND resource_id = $2
                    """,
                    tenant,
                    relation_id,
                )
            assert relation_count == 1
            assert relation_event_count == 1
    finally:
        try:
            await _cleanup_test_fixtures(raw_pool, tenant_a)
            await _cleanup_test_fixtures(raw_pool, tenant_b)
        finally:
            await raw_pool.close()


class _FailAfterCreateRelationWriter:
    def __init__(self, pool: object | None = None) -> None:
        self.pool = pool

    def bind_pool(self, pool: object) -> _FailAfterCreateRelationWriter:
        return type(self)(pool)

    async def create_relation(self, relation: object) -> object | None:
        from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter

        await PostgresCanonicalGraphWriter(self.pool).create_relation(cast(Relation, relation))
        raise RuntimeError("late failure after canonical relation write")


@pytest.mark.asyncio
async def test_postgres_fact_promotion_transaction_rolls_back_late_relation_failure() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant = f"graph-promotion-rollback-{uuid4().hex}"
    try:
        base_store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        candidate = _candidate(
            tenant,
            "rollback-source",
            [
                _evidence(
                    tenant,
                    "ev-rollback-a",
                    "doc-ra",
                    "rollback-source-a",
                    quote="Acme supports Atlas.",
                ),
                _evidence(
                    tenant,
                    "ev-rollback-b",
                    "doc-rb",
                    "rollback-source-b",
                    quote="Acme also supports Atlas.",
                ),
            ],
        )
        candidate.status = CandidateFactStatus.APPROVED
        candidate.review_required = False
        await base_store.save_candidate(candidate)

        failing_store = AsyncPostgresGraphFactStore(
            TenantScopedPool(raw_pool, tenant), canonical_writer=_FailAfterCreateRelationWriter()
        )
        with pytest.raises(RuntimeError, match="late failure"):
            async with failing_store.transaction(tenant) as tx_store:
                await GraphFactPromotionService(store=tx_store).promote_candidate(candidate.fact_id)

        restarted = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        reloaded = await restarted.get_candidate(candidate.fact_id)
        assert reloaded is not None
        assert reloaded.status == CandidateFactStatus.APPROVED
        assert reloaded.promoted_relation_id is None
        async with TenantScopedPool(raw_pool, tenant).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant,
            )
            relation_event_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'graph.fact_event.appended'
                """,
                tenant,
            )
        assert relation_count == 0
        assert relation_event_count == 0
    finally:
        try:
            await _cleanup_test_fixtures(raw_pool, tenant)
        finally:
            await raw_pool.close()
