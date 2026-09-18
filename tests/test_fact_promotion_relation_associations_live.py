"""Live regression for canonical relation evidence associations.

Exercise the native PostgreSQL fact store and canonical writer against an
explicitly configured synthetic database, without fake writers or provider calls.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository
from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord, GraphFactPromotionService
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


def _assert_same_expected_database(runtime_dsn: str, provision_dsn: str) -> None:
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "thr_completion")
    runtime_location = _dsn_location(runtime_dsn)
    provision_location = _dsn_location(provision_dsn)
    expected_runtime = (runtime_location[0], runtime_location[1], expected_db)
    if runtime_location != provision_location or runtime_location != expected_runtime:
        pytest.skip(
            "live association proof requires runtime/provision DSNs for the same "
            "isolated synthetic host, port, and database"
        )


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip("set THR_FACT_STORE_LIVE_DSN and THR_FACT_STORE_LIVE_PROVISION_DSN")
    _assert_same_expected_database(runtime_dsn, provision_dsn)
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=4)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=2)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


async def _provision_tenant(pool: asyncpg.Pool, tenant_id: str) -> None:
    await pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, is_active = true
        """,
        tenant_id,
        f"Synthetic {tenant_id}",
    )


async def _cleanup_exact_tenant(
    runtime_pool: asyncpg.Pool, provision_pool: asyncpg.Pool, tenant_id: str
) -> None:
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    for table in (
        "rag_evidence_links",
        "rag_candidate_facts",
        "rag_relations",
        "rag_entities",
        "rag_audit_events",
        "rag_chunk_occurrences",
        "rag_child_chunks",
        "rag_parent_chunks",
        "rag_document_collections",
        "rag_documents",
        "rag_corpus_revisions",
    ):
        await scoped.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await provision_pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)


async def _seed_source(
    runtime_pool: asyncpg.Pool,
    provision_pool: asyncpg.Pool,
    tenant_id: str,
    *,
    suffix: str,
    text: str,
) -> tuple[str, str, str]:
    await _provision_tenant(provision_pool, tenant_id)
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type, collection,
            ingestion_status
        ) VALUES ($1::uuid, $2, $3, $4, $5, 'text/plain', 'assoc-live', 'completed')
        """,
        document_id,
        tenant_id,
        uuid4().hex,
        f"{suffix}.md",
        f"/synthetic/{tenant_id}/{suffix}.md",
    )
    await scoped.execute(
        """
        INSERT INTO rag_document_collections(tenant_id, document_id, collection)
        VALUES ($1, $2::uuid, $3)
        """,
        tenant_id,
        document_id,
        suffix,
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(id, document_id, tenant_id, index_in_document, text, token_count)
        VALUES ($1::uuid, $2::uuid, $3, 0, $4, 8)
        """,
        parent_id,
        document_id,
        tenant_id,
        text,
    )
    await scoped.execute(
        """
        INSERT INTO rag_child_chunks(
            id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, content_hash
        ) VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, $5, 8, 0, $6, $7)
        """,
        chunk_id,
        parent_id,
        document_id,
        tenant_id,
        text,
        len(text),
        uuid4().hex,
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, start_char_offset,
            end_char_offset, metadata
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'assoc-live',
                  0, $7, $8::jsonb)
        """,
        occurrence_id,
        tenant_id,
        f"assoc-live:{occurrence_id}",
        document_id,
        parent_id,
        chunk_id,
        len(text),
        json.dumps({"synthetic": True, "suffix": suffix}, sort_keys=True),
    )
    return document_id, chunk_id, occurrence_id


def _evidence(
    *,
    tenant_id: str,
    evidence_id: str,
    owner_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
    quote: str,
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=owner_id,
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=len(quote)),
        weight=0.9,
        extractor_id="assoc-live-extractor",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
        metadata={"quote": quote, "source_uri": f"fixture://{tenant_id}/{evidence_id}"},
    )


def _candidate(
    *,
    tenant_id: str,
    evidence: EvidenceLink,
) -> CandidateFactRecord:
    return CandidateFactRecord(
        fact_id=str(uuid4()),
        tenant_id=tenant_id,
        document_id=evidence.document_id,
        chunk_id=evidence.chunk_id,
        subject="Acme Corp",
        predicate="RELATED_TO",
        object_value="Project Atlas",
        confidence=0.91,
        evidence_links=[evidence],
        extractor_id="assoc-live-extractor",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        occurrence_id=evidence.occurrence_id,
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
        metadata={"owner_id": f"candidate-owner:{evidence.evidence_id}"},
    )


async def _promote_two_source_relation(
    runtime_pool: asyncpg.Pool,
    provision_pool: asyncpg.Pool,
    tenant_id: str,
) -> dict[str, object]:
    doc_a, chunk_a, occurrence_a = await _seed_source(
        runtime_pool,
        provision_pool,
        tenant_id,
        suffix="doc-a",
        text="Acme supports Atlas from document A.",
    )
    doc_b, chunk_b, occurrence_b = await _seed_source(
        runtime_pool,
        provision_pool,
        tenant_id,
        suffix="doc-b",
        text="Atlas cites Acme from document B.",
    )
    evidence_a = _evidence(
        tenant_id=tenant_id,
        evidence_id="source-evidence-a",
        owner_id="source-owner-a",
        document_id=doc_a,
        chunk_id=chunk_a,
        occurrence_id=occurrence_a,
        quote="Acme supports Atlas from document A.",
    )
    evidence_b = _evidence(
        tenant_id=tenant_id,
        evidence_id="source-evidence-b",
        owner_id="source-owner-b",
        document_id=doc_b,
        chunk_id=chunk_b,
        occurrence_id=occurrence_b,
        quote="Atlas cites Acme from document B.",
    )
    store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
    service = GraphFactPromotionService(store=store)
    first = await service.submit_candidate(_candidate(tenant_id=tenant_id, evidence=evidence_a))
    second = await service.submit_candidate(_candidate(tenant_id=tenant_id, evidence=evidence_b))
    result = await service.promote_candidate(first.fact_id)
    assert result.promoted_fact is not None
    return {
        "relation_id": result.promoted_fact.relation_id,
        "first_fact_id": first.fact_id,
        "second_fact_id": second.fact_id,
        "documents": (doc_a, doc_b),
        "chunks": (chunk_a, chunk_b),
        "occurrences": (occurrence_a, occurrence_b),
        "source_evidence_ids": ("source-evidence-a", "source-evidence-b"),
        "source_owner_ids": ("source-owner-a", "source-owner-b"),
    }


async def _source_rows(pool: asyncpg.Pool, tenant_id: str) -> list[asyncpg.Record]:
    return await TenantScopedPool(pool, tenant_id).fetch(
        """
        SELECT evidence_id, owner_type, owner_public_id, document_id::text AS document_id,
               chunk_id::text AS chunk_id, occurrence_id::text AS occurrence_id, metadata
        FROM rag_evidence_links
        WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
        ORDER BY evidence_id
        """,
        tenant_id,
        ["source-evidence-a", "source-evidence-b"],
    )


async def _association_rows(
    pool: asyncpg.Pool, tenant_id: str, relation_id: str
) -> list[asyncpg.Record]:
    return await TenantScopedPool(pool, tenant_id).fetch(
        """
        SELECT evidence_id, owner_type, owner_public_id, document_id::text AS document_id,
               chunk_id::text AS chunk_id, occurrence_id::text AS occurrence_id, metadata
        FROM rag_evidence_links
        WHERE tenant_id = $1
          AND owner_type = 'relation'
          AND owner_public_id = $2
        ORDER BY evidence_id
        """,
        tenant_id,
        relation_id,
    )


def _json_metadata(row: asyncpg.Record) -> dict[str, object]:
    metadata = row["metadata"]
    if isinstance(metadata, str):
        return dict(json.loads(metadata))
    return dict(metadata or {})


@pytest.mark.asyncio
async def test_live_canonical_relation_associations_preserve_sources_replay_and_tenant_scope() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_a = "assoc_live_a_" + uuid4().hex
        tenant_b = "assoc_live_b_" + uuid4().hex
        await _provision_tenant(provision_pool, tenant_b)
        try:
            promoted = await _promote_two_source_relation(runtime_pool, provision_pool, tenant_a)
            relation_id = str(promoted["relation_id"])

            source_rows = await _source_rows(runtime_pool, tenant_a)
            assert [row["evidence_id"] for row in source_rows] == [
                "source-evidence-a",
                "source-evidence-b",
            ]
            assert [row["owner_public_id"] for row in source_rows] == [
                "source-owner-a",
                "source-owner-b",
            ]
            assert [row["document_id"] for row in source_rows] == list(promoted["documents"])
            assert [row["occurrence_id"] for row in source_rows] == list(promoted["occurrences"])

            association_rows = await _association_rows(runtime_pool, tenant_a, relation_id)
            association_ids = [row["evidence_id"] for row in association_rows]
            assert len(association_ids) == 2
            assert set(association_ids).isdisjoint(promoted["source_evidence_ids"])
            assert {row["owner_public_id"] for row in association_rows} == {relation_id}
            assert {row["document_id"] for row in association_rows} == set(promoted["documents"])
            assert {
                _json_metadata(row)["evidence_link"]["metadata"]["source_evidence_id"]
                for row in association_rows
            } == set(promoted["source_evidence_ids"])

            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_a))
            replay = await GraphFactPromotionService(store=store).promote_candidate(
                str(promoted["first_fact_id"])
            )
            assert replay.promoted_fact is not None
            assert replay.promoted_fact.relation_id == relation_id
            replay_association_rows = await _association_rows(runtime_pool, tenant_a, relation_id)
            assert [row["evidence_id"] for row in replay_association_rows] == association_ids

            graph_evidence = await SQLGraphStoreAdapter(
                TenantScopedPool(runtime_pool, tenant_a)
            ).evidence_for_owner(
                tenant_id=tenant_a,
                owner_type=ArtifactKind.RELATION,
                owner_id=relation_id,
            )
            assert {evidence.evidence_id for evidence in graph_evidence} == set(association_ids)
            assert {evidence.owner_id for evidence in graph_evidence} == {relation_id}
            assert {evidence.document_id for evidence in graph_evidence} == set(
                promoted["documents"]
            )

            tenant_b_store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_b))
            assert await tenant_b_store.get_canonical_fact(relation_id) is None
            tenant_b_graph_evidence = await SQLGraphStoreAdapter(
                TenantScopedPool(runtime_pool, tenant_b)
            ).evidence_for_owner(
                tenant_id=tenant_b,
                owner_type=ArtifactKind.RELATION,
                owner_id=relation_id,
            )
            assert tenant_b_graph_evidence == []
        finally:
            await _cleanup_exact_tenant(runtime_pool, provision_pool, tenant_a)
            await _cleanup_exact_tenant(runtime_pool, provision_pool, tenant_b)


@pytest.mark.asyncio
async def test_live_wiki_includes_relation_linked_by_document_b_evidence_when_primary_is_null() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_a = "assoc_live_wiki_a_" + uuid4().hex
        tenant_b = "assoc_live_wiki_b_" + uuid4().hex
        await _provision_tenant(provision_pool, tenant_b)
        try:
            promoted = await _promote_two_source_relation(runtime_pool, provision_pool, tenant_a)
            relation_id = str(promoted["relation_id"])

            relation_document_id = await TenantScopedPool(runtime_pool, tenant_a).fetchval(
                """
                SELECT document_id::text
                FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_a,
                relation_id,
            )
            assert relation_document_id is None

            snapshot = await AsyncPGWikiExportSnapshotRepository(
                pool=TenantScopedPool(runtime_pool, tenant_a)
            ).load_snapshot(tenant_a, "doc-b")
            assert tuple(item.document_id for item in snapshot.documents) == (
                promoted["documents"][1],
            )
            relation = next(
                (item for item in snapshot.relations if item.relation_id == relation_id),
                None,
            )
            assert relation is not None
            assert "source-evidence-b" not in relation.evidence_ids
            assert set(relation.evidence_ids)
            assert relation.occurrence_ids == (promoted["occurrences"][1],)

            isolated = await AsyncPGWikiExportSnapshotRepository(
                pool=TenantScopedPool(runtime_pool, tenant_b)
            ).load_snapshot(tenant_b, None)
            assert all(item.relation_id != relation_id for item in isolated.relations)
        finally:
            await _cleanup_exact_tenant(runtime_pool, provision_pool, tenant_a)
            await _cleanup_exact_tenant(runtime_pool, provision_pool, tenant_b)


@pytest.mark.asyncio
async def test_live_relation_associations_roll_back_with_native_transaction() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_a = "assoc_live_rollback_a_" + uuid4().hex
        await _provision_tenant(provision_pool, tenant_a)
        try:
            doc_a, chunk_a, occurrence_a = await _seed_source(
                runtime_pool,
                provision_pool,
                tenant_a,
                suffix="rollback-a",
                text="Rollback source A.",
            )
            doc_b, chunk_b, occurrence_b = await _seed_source(
                runtime_pool,
                provision_pool,
                tenant_a,
                suffix="rollback-b",
                text="Rollback source B.",
            )
            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_a))
            with pytest.raises(RuntimeError, match="rollback sentinel"):
                async with store.transaction(tenant_a) as tx_store:
                    service = GraphFactPromotionService(store=tx_store)
                    first = await service.submit_candidate(
                        _candidate(
                            tenant_id=tenant_a,
                            evidence=_evidence(
                                tenant_id=tenant_a,
                                evidence_id="rollback-source-a",
                                owner_id="rollback-owner-a",
                                document_id=doc_a,
                                chunk_id=chunk_a,
                                occurrence_id=occurrence_a,
                                quote="Rollback source A.",
                            ),
                        )
                    )
                    await service.submit_candidate(
                        _candidate(
                            tenant_id=tenant_a,
                            evidence=_evidence(
                                tenant_id=tenant_a,
                                evidence_id="rollback-source-b",
                                owner_id="rollback-owner-b",
                                document_id=doc_b,
                                chunk_id=chunk_b,
                                occurrence_id=occurrence_b,
                                quote="Rollback source B.",
                            ),
                        )
                    )
                    promoted = await service.promote_candidate(first.fact_id)
                    assert promoted.promoted_fact is not None
                    raise RuntimeError("rollback sentinel")

            counts = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT
                  (SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1) AS candidates,
                  (SELECT count(*) FROM rag_relations WHERE tenant_id = $1) AS relations,
                  (SELECT count(*) FROM rag_evidence_links
                   WHERE tenant_id = $1) AS promotion_evidence
                """,
                tenant_a,
            )
            assert dict(counts) == {"candidates": 0, "relations": 0, "promotion_evidence": 0}
        finally:
            await _cleanup_exact_tenant(runtime_pool, provision_pool, tenant_a)
