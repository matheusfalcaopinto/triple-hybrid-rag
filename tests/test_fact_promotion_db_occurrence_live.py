"""Opt-in live PostgreSQL proof for graph fact occurrence persistence.

Set THR_FACT_STORE_LIVE_DSN to an isolated migrated content database and
THR_FACT_STORE_LIVE_PROVISION_DSN to a role that can create/delete synthetic
rag_tenants rows in that same database. The test intentionally prints no DSNs
or credentials.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantContext, TenantScopedPool, TenantScopeError

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


def _assert_same_expected_database(runtime_dsn: str, provision_dsn: str) -> None:
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "thr_completion_graph_queue_upgrade")
    runtime_location = _dsn_location(runtime_dsn)
    provision_location = _dsn_location(provision_dsn)
    expected_runtime = (runtime_location[0], runtime_location[1], expected_db)
    if runtime_location != provision_location or runtime_location != expected_runtime:
        pytest.skip(
            "live fact-store proof requires runtime/provision DSNs for the same expected "
            "isolated synthetic host, port, and database"
        )


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip(
            "THR_FACT_STORE_LIVE_DSN and THR_FACT_STORE_LIVE_PROVISION_DSN must point "
            "at the same isolated migrated database"
        )
    _assert_same_expected_database(runtime_dsn, provision_dsn)
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=4)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=2)
    try:
        runtime_db = await runtime_pool.fetchval("SELECT current_database()")
        provision_db = await provision_pool.fetchval("SELECT current_database()")
        expected_db = os.getenv(
            "THR_FACT_STORE_LIVE_EXPECTED_DB", "thr_completion_graph_queue_upgrade"
        )
        if runtime_db != provision_db or runtime_db != expected_db:
            pytest.skip(
                "live fact-store proof requires runtime/provision DSNs for the expected "
                "isolated synthetic database"
            )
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


async def _delete_tenant(pool: asyncpg.Pool, tenant_id: str) -> None:
    await pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)


async def _cleanup_content(pool: asyncpg.Pool, tenant_id: str) -> None:
    scoped = TenantScopedPool(pool, tenant_id)
    await scoped.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_corpus_revisions WHERE tenant_id = $1", tenant_id)


async def _seed_source(pool: asyncpg.Pool, tenant_id: str) -> tuple[str, str, str]:
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    scoped = TenantScopedPool(pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, file_path, mime_type, collection, ingestion_status)
        VALUES ($1::uuid, $2, $3, $4, $5, 'text/plain', 'id46-live', 'completed')
        """,
        document_id,
        tenant_id,
        uuid4().hex,
        f"{tenant_id}.md",
        f"/synthetic/{tenant_id}.md",
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(id, document_id, tenant_id, index_in_document, text, token_count)
        VALUES ($1::uuid, $2::uuid, $3, 0, $4, 4)
        """,
        parent_id,
        document_id,
        tenant_id,
        f"parent text {tenant_id}",
    )
    await scoped.execute(
        """
        INSERT INTO rag_child_chunks(
            id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, content_hash
        ) VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, $5, 4, 0, 20, $6)
        """,
        chunk_id,
        parent_id,
        document_id,
        tenant_id,
        f"child text {tenant_id}",
        uuid4().hex,
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, start_char_offset, end_char_offset, metadata
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'id46-live', 0, 20, $7::jsonb)
        """,
        occurrence_id,
        tenant_id,
        f"occurrence:{occurrence_id}",
        document_id,
        parent_id,
        chunk_id,
        '{"synthetic": true}',
    )
    return document_id, chunk_id, occurrence_id


async def _insert_existing_candidate_row(
    pool: asyncpg.Pool,
    *,
    tenant_id: str,
    fact_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
) -> None:
    metadata = {
        "graph_fact_promotion": True,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "occurrence_id": occurrence_id,
        "evidence_links": [],
        "owner_id": "external-owner-text-id",
    }
    await TenantScopedPool(pool, tenant_id).execute(
        """
        INSERT INTO rag_candidate_facts(
            fact_id, tenant_id, document_id, chunk_id, occurrence_id, subject, predicate,
            object_value, confidence, extractor_id, model_id, provider, canonical_subject,
            canonical_predicate, canonical_object, status, review_required, metadata,
            created_at, updated_at, owner_id, fact_text, evidence_ids
        ) VALUES (
            $1::uuid, $2, $3::uuid, $4::uuid, $5::uuid, 'Race', 'RELATED_TO',
            'Existing', 0.7, 'id46-live-extractor', 'synthetic-model', 'synthetic-provider',
            'race', 'RELATED_TO', 'existing', 'candidate_pending', false, $6::jsonb,
            timezone('utc', now()), timezone('utc', now()), 'external-owner-text-id',
            'Race RELATED_TO Existing', '{}'
        )
        """,
        fact_id,
        tenant_id,
        document_id,
        chunk_id,
        occurrence_id,
        json.dumps(metadata, sort_keys=True),
    )


def _candidate(
    *,
    tenant_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str | None,
    fact_id: str | None = None,
    evidence_id: str = "external-evidence-text-id",
) -> CandidateFactRecord:
    evidence = EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id="external-owner-text-id",
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=1, char_end=12),
        weight=0.85,
        extractor_id="id46-live-extractor",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label="[synthetic]",
    )
    return CandidateFactRecord(
        fact_id=fact_id or str(uuid4()),
        tenant_id=tenant_id,
        document_id=document_id,
        chunk_id=chunk_id,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.91,
        evidence_links=[evidence],
        extractor_id="id46-live-extractor",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        occurrence_id=occurrence_id,
        created_at=datetime(2026, 9, 11, 12, 0, tzinfo=UTC),
        metadata={"owner_id": "external-owner-text-id"},
    )


@pytest.mark.asyncio
async def test_live_evidence_update_keeps_sql_columns_and_payload_consistent() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "id46_evidence_update_" + uuid4().hex
        await _provision_tenant(provision_pool, tenant_id)
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(runtime_pool, tenant_id)
            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
            candidate = _candidate(
                tenant_id=tenant_id,
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            await store.put_candidate(candidate)
            updated = replace(
                candidate.evidence_links[0],
                span_offsets=SpanOffsets(page_start=2, page_end=3, char_start=4, char_end=11),
                weight=0.6,
                extractor_id="corrected-extractor",
                model_id="corrected-model",
                provider="corrected-provider",
                provider_version="v2",
                citation_label="[corrected]",
                metadata={"evidence_text": "corrected source quote"},
            )
            candidate.evidence_links = [updated]
            stored = await store.save_candidate(candidate)
            async with TenantScopedPool(runtime_pool, tenant_id).acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM rag_evidence_links WHERE tenant_id=$1 AND evidence_id=$2",
                    tenant_id,
                    updated.evidence_id,
                )
            assert row is not None
            assert stored.evidence_links == [updated]
            assert (row["span_start"], row["char_start"], row["span_end"], row["char_end"]) == (
                4,
                4,
                11,
                11,
            )
            assert (row["page_start"], row["page_end"]) == (2, 3)
            assert row["evidence_text"] == updated.metadata["evidence_text"]
            for field in (
                "extractor_id",
                "model_id",
                "provider",
                "provider_version",
                "citation_label",
            ):
                assert row[field] == getattr(updated, field)
            assert float(row["weight"]) == pytest.approx(updated.weight)
            payload = json.loads(row["metadata"])["evidence_link"]
            assert payload == updated.to_dict()
        finally:
            await _cleanup_content(runtime_pool, tenant_id)
            await _delete_tenant(provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_live_postgres_candidate_occurrence_persists_and_validates() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_a = "id46_live_a_" + uuid4().hex
        tenant_b = "id46_live_b_" + uuid4().hex
        tenants = (tenant_a, tenant_b)
        try:
            for tenant_id in tenants:
                await _provision_tenant(provision_pool, tenant_id)
                await _cleanup_content(runtime_pool, tenant_id)
            doc_a, chunk_a, occ_a = await _seed_source(runtime_pool, tenant_a)
            doc_b, chunk_b, occ_b = await _seed_source(runtime_pool, tenant_b)

            bound_a_store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_a))
            with pytest.raises(TenantScopeError):
                async with bound_a_store.transaction(tenant_b):
                    pass
            with TenantContext(tenant_a).use():
                unbound_store = AsyncPostgresGraphFactStore(runtime_pool)
                with pytest.raises(TenantScopeError):
                    async with unbound_store.transaction(tenant_b):
                        pass

            raw_single_pool = await asyncpg.create_pool(
                os.environ["THR_FACT_STORE_LIVE_DSN"], min_size=1, max_size=1
            )
            try:
                raw_store = AsyncPostgresGraphFactStore(raw_single_pool)
                raw_inserted = await asyncio.wait_for(
                    raw_store.put_candidate(
                        _candidate(
                            tenant_id=tenant_a,
                            document_id=doc_a,
                            chunk_id=chunk_a,
                            occurrence_id=occ_a,
                            evidence_id="external-evidence-raw-put-text-id",
                        )
                    ),
                    timeout=3.0,
                )
                assert raw_inserted.occurrence_id == occ_a
                raw_saved = await asyncio.wait_for(
                    raw_store.save_candidate(
                        _candidate(
                            tenant_id=tenant_a,
                            document_id=doc_a,
                            chunk_id=chunk_a,
                            occurrence_id=None,
                            fact_id=raw_inserted.fact_id,
                            evidence_id="external-evidence-raw-save-text-id",
                        )
                    ),
                    timeout=3.0,
                )
                assert raw_saved.occurrence_id == occ_a
                assert raw_saved.metadata["occurrence_id"] == occ_a
                with pytest.raises(PermissionError, match="tenant context"):
                    await raw_store.get_candidate(raw_inserted.fact_id)
            finally:
                await raw_single_pool.close()

            store_a = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_a))
            inserted = await store_a.put_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=occ_a,
                )
            )
            assert inserted.occurrence_id == occ_a
            assert inserted.evidence_refs == ["external-evidence-text-id"]

            readback_pool = await asyncpg.create_pool(
                os.environ["THR_FACT_STORE_LIVE_DSN"], min_size=1, max_size=2
            )
            try:
                reopened_store = AsyncPostgresGraphFactStore(
                    TenantScopedPool(readback_pool, tenant_a)
                )
                reopened = await reopened_store.get_candidate(inserted.fact_id)
            finally:
                await readback_pool.close()
            assert reopened is not None
            assert reopened.occurrence_id == occ_a
            assert reopened.metadata["occurrence_id"] == occ_a
            assert reopened.evidence_links[0].occurrence_id == occ_a

            stored_row = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT occurrence_id::text AS occurrence_id, evidence_ids, metadata
                FROM rag_candidate_facts
                WHERE tenant_id = $1 AND fact_id = $2::uuid
                """,
                tenant_a,
                inserted.fact_id,
            )
            assert stored_row is not None
            assert stored_row["occurrence_id"] == occ_a
            assert list(stored_row["evidence_ids"]) == ["external-evidence-text-id"]
            stored_metadata = stored_row["metadata"]
            if isinstance(stored_metadata, str):
                stored_metadata = json.loads(stored_metadata)
            assert stored_metadata["public_fact_id"] == inserted.fact_id

            evidence_row = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT evidence_id, owner_public_id, occurrence_id::text AS occurrence_id
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_a,
                "external-evidence-text-id",
            )
            assert evidence_row is not None
            assert evidence_row["evidence_id"] == "external-evidence-text-id"
            assert evidence_row["owner_public_id"] == "external-owner-text-id"
            assert evidence_row["occurrence_id"] == occ_a

            updated_existing_evidence = await store_a.put_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=None,
                    fact_id=inserted.fact_id,
                    evidence_id="external-evidence-text-id",
                )
            )
            assert updated_existing_evidence.evidence_links[0].occurrence_id == occ_a
            preserved_evidence_row = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT occurrence_id::text AS occurrence_id, metadata
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_a,
                "external-evidence-text-id",
            )
            assert preserved_evidence_row["occurrence_id"] == occ_a
            preserved_evidence_metadata = preserved_evidence_row["metadata"]
            if isinstance(preserved_evidence_metadata, str):
                preserved_evidence_metadata = json.loads(preserved_evidence_metadata)
            assert preserved_evidence_metadata["evidence_link"]["occurrence_id"] == occ_a

            evidence_only_fact = await store_a.put_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=None,
                    evidence_id="external-evidence-text-id",
                )
            )
            assert evidence_only_fact.occurrence_id is None
            evidence_only_row = await TenantScopedPool(runtime_pool, tenant_a).fetchval(
                """
                SELECT occurrence_id::text
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_a,
                "external-evidence-text-id",
            )
            assert evidence_only_row == occ_a
            with pytest.raises(ValueError, match="document_id"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_b,
                        chunk_id=chunk_a,
                        occurrence_id=None,
                        evidence_id="external-evidence-text-id",
                    )
                )
            new_legacy_link = await store_a.put_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=None,
                    evidence_id="external-evidence-new-legacy-text-id",
                )
            )
            assert new_legacy_link.occurrence_id is None
            assert (
                await TenantScopedPool(runtime_pool, tenant_a).fetchval(
                    """
                    SELECT occurrence_id::text
                    FROM rag_evidence_links
                    WHERE tenant_id = $1 AND evidence_id = $2
                    """,
                    tenant_a,
                    "external-evidence-new-legacy-text-id",
                )
                is None
            )
            with pytest.raises(ValueError, match="document_id"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_b,
                        chunk_id=chunk_a,
                        occurrence_id=None,
                        fact_id=inserted.fact_id,
                        evidence_id="external-evidence-text-id",
                    )
                )
            still_preserved_evidence = await TenantScopedPool(runtime_pool, tenant_a).fetchval(
                """
                SELECT occurrence_id::text
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = $2
                """,
                tenant_a,
                "external-evidence-text-id",
            )
            assert still_preserved_evidence == occ_a

            omitted = await store_a.put_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=None,
                    fact_id=inserted.fact_id,
                    evidence_id="external-evidence-second-text-id",
                )
            )
            assert omitted.occurrence_id == occ_a
            preserved = await TenantScopedPool(runtime_pool, tenant_a).fetchval(
                """
                SELECT occurrence_id::text
                FROM rag_candidate_facts
                WHERE tenant_id = $1 AND fact_id = $2::uuid
                """,
                tenant_a,
                inserted.fact_id,
            )
            assert preserved == occ_a

            saved_without_occurrence = await store_a.save_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=None,
                    fact_id=inserted.fact_id,
                    evidence_id="external-evidence-save-text-id",
                )
            )
            assert saved_without_occurrence.occurrence_id == occ_a
            assert saved_without_occurrence.metadata["occurrence_id"] == occ_a
            saved_row = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT document_id::text AS document_id, chunk_id::text AS chunk_id,
                       occurrence_id::text AS occurrence_id
                FROM rag_candidate_facts
                WHERE tenant_id = $1 AND fact_id = $2::uuid
                """,
                tenant_a,
                inserted.fact_id,
            )
            assert dict(saved_row) == {
                "document_id": doc_a,
                "chunk_id": chunk_a,
                "occurrence_id": occ_a,
            }
            with pytest.raises(ValueError, match="document_id"):
                await store_a.save_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_b,
                        chunk_id=chunk_a,
                        occurrence_id=None,
                        fact_id=inserted.fact_id,
                    )
                )
            with pytest.raises(ValueError, match="UUID document_id"):
                await store_a.save_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id="external-text-document",
                        chunk_id=chunk_a,
                        occurrence_id=None,
                        fact_id=inserted.fact_id,
                    )
                )
            with pytest.raises(ValueError, match="UUID chunk_id"):
                await store_a.save_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_a,
                        chunk_id="external-text-chunk",
                        occurrence_id=None,
                        fact_id=inserted.fact_id,
                    )
                )
            unchanged_after_failed_save = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT document_id::text AS document_id, chunk_id::text AS chunk_id,
                       occurrence_id::text AS occurrence_id
                FROM rag_candidate_facts
                WHERE tenant_id = $1 AND fact_id = $2::uuid
                """,
                tenant_a,
                inserted.fact_id,
            )
            assert dict(unchanged_after_failed_save) == dict(saved_row)

            race_fact_id = str(uuid4())
            async with TenantScopedPool(runtime_pool, tenant_a).acquire() as lock_conn:
                await lock_conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                    f"graph-fact-candidate:{tenant_a}:{race_fact_id}",
                )
                blocked_save = asyncio.create_task(
                    store_a.save_candidate(
                        _candidate(
                            tenant_id=tenant_a,
                            document_id="external-text-document",
                            chunk_id=chunk_a,
                            occurrence_id=None,
                            fact_id=race_fact_id,
                            evidence_id="external-evidence-race-text-id",
                        )
                    )
                )
                await asyncio.sleep(0.1)
                assert not blocked_save.done()
                await _insert_existing_candidate_row(
                    runtime_pool,
                    tenant_id=tenant_a,
                    fact_id=race_fact_id,
                    document_id=doc_a,
                    chunk_id=chunk_a,
                    occurrence_id=occ_a,
                )
            with pytest.raises(ValueError, match="UUID document_id"):
                await blocked_save
            race_row = await TenantScopedPool(runtime_pool, tenant_a).fetchrow(
                """
                SELECT document_id::text AS document_id, chunk_id::text AS chunk_id,
                       occurrence_id::text AS occurrence_id, metadata
                FROM rag_candidate_facts
                WHERE tenant_id = $1 AND fact_id = $2::uuid
                """,
                tenant_a,
                race_fact_id,
            )
            race_metadata = race_row["metadata"]
            if isinstance(race_metadata, str):
                race_metadata = json.loads(race_metadata)
            assert {
                "document_id": race_row["document_id"],
                "chunk_id": race_row["chunk_id"],
                "occurrence_id": race_row["occurrence_id"],
            } == {
                "document_id": doc_a,
                "chunk_id": chunk_a,
                "occurrence_id": occ_a,
            }
            assert race_metadata["occurrence_id"] == occ_a
            assert (
                await TenantScopedPool(runtime_pool, tenant_a).fetchval(
                    """
                    SELECT count(*)
                    FROM rag_evidence_links
                    WHERE tenant_id = $1 AND evidence_id = 'external-evidence-race-text-id'
                    """,
                    tenant_a,
                )
                == 0
            )

            store_b = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_b))
            assert await store_b.get_candidate(inserted.fact_id) is None
            with pytest.raises(ValueError, match="tenant"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_a,
                        chunk_id=chunk_a,
                        occurrence_id=occ_b,
                    )
                )
            with pytest.raises(ValueError, match="document_id"):
                await store_b.put_candidate(
                    _candidate(
                        tenant_id=tenant_b,
                        document_id=doc_a,
                        chunk_id=chunk_b,
                        occurrence_id=occ_b,
                    )
                )
            with pytest.raises(ValueError, match="chunk_id"):
                await store_b.put_candidate(
                    _candidate(
                        tenant_id=tenant_b,
                        document_id=doc_b,
                        chunk_id=chunk_a,
                        occurrence_id=occ_b,
                    )
                )
            with pytest.raises(ValueError, match="candidate.occurrence_id"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_a,
                        chunk_id=chunk_a,
                        occurrence_id="not-a-uuid",
                    )
                )
            with pytest.raises(ValueError, match="UUID document_id"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id="external-text-document",
                        chunk_id=chunk_a,
                        occurrence_id=occ_a,
                    )
                )
            with pytest.raises(ValueError, match="UUID chunk_id"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_a,
                        chunk_id="external-text-chunk",
                        occurrence_id=occ_a,
                    )
                )
            with pytest.raises(ValueError, match="document_id"):
                await store_a.put_candidate(
                    _candidate(
                        tenant_id=tenant_a,
                        document_id=doc_b,
                        chunk_id=chunk_a,
                        occurrence_id=None,
                        fact_id=inserted.fact_id,
                    )
                )

            legacy_fact_id = str(uuid4())
            legacy_occurrence = str(uuid4())
            await TenantScopedPool(runtime_pool, tenant_a).execute(
                """
                INSERT INTO rag_candidate_facts(
                    fact_id, tenant_id, document_id, chunk_id, subject, predicate, object_value,
                    confidence, extractor_id, model_id, provider, canonical_subject,
                    canonical_predicate, canonical_object, status, review_required, metadata,
                    created_at, updated_at, owner_id, fact_text, evidence_ids
                ) VALUES (
                    $1::uuid, $2, $3::uuid, $4::uuid, 'Legacy', 'RELATED_TO', 'Metadata',
                    0.7, 'legacy', 'legacy-model', 'legacy-provider', 'legacy',
                    'RELATED_TO', 'metadata', 'candidate_pending', false, $5::jsonb,
                    timezone('utc', now()), timezone('utc', now()), 'legacy-owner', 'Legacy RELATED_TO Metadata', '{}'
                )
                """,
                legacy_fact_id,
                tenant_a,
                doc_a,
                chunk_a,
                f'{{"occurrence_id": "{legacy_occurrence}", "evidence_links": []}}',
            )
            legacy = await store_a.get_candidate(legacy_fact_id)
            assert legacy is not None
            assert legacy.occurrence_id == legacy_occurrence
        finally:
            for tenant_id in tenants:
                try:
                    await _cleanup_content(runtime_pool, tenant_id)
                finally:
                    await _delete_tenant(provision_pool, tenant_id)
