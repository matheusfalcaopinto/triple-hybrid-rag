"""Opt-in PostgreSQL relation provenance export regression.

THR_WIKI_LIVE_DSN and THR_WIKI_LIVE_PROVISION_DSN must identify the same isolated
migrated test database. Only unique synthetic tenant fixtures are written.
"""

from __future__ import annotations

import json
import os
from urllib.parse import urlsplit
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker, pytest.mark.asyncio]


def _dsn_values() -> tuple[str, str]:
    runtime = os.getenv("THR_WIKI_LIVE_DSN", "").strip()
    provision = os.getenv("THR_WIKI_LIVE_PROVISION_DSN", "").strip()
    if not runtime or not provision:
        pytest.skip("THR_WIKI_LIVE_DSN and THR_WIKI_LIVE_PROVISION_DSN are required")
    r, p = urlsplit(runtime), urlsplit(provision)
    if (r.hostname, r.port, r.path) != (p.hostname, p.port, p.path):
        pytest.fail("wiki runtime and provisioning roles must target the same database")
    return runtime, provision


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


async def _cleanup(pool: asyncpg.Pool, tenant_id: str) -> None:
    scoped = TenantScopedPool(pool, tenant_id)
    for sql in [
        "DELETE FROM rag_evidence_links WHERE tenant_id = $1",
        "DELETE FROM rag_candidate_facts WHERE tenant_id = $1",
        "DELETE FROM rag_relations WHERE tenant_id = $1",
        "DELETE FROM rag_entity_mentions WHERE tenant_id = $1",
        "DELETE FROM rag_entities WHERE tenant_id = $1",
        "DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1",
        "DELETE FROM rag_child_chunks WHERE tenant_id = $1",
        "DELETE FROM rag_parent_chunks WHERE tenant_id = $1",
        "DELETE FROM rag_document_collections WHERE tenant_id = $1",
        "DELETE FROM rag_document_sources WHERE tenant_id = $1",
        "DELETE FROM rag_documents WHERE tenant_id = $1",
        "DELETE FROM rag_corpus_revisions WHERE tenant_id = $1",
    ]:
        await scoped.execute(sql, tenant_id)


async def _seed_doc(pool: asyncpg.Pool, tenant_id: str, collection: str) -> dict[str, str]:
    ids = {
        "document_id": str(uuid4()),
        "parent_id": str(uuid4()),
        "chunk_id": str(uuid4()),
        "occurrence_id": str(uuid4()),
    }
    scoped = TenantScopedPool(pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, collection, ingestion_status, metadata)
        VALUES ($1::uuid, $2, $3, $4, $5, 'completed', $6::jsonb)
        """,
        ids["document_id"],
        tenant_id,
        uuid4().hex,
        f"{tenant_id}-{collection}.md",
        collection,
        '{"metadata_evidence_ids": ["metadata-only-evidence"], "candidate_fact_ids": ["metadata-only-candidate"], "occurrence_id": "metadata-only-occurrence"}',
    )
    await scoped.execute(
        "INSERT INTO rag_document_collections(tenant_id, document_id, collection) VALUES($1, $2::uuid, $3)",
        tenant_id,
        ids["document_id"],
        collection,
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(id, document_id, tenant_id, index_in_document, text, token_count)
        VALUES ($1::uuid, $2::uuid, $3, 0, $4, 5)
        """,
        ids["parent_id"],
        ids["document_id"],
        tenant_id,
        f"parent {collection}",
    )
    await scoped.execute(
        """
        INSERT INTO rag_child_chunks(id, parent_id, document_id, tenant_id, index_in_parent, text, token_count, content_hash)
        VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, $5, 5, $6)
        """,
        ids["chunk_id"],
        ids["parent_id"],
        ids["document_id"],
        tenant_id,
        f"child {collection}",
        uuid4().hex,
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, start_char_offset, end_char_offset
        ) VALUES($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'id46-wiki', 0, 20)
        """,
        ids["occurrence_id"],
        tenant_id,
        f"occ:{ids['occurrence_id']}",
        ids["document_id"],
        ids["parent_id"],
        ids["chunk_id"],
    )
    return ids


async def _seed_relation_case(
    pool: asyncpg.Pool,
    tenant_id: str,
    doc: dict[str, str],
    other_doc: dict[str, str],
) -> dict[str, str]:
    scoped = TenantScopedPool(pool, tenant_id)
    subject_id = str(uuid4())
    object_id = str(uuid4())
    relation_id = str(uuid4())
    fact_id = str(uuid4())
    relation_evidence_id = "rel-evidence-" + uuid4().hex
    candidate_evidence_id = "candidate-evidence-" + uuid4().hex
    legacy_evidence_id = "legacy-null-owner-" + uuid4().hex
    cross_doc_evidence_id = "cross-doc-evidence-" + uuid4().hex
    metadata_only_evidence_id = "metadata-only-evidence-" + uuid4().hex
    await scoped.execute(
        """
        INSERT INTO rag_entities(id, tenant_id, document_id, entity_type, name, canonical_name, metadata)
        VALUES ($1::uuid, $2, $3::uuid, 'concept', 'Acme', 'acme', '{}'::jsonb),
               ($4::uuid, $2, $3::uuid, 'concept', 'Atlas', 'atlas', '{}'::jsonb)
        """,
        subject_id,
        tenant_id,
        doc["document_id"],
        object_id,
    )
    await scoped.execute(
        """
        INSERT INTO rag_relations(
            id, tenant_id, document_id, relation_type, subject_entity_id, object_entity_id,
            confidence, source_parent_id, metadata
        ) VALUES ($1::uuid, $2, $3::uuid, 'RELATED_TO', $4::uuid, $5::uuid, 0.9, $6::uuid, $7::jsonb)
        """,
        relation_id,
        tenant_id,
        doc["document_id"],
        subject_id,
        object_id,
        doc["parent_id"],
        json.dumps(
            {
                "chunk_id": doc["chunk_id"],
                "evidence_ids": [metadata_only_evidence_id],
                "candidate_fact_ids": ["metadata-only-candidate"],
                "occurrence_id": "metadata-only-occurrence",
            }
        ),
    )
    await scoped.execute(
        """
        INSERT INTO rag_evidence_links(
            id, tenant_id, document_id, chunk_id, span_start, span_end, evidence_text,
            owner_type, owner_id, extractor_id, confidence, checksum, evidence_id,
            owner_public_id, occurrence_id, metadata, created_at
        ) VALUES
            ($1::uuid, $2, $3::uuid, $4::uuid, 0, 10, 'relation evidence', 'relation', $5::uuid, 'id46', 0.9, $6, $7, $8, $9::uuid, '{}'::jsonb, now()),
            ($10::uuid, $2, $3::uuid, $4::uuid, 0, 10, 'candidate evidence', 'relation', $11::uuid, 'id46', 0.8, $12, $13, $14, $9::uuid, '{}'::jsonb, now()),
            ($15::uuid, $2, $3::uuid, $4::uuid, 0, 10, 'legacy evidence', 'relation', NULL, 'id46', 0.7, $16, $17, NULL, $9::uuid, '{}'::jsonb, now()),
            ($18::uuid, $2, $19::uuid, $20::uuid, 0, 10, 'cross doc evidence', 'relation', $11::uuid, 'id46', 0.6, $21, $22, $14, $23::uuid, '{}'::jsonb, now()),
            ($24::uuid, $2, $3::uuid, $4::uuid, 0, 10, 'metadata only evidence', 'relation', $25::uuid, 'id46', 0.5, $26, $27, $28, $9::uuid, '{}'::jsonb, now())
        """,
        str(uuid4()),
        tenant_id,
        doc["document_id"],
        doc["chunk_id"],
        relation_id,
        str(uuid4()),
        relation_evidence_id,
        relation_id,
        doc["occurrence_id"],
        str(uuid4()),
        fact_id,
        str(uuid4()),
        candidate_evidence_id,
        fact_id,
        str(uuid4()),
        str(uuid4()),
        legacy_evidence_id,
        str(uuid4()),
        other_doc["document_id"],
        other_doc["chunk_id"],
        str(uuid4()),
        cross_doc_evidence_id,
        other_doc["occurrence_id"],
        str(uuid4()),
        str(uuid4()),
        str(uuid4()),
        metadata_only_evidence_id,
        "unbacked-owner",
    )
    await scoped.execute(
        """
        INSERT INTO rag_candidate_facts(
            fact_id, tenant_id, document_id, chunk_id, occurrence_id, subject, predicate, object_value,
            confidence, extractor_id, model_id, provider, canonical_subject, canonical_predicate,
            canonical_object, status, promoted_relation_id, review_required, metadata, created_at,
            updated_at, owner_id, fact_text, evidence_ids
        ) VALUES ($1::uuid, $2, $3::uuid, $4::uuid, $5::uuid, 'Acme', 'RELATED_TO', 'Atlas',
            0.95, 'id46', 'model', 'provider', 'acme', 'RELATED_TO', 'atlas', 'promoted',
            $6::uuid, false, $7::jsonb, now(), now(), 'owner', 'Acme RELATED_TO Atlas', $8::text[])
        """,
        fact_id,
        tenant_id,
        doc["document_id"],
        doc["chunk_id"],
        doc["occurrence_id"],
        relation_id,
        json.dumps({"evidence_ids": ["metadata-unbacked"], "occurrence_id": "metadata-unbacked"}),
        [candidate_evidence_id, legacy_evidence_id, cross_doc_evidence_id],
    )
    return {
        "relation_id": relation_id,
        "fact_id": fact_id,
        "relation_evidence_id": relation_evidence_id,
        "candidate_evidence_id": candidate_evidence_id,
        "legacy_evidence_id": legacy_evidence_id,
        "cross_doc_evidence_id": cross_doc_evidence_id,
        "metadata_only_evidence_id": metadata_only_evidence_id,
        "occurrence_id": doc["occurrence_id"],
    }


async def test_wiki_relation_provenance_resolves_only_persisted_scoped_links() -> None:
    runtime_dsn, provision_dsn = _dsn_values()
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=4)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=2)
    tenant_a = "id46_wiki_a_" + uuid4().hex
    tenant_b = "id46_wiki_b_" + uuid4().hex
    collection = "id46-wiki-live"
    try:
        db = await runtime_pool.fetchval("SELECT current_database()")
        assert db == await provision_pool.fetchval("SELECT current_database()")
        for tenant in (tenant_a, tenant_b):
            await _provision_tenant(provision_pool, tenant)
            await _cleanup(runtime_pool, tenant)
        doc_a = await _seed_doc(runtime_pool, tenant_a, collection)
        other_a = await _seed_doc(runtime_pool, tenant_a, "id46-wiki-other")
        doc_b = await _seed_doc(runtime_pool, tenant_b, collection)
        other_b = await _seed_doc(runtime_pool, tenant_b, "id46-wiki-other")
        expected_a = await _seed_relation_case(runtime_pool, tenant_a, doc_a, other_a)
        expected_b = await _seed_relation_case(runtime_pool, tenant_b, doc_b, other_b)
        wrong_owner_type_id = "wrong-owner-type-" + uuid4().hex
        scoped_a = TenantScopedPool(runtime_pool, tenant_a)
        await scoped_a.execute(
            """
            INSERT INTO rag_evidence_links(
                id, tenant_id, document_id, chunk_id, span_start, span_end, evidence_text,
                owner_type, owner_id, extractor_id, confidence, checksum, evidence_id,
                owner_public_id, occurrence_id, metadata, created_at
            ) SELECT $3::uuid, tenant_id, document_id, chunk_id, span_start, span_end,
                     evidence_text, 'document', owner_id, extractor_id, confidence,
                     $4, $4, owner_public_id, occurrence_id, metadata, created_at
              FROM rag_evidence_links WHERE tenant_id = $1 AND evidence_id = $2
            """,
            tenant_a,
            expected_a["candidate_evidence_id"],
            str(uuid4()),
            wrong_owner_type_id,
        )
        await scoped_a.execute(
            """
            UPDATE rag_candidate_facts SET evidence_ids = array_append(evidence_ids, $3)
            WHERE tenant_id = $1 AND fact_id = $2::uuid
            """,
            tenant_a,
            expected_a["fact_id"],
            wrong_owner_type_id,
        )
        repo = AsyncPGWikiExportSnapshotRepository(
            RAGConfig(_env_file=None, database_url=runtime_dsn),  # type: ignore[call-arg]
            pool=runtime_pool,
        )
        snapshot_a = await repo.load_snapshot(tenant_a, collection)
        snapshot_b = await repo.load_snapshot(tenant_b, collection)
        relation_a = next(
            rel for rel in snapshot_a.relations if rel.relation_id == expected_a["relation_id"]
        )
        relation_b = next(
            rel for rel in snapshot_b.relations if rel.relation_id == expected_b["relation_id"]
        )
        assert set(relation_a.evidence_ids) == {
            expected_a["relation_evidence_id"],
            expected_a["candidate_evidence_id"],
            expected_a["legacy_evidence_id"],
        }
        assert expected_a["cross_doc_evidence_id"] not in relation_a.evidence_ids
        assert wrong_owner_type_id not in relation_a.evidence_ids
        assert expected_a["metadata_only_evidence_id"] not in relation_a.evidence_ids
        assert "metadata-only-evidence" not in relation_a.evidence_ids
        assert relation_a.candidate_fact_ids == (expected_a["fact_id"],)
        assert "metadata-only-candidate" not in relation_a.candidate_fact_ids
        assert relation_a.occurrence_ids == (expected_a["occurrence_id"],)
        assert expected_b["relation_evidence_id"] not in relation_a.evidence_ids
        assert expected_a["relation_evidence_id"] not in relation_b.evidence_ids
    finally:
        for tenant in (tenant_a, tenant_b):
            try:
                await _cleanup(runtime_pool, tenant)
            finally:
                await _delete_tenant(provision_pool, tenant)
        await runtime_pool.close()
        await provision_pool.close()
