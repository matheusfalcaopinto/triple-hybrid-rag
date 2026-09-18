"""Live PostgreSQL regressions for relation evidence orphan writes.

These tests use the isolated PostgreSQL fixture through real asyncpg operations.
They accept either an explicit writer error or the existing None contract for
missing/conflicting relation IDs, but no relation-scoped side effect may commit
when no same-tenant relation is written.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import asyncpg
import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import Relation, RelationType

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip("orphan evidence proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "").strip()
    if not expected_db or _dsn_location(runtime_dsn)[0] not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("Live graph tests require an explicit isolated loopback database")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.fail("orphan evidence proof requires the expected isolated database")
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=6)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=1)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


async def _ensure_tenant(provision_pool: asyncpg.Pool, tenant_id: str) -> None:
    await provision_pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, is_active = true
        """,
        tenant_id,
        f"Synthetic {tenant_id}",
    )


async def _seed_source(
    runtime_pool: asyncpg.Pool,
    provision_pool: asyncpg.Pool,
    tenant_id: str,
    *,
    suffix: str,
) -> tuple[str, str, str]:
    await _ensure_tenant(provision_pool, tenant_id)
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    text = f"Acme supports Atlas from {suffix}."
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, collection, metadata)
        VALUES($1::uuid, $2, $3, $4, 'orphan-regression', $5::jsonb)
        """,
        document_id,
        tenant_id,
        f"hash-{document_id}",
        f"{suffix}.md",
        json.dumps({"synthetic": True, "suffix": suffix}, sort_keys=True),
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
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'orphan-regression',
                  0, $7, $8::jsonb)
        """,
        occurrence_id,
        tenant_id,
        f"orphan-regression:{occurrence_id}",
        document_id,
        parent_id,
        chunk_id,
        len(text),
        json.dumps({"synthetic": True, "suffix": suffix}, sort_keys=True),
    )
    return document_id, chunk_id, occurrence_id


async def _seed_relation_with_id(
    provision_pool: asyncpg.Pool, tenant_id: str, relation_id: UUID
) -> tuple[UUID, UUID]:
    await _ensure_tenant(provision_pool, tenant_id)
    subject_id = uuid4()
    object_id = uuid4()
    for entity_id, name in ((subject_id, "Acme"), (object_id, "Atlas")):
        await provision_pool.execute(
            """
            INSERT INTO rag_entities(id, tenant_id, entity_type, name, canonical_name, metadata)
            VALUES ($1::uuid, $2, 'CONCEPT', $3, $4, '{}'::jsonb)
            """,
            str(entity_id),
            tenant_id,
            name,
            name.lower(),
        )
    await provision_pool.execute(
        """
        INSERT INTO rag_relations(
            id, tenant_id, relation_type, subject_entity_id, object_entity_id,
            confidence, metadata
        ) VALUES ($1::uuid, $2, 'RELATED_TO', $3::uuid, $4::uuid, 0.8, $5::jsonb)
        """,
        str(relation_id),
        tenant_id,
        str(subject_id),
        str(object_id),
        json.dumps(
            {
                "subject": "Acme",
                "predicate": "RELATED_TO",
                "object_value": "Atlas",
                "canonical_subject": "acme",
                "canonical_predicate": "RELATED_TO",
                "canonical_object": "atlas",
            },
            sort_keys=True,
        ),
    )
    return subject_id, object_id


async def _cleanup(provision_pool: asyncpg.Pool, *tenant_ids: str) -> None:
    for tenant_id in tenant_ids:
        for table in (
            "rag_candidate_facts",
            "rag_evidence_links",
            "rag_relations",
            "rag_entities",
            "rag_chunk_occurrences",
            "rag_child_chunks",
            "rag_parent_chunks",
            "rag_documents",
        ):
            await provision_pool.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
        await provision_pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)


async def _relation_side_effect_counts(
    runtime_pool: asyncpg.Pool, tenant_id: str
) -> dict[str, int]:
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    return {
        "evidence": int(
            await scoped.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
            or 0
        ),
        "entities": int(
            await scoped.fetchval(
                "SELECT count(*) FROM rag_entities WHERE tenant_id = $1", tenant_id
            )
            or 0
        ),
        "relations": int(
            await scoped.fetchval(
                "SELECT count(*) FROM rag_relations WHERE tenant_id = $1", tenant_id
            )
            or 0
        ),
    }


def _evidence(
    *,
    tenant_id: str,
    evidence_id: str,
    owner_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=owner_id,
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=4),
        weight=0.9,
        extractor_id="orphan-regression-extractor",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
        metadata={"quote": evidence_id},
    )


def _relation(
    *, tenant_id: str, relation_id: UUID, subject_id: UUID, object_id: UUID, evidence: EvidenceLink
) -> Relation:
    return Relation(
        id=relation_id,
        tenant_id=tenant_id,
        relation_type=RelationType.RELATED_TO,
        subject_entity_id=subject_id,
        object_entity_id=object_id,
        confidence=0.88,
        metadata={
            "subject": "Acme",
            "predicate": "RELATED_TO",
            "object_value": "Atlas",
            "canonical_subject": "acme",
            "canonical_predicate": "RELATED_TO",
            "canonical_object": "atlas",
            "evidence_links": [evidence.to_dict()],
        },
    )


class _DeleteRelationAfterEvidenceConn:
    def __init__(
        self,
        conn: Any,
        *,
        provision_pool: asyncpg.Pool,
        tenant_id: str,
        relation_id: UUID,
    ) -> None:
        self._conn = conn
        self._provision_pool = provision_pool
        self._tenant_id = tenant_id
        self._relation_id = relation_id
        self.deleted = False

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return self._conn.transaction(*args, **kwargs)

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        result = await self._conn.execute(query, *args, **kwargs)
        if not self.deleted and "INSERT INTO rag_evidence_links" in query:
            self.deleted = True
            await self._provision_pool.execute(
                "DELETE FROM rag_relations WHERE tenant_id = $1 AND id = $2::uuid",
                self._tenant_id,
                str(self._relation_id),
            )
        return result

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetchrow(query, *args, **kwargs)

    async def fetchval(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetchval(query, *args, **kwargs)

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetch(query, *args, **kwargs)


class _DeleteRelationAfterEvidencePool:
    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        provision_pool: asyncpg.Pool,
        tenant_id: str,
        relation_id: UUID,
    ) -> None:
        self._pool = pool
        self._provision_pool = provision_pool
        self._tenant_id = tenant_id
        self._relation_id = relation_id

    @asynccontextmanager
    async def acquire(self, **kwargs: Any) -> AsyncIterator[_DeleteRelationAfterEvidenceConn]:
        async with self._pool.acquire(**kwargs) as conn:
            yield _DeleteRelationAfterEvidenceConn(
                conn,
                provision_pool=self._provision_pool,
                tenant_id=self._tenant_id,
                relation_id=self._relation_id,
            )


async def _accepts_none_or_error(awaitable: Any) -> object | None:
    try:
        result: object = await awaitable
        return result
    except Exception:
        return None


@pytest.mark.asyncio
async def test_update_missing_relation_does_not_commit_relation_evidence_orphans() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "orphan_update_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="missing-update"
            )
            missing_relation_id = uuid4()
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="missing-update-evidence",
                owner_id=str(missing_relation_id),
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            before = await _relation_side_effect_counts(runtime_pool, tenant_id)
            writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))

            await _accepts_none_or_error(
                writer.update_relation(
                    missing_relation_id,
                    tenant_id,
                    {"metadata": {"evidence_links": [evidence.to_dict()]}},
                )
            )

            after = await _relation_side_effect_counts(runtime_pool, tenant_id)
            assert after == before
        finally:
            await _cleanup(provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_create_cross_tenant_relation_id_collision_does_not_commit_orphan_side_effects() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_a = "orphan_create_a_" + uuid4().hex
        tenant_b = "orphan_create_b_" + uuid4().hex
        try:
            shared_relation_id = uuid4()
            await _seed_relation_with_id(provision_pool, tenant_b, shared_relation_id)
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_a, suffix="create-collision"
            )
            subject_id = uuid4()
            object_id = uuid4()
            evidence = _evidence(
                tenant_id=tenant_a,
                evidence_id="cross-tenant-collision-evidence",
                owner_id=str(shared_relation_id),
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            relation = _relation(
                tenant_id=tenant_a,
                relation_id=shared_relation_id,
                subject_id=subject_id,
                object_id=object_id,
                evidence=evidence,
            )
            before = await _relation_side_effect_counts(runtime_pool, tenant_a)
            writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_a))

            await _accepts_none_or_error(writer.create_relation(relation))

            after = await _relation_side_effect_counts(runtime_pool, tenant_a)
            assert after == before
        finally:
            await _cleanup(provision_pool, tenant_a, tenant_b)


@pytest.mark.asyncio
async def test_update_relation_deleted_after_evidence_materialization_rolls_back_orphan_evidence() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "orphan_delete_race_" + uuid4().hex
        try:
            relation_id = uuid4()
            await _seed_relation_with_id(provision_pool, tenant_id, relation_id)
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="delete-race"
            )
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="delete-race-evidence",
                owner_id=str(relation_id),
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            before = await _relation_side_effect_counts(runtime_pool, tenant_id)
            assert before == {"evidence": 0, "entities": 2, "relations": 1}
            deleting_pool = _DeleteRelationAfterEvidencePool(
                runtime_pool,
                provision_pool=provision_pool,
                tenant_id=tenant_id,
                relation_id=relation_id,
            )
            writer = PostgresCanonicalGraphWriter(TenantScopedPool(deleting_pool, tenant_id))

            await _accepts_none_or_error(
                writer.update_relation(
                    relation_id,
                    tenant_id,
                    {"metadata": {"evidence_links": [evidence.to_dict()]}},
                )
            )

            after = await _relation_side_effect_counts(runtime_pool, tenant_id)
            assert after == {"evidence": 0, "entities": 2, "relations": 0}
        finally:
            await _cleanup(provision_pool, tenant_id)
