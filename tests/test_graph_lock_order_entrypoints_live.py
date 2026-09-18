"""Live entrypoint lock-order contracts for graph factstore and SQL writer.

These tests use real asyncpg operations against the isolated PostgreSQL fixture. The
pool/connection wrappers only record ordering; every SQL statement is delegated to
PostgreSQL.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import asyncpg
import pytest

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord, CanonicalGraphFact
from triple_hybrid_rag.graph.fact_promotion_db import (
    AsyncPostgresGraphFactStore,
    _relation_from_canonical_fact,
)
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import Relation, RelationType

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


@dataclass
class EventLog:
    events: list[str] = field(default_factory=list)

    def append(self, item: str) -> None:
        self.events.append(item)

    def require_before(self, earlier: str, later: str) -> None:
        assert earlier in self.events, self.events
        assert later in self.events, self.events
        assert self.events.index(earlier) < self.events.index(later), self.events


class RecordingConn:
    def __init__(self, conn: asyncpg.Connection, log: EventLog) -> None:
        self._conn = conn
        self._log = log

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return self._conn.transaction(*args, **kwargs)

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> str:
        self._record(query, args)
        result = await self._conn.execute(query, *args, **kwargs)
        return str(result)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> asyncpg.Record | None:
        self._record(query, args)
        return await self._conn.fetchrow(query, *args, **kwargs)

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> list[asyncpg.Record]:
        self._record(query, args)
        rows = await self._conn.fetch(query, *args, **kwargs)
        return list(rows)

    async def fetchval(self, query: str, *args: Any, **kwargs: Any) -> Any:
        self._record(query, args)
        return await self._conn.fetchval(query, *args, **kwargs)

    def _record(self, query: str, args: tuple[Any, ...]) -> None:
        normalized = " ".join(query.split()).lower()
        if "pg_advisory_xact_lock" in normalized:
            key = str(args[0]) if args else ""
            if key.startswith("graph-fact-candidate:"):
                self._log.append("candidate_lock")
            elif key.startswith("graph-fact-evidence:"):
                self._log.append("evidence_lock")
            else:
                self._log.append("other_advisory_lock")
        if "insert into rag_evidence_links" in normalized:
            self._log.append("evidence_upsert")
        if "insert into rag_candidate_facts" in normalized:
            self._log.append("candidate_upsert")
        if "update rag_candidate_facts" in normalized and "promoted_relation_id" in normalized:
            self._log.append("candidate_lifecycle_mark")
        if "insert into rag_relations" in normalized:
            self._log.append("relation_insert")
        if normalized.startswith("update rag_relations"):
            self._log.append("relation_update")
        if normalized.startswith("delete from rag_relations"):
            self._log.append("relation_delete")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


class _AcquireContext:
    def __init__(self, pool: asyncpg.Pool, log: EventLog) -> None:
        self._pool = pool
        self._log = log
        self._ctx: Any | None = None

    async def __aenter__(self) -> RecordingConn:
        self._ctx = self._pool.acquire()
        conn = await self._ctx.__aenter__()
        return RecordingConn(conn, self._log)

    async def __aexit__(self, *args: Any) -> None:
        assert self._ctx is not None
        await self._ctx.__aexit__(*args)


class RecordingPool:
    def __init__(self, pool: asyncpg.Pool, log: EventLog) -> None:
        self._pool = pool
        self.log = log

    def acquire(self, **_kwargs: Any) -> _AcquireContext:
        return _AcquireContext(self._pool, self.log)

    async def close(self) -> None:
        await self._pool.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip("entrypoint lock-order proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "").strip()
    if not expected_db or _dsn_location(runtime_dsn)[0] not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("Live graph tests require an explicit isolated loopback database")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.fail("entrypoint lock-order proof requires the expected isolated database")
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=4)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=1)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


async def _seed_source(
    runtime_pool: asyncpg.Pool,
    provision_pool: asyncpg.Pool,
    tenant_id: str,
    *,
    suffix: str,
) -> tuple[str, str, str]:
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    text = f"Acme supports Atlas from {suffix}."
    await provision_pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, is_active = true
        """,
        tenant_id,
        f"Synthetic {tenant_id}",
    )
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, collection, metadata)
        VALUES($1::uuid, $2, $3, $4, 'lock-order', $5::jsonb)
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
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'lock-order',
                  0, $7, $8::jsonb)
        """,
        occurrence_id,
        tenant_id,
        f"lock-order:{occurrence_id}",
        document_id,
        parent_id,
        chunk_id,
        len(text),
        json.dumps({"synthetic": True, "suffix": suffix}, sort_keys=True),
    )
    return document_id, chunk_id, occurrence_id


async def _seed_entities(provision_pool: asyncpg.Pool, tenant_id: str) -> tuple[UUID, UUID]:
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
    return subject_id, object_id


async def _seed_relation(provision_pool: asyncpg.Pool, tenant_id: str) -> tuple[UUID, UUID, UUID]:
    subject_id, object_id = await _seed_entities(provision_pool, tenant_id)
    relation_id = uuid4()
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
    return relation_id, subject_id, object_id


async def _cleanup(
    runtime_pool: asyncpg.Pool, provision_pool: asyncpg.Pool, tenant_id: str
) -> None:
    _ = runtime_pool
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
        extractor_id="lock-order-extractor",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
        metadata={"quote": evidence_id},
    )


def _candidate(
    tenant_id: str, evidence: EvidenceLink, *, relation_id: str | None = None
) -> CandidateFactRecord:
    return CandidateFactRecord(
        fact_id=str(uuid4()),
        tenant_id=tenant_id,
        document_id=evidence.document_id,
        chunk_id=evidence.chunk_id,
        occurrence_id=evidence.occurrence_id,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.91,
        evidence_links=[evidence],
        extractor_id="lock-order-extractor",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        promoted_relation_id=relation_id,
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
    )


def _canonical(
    tenant_id: str, evidence_links: list[EvidenceLink], candidate_fact_ids: list[str] | None = None
) -> CanonicalGraphFact:
    return CanonicalGraphFact(
        relation_id=str(uuid4()),
        tenant_id=tenant_id,
        subject="Acme",
        predicate="RELATED_TO",
        object_value="Atlas",
        confidence=0.93,
        evidence_links=evidence_links,
        candidate_fact_ids=candidate_fact_ids or [str(uuid4())],
        valid_from=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
    )


def _relation(
    *,
    tenant_id: str,
    relation_id: UUID,
    subject_id: UUID,
    object_id: UUID,
    evidence: EvidenceLink,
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


async def _run_with_scoped_recorder(
    runtime_pool: asyncpg.Pool,
    tenant_id: str,
    action: Callable[[RecordingPool], Any],
) -> EventLog:
    log = EventLog()
    recording_pool = RecordingPool(runtime_pool, log)
    await action(recording_pool)
    return log


@pytest.mark.asyncio
async def test_factstore_upsert_canonical_locks_evidence_before_relation_insert() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_upsert_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="factstore-upsert"
            )
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="source-factstore-upsert",
                owner_id="source-owner",
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )

            candidate = await AsyncPostgresGraphFactStore(
                TenantScopedPool(runtime_pool, tenant_id)
            ).put_candidate(_candidate(tenant_id, evidence))

            async def action(pool: RecordingPool) -> None:
                store = AsyncPostgresGraphFactStore(TenantScopedPool(pool, tenant_id))
                await store.upsert_canonical(_canonical(tenant_id, [evidence], [candidate.fact_id]))

            log = await _run_with_scoped_recorder(runtime_pool, tenant_id, action)
            log.require_before("evidence_lock", "relation_insert")
            log.require_before("evidence_upsert", "relation_insert")
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_writer_create_relation_materializes_incoming_evidence_before_relation_insert() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_writer_create_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="writer-create"
            )
            subject_id, object_id = await _seed_entities(provision_pool, tenant_id)
            relation_id = uuid4()
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="incoming-writer-create",
                owner_id=str(relation_id),
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )

            async def action(pool: RecordingPool) -> None:
                writer = PostgresCanonicalGraphWriter(TenantScopedPool(pool, tenant_id))
                created = await writer.create_relation(
                    _relation(
                        tenant_id=tenant_id,
                        relation_id=relation_id,
                        subject_id=subject_id,
                        object_id=object_id,
                        evidence=evidence,
                    )
                )
                assert created is not None

            log = await _run_with_scoped_recorder(runtime_pool, tenant_id, action)
            log.require_before("evidence_lock", "relation_insert")
            log.require_before("evidence_upsert", "relation_insert")
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_writer_update_relation_materializes_incoming_evidence_before_relation_update() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_writer_update_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="writer-update"
            )
            relation_id, _subject_id, _object_id = await _seed_relation(provision_pool, tenant_id)
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="incoming-writer-update",
                owner_id=str(relation_id),
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )

            async def action(pool: RecordingPool) -> None:
                writer = PostgresCanonicalGraphWriter(TenantScopedPool(pool, tenant_id))
                updated = await writer.update_relation(
                    relation_id,
                    tenant_id,
                    {"metadata": {"evidence_links": [evidence.to_dict()]}},
                )
                assert updated is not None

            log = await _run_with_scoped_recorder(runtime_pool, tenant_id, action)
            log.require_before("evidence_lock", "relation_update")
            log.require_before("evidence_upsert", "relation_update")
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_put_candidate_locks_candidate_before_evidence_and_never_relation() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_candidate_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="candidate-put"
            )
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="candidate-put-evidence",
                owner_id="candidate-owner",
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )

            async def action(pool: RecordingPool) -> None:
                store = AsyncPostgresGraphFactStore(TenantScopedPool(pool, tenant_id))
                await store.put_candidate(_candidate(tenant_id, evidence))

            log = await _run_with_scoped_recorder(runtime_pool, tenant_id, action)
            log.require_before("candidate_lock", "evidence_lock")
            assert "relation_insert" not in log.events
            assert "relation_update" not in log.events
            assert "relation_delete" not in log.events
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_factstore_upsert_canonical_multidoc_keeps_relation_primary_document_null() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_multidoc_" + uuid4().hex
        try:
            doc_a, chunk_a, occurrence_a = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="doc-a"
            )
            doc_b, chunk_b, occurrence_b = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="doc-b"
            )
            evidence_a = _evidence(
                tenant_id=tenant_id,
                evidence_id="source-doc-a",
                owner_id="source-owner-a",
                document_id=doc_a,
                chunk_id=chunk_a,
                occurrence_id=occurrence_a,
            )
            evidence_b = _evidence(
                tenant_id=tenant_id,
                evidence_id="source-doc-b",
                owner_id="source-owner-b",
                document_id=doc_b,
                chunk_id=chunk_b,
                occurrence_id=occurrence_b,
            )
            store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
            candidate_a = await store.put_candidate(_candidate(tenant_id, evidence_a))
            candidate_b = await store.put_candidate(_candidate(tenant_id, evidence_b))
            fact = _canonical(
                tenant_id, [evidence_a, evidence_b], [candidate_a.fact_id, candidate_b.fact_id]
            )
            await store.upsert_canonical(fact)

            row = await TenantScopedPool(runtime_pool, tenant_id).fetchrow(
                """
                SELECT document_id::text AS document_id, metadata
                FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                fact.relation_id,
            )
            assert row is not None
            metadata = (
                row["metadata"]
                if isinstance(row["metadata"], dict)
                else json.loads(row["metadata"])
            )
            assert row["document_id"] is None
            assert {item["document_id"] for item in metadata["source_evidence_links"]} == {
                doc_a,
                doc_b,
            }
            assert {item["evidence_id"] for item in metadata["source_evidence_links"]} == {
                "source-doc-a",
                "source-doc-b",
            }
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_writer_retry_with_partial_metadata_preserves_existing_fields() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_retry_metadata_" + uuid4().hex
        try:
            subject_id, object_id = await _seed_entities(provision_pool, tenant_id)
            relation_id = uuid4()
            writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))
            first = Relation(
                id=relation_id,
                tenant_id=tenant_id,
                relation_type=RelationType.RELATED_TO,
                subject_entity_id=subject_id,
                object_entity_id=object_id,
                confidence=0.8,
                metadata={
                    "subject": "Acme",
                    "predicate": "RELATED_TO",
                    "object_value": "Atlas",
                    "canonical_subject": "acme",
                    "canonical_predicate": "RELATED_TO",
                    "canonical_object": "atlas",
                    "evidence_ids": ["original-ev"],
                    "original_field": "kept",
                },
            )
            retry = Relation(
                id=relation_id,
                tenant_id=tenant_id,
                relation_type=RelationType.RELATED_TO,
                subject_entity_id=subject_id,
                object_entity_id=object_id,
                confidence=0.81,
                metadata={"evidence_ids": ["original-ev"], "retry_field": "added"},
            )
            assert await writer.create_relation(first) is not None
            assert await writer.create_relation(retry) is not None
            metadata = await TenantScopedPool(runtime_pool, tenant_id).fetchval(
                "SELECT metadata FROM rag_relations WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                str(relation_id),
            )
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert metadata["original_field"] == "kept"
            assert metadata["retry_field"] == "added"
            assert metadata["evidence_ids"] == ["original-ev"]
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_writer_concurrent_create_merges_fields_and_evidence_ids_without_loss() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_concurrent_create_" + uuid4().hex
        try:
            subject_id, object_id = await _seed_entities(provision_pool, tenant_id)
            relation_id = uuid4()
            writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))

            def relation(side: str) -> Relation:
                return Relation(
                    id=relation_id,
                    tenant_id=tenant_id,
                    relation_type=RelationType.RELATED_TO,
                    subject_entity_id=subject_id,
                    object_entity_id=object_id,
                    confidence=0.8,
                    metadata={
                        "subject": "Acme",
                        "predicate": "RELATED_TO",
                        "object_value": "Atlas",
                        "canonical_subject": "acme",
                        "canonical_predicate": "RELATED_TO",
                        "canonical_object": "atlas",
                        f"{side}_field": side,
                        "evidence_ids": [f"{side}-ev"],
                    },
                )

            created = await asyncio.gather(
                writer.create_relation(relation("left")),
                writer.create_relation(relation("right")),
            )
            assert all(item is not None for item in created)
            metadata = await TenantScopedPool(runtime_pool, tenant_id).fetchval(
                "SELECT metadata FROM rag_relations WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                str(relation_id),
            )
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert metadata["left_field"] == "left"
            assert metadata["right_field"] == "right"
            assert set(metadata["evidence_ids"]) == {"left-ev", "right-ev"}
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_lifecycle_entrypoints_do_not_acquire_evidence_locks_before_candidate_mark() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_lifecycle_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="lifecycle"
            )
            relation_id, _subject_id, _object_id = await _seed_relation(provision_pool, tenant_id)
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="lifecycle-evidence",
                owner_id="candidate-owner",
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            candidate = _candidate(tenant_id, evidence, relation_id=str(relation_id))
            await AsyncPostgresGraphFactStore(
                TenantScopedPool(runtime_pool, tenant_id)
            ).put_candidate(candidate)

            async def action(pool: RecordingPool) -> None:
                store = AsyncPostgresGraphFactStore(TenantScopedPool(pool, tenant_id))
                assert await store.invalidate_canonical_fact(str(relation_id), reason="entrypoint")

            log = await _run_with_scoped_recorder(runtime_pool, tenant_id, action)
            assert "evidence_lock" not in log.events
            log.require_before("relation_update", "candidate_lifecycle_mark")
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@dataclass
class LockStep:
    factstore_evidence_locked: asyncio.Event = field(default_factory=asyncio.Event)
    writer_evidence_lock_attempted: asyncio.Event = field(default_factory=asyncio.Event)
    writer_evidence_lock_acquired: asyncio.Event = field(default_factory=asyncio.Event)
    writer_relation_lock_attempted: asyncio.Event = field(default_factory=asyncio.Event)
    writer_relation_locked: asyncio.Event = field(default_factory=asyncio.Event)


class PausingConn(RecordingConn):
    def __init__(
        self,
        conn: asyncpg.Connection,
        log: EventLog,
        step: LockStep,
        *,
        role: str,
    ) -> None:
        super().__init__(conn, log)
        self._step = step
        self._role = role

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> str:
        normalized = " ".join(query.split()).lower()
        key = str(args[0]) if args else ""
        is_evidence_lock = "pg_advisory_xact_lock" in normalized and key.startswith(
            "graph-fact-evidence:"
        )
        if self._role == "writer" and is_evidence_lock:
            self._step.writer_evidence_lock_attempted.set()
        result = await super().execute(query, *args, **kwargs)
        if self._role == "factstore" and is_evidence_lock:
            self._step.factstore_evidence_locked.set()
        if self._role == "writer" and is_evidence_lock:
            self._step.writer_evidence_lock_acquired.set()
        return result

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> asyncpg.Record | None:
        normalized = " ".join(query.split()).lower()
        is_relation_for_update = "from rag_relations" in normalized and "for update" in normalized
        if self._role == "factstore" and is_relation_for_update:
            await asyncio.wait_for(self._step.writer_evidence_lock_attempted.wait(), timeout=5)
        if self._role == "writer" and is_relation_for_update:
            self._step.writer_relation_lock_attempted.set()
        row = await super().fetchrow(query, *args, **kwargs)
        if self._role == "writer" and is_relation_for_update:
            self._step.writer_relation_locked.set()
        return row


class _PausingAcquireContext:
    def __init__(self, pool: asyncpg.Pool, log: EventLog, step: LockStep, role: str) -> None:
        self._pool = pool
        self._log = log
        self._step = step
        self._role = role
        self._ctx: Any | None = None

    async def __aenter__(self) -> PausingConn:
        self._ctx = self._pool.acquire()
        conn = await self._ctx.__aenter__()
        await conn.execute("SET lock_timeout = '750ms'")
        return PausingConn(conn, self._log, self._step, role=self._role)

    async def __aexit__(self, *args: Any) -> None:
        assert self._ctx is not None
        await self._ctx.__aexit__(*args)


class PausingPool:
    def __init__(self, pool: asyncpg.Pool, log: EventLog, step: LockStep, role: str) -> None:
        self._pool = pool
        self.log = log
        self._step = step
        self._role = role

    def acquire(self, **_kwargs: Any) -> _PausingAcquireContext:
        return _PausingAcquireContext(self._pool, self.log, self._step, self._role)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)


@pytest.mark.asyncio
async def test_concurrent_upsert_canonical_and_writer_update_do_not_deadlock_on_relation_and_evidence_locks() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_deadlock_" + uuid4().hex
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="deadlock"
            )
            relation_id, _subject_id, _object_id = await _seed_relation(provision_pool, tenant_id)
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="shared-deadlock-evidence",
                owner_id="deadlock-source-owner",
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            candidate = await AsyncPostgresGraphFactStore(
                TenantScopedPool(runtime_pool, tenant_id)
            ).put_candidate(_candidate(tenant_id, evidence))
            fact = _canonical(tenant_id, [evidence], [candidate.fact_id])
            fact.relation_id = str(relation_id)
            association_data = _relation_from_canonical_fact(fact).metadata["evidence_links"][0]
            association = EvidenceLink.from_dict(association_data)
            log = EventLog()
            step = LockStep()
            factstore_pool = PausingPool(runtime_pool, log, step, "factstore")
            writer_pool = PausingPool(runtime_pool, log, step, "writer")

            async def factstore_upsert() -> None:
                store = AsyncPostgresGraphFactStore(TenantScopedPool(factstore_pool, tenant_id))
                await store.upsert_canonical(fact)

            async def writer_update() -> None:
                await asyncio.wait_for(step.factstore_evidence_locked.wait(), timeout=5)
                writer = PostgresCanonicalGraphWriter(TenantScopedPool(writer_pool, tenant_id))
                updated = await writer.update_relation(
                    relation_id,
                    tenant_id,
                    {"metadata": {"evidence_links": [association.to_dict()]}},
                )
                assert updated is not None

            factstore_task = asyncio.create_task(factstore_upsert())
            writer_task = asyncio.create_task(writer_update())
            try:
                await asyncio.wait_for(
                    asyncio.gather(factstore_task, writer_task),
                    timeout=10,
                )
            finally:
                for task in (factstore_task, writer_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(factstore_task, writer_task, return_exceptions=True)
            assert step.writer_evidence_lock_attempted.is_set()
            assert step.writer_evidence_lock_acquired.is_set()
            assert not step.writer_relation_lock_attempted.is_set() or log.events.index(
                "evidence_upsert"
            ) < log.events.index("relation_update")
            log.require_before("evidence_lock", "relation_insert")
        finally:
            await _cleanup(runtime_pool, provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_writer_update_never_commits_unproved_evidence_reference_after_lock_timeout() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "lock_entry_integrity_" + uuid4().hex
        release_holder = asyncio.Event()
        holder_task: asyncio.Task[None] | None = None
        try:
            document_id, chunk_id, occurrence_id = await _seed_source(
                runtime_pool, provision_pool, tenant_id, suffix="integrity"
            )
            relation_id, _subject_id, _object_id = await _seed_relation(provision_pool, tenant_id)
            evidence = _evidence(
                tenant_id=tenant_id,
                evidence_id="locked-unproved-evidence",
                owner_id=str(relation_id),
                document_id=document_id,
                chunk_id=chunk_id,
                occurrence_id=occurrence_id,
            )
            lock_key = f"graph-fact-evidence:{tenant_id}:{evidence.evidence_id}"
            holder_entered = asyncio.Event()

            async def hold_evidence_lock_without_materializing() -> None:
                async with TenantScopedPool(runtime_pool, tenant_id).acquire() as conn:
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", lock_key
                    )
                    holder_entered.set()
                    await release_holder.wait()

            holder_task = asyncio.create_task(hold_evidence_lock_without_materializing())
            await asyncio.wait_for(holder_entered.wait(), timeout=5)
            writer = PostgresCanonicalGraphWriter(
                TenantScopedPool(
                    PausingPool(runtime_pool, EventLog(), LockStep(), "writer"), tenant_id
                )
            )
            update_error: BaseException | None = None
            try:
                updated = await writer.update_relation(
                    relation_id,
                    tenant_id,
                    {"metadata": {"evidence_links": [evidence.to_dict()]}},
                )
            except BaseException as exc:  # noqa: BLE001 - assertion intentionally accepts retryable conflicts
                updated = None
                update_error = exc
            finally:
                release_holder.set()
                await holder_task

            scoped = TenantScopedPool(runtime_pool, tenant_id)
            relation_metadata = await scoped.fetchval(
                "SELECT metadata FROM rag_relations WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                str(relation_id),
            )
            if isinstance(relation_metadata, str):
                relation_metadata = json.loads(relation_metadata)
            evidence_count = await scoped.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1 AND evidence_id = $2",
                tenant_id,
                evidence.evidence_id,
            )

            if updated is None:
                assert update_error is not None
                assert not relation_metadata.get("evidence_links")
                assert evidence_count == 0
            else:
                assert relation_metadata.get("evidence_links")
                assert evidence_count == 1
        finally:
            release_holder.set()
            if holder_task is not None and not holder_task.done():
                holder_task.cancel()
                await asyncio.gather(holder_task, return_exceptions=True)
            await _cleanup(runtime_pool, provision_pool, tenant_id)
