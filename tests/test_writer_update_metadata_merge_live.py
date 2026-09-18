"""Live PostgreSQL regressions for relation update provenance metadata merges."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse
from uuid import UUID, uuid4

import asyncpg
import pytest
from test_writer_orphan_evidence_live import (
    _cleanup,
    _evidence,
    _relation,
    _seed_source,
)

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _dsn_location(dsn: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Pool]]:
    runtime_dsn = os.getenv("THR_FACT_STORE_LIVE_DSN", "").strip()
    provision_dsn = os.getenv("THR_FACT_STORE_LIVE_PROVISION_DSN", "").strip()
    if not runtime_dsn or not provision_dsn:
        pytest.skip("update metadata merge proof requires configured PostgreSQL DSNs")
    expected_db = os.getenv("THR_FACT_STORE_LIVE_EXPECTED_DB", "").strip()
    if not expected_db:
        pytest.fail("THR_FACT_STORE_LIVE_EXPECTED_DB is required for configured live tests")
    if _dsn_location(runtime_dsn)[0] not in {"localhost", "127.0.0.1", "::1"}:
        pytest.fail("Live proof requires loopback PostgreSQL")
    expected_location = (_dsn_location(runtime_dsn)[0], _dsn_location(runtime_dsn)[1], expected_db)
    if (
        _dsn_location(runtime_dsn) != expected_location
        or _dsn_location(provision_dsn) != expected_location
    ):
        pytest.fail("Live DSNs must target the explicit isolated database")
    runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=8)
    provision_pool = await asyncpg.create_pool(provision_dsn, min_size=1, max_size=1)
    try:
        yield runtime_pool, provision_pool
    finally:
        await runtime_pool.close()
        await provision_pool.close()


async def _relation_metadata(
    runtime_pool: asyncpg.Pool, tenant_id: str, relation_id: UUID
) -> dict[str, Any]:
    row = await TenantScopedPool(runtime_pool, tenant_id).fetchrow(
        "SELECT metadata FROM rag_relations WHERE tenant_id = $1 AND id = $2::uuid",
        tenant_id,
        str(relation_id),
    )
    assert row is not None
    metadata_value = row["metadata"]
    return json.loads(metadata_value) if isinstance(metadata_value, str) else dict(metadata_value)


def _link_ids(metadata: Mapping[str, Any], key: str = "evidence_links") -> list[str]:
    return [str(link["evidence_id"]) for link in metadata.get(key) or []]


async def _physical_relation_evidence_ids(
    runtime_pool: asyncpg.Pool, tenant_id: str, relation_id: UUID
) -> list[str]:
    rows = await TenantScopedPool(runtime_pool, tenant_id).fetch(
        """
        SELECT evidence_id
        FROM rag_evidence_links
        WHERE tenant_id = $1 AND owner_public_id = $2
        ORDER BY evidence_id
        """,
        tenant_id,
        str(relation_id),
    )
    return [str(row["evidence_id"]) for row in rows]


async def _make_evidence(
    runtime_pool: asyncpg.Pool,
    provision_pool: asyncpg.Pool,
    tenant_id: str,
    relation_id: UUID,
    evidence_id: str,
) -> EvidenceLink:
    document_id, chunk_id, occurrence_id = await _seed_source(
        runtime_pool,
        provision_pool,
        tenant_id,
        suffix=evidence_id,
    )
    evidence: EvidenceLink = _evidence(
        tenant_id=tenant_id,
        evidence_id=evidence_id,
        owner_id=str(relation_id),
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
    )
    return evidence


def _metadata_update(evidence: EvidenceLink) -> dict[str, Any]:
    return {"evidence_ids": [evidence.evidence_id], "evidence_links": [evidence.to_dict()]}


async def _create_relation_with_evidence(
    runtime_pool: asyncpg.Pool,
    provision_pool: asyncpg.Pool,
    tenant_id: str,
    relation_id: UUID,
    evidence: EvidenceLink,
) -> PostgresCanonicalGraphWriter:
    writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))
    relation = _relation(
        tenant_id=tenant_id,
        relation_id=relation_id,
        subject_id=uuid4(),
        object_id=uuid4(),
        evidence=evidence,
    )
    relation.metadata["evidence_ids"] = [evidence.evidence_id]
    created = await writer.create_relation(relation)
    assert created is not None
    return writer


async def _persist_candidate_source_link(
    runtime_pool: asyncpg.Pool,
    tenant_id: str,
    source: EvidenceLink,
    evidence_id: str = "source-candidate-evidence",
) -> tuple[str, dict[str, Any]]:
    fact_id = str(uuid4())
    source_evidence = EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"candidate-owner:{fact_id}",
        document_id=source.document_id,
        chunk_id=source.chunk_id,
        occurrence_id=source.occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=8),
        weight=0.8,
        extractor_id="merge-update-extractor",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 9, 12, 12, 0, tzinfo=UTC),
        metadata={"quote": "candidate source"},
    )
    store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_id))
    stored = await store.put_candidate(
        CandidateFactRecord(
            fact_id=fact_id,
            tenant_id=tenant_id,
            document_id=str(source.document_id),
            chunk_id=str(source.chunk_id),
            occurrence_id=str(source.occurrence_id),
            subject="Acme",
            predicate="RELATED_TO",
            object_value="Atlas",
            confidence=0.8,
            evidence_links=[source_evidence],
            extractor_id="merge-update-extractor",
            extractor_version="v1",
            model_id="synthetic-model",
            provider="synthetic-provider",
            provider_version="v1",
        )
    )
    return stored.fact_id, stored.evidence_links[0].to_dict()


@pytest.mark.asyncio
async def test_update_relation_preserves_existing_and_new_evidence_metadata_sequentially() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "merge_update_seq_" + uuid4().hex
        try:
            relation_id = uuid4()
            old = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "seq-old"
            )
            new = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "seq-new"
            )
            writer = await _create_relation_with_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, old
            )

            updated = await writer.update_relation(
                relation_id, tenant_id, {"metadata": _metadata_update(new)}
            )

            assert updated is not None
            metadata = await _relation_metadata(runtime_pool, tenant_id, relation_id)
            assert metadata.get("evidence_ids") == ["seq-old", "seq-new"]
            assert _link_ids(metadata) == ["seq-old", "seq-new"]
            assert await _physical_relation_evidence_ids(runtime_pool, tenant_id, relation_id) == [
                "seq-new",
                "seq-old",
            ]
        finally:
            await _cleanup(provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_update_relation_preserves_candidate_bridge_when_update_adds_evidence() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "merge_update_source_" + uuid4().hex
        try:
            relation_id = uuid4()
            old = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "source-old"
            )
            new = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "source-new"
            )
            writer = await _create_relation_with_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, old
            )
            candidate_fact_id, source_link = await _persist_candidate_source_link(
                runtime_pool, tenant_id, old
            )
            await TenantScopedPool(runtime_pool, tenant_id).execute(
                """
                UPDATE rag_relations
                SET metadata = metadata || $3::jsonb
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(relation_id),
                json.dumps(
                    {
                        "candidate_fact_ids": [candidate_fact_id],
                        "source_evidence_links": [source_link],
                    },
                    sort_keys=True,
                ),
            )

            updated = await writer.update_relation(
                relation_id, tenant_id, {"metadata": _metadata_update(new)}
            )

            assert updated is not None
            metadata = await _relation_metadata(runtime_pool, tenant_id, relation_id)
            assert metadata.get("candidate_fact_ids") == [candidate_fact_id]
            assert _link_ids(metadata, "source_evidence_links") == ["source-candidate-evidence"]
            assert metadata.get("evidence_ids") == ["source-old", "source-new"]
            assert _link_ids(metadata) == ["source-old", "source-new"]
        finally:
            await _cleanup(provision_pool, tenant_id)


@pytest.mark.asyncio
async def test_update_relation_merges_new_candidate_bridge_with_existing_bridge() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "merge_update_bridge_new_" + uuid4().hex
        try:
            relation_id = uuid4()
            old = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "bridge-old"
            )
            new = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "bridge-new"
            )
            writer = await _create_relation_with_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, old
            )
            old_fact_id, old_source_link = await _persist_candidate_source_link(
                runtime_pool, tenant_id, old, "bridge-source-old"
            )
            new_fact_id, new_source_link = await _persist_candidate_source_link(
                runtime_pool, tenant_id, new, "bridge-source-new"
            )
            await TenantScopedPool(runtime_pool, tenant_id).execute(
                """
                UPDATE rag_relations
                SET metadata = metadata || $3::jsonb
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(relation_id),
                json.dumps(
                    {
                        "candidate_fact_ids": [old_fact_id],
                        "source_evidence_links": [old_source_link],
                    },
                    sort_keys=True,
                ),
            )

            updated = await writer.update_relation(
                relation_id,
                tenant_id,
                {
                    "metadata": _metadata_update(new)
                    | {
                        "candidate_fact_ids": [new_fact_id],
                        "source_evidence_links": [new_source_link],
                    }
                },
            )

            assert updated is not None
            metadata = await _relation_metadata(runtime_pool, tenant_id, relation_id)
            assert metadata.get("candidate_fact_ids") == [old_fact_id, new_fact_id]
            assert _link_ids(metadata, "source_evidence_links") == [
                "bridge-source-old",
                "bridge-source-new",
            ]
            assert metadata.get("evidence_ids") == ["bridge-old", "bridge-new"]
            assert _link_ids(metadata) == ["bridge-old", "bridge-new"]
        finally:
            await _cleanup(provision_pool, tenant_id)


class _PauseBeforeRelationLockConn:
    def __init__(self, conn: Any, before_lock: asyncio.Event, release_lock: asyncio.Event) -> None:
        self._conn = conn
        self._before_lock = before_lock
        self._release_lock = release_lock
        self.paused = False

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return self._conn.transaction(*args, **kwargs)

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.execute(query, *args, **kwargs)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        if not self.paused and "FROM rag_relations" in query and "FOR UPDATE" in query:
            self.paused = True
            self._before_lock.set()
            await self._release_lock.wait()
        return await self._conn.fetchrow(query, *args, **kwargs)

    async def fetchval(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetchval(query, *args, **kwargs)

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return await self._conn.fetch(query, *args, **kwargs)


class _PauseBeforeRelationLockPool:
    def __init__(
        self, pool: asyncpg.Pool, before_lock: asyncio.Event, release_lock: asyncio.Event
    ) -> None:
        self._pool = pool
        self._before_lock = before_lock
        self._release_lock = release_lock

    @asynccontextmanager
    async def acquire(self, **kwargs: Any) -> AsyncIterator[_PauseBeforeRelationLockConn]:
        async with self._pool.acquire(**kwargs) as conn:
            yield _PauseBeforeRelationLockConn(conn, self._before_lock, self._release_lock)


async def _update_with_evidence(
    writer: PostgresCanonicalGraphWriter,
    relation_id: UUID,
    tenant_id: str,
    evidence: EvidenceLink,
) -> None:
    updated = await writer.update_relation(
        relation_id, tenant_id, {"metadata": _metadata_update(evidence)}
    )
    assert updated is not None


@pytest.mark.asyncio
async def test_concurrent_update_relation_preserves_both_new_evidence_metadata() -> None:
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_id = "merge_update_concurrent_" + uuid4().hex
        try:
            relation_id = uuid4()
            old = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "concurrent-old"
            )
            first = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "concurrent-first"
            )
            second = await _make_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, "concurrent-second"
            )
            await _create_relation_with_evidence(
                runtime_pool, provision_pool, tenant_id, relation_id, old
            )
            before_lock = asyncio.Event()
            release_lock = asyncio.Event()
            paused_writer = PostgresCanonicalGraphWriter(
                TenantScopedPool(
                    _PauseBeforeRelationLockPool(runtime_pool, before_lock, release_lock),
                    tenant_id,
                )
            )
            normal_writer = PostgresCanonicalGraphWriter(TenantScopedPool(runtime_pool, tenant_id))

            paused_task = asyncio.create_task(
                _update_with_evidence(paused_writer, relation_id, tenant_id, first)
            )
            await asyncio.wait_for(before_lock.wait(), timeout=5)
            await _update_with_evidence(normal_writer, relation_id, tenant_id, second)
            release_lock.set()
            await asyncio.wait_for(paused_task, timeout=5)

            metadata = await _relation_metadata(runtime_pool, tenant_id, relation_id)
            assert metadata.get("evidence_ids") == [
                "concurrent-old",
                "concurrent-second",
                "concurrent-first",
            ]
            assert _link_ids(metadata) == [
                "concurrent-old",
                "concurrent-second",
                "concurrent-first",
            ]
            assert await _physical_relation_evidence_ids(runtime_pool, tenant_id, relation_id) == [
                "concurrent-first",
                "concurrent-old",
                "concurrent-second",
            ]
        finally:
            await _cleanup(provision_pool, tenant_id)
