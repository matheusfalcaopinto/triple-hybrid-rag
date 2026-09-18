"""Opt-in live PostgreSQL regressions for provenance TIMESTAMPTZ writes.

These tests are intentionally disabled unless the caller supplies an explicit
synthetic local runtime DSN. They cover the remaining provenance SQL expressions
that wrote `TIMEZONE('utc', NOW())` into TIMESTAMPTZ columns. In a non-UTC
session, that expression shifts the recorded instant outside the enclosing
`CURRENT_TIMESTAMP` window.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, NamedTuple
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from triple_hybrid_rag.contracts import (
    ChunkArtifact,
    ChunkFamily,
    Claim,
    ClaimLifecycleStatus,
    ClaimReviewStatus,
    PageRange,
    SpanOffsets,
)
from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository, CandidateFact
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_RUN_ENV = "THR_RUN_PROVENANCE_TIMESTAMP_LIVE"
_DSN_ENV = "THR_PROVENANCE_TIMESTAMP_LIVE_DSN"
_EXPECTED_DATABASE = "thr_completion"
_EXPECTED_HOST = "127.0.0.1"
_EXPECTED_PORT = 55439
_TENANT_PREFIX = "prov-ts-r32c-"
_TIMEZONES = ("UTC", "America/Sao_Paulo")

CLEANUP_TABLES = [
    "public.rag_answer_citations",
    "public.rag_claim_links",
    "public.rag_claim_chains",
    "public.rag_candidate_facts",
    "public.rag_claims",
    "public.rag_entity_mentions",
    "public.rag_relations",
    "public.rag_entities",
    "public.rag_evidence_links",
    "public.rag_embedding_artifacts",
    "public.rag_chunk_artifacts",
    "public.rag_page_artifacts",
    "public.rag_chunk_occurrences",
    "public.rag_child_chunks",
    "public.rag_parent_chunks",
    "public.rag_document_receipts",
    "public.rag_document_collections",
    "public.rag_document_sources",
    "public.rag_documents",
    "public.rag_query_traces",
    "public.rag_audit_events",
    "public.rag_runtime_config_overrides",
    "public.rag_provider_readiness_snapshots",
    "public.rag_llm_provider_profiles",
    "public.rag_eval_gates",
    "public.rag_eval_runs",
    "public.rag_workflow_jobs",
    "public.rag_session_state",
    "public.rag_dashboard_feedback",
    "public.rag_ontology_suggestions",
    "public.rag_temporal_memory",
    "public.rag_corpus_revisions",
    "public.rag_code_edges",
    "public.rag_code_symbols",
    "public.rag_code_modules",
    "public.rag_code_files",
    "public.rag_analytics_runs",
    "public.rag_rate_limit_buckets",
    "public.graph_write_queue",
    "thr_langgraph.checkpoint_writes",
    "thr_langgraph.checkpoint_blobs",
    "thr_langgraph.checkpoints",
]


class LiveNamespace(NamedTuple):
    pool: Any
    tenant_a: str
    tenant_b: str
    timezone_name: str


def _live_dsn() -> str:
    if os.getenv(_RUN_ENV) != "1":
        pytest.skip(f"set {_RUN_ENV}=1 to run live provenance timestamp tests")
    dsn = os.getenv(_DSN_ENV, "").strip()
    if not dsn:
        pytest.fail(f"{_RUN_ENV}=1 requires {_DSN_ENV}")
    parts = urlsplit(dsn)
    if (
        parts.scheme not in {"postgres", "postgresql"}
        or parts.hostname != _EXPECTED_HOST
        or parts.port != _EXPECTED_PORT
        or parts.path.lstrip("/") != _EXPECTED_DATABASE
        or parts.query
        or parts.fragment
    ):
        pytest.fail(
            "provenance timestamp live tests require "
            "postgresql://127.0.0.1:55439/thr_completion without query or fragment"
        )
    return dsn


def test_live_dsn_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_RUN_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match=_RUN_ENV):
        _live_dsn()


def test_live_dsn_rejects_missing_config_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_RUN_ENV, "1")
    monkeypatch.delenv(_DSN_ENV, raising=False)
    with pytest.raises(pytest.fail.Exception, match=_DSN_ENV):
        _live_dsn()


def test_live_dsn_rejects_non_owned_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_RUN_ENV, "1")
    monkeypatch.setenv(_DSN_ENV, "postgresql://user:pass@localhost:55439/thr_completion")
    with pytest.raises(pytest.fail.Exception, match="127.0.0.1:55439/thr_completion"):
        _live_dsn()


def test_live_dsn_rejects_query_or_fragment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_RUN_ENV, "1")
    monkeypatch.setenv(
        _DSN_ENV,
        "postgresql://user:pass@127.0.0.1:55439/thr_completion?host=/tmp",
    )
    with pytest.raises(pytest.fail.Exception, match="without query or fragment"):
        _live_dsn()


def _tenant_id(label: str) -> str:
    return f"{_TENANT_PREFIX}{label}-{uuid4()}"


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith(_TENANT_PREFIX)
    label_and_uuid = tenant_id.removeprefix(_TENANT_PREFIX)
    label, uuid_suffix = label_and_uuid.split("-", 1)
    assert label in {"a", "b"}
    UUID(uuid_suffix)


async def _open_pool(dsn: str, timezone_name: str) -> Any:
    import asyncpg

    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=2,
        timeout=5,
        command_timeout=10,
        server_settings={"timezone": timezone_name},
    )
    try:
        async with pool.acquire() as conn:
            unsafe = await conn.fetchval(
                """
                SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
                FROM pg_roles WHERE rolname = current_user
                """
            )
            assert unsafe is False
            assert await conn.fetchval("SHOW timezone") == timezone_name
            assert await conn.fetchval("SELECT current_database()") == _EXPECTED_DATABASE
    except BaseException:
        await pool.close()
        raise
    return pool


async def _assert_context_reset(pool: Any) -> None:
    async with pool.acquire() as conn:
        value = await conn.fetchval("SELECT current_setting('app.tenant_id', true)")
        assert value in {None, ""}


async def _tenant_table_counts(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    counts: dict[str, int] = {}
    async with scoped.acquire() as conn:
        for table in CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    await _assert_context_reset(pool)
    assert len(counts) == len(CLEANUP_TABLES) == 42
    return counts


async def _assert_empty_namespace(pool: Any, tenant_id: str) -> None:
    counts = await _tenant_table_counts(pool, tenant_id)
    nonzero = {table: count for table, count in counts.items() if count}
    assert nonzero == {}


async def _cleanup_owned_namespace(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        for table in CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await _assert_context_reset(pool)
    return await _tenant_table_counts(pool, tenant_id)


@pytest_asyncio.fixture(params=_TIMEZONES, ids=lambda value: value.replace("/", "_"))
async def live_namespace(
    request: pytest.FixtureRequest,
) -> AsyncIterator[LiveNamespace]:
    pool = await _open_pool(_live_dsn(), str(request.param))
    tenant_a = _tenant_id("a")
    tenant_b = _tenant_id("b")
    owned = False
    cleanup_a: dict[str, int] | None = None
    cleanup_b: dict[str, int] | None = None
    cleanup_error: BaseException | None = None
    try:
        await _assert_empty_namespace(pool, tenant_a)
        await _assert_empty_namespace(pool, tenant_b)
        owned = True
        yield LiveNamespace(
            pool=pool,
            tenant_a=tenant_a,
            tenant_b=tenant_b,
            timezone_name=str(request.param),
        )
    finally:
        try:
            if owned:
                for tenant_id, cleanup_slot in (
                    (tenant_a, "a"),
                    (tenant_b, "b"),
                ):
                    try:
                        cleanup_counts = await _cleanup_owned_namespace(pool, tenant_id)
                    except BaseException as exc:
                        if cleanup_error is None:
                            cleanup_error = exc
                    else:
                        if cleanup_slot == "a":
                            cleanup_a = cleanup_counts
                        else:
                            cleanup_b = cleanup_counts
        finally:
            await pool.close()
        if cleanup_error is not None:
            raise cleanup_error
        if owned:
            assert cleanup_a == dict.fromkeys(CLEANUP_TABLES, 0)
            assert cleanup_b == dict.fromkeys(CLEANUP_TABLES, 0)


async def _seed_document_tree(pool: Any, tenant_id: str) -> dict[str, str]:
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, collection, ingestion_status)
            VALUES ($1::uuid, $2, $3, $4, 'timestamp', 'completed')
            """,
            document_id,
            tenant_id,
            f"sha256:{document_id}",
            f"{document_id}.txt",
        )
        await conn.execute(
            """
            INSERT INTO rag_parent_chunks(
                id, document_id, tenant_id, index_in_document, text, token_count, page_start, page_end
            ) VALUES ($1::uuid, $2::uuid, $3, 0, 'parent text', 2, 1, 1)
            """,
            parent_id,
            document_id,
            tenant_id,
        )
        await conn.execute(
            """
            INSERT INTO rag_child_chunks(
                id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
                start_char_offset, end_char_offset, page, content_hash
            ) VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, 'child text', 2, 0, 10, 1, $5)
            """,
            chunk_id,
            parent_id,
            document_id,
            tenant_id,
            f"sha256:{chunk_id}",
        )
        await conn.execute(
            """
            INSERT INTO rag_chunk_occurrences(
                id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                index_in_document, index_in_parent, chunker_version, start_char_offset,
                end_char_offset, page
            ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'r32c-test', 0, 10, 1)
            """,
            occurrence_id,
            tenant_id,
            f"r32c:{occurrence_id}",
            document_id,
            parent_id,
            chunk_id,
        )
    await _assert_context_reset(pool)
    return {
        "document_id": document_id,
        "parent_id": parent_id,
        "chunk_id": chunk_id,
        "occurrence_id": occurrence_id,
    }


def _chunk_artifact(tenant_id: str, ids: dict[str, str], *, text: str) -> ChunkArtifact:
    return ChunkArtifact(
        chunk_id=ids["chunk_id"],
        document_id=ids["document_id"],
        tenant_id=tenant_id,
        page_range=PageRange(page_start=1, page_end=1),
        heading_path=["timestamp"],
        family=ChunkFamily.CHILD,
        text=text,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=len(text)),
        token_count=2,
        content_hash=f"sha256:{ids['chunk_id']}",
        parent_chunk_id=ids["parent_id"],
        metadata={"occurrence_id": ids["occurrence_id"]},
    )


def _claim(tenant_id: str, ids: dict[str, str], *, claim_id: str) -> Claim:
    return Claim(
        claim_id=claim_id,
        tenant_id=tenant_id,
        claim_text="timestamp claim",
        normalized_claim_text="timestamp claim",
        source_document_id=ids["document_id"],
        source_chunk_id=ids["chunk_id"],
        source_span_id="span-1",
        occurrence_id=ids["occurrence_id"],
        evidence_ids=[],
        source_checksum=f"sha256:{ids['document_id']}",
        extractor_id="r32c-test",
        extractor_version="1",
        compiler_model="local-test",
        model_id="local-test",
        provider="local",
        provider_version="1",
        extraction_strategy="unit",
        confidence=0.9,
        review_status=ClaimReviewStatus.PENDING_REVIEW,
        created_at=datetime(2026, 9, 15, 12, 0, tzinfo=UTC),
        updated_at=datetime(2026, 9, 15, 12, 0, tzinfo=UTC),
    )


def _candidate_fact(
    tenant_id: str, ids: dict[str, str], *, fact_id: str, suffix: str
) -> CandidateFact:
    return CandidateFact(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=ids["document_id"],
        owner_id=f"owner-{suffix}",
        fact_text=f"timestamp fact {suffix}",
        extractor_id="r32c-test",
        confidence=0.8,
        subject="subject",
        predicate="has_timestamp",
        object_value=suffix,
        occurrence_id=ids["occurrence_id"],
        created_at=datetime(2026, 9, 15, 12, 0, tzinfo=UTC),
        metadata={"chunk_id": ids["chunk_id"], "suffix": suffix},
    )


async def _current_timestamp(pool: Any) -> datetime:
    async with pool.acquire() as conn:
        value = await conn.fetchval("SELECT CURRENT_TIMESTAMP")
    assert isinstance(value, datetime)
    return value


def _assert_within_window(value: datetime, window: tuple[datetime, datetime]) -> None:
    before, after = window
    assert before <= value <= after


async def _assert_no_context_hidden(
    pool: Any, tenant_id: str, table: str, id_column: str, id_value: str
) -> None:
    async with pool.acquire() as conn:
        value = await conn.fetchval(
            f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1 AND {id_column} = $2",
            tenant_id,
            id_value,
        )
    assert value == 0
    await _assert_context_reset(pool)


@pytest.mark.asyncio
async def test_chunk_artifact_created_at_uses_current_timestamp(
    live_namespace: LiveNamespace,
) -> None:
    pool, tenant_a, tenant_b, _timezone_name = live_namespace
    ids = await _seed_document_tree(pool, tenant_a)
    repo_a = AsyncDBProvenanceRepository(TenantScopedPool(pool, tenant_a))
    repo_b = AsyncDBProvenanceRepository(TenantScopedPool(pool, tenant_b))

    before = await _current_timestamp(pool)
    await repo_a.put_chunk_artifact(_chunk_artifact(tenant_a, ids, text="child text"))
    after = await _current_timestamp(pool)

    async with TenantScopedPool(pool, tenant_a).acquire() as conn:
        created_at = await conn.fetchval(
            """
            SELECT created_at FROM rag_chunk_artifacts
            WHERE tenant_id = $1 AND chunk_id = $2
            """,
            tenant_a,
            ids["chunk_id"],
        )
    _assert_within_window(created_at, (before, after))
    assert await repo_b.get_chunk_artifact(tenant_b, ids["chunk_id"]) is None
    await _assert_no_context_hidden(
        pool, tenant_a, "rag_chunk_artifacts", "chunk_id", ids["chunk_id"]
    )


@pytest.mark.asyncio
async def test_claim_invalidation_updated_at_uses_current_timestamp(
    live_namespace: LiveNamespace,
) -> None:
    pool, tenant_a, tenant_b, _timezone_name = live_namespace
    ids = await _seed_document_tree(pool, tenant_a)
    repo_a = AsyncDBProvenanceRepository(TenantScopedPool(pool, tenant_a))
    repo_b = AsyncDBProvenanceRepository(TenantScopedPool(pool, tenant_b))
    claim_id = f"claim-{uuid4()}"

    await repo_a.put_claim(_claim(tenant_a, ids, claim_id=claim_id))
    await pool.execute("SELECT pg_sleep(0.02)")
    before = await _current_timestamp(pool)
    status = await repo_a.invalidate_claim_administratively(
        tenant_id=tenant_a,
        target_claim_id=claim_id,
        source_event_id=f"event-{uuid4()}",
        reviewer_subject_id="r32c-test",
    )
    after = await _current_timestamp(pool)

    assert status is ClaimLifecycleStatus.INVALIDATED
    async with TenantScopedPool(pool, tenant_a).acquire() as conn:
        updated_at = await conn.fetchval(
            "SELECT updated_at FROM rag_claims WHERE tenant_id = $1 AND claim_id = $2",
            tenant_a,
            claim_id,
        )
    _assert_within_window(updated_at, (before, after))
    assert await repo_b.get_claim(tenant_b, claim_id) is None
    await _assert_no_context_hidden(pool, tenant_a, "rag_claims", "claim_id", claim_id)


@pytest.mark.asyncio
async def test_candidate_fact_insert_and_upsert_updated_at_use_current_timestamp(
    live_namespace: LiveNamespace,
) -> None:
    pool, tenant_a, tenant_b, _timezone_name = live_namespace
    ids = await _seed_document_tree(pool, tenant_a)
    repo_a = AsyncDBProvenanceRepository(TenantScopedPool(pool, tenant_a))
    repo_b = AsyncDBProvenanceRepository(TenantScopedPool(pool, tenant_b))
    fact_id = str(uuid4())

    insert_before = await _current_timestamp(pool)
    await repo_a.put_candidate_fact(_candidate_fact(tenant_a, ids, fact_id=fact_id, suffix="one"))
    insert_after = await _current_timestamp(pool)
    async with TenantScopedPool(pool, tenant_a).acquire() as conn:
        inserted_updated_at = await conn.fetchval(
            "SELECT updated_at FROM rag_candidate_facts WHERE tenant_id = $1 AND fact_id = $2::uuid",
            tenant_a,
            fact_id,
        )
    _assert_within_window(inserted_updated_at, (insert_before, insert_after))

    await pool.execute("SELECT pg_sleep(0.02)")
    update_before = await _current_timestamp(pool)
    await repo_a.put_candidate_fact(_candidate_fact(tenant_a, ids, fact_id=fact_id, suffix="two"))
    update_after = await _current_timestamp(pool)
    async with TenantScopedPool(pool, tenant_a).acquire() as conn:
        updated_row = await conn.fetchrow(
            """
            SELECT updated_at, object_value, metadata->'metadata'->>'suffix' AS suffix
            FROM rag_candidate_facts
            WHERE tenant_id = $1 AND fact_id = $2::uuid
            """,
            tenant_a,
            fact_id,
        )
    assert updated_row["object_value"] == "two"
    assert updated_row["suffix"] == "two"
    _assert_within_window(updated_row["updated_at"], (update_before, update_after))
    assert await repo_b.get_candidate_fact(tenant_b, fact_id) is None
    await _assert_no_context_hidden(pool, tenant_a, "rag_candidate_facts", "fact_id::text", fact_id)
