from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import pytest

from triple_hybrid_rag.analytics.repository import (
    ANALYTICS_STATUS_COMPLETED,
    ANALYTICS_STATUS_FAILED,
    AnalyticsRunRepository,
)
from triple_hybrid_rag.code_graph import AsyncPGCodeGraphStore, CodeFileRecord, CodeGraphRecords
from triple_hybrid_rag.graph.ontology_suggestions import (
    AsyncDBOntologySuggestionRepository,
    OntologySuggestionLabelKind,
    OntologySuggestionSource,
    OntologySuggestionStatus,
)
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_CLEANUP_TABLES = (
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
)


def _live_dsn() -> str:
    if os.getenv("THR_R32A_TIMESTAMP_LIVE") != "1":
        pytest.skip("set THR_R32A_TIMESTAMP_LIVE=1 to run live R32a timestamp proof")
    dsn = os.getenv("THR_R32A_TIMESTAMP_DSN")
    if not dsn:
        pytest.skip("set THR_R32A_TIMESTAMP_DSN to synthetic PostgreSQL")
    parts = urlsplit(dsn)
    if parts.scheme not in {"postgresql", "postgres"}:
        pytest.fail("R32a timestamp proof only accepts postgresql/postgres DSNs")
    if parts.hostname != "127.0.0.1" or parts.port != 55439:
        pytest.fail("R32a timestamp proof only runs against 127.0.0.1:55439")
    if parts.path.lstrip("/") != "thr_completion":
        pytest.fail("R32a timestamp proof only runs against database thr_completion")
    if parts.query or parts.fragment:
        pytest.fail("R32a timestamp proof refuses DSN query/fragment")
    return dsn


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith("timestamp-r32a-")
    uuid.UUID(tenant_id.removeprefix("timestamp-r32a-"))


async def _assert_limited_role(conn: Any) -> None:
    unsafe = await conn.fetchval(
        """
        SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
        FROM pg_roles WHERE rolname = current_user
        """
    )
    assert unsafe is False


async def _assert_cleanup_tables_have_tenant_id(conn: Any) -> None:
    assert len(_CLEANUP_TABLES) == 42
    missing = []
    for table in _CLEANUP_TABLES:
        schema, name = table.split(".", 1)
        exists = await conn.fetchval(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.columns
                WHERE table_schema = $1 AND table_name = $2 AND column_name = 'tenant_id'
            )
            """,
            schema,
            name,
        )
        if exists is not True:
            missing.append(table)
    assert not missing, f"cleanup tables missing tenant_id: {missing!r}"


async def _tenant_counts(conn: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    counts: dict[str, int] = {}
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for table in _CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    return counts


async def _assert_all42_zero(conn: Any, tenant_id: str) -> None:
    nonzero = {
        table: count for table, count in (await _tenant_counts(conn, tenant_id)).items() if count
    }
    assert not nonzero, f"expected zero owned tenant rows: {nonzero!r}"


async def _cleanup_tenant(conn: Any, tenant_id: str) -> None:
    _assert_owned_tenant(tenant_id)
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for table in _CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)


def _assert_near_current(row_time: datetime, before: datetime, after: datetime) -> None:
    assert row_time.tzinfo is not None
    instant = row_time.astimezone(UTC)
    assert before - timedelta(seconds=2) <= instant <= after + timedelta(seconds=2)


async def _assert_target_tables_hidden_without_tenant(
    conn: Any,
    tenant_a: str,
    tenant_b: str,
    tables: tuple[str, ...],
) -> None:
    _assert_owned_tenant(tenant_b)
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_b)
        for table in tables:
            assert (
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_a
                )
                == 0
            )
    async with conn.transaction():
        await conn.execute("SELECT set_config('app.tenant_id', '', true)")
        for table in tables:
            assert (
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_a
                )
                == 0
            )


def _code_file_record(
    *, tenant_id: str, file_id: str, source_root_id: str, size_bytes: int, content_hash: str
) -> CodeFileRecord:
    return CodeFileRecord(
        file_id=file_id,
        tenant_id=tenant_id,
        source_root_id=source_root_id,
        relative_path="src/r32a_sample.py",
        language="python",
        parse_status="parsed",
        file_checksum=f"checksum-{content_hash}",
        size_bytes=size_bytes,
        source_span={"start_line": 1, "end_line": 1},
        content_hash=content_hash,
        parser_id="r32a-test-parser",
        parser_version="1",
        parser_status="parsed",
        confidence=1.0,
        source="r32a-live-proof",
        provenance_evidence_ids=(),
        metadata={"r32a": True, "content_hash": content_hash},
    )


async def _read_code_updated_at(pool: Any, tenant_id: str, file_id: str) -> datetime:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            row_time = await conn.fetchval(
                "SELECT updated_at FROM rag_code_files WHERE tenant_id = $1 AND file_id = $2",
                tenant_id,
                file_id,
            )
    assert isinstance(row_time, datetime)
    return row_time


async def _read_analytics_completed_at(
    pool: Any, tenant_id: str, run_id: str
) -> tuple[str, datetime]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            row = await conn.fetchrow(
                """
                SELECT status, completed_at
                FROM rag_analytics_runs
                WHERE tenant_id = $1 AND run_id = $2
                """,
                tenant_id,
                run_id,
            )
    assert row is not None
    assert isinstance(row["completed_at"], datetime)
    return str(row["status"]), row["completed_at"]


async def _read_ontology_updated_at(
    pool: Any, tenant_id: str, suggestion_id: uuid.UUID
) -> tuple[str, datetime]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            row = await conn.fetchrow(
                """
                SELECT status, updated_at
                FROM rag_ontology_suggestions
                WHERE tenant_id = $1 AND id = $2
                """,
                tenant_id,
                suggestion_id,
            )
    assert row is not None
    assert isinstance(row["updated_at"], datetime)
    return str(row["status"]), row["updated_at"]


@pytest.fixture
async def guarded_timestamp_pool(request: pytest.FixtureRequest) -> Any:
    dsn = _live_dsn()
    import asyncpg

    session_timezone = request.param
    tenant_a = f"timestamp-r32a-{uuid.uuid4()}"
    tenant_b = f"timestamp-r32a-{uuid.uuid4()}"
    owned = False
    pool = await asyncpg.create_pool(
        dsn,
        min_size=1,
        max_size=3,
        command_timeout=10,
        server_settings={"timezone": session_timezone},
    )
    try:
        async with pool.acquire() as conn:
            await _assert_limited_role(conn)
            assert await conn.fetchval("SHOW timezone") == session_timezone
            await _assert_cleanup_tables_have_tenant_id(conn)
            await _assert_all42_zero(conn, tenant_a)
            await _assert_all42_zero(conn, tenant_b)
            owned = True
        yield pool, tenant_a, tenant_b
    finally:
        try:
            if owned:
                async with pool.acquire() as conn:
                    await _cleanup_tenant(conn, tenant_a)
                    await _cleanup_tenant(conn, tenant_b)
                    await _assert_all42_zero(conn, tenant_a)
                    await _assert_all42_zero(conn, tenant_b)
        finally:
            await pool.close()


@pytest.mark.parametrize(
    "guarded_timestamp_pool",
    ["UTC", "America/Sao_Paulo"],
    indirect=True,
)
@pytest.mark.asyncio
async def test_code_graph_repersist_updates_timestamptz_with_current_instant(
    guarded_timestamp_pool: tuple[Any, str, str],
) -> None:
    pool, tenant_a, tenant_b = guarded_timestamp_pool
    file_id = f"file-{uuid.uuid4()}"
    source_root_id = f"repo-{uuid.uuid4()}"

    code_store = AsyncPGCodeGraphStore(TenantScopedPool(pool, tenant_a))
    await code_store.persist(
        CodeGraphRecords(
            files=(
                _code_file_record(
                    tenant_id=tenant_a,
                    file_id=file_id,
                    source_root_id=source_root_id,
                    size_bytes=10,
                    content_hash="r32a-v1",
                ),
            ),
            modules=(),
            symbols=(),
            edges=(),
        )
    )
    before_code_update = datetime.now(UTC)
    await code_store.persist(
        CodeGraphRecords(
            files=(
                _code_file_record(
                    tenant_id=tenant_a,
                    file_id=file_id,
                    source_root_id=source_root_id,
                    size_bytes=11,
                    content_hash="r32a-v2",
                ),
            ),
            modules=(),
            symbols=(),
            edges=(),
        )
    )
    after_code_update = datetime.now(UTC)
    code_updated_at = await _read_code_updated_at(pool, tenant_a, file_id)
    _assert_near_current(code_updated_at, before_code_update, after_code_update)

    async with pool.acquire() as conn:
        await _assert_target_tables_hidden_without_tenant(
            conn, tenant_a, tenant_b, ("rag_code_files",)
        )


@pytest.mark.parametrize(
    "guarded_timestamp_pool",
    ["UTC", "America/Sao_Paulo"],
    indirect=True,
)
@pytest.mark.asyncio
async def test_analytics_terminal_runs_complete_and_fail_with_current_timestamptz(
    guarded_timestamp_pool: tuple[Any, str, str],
) -> None:
    pool, tenant_a, tenant_b = guarded_timestamp_pool
    analytics_complete_id = f"analytics-complete-{uuid.uuid4()}"
    analytics_fail_id = f"analytics-fail-{uuid.uuid4()}"

    analytics_repo = AnalyticsRunRepository(TenantScopedPool(pool, tenant_a))
    await analytics_repo.start_run(
        tenant_id=tenant_a,
        run_id=analytics_complete_id,
        function_name="r32a_metric",
        function_version="1",
        input_payload={"input": "complete"},
    )
    before_complete = datetime.now(UTC)
    completed = await analytics_repo.complete_run(
        tenant_id=tenant_a,
        run_id=analytics_complete_id,
        result_payload={"ok": True},
    )
    after_complete = datetime.now(UTC)
    assert completed.status == ANALYTICS_STATUS_COMPLETED
    status, completed_at = await _read_analytics_completed_at(pool, tenant_a, analytics_complete_id)
    assert status == ANALYTICS_STATUS_COMPLETED
    _assert_near_current(completed_at, before_complete, after_complete)

    await analytics_repo.start_run(
        tenant_id=tenant_a,
        run_id=analytics_fail_id,
        function_name="r32a_metric",
        function_version="1",
        input_payload={"input": "fail"},
    )
    before_fail = datetime.now(UTC)
    failed = await analytics_repo.fail_run(
        tenant_id=tenant_a,
        run_id=analytics_fail_id,
        error="r32a synthetic failure",
        result_payload={"ok": False},
    )
    after_fail = datetime.now(UTC)
    assert failed.status == ANALYTICS_STATUS_FAILED
    status, failed_at = await _read_analytics_completed_at(pool, tenant_a, analytics_fail_id)
    assert status == ANALYTICS_STATUS_FAILED
    _assert_near_current(failed_at, before_fail, after_fail)

    async with pool.acquire() as conn:
        await _assert_target_tables_hidden_without_tenant(
            conn, tenant_a, tenant_b, ("rag_analytics_runs",)
        )


@pytest.mark.parametrize(
    "guarded_timestamp_pool",
    ["UTC", "America/Sao_Paulo"],
    indirect=True,
)
@pytest.mark.asyncio
async def test_ontology_upsert_and_status_update_use_current_timestamptz(
    guarded_timestamp_pool: tuple[Any, str, str],
) -> None:
    pool, tenant_a, tenant_b = guarded_timestamp_pool
    ontology_repo = AsyncDBOntologySuggestionRepository(TenantScopedPool(pool, tenant_a))
    label = f"R32A Entity {uuid.uuid4()}"
    suggestion = await ontology_repo.create_suggestion(
        tenant_id=tenant_a,
        label=label,
        label_kind=OntologySuggestionLabelKind.ENTITY,
        definition="R32a live timestamp proof entity",
        examples=["r32a"],
        confidence=0.3,
        source=OntologySuggestionSource.MANUAL,
        ontology_version="r32a-v1",
        metadata={"actor": "r32a-test"},
        domain="r32a",
    )
    before_ontology_upsert = datetime.now(UTC)
    upserted = await ontology_repo.create_suggestion(
        tenant_id=tenant_a,
        label=label,
        label_kind=OntologySuggestionLabelKind.ENTITY,
        definition="R32a updated definition",
        examples=["r32a", "upsert"],
        confidence=0.7,
        source=OntologySuggestionSource.MANUAL,
        ontology_version="r32a-v2",
        metadata={"actor": "r32a-test", "phase": "upsert"},
        domain="r32a",
    )
    after_ontology_upsert = datetime.now(UTC)
    assert upserted.id == suggestion.id
    status, ontology_upserted_at = await _read_ontology_updated_at(pool, tenant_a, suggestion.id)
    assert status == OntologySuggestionStatus.PENDING.value
    _assert_near_current(ontology_upserted_at, before_ontology_upsert, after_ontology_upsert)

    before_status = datetime.now(UTC)
    approved = await ontology_repo.update_status(
        tenant_id=tenant_a,
        suggestion_id=suggestion.id,
        status=OntologySuggestionStatus.APPROVED,
        actor="r32a-reviewer",
        reason="timestamp proof",
    )
    after_status = datetime.now(UTC)
    assert approved is not None
    assert approved.status is OntologySuggestionStatus.APPROVED
    status, ontology_status_at = await _read_ontology_updated_at(pool, tenant_a, suggestion.id)
    assert status == OntologySuggestionStatus.APPROVED.value
    _assert_near_current(ontology_status_at, before_status, after_status)

    async with pool.acquire() as conn:
        await _assert_target_tables_hidden_without_tenant(
            conn, tenant_a, tenant_b, ("rag_ontology_suggestions",)
        )
