"""Opt-in live PostgreSQL proof for ingestion DB retry transaction boundaries.

These tests are deliberately skipped unless explicitly enabled with a loopback
scratch PostgreSQL DSN. They exercise real PostgreSQL transactions and SQLSTATE
classification while using fake chunk/embed inputs to avoid network/model calls.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID, uuid4, uuid5

import pytest
import pytest_asyncio

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestStats
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import ChildChunk, Modality, ParentChunk

_RUN_ENV = "THR_RUN_INGESTION_DB_RETRY_LIVE"
_DSN_ENV = "THR_INGESTION_DB_RETRY_DATABASE_URL"
_EXPECTED_DB_ENV = "THR_INGESTION_DB_RETRY_EXPECTED_DATABASE"
_EXPECTED_HOST = "127.0.0.1"
_EXPECTED_PORT = 55439
_EXPECTED_DATABASE = "thr_completion"
_TENANT_PREFIX = "r36-live-"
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


def _validate_live_dsn(dsn: str, expected_database: str) -> str:
    parts = urlsplit(dsn)
    if expected_database != _EXPECTED_DATABASE:
        raise ValueError(f"set {_EXPECTED_DB_ENV}={_EXPECTED_DATABASE}")
    if (
        parts.scheme not in {"postgres", "postgresql"}
        or parts.hostname != _EXPECTED_HOST
        or parts.port != _EXPECTED_PORT
        or parts.path.lstrip("/") != expected_database
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "R36 ingestion DB retry live tests require "
            "postgresql://127.0.0.1:55439/thr_completion without query/fragment"
        )
    return dsn


def _live_dsn() -> str:
    if os.getenv(_RUN_ENV) != "1":
        pytest.skip(f"set {_RUN_ENV}=1 to run live R36 DB retry tests")
    dsn = os.getenv(_DSN_ENV, "").strip()
    if not dsn:
        pytest.fail(f"set {_DSN_ENV} to the synthetic loopback PostgreSQL DSN")
    try:
        return _validate_live_dsn(dsn, os.getenv(_EXPECTED_DB_ENV, "").strip())
    except ValueError as exc:
        pytest.fail(str(exc))


def test_live_dsn_guard_rejects_localhost_without_connecting() -> None:
    with pytest.raises(ValueError, match="127.0.0.1:55439/thr_completion"):
        _validate_live_dsn(
            "postgresql://thr:thr@localhost:55439/thr_completion",
            _EXPECTED_DATABASE,
        )


def test_live_dsn_guard_rejects_query_without_connecting() -> None:
    with pytest.raises(ValueError, match="without query/fragment"):
        _validate_live_dsn(
            "postgresql://thr:thr@127.0.0.1:55439/thr_completion?sslmode=disable",
            _EXPECTED_DATABASE,
        )


def test_live_dsn_guard_requires_configured_expected_database_without_connecting() -> None:
    with pytest.raises(ValueError, match=_EXPECTED_DB_ENV):
        _validate_live_dsn("postgresql://thr:thr@127.0.0.1:55439/thr_completion", "")


async def _open_pool(dsn: str, *, min_size: int = 1, max_size: int = 4) -> Any:
    import asyncpg

    pool = await asyncpg.create_pool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        timeout=5,
        command_timeout=10,
        server_settings={"timezone": "UTC"},
    )
    try:
        async with pool.acquire() as conn:
            assert await conn.fetchval("SHOW timezone") == "UTC"
            assert await conn.fetchval("SELECT current_database()") == _EXPECTED_DATABASE
            unsafe = await conn.fetchval(
                """
                SELECT r.rolsuper OR r.rolbypassrls OR r.rolcreatedb OR r.rolcreaterole OR r.rolreplication
                OR has_table_privilege(current_user,'rag_users','INSERT,UPDATE,DELETE')
                OR has_table_privilege(current_user,'rag_tenants','INSERT,UPDATE,DELETE')
                OR has_table_privilege(current_user,'rag_user_tenant_memberships','INSERT,UPDATE,DELETE')
                OR EXISTS (
                    SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                    WHERE n.nspname IN ('public','thr_langgraph') AND c.relrowsecurity
                    AND pg_has_role(current_user,c.relowner,'MEMBER')
                ) FROM pg_roles r WHERE r.rolname=current_user
                """
            )
            assert unsafe is False
    except BaseException:
        await pool.close()
        raise
    return pool


@pytest_asyncio.fixture
async def live_pool() -> AsyncIterator[Any]:
    pool: Any | None = None
    try:
        pool = await _open_pool(_live_dsn())
        yield pool
    finally:
        if pool is not None:
            await pool.close()


def _tenant_id(label: str) -> str:
    return f"{_TENANT_PREFIX}{label}-{uuid4()}"


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith(_TENANT_PREFIX)
    UUID("-".join(tenant_id.removeprefix(_TENANT_PREFIX).rsplit("-", 5)[-5:]))


async def _assert_context_reset(pool: Any) -> None:
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT current_setting('app.tenant_id', true)") in {
            None,
            "",
        }


async def _tenant_table_counts(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    counts: dict[str, int] = {}
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        for table in _CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1",
                    tenant_id,
                )
            )
    await _assert_context_reset(pool)
    return counts


async def _assert_empty_namespace(pool: Any, tenant_id: str) -> None:
    nonzero = {k: v for k, v in (await _tenant_table_counts(pool, tenant_id)).items() if v}
    assert nonzero == {}


async def _count_or_denied(conn: Any, table: str, tenant_id: str) -> int | None:
    try:
        return int(
            await conn.fetchval(
                f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1",
                tenant_id,
            )
        )
    except PermissionError:
        return None
    except Exception as exc:
        try:
            from asyncpg.exceptions import InsufficientPrivilegeError
        except ImportError:  # pragma: no cover - asyncpg is installed for live tests.
            raise
        if isinstance(exc, InsufficientPrivilegeError):
            return None
        raise


async def _assert_rows_invisible_outside_tenant_a(
    pool: Any,
    tenant_a: str,
    tenant_b: str,
) -> None:
    _assert_owned_tenant(tenant_a)
    _assert_owned_tenant(tenant_b)
    scoped_b = TenantScopedPool(pool, tenant_b)
    async with scoped_b.acquire() as conn_b:
        for table in _CLEANUP_TABLES:
            assert await _count_or_denied(conn_b, table, tenant_a) in {0, None}
    await _assert_context_reset(pool)

    async with pool.acquire() as raw_conn:
        assert await raw_conn.fetchval("SELECT current_setting('app.tenant_id', true)") in {
            None,
            "",
        }
        for table in _CLEANUP_TABLES:
            assert await _count_or_denied(raw_conn, table, tenant_a) in {0, None}
    await _assert_context_reset(pool)


async def _cleanup_owned_namespace(pool: Any, tenant_id: str) -> None:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        for table in _CLEANUP_TABLES:
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await _assert_context_reset(pool)
    assert all(count == 0 for count in (await _tenant_table_counts(pool, tenant_id)).values())


@asynccontextmanager
async def _owned_tenants(pool: Any, *tenant_ids: str) -> AsyncIterator[None]:
    for tenant_id in tenant_ids:
        await _assert_empty_namespace(pool, tenant_id)
    owned = list(tenant_ids)
    try:
        yield
    finally:
        cleanup_errors: list[Exception] = []
        for tenant_id in owned:
            try:
                await _cleanup_owned_namespace(pool, tenant_id)
            except Exception as exc:  # pragma: no cover - surfaced by live cleanup failures.
                cleanup_errors.append(exc)
        if cleanup_errors:
            raise ExceptionGroup("R36 ingestion DB retry cleanup failed", cleanup_errors)


class _FixedEmbedder:
    provider = "fake-r36-embedder"
    model = "fake-r36-embedding-model"
    dim_store = 1024

    async def embed_texts(
        self,
        texts: list[str],
        *,
        raise_on_error: bool = False,
    ) -> list[list[float]]:
        del raise_on_error
        return [[1.0, *([0.0] * 1023)] for _ in texts]


class _FixedChunker:
    def __init__(self, vector_factory: Callable[[], Sequence[float]]) -> None:
        self.vector_factory = vector_factory

    def split_document(
        self,
        text: str | None = None,
        document_id: UUID | str | None = None,
        tenant_id: str = "",
        pages: list[object] | None = None,
        **kwargs: Any,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        del pages
        body = text if text is not None else str(kwargs.get("text") or "")
        doc_uuid = UUID(str(document_id or uuid5(UUID(int=0), body)))
        parent_id = uuid5(doc_uuid, "r36-parent")
        child_id = uuid5(doc_uuid, "r36-child")
        parent = ParentChunk(
            id=parent_id,
            document_id=doc_uuid,
            tenant_id=tenant_id,
            index_in_document=0,
            text=body,
            token_count=max(1, len(body.split())),
            page_start=1,
            page_end=1,
            section_heading="R36",
        )
        child = ChildChunk(
            id=child_id,
            parent_id=parent_id,
            document_id=doc_uuid,
            tenant_id=tenant_id,
            index_in_parent=0,
            text=body,
            token_count=max(1, len(body.split())),
            start_char_offset=0,
            end_char_offset=len(body),
            page=1,
            modality=Modality.TEXT,
            content_hash=f"r36:{doc_uuid}:{hashlib.sha256(body.encode()).hexdigest()}",
            embedding=list(self.vector_factory()),
        )
        parent.children = [child]
        return [parent], [child]


def _config() -> RAGConfig:
    return cast(
        RAGConfig,
        cast(Any, RAGConfig)(
            _env_file=None,
            rag_config_toml_path="",
            rag_semantic_enabled=False,
            rag_ingest_db_retry_attempts=2,
            rag_ingest_retry_backoff_min=0.01,
            rag_ingest_retry_backoff_max=0.01,
            rag_db_batch_size=8,
        ),
    )


def _chunks(body: str, tenant_id: str, vector: Sequence[float]) -> tuple[ParentChunk, ChildChunk]:
    doc_uuid = uuid5(uuid4(), body)
    parent_id = uuid5(doc_uuid, "r36-parent")
    child_id = uuid5(doc_uuid, "r36-child")
    parent = ParentChunk(
        id=parent_id,
        document_id=doc_uuid,
        tenant_id=tenant_id,
        index_in_document=0,
        text=body,
        token_count=max(1, len(body.split())),
        page_start=1,
        page_end=1,
        section_heading="R36",
    )
    child = ChildChunk(
        id=child_id,
        parent_id=parent_id,
        document_id=doc_uuid,
        tenant_id=tenant_id,
        index_in_parent=0,
        text=body,
        token_count=max(1, len(body.split())),
        start_char_offset=0,
        end_char_offset=len(body),
        page=1,
        modality=Modality.TEXT,
        content_hash=f"r36:{doc_uuid}:{hashlib.sha256(body.encode()).hexdigest()}",
        embedding=list(vector),
    )
    return parent, child


class _AcquireContext:
    def __init__(self, wrapper: _InstrumentedRawPool) -> None:
        self.wrapper = wrapper
        self.inner: Any | None = None

    async def __aenter__(self) -> _InstrumentedConnection:
        self.inner = self.wrapper.raw_pool.acquire()
        conn = await self.inner.__aenter__()
        attempt = self.wrapper.next_attempt()
        return _InstrumentedConnection(conn, self.wrapper, attempt)

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        assert self.inner is not None
        return bool(await self.inner.__aexit__(exc_type, exc, tb))


class _InstrumentedRawPool:
    def __init__(
        self,
        raw_pool: Any,
        *,
        mode: str | None = None,
        isolation: str | None = None,
        before_commit: Callable[[int], Any] | None = None,
        read_before_document_write: Callable[[Any, int], Any] | None = None,
    ) -> None:
        self.raw_pool = raw_pool
        self.mode = mode
        self.isolation = isolation
        self.before_commit = before_commit
        self.read_before_document_write = read_before_document_write
        self.attempts = 0
        self.occurrence_failures = 0
        self.events: list[tuple[Any, ...]] = []

    def next_attempt(self) -> int:
        self.attempts += 1
        return self.attempts

    def acquire(self, **_kwargs: Any) -> _AcquireContext:
        return _AcquireContext(self)


class _InstrumentedTransaction:
    def __init__(self, inner: Any, owner: _InstrumentedConnection) -> None:
        self.inner = inner
        self.owner = owner

    async def __aenter__(self) -> Any:
        self.owner.pool.events.append((self.owner.attempt, "begin"))
        return await self.inner.__aenter__()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        exit_type = exc_type
        exit_exc = exc
        exit_tb = tb
        hook_error: BaseException | None = None
        if exc_type is None and self.owner.pool.before_commit is not None:
            try:
                await self.owner.pool.before_commit(self.owner.attempt)
            except BaseException as caught:
                hook_error = caught
                exit_type = type(caught)
                exit_exc = caught
                exit_tb = caught.__traceback__
                self.owner.pool.events.append(
                    (self.owner.attempt, "before-commit-error", _sqlstate(caught))
                )
        try:
            result = bool(await self.inner.__aexit__(exit_type, exit_exc, exit_tb))
        except BaseException as commit_exc:
            self.owner.pool.events.append(
                (self.owner.attempt, "commit-error", _sqlstate(commit_exc))
            )
            raise
        finally:
            self.owner.pool.events.append(
                (self.owner.attempt, "rollback" if exit_type else "commit-attempt")
            )
        if hook_error is not None:
            raise hook_error
        return result


class _InstrumentedConnection:
    def __init__(self, conn: Any, pool: _InstrumentedRawPool, attempt: int) -> None:
        self._conn = conn
        self.pool = pool
        self.attempt = attempt

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def transaction(self, *args: Any, **kwargs: Any) -> _InstrumentedTransaction:
        if self.pool.isolation and not args and "isolation" not in kwargs:
            kwargs = {**kwargs, "isolation": self.pool.isolation}
        return _InstrumentedTransaction(self._conn.transaction(*args, **kwargs), self)

    async def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        if "INSERT INTO rag_chunk_occurrences" in sql:
            self.pool.events.append((self.attempt, "occurrence-write"))
            if self.pool.mode == "raise-40001-on-first-occurrence" and self.attempt == 1:
                self.pool.occurrence_failures += 1
                await self._conn.execute(
                    """
                    DO $$
                    BEGIN
                        RAISE EXCEPTION 'r36 forced serialization at occurrence write'
                            USING ERRCODE = '40001';
                    END $$;
                    """
                )
        return await self._conn.execute(sql, *args, **kwargs)

    async def fetch(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        if "INSERT INTO rag_child_chunks" in sql:
            self.pool.events.append((self.attempt, "child-write"))
        return await self._conn.fetch(sql, *args, **kwargs)

    async def fetchrow(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        if "INSERT INTO rag_documents" in sql:
            if self.pool.read_before_document_write is not None:
                await self.pool.read_before_document_write(self._conn, self.attempt)
            self.pool.events.append((self.attempt, "document-write"))
        return await self._conn.fetchrow(sql, *args, **kwargs)


async def _store_one_chunk(
    *,
    pool: Any,
    tenant_id: str,
    body: str,
    vector: Sequence[float],
    stats: IngestStats,
) -> tuple[list[str], list[str]]:
    parent, child = _chunks(body, tenant_id, vector)
    ingestor = Ingestor(
        tenant_id=tenant_id,
        category="r36-live",
        config=_config(),
        pool=pool,
        embedder=cast(Any, _FixedEmbedder()),
        chunker=cast(Any, _FixedChunker(lambda: vector)),
        dedup_enabled=False,
    )
    return await ingestor._store_chunks(
        parent_chunks=[parent],
        child_chunks=[child],
        title=f"R36 live {body}",
        category="r36-live",
        knowledge_base_id=None,
        stats=stats,
        file_name=f"{body}.txt",
        file_path=f"r36://{tenant_id}/{body}",
    )


def _sqlstate(exc: BaseException) -> str | None:
    return cast(str | None, getattr(exc, "sqlstate", None))


def _file_hash(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


async def _content_counts(pool: Any, tenant_id: str) -> dict[str, int]:
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT
                (SELECT count(*)::int FROM rag_documents WHERE tenant_id = $1) AS documents,
                (SELECT count(*)::int FROM rag_parent_chunks WHERE tenant_id = $1) AS parents,
                (SELECT count(*)::int FROM rag_child_chunks WHERE tenant_id = $1) AS children,
                (SELECT count(*)::int FROM rag_chunk_occurrences WHERE tenant_id = $1) AS occurrences
            """,
            tenant_id,
        )
    await _assert_context_reset(pool)
    return {key: int(row[key]) for key in ("documents", "parents", "children", "occurrences")}


async def _target_counts(pool: Any, tenant_id: str, *, file_hash: str) -> dict[str, int]:
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        row = await conn.fetchrow(
            """
            WITH target_documents AS (
                SELECT id FROM rag_documents WHERE tenant_id = $1 AND hash_sha256 = $2
            )
            SELECT
                (SELECT count(*)::int FROM target_documents) AS documents,
                (SELECT count(*)::int FROM rag_parent_chunks p
                    JOIN target_documents d ON d.id = p.document_id
                    WHERE p.tenant_id = $1) AS parents,
                (SELECT count(*)::int FROM rag_child_chunks c
                    JOIN target_documents d ON d.id = c.document_id
                    WHERE c.tenant_id = $1) AS children,
                (SELECT count(*)::int FROM rag_chunk_occurrences o
                    JOIN target_documents d ON d.id = o.document_id
                    WHERE o.tenant_id = $1) AS occurrences
            """,
            tenant_id,
            file_hash,
        )
    await _assert_context_reset(pool)
    return {key: int(row[key]) for key in ("documents", "parents", "children", "occurrences")}


async def _assert_returned_ids_match_rows(
    pool: Any,
    tenant_id: str,
    *,
    parent_ids: list[str],
    child_ids: list[str],
) -> None:
    assert len(parent_ids) == 1
    assert len(child_ids) == 1
    scoped = TenantScopedPool(pool, tenant_id)
    async with scoped.acquire() as conn:
        assert (
            await conn.fetchval(
                "SELECT count(*)::int FROM rag_parent_chunks WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                parent_ids[0],
            )
            == 1
        )
        assert (
            await conn.fetchval(
                "SELECT count(*)::int FROM rag_child_chunks WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                child_ids[0],
            )
            == 1
        )
        assert (
            await conn.fetchval(
                "SELECT count(*)::int FROM rag_chunk_occurrences WHERE tenant_id = $1 AND chunk_id = $2::uuid",
                tenant_id,
                child_ids[0],
            )
            == 1
        )
    await _assert_context_reset(pool)


async def _seed_serializable_sentinel(pool: Any, tenant_id: str) -> UUID:
    scoped = TenantScopedPool(pool, tenant_id)
    sentinel_id = uuid4()
    async with scoped.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, file_name, file_path, collection,
                title, ingestion_status, metadata
            ) VALUES ($1, $2, $3, 'r36-sentinel.txt', 'r36://sentinel',
                'r36-live', 'R36 SSI sentinel', 'completed', '{}'::jsonb)
            """,
            sentinel_id,
            tenant_id,
            hashlib.sha256(str(sentinel_id).encode()).hexdigest(),
        )
    await _assert_context_reset(pool)
    return sentinel_id


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_invalid_vector_dimension_preserves_sqlstate_without_retry_or_partial_rows(
    live_pool: Any,
) -> None:
    from asyncpg.exceptions import DataError

    tenant_id = _tenant_id("bad-vector-a")
    tenant_b = _tenant_id("bad-vector-b")
    async with _owned_tenants(live_pool, tenant_id, tenant_b):
        instrumented = _InstrumentedRawPool(live_pool)
        scoped = TenantScopedPool(instrumented, tenant_id)
        stats = IngestStats(chunks_stored=5)

        with pytest.raises(DataError) as exc_info:
            await _store_one_chunk(
                pool=scoped,
                tenant_id=tenant_id,
                body="invalid-vector",
                vector=[1.0] * 8,
                stats=stats,
            )

        assert _sqlstate(exc_info.value) == "22000"
        assert instrumented.attempts == 1
        assert stats.db_retries == 0
        assert stats.chunks_stored == 5
        assert await _content_counts(live_pool, tenant_id) == {
            "documents": 0,
            "parents": 0,
            "children": 0,
            "occurrences": 0,
        }
        assert (1, "rollback") in instrumented.events
        await _assert_empty_namespace(live_pool, tenant_b)
        await _assert_rows_invisible_outside_tenant_a(live_pool, tenant_id, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_late_sqlstate_40001_retries_whole_transaction_and_counts_only_commit(
    live_pool: Any,
) -> None:
    tenant_id = _tenant_id("late-40001-a")
    tenant_b = _tenant_id("late-40001-b")
    async with _owned_tenants(live_pool, tenant_id, tenant_b):
        body = "late-serialization"
        retry_start_counts: list[dict[str, int]] = []

        async def _observe_no_partial_rows_before_retry(_conn: Any, attempt: int) -> None:
            if attempt != 2:
                return
            counts = await _target_counts(live_pool, tenant_id, file_hash=_file_hash(body))
            assert counts == {
                "documents": 0,
                "parents": 0,
                "children": 0,
                "occurrences": 0,
            }
            assert await _content_counts(live_pool, tenant_id) == {
                "documents": 0,
                "parents": 0,
                "children": 0,
                "occurrences": 0,
            }
            retry_start_counts.append(counts)

        instrumented = _InstrumentedRawPool(
            live_pool,
            mode="raise-40001-on-first-occurrence",
            read_before_document_write=_observe_no_partial_rows_before_retry,
        )
        scoped = TenantScopedPool(instrumented, tenant_id)
        stats = IngestStats(chunks_stored=5)

        parent_ids, child_ids = await _store_one_chunk(
            pool=scoped,
            tenant_id=tenant_id,
            body=body,
            vector=[1.0, *([0.0] * 1023)],
            stats=stats,
        )

        await _assert_returned_ids_match_rows(
            live_pool, tenant_id, parent_ids=parent_ids, child_ids=child_ids
        )
        assert instrumented.attempts == 2
        assert instrumented.occurrence_failures == 1
        assert stats.db_retries == 1
        assert stats.chunks_stored == 6
        assert retry_start_counts == [
            {"documents": 0, "parents": 0, "children": 0, "occurrences": 0}
        ]
        assert await _content_counts(live_pool, tenant_id) == {
            "documents": 1,
            "parents": 1,
            "children": 1,
            "occurrences": 1,
        }
        assert (1, "rollback") in instrumented.events
        assert (2, "commit-attempt") in instrumented.events
        await _assert_empty_namespace(live_pool, tenant_b)
        await _assert_rows_invisible_outside_tenant_a(live_pool, tenant_id, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_commit_time_serialization_failure_retries_and_preserves_committed_stats_once(
    live_pool: Any,
) -> None:
    tenant_id = _tenant_id("commit-ssi-a")
    tenant_b = _tenant_id("commit-ssi-b")
    async with _owned_tenants(live_pool, tenant_id, tenant_b):
        sentinel_id = await _seed_serializable_sentinel(live_pool, tenant_id)
        peer_updates = 0
        t1_sentinel_reads = 0
        t2_invisible_b_reads = 0
        file_hash_b = _file_hash("commit-serialization")

        retry_start_counts: list[dict[str, int]] = []

        async def _t1_read_sentinel_before_document_write(conn: Any, attempt: int) -> None:
            nonlocal t1_sentinel_reads
            if attempt == 2:
                counts = await _target_counts(live_pool, tenant_id, file_hash=file_hash_b)
                assert counts == {
                    "documents": 0,
                    "parents": 0,
                    "children": 0,
                    "occurrences": 0,
                }
                assert await _content_counts(live_pool, tenant_id) == {
                    "documents": 1,
                    "parents": 0,
                    "children": 0,
                    "occurrences": 0,
                }
                retry_start_counts.append(counts)
                return
            if attempt != 1:
                return
            row = await conn.fetchrow(
                """
                SELECT metadata FROM rag_documents
                WHERE tenant_id = $1 AND id = $2
                """,
                tenant_id,
                sentinel_id,
            )
            assert row is not None
            t1_sentinel_reads += 1

        async def _force_peer_conflict_before_first_commit(attempt: int) -> None:
            nonlocal peer_updates, t2_invisible_b_reads
            if attempt != 1:
                return
            async with live_pool.acquire() as peer_conn:
                async with peer_conn.transaction(isolation="serializable"):
                    await peer_conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    assert (
                        await peer_conn.fetchval(
                            """
                            SELECT count(*)::int FROM rag_documents
                            WHERE tenant_id = $1 AND hash_sha256 = $2
                            """,
                            tenant_id,
                            file_hash_b,
                        )
                        == 0
                    )
                    t2_invisible_b_reads += 1
                    await peer_conn.execute(
                        """
                        UPDATE rag_documents
                        SET metadata = metadata || jsonb_build_object('r36_peer_update', true),
                            updated_at = CURRENT_TIMESTAMP
                        WHERE tenant_id = $1 AND id = $2
                        """,
                        tenant_id,
                        sentinel_id,
                    )
                    peer_updates += 1

        instrumented = _InstrumentedRawPool(
            live_pool,
            isolation="serializable",
            before_commit=_force_peer_conflict_before_first_commit,
            read_before_document_write=_t1_read_sentinel_before_document_write,
        )
        scoped = TenantScopedPool(instrumented, tenant_id)
        stats = IngestStats(chunks_stored=5)

        parent_ids, child_ids = await _store_one_chunk(
            pool=scoped,
            tenant_id=tenant_id,
            body="commit-serialization",
            vector=[1.0, *([0.0] * 1023)],
            stats=stats,
        )

        await _assert_returned_ids_match_rows(
            live_pool, tenant_id, parent_ids=parent_ids, child_ids=child_ids
        )
        assert peer_updates == 1
        assert t1_sentinel_reads == 1
        assert t2_invisible_b_reads == 1
        assert instrumented.attempts == 2
        assert stats.db_retries == 1
        assert stats.chunks_stored == 6
        assert retry_start_counts == [
            {"documents": 0, "parents": 0, "children": 0, "occurrences": 0}
        ]
        assert any(event == (1, "commit-error", "40001") for event in instrumented.events)
        assert (2, "commit-attempt") in instrumented.events
        assert await _content_counts(live_pool, tenant_id) == {
            "documents": 2,
            "parents": 1,
            "children": 1,
            "occurrences": 1,
        }
        await _assert_empty_namespace(live_pool, tenant_b)
        await _assert_rows_invisible_outside_tenant_a(live_pool, tenant_id, tenant_b)


@pytest.mark.asyncio
async def test_instrumented_transaction_rolls_back_when_before_commit_hook_fails() -> None:
    class HookError(RuntimeError):
        pass

    class FakeInnerTransaction:
        def __init__(self) -> None:
            self.exit_type: object | None = None
            self.exited = False

        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
            self.exit_type = exc_type
            self.exited = True
            return False

    async def _raise_before_commit(_attempt: int) -> None:
        raise HookError("hook failed")

    raw_pool = _InstrumentedRawPool(object(), before_commit=_raise_before_commit)
    owner = _InstrumentedConnection(object(), raw_pool, 1)
    inner = FakeInnerTransaction()
    transaction = _InstrumentedTransaction(inner, owner)

    with pytest.raises(HookError, match="hook failed"):
        await transaction.__aexit__(None, None, None)

    assert inner.exited is True
    assert inner.exit_type is HookError
    assert (1, "before-commit-error", None) in raw_pool.events
    assert (1, "rollback") in raw_pool.events
