"""Live PostgreSQL regressions for ingestion/Obsidian TIMESTAMPTZ writes.

Opt-in only. The live tests exercise public runtime methods against a generated
owned tenant namespace in PostgreSQL in both UTC and America/Sao_Paulo. They
catch `TIMEZONE('utc', NOW())` assigned into TIMESTAMPTZ columns as a shifted
instant. Offline guard tests validate the DSN contract without opening a DB.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID, uuid4, uuid5

import pytest
import pytest_asyncio

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion import ObsidianParseRequest, parse_obsidian_note
from triple_hybrid_rag.ingestion.answer_to_corpus import AnswerToCorpus
from triple_hybrid_rag.ingestion.ingest import Ingestor
from triple_hybrid_rag.ingestion.obsidian import (
    ObsidianSnapshotFile,
    ObsidianVaultSnapshotManifest,
)
from triple_hybrid_rag.ingestion.obsidian_sync import (
    ObsidianSyncNote,
    ObsidianSyncRequest,
    ObsidianSyncService,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import ChildChunk, ParentChunk

_RUN_ENV = "THR_RUN_TIMESTAMP_INGESTION_OBSIDIAN_LIVE"
_DSN_ENV = "THR_TIMESTAMP_INGESTION_OBSIDIAN_DATABASE_URL"
_EXPECTED_DB_ENV = "THR_TIMESTAMP_INGESTION_OBSIDIAN_EXPECTED_DATABASE"
_EXPECTED_HOST = "127.0.0.1"
_EXPECTED_PORT = 55439
_EXPECTED_DATABASE = "thr_completion"
_TENANT_PREFIX = "timestamp-r32b-"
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
            "R32b timestamp live tests require "
            "postgresql://127.0.0.1:55439/thr_completion without query/fragment"
        )
    return dsn


def _live_dsn() -> str:
    if os.getenv(_RUN_ENV) != "1":
        pytest.skip(f"set {_RUN_ENV}=1 to run live R32b timestamp tests")
    dsn = os.getenv(_DSN_ENV, "").strip()
    if not dsn:
        pytest.fail(f"set {_DSN_ENV} to the synthetic loopback PostgreSQL DSN")
    expected_database = os.getenv(_EXPECTED_DB_ENV, "").strip()
    try:
        return _validate_live_dsn(dsn, expected_database)
    except ValueError as exc:
        pytest.fail(str(exc))


def test_live_dsn_guard_rejects_localhost_without_connecting() -> None:
    with pytest.raises(ValueError, match="127.0.0.1:55439/thr_completion"):
        _validate_live_dsn(
            "postgresql://thr:thr@localhost:55439/thr_completion", _EXPECTED_DATABASE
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


def _config(**overrides: Any) -> RAGConfig:
    overrides.setdefault("rag_entity_extraction_enabled", False)
    return cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, **overrides))


def _tenant_id(label: str) -> str:
    return f"{_TENANT_PREFIX}{label}-{uuid4()}"


def _assert_owned_tenant(tenant_id: str) -> None:
    assert tenant_id.startswith(_TENANT_PREFIX)
    suffix = tenant_id.removeprefix(_TENANT_PREFIX).rsplit("-", 5)
    UUID("-".join(suffix[-5:]))


async def _open_pool(dsn: str, timezone_name: str, *, min_size: int = 1, max_size: int = 2) -> Any:
    import asyncpg

    pool = await asyncpg.create_pool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        timeout=5,
        command_timeout=10,
        server_settings={"timezone": timezone_name},
    )
    try:
        async with pool.acquire() as conn:
            assert await conn.fetchval("SHOW timezone") == timezone_name
            assert await conn.fetchval("SELECT current_database()") == _EXPECTED_DATABASE
            unsafe = await conn.fetchval(
                """
                SELECT rolsuper OR rolbypassrls OR rolcreatedb OR rolcreaterole OR rolreplication
                FROM pg_roles WHERE rolname = current_user
                """
            )
            assert unsafe is False
    except BaseException:
        await pool.close()
        raise
    return pool


@pytest_asyncio.fixture(params=["UTC", "America/Sao_Paulo"], ids=["utc", "sao-paulo"])
async def live_pool(request: pytest.FixtureRequest) -> AsyncIterator[Any]:
    pool: Any | None = None
    try:
        pool = await _open_pool(_live_dsn(), str(request.param), min_size=1, max_size=4)
        yield pool
    finally:
        if pool is not None:
            await pool.close()


async def _assert_context_reset(pool: Any) -> None:
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT current_setting('app.tenant_id', true)") in {None, ""}


async def _tenant_table_counts(pool: Any, tenant_id: str) -> dict[str, int]:
    _assert_owned_tenant(tenant_id)
    scoped = TenantScopedPool(pool, tenant_id)
    counts: dict[str, int] = {}
    async with scoped.acquire() as conn:
        for table in _CLEANUP_TABLES:
            counts[table] = int(
                await conn.fetchval(
                    f"SELECT count(*)::int FROM {table} WHERE tenant_id = $1", tenant_id
                )
            )
    await _assert_context_reset(pool)
    return counts


async def _assert_empty_namespace(pool: Any, tenant_id: str) -> None:
    nonzero = {k: v for k, v in (await _tenant_table_counts(pool, tenant_id)).items() if v}
    assert nonzero == {}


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
        assert len(tenant_ids) == 2
        tenant_a, tenant_b = tenant_ids
        assert (
            await TenantScopedPool(pool, tenant_a).fetchval(
                "SELECT count(*) FROM rag_documents WHERE tenant_id = $1", tenant_a
            )
            > 0
        )
        assert (
            await TenantScopedPool(pool, tenant_b).fetchval(
                "SELECT count(*) FROM rag_documents WHERE tenant_id = $1", tenant_a
            )
            == 0
        )
        assert (
            await pool.fetchval("SELECT count(*) FROM rag_documents WHERE tenant_id = $1", tenant_a)
            == 0
        )
        await _assert_context_reset(pool)
    finally:
        cleanup_errors: list[Exception] = []
        for tenant_id in owned:
            try:
                await _cleanup_owned_namespace(pool, tenant_id)
            except Exception as exc:  # pragma: no cover - surfaced by live cleanup failures.
                cleanup_errors.append(exc)
        if cleanup_errors:
            raise ExceptionGroup("R32b timestamp cleanup failed", cleanup_errors)


class _FakeEmbedder:
    provider = "fake-r32b-embedder"
    model = "fake-r32b-embedding-model"
    dim_store = 1024

    async def embed_texts(
        self, texts: list[str], *, raise_on_error: bool = False
    ) -> list[list[float]]:
        del raise_on_error
        return [[1.0, *([0.0] * 1023)] for _ in texts]

    async def close(self) -> None:
        return None


class _FakeChunker:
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
        doc_uuid = UUID(str(document_id or kwargs["document_id"]))
        parent_id = uuid5(doc_uuid, "r32b-parent")
        child_id = uuid5(doc_uuid, "r32b-child")
        parent = ParentChunk(
            id=parent_id,
            document_id=doc_uuid,
            tenant_id=tenant_id,
            index_in_document=0,
            text=body,
            token_count=max(1, len(body.split())),
            page_start=1,
            page_end=1,
            section_heading="R32b",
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
            content_hash=f"r32b:{doc_uuid}:{hashlib.sha256(body.encode()).hexdigest()}",
        )
        parent.children = [child]
        return [parent], [child]


class _ProbeConnection:
    def __init__(self, conn: Any, tenant_id: str, content_hash: str) -> None:
        self._conn = conn
        self._tenant_id = tenant_id
        self._content_hash = content_hash
        self.document_upsert_timestamp_rows: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return self._conn.transaction(*args, **kwargs)

    async def fetchrow(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        row = await self._conn.fetchrow(sql, *args, **kwargs)
        if "INSERT INTO rag_documents" in sql and "ON CONFLICT (tenant_id, hash_sha256)" in sql:
            observed = await self._conn.fetchrow(
                """
                SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
                FROM rag_documents
                WHERE tenant_id = $1 AND hash_sha256 = $2
                """,
                self._tenant_id,
                self._content_hash,
            )
            self.document_upsert_timestamp_rows.append(observed)
        return row


class _ProbePool:
    def __init__(self, pool: Any, tenant_id: str, content_hash: str) -> None:
        self._pool = pool
        self._tenant_id = tenant_id
        self._content_hash = content_hash
        self.connections: list[_ProbeConnection] = []

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_ProbeConnection]:
        async with self._pool.acquire() as conn:
            probe = _ProbeConnection(conn, self._tenant_id, self._content_hash)
            self.connections.append(probe)
            yield probe


async def _assert_timestamp_record_current(row: Any) -> None:
    assert row is not None
    value = row["observed_at"]
    statement_now = row["statement_now"]
    assert isinstance(value, datetime)
    assert isinstance(statement_now, datetime)
    assert value.tzinfo is not None
    assert statement_now.tzinfo is not None
    assert abs((value - statement_now).total_seconds()) < 5


async def _assert_timestamp_current(scoped: TenantScopedPool, sql: str, *args: Any) -> Any:
    row = await scoped.fetchrow(sql, *args)
    await _assert_context_reset(scoped.raw_pool)
    await _assert_timestamp_record_current(row)
    return row


def _parsed_note(text: str, *, vault_id: str, vault_name: str, path: str, run_id: str) -> Any:
    return parse_obsidian_note(
        ObsidianParseRequest(
            text=text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path=path,
            import_run_id=run_id,
            known_note_paths=["Alpha.md", "Beta.md", "Legacy.md"],
        )
    )


def _manifest(
    *, vault_id: str, vault_name: str, paths: list[str], run_id: str
) -> ObsidianVaultSnapshotManifest:
    files = [ObsidianSnapshotFile(path=path, size_bytes=1, sha256=path) for path in paths]
    return ObsidianVaultSnapshotManifest(
        schema_version="obsidian-vault-snapshot/v1",
        vault_id=vault_id,
        vault_name=vault_name,
        source_kind="synthetic",
        snapshot_id=run_id,
        files=files,
        total_files=len(files),
        total_size_bytes=len(files),
    )


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_ingest_text_completion_update_uses_current_instant_in_session_timezone(
    live_pool: Any,
) -> None:
    tenant_a = _tenant_id("ingest-complete-a")
    tenant_b = _tenant_id("ingest-complete-b")
    async with _owned_tenants(live_pool, tenant_a, tenant_b):
        ingestor = Ingestor(
            tenant_id=tenant_a,
            category="r32b-ingest",
            config=_config(rag_semantic_enabled=False),
            pool=live_pool,
            embedder=cast(Any, _FakeEmbedder()),
            chunker=cast(Any, _FakeChunker()),
            dedup_enabled=False,
        )
        result = await ingestor.ingest_text(
            "R32b ingestion completion timestamp body",
            title="R32b ingestion completion timestamp",
            category="r32b-ingest",
            source_document=f"r32b://ingest/{uuid4()}",
        )
        assert result.success, result.error
        await _assert_timestamp_current(
            TenantScopedPool(live_pool, tenant_a),
            """
            SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
            FROM rag_documents
            WHERE tenant_id = $1 AND id = $2::uuid AND ingestion_status = 'completed'
            """,
            tenant_a,
            result.metadata["document_id"],
        )
        await _assert_empty_namespace(live_pool, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_ingest_text_conflict_upsert_uses_current_instant_before_completion_update(
    live_pool: Any,
) -> None:
    tenant_a = _tenant_id("ingest-conflict-a")
    tenant_b = _tenant_id("ingest-conflict-b")
    body = "R32b ingestion conflict timestamp body"
    content_hash = hashlib.sha256(body.encode()).hexdigest()
    async with _owned_tenants(live_pool, tenant_a, tenant_b):
        base_ingestor = Ingestor(
            tenant_id=tenant_a,
            category="r32b-ingest",
            config=_config(rag_semantic_enabled=False),
            pool=live_pool,
            embedder=cast(Any, _FakeEmbedder()),
            chunker=cast(Any, _FakeChunker()),
            dedup_enabled=False,
        )
        initial = await base_ingestor.ingest_text(
            body,
            title="R32b ingestion conflict seed",
            category="r32b-ingest",
            source_document=f"r32b://ingest/{uuid4()}",
        )
        assert initial.success, initial.error

        probe_pool = _ProbePool(live_pool, tenant_a, content_hash)
        conflict_ingestor = Ingestor(
            tenant_id=tenant_a,
            category="r32b-ingest",
            config=_config(rag_semantic_enabled=False),
            pool=probe_pool,
            embedder=cast(Any, _FakeEmbedder()),
            chunker=cast(Any, _FakeChunker()),
            dedup_enabled=False,
        )
        replay = await conflict_ingestor.ingest_text(
            body,
            title="R32b ingestion conflict replay",
            category="r32b-ingest",
            source_document=f"r32b://ingest/{uuid4()}",
        )
        assert replay.success, replay.error
        observed_rows = [
            row
            for conn in probe_pool.connections
            for row in conn.document_upsert_timestamp_rows
            if row is not None
        ]
        assert observed_rows, "document ON CONFLICT upsert timestamp was not observed"
        await _assert_timestamp_record_current(observed_rows[-1])
        await _assert_empty_namespace(live_pool, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["supersede", "clear"])
async def test_obsidian_supersede_and_clear_stale_use_current_instant_in_session_timezone(
    live_pool: Any,
    branch: str,
) -> None:
    tenant_a = _tenant_id("obsidian-revision-a")
    tenant_b = _tenant_id("obsidian-revision-b")
    vault_id = f"vault-{uuid4()}"
    vault_name = "R32b timestamp vault"
    async with _owned_tenants(live_pool, tenant_a, tenant_b):
        service = ObsidianSyncService(
            pool=live_pool,
            config=_config(),
            chunker=cast(Any, _FakeChunker()),
        )
        original = _parsed_note(
            "# Alpha\nOriginal",
            vault_id=vault_id,
            vault_name=vault_name,
            path="Alpha.md",
            run_id="old",
        )
        changed = _parsed_note(
            "# Alpha\nChanged",
            vault_id=vault_id,
            vault_name=vault_name,
            path="Alpha.md",
            run_id="new",
        )
        beta = _parsed_note(
            "# Beta\nStable",
            vault_id=vault_id,
            vault_name=vault_name,
            path="Beta.md",
            run_id="beta",
        )

        first = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_a,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(
                    vault_id=vault_id, vault_name=vault_name, paths=["Alpha.md"], run_id="old"
                ),
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=original)],
                import_run_id="old",
                collection="r32b-obsidian",
            )
        )
        assert first.errors == []
        alpha_doc = await TenantScopedPool(live_pool, tenant_a).fetchval(
            """
            SELECT id::text FROM rag_documents
            WHERE tenant_id = $1 AND metadata #>> '{obsidian,note_path}' = 'Alpha.md'
            """,
            tenant_a,
        )
        assert alpha_doc

        second = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_a,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(
                    vault_id=vault_id, vault_name=vault_name, paths=["Alpha.md"], run_id="new"
                ),
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=changed)],
                import_run_id="new",
                collection="r32b-obsidian",
            )
        )
        assert second.errors == []
        if branch == "supersede":
            await _assert_timestamp_current(
                TenantScopedPool(live_pool, tenant_a),
                """
                SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
                FROM rag_documents
                WHERE tenant_id = $1 AND id = $2::uuid AND metadata #>> '{obsidian,stale}' = 'true'
                """,
                tenant_a,
                alpha_doc,
            )

            await _assert_empty_namespace(live_pool, tenant_b)
            return

        third = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_a,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(
                    vault_id=vault_id,
                    vault_name=vault_name,
                    paths=["Alpha.md", "Beta.md"],
                    run_id="clear",
                ),
                notes=[
                    ObsidianSyncNote(path="Alpha.md", parsed=original),
                    ObsidianSyncNote(path="Beta.md", parsed=beta),
                ],
                import_run_id="clear",
                collection="r32b-obsidian",
            )
        )
        assert third.errors == []
        await _assert_timestamp_current(
            TenantScopedPool(live_pool, tenant_a),
            """
            SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
            FROM rag_documents
            WHERE tenant_id = $1
              AND id = $2::uuid
              AND metadata #>> '{obsidian,note_path}' = 'Alpha.md'
              AND COALESCE(metadata #>> '{obsidian,stale}', 'false') = 'false'
            """,
            tenant_a,
            alpha_doc,
        )
        await _assert_empty_namespace(live_pool, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_missing_note_stale_update_uses_current_instant_in_session_timezone(
    live_pool: Any,
) -> None:
    tenant_a = _tenant_id("obsidian-missing-a")
    tenant_b = _tenant_id("obsidian-missing-b")
    vault_id = f"vault-{uuid4()}"
    vault_name = "R32b missing-note timestamp vault"
    async with _owned_tenants(live_pool, tenant_a, tenant_b):
        service = ObsidianSyncService(
            pool=live_pool,
            config=_config(),
            chunker=cast(Any, _FakeChunker()),
        )
        alpha = _parsed_note(
            "# Alpha\nPresent then removed",
            vault_id=vault_id,
            vault_name=vault_name,
            path="Alpha.md",
            run_id="seed",
        )
        beta = _parsed_note(
            "# Beta\nStill present",
            vault_id=vault_id,
            vault_name=vault_name,
            path="Beta.md",
            run_id="seed",
        )
        seeded = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_a,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(
                    vault_id=vault_id,
                    vault_name=vault_name,
                    paths=["Alpha.md", "Beta.md"],
                    run_id="seed",
                ),
                notes=[
                    ObsidianSyncNote(path="Alpha.md", parsed=alpha),
                    ObsidianSyncNote(path="Beta.md", parsed=beta),
                ],
                import_run_id="seed",
                collection="r32b-obsidian",
            )
        )
        assert seeded.errors == []
        removed = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_a,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(
                    vault_id=vault_id,
                    vault_name=vault_name,
                    paths=["Beta.md"],
                    run_id="missing-alpha",
                ),
                notes=[ObsidianSyncNote(path="Beta.md", parsed=beta)],
                import_run_id="missing-alpha",
                collection="r32b-obsidian",
            )
        )
        assert removed.errors == []
        assert removed.stale_note_paths == ["Alpha.md"]
        await _assert_timestamp_current(
            TenantScopedPool(live_pool, tenant_a),
            """
            SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
            FROM rag_documents
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,note_path}' = 'Alpha.md'
              AND metadata #>> '{obsidian,stale}' = 'true'
            """,
            tenant_a,
        )
        await _assert_empty_namespace(live_pool, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_legacy_document_update_uses_current_instant_in_session_timezone(
    live_pool: Any,
) -> None:
    tenant_a = _tenant_id("obsidian-legacy-a")
    tenant_b = _tenant_id("obsidian-legacy-b")
    vault_id = f"vault-{uuid4()}"
    vault_name = "R32b legacy timestamp vault"
    note_path = "Legacy.md"
    note_text = "# Legacy\nUpdated through legacy path"
    parsed = _parsed_note(
        note_text,
        vault_id=vault_id,
        vault_name=vault_name,
        path=note_path,
        run_id="legacy",
    )
    source_hash = str(parsed.metadata["obsidian"]["source_hash"])
    legacy_document_id = uuid4()
    legacy_hash = hashlib.sha256(f"legacy-r32b:{source_hash}".encode()).hexdigest()
    legacy_metadata = {
        "obsidian": {
            "vault_id": vault_id,
            "vault_name": vault_name,
            "note_path": note_path,
            "note_title": "Legacy",
            "source_hash": source_hash,
            "sync_schema_version": "obsidian-sync/v1",
            "stale": True,
        }
    }
    async with _owned_tenants(live_pool, tenant_a, tenant_b):
        async with TenantScopedPool(live_pool, tenant_a).acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_documents (
                    id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                    identity_contract, file_name, file_path, collection, title, tags,
                    ingestion_status, metadata
                ) VALUES (
                    $1, $2, $3, $4, 'url', $5, 'legacy-r32b', 'Legacy.md', $5,
                    'legacy-obsidian', 'Legacy', ARRAY[]::text[], 'completed', $6::jsonb
                )
                """,
                legacy_document_id,
                tenant_a,
                legacy_hash,
                f"legacy:{vault_id}:{note_path}",
                f"obsidian://{vault_id}/{note_path}",
                json.dumps(legacy_metadata),
            )
        service = ObsidianSyncService(
            pool=live_pool,
            config=_config(),
            chunker=cast(Any, _FakeChunker()),
        )
        result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_a,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(
                    vault_id=vault_id,
                    vault_name=vault_name,
                    paths=[note_path],
                    run_id="legacy",
                ),
                notes=[ObsidianSyncNote(path=note_path, parsed=parsed)],
                import_run_id="legacy",
                collection="r32b-obsidian",
            )
        )
        assert result.errors == []
        await _assert_timestamp_current(
            TenantScopedPool(live_pool, tenant_a),
            """
            SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
            FROM rag_documents
            WHERE tenant_id = $1
              AND id = $2::uuid
              AND identity_contract = 'identity/v1'
              AND hash_sha256 = $3
              AND COALESCE(metadata #>> '{obsidian,stale}', 'false') = 'false'
            """,
            tenant_a,
            legacy_document_id,
            source_hash,
        )
        await _assert_empty_namespace(live_pool, tenant_b)


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_answer_to_corpus_delete_marks_document_with_current_instant_in_session_timezone(
    live_pool: Any,
) -> None:
    tenant_a = _tenant_id("answer-a")
    tenant_b = _tenant_id("answer-b")
    subject_id = "subject-r32b"
    async with _owned_tenants(live_pool, tenant_a, tenant_b):
        corpus = AnswerToCorpus(
            config=_config(rag_answer_corpus_enabled=True, rag_semantic_enabled=False),
            pool=TenantScopedPool(live_pool, tenant_a),
            tenant_id=tenant_a,
            subject_id=subject_id,
            ingestion_service_factory=lambda **kwargs: _AnswerServiceFactory.create(**kwargs),
        )
        entry_id = await corpus.ingest_answer(
            "R32b answer filing timestamp body",
            confidence=0.99,
            sources=["source-r32b"],
            idempotency_key=f"r32b-answer-{uuid4()}",
        )
        assert await corpus.delete_entry(entry_id) is True
        await _assert_timestamp_current(
            TenantScopedPool(live_pool, tenant_a),
            """
            SELECT updated_at AS observed_at, CURRENT_TIMESTAMP AS statement_now
            FROM rag_documents
            WHERE tenant_id = $1
              AND metadata->>'answer_corpus_entry_id' = $2
              AND ingestion_status = 'deleted'
            """,
            tenant_a,
            entry_id,
        )
        await _assert_empty_namespace(live_pool, tenant_b)


class _AnswerServiceFactory:
    @staticmethod
    def create(**kwargs: Any) -> Any:
        from triple_hybrid_rag.ingestion.service import (
            CanonicalIngestionService,
            LegacyIngestorStrategy,
        )

        strategy = LegacyIngestorStrategy(
            tenant_id=kwargs["tenant_id"],
            collection=kwargs["collection"],
            config=kwargs["config"],
            pool=kwargs["pool"],
            embedder=cast(Any, _FakeEmbedder()),
        )
        strategy.ingestor.chunker = cast(Any, _FakeChunker())
        return CanonicalIngestionService(
            tenant_id=kwargs["tenant_id"],
            collection=kwargs["collection"],
            config=kwargs["config"],
            pool=kwargs["pool"],
            strategy=strategy,
        )
