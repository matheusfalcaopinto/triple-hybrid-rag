from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, cast
from urllib.parse import urlparse
from uuid import UUID, uuid4

import asyncpg
import pytest
import pytest_asyncio

from dashboard.backend.main import (
    _obsidian_document_ids_by_path,
    _obsidian_note_payload,
    _obsidian_notes_select_sql,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository
from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter
from triple_hybrid_rag.ingestion import ObsidianParseRequest, parse_obsidian_note
from triple_hybrid_rag.ingestion.obsidian import (
    ObsidianSnapshotFile,
    ObsidianVaultSnapshotManifest,
)
from triple_hybrid_rag.ingestion.obsidian_graph import (
    ObsidianGraphMaterializer,
    ObsidianGraphNote,
)
from triple_hybrid_rag.ingestion.obsidian_sync import (
    ObsidianSyncNote,
    ObsidianSyncRequest,
    ObsidianSyncService,
    _document_has_chunks,
    _insert_chunks,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import ChildChunk, ParentChunk

_LIVE_DSN_ENV = "THR_OBSIDIAN_LIVE_DATABASE_URL"
_EXPECTED_DATABASE_ENV = "THR_OBSIDIAN_LIVE_EXPECTED_DATABASE"


def _live_dsn() -> str:
    dsn = os.getenv(_LIVE_DSN_ENV)
    if not dsn:
        pytest.skip(f"set {_LIVE_DSN_ENV} to run synthetic PostgreSQL Obsidian proof")
    expected_database = os.getenv(_EXPECTED_DATABASE_ENV)
    if not expected_database:
        pytest.fail(f"set {_EXPECTED_DATABASE_ENV} to the expected scratch database name")
    parsed = urlparse(dsn)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("Obsidian live proof requires a loopback PostgreSQL DSN")
    if parsed.path.lstrip("/") != expected_database:
        pytest.fail(
            "Obsidian live proof DSN database does not match "
            f"{_EXPECTED_DATABASE_ENV}={expected_database!r}"
        )
    return dsn


def _tracked_tenant(prefix: str, tracker: list[str]) -> str:
    tenant_id = f"{prefix}-{uuid4()}"
    tracker.append(tenant_id)
    return tenant_id


async def _cleanup_synthetic_tenant(dsn: str, tenant_id: str) -> None:
    conn = await asyncpg.connect(dsn)
    try:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            for table in (
                "rag_evidence_links",
                "rag_entity_mentions",
                "rag_relations",
                "rag_entities",
                "rag_claims",
                "rag_chunk_occurrences",
                "rag_child_chunks",
                "rag_parent_chunks",
                "rag_document_collections",
                "rag_document_sources",
                "rag_documents",
            ):
                await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    finally:
        await conn.close()


@pytest_asyncio.fixture
async def tenant_id_factory() -> AsyncIterator[Callable[[str], str]]:
    tenants: list[str] = []
    try:
        yield lambda prefix: _tracked_tenant(prefix, tenants)
    finally:
        if tenants:
            dsn = _live_dsn()
            for tenant_id in reversed(tenants):
                await _cleanup_synthetic_tenant(dsn, tenant_id)


class _ConnPool:
    def __init__(self, conn: Any) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


class _FailingChunker:
    def split_document(
        self,
        text: str,
        document_id: UUID,
        tenant_id: str = "",
        pages: list[object] | None = None,
    ) -> tuple[list[Any], list[Any]]:
        raise RuntimeError("chunker boom")


class _CollectionFailureAfterSourceConn:
    def __init__(self, conn: asyncpg.Connection, fail_note_path: str) -> None:
        self._conn = conn
        self._fail_note_path = fail_note_path
        self._fail_next_collection = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def transaction(self, *args: Any, **kwargs: Any) -> Any:
        return self._conn.transaction(*args, **kwargs)

    async def execute(self, sql: str, *args: Any) -> str:
        if "INSERT INTO rag_document_collections" in sql and self._fail_next_collection:
            self._fail_next_collection = False
            raise RuntimeError("collection insert boom")
        result = await self._conn.execute(sql, *args)
        if "INSERT INTO rag_document_sources" in sql:
            metadata = json.loads(args[7])
            if metadata.get("obsidian", {}).get("note_path") == self._fail_note_path:
                self._fail_next_collection = True
        return cast(str, result)


def _parsed(text: str, *, vault_id: str, vault_name: str, note_path: str, run_id: str):
    return parse_obsidian_note(
        ObsidianParseRequest(
            text=text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path=note_path,
            import_run_id=run_id,
            known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
        )
    )


def _manifest(*, vault_id: str, vault_name: str) -> ObsidianVaultSnapshotManifest:
    files = [
        ObsidianSnapshotFile(path="Projects/Alpha.md", size_bytes=1, sha256="alpha"),
        ObsidianSnapshotFile(path="Projects/Beta.md", size_bytes=1, sha256="beta"),
    ]
    return ObsidianVaultSnapshotManifest(
        schema_version="obsidian-vault-snapshot/v1",
        vault_id=vault_id,
        vault_name=vault_name,
        source_kind="synthetic",
        snapshot_id="synthetic-current-generation",
        files=files,
        total_files=len(files),
        total_size_bytes=sum(file.size_bytes for file in files),
    )


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_current_source_without_chunks_reprocesses_note_body(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-current-nochunks")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Current Source No Chunks Vault"
    note_path = "Projects/Alpha.md"
    note_text = "# Alpha\nNeeds chunks"
    source_hash = hashlib.sha256(note_text.encode("utf-8")).hexdigest()
    document_id = uuid4()
    source_id = f"obsidian:{vault_id}:{note_path}"
    source_metadata = {
        "obsidian": {
            "vault_id": vault_id,
            "vault_name": vault_name,
            "note_path": note_path,
            "note_title": "Alpha",
            "source_hash": source_hash,
            "sync_schema_version": "obsidian-sync/v1",
            "stale": False,
        }
    }
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                identity_contract, file_name, file_path, collection, title, tags,
                ingestion_status, metadata
            ) VALUES (
                $1, $2, $3, $4, 'url', $5, 'identity/v1', 'Alpha.md', $5,
                'obsidian-notes', 'Alpha', ARRAY[]::text[], 'completed', $6::jsonb
            )
            """,
            document_id,
            tenant_id,
            source_hash,
            source_id,
            f"obsidian://{vault_id}/{note_path}",
            json.dumps(source_metadata),
        )
        await conn.execute(
            """
            INSERT INTO rag_document_sources (
                tenant_id, document_id, source_id, source_kind, canonical_source,
                file_name, file_path, metadata
            ) VALUES ($1, $2, $3, 'url', $4, 'Alpha.md', $4, $5::jsonb)
            """,
            tenant_id,
            document_id,
            source_id,
            f"obsidian://{vault_id}/{note_path}",
            json.dumps(source_metadata),
        )
        await conn.execute(
            """
            INSERT INTO rag_document_collections (tenant_id, document_id, collection)
            VALUES ($1, $2, 'obsidian-notes')
            """,
            tenant_id,
            document_id,
        )
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=RAGConfig(_env_file=None))  # type: ignore[call-arg]
        parsed = _parsed(
            note_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path=note_path,
            run_id="current-nochunks",
        )

        result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="current-nochunks",
                    files=[ObsidianSnapshotFile(path=note_path, size_bytes=1, sha256="alpha")],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[ObsidianSyncNote(path=note_path, parsed=parsed)],
                import_run_id="current-nochunks",
                collection="obsidian-notes",
            )
        )
        child_count = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_child_chunks WHERE tenant_id = $1 AND document_id = $2",
            tenant_id,
            document_id,
        )
        occurrence_count = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_chunk_occurrences WHERE tenant_id = $1 AND document_id = $2",
            tenant_id,
            document_id,
        )

        assert result.notes == 1
        assert result.skipped_notes == 0
        assert child_count == 1
        assert occurrence_count == 1
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_document_has_chunks_accepts_occurrence_only(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-occurrence-only")
    target_id = uuid4()
    source_id = uuid4()
    target_parent_id = uuid4()
    source_parent_id = uuid4()
    child_id = uuid4()
    occurrence_id = uuid4()
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        for document_id, name in ((target_id, "target"), (source_id, "source")):
            await conn.execute(
                """
                INSERT INTO rag_documents (
                    id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                    identity_contract, file_name, file_path, collection, title, tags,
                    ingestion_status, metadata
                ) VALUES (
                    $1, $2, $3, $4, 'synthetic', $5, 'identity/v1', $6, $5,
                    'obsidian-notes', $6, ARRAY[]::text[], 'completed', '{}'::jsonb
                )
                """,
                document_id,
                tenant_id,
                f"hash-{name}",
                f"source-{name}",
                f"synthetic://{name}",
                name,
            )
        await conn.execute(
            """
            INSERT INTO rag_parent_chunks (
                id, document_id, tenant_id, index_in_document, text, token_count, metadata
            ) VALUES ($1, $2, $3, 0, 'target parent', 2, '{}'::jsonb),
                     ($4, $5, $3, 0, 'source parent', 2, '{}'::jsonb)
            """,
            target_parent_id,
            target_id,
            tenant_id,
            source_parent_id,
            source_id,
        )
        await conn.execute(
            """
            INSERT INTO rag_child_chunks (
                id, parent_id, document_id, tenant_id, index_in_parent, text,
                token_count, start_char_offset, end_char_offset, modality, content_hash, metadata
            ) VALUES ($1, $2, $3, $4, 0, 'shared child', 2, 0, 12, 'text', 'shared-child-hash', '{}'::jsonb)
            """,
            child_id,
            source_parent_id,
            source_id,
            tenant_id,
        )
        await conn.execute(
            """
            INSERT INTO rag_chunk_occurrences (
                id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                index_in_document, index_in_parent, chunker_version, metadata
            ) VALUES ($1, $2, 'occurrence-only-proof', $3, $4, $5, 0, 0, 'chunker/v1', '{}'::jsonb)
            """,
            occurrence_id,
            tenant_id,
            target_id,
            target_parent_id,
            child_id,
        )

        assert await _document_has_chunks(conn=conn, tenant_id=tenant_id, document_id=target_id)
        legacy_child_count = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_child_chunks WHERE tenant_id = $1 AND document_id = $2",
            tenant_id,
            target_id,
        )
        assert legacy_child_count == 0
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_insert_chunks_refetches_conflicting_child_id(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-repeat")
    document_id = uuid4()
    parent_a = ParentChunk(
        id=uuid4(),
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_document=0,
        text="A",
    )
    parent_b = ParentChunk(
        id=uuid4(),
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_document=1,
        text="B",
    )
    content_hash = "same-derived-content-hash"
    child_a = ChildChunk(
        id=uuid4(),
        parent_id=parent_a.id,
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_parent=0,
        text="same text",
        content_hash=content_hash,
        metadata={"obsidian": {"source_hash": "source-hash"}},
    )
    child_b_original_id = uuid4()
    child_b = ChildChunk(
        id=child_b_original_id,
        parent_id=parent_b.id,
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_parent=0,
        text="same text",
        content_hash=content_hash,
        metadata={"obsidian": {"source_hash": "source-hash"}},
    )
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                identity_contract, file_name, file_path, collection, title, tags,
                ingestion_status, metadata
            ) VALUES (
                $1, $2, 'doc-hash', 'source-repeat', 'synthetic', 'synthetic://repeat',
                'identity/v1', 'repeat.md', 'synthetic://repeat', 'obsidian', 'Repeat',
                ARRAY[]::text[], 'completed', '{}'::jsonb
            )
            """,
            document_id,
            tenant_id,
        )

        await _insert_chunks(
            conn,
            [parent_a, parent_b],
            [child_a, child_b],
            tenant_id,
            "vault-1",
            "Repeated.md",
            "source-id",
        )
        child_rows = await conn.fetch(
            "SELECT id::text FROM rag_child_chunks WHERE tenant_id = $1 ORDER BY id::text",
            tenant_id,
        )
        occurrence_rows = await conn.fetch(
            """
            SELECT chunk_id::text, parent_id::text
            FROM rag_chunk_occurrences
            WHERE tenant_id = $1 AND document_id = $2
            ORDER BY parent_id::text
            """,
            tenant_id,
            document_id,
        )

        assert len(child_rows) == 1
        physical_child_id = child_rows[0]["id"]
        assert str(child_b.id) == physical_child_id
        assert child_b.id != child_b_original_id
        assert [row["chunk_id"] for row in occurrence_rows] == [
            physical_child_id,
            physical_child_id,
        ]
        assert len({row["parent_id"] for row in occurrence_rows}) == 2
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_insert_chunks_refetches_after_concurrent_conflict_commit(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-mvcc-child")
    document_id = uuid4()
    committed_parent_id = uuid4()
    pending_child_id = uuid4()
    contender_parent = ParentChunk(
        id=uuid4(),
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_document=1,
        text="contender parent",
    )
    contender_original_child_id = uuid4()
    content_hash = "mvcc-shared-child-content"
    contender_child = ChildChunk(
        id=contender_original_child_id,
        parent_id=contender_parent.id,
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_parent=0,
        text="same concurrent text",
        content_hash=content_hash,
        metadata={"obsidian": {"source_hash": "source-hash"}},
    )
    setup_conn = await asyncpg.connect(dsn)
    holder_conn = await asyncpg.connect(dsn)
    contender_conn = await asyncpg.connect(dsn)
    contender_tx: asyncpg.Transaction | None = None
    try:
        async with setup_conn.transaction():
            await setup_conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            await setup_conn.execute(
                """
                INSERT INTO rag_documents (
                    id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                    identity_contract, file_name, file_path, collection, title, tags,
                    ingestion_status, metadata
                ) VALUES (
                    $1, $2, 'mvcc-doc-hash', 'source-mvcc', 'synthetic', 'synthetic://mvcc',
                    'identity/v1', 'mvcc.md', 'synthetic://mvcc', 'obsidian', 'MVCC',
                    ARRAY[]::text[], 'completed', '{}'::jsonb
                )
                """,
                document_id,
                tenant_id,
            )
            await setup_conn.execute(
                """
                INSERT INTO rag_parent_chunks (
                    id, document_id, tenant_id, index_in_document, text, token_count, metadata
                ) VALUES ($1, $2, $3, 0, 'committed parent', 2, '{}'::jsonb)
                """,
                committed_parent_id,
                document_id,
                tenant_id,
            )

        holder_tx = holder_conn.transaction()
        await holder_tx.start()
        await holder_conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await holder_conn.execute(
            """
            INSERT INTO rag_child_chunks (
                id, parent_id, document_id, tenant_id, index_in_parent, text,
                token_count, start_char_offset, end_char_offset, modality, content_hash, metadata
            ) VALUES ($1, $2, $3, $4, 0, 'same concurrent text', 3, 0, 20, 'text', $5, '{}'::jsonb)
            """,
            pending_child_id,
            committed_parent_id,
            document_id,
            tenant_id,
            content_hash,
        )

        contender_tx = contender_conn.transaction()
        await contender_tx.start()
        await contender_conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        task = asyncio.create_task(
            _insert_chunks(
                contender_conn,
                [contender_parent],
                [contender_child],
                tenant_id,
                "vault-1",
                "Concurrent.md",
                "source-id",
            )
        )
        await asyncio.sleep(0.2)
        assert not task.done()

        await holder_tx.commit()
        await task

        occurrence = await contender_conn.fetchrow(
            """
            SELECT chunk_id, parent_id
            FROM rag_chunk_occurrences
            WHERE tenant_id = $1 AND document_id = $2
            """,
            tenant_id,
            document_id,
        )
        assert occurrence is not None
        assert occurrence["chunk_id"] == pending_child_id
        assert occurrence["parent_id"] == contender_parent.id
        assert contender_child.id == pending_child_id
        assert contender_child.id != contender_original_child_id
    finally:
        if contender_tx is not None:
            try:
                await contender_tx.rollback()
            except asyncpg.InterfaceError:
                pass
        await setup_conn.close()
        await holder_conn.close()
        await contender_conn.close()
        cleanup_conn = await asyncpg.connect(dsn)
        try:
            async with cleanup_conn.transaction():
                await cleanup_conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                )
                await cleanup_conn.execute(
                    "DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id
                )
                await cleanup_conn.execute(
                    "DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id
                )
                await cleanup_conn.execute(
                    "DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id
                )
                await cleanup_conn.execute(
                    "DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id
                )
        finally:
            await cleanup_conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_parallel_same_note_sync_is_idempotent(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-parallel-same-note")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Parallel Same Note Vault"
    note_path = "Projects/Same.md"
    note_text = "# Same\nIdentical concurrent import body"

    def request_for(run_id: str) -> ObsidianSyncRequest:
        parsed = _parsed(
            note_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path=note_path,
            run_id=run_id,
        )
        return ObsidianSyncRequest(
            tenant_id=tenant_id,
            vault_id=vault_id,
            vault_name=vault_name,
            manifest=ObsidianVaultSnapshotManifest(
                schema_version="obsidian-vault-snapshot/v1",
                vault_id=vault_id,
                vault_name=vault_name,
                source_kind="synthetic",
                snapshot_id=run_id,
                files=[ObsidianSnapshotFile(path=note_path, size_bytes=1, sha256=run_id)],
                total_files=1,
                total_size_bytes=1,
            ),
            notes=[
                ObsidianSyncNote(
                    path=note_path,
                    parsed=parsed,
                )
            ],
            import_run_id=run_id,
            collection="obsidian-review",
        )

    pool = await asyncpg.create_pool(dsn, min_size=2, max_size=2)
    try:
        service = ObsidianSyncService(pool=pool, config=RAGConfig(_env_file=None))  # type: ignore[call-arg]
        result_a, result_b = await asyncio.gather(
            service.sync(request_for("same-a")),
            service.sync(request_for("same-b")),
        )
        async with TenantScopedPool(pool, tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    COUNT(DISTINCT d.id) AS documents,
                    COUNT(DISTINCT ds.source_id) AS sources,
                    COUNT(DISTINCT p.id) AS parents,
                    COUNT(DISTINCT c.id) AS children,
                    COUNT(DISTINCT o.id) AS occurrences
                FROM rag_documents d
                LEFT JOIN rag_document_sources ds
                  ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
                LEFT JOIN rag_parent_chunks p
                  ON p.tenant_id = d.tenant_id AND p.document_id = d.id
                LEFT JOIN rag_child_chunks c
                  ON c.tenant_id = d.tenant_id AND c.document_id = d.id
                LEFT JOIN rag_chunk_occurrences o
                  ON o.tenant_id = d.tenant_id AND o.document_id = d.id
                WHERE d.tenant_id = $1
                """,
                tenant_id,
            )

        assert result_a.errors == []
        assert result_b.errors == []
        assert sorted([result_a.notes, result_b.notes]) == [0, 1]
        assert row is not None
        assert dict(row) == {
            "documents": 1,
            "sources": 1,
            "parents": 1,
            "children": 1,
            "occurrences": 1,
        }
    finally:
        await pool.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_parallel_same_content_syncs_record_both_sources(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-parallel")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Parallel Vault"
    note_text = "# Shared\nSame content"
    parsed_a = _parsed(
        note_text,
        vault_id=vault_id,
        vault_name=vault_name,
        note_path="Alpha.md",
        run_id="a",
    )
    parsed_b = _parsed(
        note_text,
        vault_id=vault_id,
        vault_name=vault_name,
        note_path="Beta.md",
        run_id="b",
    )
    pool = await asyncpg.create_pool(dsn, min_size=2, max_size=2)
    try:
        service = ObsidianSyncService(pool=pool, config=RAGConfig(_env_file=None))  # type: ignore[call-arg]
        result_a, result_b = await asyncio.gather(
            service.sync(
                ObsidianSyncRequest(
                    tenant_id=tenant_id,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    manifest=ObsidianVaultSnapshotManifest(
                        schema_version="obsidian-vault-snapshot/v1",
                        vault_id=vault_id,
                        vault_name=vault_name,
                        source_kind="synthetic",
                        snapshot_id="parallel-a",
                        files=[ObsidianSnapshotFile(path="Alpha.md", size_bytes=1, sha256="a")],
                        total_files=1,
                        total_size_bytes=1,
                    ),
                    notes=[ObsidianSyncNote(path="Alpha.md", parsed=parsed_a)],
                    import_run_id="parallel-a",
                    collection="obsidian-a",
                )
            ),
            service.sync(
                ObsidianSyncRequest(
                    tenant_id=tenant_id,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    manifest=ObsidianVaultSnapshotManifest(
                        schema_version="obsidian-vault-snapshot/v1",
                        vault_id=vault_id,
                        vault_name=vault_name,
                        source_kind="synthetic",
                        snapshot_id="parallel-b",
                        files=[ObsidianSnapshotFile(path="Beta.md", size_bytes=1, sha256="b")],
                        total_files=1,
                        total_size_bytes=1,
                    ),
                    notes=[ObsidianSyncNote(path="Beta.md", parsed=parsed_b)],
                    import_run_id="parallel-b",
                    collection="obsidian-b",
                )
            ),
        )
        async with TenantScopedPool(pool, tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT d.id::text AS document_id, ds.metadata #>> '{obsidian,note_path}' AS note_path
                FROM rag_documents d
                JOIN rag_document_sources ds ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
                WHERE d.tenant_id = $1 AND d.hash_sha256 = $2
                ORDER BY note_path
                """,
                tenant_id,
                str(parsed_a.metadata["obsidian"]["source_hash"]),
            )
            collections = await conn.fetch(
                """
                SELECT collection
                FROM rag_document_collections
                WHERE tenant_id = $1
                ORDER BY collection
                """,
                tenant_id,
            )
            counts = await conn.fetchrow(
                """
                SELECT
                    COUNT(DISTINCT d.id) AS documents,
                    COUNT(DISTINCT ds.source_id) AS sources,
                    COUNT(DISTINCT p.id) AS parents,
                    COUNT(DISTINCT c.id) AS children,
                    COUNT(DISTINCT o.id) AS occurrences
                FROM rag_documents d
                LEFT JOIN rag_document_sources ds
                  ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
                LEFT JOIN rag_parent_chunks p
                  ON p.tenant_id = d.tenant_id AND p.document_id = d.id
                LEFT JOIN rag_child_chunks c
                  ON c.tenant_id = d.tenant_id AND c.document_id = d.id
                LEFT JOIN rag_chunk_occurrences o
                  ON o.tenant_id = d.tenant_id AND o.document_id = d.id
                WHERE d.tenant_id = $1
                """,
                tenant_id,
            )

        assert result_a.errors == []
        assert result_b.errors == []
        assert {result_a.notes, result_b.notes} <= {0, 1}
        assert [row["note_path"] for row in rows] == ["Alpha.md", "Beta.md"]
        assert len({row["document_id"] for row in rows}) == 1
        assert [row["collection"] for row in collections] == [
            "obsidian-a",
            "obsidian-b",
        ]
        assert counts is not None
        assert dict(counts) == {
            "documents": 1,
            "sources": 2,
            "parents": 1,
            "children": 1,
            "occurrences": 1,
        }
    finally:
        await pool.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_parallel_swapped_content_syncs_do_not_deadlock(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-swapped")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Swapped Concurrent Vault"

    def request_for(run_id: str, alpha_text: str, beta_text: str) -> ObsidianSyncRequest:
        alpha = _parsed(
            alpha_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Alpha.md",
            run_id=run_id,
        )
        beta = _parsed(
            beta_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Beta.md",
            run_id=run_id,
        )
        return ObsidianSyncRequest(
            tenant_id=tenant_id,
            vault_id=vault_id,
            vault_name=vault_name,
            manifest=ObsidianVaultSnapshotManifest(
                schema_version="obsidian-vault-snapshot/v1",
                vault_id=vault_id,
                vault_name=vault_name,
                source_kind="synthetic",
                snapshot_id=run_id,
                files=[
                    ObsidianSnapshotFile(path="Projects/Alpha.md", size_bytes=1, sha256=run_id),
                    ObsidianSnapshotFile(path="Projects/Beta.md", size_bytes=1, sha256=run_id),
                ],
                total_files=2,
                total_size_bytes=2,
            ),
            notes=[
                ObsidianSyncNote(path="Projects/Alpha.md", parsed=alpha),
                ObsidianSyncNote(path="Projects/Beta.md", parsed=beta),
            ],
            import_run_id=run_id,
            collection="obsidian-swapped",
        )

    pool = await asyncpg.create_pool(dsn, min_size=2, max_size=2)
    try:
        service = ObsidianSyncService(pool=pool, config=RAGConfig(_env_file=None))  # type: ignore[call-arg]
        result_a, result_b = await asyncio.wait_for(
            asyncio.gather(
                service.sync(
                    request_for(
                        "swapped-a",
                        "Shared content body A",
                        "Shared content body B",
                    )
                ),
                service.sync(
                    request_for(
                        "swapped-b",
                        "Shared content body B",
                        "Shared content body A",
                    )
                ),
            ),
            timeout=10,
        )
        async with TenantScopedPool(pool, tenant_id).acquire() as conn:
            current_sources = await conn.fetch(
                """
                SELECT
                    ds.metadata #>> '{obsidian,note_path}' AS note_path,
                    ds.metadata #>> '{obsidian,source_hash}' AS source_hash,
                    d.id::text AS document_id
                FROM rag_document_sources ds
                JOIN rag_documents d ON d.tenant_id = ds.tenant_id AND d.id = ds.document_id
                WHERE ds.tenant_id = $1
                  AND COALESCE(ds.metadata #>> '{obsidian,stale}', 'false') = 'false'
                ORDER BY note_path
                """,
                tenant_id,
            )
            counts = await conn.fetchrow(
                """
                SELECT
                    COUNT(DISTINCT d.id) AS documents,
                    COUNT(DISTINCT ds.source_id) AS sources,
                    COUNT(DISTINCT p.id) AS parents,
                    COUNT(DISTINCT c.id) AS children,
                    COUNT(DISTINCT o.id) AS occurrences
                FROM rag_documents d
                LEFT JOIN rag_document_sources ds
                  ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
                LEFT JOIN rag_parent_chunks p
                  ON p.tenant_id = d.tenant_id AND p.document_id = d.id
                LEFT JOIN rag_child_chunks c
                  ON c.tenant_id = d.tenant_id AND c.document_id = d.id
                LEFT JOIN rag_chunk_occurrences o
                  ON o.tenant_id = d.tenant_id AND o.document_id = d.id
                WHERE d.tenant_id = $1
                """,
                tenant_id,
            )

        assert result_a.errors == []
        assert result_b.errors == []
        assert counts is not None
        assert dict(counts) == {
            "documents": 2,
            "sources": 2,
            "parents": 2,
            "children": 2,
            "occurrences": 2,
        }
        assert [row["note_path"] for row in current_sources] == [
            "Projects/Alpha.md",
            "Projects/Beta.md",
        ]
        assert len({row["document_id"] for row in current_sources}) == 2
    finally:
        await pool.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_graph_uses_only_current_synced_generation_for_occurrence_evidence(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Synthetic Vault"
    old_alpha = "---\ntags: [old]\n---\n# Alpha\nLinks to [[Beta]]."
    new_alpha = "---\ntags: [new]\n---\n# Alpha\nLinks to [[Beta]]."
    beta_text = "# Beta"
    old_run = "old-generation"
    new_run = "new-generation"
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        manifest = _manifest(vault_id=vault_id, vault_name=vault_name)
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[
                    ObsidianSyncNote(
                        path="Projects/Alpha.md",
                        parsed=_parsed(
                            old_alpha,
                            vault_id=vault_id,
                            vault_name=vault_name,
                            note_path="Projects/Alpha.md",
                            run_id=old_run,
                        ),
                    ),
                    ObsidianSyncNote(
                        path="Projects/Beta.md",
                        parsed=_parsed(
                            beta_text,
                            vault_id=vault_id,
                            vault_name=vault_name,
                            note_path="Projects/Beta.md",
                            run_id=old_run,
                        ),
                    ),
                ],
                import_run_id=old_run,
            )
        )
        current_alpha = _parsed(
            new_alpha,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Alpha.md",
            run_id=new_run,
        )
        current_beta = _parsed(
            beta_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Beta.md",
            run_id=new_run,
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[
                    ObsidianSyncNote(path="Projects/Alpha.md", parsed=current_alpha),
                    ObsidianSyncNote(path="Projects/Beta.md", parsed=current_beta),
                ],
                import_run_id=new_run,
            )
        )
        document_ids = await _obsidian_document_ids_by_path(
            pool,
            tenant_id=tenant_id,
            vault_id=vault_id,
            source_hashes_by_path={
                "Projects/Alpha.md": str(current_alpha.metadata["obsidian"]["source_hash"]),
                "Projects/Beta.md": str(current_beta.metadata["obsidian"]["source_hash"]),
            },
        )
        materializer = ObsidianGraphMaterializer(pool=pool, config=config)
        result = await materializer.materialize_notes(
            [
                ObsidianGraphNote(
                    tenant_id=tenant_id,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    note_path="Projects/Alpha.md",
                    document_id=document_ids["Projects/Alpha.md"],
                    metadata=current_alpha.metadata["obsidian"],
                ),
                ObsidianGraphNote(
                    tenant_id=tenant_id,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    note_path="Projects/Beta.md",
                    document_id=document_ids["Projects/Beta.md"],
                    metadata=current_beta.metadata["obsidian"],
                ),
            ]
        )
        evidence_rows = await conn.fetch(
            """
            SELECT e.evidence_id, e.occurrence_id::text AS occurrence_id,
                   o.metadata #>> '{obsidian,source_hash}' AS occurrence_source_hash,
                   o.chunker_version,
                   c.metadata #>> '{obsidian,source_hash}' AS chunk_source_hash
            FROM rag_evidence_links e
            JOIN rag_chunk_occurrences o ON o.tenant_id = e.tenant_id AND o.id = e.occurrence_id
            JOIN rag_child_chunks c ON c.tenant_id = e.tenant_id AND c.id = e.chunk_id
            WHERE e.tenant_id = $1
              AND e.owner_type = 'relation'
              AND e.metadata #>> '{obsidian,evidence_schema_version}' = 'obsidian-relation-evidence-link/v1'
            """,
            tenant_id,
        )
        relation_rows = await conn.fetch(
            """
            SELECT id::text AS id, metadata #>> '{obsidian,stale}' AS stale
            FROM rag_relations
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,vault_id}' = $2
            """,
            tenant_id,
            vault_id,
        )
        current_source_hash = current_alpha.metadata["obsidian"]["source_hash"]
        assert result.resolved_links == 1
        assert document_ids["Projects/Alpha.md"] != document_ids["Projects/Beta.md"]
        assert len(evidence_rows) == 1
        assert evidence_rows[0]["occurrence_source_hash"] == current_source_hash
        assert evidence_rows[0]["chunk_source_hash"] == current_source_hash
        assert evidence_rows[0]["chunker_version"] == "chunker/v1"
        assert sum(1 for row in relation_rows if row["stale"] != "true") == 1
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_stale_relations_are_hidden_by_live_sql_readers(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-stale")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Synthetic Vault"
    run_id = "stale-readers"
    alpha = _parsed(
        "# Alpha\nLinks to [[Beta]].",
        vault_id=vault_id,
        vault_name=vault_name,
        note_path="Projects/Alpha.md",
        run_id=run_id,
    )
    beta = _parsed(
        "# Beta",
        vault_id=vault_id,
        vault_name=vault_name,
        note_path="Projects/Beta.md",
        run_id=run_id,
    )
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        sync_result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(vault_id=vault_id, vault_name=vault_name),
                notes=[
                    ObsidianSyncNote(path="Projects/Alpha.md", parsed=alpha),
                    ObsidianSyncNote(path="Projects/Beta.md", parsed=beta),
                ],
                import_run_id=run_id,
            )
        )
        document_ids = await _obsidian_document_ids_by_path(
            pool,
            tenant_id=tenant_id,
            vault_id=vault_id,
            source_hashes_by_path={
                "Projects/Alpha.md": str(alpha.metadata["obsidian"]["source_hash"]),
                "Projects/Beta.md": str(beta.metadata["obsidian"]["source_hash"]),
            },
        )
        materializer = ObsidianGraphMaterializer(pool=pool, config=config)
        materialized_notes = [
            ObsidianGraphNote(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                note_path="Projects/Alpha.md",
                document_id=document_ids["Projects/Alpha.md"],
                metadata=alpha.metadata["obsidian"],
            ),
            ObsidianGraphNote(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                note_path="Projects/Beta.md",
                document_id=document_ids["Projects/Beta.md"],
                metadata=beta.metadata["obsidian"],
            ),
        ]
        await materializer.materialize_notes(materialized_notes)
        active_relation_rows = await conn.fetch(
            """
            SELECT id::text AS id,
                   subject_entity_id::text AS subject_entity_id,
                   document_id::text AS document_id,
                   metadata #>> '{obsidian,stale}' AS stale
            FROM rag_relations
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,vault_id}' = $2
            ORDER BY id::text
            """,
            tenant_id,
            vault_id,
        )
        assert len(active_relation_rows) == 1
        assert active_relation_rows[0]["stale"] != "true"
        active_graph_edges = await SQLGraphStoreAdapter(pool).neighborhood(
            active_relation_rows[0]["subject_entity_id"],
            tenant_id=tenant_id,
            radius=1,
            limit=10,
        )
        active_wiki_snapshot = await AsyncPGWikiExportSnapshotRepository(pool=pool).load_snapshot(
            tenant_id, "obsidian"
        )
        assert [edge.edge_id for edge in active_graph_edges] == [active_relation_rows[0]["id"]]
        assert [relation.relation_id for relation in active_wiki_snapshot.relations] == [
            active_relation_rows[0]["id"]
        ]

        tenant_b = f"{tenant_id}-b"
        beta_b = _parsed(
            "# Beta",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Beta.md",
            run_id=f"{run_id}-tenant-b",
        )
        alpha_b = _parsed(
            "# Alpha\nLinks to [[Beta]].",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Alpha.md",
            run_id=f"{run_id}-tenant-b",
        )
        tenant_b_sync = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_b,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=_manifest(vault_id=vault_id, vault_name=vault_name),
                notes=[
                    ObsidianSyncNote(path="Projects/Alpha.md", parsed=alpha_b),
                    ObsidianSyncNote(path="Projects/Beta.md", parsed=beta_b),
                ],
                import_run_id=f"{run_id}-tenant-b",
            )
        )
        tenant_b_document_ids = await _obsidian_document_ids_by_path(
            pool,
            tenant_id=tenant_b,
            vault_id=vault_id,
            source_hashes_by_path={
                "Projects/Alpha.md": str(alpha_b.metadata["obsidian"]["source_hash"]),
                "Projects/Beta.md": str(beta_b.metadata["obsidian"]["source_hash"]),
            },
        )
        await materializer.materialize_notes(
            [
                ObsidianGraphNote(
                    tenant_id=tenant_b,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    note_path="Projects/Alpha.md",
                    document_id=tenant_b_document_ids["Projects/Alpha.md"],
                    metadata=alpha_b.metadata["obsidian"],
                ),
                ObsidianGraphNote(
                    tenant_id=tenant_b,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    note_path="Projects/Beta.md",
                    document_id=tenant_b_document_ids["Projects/Beta.md"],
                    metadata=beta_b.metadata["obsidian"],
                ),
            ]
        )
        tenant_b_relation_rows = await conn.fetch(
            """
            SELECT id::text AS id,
                   subject_entity_id::text AS subject_entity_id,
                   metadata #>> '{obsidian,stale}' AS stale
            FROM rag_relations
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,vault_id}' = $2
              AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
            ORDER BY id::text
            """,
            tenant_b,
            vault_id,
        )
        assert tenant_b_sync.stale_note_paths == []
        assert len(tenant_b_relation_rows) == 1
        assert tenant_b_relation_rows[0]["stale"] != "true"
        tenant_b_graph_edges_before_stale = await SQLGraphStoreAdapter(pool).neighborhood(
            tenant_b_relation_rows[0]["subject_entity_id"],
            tenant_id=tenant_b,
            radius=1,
            limit=10,
        )
        tenant_b_wiki_before_stale = await AsyncPGWikiExportSnapshotRepository(
            pool=pool
        ).load_snapshot(tenant_b, "obsidian")
        assert [edge.edge_id for edge in tenant_b_graph_edges_before_stale] == [
            tenant_b_relation_rows[0]["id"]
        ]
        assert [relation.relation_id for relation in tenant_b_wiki_before_stale.relations] == [
            tenant_b_relation_rows[0]["id"]
        ]

        stale_sync = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="synthetic-stale-readers",
                    files=[
                        ObsidianSnapshotFile(path="Projects/Beta.md", size_bytes=1, sha256="beta")
                    ],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[ObsidianSyncNote(path="Projects/Beta.md", parsed=beta)],
                import_run_id="stale-readers-delete-alpha",
            )
        )
        assert sync_result.stale_note_paths == []
        assert stale_sync.stale_note_paths == ["Projects/Alpha.md"]

        await materializer.materialize_notes(
            [],
            stale_note_paths=set(stale_sync.stale_note_paths),
            tenant_id=tenant_id,
            vault_id=vault_id,
        )
        relation_rows = await conn.fetch(
            """
            SELECT id::text AS id,
                   subject_entity_id::text AS subject_entity_id,
                   document_id::text AS document_id,
                   metadata #>> '{obsidian,stale}' AS stale
            FROM rag_relations
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,vault_id}' = $2
            ORDER BY id::text
            """,
            tenant_id,
            vault_id,
        )
        assert len(relation_rows) == 1
        assert relation_rows[0]["stale"] == "true"

        graph_edges = await SQLGraphStoreAdapter(pool).neighborhood(
            relation_rows[0]["subject_entity_id"],
            tenant_id=tenant_id,
            radius=1,
            limit=10,
        )
        wiki_snapshot = await AsyncPGWikiExportSnapshotRepository(pool=pool).load_snapshot(
            tenant_id, "obsidian"
        )
        tenant_b_wiki_snapshot = await AsyncPGWikiExportSnapshotRepository(pool=pool).load_snapshot(
            tenant_b, "obsidian"
        )

        assert graph_edges == []
        assert relation_rows[0]["id"] not in {
            relation.relation_id for relation in wiki_snapshot.relations
        }
        assert [relation.relation_id for relation in tenant_b_wiki_snapshot.relations] == [
            tenant_b_relation_rows[0]["id"]
        ]
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_reuses_regular_file_document_without_overwrite(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-regular")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Regular Source Vault"
    note_text = "# Shared\nSame content"
    source_hash = hashlib.sha256(note_text.encode("utf-8")).hexdigest()
    document_id = uuid4()
    parent_id = uuid4()
    child_id = uuid4()
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                identity_contract, file_name, file_path, collection, title, tags,
                ingestion_status, metadata
            ) VALUES (
                $1, $2, $3, 'regular-file-source', 'file', 'file:///docs/shared.md',
                'identity/v1', 'shared.md', '/docs/shared.md', 'general', 'Shared File',
                ARRAY['regular']::text[], 'completed', $4::jsonb
            )
            """,
            document_id,
            tenant_id,
            source_hash,
            json.dumps({"source": "regular-file"}),
        )
        await conn.execute(
            """
            INSERT INTO rag_document_sources (
                tenant_id, document_id, source_id, source_kind, canonical_source,
                file_name, file_path, metadata
            ) VALUES ($1, $2, 'regular-file-source', 'file', 'file:///docs/shared.md',
                      'shared.md', '/docs/shared.md', $3::jsonb)
            """,
            tenant_id,
            document_id,
            json.dumps({"source": "regular-file", "stale": False}),
        )
        await conn.execute(
            """
            INSERT INTO rag_parent_chunks (
                id, document_id, tenant_id, index_in_document, text, token_count, metadata
            ) VALUES ($1, $2, $3, 0, $4, 3, $5::jsonb)
            """,
            parent_id,
            document_id,
            tenant_id,
            note_text,
            json.dumps({"source": "regular-file"}),
        )
        await conn.execute(
            """
            INSERT INTO rag_child_chunks (
                id, parent_id, document_id, tenant_id, index_in_parent, text,
                token_count, start_char_offset, end_char_offset, modality, content_hash, metadata
            ) VALUES ($1, $2, $3, $4, 0, $5, 3, 0, $6, 'text', $7, $8::jsonb)
            """,
            child_id,
            parent_id,
            document_id,
            tenant_id,
            note_text,
            len(note_text),
            f"regular-{source_hash}",
            json.dumps({"source": "regular-file"}),
        )
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        parsed = _parsed(
            note_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Projects/Alpha.md",
            run_id="regular-reuse",
        )

        result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="regular-reuse",
                    files=[
                        ObsidianSnapshotFile(path="Projects/Alpha.md", size_bytes=1, sha256="a")
                    ],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[ObsidianSyncNote(path="Projects/Alpha.md", parsed=parsed)],
                import_run_id="regular-reuse",
                collection="obsidian-notes",
            )
        )
        doc_row = await conn.fetchrow(
            """
            SELECT file_name, file_path, collection, title, tags, metadata, hash_sha256
            FROM rag_documents WHERE tenant_id = $1 AND id = $2
            """,
            tenant_id,
            document_id,
        )
        child_row = await conn.fetchrow(
            """
            SELECT metadata, content_hash FROM rag_child_chunks
            WHERE tenant_id = $1 AND id = $2
            """,
            tenant_id,
            child_id,
        )
        source_rows = await conn.fetch(
            """
            SELECT source_kind, metadata #>> '{obsidian,note_path}' AS note_path
            FROM rag_document_sources
            WHERE tenant_id = $1 AND document_id = $2
            ORDER BY source_kind
            """,
            tenant_id,
            document_id,
        )
        evidence_source_uris = await conn.fetchval(
            """
            SELECT source_uris
            FROM rag_retrieval_occurrences
            WHERE tenant_id = $1 AND document_id = $2 AND child_id = $3
            """,
            tenant_id,
            document_id,
            child_id,
        )
        wiki_snapshot = await AsyncPGWikiExportSnapshotRepository(pool=pool).load_snapshot(
            tenant_id, "obsidian-notes"
        )

        assert result.notes == 0
        assert result.skipped_notes == 1
        assert doc_row["file_name"] == "shared.md"
        assert doc_row["file_path"] == "/docs/shared.md"
        assert doc_row["collection"] == "general"
        assert doc_row["title"] == "Shared File"
        assert list(doc_row["tags"]) == ["regular"]
        assert json.loads(doc_row["metadata"]) == {"source": "regular-file"}
        assert doc_row["hash_sha256"] == source_hash
        assert json.loads(child_row["metadata"]) == {"source": "regular-file"}
        assert child_row["content_hash"] == f"regular-{source_hash}"
        assert {(row["source_kind"], row["note_path"]) for row in source_rows} == {
            ("file", None),
            ("url", "Projects/Alpha.md"),
        }
        assert set(evidence_source_uris) == {
            "file:///docs/shared.md",
            f"obsidian://{vault_id}/Projects/Alpha.md",
        }
        assert len(wiki_snapshot.documents) == 1
        assert set(wiki_snapshot.documents[0].source_uris) == {
            "file:///docs/shared.md",
            f"obsidian://{vault_id}/Projects/Alpha.md",
        }
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_cross_vault_source_keeps_shared_document_active(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-crossvault")
    vault_a = f"vault-a-{uuid4()}"
    vault_b = f"vault-b-{uuid4()}"
    vault_name = "ID46 Cross Vault"
    note_text = "# Shared\nSame content"
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        alpha = _parsed(
            note_text,
            vault_id=vault_a,
            vault_name=vault_name,
            note_path="Alpha.md",
            run_id="a",
        )
        beta = _parsed(
            note_text,
            vault_id=vault_b,
            vault_name=vault_name,
            note_path="Beta.md",
            run_id="b",
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_a,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_a,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="a",
                    files=[ObsidianSnapshotFile(path="Alpha.md", size_bytes=1, sha256="a")],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=alpha)],
                import_run_id="a",
            )
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_b,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_b,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="b",
                    files=[ObsidianSnapshotFile(path="Beta.md", size_bytes=1, sha256="b")],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[ObsidianSyncNote(path="Beta.md", parsed=beta)],
                import_run_id="b",
            )
        )
        stale = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_a,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_a,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="a-empty",
                    files=[],
                    total_files=0,
                    total_size_bytes=0,
                ),
                notes=[],
                import_run_id="a-empty",
            )
        )
        doc_row = await conn.fetchrow(
            """
            SELECT d.metadata #>> '{obsidian,stale}' AS document_stale,
                   COUNT(*) FILTER (WHERE ds.metadata #>> '{obsidian,stale}' = 'true') AS stale_sources,
                   COUNT(*) FILTER (WHERE COALESCE(ds.metadata #>> '{obsidian,stale}', 'false') != 'true') AS active_sources
            FROM rag_documents d
            JOIN rag_document_sources ds ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
            WHERE d.tenant_id = $1
            GROUP BY d.id, d.metadata
            """,
            tenant_id,
        )
        child_stale = await conn.fetchval(
            "SELECT metadata #>> '{obsidian,stale}' FROM rag_child_chunks WHERE tenant_id = $1",
            tenant_id,
        )

        assert stale.stale_note_paths == ["Alpha.md"]
        assert doc_row["document_stale"] != "true"
        assert doc_row["stale_sources"] == 1
        assert doc_row["active_sources"] == 1
        assert child_stale != "true"
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_full_removal_marks_document_after_last_source_inactive(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-fullremove")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Full Remove Vault"
    note_text = "# Shared\nSame content"
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        alpha = _parsed(
            note_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Alpha.md",
            run_id="r",
        )
        beta = _parsed(
            note_text,
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Beta.md",
            run_id="r",
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="both",
                    files=[
                        ObsidianSnapshotFile(path="Alpha.md", size_bytes=1, sha256="a"),
                        ObsidianSnapshotFile(path="Beta.md", size_bytes=1, sha256="b"),
                    ],
                    total_files=2,
                    total_size_bytes=2,
                ),
                notes=[
                    ObsidianSyncNote(path="Alpha.md", parsed=alpha),
                    ObsidianSyncNote(path="Beta.md", parsed=beta),
                ],
                import_run_id="both",
            )
        )
        first = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="beta-only",
                    files=[ObsidianSnapshotFile(path="Beta.md", size_bytes=1, sha256="b")],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[ObsidianSyncNote(path="Beta.md", parsed=beta)],
                import_run_id="beta-only",
            )
        )
        second = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="empty",
                    files=[],
                    total_files=0,
                    total_size_bytes=0,
                ),
                notes=[],
                import_run_id="empty",
            )
        )
        row = await conn.fetchrow(
            """
            SELECT d.metadata #>> '{obsidian,stale}' AS document_stale,
                   c.metadata #>> '{obsidian,stale}' AS chunk_stale,
                   COUNT(*) FILTER (WHERE ds.metadata #>> '{obsidian,stale}' = 'true') AS stale_sources
            FROM rag_documents d
            JOIN rag_child_chunks c ON c.tenant_id = d.tenant_id AND c.document_id = d.id
            JOIN rag_document_sources ds ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
            WHERE d.tenant_id = $1
            GROUP BY d.id, d.metadata, c.metadata
            """,
            tenant_id,
        )

        assert first.stale_note_paths == ["Alpha.md"]
        assert second.stale_note_paths == ["Beta.md"]
        assert row["document_stale"] == "true"
        assert row["chunk_stale"] == "true"
        assert row["stale_sources"] == 2
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_changed_path_supersedes_old_source_and_lookup_ignores_stale(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-change")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Changed Path Vault"
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        original = _parsed(
            "# Alpha\nOriginal",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Alpha.md",
            run_id="old",
        )
        changed = _parsed(
            "# Alpha\nChanged",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Alpha.md",
            run_id="new",
        )
        manifest = ObsidianVaultSnapshotManifest(
            schema_version="obsidian-vault-snapshot/v1",
            vault_id=vault_id,
            vault_name=vault_name,
            source_kind="synthetic",
            snapshot_id="change",
            files=[ObsidianSnapshotFile(path="Alpha.md", size_bytes=1, sha256="a")],
            total_files=1,
            total_size_bytes=1,
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=original)],
                import_run_id="old",
            )
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=changed)],
                import_run_id="new",
            )
        )
        rows = await conn.fetch(
            """
            SELECT ds.document_id::text, ds.metadata #>> '{obsidian,source_hash}' AS source_hash,
                   ds.metadata #>> '{obsidian,stale}' AS stale,
                   ds.metadata #>> '{obsidian,superseded_by_document_id}' AS superseded_by_document_id,
                   ds.metadata #>> '{obsidian,superseded_by_source_hash}' AS superseded_by_source_hash,
                   d.metadata #>> '{obsidian,source_hash}' AS document_source_hash,
                   d.metadata #>> '{obsidian,stale}' AS document_stale
            FROM rag_document_sources ds
            JOIN rag_documents d ON d.tenant_id = ds.tenant_id AND d.id = ds.document_id
            WHERE ds.tenant_id = $1 AND ds.metadata #>> '{obsidian,note_path}' = 'Alpha.md'
            ORDER BY stale NULLS FIRST, source_hash
            """,
            tenant_id,
        )
        with pytest.raises(ValueError, match="Unproven active Obsidian document source hash"):
            await _obsidian_document_ids_by_path(
                pool,
                tenant_id=tenant_id,
                vault_id=vault_id,
                source_hashes_by_path={
                    "Alpha.md": str(original.metadata["obsidian"]["source_hash"])
                },
            )
        new_lookup = await _obsidian_document_ids_by_path(
            pool,
            tenant_id=tenant_id,
            vault_id=vault_id,
            source_hashes_by_path={"Alpha.md": str(changed.metadata["obsidian"]["source_hash"])},
        )

        assert len(rows) == 2
        assert sum(1 for row in rows if row["stale"] == "true") == 1
        assert sum(1 for row in rows if row["stale"] != "true") == 1
        stale_row = next(row for row in rows if row["stale"] == "true")
        active_row = next(row for row in rows if row["stale"] != "true")
        assert stale_row["source_hash"] == str(original.metadata["obsidian"]["source_hash"])
        assert stale_row["document_source_hash"] == str(
            original.metadata["obsidian"]["source_hash"]
        )
        assert stale_row["document_stale"] == "true"
        assert stale_row["superseded_by_document_id"] == active_row["document_id"]
        assert stale_row["superseded_by_source_hash"] == str(
            changed.metadata["obsidian"]["source_hash"]
        )
        assert new_lookup == {"Alpha.md": UUID(active_row["document_id"])}
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_changed_path_to_existing_content_supersedes_old_source(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-change-existing")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Changed Existing Content Vault"
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        pool = _ConnPool(conn)
        service = ObsidianSyncService(pool=pool, config=config)
        original = _parsed(
            "# Alpha\nOriginal",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Alpha.md",
            run_id="old",
        )
        beta = _parsed(
            "# Beta\nShared target",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Beta.md",
            run_id="beta",
        )
        changed_to_beta = _parsed(
            "# Beta\nShared target",
            vault_id=vault_id,
            vault_name=vault_name,
            note_path="Alpha.md",
            run_id="new",
        )
        manifest = ObsidianVaultSnapshotManifest(
            schema_version="obsidian-vault-snapshot/v1",
            vault_id=vault_id,
            vault_name=vault_name,
            source_kind="synthetic",
            snapshot_id="change-existing",
            files=[
                ObsidianSnapshotFile(path="Alpha.md", size_bytes=1, sha256="a"),
                ObsidianSnapshotFile(path="Beta.md", size_bytes=1, sha256="b"),
            ],
            total_files=2,
            total_size_bytes=2,
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=original)],
                import_run_id="old",
            )
        )
        await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[ObsidianSyncNote(path="Beta.md", parsed=beta)],
                import_run_id="beta",
            )
        )
        result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=manifest,
                notes=[ObsidianSyncNote(path="Alpha.md", parsed=changed_to_beta)],
                import_run_id="new",
            )
        )
        rows = await conn.fetch(
            """
            SELECT ds.document_id::text, ds.metadata #>> '{obsidian,note_path}' AS note_path,
                   ds.metadata #>> '{obsidian,source_hash}' AS source_hash,
                   ds.metadata #>> '{obsidian,stale}' AS stale,
                   ds.metadata #>> '{obsidian,superseded_by_document_id}' AS superseded_by_document_id,
                   ds.metadata #>> '{obsidian,superseded_by_source_hash}' AS superseded_by_source_hash,
                   d.metadata #>> '{obsidian,stale}' AS document_stale,
                   d.metadata #>> '{obsidian,source_hash}' AS document_source_hash
            FROM rag_document_sources ds
            JOIN rag_documents d ON d.tenant_id = ds.tenant_id AND d.id = ds.document_id
            WHERE ds.tenant_id = $1 AND ds.metadata #>> '{obsidian,note_path}' = 'Alpha.md'
            ORDER BY stale NULLS FIRST, source_hash
            """,
            tenant_id,
        )

        assert result.notes == 0
        assert result.skipped_notes == 1
        assert len(rows) == 2
        stale_row = next(row for row in rows if row["stale"] == "true")
        active_row = next(row for row in rows if row["stale"] != "true")
        assert stale_row["source_hash"] == str(original.metadata["obsidian"]["source_hash"])
        assert stale_row["document_source_hash"] == str(
            original.metadata["obsidian"]["source_hash"]
        )
        assert stale_row["document_stale"] == "true"
        assert stale_row["superseded_by_document_id"] == active_row["document_id"]
        assert stale_row["superseded_by_source_hash"] == str(
            changed_to_beta.metadata["obsidian"]["source_hash"]
        )
        assert active_row["source_hash"] == str(changed_to_beta.metadata["obsidian"]["source_hash"])
        assert active_row["document_stale"] != "true"
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_note_savepoint_rolls_back_reuse_without_chunks_on_chunker_error(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-atomic-chunker")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Atomic Chunker Vault"
    note_text = "# Shared\nSame content"
    source_hash = hashlib.sha256(note_text.encode("utf-8")).hexdigest()
    document_id = uuid4()
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        await conn.execute(
            """
            INSERT INTO rag_documents (
                id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
                identity_contract, file_name, file_path, collection, title, tags,
                ingestion_status, metadata
            ) VALUES (
                $1, $2, $3, 'regular-file-source', 'file', 'file:///docs/shared.md',
                'identity/v1', 'shared.md', '/docs/shared.md', 'general', 'Shared File',
                ARRAY['regular']::text[], 'completed', $4::jsonb
            )
            """,
            document_id,
            tenant_id,
            source_hash,
            json.dumps({"source": "regular-file"}),
        )
        await conn.execute(
            """
            INSERT INTO rag_document_sources (
                tenant_id, document_id, source_id, source_kind, canonical_source,
                file_name, file_path, metadata
            ) VALUES ($1, $2, 'regular-file-source', 'file', 'file:///docs/shared.md',
                      'shared.md', '/docs/shared.md', $3::jsonb)
            """,
            tenant_id,
            document_id,
            json.dumps({"source": "regular-file", "stale": False}),
        )
        pool = _ConnPool(conn)
        service = ObsidianSyncService(
            pool=pool, config=config, chunker=cast(Any, _FailingChunker())
        )
        result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="atomic-chunker",
                    files=[
                        ObsidianSnapshotFile(path="Projects/Alpha.md", size_bytes=1, sha256="a")
                    ],
                    total_files=1,
                    total_size_bytes=1,
                ),
                notes=[
                    ObsidianSyncNote(
                        path="Projects/Alpha.md",
                        parsed=_parsed(
                            note_text,
                            vault_id=vault_id,
                            vault_name=vault_name,
                            note_path="Projects/Alpha.md",
                            run_id="atomic-chunker",
                        ),
                    )
                ],
                import_run_id="atomic-chunker",
                collection="obsidian-notes",
            )
        )
        sources = await conn.fetch(
            """
            SELECT source_id, metadata #>> '{obsidian,note_path}' AS note_path
            FROM rag_document_sources WHERE tenant_id = $1 AND document_id = $2
            ORDER BY source_id
            """,
            tenant_id,
            document_id,
        )
        collection_count = await conn.fetchval(
            """
            SELECT COUNT(*) FROM rag_document_collections
            WHERE tenant_id = $1 AND document_id = $2 AND collection = 'obsidian-notes'
            """,
            tenant_id,
            document_id,
        )

        assert result.notes == 0
        assert result.errors == ["Projects/Alpha.md: chunker boom"]
        assert [(row["source_id"], row["note_path"]) for row in sources] == [
            ("regular-file-source", None)
        ]
        assert collection_count == 0
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_live_note_savepoint_rolls_back_sql_error_and_continues_next_note(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-atomic-sql")
    vault_id = f"vault-{uuid4()}"
    vault_name = "ID46 Atomic SQL Vault"
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    conn = await asyncpg.connect(dsn)
    transaction = conn.transaction(isolation="repeatable_read")
    await transaction.start()
    try:
        wrapped_conn = _CollectionFailureAfterSourceConn(conn, "Projects/Boom.md")
        pool = _ConnPool(wrapped_conn)
        service = ObsidianSyncService(pool=pool, config=config)
        result = await service.sync(
            ObsidianSyncRequest(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                manifest=ObsidianVaultSnapshotManifest(
                    schema_version="obsidian-vault-snapshot/v1",
                    vault_id=vault_id,
                    vault_name=vault_name,
                    source_kind="synthetic",
                    snapshot_id="atomic-sql",
                    files=[
                        ObsidianSnapshotFile(path="Projects/Boom.md", size_bytes=1, sha256="boom"),
                        ObsidianSnapshotFile(path="Projects/Good.md", size_bytes=1, sha256="good"),
                    ],
                    total_files=2,
                    total_size_bytes=2,
                ),
                notes=[
                    ObsidianSyncNote(
                        path="Projects/Boom.md",
                        parsed=_parsed(
                            "# Boom\nFails after source",
                            vault_id=vault_id,
                            vault_name=vault_name,
                            note_path="Projects/Boom.md",
                            run_id="atomic-sql",
                        ),
                    ),
                    ObsidianSyncNote(
                        path="Projects/Good.md",
                        parsed=_parsed(
                            "# Good\nStill syncs",
                            vault_id=vault_id,
                            vault_name=vault_name,
                            note_path="Projects/Good.md",
                            run_id="atomic-sql",
                        ),
                    ),
                ],
                import_run_id="atomic-sql",
            )
        )
        paths = await conn.fetch(
            """
            SELECT d.file_name, ds.metadata #>> '{obsidian,note_path}' AS note_path
            FROM rag_documents d
            JOIN rag_document_sources ds ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
            WHERE d.tenant_id = $1
            ORDER BY d.file_name
            """,
            tenant_id,
        )
        collection_count = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_document_collections WHERE tenant_id = $1",
            tenant_id,
        )
        occurrence_count = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id
        )

        assert result.notes == 1
        assert result.errors == ["Projects/Boom.md: collection insert boom"]
        assert [(row["file_name"], row["note_path"]) for row in paths] == [
            ("Good.md", "Projects/Good.md")
        ]
        assert collection_count == 1
        assert occurrence_count == 1
    finally:
        await transaction.rollback()
        await conn.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_obsidian_note_api_sql_reads_active_sources_for_shared_regular_document(
    tenant_id_factory: Callable[[str], str],
) -> None:
    dsn = _live_dsn()
    tenant_id = tenant_id_factory("id46-obsidian-api")
    vault_id = f"vault-{uuid4()}"
    doc_id = uuid4()
    source_hash = f"hash-{doc_id}"
    async with asyncpg.create_pool(dsn, min_size=1, max_size=1) as pool:
        async with TenantScopedPool(pool, tenant_id).acquire() as conn:
            try:
                await conn.execute(
                    """
                    INSERT INTO rag_documents (
                        id, tenant_id, hash_sha256, file_name, file_path, mime_type,
                        collection, title, ingestion_status, metadata
                    )
                    VALUES ($1, $2, $3, 'shared.md', '/tmp/shared.md', 'text/markdown',
                            'general', 'Shared Regular File', 'completed', $4::jsonb)
                    """,
                    doc_id,
                    tenant_id,
                    source_hash,
                    json.dumps({"origin": "regular_file"}),
                )
                await conn.execute(
                    """
                    INSERT INTO rag_document_collections (tenant_id, document_id, collection)
                    VALUES ($1, $2, 'general'), ($1, $2, 'obsidian')
                    ON CONFLICT DO NOTHING
                    """,
                    tenant_id,
                    doc_id,
                )
                for note_path in ["Projects/Alpha.md", "Projects/Beta.md"]:
                    metadata = {
                        "obsidian": {
                            "vault_id": vault_id,
                            "vault_name": "Live API Vault",
                            "note_path": note_path,
                            "note_title": note_path.removesuffix(".md").rsplit("/", 1)[-1],
                            "source_hash": source_hash,
                            "sync_schema_version": "obsidian-sync/v1",
                            "stale": False,
                        }
                    }
                    await conn.execute(
                        """
                        INSERT INTO rag_document_sources (
                            tenant_id, document_id, source_id, source_kind,
                            canonical_source, file_name, file_path, metadata
                        )
                        VALUES ($1, $2, $3, 'obsidian_vault', $4, $5, $5, $6::jsonb)
                        """,
                        tenant_id,
                        doc_id,
                        f"source-{note_path}",
                        f"obsidian://{vault_id}/{note_path}",
                        note_path,
                        json.dumps(metadata),
                    )

                rows = await conn.fetch(_obsidian_notes_select_sql(), tenant_id, vault_id)
                payloads = [_obsidian_note_payload(row) for row in rows]
                beta_rows = await conn.fetch(
                    _obsidian_notes_select_sql(filter_note_path=True),
                    tenant_id,
                    vault_id,
                    "Projects/Beta.md",
                )
            finally:
                await conn.execute(
                    "DELETE FROM rag_document_sources WHERE tenant_id = $1", tenant_id
                )
                await conn.execute(
                    "DELETE FROM rag_document_collections WHERE tenant_id = $1",
                    tenant_id,
                )
                await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)

    assert [payload["note_path"] for payload in payloads] == [
        "Projects/Alpha.md",
        "Projects/Beta.md",
    ]
    assert {payload["document_id"] for payload in payloads} == {str(doc_id)}
    assert {payload["obsidian"]["source_hash"] for payload in payloads} == {source_hash}
    assert len(beta_rows) == 1
    assert _obsidian_note_payload(beta_rows[0])["note_path"] == "Projects/Beta.md"
