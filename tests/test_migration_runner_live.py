"""Real isolated PostgreSQL validation. Requires an explicitly supplied test DSN."""

from __future__ import annotations

import asyncio
import hashlib
import os
from dataclasses import replace
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.migrations import (
    Migration,
    MigrationError,
    apply_migrations,
    database_resources,
    discover_migrations,
    migration_status,
)
from triple_hybrid_rag.tenant import TenantContext, TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


@pytest_asyncio.fixture
async def database_factory():
    dsn = os.environ.get("THR_MIGRATION_TEST_DSN")
    if not dsn:
        pytest.skip("THR_MIGRATION_TEST_DSN must identify an isolated PostgreSQL test service")
    admin = await asyncpg.connect(dsn)
    databases = []
    connections = []

    async def create():
        name = "thr_test_" + uuid4().hex
        await admin.execute(f"CREATE DATABASE {name}")
        databases.append(name)
        uri = urlsplit(dsn)
        test_dsn = urlunsplit(uri._replace(path="/" + name))
        conn = await asyncpg.connect(test_dsn)
        connections.append(conn)
        return conn, test_dsn

    yield create
    for conn in connections:
        await conn.close()
    for name in databases:
        await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
    await admin.close()


async def _schema(conn):
    return [
        tuple(row)
        for row in await conn.fetch("""
        SELECT table_schema,table_name,column_name,data_type,is_nullable,column_default
        FROM information_schema.columns WHERE table_schema IN ('public','thr_langgraph')
        AND table_name <> 'rag_schema_migrations'
        ORDER BY table_schema,table_name,ordinal_position
    """)
    ]


async def test_new_baseline_matches_upgrade_and_preserves_legacy_ids(database_factory):
    migrations = discover_migrations()
    old, _ = await database_factory()
    fresh, _ = await database_factory()
    await old.execute(migrations[0].sql)
    doc_id = uuid4()
    await old.execute(
        "INSERT INTO rag_documents(id,tenant_id,hash_sha256,file_name,collection) VALUES($1,'a','legacy','legacy.md','old')",
        doc_id,
    )
    evidence_id, citation_id = uuid4(), uuid4()
    await old.execute(
        "INSERT INTO rag_evidence_links(id,tenant_id,document_id) VALUES($1,'a',$2)",
        evidence_id,
        doc_id,
    )
    await old.execute(
        "INSERT INTO rag_answer_citations(id,tenant_id,evidence_id,citation_label,query_trace_id) VALUES($1,'a',$2,'legacy-label','legacy-trace')",
        citation_id,
        evidence_id,
    )
    await apply_migrations(old, migrations)
    await fresh.execute(database_resources().joinpath("schema.sql").read_text())
    assert await _schema(old) == await _schema(fresh)
    assert await old.fetchval("SELECT id FROM rag_documents WHERE hash_sha256='legacy'") == doc_id
    assert (
        await old.fetchval(
            "SELECT collection FROM rag_document_collections WHERE document_id=$1", doc_id
        )
        == "old"
    )
    assert await old.fetchval("SELECT count(*) FROM rag_chunk_occurrences") == 0
    citations = await AsyncPGWikiExportSnapshotRepository()._load_citations(
        old, "a", (str(doc_id),)
    )
    assert len(citations) == 1
    assert citations[0].citation_id == str(citation_id)
    assert citations[0].document_id == str(doc_id)
    assert citations[0].evidence_ids == (str(evidence_id),)
    assert citations[0].occurrence_id is None
    assert all(item["applied"] for item in await apply_migrations(old, migrations))
    assert all(item["applied"] for item in await apply_migrations(fresh, migrations))


async def test_failed_migration_rolls_back_then_resumes_and_rejects_drift(database_factory):
    conn, _ = await database_factory()
    migrations = discover_migrations()
    await apply_migrations(conn, migrations)
    version = len(migrations) + 1
    sql = "CREATE TABLE migration_failure_sentinel(id INT); SELECT 1/0;"
    broken = Migration(
        version, f"V{version:03d}__sentinel.sql", sql, hashlib.sha256(sql.encode()).hexdigest()
    )
    with pytest.raises(asyncpg.DivisionByZeroError):
        await apply_migrations(conn, [*migrations, broken])
    assert await conn.fetchval("SELECT to_regclass('migration_failure_sentinel')") is None
    assert await conn.fetchval("SELECT max(version) FROM rag_schema_migrations") == len(migrations)
    repaired_sql = "CREATE TABLE migration_failure_sentinel(id INT);"
    repaired = replace(
        broken, sql=repaired_sql, checksum=hashlib.sha256(repaired_sql.encode()).hexdigest()
    )
    await apply_migrations(conn, [*migrations, repaired])
    await apply_migrations(conn, [*migrations, repaired])
    with pytest.raises(MigrationError, match="checksum"):
        await apply_migrations(conn, [*migrations, replace(repaired, checksum="changed")])
    with pytest.raises(MigrationError, match="DOWN"):
        await apply_migrations(conn, [*migrations, repaired], target=1)


async def test_concurrent_migrators_serialize(database_factory):
    conn, dsn = await database_factory()
    other = await asyncpg.connect(dsn)
    try:
        results = await asyncio.gather(
            apply_migrations(conn, discover_migrations()),
            apply_migrations(other, discover_migrations()),
        )
        assert all(item["applied"] for result in results for item in result)
        assert len(await migration_status(conn, discover_migrations())) == len(
            discover_migrations()
        )
    finally:
        await other.close()


async def test_runtime_rls_context_reset_and_cross_tenant_foreign_key(database_factory):
    conn, dsn = await database_factory()
    await apply_migrations(conn, discover_migrations())
    role = "thr_verify_" + uuid4().hex
    await conn.execute(
        f"CREATE ROLE {role} LOGIN PASSWORD 'synthetic-only' NOSUPERUSER NOBYPASSRLS"
    )
    await conn.execute(f"GRANT thr_runtime TO {role}")
    uri = urlsplit(dsn)
    user_dsn = urlunsplit(uri._replace(netloc=f"{role}:synthetic-only@{uri.hostname}:{uri.port}"))
    pool = await asyncpg.create_pool(user_dsn, min_size=1, max_size=1)
    try:
        for table in ("rag_users", "rag_tenants", "rag_user_tenant_memberships"):
            for privilege in ("INSERT", "UPDATE", "DELETE"):
                assert not await pool.fetchval(
                    "SELECT has_table_privilege(current_user,$1,$2)", table, privilege
                )
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await pool.execute(f"DELETE FROM {table} WHERE false")
        tenant_a = TenantScopedPool(pool, "a")
        tenant_b = TenantScopedPool(pool, "b")
        doc_a, doc_b, parent_a, child_a = uuid4(), uuid4(), uuid4(), uuid4()
        for tenant, doc, scoped in [("a", doc_a, tenant_a), ("b", doc_b, tenant_b)]:
            await scoped.execute(
                "INSERT INTO rag_documents(id,tenant_id,hash_sha256,file_name) VALUES($1,$2,$3,$4)",
                doc,
                tenant,
                tenant,
                "synthetic.md",
            )
        assert await tenant_a.fetchval("SELECT count(*) FROM rag_documents") == 1
        assert await tenant_b.fetchval("SELECT count(*) FROM rag_documents") == 1
        assert await pool.fetchval("SELECT count(*) FROM rag_documents") == 0
        with pytest.raises(PermissionError):
            TenantScopedPool(tenant_a, "b")
        assert TenantScopedPool(tenant_a).tenant_id == "a"
        assert (
            await pool.fetchval("SELECT nullif(current_setting('app.tenant_id',true),'')") is None
        )
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await tenant_a.execute(
                "INSERT INTO rag_documents(tenant_id,hash_sha256,file_name) VALUES('b','forged','x')"
            )
        await tenant_a.execute(
            "INSERT INTO rag_parent_chunks(id,document_id,tenant_id,index_in_document,text) VALUES($1,$2,'a',0,'synthetic')",
            parent_a,
            doc_a,
        )
        await tenant_a.execute(
            "INSERT INTO rag_child_chunks(id,parent_id,document_id,tenant_id,index_in_parent,text,content_hash) VALUES($1,$2,$3,'a',0,'synthetic','x')",
            child_a,
            parent_a,
            doc_a,
        )
        occurrence_id = uuid4()
        await tenant_a.execute(
            """INSERT INTO rag_chunk_occurrences
            (id,tenant_id,occurrence_key,document_id,parent_id,chunk_id,index_in_document,
             index_in_parent,chunker_version,start_char_offset,end_char_offset)
            VALUES($1,'a','valid',$2,$3,$4,0,0,'v1',0,9)""",
            occurrence_id,
            doc_a,
            parent_a,
            child_a,
        )
        # The injected runtime pool must win over an unusable configured DSN.
        config = RAGConfig(
            _env_file=None,
            database_url="postgresql://invalid.invalid/unused",
            default_tenant_id="a",
        )
        adapter = MCPReadOnlyAdapter(config=config, pool=tenant_a)
        chunk = await adapter._read_chunk("a", str(child_a))
        assert chunk is not None
        assert str(chunk["occurrences"][0]["occurrence_id"]) == str(occurrence_id)
        assert chunk["occurrences"][0]["end_char_offset"] == 9
        exported = await adapter.thr_export(
            {"tenant_id": "a", "format": "json"},
            MCPSessionClaims(subject_id="synthetic", allowed_tenant_ids=("a",)),
        )
        assert exported.get("status") == "exported", exported
        assert not pool.is_closing()
        assert await pool.fetchval("SELECT count(*) FROM rag_documents") == 0
        with pytest.raises(asyncpg.ForeignKeyViolationError):
            await tenant_b.execute(
                "INSERT INTO rag_chunk_occurrences(id,tenant_id,occurrence_key,document_id,parent_id,chunk_id,index_in_document,index_in_parent,chunker_version) VALUES($1,'b','forged',$2,$3,$4,0,0,'v1')",
                uuid4(),
                doc_b,
                parent_a,
                child_a,
            )
        with pytest.raises(PermissionError, match="requires a tenant"):
            await TenantScopedPool(pool).fetch("SELECT * FROM rag_documents")
        with TenantContext("a").use():
            with pytest.raises(PermissionError):
                await tenant_b.fetch("SELECT * FROM rag_documents")
        await tenant_a.execute(
            "INSERT INTO rag_session_state(session_id,tenant_id,subject_id) VALUES('synthetic-session-a','a','synthetic-user')"
        )
        assert await pool.fetchval("SELECT count(*) FROM rag_session_state") == 0
        await conn.execute(f"GRANT thr_identity_admin TO {role}")
        with pytest.raises(PermissionError, match="administer identities"):
            await tenant_a.fetchval("SELECT count(*) FROM rag_documents")
        await conn.execute(f"REVOKE thr_identity_admin FROM {role}")
        async with pool.acquire() as connection, connection.transaction():
            await connection.execute(
                "SELECT set_config('app.auth_session_id','synthetic-session-a',true)"
            )
            assert await connection.fetchval("SELECT count(*) FROM rag_session_state") == 1
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 0
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                async with connection.transaction():
                    await connection.execute(
                        "INSERT INTO rag_session_state(session_id,tenant_id,subject_id) VALUES('forged','a','synthetic-user')"
                    )
        assert await pool.fetchval("SELECT count(*) FROM rag_session_state") == 0
    finally:
        await pool.close()
        await conn.execute(f"DROP ROLE {role}")


async def test_content_pool_rejects_admin_role(database_factory):
    conn, dsn = await database_factory()
    await apply_migrations(conn, discover_migrations())
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=1)
    try:
        with pytest.raises(PermissionError, match="bypass"):
            await TenantScopedPool(pool, "a").fetch("SELECT * FROM rag_documents")
    finally:
        await pool.close()
