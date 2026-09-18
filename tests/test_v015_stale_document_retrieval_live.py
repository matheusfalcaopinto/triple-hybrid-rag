from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import UUID, uuid4

import asyncpg
import pytest

from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter
from triple_hybrid_rag.migrations import apply_migrations, discover_migrations
from triple_hybrid_rag.tenant import TenantScopedPool

REPO = Path(__file__).resolve().parents[1]
MIGRATION_DIR = REPO / "database" / "migrations"
pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]
PREFIX = "v015_stale_live_"
_SAFE_IDENT = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


@dataclass(frozen=True)
class Ids:
    tenant: str
    doc_a: UUID
    doc_b: UUID
    legacy_doc: UUID
    parent_a: UUID
    parent_b: UUID
    legacy_parent: UUID
    shared_child: UUID
    legacy_child: UUID
    occurrence_a: UUID
    occurrence_b: UUID
    entity: UUID


def _prepare_migrations() -> tuple[Path, str, str]:
    v012_hash = hashlib.sha256(
        (MIGRATION_DIR / "V012__retrieval_source_metadata.sql").read_bytes()
    ).hexdigest()
    v015_hash = hashlib.sha256(
        (MIGRATION_DIR / "V015__stale_document_retrieval_filter.sql").read_bytes()
    ).hexdigest()
    return MIGRATION_DIR, v012_hash, v015_hash


def _identifier(prefix: str) -> str:
    ident = prefix + uuid4().hex[:20]
    if not _SAFE_IDENT.fullmatch(ident):
        raise ValueError(f"unsafe generated identifier: {ident}")
    return ident


def _quote_ident(identifier: str) -> str:
    if not _SAFE_IDENT.fullmatch(identifier):
        raise ValueError(f"unsafe SQL identifier: {identifier}")
    return '"' + identifier + '"'


def _database_dsn(admin_dsn: str, database: str) -> str:
    parsed = urlsplit(admin_dsn)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise RuntimeError("THR_V015_MIGRATION_TEST_DSN must be a PostgreSQL URL")
    path = "/" + quote(database, safe="")
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def _role_dsn(admin_dsn: str, database: str, role: str, password: str) -> str:
    parsed = urlsplit(admin_dsn)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise RuntimeError("THR_V015_MIGRATION_TEST_DSN must be a PostgreSQL URL")
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    netloc = f"{quote(role, safe='')}:{quote(password, safe='')}@{host}"
    path = "/" + quote(database, safe="")
    return urlunsplit((parsed.scheme, netloc, path, parsed.query, parsed.fragment))


async def _column_order(conn: asyncpg.Connection) -> list[str]:
    return [
        r["column_name"]
        for r in await conn.fetch(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema='public' AND table_name='rag_retrieval_occurrences'
            ORDER BY ordinal_position
            """
        )
    ]


async def _security_invoker(conn: asyncpg.Connection) -> bool:
    return bool(
        await conn.fetchval(
            """
            SELECT COALESCE(array_position(reloptions, 'security_invoker=true') IS NOT NULL, false)
            FROM pg_class
            WHERE oid='public.rag_retrieval_occurrences'::regclass
            """
        )
    )


async def _schema_contract(conn: asyncpg.Connection) -> dict[str, object]:
    return {
        "view": await conn.fetchval(
            "SELECT pg_get_viewdef('rag_retrieval_occurrences'::regclass, true)"
        ),
        "tables": [
            dict(row)
            for row in await conn.fetch(
                "SELECT relname, relkind, relrowsecurity, relforcerowsecurity "
                "FROM pg_class WHERE relnamespace='public'::regnamespace "
                "AND relname LIKE 'rag_%' AND relkind IN ('r','p','v') ORDER BY relname"
            )
        ],
        "columns": [
            dict(row)
            for row in await conn.fetch(
                "SELECT table_name,column_name,ordinal_position,data_type,udt_name,is_nullable "
                "FROM information_schema.columns WHERE table_schema='public' "
                "AND table_name LIKE 'rag_%' ORDER BY table_name,ordinal_position"
            )
        ],
        "constraints": [
            dict(row)
            for row in await conn.fetch(
                "SELECT c.relname, p.conname, pg_get_constraintdef(p.oid) AS definition "
                "FROM pg_constraint p JOIN pg_class c ON c.oid=p.conrelid "
                "WHERE c.relnamespace='public'::regnamespace AND c.relname LIKE 'rag_%' "
                "ORDER BY c.relname,p.conname"
            )
        ],
        "history": [
            dict(row)
            for row in await conn.fetch(
                "SELECT version,name,checksum FROM rag_schema_migrations ORDER BY version"
            )
        ],
    }


async def _seed(conn: asyncpg.Connection, tenant: str) -> Ids:
    ids = Ids(
        tenant=tenant,
        doc_a=uuid4(),
        doc_b=uuid4(),
        legacy_doc=uuid4(),
        parent_a=uuid4(),
        parent_b=uuid4(),
        legacy_parent=uuid4(),
        shared_child=uuid4(),
        legacy_child=uuid4(),
        occurrence_a=uuid4(),
        occurrence_b=uuid4(),
        entity=uuid4(),
    )
    await conn.execute(
        "INSERT INTO rag_tenants(id, display_name) VALUES($1, $2) ON CONFLICT DO NOTHING",
        tenant,
        "V015 stale live tenant",
    )
    await conn.executemany(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type, collection,
            title, ingestion_status, metadata, canonical_source
        ) VALUES($1,$2,$3,$4,$5,'text/markdown',$6,$7,'completed',$8::jsonb,$9)
        """,
        [
            (
                ids.doc_a,
                tenant,
                tenant + "-doc-a",
                "doc-a.md",
                "/doc-a.md",
                "collection-a",
                "Doc A",
                json.dumps({"role": "active"}),
                "file:///doc-a.md",
            ),
            (
                ids.doc_b,
                tenant,
                tenant + "-doc-b",
                "doc-b.md",
                "/doc-b.md",
                "collection-b",
                "Doc B",
                json.dumps({"obsidian": {"stale": True}, "role": "stale"}),
                "file:///doc-b.md",
            ),
            (
                ids.legacy_doc,
                tenant,
                tenant + "-legacy",
                "legacy.md",
                "/legacy.md",
                "collection-a",
                "Legacy",
                json.dumps({"role": "legacy"}),
                "file:///legacy.md",
            ),
        ],
    )
    await conn.executemany(
        "INSERT INTO rag_document_collections(tenant_id,document_id,collection) VALUES($1,$2,$3)",
        [
            (tenant, ids.doc_a, "collection-a"),
            (tenant, ids.doc_b, "collection-b"),
            (tenant, ids.legacy_doc, "collection-a"),
        ],
    )
    await conn.executemany(
        """
        INSERT INTO rag_parent_chunks(id,document_id,tenant_id,index_in_document,text,page_start,page_end,metadata)
        VALUES($1,$2,$3,$4,$5,$6,$6,$7::jsonb)
        """,
        [
            (ids.parent_a, ids.doc_a, tenant, 0, "Parent A SharedEntity", 1, "{}"),
            (ids.parent_b, ids.doc_b, tenant, 0, "Parent B SharedEntity stale", 7, "{}"),
            (ids.legacy_parent, ids.legacy_doc, tenant, 0, "Legacy SharedEntity", 3, "{}"),
        ],
    )
    zero_vec = "[" + ",".join(["0"] * 1024) + "]"
    one_vec = "[" + ",".join(["1"] + ["0"] * 1023) + "]"
    await conn.executemany(
        """
        INSERT INTO rag_child_chunks(
            id,parent_id,document_id,tenant_id,index_in_parent,text,token_count,
            start_char_offset,end_char_offset,page,modality,content_hash,metadata,embedding_1024
        ) VALUES($1,$2,$3,$4,$5,$6,8,$7,$8,$9,'text',$10,$11::jsonb,$12::vector)
        """,
        [
            (
                ids.shared_child,
                ids.parent_a,
                ids.doc_a,
                tenant,
                0,
                "SharedEntity appears in repeated physical content.",
                0,
                46,
                1,
                tenant + "-shared",
                json.dumps({"source_uri": "file:///doc-a-occ.md"}),
                one_vec,
            ),
            (
                ids.legacy_child,
                ids.legacy_parent,
                ids.legacy_doc,
                tenant,
                0,
                "SharedEntity appears in legacy original document.",
                5,
                49,
                3,
                tenant + "-legacy",
                json.dumps({"source_uri": "file:///legacy.md"}),
                zero_vec,
            ),
        ],
    )
    await conn.executemany(
        """
        INSERT INTO rag_chunk_occurrences(
            id,tenant_id,occurrence_key,document_id,parent_id,chunk_id,index_in_document,index_in_parent,
            chunker_version,start_char_offset,end_char_offset,page,metadata
        ) VALUES($1,$2,$3,$4,$5,$6,0,0,'v015-test',0,46,$7,$8::jsonb)
        """,
        [
            (
                ids.occurrence_a,
                tenant,
                tenant + ":a",
                ids.doc_a,
                ids.parent_a,
                ids.shared_child,
                1,
                json.dumps({"source_uri": "file:///doc-a-occ.md"}),
            ),
            (
                ids.occurrence_b,
                tenant,
                tenant + ":b",
                ids.doc_b,
                ids.parent_b,
                ids.shared_child,
                7,
                json.dumps({"source_uri": "file:///doc-b-occ.md"}),
            ),
        ],
    )
    await conn.execute(
        """
        INSERT INTO rag_entities(id,tenant_id,document_id,entity_type,name,canonical_name,metadata)
        VALUES($1,$2,$3,'TEST','SharedEntity','SharedEntity','{}'::jsonb)
        """,
        ids.entity,
        tenant,
        ids.doc_a,
    )
    await conn.executemany(
        """
        INSERT INTO rag_entity_mentions(
            id,tenant_id,entity_id,parent_chunk_id,child_chunk_id,document_id,mention_text,confidence,char_start,char_end
        ) VALUES($1,$2,$3,$4,$5,$6,'SharedEntity',0.99,0,12)
        """,
        [
            (uuid4(), tenant, ids.entity, ids.parent_a, ids.shared_child, ids.doc_a),
            (uuid4(), tenant, ids.entity, ids.parent_b, ids.shared_child, ids.doc_b),
            (uuid4(), tenant, ids.entity, ids.legacy_parent, ids.legacy_child, None),
        ],
    )
    return ids


async def _validate_readers(pool: asyncpg.Pool, tenant: str, ids: Ids) -> dict[str, object]:
    one_vec = "[" + ",".join(["1"] + ["0"] * 1023) + "]"
    async with TenantScopedPool(pool).for_tenant(tenant).acquire() as conn:
        lexical = await conn.fetch(
            "SELECT * FROM rag_lexical_search_occurrences($1,$2,$3,$4)",
            tenant,
            "SharedEntity",
            10,
            None,
        )
        semantic = await conn.fetch(
            "SELECT * FROM rag_semantic_search_occurrences($1,$2::vector,$3,$4)",
            tenant,
            one_vec,
            10,
            None,
        )
        citation_direct = await conn.fetchrow(
            "SELECT id, metadata #>> '{obsidian,stale}' AS stale FROM rag_documents WHERE id=$1",
            ids.doc_b,
        )
    graph_b = await SQLGraphStoreAdapter(pool).search_graph(
        "SharedEntity", tenant_id=tenant, top_k=10, filters={"collection": "collection-b"}
    )
    graph_a = await SQLGraphStoreAdapter(pool).search_graph(
        "SharedEntity", tenant_id=tenant, top_k=10, filters={"collection": "collection-a"}
    )
    lexical_ids = [str(r["document_id"]) for r in lexical]
    semantic_ids = [str(r["document_id"]) for r in semantic]
    return {
        "lexical_document_ids": lexical_ids,
        "semantic_document_ids": semantic_ids,
        "graph_collection_b_document_ids": [str(r.document_id) for r in graph_b],
        "graph_collection_a_document_ids": [str(r.document_id) for r in graph_a],
        "direct_stale_document_resolves": str(citation_direct["id"]) == str(ids.doc_b)
        and citation_direct["stale"] == "true",
        "checks": {
            "lexical_excludes_stale_doc_b": str(ids.doc_b) not in lexical_ids,
            "semantic_excludes_stale_doc_b": str(ids.doc_b) not in semantic_ids,
            "graph_collection_b_empty": graph_b == [],
            "graph_collection_a_has_active_doc_a": any(
                str(r.document_id) == str(ids.doc_a) for r in graph_a
            ),
            "direct_stale_document_resolves_for_history": str(citation_direct["id"])
            == str(ids.doc_b)
            and citation_direct["stale"] == "true",
        },
    }


async def _run_live_validation() -> dict[str, object]:
    dsn = os.environ.get("THR_V015_MIGRATION_TEST_DSN")
    if not dsn:
        pytest.skip("Set THR_V015_MIGRATION_TEST_DSN for isolated PostgreSQL migration tests")
    if urlsplit(dsn).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("This synthetic migration test requires a loopback PostgreSQL service")
    migrations_dir, v012_hash, v015_hash = _prepare_migrations()
    migrations = discover_migrations(migrations_dir)
    db_name = _identifier("v015db_")
    baseline_name = _identifier("v015base_")
    runtime_role = _identifier("v015role_")
    runtime_password = "pw_" + uuid4().hex
    admin = await asyncpg.connect(dsn)
    scratch_dsn = _database_dsn(dsn, db_name)
    runtime_dsn = _role_dsn(dsn, db_name, runtime_role, runtime_password)
    tenant = PREFIX + uuid4().hex[:8]
    conn: asyncpg.Connection | None = None
    baseline_conn: asyncpg.Connection | None = None
    baseline_pool: asyncpg.Pool | None = None
    runtime_pool: asyncpg.Pool | None = None
    database_created = role_created = False
    baseline_created = False
    try:
        await admin.execute(f"CREATE DATABASE {_quote_ident(db_name)}")
        database_created = True
        await admin.execute(
            f"CREATE ROLE {_quote_ident(runtime_role)} LOGIN PASSWORD '{runtime_password}' "
            "NOSUPERUSER NOBYPASSRLS"
        )
        role_created = True
        conn = await asyncpg.connect(scratch_dsn)
        status_v14 = await apply_migrations(conn, migrations, target=14)
        before_v012 = await conn.fetchval(
            "SELECT checksum FROM rag_schema_migrations WHERE version=12"
        )
        before_max = await conn.fetchval("SELECT max(version) FROM rag_schema_migrations")
        before_cols = await _column_order(conn)
        before_security_invoker = await _security_invoker(conn)
        await apply_migrations(conn, migrations, target=15)
        after_v012 = await conn.fetchval(
            "SELECT checksum FROM rag_schema_migrations WHERE version=12"
        )
        after_v015 = await conn.fetchval(
            "SELECT checksum FROM rag_schema_migrations WHERE version=15"
        )
        after_cols = await _column_order(conn)
        after_security_invoker = await _security_invoker(conn)
        await admin.execute(f"GRANT thr_runtime TO {_quote_ident(runtime_role)}")
        async with conn.transaction():
            ids = await _seed(conn, tenant)
        runtime_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=2)
        reader_proof = await _validate_readers(runtime_pool, tenant, ids)
        await admin.execute(f"CREATE DATABASE {_quote_ident(baseline_name)}")
        baseline_created = True
        baseline_conn = await asyncpg.connect(_database_dsn(dsn, baseline_name))
        await baseline_conn.execute((REPO / "database" / "schema.sql").read_text())
        upgraded_contract = await _schema_contract(conn)
        baseline_contract = await _schema_contract(baseline_conn)
        differences = [
            key for key in upgraded_contract if upgraded_contract[key] != baseline_contract[key]
        ]
        assert not differences, f"Fresh baseline differs from migrated database: {differences}"
        async with baseline_conn.transaction():
            baseline_ids = await _seed(baseline_conn, tenant)
        baseline_pool = await asyncpg.create_pool(
            _role_dsn(dsn, baseline_name, runtime_role, runtime_password), min_size=1, max_size=2
        )
        baseline_proof = await _validate_readers(baseline_pool, tenant, baseline_ids)
        proof: dict[str, object] = {
            "mode": "scratch-db-v14-to-v15-runtime-role",
            "scratch_database_prefix": "v015db_",
            "runtime_role_prefix": "v015role_",
            "before_max_version": before_max,
            "v14_status_count": len(status_v14),
            "v012_checksum_expected": v012_hash,
            "v012_checksum_before": before_v012,
            "v012_checksum_after": after_v012,
            "v015_checksum_expected": v015_hash,
            "v015_checksum_after": after_v015,
            "column_order_before": before_cols,
            "column_order_after": after_cols,
            "security_invoker_before": before_security_invoker,
            "security_invoker_after": after_security_invoker,
            "tenant_prefix": PREFIX,
            "baseline_reader_checks": baseline_proof["checks"],
            **reader_proof,
        }
        proof["checks"] = {
            "migrated_from_v14": before_max == 14,
            "migrated_to_v15": after_v015 == v015_hash,
            "v012_checksum_unchanged": before_v012 == after_v012 == v012_hash,
            "view_column_order_preserved": before_cols == after_cols,
            "view_security_invoker_preserved": before_security_invoker is True
            and after_security_invoker is True,
            "fresh_baseline_contract_matches_upgrade": not differences,
            "fresh_baseline_readers_match_upgrade": all(baseline_proof["checks"].values()),
            **reader_proof["checks"],
        }
        if not all(proof["checks"].values()):
            raise AssertionError(json.dumps(proof, indent=2, sort_keys=True))
        return proof
    finally:
        if baseline_pool is not None:
            await baseline_pool.close()
        if baseline_conn is not None:
            await baseline_conn.close()
        if runtime_pool is not None:
            await runtime_pool.close()
        if conn is not None:
            await conn.close()
        if database_created:
            await admin.execute(f"DROP DATABASE {_quote_ident(db_name)} WITH (FORCE)")
        if baseline_created:
            await admin.execute(f"DROP DATABASE {_quote_ident(baseline_name)} WITH (FORCE)")
        if role_created:
            await admin.execute(f"DROP ROLE {_quote_ident(runtime_role)}")
        await admin.close()


def test_v015_stale_document_retrieval_live() -> None:
    asyncio.run(_run_and_emit())


async def _run_and_emit() -> dict[str, object]:
    proof = await _run_live_validation()
    evidence = os.environ.get("THR_V015_EVIDENCE_JSON")
    if evidence:
        Path(evidence).write_text(json.dumps(proof, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(proof, indent=2, sort_keys=True))
    return proof


if __name__ == "__main__":
    asyncio.run(_run_and_emit())
