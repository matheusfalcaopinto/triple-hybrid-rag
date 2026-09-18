from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import pytest

import triple_hybrid_rag
from triple_hybrid_rag.migrations import apply_migrations, discover_migrations
from triple_hybrid_rag.retrieval import service
from triple_hybrid_rag.types import SearchResult

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]
_SAFE_IDENT = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


def _assert_expected_package_root() -> None:
    expected = os.environ.get("THR_EXPECT_PACKAGE_ROOT")
    if not expected:
        return
    imported = Path(triple_hybrid_rag.__file__).resolve()
    root = Path(expected).resolve()
    assert imported.is_relative_to(root), f"imported {imported}, expected under {root}"


_assert_expected_package_root()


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
        raise RuntimeError("THR_R18_SCRATCH_ADMIN_DSN must be a PostgreSQL URL")
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            "/" + quote(database, safe=""),
            parsed.query,
            parsed.fragment,
        )
    )


def _role_dsn(admin_dsn: str, database: str, role: str, password: str) -> str:
    parsed = urlsplit(admin_dsn)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise RuntimeError("THR_R18_SCRATCH_ADMIN_DSN must be a PostgreSQL URL")
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    netloc = f"{quote(role, safe='')}:{quote(password, safe='')}@{host}"
    return urlunsplit(
        (parsed.scheme, netloc, "/" + quote(database, safe=""), parsed.query, parsed.fragment)
    )


async def _column_order(conn: asyncpg.Connection) -> list[str]:
    return [
        row["column_name"]
        for row in await conn.fetch(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema='public' AND table_name='rag_retrieval_occurrences'
            ORDER BY ordinal_position
            """
        )
    ]


async def _seed(conn: asyncpg.Connection, tenant: str) -> dict[str, Any]:
    ids = {
        "document_id": uuid4(),
        "parent_id": uuid4(),
        "child_id": uuid4(),
        "occurrence_id": uuid4(),
    }
    await conn.execute(
        "INSERT INTO rag_tenants(id, display_name) VALUES($1, $2) ON CONFLICT DO NOTHING",
        tenant,
        "R18 V011 scratch tenant",
    )
    await conn.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type,
            collection, title, ingestion_status, metadata, canonical_source
        ) VALUES($1,$2,$3,$4,$5,'text/plain',$6,$7,'completed','{}'::jsonb,$8)
        """,
        ids["document_id"],
        tenant,
        f"hash-{ids['document_id']}",
        f"{tenant}.md",
        f"/synthetic/{tenant}.md",
        "collection-a",
        f"Title {tenant}",
        f"file:///{tenant}.md",
    )
    await conn.execute(
        """
        INSERT INTO rag_document_sources(
            tenant_id, document_id, source_id, source_kind, canonical_source, file_name, file_path, metadata
        ) VALUES($1,$2,'src-1','file',$3,$4,$5,'{}'::jsonb)
        """,
        tenant,
        ids["document_id"],
        f"file:///{tenant}.md",
        f"{tenant}.md",
        f"/synthetic/{tenant}.md",
    )
    await conn.execute(
        "INSERT INTO rag_document_collections(tenant_id,document_id,collection) VALUES($1,$2,$3)",
        tenant,
        ids["document_id"],
        "collection-a",
    )
    await conn.execute(
        """
        INSERT INTO rag_parent_chunks(
            id, tenant_id, document_id, index_in_document, text, token_count, page_start, page_end, metadata
        ) VALUES($1,$2,$3,0,$4,4,5,5,'{}'::jsonb)
        """,
        ids["parent_id"],
        tenant,
        ids["document_id"],
        f"parent {tenant}",
    )
    await conn.execute(
        """
        INSERT INTO rag_child_chunks(
            id, tenant_id, parent_id, document_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, page, modality, content_hash, metadata
        ) VALUES($1,$2,$3,$4,0,$5,3,21,55,5,'text',$6,'{}'::jsonb)
        """,
        ids["child_id"],
        tenant,
        ids["parent_id"],
        ids["document_id"],
        f"child {tenant}",
        f"child-hash-{ids['child_id']}",
    )
    await conn.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, start_char_offset,
            end_char_offset, page, metadata
        ) VALUES($1,$2,$3,$4,$5,$6,0,0,'r18-v011',21,55,5,$7::jsonb)
        """,
        ids["occurrence_id"],
        tenant,
        f"occ-{ids['occurrence_id']}",
        ids["document_id"],
        ids["parent_id"],
        ids["child_id"],
        json.dumps({"source_id": "src-1"}),
    )
    return ids


async def _run_live() -> dict[str, Any]:
    admin_dsn = os.environ.get("THR_R18_SCRATCH_ADMIN_DSN")
    if not admin_dsn:
        pytest.skip("Set THR_R18_SCRATCH_ADMIN_DSN for V011 scratch live proof")
    parsed = urlsplit(admin_dsn)
    if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("scratch live proof requires loopback PostgreSQL")
    db_name = _identifier("r18v011db_")
    role_name = _identifier("r18v011role_")
    role_password = "pw_" + uuid4().hex
    tenant_a = "r18_v011_tenant_" + uuid4().hex[:12]
    tenant_b = "r18_v011_other_" + uuid4().hex[:12]
    admin = await asyncpg.connect(admin_dsn)
    db_created = False
    role_created = False
    scratch_conn: asyncpg.Connection | None = None
    runtime_pool: asyncpg.Pool | None = None
    proof: dict[str, Any] = {
        "database_prefix": "r18v011db_",
        "role_prefix": "r18v011role_",
        "tenant_a": tenant_a,
        "tenant_b": tenant_b,
        "package_file": str(Path(service.__file__).resolve()),
    }
    try:
        await admin.execute(f"CREATE DATABASE {_quote_ident(db_name)}")
        db_created = True
        await admin.execute(
            f"CREATE ROLE {_quote_ident(role_name)} LOGIN PASSWORD '{role_password}' "
            "NOSUPERUSER NOBYPASSRLS"
        )
        role_created = True
        scratch_conn = await asyncpg.connect(_database_dsn(admin_dsn, db_name))
        repo_root = Path(
            os.environ.get("THR_REPO_ROOT_FOR_REVIEW", Path(__file__).resolve().parents[1])
        )
        migrations = discover_migrations(repo_root / "database" / "migrations")
        await apply_migrations(scratch_conn, migrations, target=11)
        columns = await _column_order(scratch_conn)
        assert "source_uri" not in columns
        assert "content_hash" not in columns
        await admin.execute(f"GRANT thr_runtime TO {_quote_ident(role_name)}")
        ids = await _seed(scratch_conn, tenant_a)
        runtime_pool = await asyncpg.create_pool(
            _role_dsn(admin_dsn, db_name, role_name, role_password), min_size=1, max_size=2
        )
        result = SearchResult(
            chunk_id=ids["child_id"],
            document_id=ids["document_id"],
            occurrence_id=ids["occurrence_id"],
            text="callback with omitted parent against V011 view",
        )
        results = [result]
        async with service.TenantScopedPool(runtime_pool, tenant_a).acquire() as conn:
            await service._hydrate_results_from_occurrence_view(
                conn, results, tenant_id=tenant_a, collection="collection-a"
            )
        assert results == [result]
        assert result.parent_id == ids["parent_id"]
        assert result.metadata["source_uri"] == f"file:///{tenant_a}.md"
        assert result.metadata["char_start"] == 21
        assert result.metadata["char_end"] == 55
        wrong_collection = [
            SearchResult(
                chunk_id=ids["child_id"],
                document_id=ids["document_id"],
                occurrence_id=ids["occurrence_id"],
                text="wrong collection",
            )
        ]
        async with service.TenantScopedPool(runtime_pool, tenant_a).acquire() as conn:
            await service._hydrate_results_from_occurrence_view(
                conn, wrong_collection, tenant_id=tenant_a, collection="other"
            )
        assert wrong_collection == []
        tenant_b_results = [
            SearchResult(
                chunk_id=ids["child_id"],
                document_id=ids["document_id"],
                occurrence_id=ids["occurrence_id"],
                text="tenant b",
            )
        ]
        async with service.TenantScopedPool(runtime_pool, tenant_b).acquire() as conn:
            await service._hydrate_results_from_occurrence_view(
                conn, tenant_b_results, tenant_id=tenant_b, collection="collection-a"
            )
        assert tenant_b_results == []
        proof.update(
            {
                "target_version": 11,
                "view_columns": columns,
                "view_missing_enriched_columns": True,
                "fallback_hydrated": True,
                "collection_mismatch_rejected": True,
                "tenant_b_empty": True,
                "metadata": result.metadata,
            }
        )
        return proof
    finally:
        if runtime_pool is not None:
            await runtime_pool.close()
        if scratch_conn is not None:
            await scratch_conn.close()
        if db_created:
            await admin.execute(f"DROP DATABASE {_quote_ident(db_name)} WITH (FORCE)")
            proof["database_dropped"] = not await admin.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_database WHERE datname=$1)", db_name
            )
        if role_created:
            await admin.execute(f"DROP ROLE {_quote_ident(role_name)}")
            proof["role_dropped"] = not await admin.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname=$1)", role_name
            )
        await admin.close()


def test_live_v011_scratch_physical_fallback() -> None:
    proof = asyncio.run(_run_live())
    evidence = os.environ.get("THR_R18_V011_EVIDENCE_JSON")
    if evidence:
        Path(evidence).write_text(json.dumps(proof, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps(proof, indent=2, sort_keys=True, default=str))
