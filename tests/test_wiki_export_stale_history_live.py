from __future__ import annotations

import ipaddress
import json
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import UUID, uuid4

import asyncpg
import pytest

from triple_hybrid_rag.export.wiki import AsyncPGWikiExportSnapshotRepository
from triple_hybrid_rag.migrations import apply_migrations, discover_migrations
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_SAFE_IDENT = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


@dataclass(frozen=True)
class _SeedIds:
    tenant: str
    doc_a: UUID
    doc_b: UUID
    doc_legacy: UUID
    parent_a: UUID
    parent_b: UUID
    parent_legacy: UUID
    child_shared: UUID
    child_legacy: UUID
    occurrence_a: UUID
    occurrence_b: UUID
    evidence_uuid: UUID
    citation_uuid: UUID
    evidence_id: str
    citation_id: str


@dataclass(frozen=True)
class _OtherTenantIds:
    tenant: str
    doc: UUID
    parent: UUID
    child: UUID


def _identifier(prefix: str) -> str:
    ident = prefix + uuid4().hex[:20]
    if not _SAFE_IDENT.fullmatch(ident):
        raise ValueError(f"unsafe generated identifier: {ident}")
    return ident


def _quote_ident(identifier: str) -> str:
    if not _SAFE_IDENT.fullmatch(identifier):
        raise ValueError(f"unsafe SQL identifier: {identifier}")
    return '"' + identifier + '"'


def _configured_admin_dsn() -> str:
    dsn = os.environ.get("THR_WIKI_EXPORT_STALE_LIVE_DSN")
    if not dsn:
        pytest.skip("set THR_WIKI_EXPORT_STALE_LIVE_DSN to a local PostgreSQL admin URL")
    parsed = urlsplit(dsn)
    if parsed.scheme not in {"postgres", "postgresql"} or not parsed.hostname:
        raise RuntimeError("THR_WIKI_EXPORT_STALE_LIVE_DSN must be a PostgreSQL URL")
    host = parsed.hostname
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise RuntimeError(
                    "THR_WIKI_EXPORT_STALE_LIVE_DSN must point to a loopback PostgreSQL host"
                )
        except ValueError as exc:
            raise RuntimeError(
                "THR_WIKI_EXPORT_STALE_LIVE_DSN must use localhost or a loopback IP literal"
            ) from exc
    return dsn


def _database_dsn(admin_dsn: str, database: str) -> str:
    parsed = urlsplit(admin_dsn)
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
    host = parsed.hostname or "localhost"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    netloc = f"{quote(role, safe='')}:{quote(password, safe='')}@{host}"
    return urlunsplit(
        (parsed.scheme, netloc, "/" + quote(database, safe=""), parsed.query, parsed.fragment)
    )


async def _insert_document(
    conn: asyncpg.Connection,
    *,
    tenant: str,
    document_id: UUID,
    hash_suffix: str,
    file_name: str,
    title: str,
    collection: str,
    stale: bool,
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type, collection,
            title, ingestion_status, metadata, canonical_source
        ) VALUES($1,$2,$3,$4,$5,'text/markdown',$6,$7,'completed',$8::jsonb,$9)
        """,
        document_id,
        tenant,
        f"{tenant}-{hash_suffix}",
        file_name,
        f"/{tenant}/{file_name}",
        collection,
        title,
        json.dumps({"obsidian": {"stale": stale}}),
        f"file:///{tenant}/{file_name}",
    )
    await conn.execute(
        "INSERT INTO rag_document_collections(tenant_id,document_id,collection) VALUES($1,$2,$3)",
        tenant,
        document_id,
        collection,
    )


async def _insert_parent(
    conn: asyncpg.Connection,
    *,
    tenant: str,
    document_id: UUID,
    parent_id: UUID,
    text: str,
    page: int,
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_parent_chunks(id,document_id,tenant_id,index_in_document,text,page_start,page_end,metadata)
        VALUES($1,$2,$3,0,$4,$5,$5,'{}'::jsonb)
        """,
        parent_id,
        document_id,
        tenant,
        text,
        page,
    )


async def _insert_child(
    conn: asyncpg.Connection,
    *,
    tenant: str,
    document_id: UUID,
    parent_id: UUID,
    child_id: UUID,
    text: str,
    content_hash: str,
    page: int,
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_child_chunks(
            id,parent_id,document_id,tenant_id,index_in_parent,text,token_count,
            start_char_offset,end_char_offset,page,modality,content_hash,metadata
        ) VALUES($1,$2,$3,$4,0,$5,5,0,length($5),$6,'text',$7,'{}'::jsonb)
        """,
        child_id,
        parent_id,
        document_id,
        tenant,
        text,
        page,
        content_hash,
    )


async def _insert_occurrence(
    conn: asyncpg.Connection,
    *,
    tenant: str,
    occurrence_id: UUID,
    document_id: UUID,
    parent_id: UUID,
    child_id: UUID,
    key: str,
    index: int,
    page: int,
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id,tenant_id,occurrence_key,document_id,parent_id,chunk_id,index_in_document,index_in_parent,
            chunker_version,start_char_offset,end_char_offset,page,metadata
        ) VALUES($1,$2,$3,$4,$5,$6,$7,0,'wiki-stale-test',0,35,$8,'{}'::jsonb)
        """,
        occurrence_id,
        tenant,
        f"{tenant}:{key}",
        document_id,
        parent_id,
        child_id,
        index,
        page,
    )


async def _seed(conn: asyncpg.Connection, tenant: str) -> _SeedIds:
    ids = _SeedIds(
        tenant=tenant,
        doc_a=uuid4(),
        doc_b=uuid4(),
        doc_legacy=uuid4(),
        parent_a=uuid4(),
        parent_b=uuid4(),
        parent_legacy=uuid4(),
        child_shared=uuid4(),
        child_legacy=uuid4(),
        occurrence_a=uuid4(),
        occurrence_b=uuid4(),
        evidence_uuid=uuid4(),
        citation_uuid=uuid4(),
        evidence_id="ev-wiki-stale-history",
        citation_id="cit-wiki-stale-history",
    )
    await conn.execute(
        "INSERT INTO rag_tenants(id, display_name) VALUES($1, 'Wiki stale history')",
        tenant,
    )
    await _insert_document(
        conn,
        tenant=tenant,
        document_id=ids.doc_a,
        hash_suffix="doc-a",
        file_name="active-a.md",
        title="Active A",
        collection="collection-a",
        stale=False,
    )
    await _insert_document(
        conn,
        tenant=tenant,
        document_id=ids.doc_b,
        hash_suffix="doc-b",
        file_name="stale-b.md",
        title="Stale Historical B",
        collection="collection-b",
        stale=True,
    )
    await _insert_document(
        conn,
        tenant=tenant,
        document_id=ids.doc_legacy,
        hash_suffix="doc-legacy",
        file_name="legacy-stale.md",
        title="Legacy Stale Historical",
        collection="collection-b",
        stale=True,
    )
    await _insert_parent(
        conn,
        tenant=tenant,
        document_id=ids.doc_a,
        parent_id=ids.parent_a,
        text="Shared active parent",
        page=4,
    )
    await _insert_parent(
        conn,
        tenant=tenant,
        document_id=ids.doc_b,
        parent_id=ids.parent_b,
        text="Shared stale parent",
        page=7,
    )
    await _insert_parent(
        conn,
        tenant=tenant,
        document_id=ids.doc_legacy,
        parent_id=ids.parent_legacy,
        text="Legacy stale parent",
        page=8,
    )
    shared_text = "Shared quote appears in two documents."
    await _insert_child(
        conn,
        tenant=tenant,
        document_id=ids.doc_a,
        parent_id=ids.parent_a,
        child_id=ids.child_shared,
        text=shared_text,
        content_hash=f"{tenant}-shared-content",
        page=4,
    )
    await _insert_child(
        conn,
        tenant=tenant,
        document_id=ids.doc_legacy,
        parent_id=ids.parent_legacy,
        child_id=ids.child_legacy,
        text="Legacy stale chunk without occurrence.",
        content_hash=f"{tenant}-legacy-stale-content",
        page=8,
    )
    await _insert_occurrence(
        conn,
        tenant=tenant,
        occurrence_id=ids.occurrence_a,
        document_id=ids.doc_a,
        parent_id=ids.parent_a,
        child_id=ids.child_shared,
        key="occ-a",
        index=1,
        page=4,
    )
    await _insert_occurrence(
        conn,
        tenant=tenant,
        occurrence_id=ids.occurrence_b,
        document_id=ids.doc_b,
        parent_id=ids.parent_b,
        child_id=ids.child_shared,
        key="occ-b",
        index=3,
        page=7,
    )
    await conn.execute(
        """
        INSERT INTO rag_evidence_links(
            id, evidence_id, tenant_id, document_id, page_no, chunk_id,
            span_start, span_end, evidence_text, owner_type, owner_public_id,
            extractor_id, confidence, checksum, page_start, page_end, char_start, char_end,
            weight, citation_label, occurrence_id, metadata
        ) VALUES($1,$2,$3,$4,7,$5,0,35,'Shared quote appears in two documents.',
                 'claim','claim-wiki-stale','wiki-live',0.99,'checksum',7,7,0,35,0.99,
                 '[stale-history]',$6,$7::jsonb)
        """,
        ids.evidence_uuid,
        ids.evidence_id,
        tenant,
        ids.doc_b,
        ids.child_shared,
        ids.occurrence_b,
        json.dumps({"quote": "Shared quote appears in two documents."}),
    )
    await conn.execute(
        """
        INSERT INTO rag_answer_citations(
            id, citation_id, tenant_id, evidence_id, query_trace_id, trace_id, document_id,
            chunk_id, label, citation_label, text_snippet, evidence_ids, occurrence_id, metadata
        ) VALUES($1,$2,$3,$4,'trace-wiki-stale','trace-wiki-stale',$5,$6,
                 '[stale-history]','[stale-history]','Shared quote appears in two documents.',
                 $7::text[],$8,$9::jsonb)
        """,
        ids.citation_uuid,
        ids.citation_id,
        tenant,
        ids.evidence_uuid,
        ids.doc_b,
        ids.child_shared,
        [ids.evidence_id],
        ids.occurrence_b,
        json.dumps({"claim_ids": ["claim-wiki-stale"]}),
    )
    return ids


async def _seed_other_tenant(conn: asyncpg.Connection, tenant: str) -> _OtherTenantIds:
    ids = _OtherTenantIds(tenant=tenant, doc=uuid4(), parent=uuid4(), child=uuid4())
    await conn.execute(
        "INSERT INTO rag_tenants(id, display_name) VALUES($1, 'Wiki stale other tenant')",
        tenant,
    )
    await _insert_document(
        conn,
        tenant=tenant,
        document_id=ids.doc,
        hash_suffix="doc-b",
        file_name="other-tenant-b.md",
        title="Other tenant B",
        collection="collection-b",
        stale=True,
    )
    await _insert_parent(
        conn,
        tenant=tenant,
        document_id=ids.doc,
        parent_id=ids.parent,
        text="Other tenant parent",
        page=9,
    )
    await _insert_child(
        conn,
        tenant=tenant,
        document_id=ids.doc,
        parent_id=ids.parent,
        child_id=ids.child,
        text="Other tenant stale chunk must not leak.",
        content_hash=f"{tenant}-other-stale-content",
        page=9,
    )
    return ids


@asynccontextmanager
async def _scratch_runtime_pool() -> AsyncIterator[tuple[asyncpg.Pool, asyncpg.Connection]]:
    dsn = _configured_admin_dsn()
    db_name = _identifier("wikistaledb_")
    role = _identifier("wikistalerole_")
    password = "pw_" + uuid4().hex
    admin = await asyncpg.connect(dsn)
    scratch_dsn = _database_dsn(dsn, db_name)
    runtime_dsn = _role_dsn(dsn, db_name, role, password)
    conn: asyncpg.Connection | None = None
    pool: asyncpg.Pool | None = None
    database_created = False
    role_created = False
    try:
        await admin.execute(f"CREATE DATABASE {_quote_ident(db_name)}")
        database_created = True
        await admin.execute(
            f"CREATE ROLE {_quote_ident(role)} LOGIN PASSWORD '{password}' NOSUPERUSER NOBYPASSRLS"
        )
        role_created = True
        conn = await asyncpg.connect(scratch_dsn)
        await apply_migrations(conn, discover_migrations(), target=15)
        await admin.execute(f"GRANT thr_runtime TO {_quote_ident(role)}")
        pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=2)
        yield pool, conn
    finally:
        if pool is not None:
            await pool.close()
        if conn is not None:
            await conn.close()
        if database_created:
            await admin.execute(f"DROP DATABASE {_quote_ident(db_name)} WITH (FORCE)")
        if role_created:
            await admin.execute(f"DROP ROLE {_quote_ident(role)}")
        await admin.close()


def test_live_dsn_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THR_WIKI_EXPORT_STALE_LIVE_DSN", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:55439/postgres")

    with pytest.raises(pytest.skip.Exception):
        _configured_admin_dsn()


def test_live_dsn_rejects_non_loopback_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "THR_WIKI_EXPORT_STALE_LIVE_DSN",
        "postgresql://postgres:postgres@192.0.2.10:5432/postgres",
    )

    with pytest.raises(RuntimeError, match="loopback"):
        _configured_admin_dsn()


@pytest.mark.asyncio
async def test_live_wiki_export_preserves_requested_stale_document_chunks() -> None:
    async with _scratch_runtime_pool() as (pool, provision_conn):
        tenant = "wiki_stale_live_" + uuid4().hex[:8]
        other_tenant = "wiki_stale_other_" + uuid4().hex[:8]
        ids = await _seed(provision_conn, tenant)
        other_ids = await _seed_other_tenant(provision_conn, other_tenant)

        async with TenantScopedPool(pool).for_tenant(tenant).acquire() as conn:
            live_view_rows = await conn.fetch(
                """
                SELECT child_id::text, occurrence_id::text, document_id::text
                FROM rag_retrieval_occurrences
                WHERE tenant_id=$1 AND document_id = ANY($2::uuid[])
                ORDER BY document_id::text, occurrence_id::text NULLS LAST
                """,
                tenant,
                [ids.doc_a, ids.doc_b, ids.doc_legacy],
            )
        assert [(row["document_id"], row["occurrence_id"]) for row in live_view_rows] == [
            (str(ids.doc_a), str(ids.occurrence_a))
        ]

        repo = AsyncPGWikiExportSnapshotRepository(pool=pool)
        snapshot_b = await repo.load_snapshot(tenant, "collection-b")

        assert [document.document_id for document in snapshot_b.documents] == sorted(
            [str(ids.doc_b), str(ids.doc_legacy)]
        )
        assert [
            (chunk.document_id, chunk.chunk_id, chunk.occurrence_id) for chunk in snapshot_b.chunks
        ] == sorted(
            [
                (str(ids.doc_b), str(ids.child_shared), str(ids.occurrence_b)),
                (str(ids.doc_legacy), str(ids.child_legacy), None),
            ],
            key=lambda item: item[0],
        )
        chunks_by_document = {chunk.document_id: chunk for chunk in snapshot_b.chunks}
        assert chunks_by_document[str(ids.doc_b)].text == "Shared quote appears in two documents."
        assert chunks_by_document[str(ids.doc_b)].page == 7
        assert (
            chunks_by_document[str(ids.doc_legacy)].text == "Legacy stale chunk without occurrence."
        )
        assert [evidence.evidence_id for evidence in snapshot_b.evidence_links] == [ids.evidence_id]
        assert snapshot_b.evidence_links[0].occurrence_id == str(ids.occurrence_b)
        assert [citation.citation_id for citation in snapshot_b.citations] == [ids.citation_id]
        assert snapshot_b.citations[0].occurrence_id == str(ids.occurrence_b)

        snapshot_a = await repo.load_snapshot(tenant, "collection-a")
        assert [document.document_id for document in snapshot_a.documents] == [str(ids.doc_a)]
        assert [(chunk.document_id, chunk.occurrence_id) for chunk in snapshot_a.chunks] == [
            (str(ids.doc_a), str(ids.occurrence_a))
        ]
        assert "Legacy stale chunk without occurrence." not in {
            chunk.text for chunk in snapshot_a.chunks
        }

        async with TenantScopedPool(pool).for_tenant(tenant).acquire() as conn:
            mixed_requested_chunks = await repo._load_chunks(
                conn,
                tenant,
                (str(ids.doc_b), str(other_ids.doc)),
            )
        assert [
            (chunk.tenant_id, chunk.document_id, chunk.text) for chunk in mixed_requested_chunks
        ] == [(tenant, str(ids.doc_b), "Shared quote appears in two documents.")]
        assert all(chunk.tenant_id == tenant for chunk in mixed_requested_chunks)
