from __future__ import annotations

import hashlib
import json
import os
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg
import pytest
from fastapi.testclient import TestClient

from dashboard.backend import main

_TABLES = (
    "rag_chunk_occurrences",
    "rag_document_sources",
    "rag_document_collections",
    "rag_child_chunks",
    "rag_parent_chunks",
    "rag_documents",
)


def _dsn() -> str:
    value = os.environ.get("THR_OBSIDIAN_API_OCCURRENCE_COUNTS_DSN")
    if not value:
        pytest.skip(
            "set THR_OBSIDIAN_API_OCCURRENCE_COUNTS_DSN for synthetic PostgreSQL live proof"
        )
    parsed = urlparse(value)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("Obsidian live proof requires an explicit loopback PostgreSQL DSN")
    expected_db = os.environ.get("THR_OBSIDIAN_API_OCCURRENCE_COUNTS_EXPECTED_DB")
    if not expected_db or parsed.path.removeprefix("/") != expected_db:
        pytest.fail("Obsidian live proof requires the explicitly expected scratch database")
    return value


def _u(name: str) -> UUID:
    return uuid5(NAMESPACE_URL, name)


class _URLAcquire(AbstractAsyncContextManager[asyncpg.Connection]):
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._conn: asyncpg.Connection | None = None

    async def __aenter__(self) -> asyncpg.Connection:
        self._conn = await asyncpg.connect(self._dsn)
        return self._conn

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._conn is not None:
            await self._conn.close()


class _URLPool:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def acquire(self, **_kwargs: Any) -> _URLAcquire:
        return _URLAcquire(self.dsn)


# The dashboard treats modules named test_* as fake pools and skips TenantScopedPool.
# Keep these live helpers outside that bypass so endpoint reads exercise RLS context.
_URLAcquire.__module__ = "obsidian_api_occurrence_live_pool"
_URLPool.__module__ = "obsidian_api_occurrence_live_pool"


async def _cleanup(conn: asyncpg.Connection, tenants: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tenant in tenants:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant)
        for table in _TABLES:
            result = await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant)
            counts[f"{tenant}:{table}"] = int(result.rsplit(" ", 1)[-1])
    return counts


async def _leftovers(conn: asyncpg.Connection, tenants: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tenant in tenants:
        await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant)
        for table in _TABLES:
            counts[f"{tenant}:{table}"] = await conn.fetchval(
                f"SELECT COUNT(*) FROM {table} WHERE tenant_id = $1", tenant
            )
    return counts


async def _seed(
    conn: asyncpg.Connection, tenant: str, suffix: str, *, tenant_b: bool = False
) -> dict[str, str]:
    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant)
    doc = _u(f"{suffix}:{tenant}:doc")
    parent = _u(f"{suffix}:{tenant}:parent")
    child = _u(f"{suffix}:{tenant}:child")
    occ1 = _u(f"{suffix}:{tenant}:occurrence:1")
    occ2 = _u(f"{suffix}:{tenant}:occurrence:2")
    digest = hashlib.sha256(f"{suffix}:{tenant}:shared-doc".encode()).hexdigest()
    document_metadata = {
        "obsidian": {
            "vault_id": "vault-live",
            "vault_name": "Vault Live",
            "note_path": "Legacy/Only.md" if tenant_b else "Shared/Primary.md",
            "note_title": "Legacy only" if tenant_b else "Shared primary",
            "source_hash": digest,
            "sync_schema_version": "obsidian-sync/v1",
        }
    }
    await conn.execute(
        """
        INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, file_path, mime_type,
                                  collection, title, ingestion_status, metadata)
        VALUES($1,$2,$3,$4,$5,'text/markdown','obsidian',$6,'completed',$7::jsonb)
        """,
        doc,
        tenant,
        digest,
        f"{tenant}-shared.md",
        f"/synthetic/{tenant}/shared.md",
        "Tenant B note" if tenant_b else "Shared primary",
        json.dumps(document_metadata),
    )
    await conn.execute(
        "INSERT INTO rag_document_collections(tenant_id, document_id, collection) VALUES($1,$2,$3)",
        tenant,
        doc,
        "obsidian",
    )
    await conn.execute(
        """
        INSERT INTO rag_parent_chunks(id, tenant_id, document_id, index_in_document, text, token_count, metadata)
        VALUES($1,$2,$3,0,$4,4,'{}'::jsonb)
        """,
        parent,
        tenant,
        doc,
        f"parent {tenant}",
    )
    await conn.execute(
        """
        INSERT INTO rag_child_chunks(id, tenant_id, parent_id, document_id, index_in_parent, text, token_count,
                                     start_char_offset, end_char_offset, page, modality, content_hash, metadata)
        VALUES($1,$2,$3,$4,0,$5,4,0,40,1,'text',$6,'{}'::jsonb)
        """,
        child,
        tenant,
        parent,
        doc,
        f"repeated child {tenant}",
        hashlib.sha256(f"{suffix}:{tenant}:child-content".encode()).hexdigest(),
    )
    for idx, occurrence in enumerate((occ1, occ2)):
        await conn.execute(
            """
            INSERT INTO rag_chunk_occurrences(id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                                              index_in_document, index_in_parent, chunker_version,
                                              start_char_offset, end_char_offset, page, metadata)
            VALUES($1,$2,$3,$4,$5,$6,$7,$7,'obsidian-api-occurrence-live',$8,$9,1,'{}'::jsonb)
            """,
            occurrence,
            tenant,
            f"{suffix}:{tenant}:occ:{idx}",
            doc,
            parent,
            child,
            idx,
            idx * 41,
            idx * 41 + 40,
        )
    sources = (
        [("source-b", "Shared/BetaTenant.md", "Tenant B note", False)]
        if tenant_b
        else [
            ("source-alpha", "Shared/Alpha.md", "Alpha note", False),
            ("source-beta", "Shared/Beta.md", "Beta note", False),
            ("source-stale", "Shared/Stale.md", "Stale note", True),
        ]
    )
    for source_id, note_path, note_title, stale in sources:
        obsidian = {
            "vault_id": "vault-live",
            "vault_name": "Vault Live",
            "note_path": note_path,
            "note_title": note_title,
            "source_hash": digest,
            "sync_schema_version": "obsidian-sync/v1",
        }
        if stale:
            obsidian["stale"] = "true"
        await conn.execute(
            """
            INSERT INTO rag_document_sources(
                tenant_id, document_id, source_id, source_kind, canonical_source, file_name, file_path, metadata
            ) VALUES($1,$2,$3,'obsidian',$4,$5,$6,$7::jsonb)
            """,
            tenant,
            doc,
            source_id,
            f"obsidian://vault-live/{note_path}",
            Path(note_path).name,
            f"/synthetic/{tenant}/{note_path}",
            json.dumps({"obsidian": obsidian}),
        )
    return {
        "doc": str(doc),
        "parent": str(parent),
        "child": str(child),
        "occ1": str(occ1),
        "occ2": str(occ2),
    }


@pytest.mark.asyncio
async def test_obsidian_api_counts_repeated_occurrences_without_legacy_phantom_and_filters_tenants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = _dsn()
    suffix = "obsapi_endpoint_" + hashlib.sha256(os.urandom(16)).hexdigest()[:12]
    tenant_a = f"{suffix}_tenant_a"
    tenant_b = f"{suffix}_tenant_b"
    conn = await asyncpg.connect(dsn)
    leftovers: dict[str, int] = {}
    try:
        async with conn.transaction():
            ids_a = await _seed(conn, tenant_a, suffix)
            await _seed(conn, tenant_b, suffix, tenant_b=True)

        async def _authorize(
            request: Any, fallback: str = "default", *, pool: Any | None = None
        ) -> str:
            selected = request.headers.get("X-Tenant-ID") or fallback
            allowed = {
                part.strip()
                for part in request.headers.get("X-Subject-Tenants", "").split(",")
                if part.strip()
            }
            if allowed and selected not in allowed and "*" not in allowed:
                from fastapi import HTTPException

                raise HTTPException(
                    status_code=403, detail={"reason": "subject_tenant_not_allowed"}
                )
            return selected

        monkeypatch.setattr(main, "_authorized_route_tenant", _authorize)
        monkeypatch.setattr(main, "_rate_limit_authorized_tenant", _authorize)
        monkeypatch.setattr(main, "_dashboard_rate_limiter", lambda: main.RateLimiter())
        overrides: dict[Any, Any] = main.app.dependency_overrides
        monkeypatch.setitem(overrides, main.get_db_pool, lambda: _URLPool(dsn))
        headers_a = {
            "X-Tenant-ID": tenant_a,
            "X-Subject-ID": "alice",
            "X-Subject-Tenants": tenant_a,
        }
        headers_b = {"X-Tenant-ID": tenant_b, "X-Subject-ID": "bob", "X-Subject-Tenants": tenant_b}
        # This endpoint proof excludes startup workers; crash recovery has its own scratch suite.
        client = TestClient(main.app)
        try:
            list_a = client.get("/v1/obsidian/notes?vault_id=vault-live", headers=headers_a)
            detail_alpha = client.get(
                "/v1/obsidian/notes/vault-live/Shared%2FAlpha.md", headers=headers_a
            )
            list_b = client.get("/v1/obsidian/notes?vault_id=vault-live", headers=headers_b)
        finally:
            client.close()

        assert list_a.status_code == 200, list_a.text
        assert detail_alpha.status_code == 200, {"detail": detail_alpha.text, "list": list_a.text}
        assert list_b.status_code == 200, list_b.text
        notes_a = list_a.json()["notes"]
        paths_a = sorted(note["note_path"] for note in notes_a)
        assert paths_a == ["Shared/Alpha.md", "Shared/Beta.md"]
        assert "Shared/Primary.md" not in paths_a
        assert "Shared/Stale.md" not in paths_a
        assert {note["note_path"]: note["chunk_count"] for note in notes_a} == {
            "Shared/Alpha.md": 2,
            "Shared/Beta.md": 2,
        }
        assert detail_alpha.json()["note"]["chunk_count"] == 2
        notes_b = list_b.json()["notes"]
        assert [note["note_path"] for note in notes_b] == ["Shared/BetaTenant.md"]
        assert all(note["tenant_id"] == tenant_a for note in notes_a)
        assert all(note["tenant_id"] == tenant_b for note in notes_b)
        assert ids_a["occ1"] != ids_a["occ2"]
    finally:
        async with conn.transaction():
            await _cleanup(conn, [tenant_a, tenant_b])
        async with conn.transaction():
            leftovers = await _leftovers(conn, [tenant_a, tenant_b])
        await conn.close()
        assert all(count == 0 for count in leftovers.values()), leftovers
