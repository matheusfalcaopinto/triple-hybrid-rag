# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false, reportUnknownVariableType=false
"""Idempotent Obsidian vault synchronization.

This module consumes the explicit Obsidian parser and vault manifest contracts and
writes notes into the existing document/chunk tables without changing generic
Markdown ingestion behavior.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any, cast
from uuid import UUID

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.chunker import HierarchicalChunker
from triple_hybrid_rag.ingestion.obsidian import (
    ObsidianParsedNote,
    ObsidianVaultSnapshotManifest,
    _normalize_link_target,
    _stable_note_path,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import (
    CHUNKER_CONTRACT_VERSION,
    IDENTITY_CONTRACT_VERSION,
    ChildChunk,
    DocumentIdentity,
    ParentChunk,
    SourceKind,
    resolve_chunk_occurrence_id,
    resolve_identity,
)

logger = logging.getLogger(__name__)

OBSIDIAN_SYNC_SCHEMA_VERSION = "obsidian-sync/v1"


@dataclass(frozen=True)
class ObsidianSyncNote:
    """Parsed Obsidian note ready for durable synchronization."""

    path: str
    parsed: ObsidianParsedNote


@dataclass(frozen=True)
class ObsidianSyncRequest:
    """Input contract for synchronizing a parsed Obsidian vault snapshot."""

    tenant_id: str
    vault_name: str
    manifest: ObsidianVaultSnapshotManifest
    notes: list[ObsidianSyncNote]
    vault_id: str | None = None
    source_fingerprint: str | None = None
    upload_id: str | None = None
    collection: str = "obsidian"
    import_run_id: str | None = None


@dataclass(frozen=True)
class ObsidianSyncResult:
    """JSON-safe synchronization summary."""

    tenant_id: str
    vault_id: str
    vault_name: str
    notes: int = 0
    chunks: int = 0
    tags: int = 0
    links: int = 0
    backlinks: int = 0
    embeds: int = 0
    unresolved_links: int = 0
    stale_notes: int = 0
    stale_note_paths: list[str] = field(default_factory=list)
    skipped_notes: int = 0
    errors: list[str] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        """Return a stable JSON-ready result payload."""

        return asdict(self)


class ObsidianSyncService:
    """Synchronize parsed Obsidian notes into RAG document and chunk tables."""

    def __init__(
        self,
        *,
        pool: Any,
        config: RAGConfig | None = None,
        chunker: HierarchicalChunker | None = None,
    ) -> None:
        self.pool = pool
        self.config = config or RAGConfig()
        self.chunker = chunker or HierarchicalChunker(config=self.config)

    async def sync(self, request: ObsidianSyncRequest) -> ObsidianSyncResult:
        """Synchronize a vault snapshot idempotently.

        Args:
            request: Parsed notes plus the manifest describing the current vault snapshot.

        Returns:
            Counts for synchronized notes, chunks, links, stale notes, skipped notes, and errors.
        """

        vault_id = _resolve_vault_id(request)
        manifest_paths = {_stable_note_path(file.path) for file in request.manifest.files}
        note_by_path = self._normalize_notes(request.notes)
        backlinks = _count_backlinks(note_by_path)

        counts: dict[str, int] = {
            "notes": 0,
            "chunks": 0,
            "tags": 0,
            "links": 0,
            "backlinks": sum(backlinks.values()),
            "embeds": 0,
            "unresolved_links": 0,
            "stale_notes": 0,
            "skipped_notes": 0,
        }
        errors: list[str] = []

        scoped_pool = TenantScopedPool(self.pool, request.tenant_id)
        async with scoped_pool.acquire() as conn:
            async with conn.transaction():
                await _lock_obsidian_tenant_sync(conn, request.tenant_id)
                for note_path, note in note_by_path.items():
                    note_transaction = conn.transaction()
                    await note_transaction.start()
                    try:
                        note_counts = await self._sync_note(
                            conn=conn,
                            request=request,
                            vault_id=vault_id,
                            note_path=note_path,
                            note=note,
                            backlink_count=backlinks.get(note_path, 0),
                        )
                    except Exception as exc:  # pragma: no cover - defensive DB failure path
                        await note_transaction.rollback()
                        logger.exception("Failed to sync Obsidian note %s: %s", note_path, exc)
                        errors.append(f"{note_path}: {exc}")
                        continue
                    await note_transaction.commit()
                    for key, value in note_counts.items():
                        counts[key] += value

                stale_note_paths = await self._mark_stale_missing_notes(
                    conn=conn,
                    tenant_id=request.tenant_id,
                    vault_id=vault_id,
                    present_paths=manifest_paths,
                )
                counts["stale_notes"] = len(stale_note_paths)

        return ObsidianSyncResult(
            stale_note_paths=stale_note_paths,
            tenant_id=request.tenant_id,
            vault_id=vault_id,
            vault_name=request.vault_name,
            errors=errors,
            **counts,
        )

    def _normalize_notes(self, notes: list[ObsidianSyncNote]) -> dict[str, ObsidianSyncNote]:
        note_by_path: dict[str, ObsidianSyncNote] = {}
        for note in notes:
            note_by_path[_stable_note_path(note.path)] = note
        return dict(sorted(note_by_path.items(), key=lambda item: item[0].casefold()))

    async def _sync_note(
        self,
        *,
        conn: Any,
        request: ObsidianSyncRequest,
        vault_id: str,
        note_path: str,
        note: ObsidianSyncNote,
        backlink_count: int,
    ) -> dict[str, int]:
        obsidian = _obsidian_payload(note.parsed.metadata)
        source_hash = str(obsidian.get("source_hash") or _hash_text(note.parsed.body_text))
        file_name = PurePosixPath(note_path).name
        file_path = f"obsidian://{vault_id}/{note_path}"
        title = str(obsidian.get("note_title") or PurePosixPath(note_path).stem)
        tags = cast(list[str], obsidian.get("tags", []))
        source_identity = _note_source_identity(
            tenant_id=request.tenant_id,
            file_path=file_path,
            source_hash=source_hash,
        )
        existing = await _fetch_existing_document(
            conn=conn,
            tenant_id=request.tenant_id,
            vault_id=vault_id,
            note_path=note_path,
            source_hash=source_hash,
            source_identity=source_identity,
        )
        document_id = UUID(str(existing["id"])) if existing else source_identity.document_id.value
        existing_match_kind = _row_match_kind(existing) if existing is not None else ""
        metadata = _document_metadata(
            request=request,
            vault_id=vault_id,
            note_path=note_path,
            obsidian=obsidian,
            source_hash=source_hash,
            backlink_count=backlink_count,
            source_identity=source_identity,
        )
        can_reuse_existing = existing_match_kind in {"current_source", "content"}
        if existing is not None and existing_match_kind == "legacy":
            can_reuse_existing = _row_obsidian(existing).get("source_hash") == source_hash
        if can_reuse_existing:
            assert existing is not None
            if existing_match_kind == "current_source" or _row_obsidian(existing):
                await _clear_stale(conn, existing["id"])
            await _supersede_previous_source_documents(
                conn=conn,
                tenant_id=request.tenant_id,
                vault_id=vault_id,
                note_path=note_path,
                superseded_by_document_id=document_id,
                superseded_by_source_hash=source_hash,
            )
            await _upsert_document_source(
                conn=conn,
                tenant_id=request.tenant_id,
                document_id=document_id,
                source_identity=source_identity,
                file_name=file_name,
                file_path=file_path,
                metadata=metadata,
            )
            await _upsert_document_collection(
                conn=conn,
                tenant_id=request.tenant_id,
                document_id=document_id,
                collection=request.collection,
            )
            if await _document_has_chunks(
                conn=conn, tenant_id=request.tenant_id, document_id=document_id
            ):
                return {"skipped_notes": 1}

        parent_chunks, child_chunks = self.chunker.split_document(
            text=note.parsed.body_text,
            document_id=document_id,
            tenant_id=request.tenant_id,
        )
        _attach_obsidian_metadata(
            parent_chunks=parent_chunks,
            child_chunks=child_chunks,
            note_path=note_path,
            vault_id=vault_id,
            obsidian=obsidian,
            source_hash=source_hash,
        )

        file_hash = source_hash

        if existing_match_kind == "legacy":
            await _update_document(
                conn=conn,
                document_id=document_id,
                file_hash=file_hash,
                source_identity=source_identity,
                file_name=file_name,
                file_path=file_path,
                collection=request.collection,
                title=title,
                tags=tags,
                metadata=metadata,
            )
        elif not existing:
            await _insert_document(
                conn=conn,
                document_id=document_id,
                tenant_id=request.tenant_id,
                file_hash=file_hash,
                source_identity=source_identity,
                file_name=file_name,
                file_path=file_path,
                collection=request.collection,
                title=title,
                tags=tags,
                metadata=metadata,
            )
        await _supersede_previous_source_documents(
            conn=conn,
            tenant_id=request.tenant_id,
            vault_id=vault_id,
            note_path=note_path,
            superseded_by_document_id=document_id,
            superseded_by_source_hash=source_hash,
        )
        await _upsert_document_source(
            conn=conn,
            tenant_id=request.tenant_id,
            document_id=document_id,
            source_identity=source_identity,
            file_name=file_name,
            file_path=file_path,
            metadata=metadata,
        )
        await _upsert_document_collection(
            conn=conn,
            tenant_id=request.tenant_id,
            document_id=document_id,
            collection=request.collection,
        )

        await _insert_chunks(
            conn,
            parent_chunks,
            child_chunks,
            request.tenant_id,
            vault_id,
            note_path,
            str(source_identity.source_id),
        )
        return {
            "notes": 1,
            "chunks": len(parent_chunks) + len(child_chunks),
            "tags": len(cast(list[object], obsidian.get("tags", []))),
            "links": len(cast(list[object], obsidian.get("wikilinks", []))),
            "embeds": len(cast(list[object], obsidian.get("embeds", []))),
            "unresolved_links": len(cast(list[object], obsidian.get("unresolved_links", []))),
        }

    async def _mark_stale_missing_notes(
        self,
        *,
        conn: Any,
        tenant_id: str,
        vault_id: str,
        present_paths: set[str],
    ) -> list[str]:
        existing_paths = await conn.fetch(
            """
            SELECT d.id, d.metadata, ds.source_id, ds.metadata AS source_metadata
            FROM rag_documents d
            LEFT JOIN rag_document_sources ds
              ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
             AND ds.metadata #>> '{obsidian,vault_id}' = $2
             AND COALESCE(ds.metadata #>> '{obsidian,sync_schema_version}', '') = $3
            WHERE d.tenant_id = $1
              AND (
                COALESCE(d.metadata #>> '{obsidian,vault_id}', '') = $2
                OR ds.source_id IS NOT NULL
              )
              AND (
                COALESCE(d.metadata #>> '{obsidian,sync_schema_version}', '') = $3
                OR ds.source_id IS NOT NULL
              )
            """,
            tenant_id,
            vault_id,
            OBSIDIAN_SYNC_SCHEMA_VERSION,
        )
        stale_note_paths: list[str] = []
        seen_missing: set[tuple[str, str]] = set()
        for row in existing_paths:
            source_metadata = _row_source_metadata(row)
            source_obsidian = _metadata_obsidian(source_metadata)
            obsidian = source_obsidian or _row_obsidian(row)
            note_path = str(obsidian.get("note_path") or "")
            if obsidian.get("stale") is True:
                continue
            if not note_path or note_path in present_paths:
                continue
            missing_key = (str(row["id"]), note_path)
            if missing_key in seen_missing:
                continue
            seen_missing.add(missing_key)
            if row.get("source_id") is not None:
                source_obsidian["stale"] = True
                source_metadata["obsidian"] = source_obsidian
                await conn.execute(
                    """
                    UPDATE rag_document_sources
                    SET metadata = $4::jsonb
                    WHERE tenant_id = $1 AND document_id = $2 AND source_id = $3
                    """,
                    tenant_id,
                    row["id"],
                    row["source_id"],
                    json.dumps(source_metadata),
                )
                if await _document_has_active_obsidian_source(
                    conn=conn, tenant_id=tenant_id, document_id=row["id"], vault_id=vault_id
                ):
                    stale_note_paths.append(note_path)
                    continue
            metadata = _row_metadata(row)
            obsidian = _row_obsidian(row)
            obsidian["stale"] = True
            metadata["obsidian"] = obsidian
            await conn.execute(
                """
                UPDATE rag_documents
                SET metadata = $2::jsonb,
                    ingestion_status = 'completed',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = $1
                """,
                row["id"],
                json.dumps(metadata),
            )
            await conn.execute(
                """
                UPDATE rag_parent_chunks
                SET metadata = jsonb_set(
                    COALESCE(metadata, '{}'::jsonb),
                    '{obsidian,stale}',
                    'true'::jsonb,
                    true
                )
                WHERE document_id = $1 AND tenant_id = $2
                """,
                row["id"],
                tenant_id,
            )
            await conn.execute(
                """
                UPDATE rag_child_chunks
                SET metadata = jsonb_set(
                    COALESCE(metadata, '{}'::jsonb),
                    '{obsidian,stale}',
                    'true'::jsonb,
                    true
                )
                WHERE document_id = $1 AND tenant_id = $2
                """,
                row["id"],
                tenant_id,
            )
            stale_note_paths.append(note_path)
        return sorted(stale_note_paths, key=str.casefold)


def _resolve_vault_id(request: ObsidianSyncRequest) -> str:
    explicit = (request.vault_id or request.manifest.vault_id or "").strip()
    if explicit:
        return explicit
    fingerprint = request.source_fingerprint or request.upload_id or request.manifest.snapshot_id
    material = f"{request.vault_name}:{fingerprint}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
    return f"obsidian-{_slug(request.vault_name)}-{digest}"


def _slug(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")
    return "-".join(part for part in cleaned.split("-") if part) or "vault"


def _obsidian_payload(metadata: dict[str, object]) -> dict[str, Any]:
    obsidian = metadata.get("obsidian")
    if not isinstance(obsidian, dict):
        raise ValueError("Parsed note metadata must contain metadata.obsidian")
    return dict(cast(dict[str, Any], obsidian))


def _document_metadata(
    *,
    request: ObsidianSyncRequest,
    vault_id: str,
    note_path: str,
    obsidian: dict[str, Any],
    source_hash: str,
    backlink_count: int,
    source_identity: DocumentIdentity,
) -> dict[str, Any]:
    metadata_obsidian = dict(obsidian)
    metadata_obsidian.update(
        {
            "vault_id": vault_id,
            "vault_name": request.vault_name,
            "note_path": note_path,
            "source_hash": source_hash,
            "identity": _identity(request.tenant_id, vault_id, note_path),
            "source_id": str(source_identity.source_id),
            "canonical_source": source_identity.metadata["canonical_source"],
            "identity_contract": IDENTITY_CONTRACT_VERSION,
            "sync_schema_version": OBSIDIAN_SYNC_SCHEMA_VERSION,
            "manifest_schema_version": request.manifest.schema_version,
            "snapshot_id": request.manifest.snapshot_id,
            "source_kind": request.manifest.source_kind,
            "import_run_id": request.import_run_id or obsidian.get("import_run_id"),
            "backlinks": backlink_count,
            "stale": False,
        }
    )
    if request.source_fingerprint:
        metadata_obsidian["source_fingerprint"] = request.source_fingerprint
    if request.upload_id:
        metadata_obsidian["upload_id"] = request.upload_id
    return {"obsidian": metadata_obsidian}


def _note_source_identity(*, tenant_id: str, file_path: str, source_hash: str) -> DocumentIdentity:
    return resolve_identity(
        file_path,
        sha256_content_hash=source_hash,
        tenant_id=tenant_id,
        source_kind=SourceKind.URL,
    )


async def _lock_obsidian_tenant_sync(conn: Any, tenant_id: str) -> None:
    """Serialize concurrent Obsidian writes for one tenant for this transaction."""

    await conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"obsidian-sync:{tenant_id}",
    )


def _source_row_metadata(
    *, metadata: dict[str, Any], source_identity: DocumentIdentity, document_id: UUID
) -> dict[str, Any]:
    return {
        **source_identity.metadata,
        "source_id": str(source_identity.source_id),
        "document_id": str(document_id),
        "obsidian": metadata.get("obsidian", {}),
    }


def _chunk_obsidian_metadata(
    *,
    note_path: str,
    vault_id: str,
    obsidian: dict[str, Any],
    source_hash: str,
    chunk_hash: str | None = None,
) -> dict[str, Any]:
    payload = {
        "vault_id": vault_id,
        "vault_name": obsidian.get("vault_name"),
        "note_path": note_path,
        "note_title": obsidian.get("note_title"),
        "source_hash": source_hash,
        "chunk_generation_id": source_hash,
        "tags": obsidian.get("tags", []),
        "aliases": obsidian.get("aliases", []),
        "sync_schema_version": OBSIDIAN_SYNC_SCHEMA_VERSION,
        "stale": False,
    }
    if chunk_hash:
        payload["chunk_content_hash"] = chunk_hash
    return {"obsidian": payload}


def _merge_chunk_metadata(
    chunk_metadata: dict[str, Any], obsidian_metadata: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(chunk_metadata)
    merged.update(obsidian_metadata)
    return merged


def _attach_obsidian_metadata(
    *,
    parent_chunks: list[ParentChunk],
    child_chunks: list[ChildChunk],
    note_path: str,
    vault_id: str,
    obsidian: dict[str, Any],
    source_hash: str,
) -> None:
    for parent in parent_chunks:
        parent.metadata = _merge_chunk_metadata(
            parent.metadata,
            _chunk_obsidian_metadata(
                note_path=note_path,
                vault_id=vault_id,
                obsidian=obsidian,
                source_hash=source_hash,
            ),
        )
    for child in child_chunks:
        original_hash = child.content_hash or _hash_text(child.text)
        child.content_hash = _identity_content_hash(
            vault_id, note_path, source_hash, str(child.index_in_parent), original_hash
        )
        child.metadata = _merge_chunk_metadata(
            child.metadata,
            _chunk_obsidian_metadata(
                note_path=note_path,
                vault_id=vault_id,
                obsidian=obsidian,
                source_hash=source_hash,
                chunk_hash=original_hash,
            ),
        )


async def _fetch_existing_document(
    *,
    conn: Any,
    tenant_id: str,
    vault_id: str,
    note_path: str,
    source_hash: str,
    source_identity: DocumentIdentity,
) -> Any | None:
    current_source = await conn.fetchrow(
        """
        SELECT d.id, d.metadata, d.hash_sha256
        FROM rag_documents d
        JOIN rag_document_sources ds
          ON ds.tenant_id = d.tenant_id AND ds.document_id = d.id
        WHERE d.tenant_id = $1
          AND ds.source_id = $2
          AND ds.metadata #>> '{obsidian,vault_id}' = $3
          AND ds.metadata #>> '{obsidian,note_path}' = $4
          AND ds.metadata #>> '{obsidian,source_hash}' = $5
          AND COALESCE(ds.metadata #>> '{obsidian,sync_schema_version}', '') = $6
        ORDER BY d.created_at, d.id
        LIMIT 1
        """,
        tenant_id,
        str(source_identity.source_id),
        vault_id,
        note_path,
        source_hash,
        OBSIDIAN_SYNC_SCHEMA_VERSION,
    )
    if current_source is not None:
        return _with_match_kind(current_source, "current_source")

    content_document = await conn.fetchrow(
        """
        SELECT id, metadata, hash_sha256
        FROM rag_documents
        WHERE tenant_id = $1 AND hash_sha256 = $2
        ORDER BY created_at, id
        LIMIT 1
        """,
        tenant_id,
        source_hash,
    )
    if content_document is not None:
        return _with_match_kind(content_document, "content")

    legacy_document = await conn.fetchrow(
        """
        SELECT id, metadata, hash_sha256
        FROM rag_documents
        WHERE tenant_id = $1
          AND metadata #>> '{obsidian,vault_id}' = $2
          AND metadata #>> '{obsidian,note_path}' = $3
          AND metadata #>> '{obsidian,source_hash}' = $4
          AND COALESCE(metadata #>> '{obsidian,sync_schema_version}', '') = $5
        ORDER BY created_at, id
        LIMIT 1
        """,
        tenant_id,
        vault_id,
        note_path,
        source_hash,
        OBSIDIAN_SYNC_SCHEMA_VERSION,
    )
    if legacy_document is not None:
        return _with_match_kind(legacy_document, "legacy")
    return None


async def _insert_document(
    *,
    conn: Any,
    document_id: UUID,
    tenant_id: str,
    file_hash: str,
    source_identity: DocumentIdentity,
    file_name: str,
    file_path: str,
    collection: str,
    title: str,
    tags: list[str],
    metadata: dict[str, Any],
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_documents (
            id, tenant_id, hash_sha256, source_id, source_kind, canonical_source,
            identity_contract, file_name, file_path, collection, title, tags,
            ingestion_status, metadata
        ) VALUES (
            $1, $2, $3, $4, $5, $6,
            $7, $8, $9, $10, $11, $12::text[],
            'completed', $13::jsonb
        )
        ON CONFLICT DO NOTHING
        """,
        document_id,
        tenant_id,
        file_hash,
        str(source_identity.source_id),
        source_identity.source_kind.value,
        source_identity.metadata["canonical_source"],
        IDENTITY_CONTRACT_VERSION,
        file_name,
        file_path,
        collection,
        title,
        tags,
        json.dumps(metadata),
    )


async def _update_document(
    *,
    conn: Any,
    document_id: UUID,
    file_hash: str,
    source_identity: DocumentIdentity,
    file_name: str,
    file_path: str,
    collection: str,
    title: str,
    tags: list[str],
    metadata: dict[str, Any],
) -> None:
    await conn.execute(
        """
        UPDATE rag_documents
        SET hash_sha256 = $2,
            source_id = $3,
            source_kind = $4,
            canonical_source = $5,
            identity_contract = $6,
            file_name = $7,
            file_path = $8,
            collection = $9,
            title = $10,
            tags = $11::text[],
            ingestion_status = 'completed',
            metadata = $12::jsonb,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = $1
        """,
        document_id,
        file_hash,
        str(source_identity.source_id),
        source_identity.source_kind.value,
        source_identity.metadata["canonical_source"],
        IDENTITY_CONTRACT_VERSION,
        file_name,
        file_path,
        collection,
        title,
        tags,
        json.dumps(metadata),
    )


async def _upsert_document_source(
    *,
    conn: Any,
    tenant_id: str,
    document_id: UUID,
    source_identity: DocumentIdentity,
    file_name: str,
    file_path: str,
    metadata: dict[str, Any],
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_document_sources (
            tenant_id, document_id, source_id, source_kind, canonical_source,
            file_name, file_path, metadata
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
        ON CONFLICT (tenant_id, document_id, source_id) DO UPDATE
        SET file_name = COALESCE(rag_document_sources.file_name, EXCLUDED.file_name),
            file_path = COALESCE(rag_document_sources.file_path, EXCLUDED.file_path),
            metadata = COALESCE(rag_document_sources.metadata, '{}'::jsonb)
                || EXCLUDED.metadata
        """,
        tenant_id,
        document_id,
        str(source_identity.source_id),
        source_identity.source_kind.value,
        source_identity.metadata["canonical_source"],
        file_name,
        file_path,
        json.dumps(
            _source_row_metadata(
                metadata=metadata,
                source_identity=source_identity,
                document_id=document_id,
            )
        ),
    )


async def _upsert_document_collection(
    *, conn: Any, tenant_id: str, document_id: UUID, collection: str
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_document_collections (tenant_id, document_id, collection)
        VALUES ($1, $2, $3)
        ON CONFLICT (tenant_id, document_id, collection) DO NOTHING
        """,
        tenant_id,
        document_id,
        collection,
    )


async def _supersede_previous_source_documents(
    *,
    conn: Any,
    tenant_id: str,
    vault_id: str,
    note_path: str,
    superseded_by_document_id: UUID,
    superseded_by_source_hash: str,
) -> None:
    superseded_document_ids = await _supersede_source_associations(
        conn=conn,
        tenant_id=tenant_id,
        vault_id=vault_id,
        note_path=note_path,
        superseded_by_document_id=superseded_by_document_id,
        superseded_by_source_hash=superseded_by_source_hash,
    )
    for superseded_document_id in superseded_document_ids:
        if await _document_has_active_obsidian_source(
            conn=conn, tenant_id=tenant_id, document_id=superseded_document_id, vault_id=vault_id
        ):
            continue
        await _mark_document_and_chunks_stale(
            conn=conn, tenant_id=tenant_id, document_id=superseded_document_id
        )


async def _supersede_source_associations(
    *,
    conn: Any,
    tenant_id: str,
    vault_id: str,
    note_path: str,
    superseded_by_document_id: UUID,
    superseded_by_source_hash: str,
) -> list[UUID]:
    superseded_obsidian = {
        "stale": True,
        "superseded_by_document_id": str(superseded_by_document_id),
        "superseded_by_source_hash": superseded_by_source_hash,
    }
    rows = await conn.fetch(
        """
        UPDATE rag_document_sources
        SET metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{obsidian}',
                COALESCE(metadata->'obsidian', '{}'::jsonb) || $6::jsonb,
                true
            )
        WHERE tenant_id = $1
          AND metadata #>> '{obsidian,vault_id}' = $2
          AND metadata #>> '{obsidian,note_path}' = $3
          AND COALESCE(metadata #>> '{obsidian,sync_schema_version}', '') = $4
          AND document_id <> $5
          AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
        RETURNING document_id
        """,
        tenant_id,
        vault_id,
        note_path,
        OBSIDIAN_SYNC_SCHEMA_VERSION,
        superseded_by_document_id,
        json.dumps(superseded_obsidian),
    )
    return [UUID(str(row["document_id"])) for row in rows]


async def _mark_document_and_chunks_stale(
    *, conn: Any, tenant_id: str, document_id: UUID | str
) -> None:
    await conn.execute(
        """
        UPDATE rag_documents
        SET metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{obsidian,stale}',
                'true'::jsonb,
                true
            ),
            ingestion_status = 'completed',
            updated_at = CURRENT_TIMESTAMP
        WHERE id = $1 AND tenant_id = $2
        """,
        document_id,
        tenant_id,
    )
    await conn.execute(
        """
        UPDATE rag_parent_chunks
        SET metadata = jsonb_set(
            COALESCE(metadata, '{}'::jsonb),
            '{obsidian,stale}',
            'true'::jsonb,
            true
        )
        WHERE document_id = $1 AND tenant_id = $2
        """,
        document_id,
        tenant_id,
    )
    await conn.execute(
        """
        UPDATE rag_child_chunks
        SET metadata = jsonb_set(
            COALESCE(metadata, '{}'::jsonb),
            '{obsidian,stale}',
            'true'::jsonb,
            true
        )
        WHERE document_id = $1 AND tenant_id = $2
        """,
        document_id,
        tenant_id,
    )


async def _document_has_chunks(*, conn: Any, tenant_id: str, document_id: UUID | str) -> bool:
    occurrence_row = await conn.fetchrow(
        """
        SELECT 1
        FROM rag_chunk_occurrences o
        WHERE o.tenant_id = $1 AND o.document_id = $2
        LIMIT 1
        """,
        tenant_id,
        document_id,
    )
    if occurrence_row is not None:
        return True
    legacy_row = await conn.fetchrow(
        """
        SELECT 1
        FROM rag_child_chunks c
        WHERE c.tenant_id = $1 AND c.document_id = $2
        LIMIT 1
        """,
        tenant_id,
        document_id,
    )
    return legacy_row is not None


async def _clear_stale(conn: Any, document_id: UUID | str) -> None:
    await conn.execute(
        """
        UPDATE rag_documents
        SET metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{obsidian,stale}',
                'false'::jsonb,
                true
            ),
            updated_at = CURRENT_TIMESTAMP
        WHERE id = $1
        """,
        document_id,
    )
    await conn.execute(
        """
        UPDATE rag_parent_chunks
        SET metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{obsidian,stale}',
                'false'::jsonb,
                true
            )
        WHERE document_id = $1
        """,
        document_id,
    )
    await conn.execute(
        """
        UPDATE rag_child_chunks
        SET metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{obsidian,stale}',
                'false'::jsonb,
                true
            )
        WHERE document_id = $1
        """,
        document_id,
    )


async def _insert_chunks(
    conn: Any,
    parent_chunks: list[ParentChunk],
    child_chunks: list[ChildChunk],
    tenant_id: str,
    vault_id: str,
    note_path: str,
    source_id: str,
) -> None:
    parent_id_map: dict[str, UUID] = {}
    for parent in parent_chunks:
        await conn.execute(
            """
            INSERT INTO rag_parent_chunks (
                id, document_id, tenant_id, index_in_document, text, token_count,
                page_start, page_end, section_heading, ocr_confidence, metadata
            ) VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10, $11::jsonb
            )
            ON CONFLICT (id) DO NOTHING
            """,
            parent.id,
            parent.document_id,
            tenant_id,
            parent.index_in_document,
            parent.text,
            parent.token_count,
            parent.page_start,
            parent.page_end,
            parent.section_heading,
            parent.ocr_confidence,
            json.dumps(parent.metadata),
        )
        parent_id_map[str(parent.id)] = parent.id

    for index_in_document, chunk in enumerate(child_chunks):
        parent_id = parent_id_map.get(str(chunk.parent_id), chunk.parent_id)
        await conn.execute(
            """
            INSERT INTO rag_child_chunks (
                id, parent_id, document_id, tenant_id, index_in_parent, text,
                token_count, start_char_offset, end_char_offset, page, modality,
                content_hash, metadata
            ) VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10, $11,
                $12, $13::jsonb
            )
            ON CONFLICT (tenant_id, content_hash) DO NOTHING
            """,
            chunk.id,
            parent_id,
            chunk.document_id,
            tenant_id,
            chunk.index_in_parent,
            chunk.text,
            chunk.token_count,
            chunk.start_char_offset,
            chunk.end_char_offset,
            chunk.page,
            chunk.modality.value if chunk.modality else "text",
            chunk.content_hash,
            json.dumps(chunk.metadata),
        )
        child_row = await conn.fetchrow(
            """
            SELECT id
            FROM rag_child_chunks
            WHERE tenant_id = $1 AND content_hash = $2
            """,
            tenant_id,
            chunk.content_hash,
        )
        if child_row is None:
            raise RuntimeError("Failed to resolve inserted Obsidian child chunk")
        physical_child_id = UUID(str(child_row["id"]))
        chunk.id = physical_child_id
        occurrence = resolve_chunk_occurrence_id(
            document_id=chunk.document_id,
            chunk_id=physical_child_id,
            index_in_document=index_in_document,
            text=chunk.text,
            parent_id=parent_id,
            index_in_parent=chunk.index_in_parent,
            chunker_version=CHUNKER_CONTRACT_VERSION,
        )
        chunk.occurrence_id = occurrence.value
        chunk.metadata["occurrence_id"] = str(occurrence.value)
        chunk.metadata["occurrence_key"] = occurrence.canonical
        await conn.execute(
            """
            INSERT INTO rag_chunk_occurrences (
                id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
                index_in_document, index_in_parent, chunker_version,
                start_char_offset, end_char_offset, page, metadata
            ) VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9,
                $10, $11, $12, $13::jsonb
            )
            ON CONFLICT (tenant_id, occurrence_key) DO UPDATE
            SET metadata = COALESCE(rag_chunk_occurrences.metadata, '{}'::jsonb)
                || EXCLUDED.metadata
            """,
            occurrence.value,
            tenant_id,
            occurrence.canonical,
            chunk.document_id,
            parent_id,
            physical_child_id,
            index_in_document,
            chunk.index_in_parent,
            CHUNKER_CONTRACT_VERSION,
            chunk.start_char_offset,
            chunk.end_char_offset,
            chunk.page,
            json.dumps({**chunk.metadata, "source_id": source_id}),
        )


def _count_backlinks(notes: dict[str, ObsidianSyncNote]) -> dict[str, int]:
    targets_by_normalized: dict[str, str] = {}
    for note_path in notes:
        posix = PurePosixPath(note_path)
        targets_by_normalized[_normalize_link_target(note_path).casefold()] = note_path
        targets_by_normalized[
            _normalize_link_target(posix.with_suffix("").as_posix()).casefold()
        ] = note_path
        targets_by_normalized[_normalize_link_target(posix.stem).casefold()] = note_path

    backlinks = dict.fromkeys(notes, 0)
    for source_path, note in notes.items():
        obsidian = _obsidian_payload(note.parsed.metadata)
        for link in cast(list[dict[str, object]], obsidian.get("wikilinks", [])):
            target = str(link.get("target") or "")
            resolved_path = targets_by_normalized.get(_normalize_link_target(target).casefold())
            if resolved_path and resolved_path != source_path:
                backlinks[resolved_path] += 1
    return backlinks


def _identity(tenant_id: str, vault_id: str, note_path: str) -> str:
    return f"{tenant_id}:{vault_id}:{note_path}"


def _identity_content_hash(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _row_metadata(row: Any) -> dict[str, Any]:
    metadata = row["metadata"] or {}
    if isinstance(metadata, str):
        return cast(dict[str, Any], json.loads(metadata))
    return dict(cast(dict[str, Any], metadata))


def _row_source_metadata(row: Any) -> dict[str, Any]:
    try:
        metadata = row["source_metadata"] or {}
    except (KeyError, TypeError):
        metadata = {}
    if isinstance(metadata, str):
        return cast(dict[str, Any], json.loads(metadata))
    return dict(cast(dict[str, Any], metadata))


def _metadata_obsidian(metadata: dict[str, Any]) -> dict[str, Any]:
    obsidian = metadata.get("obsidian")
    if isinstance(obsidian, dict):
        return cast(dict[str, Any], dict(obsidian))
    return {}


async def _document_has_active_obsidian_source(
    *, conn: Any, tenant_id: str, document_id: UUID | str, vault_id: str
) -> bool:
    row = await conn.fetchrow(
        """
        SELECT 1
        FROM rag_document_sources
        WHERE tenant_id = $1
          AND document_id = $2
          AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
        LIMIT 1
        """,
        tenant_id,
        document_id,
    )
    return row is not None


def _with_match_kind(row: Any, match_kind: str) -> dict[str, Any]:
    materialized = dict(cast(dict[str, Any], row))
    materialized["_match_kind"] = match_kind
    return materialized


def _row_match_kind(row: Any) -> str:
    try:
        return str(row["_match_kind"] or "")
    except (KeyError, TypeError):
        return ""


def _row_obsidian(row: Any) -> dict[str, Any]:
    return dict(cast(dict[str, Any], _row_metadata(row).get("obsidian", {})))
