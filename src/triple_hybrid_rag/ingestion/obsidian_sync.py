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
from uuid import UUID, uuid4

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.chunker import HierarchicalChunker
from triple_hybrid_rag.ingestion.obsidian import (
    ObsidianParsedNote,
    ObsidianVaultSnapshotManifest,
    _normalize_link_target,
    _stable_note_path,
)
from triple_hybrid_rag.types import ChildChunk, ParentChunk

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

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                for note_path, note in note_by_path.items():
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
                        logger.exception("Failed to sync Obsidian note %s: %s", note_path, exc)
                        errors.append(f"{note_path}: {exc}")
                        continue
                    for key, value in note_counts.items():
                        counts[key] += value

                counts["stale_notes"] = await self._mark_stale_missing_notes(
                    conn=conn,
                    tenant_id=request.tenant_id,
                    vault_id=vault_id,
                    present_paths=manifest_paths,
                )

        return ObsidianSyncResult(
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
        existing = await _fetch_existing_document(conn, request.tenant_id, vault_id, note_path)
        if existing and _row_obsidian(existing).get("source_hash") == source_hash:
            await _clear_stale(conn, existing["id"])
            return {"skipped_notes": 1}

        document_id = UUID(str(existing["id"])) if existing else uuid4()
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

        metadata = _document_metadata(
            request=request,
            vault_id=vault_id,
            note_path=note_path,
            obsidian=obsidian,
            source_hash=source_hash,
            backlink_count=backlink_count,
        )
        file_hash = _identity_content_hash(request.tenant_id, vault_id, note_path, source_hash)

        if existing:
            await _update_document(
                conn=conn,
                document_id=document_id,
                file_hash=file_hash,
                file_name=PurePosixPath(note_path).name,
                file_path=f"obsidian://{vault_id}/{note_path}",
                collection=request.collection,
                title=str(obsidian.get("note_title") or PurePosixPath(note_path).stem),
                tags=cast(list[str], obsidian.get("tags", [])),
                metadata=metadata,
            )
        else:
            await _insert_document(
                conn=conn,
                document_id=document_id,
                tenant_id=request.tenant_id,
                file_hash=file_hash,
                file_name=PurePosixPath(note_path).name,
                file_path=f"obsidian://{vault_id}/{note_path}",
                collection=request.collection,
                title=str(obsidian.get("note_title") or PurePosixPath(note_path).stem),
                tags=cast(list[str], obsidian.get("tags", [])),
                metadata=metadata,
            )

        await _insert_chunks(
            conn, parent_chunks, child_chunks, request.tenant_id, vault_id, note_path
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
    ) -> int:
        existing_paths = await conn.fetch(
            """
            SELECT id, metadata
            FROM rag_documents
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,vault_id}' = $2
              AND COALESCE(metadata #>> '{obsidian,sync_schema_version}', '') = $3
            """,
            tenant_id,
            vault_id,
            OBSIDIAN_SYNC_SCHEMA_VERSION,
        )
        stale_count = 0
        for row in existing_paths:
            obsidian = _row_obsidian(row)
            note_path = str(obsidian.get("note_path") or "")
            if note_path in present_paths:
                continue
            metadata = _row_metadata(row)
            obsidian["stale"] = True
            metadata["obsidian"] = obsidian
            await conn.execute(
                """
                UPDATE rag_documents
                SET metadata = $2::jsonb,
                    ingestion_status = 'completed',
                    updated_at = TIMEZONE('utc', NOW())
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
            stale_count += 1
        return stale_count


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
) -> dict[str, Any]:
    metadata_obsidian = dict(obsidian)
    metadata_obsidian.update(
        {
            "vault_id": vault_id,
            "vault_name": request.vault_name,
            "note_path": note_path,
            "source_hash": source_hash,
            "identity": _identity(request.tenant_id, vault_id, note_path),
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


def _merge_chunk_metadata(chunk_metadata: dict[str, Any], obsidian_metadata: dict[str, Any]) -> dict[str, Any]:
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
    conn: Any, tenant_id: str, vault_id: str, note_path: str
) -> Any | None:
    return await conn.fetchrow(
        """
        SELECT id, metadata
        FROM rag_documents
        WHERE tenant_id = $1
          AND metadata #>> '{obsidian,vault_id}' = $2
          AND metadata #>> '{obsidian,note_path}' = $3
          AND COALESCE(metadata #>> '{obsidian,sync_schema_version}', '') = $4
        """,
        tenant_id,
        vault_id,
        note_path,
        OBSIDIAN_SYNC_SCHEMA_VERSION,
    )


async def _insert_document(
    *,
    conn: Any,
    document_id: UUID,
    tenant_id: str,
    file_hash: str,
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
            id, tenant_id, hash_sha256, file_name, file_path, collection,
            title, tags, ingestion_status, metadata
        ) VALUES (
            $1, $2, $3, $4, $5, $6,
            $7, $8::text[], 'completed', $9::jsonb
        )
        """,
        document_id,
        tenant_id,
        file_hash,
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
            file_name = $3,
            file_path = $4,
            collection = $5,
            title = $6,
            tags = $7::text[],
            ingestion_status = 'completed',
            metadata = $8::jsonb,
            updated_at = TIMEZONE('utc', NOW())
        WHERE id = $1
        """,
        document_id,
        file_hash,
        file_name,
        file_path,
        collection,
        title,
        tags,
        json.dumps(metadata),
    )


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
            updated_at = TIMEZONE('utc', NOW())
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

    for chunk in child_chunks:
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
            ON CONFLICT (tenant_id, content_hash)
            DO NOTHING
            """,
            chunk.id,
            parent_id_map.get(str(chunk.parent_id), chunk.parent_id),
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


def _row_obsidian(row: Any) -> dict[str, Any]:
    return dict(cast(dict[str, Any], _row_metadata(row).get("obsidian", {})))
