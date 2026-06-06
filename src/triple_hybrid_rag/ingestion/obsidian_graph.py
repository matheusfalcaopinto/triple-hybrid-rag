# pyright: reportMissingTypeStubs=false, reportMissingImports=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false
"""Materialize Obsidian note links into corpus graph tables."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal, cast
from uuid import UUID

from triple_hybrid_rag.ingestion.obsidian import _normalize_link_target, _stable_note_path
from triple_hybrid_rag.ingestion.obsidian_sync import ObsidianSyncNote
from triple_hybrid_rag.types import TripleProvenance

OBSIDIAN_GRAPH_SCHEMA_VERSION = "obsidian-graph/v1"
OBSIDIAN_NOTE_ENTITY_TYPE = "obsidian_note"
OBSIDIAN_UNRESOLVED_ENTITY_TYPE = "obsidian_unresolved_note"
OBSIDIAN_LINK_RELATION_TYPE = "obsidian_links_to"
OBSIDIAN_EMBED_RELATION_TYPE = "obsidian_embeds"

ResolutionState = Literal["resolved", "unresolved", "ambiguous"]
LinkKind = Literal["wikilink", "embed"]


@dataclass(frozen=True)
class ObsidianGraphNote:
    """Resolved note input for Obsidian graph materialization."""

    tenant_id: str
    vault_id: str
    vault_name: str
    note_path: str
    document_id: UUID
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ObsidianGraphResult:
    """Summary for an Obsidian graph sync pass."""

    entities: int = 0
    relations: int = 0
    resolved_links: int = 0
    unresolved_links: int = 0
    ambiguous_links: int = 0
    embeds: int = 0
    backlinks: int = 0

    def to_json_dict(self) -> dict[str, int]:
        """Return a JSON-safe result payload."""

        return {
            "entities": self.entities,
            "relations": self.relations,
            "resolved_links": self.resolved_links,
            "unresolved_links": self.unresolved_links,
            "ambiguous_links": self.ambiguous_links,
            "embeds": self.embeds,
            "backlinks": self.backlinks,
        }


@dataclass(frozen=True)
class _TargetResolution:
    state: ResolutionState
    entity_name: str
    canonical_name: str
    target_path: str | None
    target_title: str
    candidates: list[str] = field(default_factory=list)


class ObsidianGraphMaterializer:
    """Upsert Obsidian note entities and link/embed relations."""

    def __init__(self, *, pool: Any) -> None:
        self.pool = pool

    async def materialize_notes(self, notes: list[ObsidianGraphNote]) -> ObsidianGraphResult:
        """Materialize Obsidian graph rows for synchronized notes."""

        if not notes:
            return ObsidianGraphResult()

        tenant_ids = {note.tenant_id for note in notes}
        vault_ids = {note.vault_id for note in notes}
        if len(tenant_ids) != 1 or len(vault_ids) != 1:
            raise ValueError("Obsidian graph materialization requires one tenant and one vault")

        tenant_id = next(iter(tenant_ids))
        vault_id = next(iter(vault_ids))
        note_index = _build_note_index(notes)
        entity_names: set[str] = set()
        relation_keys: set[tuple[str, str, str, str, str]] = set()
        counts = {
            "relations": 0,
            "resolved_links": 0,
            "unresolved_links": 0,
            "ambiguous_links": 0,
            "embeds": 0,
        }

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await _delete_existing_obsidian_relations(conn, tenant_id, vault_id)
                source_entities: dict[str, UUID] = {}
                for note in sorted(notes, key=lambda item: item.note_path.casefold()):
                    source_entities[note.note_path] = await _upsert_entity(
                        conn=conn,
                        tenant_id=tenant_id,
                        document_id=note.document_id,
                        entity_type=OBSIDIAN_NOTE_ENTITY_TYPE,
                        name=_note_entity_name(vault_id, note.note_path),
                        canonical_name=_note_canonical_name(vault_id, note.note_path),
                        description=f"Obsidian note {note.note_path}",
                        metadata=_note_entity_metadata(note),
                    )
                    entity_names.add(_note_canonical_name(vault_id, note.note_path))

                for note in sorted(notes, key=lambda item: item.note_path.casefold()):
                    source_entity_id = source_entities[note.note_path]
                    for link_kind, relation_type, links in _iter_link_groups(note):
                        for link in links:
                            resolution = _resolve_link_target(
                                link=link,
                                source_note=note,
                                note_index=note_index,
                            )
                            target_document_id = (
                                note_index.by_path[resolution.target_path].document_id
                                if resolution.target_path in note_index.by_path
                                else note.document_id
                            )
                            target_entity_id = await _upsert_entity(
                                conn=conn,
                                tenant_id=tenant_id,
                                document_id=target_document_id,
                                entity_type=(
                                    OBSIDIAN_NOTE_ENTITY_TYPE
                                    if resolution.state == "resolved"
                                    else OBSIDIAN_UNRESOLVED_ENTITY_TYPE
                                ),
                                name=resolution.entity_name,
                                canonical_name=resolution.canonical_name,
                                description=f"Obsidian {resolution.state} target {resolution.target_title}",
                                metadata=_target_entity_metadata(
                                    source_note=note,
                                    link=link,
                                    resolution=resolution,
                                ),
                            )
                            entity_names.add(resolution.canonical_name)
                            relation_metadata = _relation_metadata(
                                source_note=note,
                                link=link,
                                link_kind=link_kind,
                                resolution=resolution,
                            )
                            relation_key = (
                                str(source_entity_id),
                                str(target_entity_id),
                                relation_type,
                                str(link.get("target") or ""),
                                json.dumps(relation_metadata, sort_keys=True),
                            )
                            if relation_key in relation_keys:
                                continue
                            relation_keys.add(relation_key)
                            await _insert_relation(
                                conn=conn,
                                tenant_id=tenant_id,
                                document_id=note.document_id,
                                relation_type=relation_type,
                                subject_entity_id=source_entity_id,
                                object_entity_id=target_entity_id,
                                metadata=relation_metadata,
                            )
                            counts["relations"] += 1
                            if link_kind == "embed":
                                counts["embeds"] += 1
                            if resolution.state == "resolved":
                                counts["resolved_links"] += 1
                            elif resolution.state == "ambiguous":
                                counts["ambiguous_links"] += 1
                                counts["unresolved_links"] += 1
                            else:
                                counts["unresolved_links"] += 1

                backlinks = await _count_backlinks(conn, tenant_id, vault_id)

        return ObsidianGraphResult(
            entities=len(entity_names),
            backlinks=backlinks,
            **counts,
        )

    async def get_backlinks(
        self,
        *,
        tenant_id: str,
        vault_id: str,
        note_path: str,
    ) -> list[dict[str, Any]]:
        """Return backlinks derived from incoming Obsidian link relations."""

        target_canonical_name = _note_canonical_name(vault_id, _stable_note_path(note_path))
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT source.name AS source_name,
                       source.metadata AS source_metadata,
                       relation.metadata AS relation_metadata
                FROM rag_relations relation
                JOIN rag_entities source ON source.id = relation.subject_entity_id
                JOIN rag_entities target ON target.id = relation.object_entity_id
                WHERE relation.tenant_id = $1
                  AND relation.relation_type = $2
                  AND target.canonical_name = $3
                  AND COALESCE(relation.metadata #>> '{obsidian,vault_id}', '') = $4
                ORDER BY source.name
                """,
                tenant_id,
                OBSIDIAN_LINK_RELATION_TYPE,
                target_canonical_name,
                vault_id,
            )
        backlinks: list[dict[str, Any]] = []
        for row in rows:
            relation_metadata = _json_dict(row["relation_metadata"])
            source_obsidian = _json_dict(row["source_metadata"]).get("obsidian", {})
            backlinks.append(
                {
                    "source_note_path": relation_metadata.get("source_note_path")
                    or source_obsidian.get("note_path"),
                    "source_name": row["source_name"],
                    "target": relation_metadata.get("target"),
                    "alias": relation_metadata.get("alias"),
                    "heading": relation_metadata.get("heading"),
                    "block_id": relation_metadata.get("block_id"),
                    "vault_id": vault_id,
                }
            )
        return backlinks


def graph_notes_from_sync_notes(
    *,
    tenant_id: str,
    vault_id: str,
    vault_name: str,
    notes: list[ObsidianSyncNote],
    document_ids_by_path: dict[str, UUID],
) -> list[ObsidianGraphNote]:
    """Build graph note inputs from synchronized Obsidian parser outputs."""

    graph_notes: list[ObsidianGraphNote] = []
    for note in notes:
        note_path = _stable_note_path(note.path)
        document_id = document_ids_by_path.get(note_path)
        if document_id is None:
            continue
        obsidian = _obsidian_payload(note.parsed.metadata)
        graph_notes.append(
            ObsidianGraphNote(
                tenant_id=tenant_id,
                vault_id=vault_id,
                vault_name=vault_name,
                note_path=note_path,
                document_id=document_id,
                metadata=obsidian,
            )
        )
    return graph_notes


@dataclass(frozen=True)
class _NoteIndex:
    by_path: dict[str, ObsidianGraphNote]
    paths_by_target: dict[str, list[str]]


def _build_note_index(notes: list[ObsidianGraphNote]) -> _NoteIndex:
    by_path = {_stable_note_path(note.note_path): note for note in notes}
    paths_by_target: dict[str, set[str]] = {}
    for note_path, note in by_path.items():
        posix = PurePosixPath(note_path)
        targets = {
            _normalize_link_target(note_path),
            _normalize_link_target(posix.with_suffix("").as_posix()),
            _normalize_link_target(posix.stem),
        }
        for alias in cast(list[object], note.metadata.get("aliases", [])):
            alias_value = str(alias).strip()
            if alias_value:
                targets.add(_normalize_link_target(alias_value))
        for target in targets:
            paths_by_target.setdefault(target.casefold(), set()).add(note_path)
    return _NoteIndex(
        by_path=by_path,
        paths_by_target={
            target: sorted(paths, key=str.casefold) for target, paths in paths_by_target.items()
        },
    )


def _iter_link_groups(
    note: ObsidianGraphNote,
) -> list[tuple[LinkKind, str, list[dict[str, object]]]]:
    wikilinks = cast(list[dict[str, object]], note.metadata.get("wikilinks", []))
    embeds = cast(list[dict[str, object]], note.metadata.get("embeds", []))
    return [
        ("wikilink", OBSIDIAN_LINK_RELATION_TYPE, wikilinks),
        ("embed", OBSIDIAN_EMBED_RELATION_TYPE, embeds),
    ]


def _resolve_link_target(
    *,
    link: dict[str, object],
    source_note: ObsidianGraphNote,
    note_index: _NoteIndex,
) -> _TargetResolution:
    target = str(link.get("target") or "").strip()
    normalized = _normalize_link_target(target)
    candidates = note_index.paths_by_target.get(normalized.casefold(), [])
    if len(candidates) == 1:
        target_path = candidates[0]
        return _TargetResolution(
            state="resolved",
            entity_name=_note_entity_name(source_note.vault_id, target_path),
            canonical_name=_note_canonical_name(source_note.vault_id, target_path),
            target_path=target_path,
            target_title=PurePosixPath(target_path).stem,
            candidates=candidates,
        )
    state: ResolutionState = "ambiguous" if candidates else "unresolved"
    return _TargetResolution(
        state=state,
        entity_name=_unresolved_entity_name(source_note.vault_id, normalized, state),
        canonical_name=_unresolved_canonical_name(source_note.vault_id, normalized, state),
        target_path=None,
        target_title=target,
        candidates=candidates,
    )


def _note_entity_name(vault_id: str, note_path: str) -> str:
    return f"obsidian:{vault_id}:{_stable_note_path(note_path)}"


def _note_canonical_name(vault_id: str, note_path: str) -> str:
    return _note_entity_name(vault_id, note_path).casefold()


def _unresolved_entity_name(vault_id: str, normalized_target: str, state: ResolutionState) -> str:
    return f"obsidian:{vault_id}:{state}:{normalized_target}"


def _unresolved_canonical_name(
    vault_id: str,
    normalized_target: str,
    state: ResolutionState,
) -> str:
    return _unresolved_entity_name(vault_id, normalized_target, state).casefold()


def _note_entity_metadata(note: ObsidianGraphNote) -> dict[str, Any]:
    return {
        "obsidian": {
            "schema_version": OBSIDIAN_GRAPH_SCHEMA_VERSION,
            "identity": f"{note.tenant_id}:{note.vault_id}:{note.note_path}",
            "vault_id": note.vault_id,
            "vault_name": note.vault_name,
            "note_path": note.note_path,
            "note_title": note.metadata.get("note_title") or PurePosixPath(note.note_path).stem,
            "aliases": note.metadata.get("aliases", []),
            "resolution_state": "resolved",
        }
    }


def _target_entity_metadata(
    *,
    source_note: ObsidianGraphNote,
    link: dict[str, object],
    resolution: _TargetResolution,
) -> dict[str, Any]:
    return {
        "obsidian": {
            "schema_version": OBSIDIAN_GRAPH_SCHEMA_VERSION,
            "vault_id": source_note.vault_id,
            "vault_name": source_note.vault_name,
            "note_path": resolution.target_path,
            "target": link.get("target"),
            "normalized_target": _normalize_link_target(str(link.get("target") or "")),
            "resolution_state": resolution.state,
            "candidate_paths": resolution.candidates,
        }
    }


def _relation_metadata(
    *,
    source_note: ObsidianGraphNote,
    link: dict[str, object],
    link_kind: LinkKind,
    resolution: _TargetResolution,
) -> dict[str, Any]:
    return {
        "obsidian": {
            "schema_version": OBSIDIAN_GRAPH_SCHEMA_VERSION,
            "vault_id": source_note.vault_id,
            "vault_name": source_note.vault_name,
        },
        "source_note_path": source_note.note_path,
        "source_identity": f"{source_note.tenant_id}:{source_note.vault_id}:{source_note.note_path}",
        "target": link.get("target"),
        "target_note_path": resolution.target_path,
        "target_identity": (
            f"{source_note.tenant_id}:{source_note.vault_id}:{resolution.target_path}"
            if resolution.target_path
            else None
        ),
        "normalized_target": _normalize_link_target(str(link.get("target") or "")),
        "resolution_state": resolution.state,
        "candidate_paths": resolution.candidates,
        "link_kind": link_kind,
        "alias": link.get("alias"),
        "heading": link.get("heading"),
        "block_id": link.get("block_id"),
        "source": link.get("source"),
        "dedupe_key": _relation_dedupe_key(source_note, link, link_kind, resolution),
    }


def _relation_dedupe_key(
    source_note: ObsidianGraphNote,
    link: dict[str, object],
    link_kind: LinkKind,
    resolution: _TargetResolution,
) -> str:
    material = json.dumps(
        {
            "vault_id": source_note.vault_id,
            "source_note_path": source_note.note_path,
            "target": link.get("target"),
            "target_note_path": resolution.target_path,
            "state": resolution.state,
            "kind": link_kind,
            "alias": link.get("alias"),
            "heading": link.get("heading"),
            "block_id": link.get("block_id"),
            "source": link.get("source"),
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


async def _upsert_entity(
    *,
    conn: Any,
    tenant_id: str,
    document_id: UUID,
    entity_type: str,
    name: str,
    canonical_name: str,
    description: str,
    metadata: dict[str, Any],
) -> UUID:
    provenance = TripleProvenance.from_metadata(
        metadata | {"source": str(document_id), "extraction_method": "obsidian_graph"},
        default_confidence=1.0,
    )
    row = await conn.fetchrow(
        """
        INSERT INTO rag_entities (
            tenant_id, document_id, entity_type, name, canonical_name, description, metadata
        ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
        ON CONFLICT (tenant_id, canonical_name)
        DO UPDATE SET
            document_id = EXCLUDED.document_id,
            entity_type = EXCLUDED.entity_type,
            name = EXCLUDED.name,
            description = EXCLUDED.description,
            metadata = EXCLUDED.metadata
        RETURNING id
        """,
        tenant_id,
        document_id,
        entity_type,
        name,
        canonical_name,
        description,
        json.dumps(metadata | provenance.to_metadata()),
    )
    return cast(UUID, row["id"])


async def _insert_relation(
    *,
    conn: Any,
    tenant_id: str,
    document_id: UUID,
    relation_type: str,
    subject_entity_id: UUID,
    object_entity_id: UUID,
    metadata: dict[str, Any],
) -> None:
    provenance = TripleProvenance.from_metadata(
        metadata | {"source": str(document_id), "extraction_method": "obsidian_graph"},
        default_confidence=1.0,
    )
    await conn.execute(
        """
        INSERT INTO rag_relations (
            tenant_id, document_id, relation_type, subject_entity_id,
            object_entity_id, confidence, metadata
        ) VALUES ($1, $2, $3, $4, $5, 1.0, $6::jsonb)
        """,
        tenant_id,
        document_id,
        relation_type,
        subject_entity_id,
        object_entity_id,
        json.dumps(metadata | provenance.to_metadata()),
    )


async def _delete_existing_obsidian_relations(conn: Any, tenant_id: str, vault_id: str) -> None:
    await conn.execute(
        """
        DELETE FROM rag_relations
        WHERE tenant_id = $1
          AND relation_type = ANY($2::text[])
          AND COALESCE(metadata #>> '{obsidian,vault_id}', '') = $3
        """,
        tenant_id,
        [OBSIDIAN_LINK_RELATION_TYPE, OBSIDIAN_EMBED_RELATION_TYPE],
        vault_id,
    )


async def _count_backlinks(conn: Any, tenant_id: str, vault_id: str) -> int:
    row = await conn.fetchrow(
        """
        SELECT COUNT(*) AS backlink_count
        FROM rag_relations
        WHERE tenant_id = $1
          AND relation_type = $2
          AND COALESCE(metadata #>> '{obsidian,vault_id}', '') = $3
          AND COALESCE(metadata #>> '{resolution_state}', '') = 'resolved'
        """,
        tenant_id,
        OBSIDIAN_LINK_RELATION_TYPE,
        vault_id,
    )
    return int(row["backlink_count"] if row else 0)


def _obsidian_payload(metadata: dict[str, object]) -> dict[str, Any]:
    obsidian = metadata.get("obsidian")
    if not isinstance(obsidian, dict):
        raise ValueError("Parsed note metadata must contain metadata.obsidian")
    return dict(cast(dict[str, Any], obsidian))


def _json_dict(value: object) -> dict[str, Any]:
    if isinstance(value, str):
        return cast(dict[str, Any], json.loads(value))
    if isinstance(value, dict):
        return dict(cast(dict[str, Any], value))
    return {}
