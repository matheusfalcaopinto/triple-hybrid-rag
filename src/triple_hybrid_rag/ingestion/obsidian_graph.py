# pyright: reportMissingTypeStubs=false, reportMissingImports=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false
"""Materialize Obsidian note links into corpus graph tables."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.ingestion.obsidian import (
    _normalize_link_target,
    _stable_note_path,
)
from triple_hybrid_rag.ingestion.obsidian_sync import (
    CHUNKER_CONTRACT_VERSION,
    OBSIDIAN_SYNC_SCHEMA_VERSION,
    ObsidianSyncNote,
)
from triple_hybrid_rag.types import TripleProvenance

OBSIDIAN_GRAPH_SCHEMA_VERSION = "obsidian-graph/v1"
OBSIDIAN_NOTE_ENTITY_TYPE = "obsidian_note"
OBSIDIAN_UNRESOLVED_ENTITY_TYPE = "obsidian_unresolved_note"
OBSIDIAN_LINK_RELATION_TYPE = "obsidian_links_to"
OBSIDIAN_EMBED_RELATION_TYPE = "obsidian_embeds"
_OBSIDIAN_RAW_LINK_PATTERN = re.compile(r"^(!?)\[\[([^\]]+)\]\]$")
_OBSIDIAN_RELATION_EVIDENCE_SCHEMA_VERSION = "obsidian-relation-evidence-link/v1"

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

    def __init__(
        self,
        *,
        pool: Any,
        config: RAGConfig | None = None,
        graph_write_queue: Any | None = None,
        _inside_graph_write_queue: bool = False,
    ) -> None:
        self.pool = pool
        self.config = config or get_settings()
        self._graph_write_queue = graph_write_queue
        self._inside_graph_write_queue = _inside_graph_write_queue

    async def materialize_notes(
        self,
        notes: list[ObsidianGraphNote],
        *,
        graph_write_request_id: str | None = None,
        stale_note_paths: set[str] | None = None,
        tenant_id: str | None = None,
        vault_id: str | None = None,
    ) -> ObsidianGraphResult:
        """Materialize Obsidian graph rows for synchronized notes."""

        normalized_stale_paths = {
            _stable_note_path(path) for path in (stale_note_paths or set()) if str(path).strip()
        }
        if not notes and not normalized_stale_paths:
            return ObsidianGraphResult()

        tenant_ids = {note.tenant_id for note in notes}
        vault_ids = {note.vault_id for note in notes}
        if tenant_id is not None:
            tenant_ids.add(tenant_id)
        if vault_id is not None:
            vault_ids.add(vault_id)
        if len(tenant_ids) != 1 or len(vault_ids) != 1:
            raise ValueError("Obsidian graph materialization requires one tenant and one vault")

        tenant_id = next(iter(tenant_ids))
        vault_id = next(iter(vault_ids))
        _validate_link_origins(notes)

        if self._queue_enabled() and not self._inside_graph_write_queue:
            return await self._materialize_notes_via_graph_write_queue(
                notes,
                tenant_id=tenant_id,
                vault_id=vault_id,
                graph_write_request_id=graph_write_request_id,
                stale_note_paths=normalized_stale_paths,
            )

        note_index = _build_note_index(notes)
        entity_names: set[str] = set()
        relation_identity_keys: set[str] = set()
        source_note_paths = {note.note_path for note in notes} | normalized_stale_paths
        active_relation_ids: set[UUID] = set()
        counts = {
            "relations": 0,
            "resolved_links": 0,
            "unresolved_links": 0,
            "ambiguous_links": 0,
            "embeds": 0,
        }

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await _set_local_tenant_context(conn, tenant_id)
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
                            relation_evidence = await _resolve_link_evidence(
                                conn=conn, source_note=note, link=link
                            )
                            relation_metadata = _relation_metadata(
                                source_note=note,
                                link=link,
                                link_kind=link_kind,
                                resolution=resolution,
                                evidence=relation_evidence,
                            )
                            identity_key = str(relation_metadata["dedupe_key"])
                            if identity_key in relation_identity_keys:
                                continue
                            relation_identity_keys.add(identity_key)
                            relation_id = await _upsert_relation(
                                conn=conn,
                                tenant_id=tenant_id,
                                document_id=note.document_id,
                                relation_type=relation_type,
                                subject_entity_id=source_entity_id,
                                object_entity_id=target_entity_id,
                                metadata=relation_metadata,
                            )
                            active_relation_ids.add(relation_id)
                            await _sync_relation_evidence(
                                conn=conn,
                                tenant_id=tenant_id,
                                relation_id=relation_id,
                                evidence=relation_evidence,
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

                await _mark_absent_obsidian_relations_stale(
                    conn,
                    tenant_id,
                    vault_id,
                    active_relation_ids,
                    source_note_paths,
                )
                backlinks = await _count_backlinks(conn, tenant_id, vault_id)

        return ObsidianGraphResult(
            entities=len(entity_names),
            backlinks=backlinks,
            **counts,
        )

    async def _materialize_notes_via_graph_write_queue(
        self,
        notes: list[ObsidianGraphNote],
        *,
        tenant_id: str,
        vault_id: str,
        graph_write_request_id: str | None,
        stale_note_paths: set[str],
    ) -> ObsidianGraphResult:
        await _ensure_graph_write_allowed(pool=self.pool, config=self.config, tenant_id=tenant_id)
        queue = self._graph_write_queue or _postgres_graph_write_queue(self.pool)
        operation = _obsidian_materialize_operation(
            notes,
            tenant_id=tenant_id,
            vault_id=vault_id,
            operation_id=graph_write_request_id or str(uuid4()),
            stale_note_paths=stale_note_paths,
        )

        queued = await queue.execute(
            operation,
            lambda operation, conn: handle_obsidian_graph_operation(
                operation, conn, config=self.config
            ),
        )
        if not getattr(queued, "accepted", True):
            raise _graph_write_queue_error(
                f"graph write queue rejected obsidian materialization: {getattr(queued, 'reason', 'failed')}"
            )
        return ObsidianGraphResult(**_coerce_obsidian_counts(getattr(queued, "result", None)))

    def _queue_enabled(self) -> bool:
        return bool(getattr(self.config, "rag_graph_write_queue_enabled", False))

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
                  AND COALESCE(relation.metadata #>> '{obsidian,stale}', 'false') != 'true'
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


OBSIDIAN_MATERIALIZE_OPERATION_VERSION = "ingestion.obsidian.materialize_notes.v1"


def _obsidian_materialize_operation(
    notes: list[ObsidianGraphNote],
    *,
    tenant_id: str,
    vault_id: str,
    operation_id: str,
    stale_note_paths: set[str] | None = None,
) -> Any:
    from triple_hybrid_rag.graph.write_queue import GraphWriteOperation

    return GraphWriteOperation(
        tenant_id=tenant_id,
        topic_id="ingestion.obsidian",
        entity_id=vault_id,
        operation_type=OBSIDIAN_MATERIALIZE_OPERATION_VERSION,
        operation_id=operation_id,
        payload={
            "version": OBSIDIAN_MATERIALIZE_OPERATION_VERSION,
            "notes": [_obsidian_note_to_payload(note) for note in notes],
            "stale_note_paths": sorted(
                {_stable_note_path(path) for path in (stale_note_paths or set())},
                key=str.casefold,
            ),
        },
        metadata={"source": "ObsidianGraphMaterializer.materialize_notes"},
    )


def _obsidian_note_to_payload(note: ObsidianGraphNote) -> dict[str, Any]:
    return {
        "tenant_id": note.tenant_id,
        "vault_id": note.vault_id,
        "vault_name": note.vault_name,
        "note_path": note.note_path,
        "document_id": str(note.document_id),
        "metadata": dict(note.metadata),
    }


async def handle_obsidian_graph_operation(
    operation: Any, conn: Any, *, config: RAGConfig
) -> dict[str, int]:
    """Replay one persisted Obsidian graph materialization operation."""

    if conn is None:
        raise ValueError("obsidian graph replay requires a transaction connection")
    payload = dict(operation.payload)
    decoded_notes = _obsidian_notes_from_payload(payload)
    stale_note_paths = _stale_note_paths_from_payload(payload)
    _validate_obsidian_graph_operation(operation, decoded_notes)
    handler_pool = _connection_bound_pool(conn)
    await _ensure_graph_write_allowed(
        pool=handler_pool, config=config, tenant_id=operation.tenant_id
    )
    inner = ObsidianGraphMaterializer(
        pool=handler_pool,
        config=config,
        _inside_graph_write_queue=True,
    )
    return (
        await inner.materialize_notes(
            decoded_notes,
            stale_note_paths=stale_note_paths,
            tenant_id=str(operation.tenant_id),
            vault_id=str(operation.entity_id),
        )
    ).to_json_dict()


def _obsidian_notes_from_payload(payload: dict[str, Any]) -> list[ObsidianGraphNote]:
    if payload.get("version") != OBSIDIAN_MATERIALIZE_OPERATION_VERSION:
        raise ValueError("unsupported obsidian materialization operation version")
    return [
        ObsidianGraphNote(
            tenant_id=str(item["tenant_id"]),
            vault_id=str(item["vault_id"]),
            vault_name=str(item["vault_name"]),
            note_path=str(item["note_path"]),
            document_id=UUID(str(item["document_id"])),
            metadata=dict(item.get("metadata") or {}),
        )
        for item in payload.get("notes", [])
    ]


def _stale_note_paths_from_payload(payload: dict[str, Any]) -> set[str]:
    value = payload.get("stale_note_paths", [])
    if not isinstance(value, list):
        raise ValueError("obsidian materialization stale_note_paths must be a list")
    return {_stable_note_path(str(path)) for path in value if str(path).strip()}


def _validate_obsidian_graph_operation(operation: Any, notes: list[ObsidianGraphNote]) -> None:
    if operation.operation_type != OBSIDIAN_MATERIALIZE_OPERATION_VERSION:
        raise ValueError("unsupported obsidian materialization operation type")
    if not notes:
        raise ValueError("obsidian materialization operation requires notes")
    for note in notes:
        if note.tenant_id != operation.tenant_id:
            raise ValueError("obsidian materialization tenant mismatch")
        if note.vault_id != operation.entity_id:
            raise ValueError("obsidian materialization vault mismatch")


def _postgres_graph_write_queue(pool: Any) -> Any:
    try:
        from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
    except ImportError as exc:
        raise _graph_write_queue_error(
            "graph write queue is enabled but durable queue adapter is unavailable"
        ) from exc
    return PostgresGraphWriteQueue(pool, enabled=True)


async def _ensure_graph_write_allowed(*, pool: Any, config: RAGConfig, tenant_id: str) -> None:
    try:
        from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed
    except ImportError as exc:
        raise _graph_write_queue_error(
            "graph write queue is enabled but graph write runtime guard is unavailable"
        ) from exc
    await ensure_graph_write_allowed(pool, config, tenant_id)


def _connection_bound_pool(conn: Any) -> Any:
    try:
        from triple_hybrid_rag.tenant import ConnectionBoundPool  # type: ignore[attr-defined]
    except ImportError as exc:
        raise _graph_write_queue_error(
            "graph write queue handler requires ConnectionBoundPool"
        ) from exc
    return ConnectionBoundPool(conn)


def _graph_write_queue_error(message: str) -> Exception:
    from triple_hybrid_rag.graph.write_queue import GraphWriteQueueError

    return GraphWriteQueueError(message)


async def _set_local_tenant_context(conn: Any, tenant_id: str) -> None:
    execute = getattr(conn, "execute", None)
    if callable(execute):
        await execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


def _coerce_obsidian_counts(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ValueError("graph write queue returned invalid obsidian result")
    return {key: int(value.get(key, 0)) for key in ObsidianGraphResult().to_json_dict()}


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
    wikilinks = [
        dict(link, embed=False)
        for link in cast(list[dict[str, object]], note.metadata.get("wikilinks", []))
    ]
    embeds = [
        dict(link, embed=True)
        for link in cast(list[dict[str, object]], note.metadata.get("embeds", []))
    ]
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
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = {
        "obsidian": {
            "schema_version": OBSIDIAN_GRAPH_SCHEMA_VERSION,
            "vault_id": source_note.vault_id,
            "vault_name": source_note.vault_name,
            "stale": False,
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
        "identity_version": "obsidian-relation-origin-v2"
        if "origin" in link
        else "obsidian-relation-legacy-v1",
    }
    if evidence is not None:
        metadata["evidence"] = evidence
    return metadata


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
            **({"origin": link["origin"]} if "origin" in link else {}),
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


async def _resolve_link_evidence(
    *, conn: Any, source_note: ObsidianGraphNote, link: dict[str, object]
) -> dict[str, Any]:
    origin = link.get("origin")
    if not isinstance(origin, dict):
        return _document_link_evidence(
            source_note=source_note, origin=None, reason="legacy_link_without_origin"
        )

    source_domain = origin.get("source_domain")
    if source_domain != "body":
        _validate_non_body_origin(origin, link)
        return _document_link_evidence(
            source_note=source_note, origin=origin, reason="document_only_source_domain"
        )

    char_start, char_end, raw_text = _validated_body_origin(origin, link)
    rows = await conn.fetch(
        """
        SELECT o.id::text AS occurrence_id, o.chunk_id::text AS chunk_id,
               o.start_char_offset AS occurrence_start_char_offset,
               o.end_char_offset AS occurrence_end_char_offset,
               o.chunker_version AS occurrence_chunker_version,
               o.metadata AS occurrence_metadata,
               c.text AS chunk_text,
               c.start_char_offset AS chunk_start_char_offset,
               c.end_char_offset AS chunk_end_char_offset,
               c.metadata AS chunk_metadata
        FROM rag_chunk_occurrences o
        JOIN rag_child_chunks c
          ON c.tenant_id = o.tenant_id
         AND c.document_id = o.document_id
         AND c.id = o.chunk_id
        WHERE o.tenant_id = $1
          AND o.document_id = $2::uuid
          AND o.start_char_offset IS NOT NULL
          AND o.end_char_offset IS NOT NULL
          AND c.start_char_offset IS NOT NULL
          AND c.end_char_offset IS NOT NULL
          AND COALESCE(c.metadata #>> '{obsidian,stale}', 'false') != 'true'
          AND o.start_char_offset <= $3
          AND o.end_char_offset >= $4
          AND c.start_char_offset <= $3
          AND c.end_char_offset >= $4
        ORDER BY o.index_in_document, o.id
        """,
        source_note.tenant_id,
        str(source_note.document_id),
        char_start,
        char_end,
    )
    current_source_hash = _current_obsidian_source_hash(source_note)
    if current_source_hash is None:
        return _document_link_evidence(
            source_note=source_note,
            origin=origin,
            reason="missing_current_source_hash",
        )
    matching_rows = [
        row
        for row in rows
        if _row_matches_current_generation(row=row, source_hash=current_source_hash)
        and _row_slice_matches_origin(
            row=row, char_start=char_start, char_end=char_end, raw_text=raw_text
        )
    ]
    if len(matching_rows) != 1:
        return _document_link_evidence(
            source_note=source_note,
            origin=origin,
            reason="ambiguous_occurrence" if matching_rows else "missing_occurrence",
        )

    row = matching_rows[0]
    return {
        **_document_link_evidence(source_note=source_note, origin=origin, reason=None),
        "resolution_state": "occurrence",
        "chunk_id": str(row["chunk_id"]),
        "occurrence_id": str(row["occurrence_id"]),
        "occurrence_span_offsets": {
            "char_start": row["occurrence_start_char_offset"],
            "char_end": row["occurrence_end_char_offset"],
        },
    }


def _validate_link_origins(notes: list[ObsidianGraphNote]) -> None:
    for note in notes:
        for _, _, links in _iter_link_groups(note):
            for link in links:
                origin = link.get("origin")
                if origin is None:
                    continue
                if not isinstance(origin, dict):
                    raise ValueError("obsidian link origin must be an object")
                if origin.get("source_domain") == "body":
                    _validated_body_origin(origin, link)
                else:
                    _validate_non_body_origin(origin, link)


def _validate_non_body_origin(origin: dict[str, Any], link: dict[str, object]) -> None:
    if origin.get("schema_version") != "obsidian-link-origin/v1":
        raise ValueError("unsupported obsidian link origin schema")
    if origin.get("source_domain") != "frontmatter":
        raise ValueError("unsupported obsidian link origin source domain")
    if origin.get("char_start") is not None or origin.get("char_end") is not None:
        raise ValueError("frontmatter obsidian link origin must not include body offsets")
    line_values: dict[str, int] = {}
    for key in ("line_start", "line_end"):
        value = origin.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("obsidian link origin line numbers must be positive integers")
        line_values[key] = value
    if line_values["line_end"] < line_values["line_start"]:
        raise ValueError("obsidian link origin line range is invalid")
    raw_text = origin.get("raw_text")
    if not isinstance(raw_text, str) or not raw_text:
        raise ValueError("obsidian link origin raw_text must be non-empty")
    _validate_raw_link_matches_link(raw_text, link)


def _validated_body_origin(origin: dict[str, Any], link: dict[str, object]) -> tuple[int, int, str]:
    if origin.get("schema_version") != "obsidian-link-origin/v1":
        raise ValueError("unsupported obsidian link origin schema")
    raw_text = origin.get("raw_text")
    if not isinstance(raw_text, str) or not raw_text:
        raise ValueError("obsidian link origin raw_text must be non-empty")
    char_start = origin.get("char_start")
    char_end = origin.get("char_end")
    if (
        isinstance(char_start, bool)
        or isinstance(char_end, bool)
        or not isinstance(char_start, int)
        or not isinstance(char_end, int)
        or char_start < 0
        or char_end <= char_start
        or char_end - char_start != len(raw_text)
    ):
        raise ValueError("obsidian link origin body offsets must be a valid raw_text span")
    body_text_length = origin.get("body_text_length")
    if (
        isinstance(body_text_length, bool)
        or not isinstance(body_text_length, int)
        or body_text_length < char_end
    ):
        raise ValueError("obsidian link origin body span is out of bounds")
    line_values: dict[str, int] = {}
    for key in ("line_start", "line_end"):
        value = origin.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("obsidian link origin line numbers must be positive integers")
        line_values[key] = value
    if line_values["line_end"] < line_values["line_start"]:
        raise ValueError("obsidian link origin line range is invalid")
    _validate_raw_link_matches_link(raw_text, link)
    return char_start, char_end, raw_text


def _validate_raw_link_matches_link(raw_text: str, link: dict[str, object]) -> None:
    match = _OBSIDIAN_RAW_LINK_PATTERN.fullmatch(raw_text)
    if not match:
        raise ValueError("obsidian link origin raw_text must be one complete wikilink")
    raw_link = _parse_raw_link(match.group(2))
    expected_embed = bool(link.get("embed"))
    if bool(match.group(1)) != expected_embed:
        raise ValueError("obsidian link origin embed flag mismatch")
    for key in ("target", "alias", "heading", "block_id"):
        if raw_link[key] != link.get(key):
            raise ValueError("obsidian link origin raw_text does not match link metadata")


def _parse_raw_link(raw_value: str) -> dict[str, str | None]:
    target_part, alias = _split_once(raw_value.strip(), "|")
    target = target_part.strip()
    heading = None
    block_id = None
    if "#" in target:
        target, heading = _split_once(target, "#")
        heading = heading.strip() if heading is not None else None
        heading = heading or None
    if "^" in target:
        target, block_id = _split_once(target, "^")
        block_id = block_id.strip() if block_id is not None else None
        block_id = block_id or None
    return {
        "target": target.strip(),
        "alias": alias.strip() if alias else None,
        "heading": heading,
        "block_id": block_id,
    }


def _current_obsidian_source_hash(source_note: ObsidianGraphNote) -> str | None:
    source_hash = source_note.metadata.get("source_hash")
    return source_hash if isinstance(source_hash, str) and source_hash else None


def _row_matches_current_generation(*, row: Any, source_hash: str) -> bool:
    if row["occurrence_chunker_version"] != CHUNKER_CONTRACT_VERSION:
        return False
    occurrence_obsidian = _json_dict(row["occurrence_metadata"]).get("obsidian", {})
    chunk_obsidian = _json_dict(row["chunk_metadata"]).get("obsidian", {})
    if not isinstance(occurrence_obsidian, dict) or not isinstance(chunk_obsidian, dict):
        return False
    for metadata in (occurrence_obsidian, chunk_obsidian):
        if metadata.get("sync_schema_version") != OBSIDIAN_SYNC_SCHEMA_VERSION:
            return False
        if metadata.get("source_hash") != source_hash:
            return False
        if metadata.get("chunk_generation_id") != source_hash:
            return False
    return True


def _row_slice_matches_origin(*, row: Any, char_start: int, char_end: int, raw_text: str) -> bool:
    chunk_start = row["chunk_start_char_offset"]
    chunk_text = row["chunk_text"]
    if isinstance(chunk_start, bool) or not isinstance(chunk_start, int):
        return False
    if not isinstance(chunk_text, str):
        return False
    relative_start = char_start - chunk_start
    relative_end = char_end - chunk_start
    if relative_start < 0 or relative_end > len(chunk_text):
        return False
    return chunk_text[relative_start:relative_end] == raw_text


def _split_once(value: str, separator: str) -> tuple[str, str | None]:
    if separator not in value:
        return value, None
    left, right = value.split(separator, 1)
    return left, right


def _document_link_evidence(
    *, source_note: ObsidianGraphNote, origin: dict[str, Any] | None, reason: str | None
) -> dict[str, Any]:
    source_domain = str(origin.get("source_domain") if isinstance(origin, dict) else "legacy")
    char_start = origin.get("char_start") if isinstance(origin, dict) else None
    char_end = origin.get("char_end") if isinstance(origin, dict) else None
    evidence = {
        "schema_version": "obsidian-link-evidence/v1",
        "document_id": str(source_note.document_id),
        "chunk_id": None,
        "occurrence_id": None,
        "span_offsets": {"char_start": char_start, "char_end": char_end},
        "source_domain": source_domain,
        "raw_text": str(origin.get("raw_text") or "") if isinstance(origin, dict) else "",
        "resolution_state": "document_only",
    }
    if reason is not None:
        evidence["reason"] = reason
    return evidence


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


async def _upsert_relation(
    *,
    conn: Any,
    tenant_id: str,
    document_id: UUID,
    relation_type: str,
    subject_entity_id: UUID,
    object_entity_id: UUID,
    metadata: dict[str, Any],
) -> UUID:
    provenance = TripleProvenance.from_metadata(
        metadata | {"source": str(document_id), "extraction_method": "obsidian_graph"},
        default_confidence=1.0,
    )
    stored_metadata = metadata | provenance.to_metadata()
    relation_id = await _existing_or_stable_relation_id(
        conn=conn,
        tenant_id=tenant_id,
        metadata=metadata,
    )
    row = await conn.fetchrow(
        """
        INSERT INTO rag_relations (
            id, tenant_id, document_id, relation_type, subject_entity_id,
            object_entity_id, confidence, metadata
        ) VALUES ($1::uuid, $2, $3, $4, $5, $6, 1.0, $7::jsonb)
        ON CONFLICT (id) DO UPDATE SET
            document_id = EXCLUDED.document_id,
            relation_type = EXCLUDED.relation_type,
            subject_entity_id = EXCLUDED.subject_entity_id,
            object_entity_id = EXCLUDED.object_entity_id,
            confidence = EXCLUDED.confidence,
            metadata = EXCLUDED.metadata
        WHERE rag_relations.tenant_id = EXCLUDED.tenant_id
        RETURNING id
        """,
        str(relation_id),
        tenant_id,
        document_id,
        relation_type,
        subject_entity_id,
        object_entity_id,
        json.dumps(stored_metadata),
    )
    return UUID(str(row["id"]))


async def _existing_or_stable_relation_id(
    *, conn: Any, tenant_id: str, metadata: dict[str, Any]
) -> UUID:
    dedupe_key = str(metadata["dedupe_key"])
    row = await conn.fetchrow(
        """
        SELECT id::text AS id
        FROM rag_relations
        WHERE tenant_id = $1
          AND metadata #>> '{dedupe_key}' = $2
        ORDER BY created_at, id
        LIMIT 1
        """,
        tenant_id,
        dedupe_key,
    )
    if row:
        return UUID(str(row["id"]))
    return uuid5(NAMESPACE_URL, f"obsidian-relation:{tenant_id}:{dedupe_key}")


async def _mark_absent_obsidian_relations_stale(
    conn: Any,
    tenant_id: str,
    vault_id: str,
    active_relation_ids: set[UUID],
    source_note_paths: set[str],
) -> None:
    stale_relation_ids = await conn.fetch(
        """
        UPDATE rag_relations
        SET metadata = jsonb_set(
            COALESCE(metadata, '{}'::jsonb),
            '{obsidian,stale}',
            'true'::jsonb,
            true
        )
        WHERE tenant_id = $1
          AND relation_type = ANY($2::text[])
          AND COALESCE(metadata #>> '{obsidian,vault_id}', '') = $3
          AND COALESCE(metadata #>> '{source_note_path}', '') = ANY($5::text[])
          AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
          AND NOT (id = ANY($4::uuid[]))
        RETURNING id::text AS id
        """,
        tenant_id,
        [OBSIDIAN_LINK_RELATION_TYPE, OBSIDIAN_EMBED_RELATION_TYPE],
        vault_id,
        [str(relation_id) for relation_id in active_relation_ids],
        sorted(source_note_paths),
    )
    for row in stale_relation_ids:
        await _delete_generated_relation_evidence(
            conn=conn, tenant_id=tenant_id, relation_id=UUID(str(row["id"]))
        )


async def _sync_relation_evidence(
    *, conn: Any, tenant_id: str, relation_id: UUID, evidence: dict[str, Any]
) -> None:
    if evidence.get("resolution_state") != "occurrence" or not evidence.get("occurrence_id"):
        await _delete_generated_relation_evidence(
            conn=conn, tenant_id=tenant_id, relation_id=relation_id
        )
        return
    link = _relation_evidence_link(tenant_id=tenant_id, relation_id=relation_id, evidence=evidence)
    await _delete_generated_relation_evidence(
        conn=conn,
        tenant_id=tenant_id,
        relation_id=relation_id,
        except_evidence_id=link.evidence_id,
    )
    await _upsert_relation_evidence(conn=conn, evidence=link)


def _relation_evidence_link(
    *, tenant_id: str, relation_id: UUID, evidence: dict[str, Any]
) -> EvidenceLink:
    span_offsets = evidence.get("span_offsets")
    if not isinstance(span_offsets, dict):
        raise ValueError("occurrence evidence must include span offsets")
    char_start = int(span_offsets["char_start"])
    char_end = int(span_offsets["char_end"])
    occurrence_id = str(evidence["occurrence_id"])
    document_id = str(evidence["document_id"])
    chunk_id = str(evidence["chunk_id"])
    evidence_id = _relation_evidence_public_id(
        tenant_id=tenant_id,
        relation_id=relation_id,
        occurrence_id=occurrence_id,
        char_start=char_start,
        char_end=char_end,
    )
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation_id),
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(char_start=char_start, char_end=char_end),
        weight=1.0,
        extractor_id="obsidian-graph",
        model_id="deterministic-parser",
        provider="postgresql",
        provider_version=OBSIDIAN_GRAPH_SCHEMA_VERSION,
        citation_label=f"[O:{str(relation_id)[:8]}]",
        metadata={
            "obsidian": {
                "schema_version": OBSIDIAN_GRAPH_SCHEMA_VERSION,
                "evidence_schema_version": _OBSIDIAN_RELATION_EVIDENCE_SCHEMA_VERSION,
            },
            "evidence_text": str(evidence.get("raw_text") or ""),
            "origin": evidence.get("origin"),
        },
    )


def _relation_evidence_public_id(
    *,
    tenant_id: str,
    relation_id: UUID,
    occurrence_id: str,
    char_start: int,
    char_end: int,
) -> str:
    material = json.dumps(
        {
            "tenant_id": tenant_id,
            "relation_id": str(relation_id),
            "occurrence_id": occurrence_id,
            "char_start": char_start,
            "char_end": char_end,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"obsidian-relation-evidence:{uuid5(NAMESPACE_URL, material)}"


async def _upsert_relation_evidence(conn: Any, evidence: EvidenceLink) -> None:
    evidence_uuid = uuid5(
        NAMESPACE_URL, f"obsidian-evidence:{evidence.tenant_id}:{evidence.evidence_id}"
    )
    checksum = uuid5(
        NAMESPACE_URL,
        ":".join(
            [
                evidence.tenant_id,
                evidence.evidence_id,
                evidence.document_id,
                evidence.chunk_id,
                str(evidence.span_offsets.char_start),
                str(evidence.span_offsets.char_end),
            ]
        ),
    )
    await conn.execute(
        """
        INSERT INTO rag_evidence_links (
            id, tenant_id, document_id, chunk_id, span_start, span_end, evidence_text,
            owner_type, owner_id, extractor_id, confidence, checksum, evidence_id,
            owner_public_id, page_start, page_end, char_start, char_end, weight,
            model_id, provider, provider_version, citation_label, occurrence_id,
            metadata
        ) VALUES (
            $1::uuid, $2, $3::uuid, $4::uuid, $5, $6, $7, $8, $9::uuid, $10, $11,
            $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23,
            $24::uuid, $25::jsonb
        )
        ON CONFLICT (tenant_id, evidence_id) DO UPDATE SET
            document_id = EXCLUDED.document_id,
            chunk_id = EXCLUDED.chunk_id,
            span_start = EXCLUDED.span_start,
            span_end = EXCLUDED.span_end,
            evidence_text = EXCLUDED.evidence_text,
            owner_type = EXCLUDED.owner_type,
            owner_id = EXCLUDED.owner_id,
            owner_public_id = EXCLUDED.owner_public_id,
            occurrence_id = EXCLUDED.occurrence_id,
            confidence = EXCLUDED.confidence,
            weight = EXCLUDED.weight,
            metadata = EXCLUDED.metadata
        """,
        str(evidence_uuid),
        evidence.tenant_id,
        evidence.document_id,
        evidence.chunk_id,
        evidence.span_offsets.char_start,
        evidence.span_offsets.char_end,
        str(evidence.metadata.get("evidence_text") or evidence.citation_label),
        evidence.owner_type.value,
        evidence.owner_id,
        evidence.extractor_id,
        float(evidence.weight),
        str(checksum),
        evidence.evidence_id,
        evidence.owner_id,
        evidence.span_offsets.page_start,
        evidence.span_offsets.page_end,
        evidence.span_offsets.char_start,
        evidence.span_offsets.char_end,
        float(evidence.weight),
        evidence.model_id,
        evidence.provider,
        evidence.provider_version,
        evidence.citation_label,
        evidence.occurrence_id,
        json.dumps(dict(evidence.metadata) | {"evidence_link": evidence.to_dict()}),
    )


async def _delete_generated_relation_evidence(
    *,
    conn: Any,
    tenant_id: str,
    relation_id: UUID,
    except_evidence_id: str | None = None,
) -> None:
    await conn.execute(
        """
        DELETE FROM rag_evidence_links
        WHERE tenant_id = $1
          AND owner_type = 'relation'
          AND (owner_public_id = $2 OR owner_id = $2::uuid)
          AND metadata #>> '{obsidian,evidence_schema_version}' = $3
          AND ($4::text IS NULL OR evidence_id != $4)
        """,
        tenant_id,
        str(relation_id),
        _OBSIDIAN_RELATION_EVIDENCE_SCHEMA_VERSION,
        except_evidence_id,
    )


async def _count_backlinks(conn: Any, tenant_id: str, vault_id: str) -> int:
    row = await conn.fetchrow(
        """
        SELECT COUNT(*) AS backlink_count
        FROM rag_relations
        WHERE tenant_id = $1
          AND relation_type = $2
          AND COALESCE(metadata #>> '{obsidian,vault_id}', '') = $3
          AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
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
