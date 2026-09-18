# pyright: reportMissingTypeStubs=false, reportMissingImports=false, reportExplicitAny=false, reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false
from __future__ import annotations

import copy
import hashlib
import json
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.ingestion import (
    ObsidianParseRequest,
    parse_obsidian_note,
)
from triple_hybrid_rag.ingestion.obsidian_graph import (
    OBSIDIAN_EMBED_RELATION_TYPE,
    OBSIDIAN_LINK_RELATION_TYPE,
    OBSIDIAN_NOTE_ENTITY_TYPE,
    OBSIDIAN_UNRESOLVED_ENTITY_TYPE,
    ObsidianGraphMaterializer,
    ObsidianGraphNote,
)


class FakeTransaction:
    def __init__(self, conn: FakeGraphConn) -> None:
        self.conn = conn
        self._entities: dict[UUID, dict[str, Any]] | None = None
        self._relations: dict[UUID, dict[str, Any]] | None = None
        self._evidence_links: dict[str, dict[str, Any]] | None = None

    async def __aenter__(self) -> FakeTransaction:
        self._entities = copy.deepcopy(self.conn.entities)
        self._relations = copy.deepcopy(self.conn.relations)
        self._evidence_links = copy.deepcopy(self.conn.evidence_links)
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is not None:
            self.conn.entities = self._entities or {}
            self.conn.relations = self._relations or {}
            self.conn.evidence_links = self._evidence_links or {}
        return None


class FakeGraphConn:
    def __init__(self) -> None:
        self.entities: dict[UUID, dict[str, Any]] = {}
        self.relations: dict[UUID, dict[str, Any]] = {}
        self.occurrences: list[dict[str, Any]] = []
        self.evidence_links: dict[str, dict[str, Any]] = {}
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def add_occurrence(
        self,
        *,
        tenant_id: str,
        document_id: UUID,
        start_char_offset: int,
        end_char_offset: int,
        chunk_text: str,
        chunk_start_char_offset: int = 0,
        stale: bool = False,
        source_hash: str | None = None,
        sync_schema_version: str = "obsidian-sync/v1",
        chunker_version: str = "chunker/v1",
    ) -> dict[str, Any]:
        generation_hash = source_hash or hashlib.sha256(b"default-generation").hexdigest()
        metadata = {
            "obsidian": {
                "source_hash": generation_hash,
                "chunk_generation_id": generation_hash,
                "sync_schema_version": sync_schema_version,
                "stale": stale,
            }
        }
        row = {
            "occurrence_id": str(uuid4()),
            "chunk_id": str(uuid4()),
            "tenant_id": tenant_id,
            "document_id": str(document_id),
            "occurrence_start_char_offset": start_char_offset,
            "occurrence_end_char_offset": end_char_offset,
            "occurrence_chunker_version": chunker_version,
            "occurrence_metadata": metadata,
            "chunk_text": chunk_text,
            "chunk_start_char_offset": chunk_start_char_offset,
            "chunk_end_char_offset": chunk_start_char_offset + len(chunk_text),
            "chunk_metadata": metadata,
            "stale": stale,
            "index_in_document": len(self.occurrences),
        }
        self.occurrences.append(row)
        return row

    def transaction(self) -> FakeTransaction:
        return FakeTransaction(self)

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        if "INSERT INTO rag_entities" in sql:
            tenant_id = str(args[0])
            canonical_name = str(args[4])
            existing_id = next(
                (
                    entity_id
                    for entity_id, entity in self.entities.items()
                    if entity["tenant_id"] == tenant_id
                    and entity["canonical_name"] == canonical_name
                ),
                None,
            )
            entity_id = existing_id or uuid4()
            self.entities[entity_id] = {
                "id": entity_id,
                "tenant_id": tenant_id,
                "document_id": args[1],
                "entity_type": args[2],
                "name": args[3],
                "canonical_name": canonical_name,
                "description": args[5],
                "metadata": json.loads(args[6]),
            }
            return {"id": entity_id}
        if "FROM rag_relations" in sql and "metadata #>> '{dedupe_key}'" in sql:
            tenant_id, dedupe_key = args
            matches = [
                relation
                for relation in self.relations.values()
                if relation["tenant_id"] == tenant_id
                and relation["metadata"].get("dedupe_key") == dedupe_key
            ]
            if not matches:
                return None
            return {"id": str(sorted(matches, key=lambda row: str(row["id"]))[0]["id"])}
        if "INSERT INTO rag_relations" in sql:
            relation_id = UUID(str(args[0]))
            self.relations[relation_id] = {
                "id": relation_id,
                "tenant_id": args[1],
                "document_id": args[2],
                "relation_type": args[3],
                "subject_entity_id": args[4],
                "object_entity_id": args[5],
                "confidence": 1.0,
                "metadata": json.loads(args[6]),
            }
            return {"id": relation_id}
        if "COUNT(*) AS backlink_count" in sql:
            tenant_id, relation_type, vault_id = args
            return {
                "backlink_count": sum(
                    1
                    for relation in self.relations.values()
                    if relation["tenant_id"] == tenant_id
                    and relation["relation_type"] == relation_type
                    and relation["metadata"]["obsidian"]["vault_id"] == vault_id
                    and relation["metadata"]["obsidian"].get("stale") is not True
                    and relation["metadata"]["resolution_state"] == "resolved"
                )
            }
        raise AssertionError(f"Unexpected fetchrow SQL: {sql}")

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "FROM rag_chunk_occurrences" in sql:
            tenant_id, document_id, char_start, char_end = args
            rows = [
                {
                    "occurrence_id": row["occurrence_id"],
                    "chunk_id": row["chunk_id"],
                    "occurrence_start_char_offset": row["occurrence_start_char_offset"],
                    "occurrence_end_char_offset": row["occurrence_end_char_offset"],
                    "occurrence_chunker_version": row["occurrence_chunker_version"],
                    "occurrence_metadata": row["occurrence_metadata"],
                    "chunk_text": row["chunk_text"],
                    "chunk_start_char_offset": row["chunk_start_char_offset"],
                    "chunk_end_char_offset": row["chunk_end_char_offset"],
                    "chunk_metadata": row["chunk_metadata"],
                }
                for row in self.occurrences
                if row["tenant_id"] == tenant_id
                and row["document_id"] == str(document_id)
                and not row["stale"]
                and row["occurrence_start_char_offset"] <= char_start
                and row["occurrence_end_char_offset"] >= char_end
                and row["chunk_start_char_offset"] <= char_start
                and row["chunk_end_char_offset"] >= char_end
            ]
            return sorted(
                rows,
                key=lambda row: (
                    row["occurrence_start_char_offset"],
                    row["occurrence_id"],
                ),
            )
        if "UPDATE rag_relations" in sql and "RETURNING id::text AS id" in sql:
            tenant_id, relation_types, vault_id, active_ids, source_note_paths = args
            stale_rows: list[dict[str, Any]] = []
            active = {str(value) for value in active_ids}
            source_paths = {str(value) for value in source_note_paths}
            for relation in self.relations.values():
                if (
                    relation["tenant_id"] == tenant_id
                    and relation["relation_type"] in relation_types
                    and relation["metadata"]["obsidian"]["vault_id"] == vault_id
                    and relation["metadata"].get("source_note_path") in source_paths
                    and relation["metadata"]["obsidian"].get("stale") is not True
                    and str(relation["id"]) not in active
                ):
                    relation["metadata"]["obsidian"]["stale"] = True
                    stale_rows.append({"id": str(relation["id"])})
            return stale_rows
        if "JOIN rag_entities source" in sql and "JOIN rag_entities target" in sql:
            tenant_id, relation_type, target_canonical_name, vault_id = args
            backlink_rows: list[dict[str, Any]] = []
            for relation in self.relations.values():
                if relation["tenant_id"] != tenant_id or relation["relation_type"] != relation_type:
                    continue
                if relation["metadata"]["obsidian"]["vault_id"] != vault_id:
                    continue
                if relation["metadata"]["obsidian"].get("stale") is True:
                    continue
                target = self.entities[relation["object_entity_id"]]
                if target["canonical_name"] != target_canonical_name:
                    continue
                source = self.entities[relation["subject_entity_id"]]
                backlink_rows.append(
                    {
                        "source_name": source["name"],
                        "source_metadata": source["metadata"],
                        "relation_metadata": relation["metadata"],
                    }
                )
            return sorted(backlink_rows, key=lambda row: row["source_name"])
        raise AssertionError(f"Unexpected fetch SQL: {sql}")

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        if "set_config('app.tenant_id'" in sql:
            return "SELECT 1"
        if "DELETE FROM rag_evidence_links" in sql:
            tenant_id, relation_id, schema_version, except_evidence_id = args
            self.evidence_links = {
                evidence_id: evidence
                for evidence_id, evidence in self.evidence_links.items()
                if not (
                    evidence["tenant_id"] == tenant_id
                    and evidence["owner_id"] == str(relation_id)
                    and evidence["metadata"].get("obsidian", {}).get("evidence_schema_version")
                    == schema_version
                    and evidence_id != except_evidence_id
                )
            }
            return "DELETE 1"
        if "INSERT INTO rag_evidence_links" in sql:
            evidence_id = str(args[12])
            self.evidence_links[evidence_id] = {
                "id": UUID(str(args[0])),
                "tenant_id": args[1],
                "document_id": args[2],
                "chunk_id": args[3],
                "span_start": args[4],
                "span_end": args[5],
                "evidence_text": args[6],
                "owner_type": args[7],
                "owner_id": str(args[8]),
                "extractor_id": args[9],
                "confidence": args[10],
                "checksum": args[11],
                "evidence_id": evidence_id,
                "owner_public_id": args[13],
                "char_start": args[16],
                "char_end": args[17],
                "occurrence_id": args[23],
                "metadata": json.loads(args[24]),
            }
            return "INSERT 0 1"
        raise AssertionError(f"Unexpected execute SQL: {sql}")


class FakeGraphPool:
    def __init__(self, conn: FakeGraphConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


def _note(
    path: str,
    text: str,
    *,
    tenant_id: str = "tenant-a",
    vault_id: str = "vault-1",
    known_note_paths: list[str] | None = None,
) -> ObsidianGraphNote:
    parsed = parse_obsidian_note(
        ObsidianParseRequest(
            text=text,
            vault_id=vault_id,
            vault_name="Research Vault",
            note_path=path,
            known_note_paths=known_note_paths or [],
            import_run_id="run-31",
        )
    )
    obsidian = cast(dict[str, Any], parsed.metadata["obsidian"])
    return ObsidianGraphNote(
        tenant_id=tenant_id,
        vault_id=vault_id,
        vault_name="Research Vault",
        note_path=path,
        document_id=uuid4(),
        metadata=obsidian,
    )


def _materializer(conn: FakeGraphConn) -> ObsidianGraphMaterializer:
    return ObsidianGraphMaterializer(pool=FakeGraphPool(conn))


def _entity_by_path(conn: FakeGraphConn, note_path: str) -> dict[str, Any]:
    return next(
        entity
        for entity in conn.entities.values()
        if entity["metadata"]["obsidian"].get("note_path") == note_path
    )


def _relations(conn: FakeGraphConn, relation_type: str) -> list[dict[str, Any]]:
    return [
        relation
        for relation in conn.relations.values()
        if relation["relation_type"] == relation_type
    ]


@pytest.mark.asyncio
async def test_wikilinks_materialize_note_entities_and_edges() -> None:
    conn = FakeGraphConn()
    notes = [
        _note(
            "Projects/Alpha.md",
            "# Alpha\nLinks to [[Beta|Beta alias]].",
            known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
        ),
        _note("Projects/Beta.md", "---\naliases: [Beta Alias]\n---\n# Beta"),
    ]

    result = await _materializer(conn).materialize_notes(notes)

    assert result.resolved_links == 1
    assert result.relations == 1
    assert result.backlinks == 1
    assert {entity["entity_type"] for entity in conn.entities.values()} == {
        OBSIDIAN_NOTE_ENTITY_TYPE
    }
    alpha = _entity_by_path(conn, "Projects/Alpha.md")
    beta = _entity_by_path(conn, "Projects/Beta.md")
    relation = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]
    assert relation["subject_entity_id"] == alpha["id"]
    assert relation["object_entity_id"] == beta["id"]
    assert relation["metadata"]["source_note_path"] == "Projects/Alpha.md"
    assert relation["metadata"]["target_note_path"] == "Projects/Beta.md"
    assert relation["metadata"]["resolution_state"] == "resolved"
    assert relation["metadata"]["obsidian"]["vault_id"] == "vault-1"
    assert beta["canonical_name"] == "obsidian:vault-1:projects/beta.md"


@pytest.mark.asyncio
async def test_body_link_evidence_resolves_unique_chunk_occurrence() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta|Beta alias]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    link = cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]
    origin = cast(dict[str, Any], link["origin"])
    occurrence = conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta|Beta alias]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )

    await _materializer(conn).materialize_notes([alpha, beta])

    relation = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]
    evidence = relation["metadata"]["evidence"]
    assert evidence["schema_version"] == "obsidian-link-evidence/v1"
    assert evidence["resolution_state"] == "occurrence"
    assert evidence["document_id"] == str(alpha.document_id)
    assert evidence["chunk_id"] == occurrence["chunk_id"]
    assert evidence["occurrence_id"] == occurrence["occurrence_id"]
    assert evidence["span_offsets"] == {
        "char_start": origin["char_start"],
        "char_end": origin["char_end"],
    }


@pytest.mark.asyncio
async def test_link_evidence_falls_back_when_occurrence_missing_ambiguous_or_other_tenant() -> None:
    for case, occurrence_count, occurrence_tenant, expected_reason in [
        ("missing", 0, "tenant-a", "missing_occurrence"),
        ("ambiguous", 2, "tenant-a", "ambiguous_occurrence"),
        ("other-tenant", 1, "tenant-b", "missing_occurrence"),
    ]:
        conn = FakeGraphConn()
        alpha = _note(
            f"Projects/{case}-Alpha.md",
            "# Alpha\nLinks to [[Beta]].",
            known_note_paths=[f"Projects/{case}-Alpha.md", "Projects/Beta.md"],
        )
        beta = _note("Projects/Beta.md", "# Beta")
        link = cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]
        origin = cast(dict[str, Any], link["origin"])
        for _ in range(occurrence_count):
            conn.add_occurrence(
                tenant_id=occurrence_tenant,
                document_id=alpha.document_id,
                start_char_offset=0,
                end_char_offset=cast(int, origin["char_end"]),
                chunk_text="# Alpha\nLinks to [[Beta]].",
                source_hash=cast(str, alpha.metadata["source_hash"]),
            )

        await _materializer(conn).materialize_notes([alpha, beta])

        evidence = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["metadata"]["evidence"]
        assert evidence["resolution_state"] == "document_only"
        assert evidence["reason"] == expected_reason
        assert evidence["occurrence_id"] is None


@pytest.mark.asyncio
async def test_frontmatter_and_legacy_links_use_document_only_evidence() -> None:
    conn = FakeGraphConn()
    source_document_id = uuid4()
    notes = [
        ObsidianGraphNote(
            tenant_id="tenant-a",
            vault_id="vault-1",
            vault_name="Research Vault",
            note_path="Projects/Alpha.md",
            document_id=source_document_id,
            metadata={
                "note_title": "Alpha",
                "wikilinks": [
                    {
                        "target": "Beta",
                        "alias": None,
                        "heading": None,
                        "block_id": None,
                        "embed": False,
                        "source": "frontmatter",
                        "origin": {
                            "schema_version": "obsidian-link-origin/v1",
                            "source_domain": "frontmatter",
                            "char_start": None,
                            "char_end": None,
                            "line_start": 2,
                            "line_end": 2,
                            "raw_text": "[[Beta]]",
                        },
                    },
                    {
                        "target": "Beta",
                        "alias": "legacy",
                        "heading": None,
                        "block_id": None,
                        "embed": False,
                        "source": "body",
                    },
                ],
                "embeds": [],
                "aliases": [],
            },
        ),
        _note("Projects/Beta.md", "# Beta"),
    ]

    await _materializer(conn).materialize_notes(notes)

    evidence_by_raw_text = {
        relation["metadata"]["evidence"]["raw_text"]: relation["metadata"]["evidence"]
        for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
    }
    assert evidence_by_raw_text["[[Beta]]"]["reason"] == "document_only_source_domain"
    assert evidence_by_raw_text["[[Beta]]"]["document_id"] == str(source_document_id)
    legacy_evidence = next(
        relation["metadata"]["evidence"]
        for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
        if relation["metadata"]["alias"] == "legacy"
    )
    assert legacy_evidence["reason"] == "legacy_link_without_origin"
    assert legacy_evidence["document_id"] == str(source_document_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin_update",
    [
        {"schema_version": "wrong"},
        {"char_start": True},
        {"char_start": -1},
        {"char_start": 10, "char_end": 5},
        {"char_end": 999},
        {"line_start": 3, "line_end": 2},
        {"raw_text": "[[Alpha]]"},
        {"raw_text": "not-a-wikilink"},
    ],
)
async def test_invalid_body_origin_is_rejected_before_sql(
    origin_update: dict[str, object],
) -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    link = cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]
    link["origin"] = dict(cast(dict[str, object], link["origin"])) | origin_update

    with pytest.raises(ValueError, match="obsidian link origin|unsupported obsidian"):
        await _materializer(conn).materialize_notes([alpha, beta])

    assert conn.executed == []


@pytest.mark.asyncio
async def test_stale_or_mismatched_child_text_does_not_prove_occurrence() -> None:
    for case, chunk_text, stale in [
        ("mismatch", "# Alpha\nLinks to [[Gamma]].", False),
        ("stale", "# Alpha\nLinks to [[Beta]].", True),
    ]:
        conn = FakeGraphConn()
        alpha = _note(
            f"Projects/{case}-Alpha.md",
            "# Alpha\nLinks to [[Beta]].",
            known_note_paths=[f"Projects/{case}-Alpha.md", "Projects/Beta.md"],
        )
        beta = _note("Projects/Beta.md", "# Beta")
        link = cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]
        origin = cast(dict[str, Any], link["origin"])
        conn.add_occurrence(
            tenant_id="tenant-a",
            document_id=alpha.document_id,
            start_char_offset=0,
            end_char_offset=cast(int, origin["char_end"]),
            chunk_text=chunk_text,
            stale=stale,
            source_hash=cast(str, alpha.metadata["source_hash"]),
        )

        await _materializer(conn).materialize_notes([alpha, beta])

        evidence = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["metadata"]["evidence"]
        assert evidence["resolution_state"] == "document_only"
        assert evidence["reason"] == "missing_occurrence"


@pytest.mark.asyncio
async def test_old_generation_occurrence_does_not_create_false_ambiguity() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash="old-generation",
    )
    current = conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )

    await _materializer(conn).materialize_notes([alpha, beta])

    evidence = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["metadata"]["evidence"]
    assert evidence["resolution_state"] == "occurrence"
    assert evidence["occurrence_id"] == current["occurrence_id"]


@pytest.mark.asyncio
async def test_missing_current_generation_or_chunker_version_stays_document_only() -> None:
    cases: list[tuple[str, str | None, str, str]] = [
        ("old-generation", "old-generation", "obsidian-sync/v1", "chunker/v1"),
        ("bad-sync-schema", None, "obsidian-sync/old", "chunker/v1"),
        ("bad-chunker", None, "obsidian-sync/v1", "chunker/old"),
    ]
    for case, source_hash_override, sync_schema_version, chunker_version in cases:
        conn = FakeGraphConn()
        alpha = _note(
            f"Projects/{case}-Alpha.md",
            "# Alpha\nLinks to [[Beta]].",
            known_note_paths=[f"Projects/{case}-Alpha.md", "Projects/Beta.md"],
        )
        beta = _note("Projects/Beta.md", "# Beta")
        origin = cast(
            dict[str, Any],
            cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
        )
        conn.add_occurrence(
            tenant_id="tenant-a",
            document_id=alpha.document_id,
            start_char_offset=0,
            end_char_offset=cast(int, origin["char_end"]),
            chunk_text="# Alpha\nLinks to [[Beta]].",
            source_hash=source_hash_override or cast(str, alpha.metadata["source_hash"]),
            sync_schema_version=sync_schema_version,
            chunker_version=chunker_version,
        )

        await _materializer(conn).materialize_notes([alpha, beta])

        evidence = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["metadata"]["evidence"]
        assert evidence["resolution_state"] == "document_only"
        assert evidence["reason"] == "missing_occurrence"
        assert conn.evidence_links == {}


@pytest.mark.asyncio
async def test_legacy_dedupe_key_is_unchanged_without_origin() -> None:
    source = ObsidianGraphNote(
        tenant_id="tenant-a",
        vault_id="vault-1",
        vault_name="Research Vault",
        note_path="Projects/Alpha.md",
        document_id=uuid4(),
        metadata={},
    )
    link: dict[str, object] = {
        "target": "Beta",
        "alias": None,
        "heading": None,
        "block_id": None,
        "embed": False,
        "source": "body",
    }
    resolution = type(
        "Resolution",
        (),
        {
            "target_path": "Projects/Beta.md",
            "state": "resolved",
            "candidates": ["Projects/Beta.md"],
        },
    )()
    material = json.dumps(
        {
            "vault_id": source.vault_id,
            "source_note_path": source.note_path,
            "target": link.get("target"),
            "target_note_path": resolution.target_path,
            "state": resolution.state,
            "kind": "wikilink",
            "alias": link.get("alias"),
            "heading": link.get("heading"),
            "block_id": link.get("block_id"),
            "source": link.get("source"),
        },
        sort_keys=True,
    )

    from triple_hybrid_rag.ingestion.obsidian_graph import _relation_dedupe_key

    assert (
        _relation_dedupe_key(source, link, "wikilink", resolution)
        == hashlib.sha256(material.encode("utf-8")).hexdigest()
    )


@pytest.mark.asyncio
async def test_alias_links_resolve_to_note_entity() -> None:
    conn = FakeGraphConn()
    notes = [
        _note("Daily/Today.md", "# Today\nSee [[Project Codename]]."),
        _note("Projects/Alpha.md", "---\naliases: [Project Codename]\n---\n# Alpha"),
    ]

    result = await _materializer(conn).materialize_notes(notes)

    relation = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]
    assert result.resolved_links == 1
    assert relation["metadata"]["target_note_path"] == "Projects/Alpha.md"
    assert conn.entities[relation["object_entity_id"]]["entity_type"] == OBSIDIAN_NOTE_ENTITY_TYPE


@pytest.mark.asyncio
async def test_embeds_materialize_distinct_relation_type() -> None:
    conn = FakeGraphConn()
    notes = [
        _note("Projects/Alpha.md", "# Alpha\n![[Projects/Beta]]."),
        _note("Projects/Beta.md", "# Beta"),
    ]

    result = await _materializer(conn).materialize_notes(notes)

    assert result.embeds == 1
    assert _relations(conn, OBSIDIAN_LINK_RELATION_TYPE) == []
    embed = _relations(conn, OBSIDIAN_EMBED_RELATION_TYPE)[0]
    assert embed["metadata"]["link_kind"] == "embed"
    assert embed["metadata"]["resolution_state"] == "resolved"


@pytest.mark.asyncio
async def test_unresolved_link_creates_placeholder_entity() -> None:
    conn = FakeGraphConn()
    notes = [_note("Projects/Alpha.md", "# Alpha\nMissing [[Ghost Note]].")]

    result = await _materializer(conn).materialize_notes(notes)

    assert result.unresolved_links == 1
    placeholders = [
        entity
        for entity in conn.entities.values()
        if entity["entity_type"] == OBSIDIAN_UNRESOLVED_ENTITY_TYPE
    ]
    assert len(placeholders) == 1
    assert placeholders[0]["canonical_name"] == "obsidian:vault-1:unresolved:ghost note"
    assert placeholders[0]["metadata"]["obsidian"]["resolution_state"] == "unresolved"
    relation = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]
    assert relation["metadata"]["target_note_path"] is None
    assert relation["metadata"]["resolution_state"] == "unresolved"


@pytest.mark.asyncio
async def test_ambiguous_link_creates_visible_placeholder() -> None:
    conn = FakeGraphConn()
    notes = [
        _note("Projects/Source.md", "# Source\nAmbiguous [[Index]]."),
        _note("AreaA/Index.md", "# Index"),
        _note("AreaB/Index.md", "# Index"),
    ]

    result = await _materializer(conn).materialize_notes(notes)

    relation = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]
    placeholder = conn.entities[relation["object_entity_id"]]
    assert result.ambiguous_links == 1
    assert result.unresolved_links == 1
    assert placeholder["entity_type"] == OBSIDIAN_UNRESOLVED_ENTITY_TYPE
    assert placeholder["metadata"]["obsidian"]["resolution_state"] == "ambiguous"
    assert relation["metadata"]["candidate_paths"] == [
        "AreaA/Index.md",
        "AreaB/Index.md",
    ]


@pytest.mark.asyncio
async def test_backlinks_are_derived_from_incoming_link_relations() -> None:
    conn = FakeGraphConn()
    notes = [
        _note("Projects/Alpha.md", "# Alpha\nSee [[Beta]]."),
        _note("Projects/Gamma.md", "# Gamma\nSee [[Projects/Beta]]."),
        _note("Projects/Beta.md", "# Beta"),
    ]
    materializer = _materializer(conn)
    _ = await materializer.materialize_notes(notes)

    backlinks = await materializer.get_backlinks(
        tenant_id="tenant-a",
        vault_id="vault-1",
        note_path="Projects/Beta.md",
    )

    assert [backlink["source_note_path"] for backlink in backlinks] == [
        "Projects/Alpha.md",
        "Projects/Gamma.md",
    ]
    assert {relation["relation_type"] for relation in conn.relations.values()} == {
        OBSIDIAN_LINK_RELATION_TYPE
    }


@pytest.mark.asyncio
async def test_repeated_materialization_does_not_duplicate_entities_or_relations() -> None:
    conn = FakeGraphConn()
    notes = [
        _note("Projects/Alpha.md", "# Alpha\nSee [[Beta]]."),
        _note("Projects/Beta.md", "# Beta"),
    ]
    materializer = _materializer(conn)

    first = await materializer.materialize_notes(notes)
    second = await materializer.materialize_notes(notes)

    assert first.to_json_dict() == second.to_json_dict()
    assert len(conn.entities) == 2
    assert len(conn.relations) == 1


@pytest.mark.asyncio
async def test_tenant_isolation_allows_same_vault_paths_per_tenant() -> None:
    conn = FakeGraphConn()
    materializer = _materializer(conn)
    tenant_a_notes = [
        _note("Projects/Alpha.md", "# Alpha\nSee [[Beta]].", tenant_id="tenant-a"),
        _note("Projects/Beta.md", "# Beta", tenant_id="tenant-a"),
    ]
    tenant_b_notes = [
        _note("Projects/Alpha.md", "# Alpha\nSee [[Beta]].", tenant_id="tenant-b"),
        _note("Projects/Beta.md", "# Beta", tenant_id="tenant-b"),
    ]

    _ = await materializer.materialize_notes(tenant_a_notes)
    _ = await materializer.materialize_notes(tenant_b_notes)

    assert len(conn.entities) == 4
    assert len(conn.relations) == 2
    assert {entity["tenant_id"] for entity in conn.entities.values()} == {
        "tenant-a",
        "tenant-b",
    }
    tenant_b_backlinks = await materializer.get_backlinks(
        tenant_id="tenant-b",
        vault_id="vault-1",
        note_path="Projects/Beta.md",
    )
    assert [backlink["source_note_path"] for backlink in tenant_b_backlinks] == [
        "Projects/Alpha.md"
    ]


@pytest.mark.asyncio
async def test_obsidian_relation_ids_and_evidence_are_stable_on_replay() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    link = cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]
    origin = cast(dict[str, Any], link["origin"])
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )

    await _materializer(conn).materialize_notes([alpha, beta])
    first_relation_ids = [
        relation["id"] for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
    ]
    first_evidence_ids = sorted(conn.evidence_links)

    await _materializer(conn).materialize_notes([alpha, beta])

    assert [
        relation["id"] for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
    ] == first_relation_ids
    assert sorted(conn.evidence_links) == first_evidence_ids
    evidence = next(iter(conn.evidence_links.values()))
    assert evidence["owner_type"] == "relation"
    assert evidence["owner_public_id"] == str(first_relation_ids[0])
    assert evidence["occurrence_id"] is not None


@pytest.mark.asyncio
async def test_replayed_relation_removes_superseded_generated_evidence_only() -> None:
    conn = FakeGraphConn()
    beta = _note("Projects/Beta.md", "# Beta")
    first = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    first_origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], first.metadata["wikilinks"])[0]["origin"],
    )
    first_occurrence = conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=first.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, first_origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, first.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([first, beta])
    relation_id = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["id"]
    first_evidence_id = next(iter(conn.evidence_links))
    conn.evidence_links["external-proof"] = {
        "tenant_id": "tenant-a",
        "owner_id": str(relation_id),
        "metadata": {"obsidian": {"evidence_schema_version": "external"}},
    }

    second = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    second.metadata["source_hash"] = "second-generation"
    second_origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], second.metadata["wikilinks"])[0]["origin"],
    )
    second_occurrence = conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=second.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, second_origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, second.metadata["source_hash"]),
    )

    await _materializer(conn).materialize_notes([second, beta])

    evidence_ids = set(conn.evidence_links)
    assert first_evidence_id not in evidence_ids
    assert "external-proof" in evidence_ids
    generated = [
        evidence
        for evidence in conn.evidence_links.values()
        if evidence["metadata"].get("obsidian", {}).get("evidence_schema_version")
        == "obsidian-relation-evidence-link/v1"
    ]
    assert len(generated) == 1
    assert generated[0]["owner_id"] == str(relation_id)
    assert generated[0]["occurrence_id"] == second_occurrence["occurrence_id"]
    assert generated[0]["occurrence_id"] != first_occurrence["occurrence_id"]


@pytest.mark.asyncio
async def test_changed_link_offset_creates_new_relation_and_stales_absent_one() -> None:
    conn = FakeGraphConn()
    beta = _note("Projects/Beta.md", "# Beta")
    first = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    first_origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], first.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=first.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, first_origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, first.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([first, beta])
    first_relation_id = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["id"]

    changed = _note(
        "Projects/Alpha.md",
        "# Alpha\n\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    changed_origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], changed.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=changed.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, changed_origin["char_end"]),
        chunk_text="# Alpha\n\nLinks to [[Beta]].",
        source_hash=cast(str, changed.metadata["source_hash"]),
    )

    await _materializer(conn).materialize_notes([changed, beta])

    active = [
        relation
        for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
        if relation["metadata"]["obsidian"].get("stale") is not True
    ]
    stale = [
        relation
        for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
        if relation["metadata"]["obsidian"].get("stale") is True
    ]
    assert len(active) == 1
    assert active[0]["id"] != first_relation_id
    assert [relation["id"] for relation in stale] == [first_relation_id]
    assert all(
        evidence["owner_id"] != str(first_relation_id) for evidence in conn.evidence_links.values()
    )


@pytest.mark.asyncio
async def test_legacy_no_origin_relation_reuses_existing_matching_dedupe_id() -> None:
    conn = FakeGraphConn()
    legacy_id = uuid4()
    source_id = uuid4()
    target_id = uuid4()
    legacy_metadata: dict[str, Any] = {
        "obsidian": {
            "schema_version": "obsidian-graph/v1",
            "vault_id": "vault-1",
            "stale": True,
        },
        "source_note_path": "Projects/Alpha.md",
        "target": "Beta",
        "target_note_path": "Projects/Beta.md",
        "resolution_state": "resolved",
        "candidate_paths": [],
        "link_kind": "wikilink",
        "alias": "legacy",
        "heading": None,
        "block_id": None,
        "source": "body",
    }
    legacy_metadata["dedupe_key"] = hashlib.sha256(
        json.dumps(
            {
                "vault_id": "vault-1",
                "source_note_path": "Projects/Alpha.md",
                "target": "Beta",
                "target_note_path": "Projects/Beta.md",
                "state": "resolved",
                "kind": "wikilink",
                "alias": "legacy",
                "heading": None,
                "block_id": None,
                "source": "body",
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    conn.relations[legacy_id] = {
        "id": legacy_id,
        "tenant_id": "tenant-a",
        "document_id": uuid4(),
        "relation_type": OBSIDIAN_LINK_RELATION_TYPE,
        "subject_entity_id": source_id,
        "object_entity_id": target_id,
        "confidence": 1.0,
        "metadata": legacy_metadata,
    }
    source_document_id = uuid4()
    notes = [
        ObsidianGraphNote(
            tenant_id="tenant-a",
            vault_id="vault-1",
            vault_name="Research Vault",
            note_path="Projects/Alpha.md",
            document_id=source_document_id,
            metadata={
                "note_title": "Alpha",
                "wikilinks": [
                    {
                        "target": "Beta",
                        "alias": "legacy",
                        "heading": None,
                        "block_id": None,
                        "embed": False,
                        "source": "body",
                    }
                ],
                "embeds": [],
                "aliases": [],
            },
        ),
        _note("Projects/Beta.md", "# Beta"),
    ]

    await _materializer(conn).materialize_notes(notes)

    active = [
        relation
        for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
        if relation["metadata"]["obsidian"].get("stale") is not True
    ]
    assert len(active) == 1
    assert active[0]["id"] == legacy_id
    assert active[0]["metadata"]["identity_version"] == "obsidian-relation-legacy-v1"
    assert active[0]["metadata"]["obsidian"]["stale"] is False


@pytest.mark.asyncio
async def test_deleted_snapshot_note_paths_stale_old_relations() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([alpha, beta])
    relation_id = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["id"]

    await _materializer(conn).materialize_notes([beta], stale_note_paths={"Projects/Alpha.md"})

    assert conn.relations[relation_id]["metadata"]["obsidian"]["stale"] is True
    assert conn.evidence_links == {}


@pytest.mark.asyncio
async def test_deleted_snapshot_note_paths_can_stale_relations_without_active_notes() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([alpha, beta])
    relation_id = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["id"]

    await _materializer(conn).materialize_notes(
        [],
        stale_note_paths={"Projects/Alpha.md"},
        tenant_id="tenant-a",
        vault_id="vault-1",
    )

    assert conn.relations[relation_id]["metadata"]["obsidian"]["stale"] is True
    assert conn.evidence_links == {}


@pytest.mark.asyncio
async def test_partial_materialization_does_not_stale_other_source_note_relations() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([alpha, beta])
    relation_id = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["id"]
    evidence_ids = set(conn.evidence_links)

    await _materializer(conn).materialize_notes([beta])

    assert conn.relations[relation_id]["metadata"]["obsidian"]["stale"] is False
    assert set(conn.evidence_links) == evidence_ids


@pytest.mark.asyncio
async def test_absent_relation_stale_cleanup_only_removes_generated_evidence() -> None:
    conn = FakeGraphConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([alpha, beta])
    relation_id = _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)[0]["id"]
    conn.evidence_links["external-proof"] = {
        "tenant_id": "tenant-a",
        "owner_id": str(relation_id),
        "metadata": {"obsidian": {"evidence_schema_version": "external"}},
    }

    alpha_without_links = _note(
        "Projects/Alpha.md",
        "# Alpha\nNo links now.",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )

    await _materializer(conn).materialize_notes([alpha_without_links, beta])

    assert conn.relations[relation_id]["metadata"]["obsidian"]["stale"] is True
    assert list(conn.evidence_links) == ["external-proof"]


@pytest.mark.asyncio
async def test_relation_and_evidence_updates_are_tenant_scoped() -> None:
    conn = FakeGraphConn()
    alpha_a = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        tenant_id="tenant-a",
        vault_id="vault-1",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta_a = _note("Projects/Beta.md", "# Beta", tenant_id="tenant-a", vault_id="vault-1")
    origin_a = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha_a.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha_a.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin_a["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha_a.metadata["source_hash"]),
    )
    await _materializer(conn).materialize_notes([alpha_a, beta_a])

    alpha_b = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        tenant_id="tenant-b",
        vault_id="vault-1",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta_b = _note("Projects/Beta.md", "# Beta", tenant_id="tenant-b", vault_id="vault-1")
    origin_b = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha_b.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-b",
        document_id=alpha_b.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin_b["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha_b.metadata["source_hash"]),
    )

    await _materializer(conn).materialize_notes([alpha_b, beta_b])

    active_by_tenant = {
        tenant: [
            relation
            for relation in _relations(conn, OBSIDIAN_LINK_RELATION_TYPE)
            if relation["tenant_id"] == tenant
            and relation["metadata"]["obsidian"].get("stale") is not True
        ]
        for tenant in ["tenant-a", "tenant-b"]
    }
    assert len(active_by_tenant["tenant-a"]) == 1
    assert len(active_by_tenant["tenant-b"]) == 1
    assert active_by_tenant["tenant-a"][0]["id"] != active_by_tenant["tenant-b"][0]["id"]
    assert {evidence["tenant_id"] for evidence in conn.evidence_links.values()} == {
        "tenant-a",
        "tenant-b",
    }


class FailingEvidenceConn(FakeGraphConn):
    async def execute(self, sql: str, *args: Any) -> str:
        if "INSERT INTO rag_evidence_links" in sql:
            raise RuntimeError("evidence write failed")
        return await super().execute(sql, *args)


@pytest.mark.asyncio
async def test_relation_and_evidence_persist_atomically_on_failure() -> None:
    conn = FailingEvidenceConn()
    alpha = _note(
        "Projects/Alpha.md",
        "# Alpha\nLinks to [[Beta]].",
        known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
    )
    beta = _note("Projects/Beta.md", "# Beta")
    origin = cast(
        dict[str, Any],
        cast(list[dict[str, Any]], alpha.metadata["wikilinks"])[0]["origin"],
    )
    conn.add_occurrence(
        tenant_id="tenant-a",
        document_id=alpha.document_id,
        start_char_offset=0,
        end_char_offset=cast(int, origin["char_end"]),
        chunk_text="# Alpha\nLinks to [[Beta]].",
        source_hash=cast(str, alpha.metadata["source_hash"]),
    )

    with pytest.raises(RuntimeError, match="evidence write failed"):
        await _materializer(conn).materialize_notes([alpha, beta])

    assert conn.relations == {}
    assert conn.evidence_links == {}
