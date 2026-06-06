# pyright: reportMissingTypeStubs=false, reportMissingImports=false, reportExplicitAny=false, reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false
from __future__ import annotations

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
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeGraphConn:
    def __init__(self) -> None:
        self.entities: dict[UUID, dict[str, Any]] = {}
        self.relations: dict[UUID, dict[str, Any]] = {}

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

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
        if "COUNT(*) AS backlink_count" in sql:
            tenant_id, relation_type, vault_id = args
            return {
                "backlink_count": sum(
                    1
                    for relation in self.relations.values()
                    if relation["tenant_id"] == tenant_id
                    and relation["relation_type"] == relation_type
                    and relation["metadata"]["obsidian"]["vault_id"] == vault_id
                    and relation["metadata"]["resolution_state"] == "resolved"
                )
            }
        raise AssertionError(f"Unexpected fetchrow SQL: {sql}")

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "JOIN rag_entities source" in sql and "JOIN rag_entities target" in sql:
            tenant_id, relation_type, target_canonical_name, vault_id = args
            rows: list[dict[str, Any]] = []
            for relation in self.relations.values():
                if relation["tenant_id"] != tenant_id or relation["relation_type"] != relation_type:
                    continue
                if relation["metadata"]["obsidian"]["vault_id"] != vault_id:
                    continue
                target = self.entities[relation["object_entity_id"]]
                if target["canonical_name"] != target_canonical_name:
                    continue
                source = self.entities[relation["subject_entity_id"]]
                rows.append(
                    {
                        "source_name": source["name"],
                        "source_metadata": source["metadata"],
                        "relation_metadata": relation["metadata"],
                    }
                )
            return sorted(rows, key=lambda row: row["source_name"])
        raise AssertionError(f"Unexpected fetch SQL: {sql}")

    async def execute(self, sql: str, *args: Any) -> str:
        if "DELETE FROM rag_relations" in sql:
            tenant_id, relation_types, vault_id = args
            self.relations = {
                relation_id: relation
                for relation_id, relation in self.relations.items()
                if not (
                    relation["tenant_id"] == tenant_id
                    and relation["relation_type"] in relation_types
                    and relation["metadata"]["obsidian"]["vault_id"] == vault_id
                )
            }
            return "DELETE 1"
        if "INSERT INTO rag_relations" in sql:
            relation_id = uuid4()
            self.relations[relation_id] = {
                "id": relation_id,
                "tenant_id": args[0],
                "document_id": args[1],
                "relation_type": args[2],
                "subject_entity_id": args[3],
                "object_entity_id": args[4],
                "confidence": 1.0,
                "metadata": json.loads(args[5]),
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
    assert relation["metadata"]["candidate_paths"] == ["AreaA/Index.md", "AreaB/Index.md"]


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
    assert {entity["tenant_id"] for entity in conn.entities.values()} == {"tenant-a", "tenant-b"}
    tenant_b_backlinks = await materializer.get_backlinks(
        tenant_id="tenant-b",
        vault_id="vault-1",
        note_path="Projects/Beta.md",
    )
    assert [backlink["source_note_path"] for backlink in tenant_b_backlinks] == [
        "Projects/Alpha.md"
    ]
