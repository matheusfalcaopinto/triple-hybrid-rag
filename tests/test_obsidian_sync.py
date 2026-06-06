# pyright: reportMissingTypeStubs=false, reportAttributeAccessIssue=false, reportExplicitAny=false, reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false, reportUnusedCallResult=false, reportIndexIssue=false
from __future__ import annotations

import hashlib
import json
from contextlib import asynccontextmanager
from typing import Any, cast, override
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.ingestion import (
    ObsidianParseRequest,
    ObsidianSnapshotFile,
    ObsidianSyncNote,
    ObsidianSyncRequest,
    ObsidianSyncService,
    ObsidianVaultSnapshotManifest,
    parse_obsidian_note,
)
from triple_hybrid_rag.types import ChildChunk, ParentChunk


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeObsidianConn:
    def __init__(self) -> None:
        self.documents: dict[UUID, dict[str, Any]] = {}
        self.parent_chunks: dict[UUID, dict[str, Any]] = {}
        self.child_chunks: dict[UUID, dict[str, Any]] = {}

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        if "FROM rag_documents" in sql and len(args) == 4:
            tenant_id, vault_id, note_path = args[:3]
            for document in self.documents.values():
                obsidian = document["metadata"]["obsidian"]
                if (
                    document["tenant_id"] == tenant_id
                    and obsidian["vault_id"] == vault_id
                    and obsidian["note_path"] == note_path
                    and obsidian["sync_schema_version"] == "obsidian-sync/v1"
                ):
                    return {"id": document["id"], "metadata": document["metadata"]}
            return None
        raise AssertionError(f"Unexpected fetchrow SQL: {sql}")

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "FROM rag_documents" in sql and len(args) == 3:
            tenant_id, vault_id, schema_version = args
            rows = []
            for document in self.documents.values():
                obsidian = document["metadata"]["obsidian"]
                if (
                    document["tenant_id"] == tenant_id
                    and obsidian["vault_id"] == vault_id
                    and obsidian.get("sync_schema_version") == schema_version
                ):
                    rows.append({"id": document["id"], "metadata": document["metadata"]})
            return rows
        raise AssertionError(f"Unexpected fetch SQL: {sql}")

    async def execute(self, sql: str, *args: Any) -> str:
        if "INSERT INTO rag_documents" in sql:
            document_id = cast(UUID, args[0])
            self.documents[document_id] = {
                "id": document_id,
                "tenant_id": args[1],
                "hash_sha256": args[2],
                "file_name": args[3],
                "file_path": args[4],
                "collection": args[5],
                "title": args[6],
                "tags": list(args[7]),
                "ingestion_status": "completed",
                "metadata": json.loads(args[8]),
            }
            return "INSERT 0 1"
        if "UPDATE rag_documents" in sql and "hash_sha256" in sql:
            document = self.documents[cast(UUID, args[0])]
            document.update(
                {
                    "hash_sha256": args[1],
                    "file_name": args[2],
                    "file_path": args[3],
                    "collection": args[4],
                    "title": args[5],
                    "tags": list(args[6]),
                    "ingestion_status": "completed",
                    "metadata": json.loads(args[7]),
                }
            )
            return "UPDATE 1"
        if "UPDATE rag_documents" in sql and "jsonb_set" in sql:
            self.documents[cast(UUID, args[0])]["metadata"]["obsidian"]["stale"] = False
            return "UPDATE 1"
        if "UPDATE rag_parent_chunks" in sql and "false" in sql:
            document_id = cast(UUID, args[0])
            for parent in self.parent_chunks.values():
                if parent["document_id"] == document_id:
                    parent["metadata"]["obsidian"]["stale"] = False
            return "UPDATE 1"
        if "UPDATE rag_child_chunks" in sql and "false" in sql:
            document_id = cast(UUID, args[0])
            for child in self.child_chunks.values():
                if child["document_id"] == document_id:
                    child["metadata"]["obsidian"]["stale"] = False
            return "UPDATE 1"
        if "UPDATE rag_documents" in sql and "metadata = $2::jsonb" in sql:
            document = self.documents[cast(UUID, args[0])]
            document["metadata"] = json.loads(args[1])
            document["ingestion_status"] = "completed"
            return "UPDATE 1"
        if "INSERT INTO rag_parent_chunks" in sql:
            parent_id = cast(UUID, args[0])
            self.parent_chunks[parent_id] = {
                "id": parent_id,
                "document_id": args[1],
                "tenant_id": args[2],
                "index_in_document": args[3],
                "text": args[4],
                "metadata": json.loads(args[10]),
            }
            return "INSERT 0 1"
        if "INSERT INTO rag_child_chunks" in sql:
            tenant_id = args[3]
            content_hash = args[11]
            existing_id = next(
                (
                    child_id
                    for child_id, child in self.child_chunks.items()
                    if child["tenant_id"] == tenant_id and child["content_hash"] == content_hash
                ),
                None,
            )
            child_id = existing_id or cast(UUID, args[0])
            if existing_id is None:
                self.child_chunks[child_id] = {
                    "id": child_id,
                    "parent_id": args[1],
                    "document_id": args[2],
                    "tenant_id": tenant_id,
                    "index_in_parent": args[4],
                    "text": args[5],
                    "content_hash": content_hash,
                    "metadata": json.loads(args[12]),
                }
            return "INSERT 0 1"
        if "UPDATE rag_parent_chunks" in sql and "jsonb_set" in sql:
            document_id, tenant_id = args
            for parent in self.parent_chunks.values():
                if parent["document_id"] == document_id and parent["tenant_id"] == tenant_id:
                    parent["metadata"]["obsidian"]["stale"] = True
            return "UPDATE 1"
        if "UPDATE rag_child_chunks" in sql and "jsonb_set" in sql:
            document_id, tenant_id = args
            for child in self.child_chunks.values():
                if child["document_id"] == document_id and child["tenant_id"] == tenant_id:
                    child["metadata"]["obsidian"]["stale"] = True
            return "UPDATE 1"
        raise AssertionError(f"Unexpected execute SQL: {sql}")


class FakePool:
    def __init__(self, conn: FakeObsidianConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


class SingleChunker:
    def split_document(
        self,
        text: str,
        document_id: UUID,
        tenant_id: str = "",
        pages: list[object] | None = None,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parent = ParentChunk(
            id=uuid4(),
            document_id=document_id,
            tenant_id=tenant_id,
            index_in_document=0,
            text=text,
            token_count=len(text.split()),
        )
        child = ChildChunk(
            id=uuid4(),
            parent_id=parent.id,
            document_id=document_id,
            tenant_id=tenant_id,
            index_in_parent=0,
            text=text,
            token_count=len(text.split()),
            start_char_offset=0,
            end_char_offset=len(text),
            content_hash=f"child-{hashlib.sha256(text.encode('utf-8')).hexdigest()}",
        )
        return [parent], [child]


class SemanticSingleChunker(SingleChunker):
    @override
    def split_document(
        self,
        text: str,
        document_id: UUID,
        tenant_id: str = "",
        pages: list[object] | None = None,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parents, children = super().split_document(text, document_id, tenant_id, pages)
        for chunk in [*parents, *children]:
            chunk.metadata = {
                "chunking_strategy": "boundary_planner",
                "chunking_strategy_version": "boundary_planner_v1",
            }
        return parents, children


def _manifest(paths: list[str], *, vault_id: str = "vault-1") -> ObsidianVaultSnapshotManifest:
    files = [ObsidianSnapshotFile(path=path, size_bytes=10, sha256=f"sha-{path}") for path in paths]
    return ObsidianVaultSnapshotManifest(
        schema_version="obsidian-vault-snapshot/v1",
        vault_id=vault_id,
        vault_name="Research Vault",
        source_kind="uploaded_folder_snapshot",
        snapshot_id="snapshot-1",
        files=files,
        total_files=len(files),
        total_size_bytes=10 * len(files),
    )


def _note(path: str, text: str, *, vault_id: str = "vault-1") -> ObsidianSyncNote:
    parsed = parse_obsidian_note(
        ObsidianParseRequest(
            text=text,
            vault_id=vault_id,
            vault_name="Research Vault",
            note_path=path,
            known_note_paths=["Projects/Alpha.md", "Projects/Beta.md"],
            import_run_id="run-30",
        )
    )
    return ObsidianSyncNote(path=path, parsed=parsed)


def _request(
    notes: list[ObsidianSyncNote],
    *,
    tenant_id: str = "tenant-a",
    vault_id: str | None = "vault-1",
    manifest: ObsidianVaultSnapshotManifest | None = None,
) -> ObsidianSyncRequest:
    paths = [note.path for note in notes]
    return ObsidianSyncRequest(
        tenant_id=tenant_id,
        vault_name="Research Vault",
        vault_id=vault_id,
        manifest=manifest or _manifest(paths, vault_id=vault_id or ""),
        notes=notes,
        source_fingerprint="upload-fingerprint-1",
        import_run_id="run-30",
    )


def _service(conn: FakeObsidianConn) -> ObsidianSyncService:
    return ObsidianSyncService(pool=FakePool(conn), chunker=cast(Any, SingleChunker()))


@pytest.mark.asyncio
async def test_first_sync_stores_documents_chunks_and_metadata() -> None:
    conn = FakeObsidianConn()
    result = await _service(conn).sync(
        _request(
            [
                _note(
                    "Projects/Alpha.md",
                    "---\ntags: [project, alpha]\n---\n# Alpha\nLinks [[Beta]]. ![[diagram.png]]",
                ),
                _note("Projects/Beta.md", "# Beta\nBack to [[Alpha]]."),
            ]
        )
    )

    assert result.to_json_dict()["vault_id"] == "vault-1"
    assert result.notes == 2
    assert result.chunks == 4
    assert result.tags == 2
    assert result.links == 2
    assert result.backlinks == 2
    assert result.embeds == 1
    assert result.unresolved_links == 0
    assert result.errors == []
    assert len(conn.documents) == 2
    assert len(conn.parent_chunks) == 2
    assert len(conn.child_chunks) == 2
    alpha = next(doc for doc in conn.documents.values() if doc["file_name"] == "Alpha.md")
    assert alpha["metadata"]["obsidian"]["identity"] == "tenant-a:vault-1:Projects/Alpha.md"
    assert alpha["tags"] == ["alpha", "project"]


@pytest.mark.asyncio
async def test_sync_same_vault_twice_does_not_duplicate_documents_chunks_or_edges() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    request = _request([_note("Projects/Alpha.md", "# Alpha\nStable [[Beta]].")])

    first = await service.sync(request)
    second = await service.sync(request)

    assert first.notes == 1
    assert second.notes == 0
    assert second.skipped_notes == 1
    assert len(conn.documents) == 1
    assert len(conn.parent_chunks) == 1
    assert len(conn.child_chunks) == 1


@pytest.mark.asyncio
async def test_changed_note_preserves_prior_chunks_and_adds_generation_metadata() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    original = _request([_note("Projects/Alpha.md", "# Alpha\nOriginal")])
    changed = _request([_note("Projects/Alpha.md", "# Alpha\nChanged body")])

    await service.sync(original)
    document_id = next(iter(conn.documents))
    child_id = next(iter(conn.child_chunks))
    original_child = conn.child_chunks[child_id]
    original_generation = original_child["metadata"]["obsidian"]["chunk_generation_id"]
    result = await service.sync(changed)

    assert result.notes == 1
    assert result.skipped_notes == 0
    assert list(conn.documents) == [document_id]
    assert child_id in conn.child_chunks
    assert conn.child_chunks[child_id] == original_child
    assert len(conn.parent_chunks) == 2
    assert len(conn.child_chunks) == 2
    assert (
        conn.documents[document_id]["metadata"]["obsidian"]["source_hash"]
        != original.notes[0].parsed.metadata["obsidian"]["source_hash"]
    )
    changed_child = next(
        child for child in conn.child_chunks.values() if child["id"] != child_id
    )
    changed_generation = changed_child["metadata"]["obsidian"]["chunk_generation_id"]
    assert changed_child["text"].endswith("Changed body")
    assert changed_generation != original_generation
    assert changed_generation == changed.notes[0].parsed.metadata["obsidian"]["source_hash"]


@pytest.mark.asyncio
async def test_missing_note_marked_stale_not_deleted() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    await service.sync(
        _request(
            [
                _note("Projects/Alpha.md", "# Alpha"),
                _note("Projects/Beta.md", "# Beta"),
            ]
        )
    )

    result = await service.sync(
        _request(
            [_note("Projects/Alpha.md", "# Alpha")],
            manifest=_manifest(["Projects/Alpha.md"], vault_id="vault-1"),
        )
    )

    assert result.stale_notes == 1
    assert len(conn.documents) == 2
    beta = next(doc for doc in conn.documents.values() if doc["file_name"] == "Beta.md")
    assert beta["metadata"]["obsidian"]["stale"] is True
    beta_chunks = [
        child for child in conn.child_chunks.values() if child["document_id"] == beta["id"]
    ]
    assert beta_chunks[0]["metadata"]["obsidian"]["stale"] is True


@pytest.mark.asyncio
async def test_stale_note_resync_clears_document_and_chunk_stale_flags() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    alpha = _note("Projects/Alpha.md", "# Alpha")
    beta = _note("Projects/Beta.md", "# Beta")

    await service.sync(_request([alpha, beta]))
    await service.sync(
        _request([alpha], manifest=_manifest(["Projects/Alpha.md"], vault_id="vault-1"))
    )
    result = await service.sync(
        _request([alpha, beta], manifest=_manifest(["Projects/Alpha.md", "Projects/Beta.md"]))
    )

    beta_doc = next(doc for doc in conn.documents.values() if doc["file_name"] == "Beta.md")
    beta_child = next(
        child for child in conn.child_chunks.values() if child["document_id"] == beta_doc["id"]
    )
    assert result.skipped_notes == 2
    assert result.stale_notes == 0
    assert beta_doc["metadata"]["obsidian"]["stale"] is False
    assert beta_child["metadata"]["obsidian"]["stale"] is False


@pytest.mark.asyncio
async def test_tenant_isolation_allows_same_vault_path_per_tenant() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)

    await service.sync(_request([_note("Projects/Alpha.md", "# Alpha")], tenant_id="tenant-a"))
    await service.sync(_request([_note("Projects/Alpha.md", "# Alpha")], tenant_id="tenant-b"))

    assert len(conn.documents) == 2
    identities = {doc["metadata"]["obsidian"]["identity"] for doc in conn.documents.values()}
    assert identities == {
        "tenant-a:vault-1:Projects/Alpha.md",
        "tenant-b:vault-1:Projects/Alpha.md",
    }


@pytest.mark.asyncio
async def test_generated_vault_id_is_included_in_result_and_metadata() -> None:
    conn = FakeObsidianConn()
    manifest = _manifest(["Alpha.md"], vault_id="")

    result = await _service(conn).sync(
        _request([_note("Alpha.md", "# Alpha", vault_id="")], vault_id=None, manifest=manifest)
    )

    assert result.vault_id.startswith("obsidian-research-vault-")
    document = next(iter(conn.documents.values()))
    assert document["metadata"]["obsidian"]["vault_id"] == result.vault_id


@pytest.mark.asyncio
async def test_chunk_metadata_propagates_obsidian_identity_tags_and_hashes() -> None:
    conn = FakeObsidianConn()

    await _service(conn).sync(
        _request([_note("Projects/Alpha.md", "---\ntags: [alpha]\n---\n# Alpha")])
    )

    child = next(iter(conn.child_chunks.values()))
    obsidian = child["metadata"]["obsidian"]
    assert obsidian["vault_id"] == "vault-1"
    assert obsidian["note_path"] == "Projects/Alpha.md"
    assert obsidian["tags"] == ["alpha"]
    assert obsidian["chunk_content_hash"]
    assert obsidian["stale"] is False


@pytest.mark.asyncio
async def test_obsidian_sync_preserves_semantic_chunker_metadata() -> None:
    conn = FakeObsidianConn()
    service = ObsidianSyncService(pool=FakePool(conn), chunker=cast(Any, SemanticSingleChunker()))

    await service.sync(_request([_note("Projects/Alpha.md", "# Alpha")]))

    parent = next(iter(conn.parent_chunks.values()))
    child = next(iter(conn.child_chunks.values()))
    assert parent["metadata"]["chunking_strategy_version"] == "boundary_planner_v1"
    assert child["metadata"]["chunking_strategy"] == "boundary_planner"
    assert child["metadata"]["obsidian"]["note_path"] == "Projects/Alpha.md"
