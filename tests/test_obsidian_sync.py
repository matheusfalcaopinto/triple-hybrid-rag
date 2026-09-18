# pyright: reportMissingTypeStubs=false, reportAttributeAccessIssue=false, reportExplicitAny=false, reportAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false, reportUnusedCallResult=false, reportIndexIssue=false
from __future__ import annotations

import copy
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
from triple_hybrid_rag.ingestion.obsidian_sync import _document_has_chunks, _insert_chunks
from triple_hybrid_rag.tenant import TenantScopedPool, TenantScopeError
from triple_hybrid_rag.types import ChildChunk, ParentChunk


class FakeTransaction:
    def __init__(self, conn: FakeObsidianConn) -> None:
        self.conn = conn
        self._snapshot: dict[str, Any] | None = None

    async def start(self) -> None:
        self._snapshot = self.conn.snapshot()

    async def commit(self) -> None:
        self._snapshot = None

    async def rollback(self) -> None:
        if self._snapshot is not None:
            self.conn.restore(self._snapshot)
        self._snapshot = None

    async def __aenter__(self) -> FakeTransaction:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None:
            await self.commit()
            return
        await self.rollback()


class FakeObsidianConn:
    def __init__(self) -> None:
        self.documents: dict[UUID, dict[str, Any]] = {}
        self.document_sources: dict[tuple[str, UUID, str], dict[str, Any]] = {}
        self.document_collections: set[tuple[str, UUID, str]] = set()
        self.parent_chunks: dict[UUID, dict[str, Any]] = {}
        self.child_chunks: dict[UUID, dict[str, Any]] = {}
        self.chunk_occurrences: dict[tuple[str, str], dict[str, Any]] = {}
        self.tenant_contexts: list[str] = []

    def snapshot(self) -> dict[str, Any]:
        return {
            "documents": copy.deepcopy(self.documents),
            "document_sources": copy.deepcopy(self.document_sources),
            "document_collections": copy.deepcopy(self.document_collections),
            "parent_chunks": copy.deepcopy(self.parent_chunks),
            "child_chunks": copy.deepcopy(self.child_chunks),
            "chunk_occurrences": copy.deepcopy(self.chunk_occurrences),
            "tenant_contexts": copy.deepcopy(self.tenant_contexts),
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        self.documents = snapshot["documents"]
        self.document_sources = snapshot["document_sources"]
        self.document_collections = snapshot["document_collections"]
        self.parent_chunks = snapshot["parent_chunks"]
        self.child_chunks = snapshot["child_chunks"]
        self.chunk_occurrences = snapshot["chunk_occurrences"]
        self.tenant_contexts = snapshot["tenant_contexts"]

    def transaction(self) -> FakeTransaction:
        return FakeTransaction(self)

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        if "FROM rag_child_chunks" in sql and "content_hash = $2" in sql:
            tenant_id, content_hash = args
            for child_id, child in self.child_chunks.items():
                if child["tenant_id"] == tenant_id and child["content_hash"] == content_hash:
                    return {"id": child_id}
            return None
        if "FROM rag_documents d" in sql and "JOIN rag_document_sources" in sql:
            tenant_id, source_id, vault_id, note_path, source_hash, schema_version = args
            for source in self.document_sources.values():
                obsidian = source["metadata"].get("obsidian", {})
                if (
                    source["tenant_id"] == tenant_id
                    and source["source_id"] == source_id
                    and obsidian.get("vault_id") == vault_id
                    and obsidian.get("note_path") == note_path
                    and obsidian.get("source_hash") == source_hash
                    and obsidian.get("sync_schema_version") == schema_version
                ):
                    document = self.documents[cast(UUID, source["document_id"])]
                    return {
                        "id": document["id"],
                        "metadata": document["metadata"],
                        "hash_sha256": document["hash_sha256"],
                    }
            return None
        if "FROM rag_documents" in sql and "hash_sha256 = $2" in sql:
            tenant_id, source_hash = args
            for document in self.documents.values():
                if document["tenant_id"] == tenant_id and document["hash_sha256"] == source_hash:
                    return {
                        "id": document["id"],
                        "metadata": document["metadata"],
                        "hash_sha256": document["hash_sha256"],
                    }
            return None
        if "FROM rag_documents" in sql and len(args) == 5:
            tenant_id, vault_id, note_path, source_hash, schema_version = args
            for document in self.documents.values():
                obsidian = document["metadata"].get("obsidian", {})
                if (
                    document["tenant_id"] == tenant_id
                    and obsidian.get("vault_id") == vault_id
                    and obsidian.get("note_path") == note_path
                    and obsidian.get("source_hash") == source_hash
                    and obsidian.get("sync_schema_version") == schema_version
                ):
                    return {
                        "id": document["id"],
                        "metadata": document["metadata"],
                        "hash_sha256": document["hash_sha256"],
                    }
            return None
        if "FROM rag_chunk_occurrences" in sql:
            tenant_id, document_id = args
            for occurrence in self.chunk_occurrences.values():
                if (
                    occurrence["tenant_id"] == tenant_id
                    and occurrence["document_id"] == document_id
                ):
                    return {"?column?": 1}
            return None
        if "FROM rag_child_chunks" in sql:
            tenant_id, document_id = args
            for child in self.child_chunks.values():
                if child["tenant_id"] == tenant_id and child["document_id"] == document_id:
                    return {"?column?": 1}
            return None
        if "FROM rag_document_sources" in sql:
            tenant_id, document_id = args
            for source in self.document_sources.values():
                obsidian = source["metadata"].get("obsidian", {})
                if (
                    source["tenant_id"] == tenant_id
                    and source["document_id"] == document_id
                    and obsidian.get("stale") is not True
                ):
                    return {"?column?": 1}
            return None
        raise AssertionError(f"Unexpected fetchrow SQL: {sql}")

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "UPDATE rag_document_sources" in sql and "RETURNING document_id" in sql:
            (
                tenant_id,
                vault_id,
                note_path,
                schema_version,
                current_document_id,
                metadata_json,
            ) = args
            obsidian_overlay = json.loads(metadata_json)
            updated_rows: list[dict[str, Any]] = []
            for source in self.document_sources.values():
                obsidian = source["metadata"].get("obsidian", {})
                if (
                    source["tenant_id"] == tenant_id
                    and obsidian.get("vault_id") == vault_id
                    and obsidian.get("note_path") == note_path
                    and obsidian.get("sync_schema_version") == schema_version
                    and source["document_id"] != current_document_id
                    and obsidian.get("stale") is not True
                ):
                    source["metadata"] = {
                        **source["metadata"],
                        "obsidian": {**obsidian, **obsidian_overlay},
                    }
                    updated_rows.append({"document_id": source["document_id"]})
            return updated_rows
        if "FROM rag_documents d" in sql and "LEFT JOIN rag_document_sources" in sql:
            tenant_id, vault_id, schema_version = args
            rows: list[dict[str, Any]] = []
            for document in self.documents.values():
                if document["tenant_id"] != tenant_id:
                    continue
                matching_sources = []
                for source in self.document_sources.values():
                    obsidian = source["metadata"].get("obsidian", {})
                    if (
                        source["tenant_id"] == tenant_id
                        and source["document_id"] == document["id"]
                        and obsidian.get("vault_id") == vault_id
                        and obsidian.get("sync_schema_version") == schema_version
                    ):
                        matching_sources.append(source)
                if matching_sources:
                    rows.extend(
                        {
                            "id": document["id"],
                            "metadata": document["metadata"],
                            "source_id": source["source_id"],
                            "source_metadata": source["metadata"],
                        }
                        for source in matching_sources
                    )
                    continue
                obsidian = document["metadata"].get("obsidian", {})
                if (
                    obsidian.get("vault_id") == vault_id
                    and obsidian.get("sync_schema_version") == schema_version
                ):
                    rows.append(
                        {
                            "id": document["id"],
                            "metadata": document["metadata"],
                            "source_id": None,
                            "source_metadata": None,
                        }
                    )
            return rows
        raise AssertionError(f"Unexpected fetch SQL: {sql}")

    async def execute(self, sql: str, *args: Any) -> str:
        if "set_config('app.tenant_id'" in sql:
            self.tenant_contexts.append(str(args[0]))
            return "SELECT 1"
        if "INSERT INTO rag_documents" in sql:
            document_id = cast(UUID, args[0])
            self.documents[document_id] = {
                "id": document_id,
                "tenant_id": args[1],
                "hash_sha256": args[2],
                "source_id": args[3],
                "source_kind": args[4],
                "canonical_source": args[5],
                "identity_contract": args[6],
                "file_name": args[7],
                "file_path": args[8],
                "collection": args[9],
                "title": args[10],
                "tags": list(args[11]),
                "ingestion_status": "completed",
                "metadata": json.loads(args[12]),
            }
            return "INSERT 0 1"
        if "UPDATE rag_documents" in sql and "hash_sha256" in sql:
            document = self.documents[cast(UUID, args[0])]
            document.update(
                {
                    "hash_sha256": args[1],
                    "source_id": args[2],
                    "source_kind": args[3],
                    "canonical_source": args[4],
                    "identity_contract": args[5],
                    "file_name": args[6],
                    "file_path": args[7],
                    "collection": args[8],
                    "title": args[9],
                    "tags": list(args[10]),
                    "ingestion_status": "completed",
                    "metadata": json.loads(args[11]),
                }
            )
            return "UPDATE 1"
        if "UPDATE rag_document_sources" in sql and "metadata = $4::jsonb" in sql:
            source_key = (str(args[0]), cast(UUID, args[1]), str(args[2]))
            self.document_sources[source_key]["metadata"] = json.loads(args[3])
            return "UPDATE 1"
        if "INSERT INTO rag_document_sources" in sql:
            source_key = (str(args[0]), cast(UUID, args[1]), str(args[2]))
            previous = self.document_sources.get(source_key, {})
            self.document_sources[source_key] = {
                **previous,
                "tenant_id": args[0],
                "document_id": args[1],
                "source_id": args[2],
                "source_kind": args[3],
                "canonical_source": args[4],
                "file_name": args[5],
                "file_path": args[6],
                "metadata": {**previous.get("metadata", {}), **json.loads(args[7])},
            }
            return "INSERT 0 1"
        if "pg_advisory_xact_lock" in sql:
            return "SELECT 1"
        if "INSERT INTO rag_document_collections" in sql:
            self.document_collections.add((args[0], cast(UUID, args[1]), args[2]))
            return "INSERT 0 1"
        if "UPDATE rag_documents" in sql and "jsonb_set" in sql:
            stale = "'true'::jsonb" in sql
            document = self.documents[cast(UUID, args[0])]
            document.setdefault("metadata", {}).setdefault("obsidian", {})["stale"] = stale
            return "UPDATE 1"
        if "UPDATE rag_parent_chunks" in sql and "jsonb_set" in sql:
            stale = "'true'::jsonb" in sql
            document_id = cast(UUID, args[0])
            tenant_id = str(args[1]) if len(args) > 1 else ""
            for parent in self.parent_chunks.values():
                if parent["document_id"] == document_id and (
                    not tenant_id or parent["tenant_id"] == tenant_id
                ):
                    parent["metadata"].setdefault("obsidian", {})["stale"] = stale
            return "UPDATE 1"
        if "UPDATE rag_child_chunks" in sql and "jsonb_set" in sql:
            stale = "'true'::jsonb" in sql
            document_id = cast(UUID, args[0])
            tenant_id = str(args[1]) if len(args) > 1 else ""
            for child in self.child_chunks.values():
                if child["document_id"] == document_id and (
                    not tenant_id or child["tenant_id"] == tenant_id
                ):
                    child["metadata"].setdefault("obsidian", {})["stale"] = stale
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
        if "INSERT INTO rag_chunk_occurrences" in sql:
            occurrence_key = (str(args[1]), str(args[2]))
            previous = self.chunk_occurrences.get(occurrence_key, {})
            self.chunk_occurrences[occurrence_key] = {
                **previous,
                "id": args[0],
                "tenant_id": args[1],
                "occurrence_key": args[2],
                "document_id": args[3],
                "parent_id": args[4],
                "chunk_id": args[5],
                "index_in_document": args[6],
                "index_in_parent": args[7],
                "chunker_version": args[8],
                "metadata": {**previous.get("metadata", {}), **json.loads(args[12])},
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


class CollectionInsertFailureAfterSourceConn(FakeObsidianConn):
    def __init__(self, fail_note_path: str) -> None:
        super().__init__()
        self.fail_note_path = fail_note_path
        self._fail_next_collection = False

    async def execute(self, sql: str, *args: Any) -> str:
        result = await super().execute(sql, *args)
        if "INSERT INTO rag_document_sources" in sql:
            metadata = json.loads(args[7])
            if metadata.get("obsidian", {}).get("note_path") == self.fail_note_path:
                self._fail_next_collection = True
        if "INSERT INTO rag_document_collections" in sql and self._fail_next_collection:
            self._fail_next_collection = False
            raise RuntimeError("collection insert boom")
        return result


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


class FailingChunker(SingleChunker):
    @override
    def split_document(
        self,
        text: str,
        document_id: UUID,
        tenant_id: str = "",
        pages: list[object] | None = None,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        raise RuntimeError("chunker boom")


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
        for parent_chunk in parents:
            parent_chunk.metadata = {
                "chunking_strategy": "boundary_planner",
                "chunking_strategy_version": "boundary_planner_v1",
            }
        for child_chunk in children:
            child_chunk.metadata = {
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
    collection: str = "obsidian",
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
        collection=collection,
    )


def _service(
    conn: FakeObsidianConn, *, chunker: SingleChunker | None = None
) -> ObsidianSyncService:
    return ObsidianSyncService(pool=FakePool(conn), chunker=cast(Any, chunker or SingleChunker()))


def _regular_document(
    conn: FakeObsidianConn,
    *,
    tenant_id: str,
    content: str,
    collection: str = "general",
    with_chunks: bool = True,
) -> UUID:
    document_id = uuid4()
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    conn.documents[document_id] = {
        "id": document_id,
        "tenant_id": tenant_id,
        "hash_sha256": content_hash,
        "source_id": "file-source",
        "source_kind": "file",
        "canonical_source": "file:///docs/shared.md",
        "identity_contract": "identity/v1",
        "file_name": "shared.md",
        "file_path": "/docs/shared.md",
        "collection": collection,
        "title": "Shared File",
        "tags": ["regular"],
        "ingestion_status": "completed",
        "metadata": {"source": "regular-file"},
    }
    conn.document_sources[(tenant_id, document_id, "regular-file-source")] = {
        "tenant_id": tenant_id,
        "document_id": document_id,
        "source_id": "regular-file-source",
        "source_kind": "file",
        "canonical_source": "file:///docs/shared.md",
        "file_name": "shared.md",
        "file_path": "/docs/shared.md",
        "metadata": {"source": "regular-file", "stale": False},
    }
    if not with_chunks:
        return document_id
    parent_id = uuid4()
    child_id = uuid4()
    conn.parent_chunks[parent_id] = {
        "id": parent_id,
        "document_id": document_id,
        "tenant_id": tenant_id,
        "index_in_document": 0,
        "text": content,
        "metadata": {"source": "regular-file"},
    }
    conn.child_chunks[child_id] = {
        "id": child_id,
        "parent_id": parent_id,
        "document_id": document_id,
        "tenant_id": tenant_id,
        "index_in_parent": 0,
        "text": content,
        "content_hash": f"regular-{content_hash}",
        "metadata": {"source": "regular-file"},
    }
    return document_id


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
    assert len(conn.document_sources) == 2
    assert len(conn.document_collections) == 2
    assert len(conn.parent_chunks) == 2
    assert len(conn.child_chunks) == 2
    assert len(conn.chunk_occurrences) == 2
    alpha = next(doc for doc in conn.documents.values() if doc["file_name"] == "Alpha.md")
    assert alpha["metadata"]["obsidian"]["identity"] == "tenant-a:vault-1:Projects/Alpha.md"
    assert alpha["hash_sha256"] == alpha["metadata"]["obsidian"]["source_hash"]
    assert alpha["identity_contract"] == "identity/v1"
    assert alpha["source_kind"] == "url"
    assert alpha["canonical_source"] == "obsidian://vault-1/Projects/Alpha.md"
    assert (
        "tenant-a",
        alpha["id"],
        "obsidian",
    ) in conn.document_collections
    alpha_source = next(
        source for source in conn.document_sources.values() if source["document_id"] == alpha["id"]
    )
    assert alpha_source["source_id"] == alpha["source_id"]
    assert alpha_source["canonical_source"] == "obsidian://vault-1/Projects/Alpha.md"
    assert alpha_source["metadata"]["obsidian"]["note_path"] == "Projects/Alpha.md"
    alpha_occurrence = next(
        occurrence
        for occurrence in conn.chunk_occurrences.values()
        if occurrence["document_id"] == alpha["id"]
    )
    assert alpha_occurrence["metadata"]["source_id"] == alpha["source_id"]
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
    assert len(conn.document_sources) == 1
    assert len(conn.document_collections) == 1
    assert len(conn.parent_chunks) == 1
    assert len(conn.child_chunks) == 1
    assert len(conn.chunk_occurrences) == 1


@pytest.mark.asyncio
async def test_current_source_without_chunks_reprocesses_note_body() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    text = "# Alpha\nNeeds chunks"
    note = _note("Projects/Alpha.md", text)
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document_id = _regular_document(conn, tenant_id="tenant-a", content=text, with_chunks=False)
    document = conn.documents[document_id]
    document["collection"] = "obsidian-notes"
    document["metadata"] = {
        "obsidian": {
            "vault_id": "vault-1",
            "note_path": "Projects/Alpha.md",
            "source_hash": source_hash,
            "sync_schema_version": "obsidian-sync/v1",
        }
    }
    conn.document_sources[("tenant-a", document_id, "obsidian:vault-1:Projects/Alpha.md")] = {
        "tenant_id": "tenant-a",
        "document_id": document_id,
        "source_id": "obsidian:vault-1:Projects/Alpha.md",
        "source_kind": "url",
        "canonical_source": "obsidian://vault-1/Projects/Alpha.md",
        "file_name": "Alpha.md",
        "file_path": "obsidian://vault-1/Projects/Alpha.md",
        "metadata": document["metadata"],
    }

    result = await service.sync(_request([note], collection="obsidian-notes"))

    assert result.notes == 1
    assert result.skipped_notes == 0
    assert len(conn.parent_chunks) == 1
    assert len(conn.child_chunks) == 1
    assert len(conn.chunk_occurrences) == 1


@pytest.mark.asyncio
async def test_document_has_chunks_accepts_occurrence_without_legacy_child_document() -> None:
    conn = FakeObsidianConn()
    target_id = uuid4()
    source_child_id = uuid4()
    conn.child_chunks[source_child_id] = {
        "id": source_child_id,
        "parent_id": uuid4(),
        "document_id": uuid4(),
        "tenant_id": "tenant-a",
        "index_in_parent": 0,
        "text": "shared",
        "content_hash": "hash-shared",
        "metadata": {},
    }
    conn.chunk_occurrences[("tenant-a", "occurrence-key")] = {
        "id": uuid4(),
        "tenant_id": "tenant-a",
        "document_id": target_id,
        "parent_id": uuid4(),
        "chunk_id": source_child_id,
        "occurrence_key": "occurrence-key",
        "metadata": {},
    }

    assert await _document_has_chunks(conn=conn, tenant_id="tenant-a", document_id=target_id)


@pytest.mark.asyncio
async def test_insert_chunks_refetches_physical_child_after_content_hash_conflict() -> None:
    conn = FakeObsidianConn()
    tenant_id = "tenant-a"
    document_id = uuid4()
    parent_a = ParentChunk(
        id=uuid4(),
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_document=0,
        text="A",
    )
    parent_b = ParentChunk(
        id=uuid4(),
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_document=1,
        text="B",
    )
    child_a = ChildChunk(
        id=uuid4(),
        parent_id=parent_a.id,
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_parent=0,
        text="same text",
        content_hash="same-derived-content-hash",
        metadata={"obsidian": {"source_hash": "source-hash"}},
    )
    child_b_original_id = uuid4()
    child_b = ChildChunk(
        id=child_b_original_id,
        parent_id=parent_b.id,
        document_id=document_id,
        tenant_id=tenant_id,
        index_in_parent=0,
        text="same text",
        content_hash="same-derived-content-hash",
        metadata={"obsidian": {"source_hash": "source-hash"}},
    )

    await _insert_chunks(
        conn,
        [parent_a, parent_b],
        [child_a, child_b],
        tenant_id,
        "vault-1",
        "Repeated.md",
        "source-id",
    )

    assert len(conn.child_chunks) == 1
    physical_child_id = next(iter(conn.child_chunks))
    assert child_b.id == physical_child_id
    assert child_b.id != child_b_original_id
    assert {occurrence["chunk_id"] for occurrence in conn.chunk_occurrences.values()} == {
        physical_child_id
    }
    assert len(conn.chunk_occurrences) == 2


@pytest.mark.asyncio
async def test_same_content_two_paths_share_document_and_keep_source_associations() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    alpha = _note("Projects/Alpha.md", "# Shared\nSame content")
    copy = _note("Projects/Copy.md", "# Shared\nSame content")

    first = await service.sync(_request([alpha], collection="research-a"))
    second = await service.sync(_request([copy], collection="research-b"))

    assert first.notes == 1
    assert second.notes == 0
    assert second.skipped_notes == 1
    assert len(conn.documents) == 1
    document = next(iter(conn.documents.values()))
    assert document["hash_sha256"] == document["metadata"]["obsidian"]["source_hash"]
    assert len(conn.document_sources) == 2
    assert {
        source["metadata"]["obsidian"]["note_path"] for source in conn.document_sources.values()
    } == {"Projects/Alpha.md", "Projects/Copy.md"}
    assert conn.document_collections == {
        ("tenant-a", document["id"], "research-a"),
        ("tenant-a", document["id"], "research-b"),
    }
    assert len(conn.parent_chunks) == 1
    assert len(conn.child_chunks) == 1


@pytest.mark.asyncio
async def test_same_content_regular_file_preserves_original_row_and_chunks() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    text = "# Shared\nSame content"
    regular_id = _regular_document(conn, tenant_id="tenant-a", content=text)
    original_document = json.loads(json.dumps(conn.documents[regular_id], default=str))
    original_chunks = json.loads(
        json.dumps({str(key): value for key, value in conn.child_chunks.items()}, default=str)
    )

    result = await service.sync(
        _request([_note("Projects/Alpha.md", text)], collection="obsidian-notes")
    )

    assert result.notes == 0
    assert result.skipped_notes == 1
    assert list(conn.documents) == [regular_id]
    assert json.loads(json.dumps(conn.documents[regular_id], default=str)) == original_document
    assert (
        json.loads(
            json.dumps({str(key): value for key, value in conn.child_chunks.items()}, default=str)
        )
        == original_chunks
    )
    source = next(
        source for source in conn.document_sources.values() if source["source_kind"] == "url"
    )
    assert source["document_id"] == regular_id
    assert source["metadata"]["obsidian"]["note_path"] == "Projects/Alpha.md"
    assert ("tenant-a", regular_id, "obsidian-notes") in conn.document_collections


@pytest.mark.asyncio
async def test_note_savepoint_rolls_back_reused_document_association_when_chunker_fails() -> None:
    conn = FakeObsidianConn()
    text = "# Shared\nSame content"
    regular_id = _regular_document(conn, tenant_id="tenant-a", content=text, with_chunks=False)
    service = _service(conn, chunker=FailingChunker())

    result = await service.sync(
        _request([_note("Projects/Alpha.md", text)], collection="obsidian-notes")
    )

    assert result.notes == 0
    assert result.errors == ["Projects/Alpha.md: chunker boom"]
    assert set(conn.documents) == {regular_id}
    assert [source["source_id"] for source in conn.document_sources.values()] == [
        "regular-file-source"
    ]
    assert conn.document_collections == set()
    assert conn.parent_chunks == {}
    assert conn.child_chunks == {}
    assert conn.chunk_occurrences == {}


@pytest.mark.asyncio
async def test_note_savepoint_rolls_back_sql_error_after_source_and_continues_next_note() -> None:
    conn = CollectionInsertFailureAfterSourceConn("Projects/Boom.md")
    service = _service(conn)

    result = await service.sync(
        _request(
            [
                _note("Projects/Boom.md", "# Boom\nFails after source"),
                _note("Projects/Good.md", "# Good\nStill syncs"),
            ]
        )
    )

    assert result.notes == 1
    assert result.errors == ["Projects/Boom.md: collection insert boom"]
    assert {document["file_name"] for document in conn.documents.values()} == {"Good.md"}
    assert {
        source["metadata"]["obsidian"]["note_path"] for source in conn.document_sources.values()
    } == {"Projects/Good.md"}
    assert len(conn.document_collections) == 1
    assert len(conn.parent_chunks) == 1
    assert len(conn.child_chunks) == 1
    assert len(conn.chunk_occurrences) == 1


@pytest.mark.asyncio
async def test_shared_content_cross_vault_active_source_keeps_document_visible() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    alpha = _note("Projects/Alpha.md", "# Shared\nSame content", vault_id="vault-a")
    copy = _note("Projects/Copy.md", "# Shared\nSame content", vault_id="vault-b")

    await service.sync(_request([alpha], vault_id="vault-a"))
    await service.sync(_request([copy], vault_id="vault-b"))
    result = await service.sync(
        _request([], vault_id="vault-a", manifest=_manifest([], vault_id="vault-a"))
    )

    assert result.stale_notes == 1
    assert result.stale_note_paths == ["Projects/Alpha.md"]
    assert len(conn.documents) == 1
    document = next(iter(conn.documents.values()))
    assert document["metadata"]["obsidian"]["stale"] is False
    child = next(iter(conn.child_chunks.values()))
    assert child["metadata"]["obsidian"]["stale"] is False


@pytest.mark.asyncio
async def test_shared_content_removed_from_all_sources_marks_document_and_chunks_stale() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    alpha = _note("Projects/Alpha.md", "# Shared\nSame content")
    copy = _note("Projects/Copy.md", "# Shared\nSame content")

    await service.sync(_request([alpha, copy]))
    await service.sync(
        _request([copy], manifest=_manifest(["Projects/Copy.md"], vault_id="vault-1"))
    )
    result = await service.sync(_request([], manifest=_manifest([], vault_id="vault-1")))

    assert result.stale_notes == 1
    assert result.stale_note_paths == ["Projects/Copy.md"]
    document = next(iter(conn.documents.values()))
    assert document["metadata"]["obsidian"]["stale"] is True
    child = next(iter(conn.child_chunks.values()))
    assert child["metadata"]["obsidian"]["stale"] is True


@pytest.mark.asyncio
async def test_changed_note_supersedes_old_source_without_hiding_old_document() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    original = _request([_note("Projects/Alpha.md", "# Alpha\nOriginal")])
    changed = _request([_note("Projects/Alpha.md", "# Alpha\nChanged body")])

    await service.sync(original)
    old_document_id = next(iter(conn.documents))
    await service.sync(changed)

    assert len(conn.documents) == 2
    old_source = next(
        source
        for source in conn.document_sources.values()
        if source["document_id"] == old_document_id
    )
    old_obsidian = cast(dict[str, Any], old_source["metadata"]["obsidian"])
    original_obsidian = cast(dict[str, Any], original.notes[0].parsed.metadata["obsidian"])
    changed_obsidian = cast(dict[str, Any], changed.notes[0].parsed.metadata["obsidian"])
    assert old_obsidian["stale"] is True
    assert old_obsidian["source_hash"] == original_obsidian["source_hash"]
    assert old_obsidian["superseded_by_document_id"] != str(old_document_id)
    assert old_obsidian["superseded_by_source_hash"] == changed_obsidian["source_hash"]
    assert (
        conn.documents[old_document_id]["metadata"]["obsidian"]["source_hash"]
        == original_obsidian["source_hash"]
    )
    assert conn.documents[old_document_id]["metadata"]["obsidian"]["stale"] is True


@pytest.mark.asyncio
async def test_changed_note_to_existing_content_supersedes_old_source_before_skip() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    original = _note("Projects/Alpha.md", "# Alpha\nOriginal")
    beta = _note("Projects/Beta.md", "# Beta\nShared target")
    changed_to_beta = _note("Projects/Alpha.md", "# Beta\nShared target")

    manifest = _manifest(["Projects/Alpha.md", "Projects/Beta.md"])

    await service.sync(_request([original], manifest=manifest))
    old_document_id = next(iter(conn.documents))
    await service.sync(_request([beta], manifest=manifest))
    beta_document_id = next(
        document_id
        for document_id, document in conn.documents.items()
        if document["file_name"] == "Beta.md"
    )
    result = await service.sync(_request([changed_to_beta], manifest=manifest))

    assert result.skipped_notes == 1
    assert len(conn.documents) == 2
    old_source = next(
        source
        for source in conn.document_sources.values()
        if source["document_id"] == old_document_id
    )
    alpha_current_source = next(
        source
        for source in conn.document_sources.values()
        if source["metadata"].get("obsidian", {}).get("note_path") == "Projects/Alpha.md"
        and source["metadata"].get("obsidian", {}).get("stale") is not True
    )
    assert alpha_current_source["document_id"] == beta_document_id
    old_obsidian = cast(dict[str, Any], old_source["metadata"]["obsidian"])
    original_obsidian = cast(dict[str, Any], original.parsed.metadata["obsidian"])
    assert old_obsidian["stale"] is True
    assert old_obsidian["source_hash"] == original_obsidian["source_hash"]
    assert old_obsidian["superseded_by_document_id"] == str(beta_document_id)
    assert conn.documents[old_document_id]["metadata"]["obsidian"]["stale"] is True
    assert (
        next(
            child for child in conn.child_chunks.values() if child["document_id"] == old_document_id
        )["metadata"]["obsidian"]["stale"]
        is True
    )


@pytest.mark.asyncio
async def test_shared_content_missing_one_path_stales_only_source_association() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    alpha = _note("Projects/Alpha.md", "# Shared\nSame content")
    copy = _note("Projects/Copy.md", "# Shared\nSame content")

    await service.sync(_request([alpha, copy]))
    result = await service.sync(
        _request([copy], manifest=_manifest(["Projects/Copy.md"], vault_id="vault-1"))
    )

    assert result.stale_notes == 1
    assert result.stale_note_paths == ["Projects/Alpha.md"]
    assert len(conn.documents) == 1
    document = next(iter(conn.documents.values()))
    alpha_source = next(
        source
        for source in conn.document_sources.values()
        if source["metadata"]["obsidian"]["note_path"] == "Projects/Alpha.md"
    )
    copy_source = next(
        source
        for source in conn.document_sources.values()
        if source["metadata"]["obsidian"]["note_path"] == "Projects/Copy.md"
    )
    assert alpha_source["metadata"]["obsidian"]["stale"] is True
    assert copy_source["metadata"]["obsidian"]["stale"] is False
    assert document["metadata"]["obsidian"]["stale"] is False
    child = next(iter(conn.child_chunks.values()))
    assert child["metadata"]["obsidian"]["stale"] is False


@pytest.mark.asyncio
async def test_unchanged_note_repairs_collection_and_source_contracts() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    request = _request([_note("Projects/Alpha.md", "# Alpha\nStable.")])

    await service.sync(request)
    document = next(iter(conn.documents.values()))
    conn.document_sources.clear()
    conn.document_collections.clear()
    original_parent_count = len(conn.parent_chunks)
    original_child_count = len(conn.child_chunks)

    result = await service.sync(request)

    assert result.skipped_notes == 1
    assert len(conn.document_sources) == 1
    assert (
        "tenant-a",
        document["id"],
        "obsidian",
    ) in conn.document_collections
    source = next(iter(conn.document_sources.values()))
    assert source["source_id"] == document["source_id"]
    assert source["canonical_source"] == "obsidian://vault-1/Projects/Alpha.md"
    assert len(conn.parent_chunks) == original_parent_count
    assert len(conn.child_chunks) == original_child_count


@pytest.mark.asyncio
async def test_legacy_random_document_id_resolves_for_same_source_hash() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)
    note = _note("Projects/Alpha.md", "# Alpha\nLegacy body")
    obsidian_metadata = cast(dict[str, Any], note.parsed.metadata["obsidian"])
    source_hash = cast(str, obsidian_metadata["source_hash"])
    legacy_id = uuid4()
    legacy_hash = hashlib.sha256(
        ":".join(["tenant-a", "vault-1", "Projects/Alpha.md", source_hash]).encode("utf-8")
    ).hexdigest()
    conn.documents[legacy_id] = {
        "id": legacy_id,
        "tenant_id": "tenant-a",
        "hash_sha256": legacy_hash,
        "source_id": "legacy-source",
        "source_kind": "url",
        "canonical_source": "obsidian://vault-1/Projects/Alpha.md",
        "identity_contract": "identity/v1",
        "file_name": "Alpha.md",
        "file_path": "obsidian://vault-1/Projects/Alpha.md",
        "collection": "obsidian",
        "title": "Alpha",
        "tags": [],
        "ingestion_status": "completed",
        "metadata": {
            "obsidian": {
                "vault_id": "vault-1",
                "vault_name": "Research Vault",
                "note_path": "Projects/Alpha.md",
                "source_hash": source_hash,
                "sync_schema_version": "obsidian-sync/v1",
                "stale": False,
            }
        },
    }
    legacy_parent_id = uuid4()
    legacy_child_id = uuid4()
    conn.parent_chunks[legacy_parent_id] = {
        "id": legacy_parent_id,
        "document_id": legacy_id,
        "tenant_id": "tenant-a",
        "index_in_document": 0,
        "text": note.parsed.body_text,
        "metadata": {"obsidian": {"stale": False}},
    }
    conn.child_chunks[legacy_child_id] = {
        "id": legacy_child_id,
        "parent_id": legacy_parent_id,
        "document_id": legacy_id,
        "tenant_id": "tenant-a",
        "index_in_parent": 0,
        "text": note.parsed.body_text,
        "content_hash": f"legacy-{source_hash}",
        "metadata": {"obsidian": {"stale": False}},
    }

    result = await service.sync(_request([note]))

    assert result.notes == 0
    assert result.skipped_notes == 1
    assert list(conn.documents) == [legacy_id]
    source = next(iter(conn.document_sources.values()))
    assert source["document_id"] == legacy_id
    assert source["metadata"]["obsidian"]["source_hash"] == source_hash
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
    original_document = json.loads(json.dumps(conn.documents[document_id], default=str))
    original_child = json.loads(json.dumps(conn.child_chunks[child_id], default=str))
    original_generation = original_child["metadata"]["obsidian"]["chunk_generation_id"]
    result = await service.sync(changed)

    assert result.notes == 1
    assert result.skipped_notes == 0
    assert document_id in conn.documents
    assert len(conn.documents) == 2
    assert child_id in conn.child_chunks
    preserved_child = json.loads(json.dumps(conn.child_chunks[child_id], default=str))
    preserved_document = json.loads(json.dumps(conn.documents[document_id], default=str))
    assert preserved_child["text"] == original_child["text"]
    assert (
        preserved_child["metadata"]["obsidian"]["source_hash"]
        == original_child["metadata"]["obsidian"]["source_hash"]
    )
    assert preserved_child["metadata"]["obsidian"]["chunk_generation_id"] == original_generation
    assert preserved_child["metadata"]["obsidian"]["stale"] is True
    assert preserved_document["hash_sha256"] == original_document["hash_sha256"]
    assert (
        preserved_document["metadata"]["obsidian"]["source_hash"]
        == original_document["metadata"]["obsidian"]["source_hash"]
    )
    assert preserved_document["metadata"]["obsidian"]["stale"] is True
    assert len(conn.parent_chunks) == 2
    assert len(conn.child_chunks) == 2
    changed_doc = next(doc for doc in conn.documents.values() if doc["id"] != document_id)
    assert changed_doc["file_path"] == "obsidian://vault-1/Projects/Alpha.md"
    assert changed_doc["metadata"]["obsidian"]["note_path"] == "Projects/Alpha.md"
    assert changed_doc["hash_sha256"] == changed_doc["metadata"]["obsidian"]["source_hash"]
    changed_child = next(child for child in conn.child_chunks.values() if child["id"] != child_id)
    changed_generation = changed_child["metadata"]["obsidian"]["chunk_generation_id"]
    assert changed_child["text"].endswith("Changed body")
    assert changed_generation != original_generation
    changed_obsidian = cast(dict[str, Any], changed.notes[0].parsed.metadata["obsidian"])
    assert changed_generation == changed_obsidian["source_hash"]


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
    assert result.stale_note_paths == ["Projects/Beta.md"]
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
async def test_sync_binds_tenant_context_for_each_request() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)

    await service.sync(_request([_note("Projects/Alpha.md", "# Alpha")], tenant_id="tenant-a"))
    await service.sync(_request([_note("Projects/Beta.md", "# Beta")], tenant_id="tenant-b"))

    assert "tenant-a" in conn.tenant_contexts
    assert "tenant-b" in conn.tenant_contexts


@pytest.mark.asyncio
async def test_sync_rejects_mismatched_prebound_tenant_pool_before_sql() -> None:
    conn = FakeObsidianConn()
    service = ObsidianSyncService(
        pool=TenantScopedPool(FakePool(conn), "tenant-a"),
        chunker=cast(Any, SingleChunker()),
    )

    with pytest.raises(TenantScopeError):
        await service.sync(_request([_note("Projects/Beta.md", "# Beta")], tenant_id="tenant-b"))

    assert conn.documents == {}
    assert conn.tenant_contexts == []


@pytest.mark.asyncio
async def test_tenant_isolation_allows_same_vault_path_per_tenant() -> None:
    conn = FakeObsidianConn()
    service = _service(conn)

    await service.sync(_request([_note("Projects/Alpha.md", "# Alpha")], tenant_id="tenant-a"))
    await service.sync(_request([_note("Projects/Alpha.md", "# Alpha")], tenant_id="tenant-b"))

    assert len(conn.documents) == 2
    assert len({doc["id"] for doc in conn.documents.values()}) == 2
    assert len({doc["hash_sha256"] for doc in conn.documents.values()}) == 1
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
        _request(
            [_note("Alpha.md", "# Alpha", vault_id="")],
            vault_id=None,
            manifest=manifest,
        )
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
