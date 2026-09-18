from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core import entity_extractor as entity_module
from triple_hybrid_rag.core.entity_extractor import (
    EntityExtraction,
    GraphEntityStore,
    GraphExtractionResult,
    RelationExtraction,
)
from triple_hybrid_rag.graph.write_queue import (
    GraphWriteOperation,
    GraphWriteQueueEntry,
    GraphWriteResult,
    GraphWriteStatus,
)
from triple_hybrid_rag.ingestion import obsidian_graph as obsidian_module
from triple_hybrid_rag.ingestion.obsidian_graph import (
    ObsidianGraphMaterializer,
    ObsidianGraphNote,
)
from triple_hybrid_rag.types import ChildChunk


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeConn:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.entity_id = uuid4()

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        self.executed.append((sql, args))
        if "COUNT(*) AS backlink_count" in sql:
            return {"backlink_count": 0}
        return {"id": self.entity_id}

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.executed.append((sql, args))
        if "SELECT status, promoted_relation_id" in sql:
            assert args[0] == "tenant-a"
            return [{"status": "candidate_pending", "promoted_relation_id": None} for _ in args[1]]
        if "FROM rag_chunk_occurrences" in sql:
            return []
        return []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "OK"


class ExplodingPool:
    @asynccontextmanager
    async def acquire(self):
        raise AssertionError("queue handler must not acquire a fresh connection")
        yield None


class SingleConnPool:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn
        self.acquire_count = 0

    @asynccontextmanager
    async def acquire(self):
        self.acquire_count += 1
        yield self.conn


@dataclass
class CapturedQueue:
    conn: FakeConn
    operation: GraphWriteOperation | None = None
    handler_result: object | None = None

    async def execute(self, operation: GraphWriteOperation, handler: Any) -> GraphWriteResult:
        self.operation = operation
        self.handler_result = await handler(operation, self.conn)
        assert operation.created_at is not None
        entry = GraphWriteQueueEntry(
            operation=operation,
            status=GraphWriteStatus.COMPLETED,
            attempts=1,
            created_at=operation.created_at,
            updated_at=operation.created_at,
            completed_at=operation.created_at,
        )
        return GraphWriteResult(entry=entry, result=self.handler_result)


def _config(*, enabled: bool) -> RAGConfig:
    config = RAGConfig(_env_file=None)  # type: ignore[call-arg]
    object.__setattr__(config, "rag_graph_write_queue_enabled", enabled)
    return config


@pytest.fixture(autouse=True)
def allow_graph_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def allowed(*, pool: Any, config: RAGConfig, tenant_id: str) -> None:
        assert tenant_id == "tenant-a"

    monkeypatch.setattr(
        "triple_hybrid_rag.core.entity_extractor._ensure_graph_write_allowed",
        allowed,
        raising=False,
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.obsidian_graph._ensure_graph_write_allowed",
        allowed,
        raising=False,
    )

    class ConnectionBoundPool:
        def __init__(self, conn: FakeConn) -> None:
            self.conn = conn

        @asynccontextmanager
        async def acquire(self):
            yield self.conn

    monkeypatch.setattr(
        "triple_hybrid_rag.core.entity_extractor._connection_bound_pool",
        lambda conn: ConnectionBoundPool(conn),
        raising=False,
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.ingestion.obsidian_graph._connection_bound_pool",
        lambda conn: ConnectionBoundPool(conn),
        raising=False,
    )


@pytest.mark.asyncio
async def test_entity_store_queues_versioned_operation_and_preserves_counts() -> None:
    queue_conn = FakeConn()
    queue = CapturedQueue(queue_conn)
    store = GraphEntityStore(
        config=_config(enabled=True),
        pool=ExplodingPool(),
        graph_write_queue=queue,
    )
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme supports Atlas.",
        content_hash="hash-a",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                name="Acme",
                canonical_name="acme",
                entity_type="ORGANIZATION",
                mention_text="Acme",
                confidence=0.9,
            )
        ],
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                subject="acme",
                object="atlas",
                relation_type="RELATED_TO",
                evidence="Acme supports Atlas.",
            )
        ],
    )

    result = await store.store(
        extraction,
        [chunk],
        tenant_id="tenant-a",
        document_id=document_id,
        graph_write_request_id="request-entity-1",
    )

    assert result == {
        "entities": 1,
        "relations": 1,
        "relations_extracted": 1,
        "published_relations": 0,
        "mentions": 1,
        "candidate_facts": 1,
        "candidate_facts_inserted": 1,
        "candidate_facts_total": 1,
        "candidate_facts_pending": 1,
        "candidate_facts_promoted": 0,
        "candidate_facts_rejected": 0,
        "candidate_facts_reviewed": 0,
    }
    assert queue.operation is not None
    assert queue.operation.operation_id == "request-entity-1"
    assert queue.operation.operation_type == "ingestion.entity_extraction.store.v1"
    assert queue.operation.tenant_id == "tenant-a"
    assert queue.operation.entity_id == str(document_id)
    assert queue.operation.payload["version"] == "ingestion.entity_extraction.store.v1"
    assert any("set_config('app.tenant_id'" in sql for sql, _ in queue_conn.executed)
    assert any("INSERT INTO rag_candidate_facts" in sql for sql, _ in queue_conn.executed)


@pytest.mark.asyncio
async def test_entity_store_flag_false_keeps_direct_write_path() -> None:
    conn = FakeConn()
    pool = SingleConnPool(conn)
    queue = CapturedQueue(conn)
    store = GraphEntityStore(config=_config(enabled=False), pool=pool, graph_write_queue=queue)
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme",
    )
    extraction = GraphExtractionResult(
        extractor_version="legacy-test",
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                name="Acme",
                canonical_name="acme",
                entity_type="ORGANIZATION",
            )
        ],
    )

    result = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)

    assert result["entities"] == 1
    assert pool.acquire_count == 1
    assert queue.operation is None


@pytest.mark.asyncio
async def test_obsidian_materialization_queues_delete_and_rewrite_as_one_operation() -> None:
    queue_conn = FakeConn()
    queue = CapturedQueue(queue_conn)
    materializer = ObsidianGraphMaterializer(
        pool=ExplodingPool(),
        config=_config(enabled=True),
        graph_write_queue=queue,
    )
    note = ObsidianGraphNote(
        tenant_id="tenant-a",
        vault_id="vault-1",
        vault_name="Research Vault",
        note_path="Alpha.md",
        document_id=uuid4(),
        metadata={
            "wikilinks": [
                {
                    "target": "Beta",
                    "alias": None,
                    "heading": None,
                    "block_id": None,
                    "embed": False,
                    "source": "body",
                    "origin": {
                        "schema_version": "obsidian-link-origin/v1",
                        "source_domain": "body",
                        "char_start": 8,
                        "char_end": 16,
                        "line_start": 1,
                        "line_end": 1,
                        "raw_text": "[[Beta]]",
                        "body_text_length": 32,
                    },
                }
            ],
            "embeds": [],
            "note_title": "Alpha",
        },
    )

    result = await materializer.materialize_notes(
        [note], graph_write_request_id="request-obsidian-1"
    )

    assert result.entities == 2
    assert result.unresolved_links == 1
    assert queue.operation is not None
    assert queue.operation.operation_id == "request-obsidian-1"
    assert queue.operation.operation_type == "ingestion.obsidian.materialize_notes.v1"
    assert queue.operation.topic_id == "ingestion.obsidian"
    assert queue.operation.entity_id == "vault-1"
    queued_note = queue.operation.payload["notes"][0]
    assert queued_note["metadata"]["wikilinks"][0]["origin"] == {
        "schema_version": "obsidian-link-origin/v1",
        "source_domain": "body",
        "char_start": 8,
        "char_end": 16,
        "line_start": 1,
        "line_end": 1,
        "raw_text": "[[Beta]]",
        "body_text_length": 32,
    }
    assert not any("DELETE FROM rag_relations" in sql for sql, _ in queue_conn.executed)
    assert any("UPDATE rag_relations" in sql for sql, _ in queue_conn.executed)
    assert any("INSERT INTO rag_entities" in sql for sql, _ in queue_conn.executed)
    assert any("set_config('app.tenant_id'" in sql for sql, _ in queue_conn.executed)


@pytest.mark.asyncio
async def test_obsidian_flag_false_keeps_existing_pool_path() -> None:
    conn = FakeConn()
    pool = SingleConnPool(conn)
    queue = CapturedQueue(conn)
    materializer = ObsidianGraphMaterializer(
        pool=pool, config=_config(enabled=False), graph_write_queue=queue
    )
    note = ObsidianGraphNote(
        tenant_id="tenant-a",
        vault_id="vault-1",
        vault_name="Research Vault",
        note_path="Alpha.md",
        document_id=uuid4(),
        metadata={"wikilinks": [], "embeds": [], "note_title": "Alpha"},
    )

    result = await materializer.materialize_notes([note])

    assert result.entities == 1
    assert pool.acquire_count == 1
    assert queue.operation is None


@pytest.mark.asyncio
async def test_entity_store_module_handler_replays_persisted_payload_without_original_closure() -> (
    None
):
    conn = FakeConn()
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme supports Atlas.",
        content_hash="hash-a",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                name="Acme",
                canonical_name="acme",
                entity_type="ORGANIZATION",
                mention_text="Acme",
                confidence=0.9,
            )
        ],
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                subject="acme",
                object="atlas",
                relation_type="RELATED_TO",
                evidence="Acme supports Atlas.",
            )
        ],
    )
    operation = entity_module._entity_store_operation(
        result=extraction,
        chunks=[chunk],
        tenant_id="tenant-a",
        document_id=document_id,
        operation_id="persisted-entity-op",
    )

    result = await entity_module.handle_entity_store_operation(
        operation, conn, config=_config(enabled=True)
    )

    assert result == {
        "entities": 1,
        "relations": 1,
        "relations_extracted": 1,
        "published_relations": 0,
        "mentions": 1,
        "candidate_facts": 1,
        "candidate_facts_inserted": 1,
        "candidate_facts_total": 1,
        "candidate_facts_pending": 1,
        "candidate_facts_promoted": 0,
        "candidate_facts_rejected": 0,
        "candidate_facts_reviewed": 0,
    }
    assert any("set_config('app.tenant_id'" in sql for sql, _ in conn.executed)
    assert any("INSERT INTO rag_candidate_facts" in sql for sql, _ in conn.executed)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["tenant", "document", "entity_chunk", "relation_chunk"])
async def test_entity_store_handler_rejects_mismatched_persisted_payload_before_sql(
    field: str,
) -> None:
    conn = FakeConn()
    document_id = uuid4()
    chunk_id = uuid4()
    chunk = ChildChunk(
        id=chunk_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme supports Atlas.",
        content_hash="hash-a",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk_id),
                name="Acme",
                canonical_name="acme",
                entity_type="ORGANIZATION",
            )
        ],
        relations=[
            RelationExtraction(
                chunk_id=str(chunk_id),
                subject="acme",
                object="atlas",
                relation_type="RELATED_TO",
                evidence="Acme supports Atlas.",
            )
        ],
    )
    operation = entity_module._entity_store_operation(
        result=extraction,
        chunks=[chunk],
        tenant_id="tenant-a",
        document_id=document_id,
        operation_id=f"bad-{field}",
    )
    payload = dict(operation.payload)
    chunks = [dict(item) for item in payload["chunks"]]
    result_payload = dict(payload["result"])
    if field == "tenant":
        chunks[0]["tenant_id"] = "tenant-b"
    elif field == "document":
        chunks[0]["document_id"] = str(uuid4())
    elif field == "entity_chunk":
        result_payload["entities"] = [
            dict(result_payload["entities"][0]) | {"chunk_id": str(uuid4())}
        ]
    else:
        result_payload["relations"] = [
            dict(result_payload["relations"][0]) | {"chunk_id": str(uuid4())}
        ]
    payload["chunks"] = chunks
    payload["result"] = result_payload
    bad_operation = GraphWriteOperation(
        tenant_id=operation.tenant_id,
        topic_id=operation.topic_id,
        entity_id=operation.entity_id,
        operation_type=operation.operation_type,
        operation_id=operation.operation_id,
        payload=payload,
        metadata=operation.metadata,
    )

    with pytest.raises(ValueError, match="mismatch"):
        await entity_module.handle_entity_store_operation(
            bad_operation, conn, config=_config(enabled=True)
        )

    assert conn.executed == []


@pytest.mark.asyncio
async def test_obsidian_module_handler_replays_persisted_payload_without_original_closure() -> None:
    conn = FakeConn()
    note = ObsidianGraphNote(
        tenant_id="tenant-a",
        vault_id="vault-1",
        vault_name="Research Vault",
        note_path="Alpha.md",
        document_id=uuid4(),
        metadata={"wikilinks": [], "embeds": [], "note_title": "Alpha"},
    )
    operation = obsidian_module._obsidian_materialize_operation(
        [note],
        tenant_id="tenant-a",
        vault_id="vault-1",
        operation_id="persisted-obsidian-op",
    )

    result = await obsidian_module.handle_obsidian_graph_operation(
        operation, conn, config=_config(enabled=True)
    )

    assert result["entities"] == 1
    assert not any("DELETE FROM rag_relations" in sql for sql, _ in conn.executed)
    assert any("UPDATE rag_relations" in sql for sql, _ in conn.executed)
    assert any("INSERT INTO rag_entities" in sql for sql, _ in conn.executed)
    assert any("set_config('app.tenant_id'" in sql for sql, _ in conn.executed)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["tenant", "vault", "version"])
async def test_obsidian_handler_rejects_mismatched_persisted_payload_before_sql(
    field: str,
) -> None:
    conn = FakeConn()
    note = ObsidianGraphNote(
        tenant_id="tenant-a",
        vault_id="vault-1",
        vault_name="Research Vault",
        note_path="Alpha.md",
        document_id=uuid4(),
        metadata={"wikilinks": [], "embeds": [], "note_title": "Alpha"},
    )
    operation = obsidian_module._obsidian_materialize_operation(
        [note],
        tenant_id="tenant-a",
        vault_id="vault-1",
        operation_id=f"bad-obsidian-{field}",
    )
    payload = dict(operation.payload)
    notes = [dict(item) for item in payload["notes"]]
    operation_type = operation.operation_type
    if field == "tenant":
        notes[0]["tenant_id"] = "tenant-b"
    elif field == "vault":
        notes[0]["vault_id"] = "vault-2"
    else:
        payload["version"] = "wrong-version"
        operation_type = "ingestion.obsidian.materialize_notes.v1"
    payload["notes"] = notes
    bad_operation = GraphWriteOperation(
        tenant_id=operation.tenant_id,
        topic_id=operation.topic_id,
        entity_id=operation.entity_id,
        operation_type=operation_type,
        operation_id=operation.operation_id,
        payload=payload,
        metadata=operation.metadata,
    )

    with pytest.raises(ValueError):
        await obsidian_module.handle_obsidian_graph_operation(
            bad_operation, conn, config=_config(enabled=True)
        )

    assert conn.executed == []
