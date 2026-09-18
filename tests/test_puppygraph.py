from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.puppygraph import (
    PostgresCanonicalGraphWriter,
    PuppyGraphClient,
    PuppyGraphError,
)
from triple_hybrid_rag.types import Entity, EntityType, Relation, RelationType


def _config(**overrides: object) -> RAGConfig:
    data: dict[str, object] = {"rag_graph_enabled": True}
    data.update(overrides)
    return RAGConfig.model_validate(data)


class FakeResult:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    async def data(self) -> list[dict[str, Any]]:
        return self.records

    async def single(self) -> dict[str, Any] | None:
        return self.records[0] if self.records else None


class FakeTransaction:
    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.committed = False
        self.rolled_back = False

    async def run(self, query: object, parameters: Mapping[str, Any] | None = None) -> FakeResult:
        return self.session.run_write(query, parameters)

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True
        self.session.rollback_count += 1


class FakeSession:
    def __init__(self) -> None:
        self.entities: dict[tuple[str, str], dict[str, Any]] = {}
        self.relations: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.transactions: list[FakeTransaction] = []
        self.rollback_count = 0
        self.closed = False
        self.fail_next_write = False

    async def run(self, query: object, parameters: Mapping[str, Any] | None = None) -> FakeResult:
        query_text = str(query)
        params = dict(parameters or {})
        self.calls.append((query_text, params))
        return FakeResult(self._execute(query_text, params, write=False))

    async def begin_transaction(self) -> FakeTransaction:
        tx = FakeTransaction(self)
        self.transactions.append(tx)
        return tx

    def run_write(self, query: object, parameters: Mapping[str, Any] | None = None) -> FakeResult:
        if self.fail_next_write:
            self.fail_next_write = False
            raise RuntimeError("write failed for password secret-value")
        query_text = str(query)
        params = dict(parameters or {})
        self.calls.append((query_text, params))
        return FakeResult(self._execute(query_text, params, write=True))

    async def close(self) -> None:
        self.closed = True

    def _execute(self, query: str, params: dict[str, Any], *, write: bool) -> list[dict[str, Any]]:
        if "RETURN 1 AS ok" in query:
            return [{"ok": 1}]
        if "MERGE (e:Entity" in query and write:
            entity_payload = dict(params)
            self.entities[(entity_payload["tenant_id"], entity_payload["id"])] = entity_payload
            return [{"entity": entity_payload}]
        if "MATCH (e:Entity" in query and "SET e +=" in query and write:
            existing_entity = self.entities.get((params["tenant_id"], params["id"]))
            if existing_entity is None:
                return []
            existing_entity.update(dict(params["updates"]))
            return [{"entity": existing_entity}]
        if "DETACH DELETE" in query and write:
            removed = self.entities.pop((params["tenant_id"], params["id"]), None)
            return [{"deleted_count": 1 if removed else 0}]
        if "RETURN e AS entity" in query:
            found_entity = self.entities.get((params["tenant_id"], params["id"]))
            return [{"entity": found_entity}] if found_entity else []
        if "MERGE (subject:Entity" in query and write:
            relation_payload = dict(params)
            self.relations[(relation_payload["tenant_id"], relation_payload["id"])] = (
                relation_payload
            )
            self.entities.setdefault(
                (relation_payload["tenant_id"], relation_payload["subject_entity_id"]),
                _placeholder_entity(
                    relation_payload["tenant_id"], relation_payload["subject_entity_id"]
                ),
            )
            self.entities.setdefault(
                (relation_payload["tenant_id"], relation_payload["object_entity_id"]),
                _placeholder_entity(
                    relation_payload["tenant_id"], relation_payload["object_entity_id"]
                ),
            )
            return [self._relation_record(relation_payload)]
        if "SET r +=" in query and write:
            existing_relation = self.relations.get((params["tenant_id"], params["id"]))
            if existing_relation is None:
                return []
            existing_relation.update(dict(params["updates"]))
            return [self._relation_record(existing_relation)]
        if "DELETE r" in query and write:
            removed = self.relations.pop((params["tenant_id"], params["id"]), None)
            return [{"deleted_count": 1 if removed else 0}]
        if "RETURN r AS relation" in query and "LIMIT 1" in query:
            found_relation = self.relations.get((params["tenant_id"], params["id"]))
            return [self._relation_record(found_relation)] if found_relation else []
        if "UNWIND relationships(path) AS r" in query:
            tenant_relations = [
                self._relation_record(relation)
                for (tenant_id, _), relation in self.relations.items()
                if tenant_id == params["tenant_id"]
                and params["entity_id"]
                in {relation["subject_entity_id"], relation["object_entity_id"]}
            ]
            return tenant_relations[: int(params["limit"])]
        return []

    def _relation_record(self, relation: dict[str, Any]) -> dict[str, Any]:
        return {
            "relation": relation,
            "subject": self.entities[(relation["tenant_id"], relation["subject_entity_id"])],
            "object": self.entities[(relation["tenant_id"], relation["object_entity_id"])],
        }


class FakeCanonicalWriter:
    def __init__(self, session: FakeSession, *, fail_next_write: bool = False) -> None:
        self.session = session
        self.fail_next_write = fail_next_write

    async def create_entity(self, entity: Entity) -> Entity | None:
        self._maybe_fail()
        payload = {
            "id": str(entity.id),
            "tenant_id": entity.tenant_id,
            "document_id": str(entity.document_id) if entity.document_id else None,
            "entity_type": entity.entity_type.value,
            "name": entity.name,
            "canonical_name": entity.canonical_name,
            "description": entity.description,
            "metadata": dict(entity.metadata),
        }
        self.session.entities[(entity.tenant_id, str(entity.id))] = payload
        return entity

    async def update_entity(
        self, entity_id: object, tenant_id: str, updates: Mapping[str, Any]
    ) -> Entity | None:
        self._maybe_fail()
        entity = self.session.entities.get((tenant_id, str(entity_id)))
        if entity is None:
            return None
        entity.update(dict(updates))
        from triple_hybrid_rag.graph.puppygraph import _entity_from_record

        return _entity_from_record(entity)

    async def delete_entity(self, entity_id: object, tenant_id: str) -> bool:
        self._maybe_fail()
        return self.session.entities.pop((tenant_id, str(entity_id)), None) is not None

    async def create_relation(self, relation: Relation) -> Relation | None:
        self._maybe_fail()
        from triple_hybrid_rag.graph.puppygraph import _relation_to_payload

        payload = _relation_to_payload(relation, relation.tenant_id)
        self.session.relations[(relation.tenant_id, str(relation.id))] = payload
        self.session.entities.setdefault(
            (relation.tenant_id, str(relation.subject_entity_id)),
            _placeholder_entity(relation.tenant_id, str(relation.subject_entity_id)),
        )
        self.session.entities.setdefault(
            (relation.tenant_id, str(relation.object_entity_id)),
            _placeholder_entity(relation.tenant_id, str(relation.object_entity_id)),
        )
        return relation

    async def update_relation(
        self, relation_id: object, tenant_id: str, updates: Mapping[str, Any]
    ) -> Relation | None:
        self._maybe_fail()
        relation = self.session.relations.get((tenant_id, str(relation_id)))
        if relation is None:
            return None
        relation.update(dict(updates))
        from triple_hybrid_rag.graph.puppygraph import _relation_from_record

        return _relation_from_record(self.session._relation_record(relation))

    async def delete_relation(self, relation_id: object, tenant_id: str) -> bool:
        self._maybe_fail()
        return self.session.relations.pop((tenant_id, str(relation_id)), None) is not None

    def _maybe_fail(self) -> None:
        if self.fail_next_write:
            self.fail_next_write = False
            raise PuppyGraphError("write failed for [redacted]")


def _placeholder_entity(tenant_id: str, entity_id: str) -> dict[str, Any]:
    return {
        "id": entity_id,
        "tenant_id": tenant_id,
        "entity_type": "CONCEPT",
        "name": entity_id,
        "canonical_name": entity_id,
        "description": None,
        "metadata": {},
    }


@pytest.fixture
def fake_session() -> FakeSession:
    return FakeSession()


@pytest.fixture
def puppygraph(fake_session: FakeSession) -> PuppyGraphClient:
    config = _config()
    return PuppyGraphClient(
        config=config,
        session_factory=lambda: fake_session,
        canonical_writer=FakeCanonicalWriter(fake_session),
    )


@pytest.mark.asyncio
async def test_entity_crud_is_tenant_scoped(puppygraph: PuppyGraphClient) -> None:
    entity_id = uuid4()
    entity = Entity(
        id=entity_id,
        tenant_id="tenant-a",
        entity_type=EntityType.ORGANIZATION,
        name="Acme",
        canonical_name="acme",
    )

    created = await puppygraph.create_entity(entity)
    tenant_a_read = await puppygraph.get_entity(entity_id, "tenant-a")
    tenant_b_read = await puppygraph.get_entity(entity_id, "tenant-b")
    updated = await puppygraph.update_entity(entity_id, "tenant-a", {"name": "Acme Corp"})
    deleted = await puppygraph.delete_entity(entity_id, "tenant-a")
    after_delete = await puppygraph.get_entity(entity_id, "tenant-a")

    assert created is not None
    assert created.tenant_id == "tenant-a"
    assert tenant_a_read is not None
    assert tenant_a_read.name == "Acme"
    assert tenant_b_read is None
    assert updated is not None
    assert updated.name == "Acme Corp"
    assert deleted is True
    assert after_delete is None


@pytest.mark.asyncio
async def test_relation_crud_and_traversal_are_tenant_scoped(
    puppygraph: PuppyGraphClient,
    fake_session: FakeSession,
) -> None:
    subject_id = uuid4()
    object_id = uuid4()
    relation_id = uuid4()
    relation = Relation(
        id=relation_id,
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=subject_id,
        object_entity_id=object_id,
        confidence=0.75,
        metadata={
            "source": "doc-a",
            "document_id": "doc-a",
            "chunk_id": "chunk-a",
            "evidence_ids": ["ev-a"],
            "keep_both": True,
        },
    )
    other_relation = Relation(
        id=uuid4(),
        tenant_id="tenant-b",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=subject_id,
        object_entity_id=uuid4(),
        metadata={"source": "doc-b", "chunk_id": "chunk-b"},
    )

    created = await puppygraph.create_relation(relation)
    await puppygraph.create_relation(other_relation)
    tenant_a_read = await puppygraph.get_relation(relation_id, "tenant-a")
    tenant_b_read = await puppygraph.get_relation(relation_id, "tenant-b")
    updated = await puppygraph.update_relation(relation_id, "tenant-a", {"confidence": 0.9})
    traversed = await puppygraph.traverse_relations(subject_id, "tenant-a", hops=2, limit=10)
    deleted = await puppygraph.delete_relation(relation_id, "tenant-a")

    assert created is not None
    assert created.tenant_id == "tenant-a"
    assert tenant_a_read is not None
    assert tenant_a_read.subject_entity_id == subject_id
    assert tenant_a_read.metadata["evidence_ids"] == ["ev-a"]
    assert tenant_a_read.metadata["keep_both"] is True
    assert tenant_b_read is None
    assert updated is not None
    assert updated.confidence == 0.9
    assert [item.id for item in traversed] == [relation_id]
    assert deleted is True
    assert all("MERGE" not in call[0] and "SET r +=" not in call[0] for call in fake_session.calls)
    assert all(
        call[1].get("tenant_id") in {None, "tenant-a", "tenant-b"} for call in fake_session.calls
    )
    traversal_query = next(
        query for query, _ in fake_session.calls if "UNWIND relationships(path) AS r" in query
    )
    assert "node.tenant_id = $tenant_id" in traversal_query
    assert "rel.tenant_id = $tenant_id" in traversal_query


@pytest.mark.asyncio
async def test_relation_create_rejects_missing_provenance(
    puppygraph: PuppyGraphClient,
) -> None:
    relation = Relation(
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
    )

    with pytest.raises(PuppyGraphError, match="provenance metadata"):
        await puppygraph.create_relation(relation)


def test_relation_payload_preserves_provenance_and_keep_both_metadata() -> None:
    from triple_hybrid_rag.graph.puppygraph import _relation_to_payload

    relation = Relation(
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
        metadata={
            "source": "doc-a",
            "document_id": "doc-a",
            "chunk_id": "chunk-a",
            "evidence_ids": ["ev-a", "ev-b"],
            "keep_both": True,
            "resolution": "both_preserved",
        },
    )

    payload = _relation_to_payload(relation, "tenant-a")

    assert payload["metadata"]["source"] == "doc-a"
    assert payload["metadata"]["chunk_id"] == "chunk-a"
    assert payload["metadata"]["evidence_ids"] == ["ev-a", "ev-b"]
    assert payload["metadata"]["keep_both"] is True
    assert payload["metadata"]["resolution"] == "both_preserved"


@pytest.mark.asyncio
async def test_write_failure_uses_canonical_writer_without_bolt_mutation(
    fake_session: FakeSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    puppygraph = PuppyGraphClient(
        config=_config(),
        session_factory=lambda: fake_session,
        canonical_writer=FakeCanonicalWriter(fake_session, fail_next_write=True),
    )
    entity = Entity(id=uuid4(), tenant_id="tenant-a", name="Failure")

    with pytest.raises(PuppyGraphError, match="write failed"):
        await puppygraph.create_entity(entity)

    assert fake_session.rollback_count == 0
    assert fake_session.calls == []
    assert fake_session.entities == {}
    assert "secret-value" not in caplog.text
    assert "password" not in caplog.text


@pytest.mark.asyncio
async def test_mutation_without_canonical_writer_fails_before_bolt(
    fake_session: FakeSession,
) -> None:
    puppygraph = PuppyGraphClient(
        config=_config(),
        session_factory=lambda: fake_session,
    )

    with pytest.raises(PuppyGraphError, match="canonical PostgreSQL writer"):
        await puppygraph.create_entity(Entity(id=uuid4(), tenant_id="tenant-a", name="No writer"))

    assert fake_session.calls == []


@pytest.mark.asyncio
async def test_optional_disabled_and_unscoped_query_plan_are_safe(
    fake_session: FakeSession,
) -> None:
    disabled = PuppyGraphClient(
        config=_config(rag_graph_enabled=False),
        session_factory=lambda: fake_session,
    )
    scoped = PuppyGraphClient(
        config=_config(),
        session_factory=lambda: fake_session,
    )

    connected = await disabled.connect()
    results = await scoped.execute_query_plan_cypher(
        "MATCH (c:Chunk) RETURN c.id AS chunk_id", "tenant-a"
    )

    assert connected is False
    assert results == []
    assert fake_session.calls == []


def test_puppygraph_capability_tracks_scaffold_until_integration_proof() -> None:
    capability = CAPABILITY_REGISTRY["puppygraph_client"]

    assert capability.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert capability.default_enabled is False
    assert capability.requires_eval_gate is True
    assert capability.metadata is not None
    assert capability.metadata["safe_default"] == "optional_not_default_graph_backend"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_puppygraph.py"


class FakeGraphEventStore:
    def __init__(self) -> None:
        self.events: list[Any] = []
        self.bound_connections: list[Any] = []

    def bind_connection(self, connection: Any) -> FakeGraphEventStore:
        bound = type(self)()
        bound.events = self.events
        bound.bound_connections = self.bound_connections
        bound.bound_connections.append(connection)
        return bound

    async def append_event(self, event: Any) -> object | None:
        self.events.append(event)
        return None


class FakeCascadeService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def reevaluate_from_fact_update(self, **kwargs: Any) -> tuple[str, ...]:
        self.calls.append(dict(kwargs))
        return (f"cascade:{kwargs['event_id']}",)


class FakeCascadeRepository:
    def __init__(self) -> None:
        self.records: list[tuple[str, ...]] = []
        self.bound_connections: list[Any] = []

    def bind_connection(self, connection: Any) -> FakeCascadeRepository:
        bound = type(self)()
        bound.records = self.records
        bound.bound_connections = self.bound_connections
        bound.bound_connections.append(connection)
        return bound

    async def put_records(self, records: tuple[str, ...]) -> None:
        self.records.append(records)


class FakeInvestigationQueue:
    def __init__(self) -> None:
        self.topics: list[Any] = []
        self.bound_connections: list[Any] = []

    def bind_connection(self, connection: Any) -> FakeInvestigationQueue:
        bound = type(self)()
        bound.topics = self.topics
        bound.bound_connections = self.bound_connections
        bound.bound_connections.append(connection)
        return bound

    async def enqueue_topic(self, topic: Any, *, now: object | None = None) -> object | None:
        self.topics.append((topic, now))
        return None


@pytest.mark.asyncio
async def test_postgres_writer_relation_write_emits_event_cascade_and_investigation_hooks() -> None:
    event_store = FakeGraphEventStore()
    cascade_service = FakeCascadeService()
    cascade_repository = FakeCascadeRepository()
    investigation_queue = FakeInvestigationQueue()
    writer = PostgresCanonicalGraphWriter(
        object(),
        event_store=event_store,
        cascade_service=cascade_service,
        cascade_repository=cascade_repository,
        investigation_queue=investigation_queue,
    )
    relation = Relation(
        id=uuid4(),
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
        confidence=0.64,
        metadata={
            "source": "doc-a",
            "chunk_id": "chunk-a",
            "evidence_ids": ["ev-a"],
            "keep_both": True,
            "graph_topic_id": "topic-a",
            "investigation_topic": "Acme disputed headquarters",
            "contradiction_count": 2,
            "source_credibility_gap": 0.75,
        },
    )

    await writer._after_relation_written(relation)

    assert [event.event_type.value for event in event_store.events] == [
        "FACT_ADDED",
        "CONTESTED",
    ]
    assert {event.topic_id for event in event_store.events} == {"topic-a"}
    assert {event.fact_id for event in event_store.events} == {str(relation.id)}
    assert event_store.events[0].metadata["evidence_ids"] == ["ev-a"]
    assert event_store.events[1].metadata["keep_both"] is True
    assert len(cascade_service.calls) == 2
    assert cascade_service.calls[0]["event_id"] == event_store.events[0].event_id
    assert cascade_service.calls[1]["event_id"] == event_store.events[1].event_id
    assert len(cascade_repository.records) == 2
    assert len(investigation_queue.topics) == 1
    topic, now = investigation_queue.topics[0]
    assert topic.tenant_id == "tenant-a"
    assert topic.topic == "Acme disputed headquarters"
    assert topic.contradiction_count == 2
    assert topic.source_credibility_gap == 0.75
    assert topic.metadata["relation_id"] == str(relation.id)
    assert now == event_store.events[0].occurred_at


@pytest.mark.asyncio
async def test_postgres_writer_relation_without_dispute_only_emits_added_event() -> None:
    event_store = FakeGraphEventStore()
    investigation_queue = FakeInvestigationQueue()
    writer = PostgresCanonicalGraphWriter(
        object(),
        event_store=event_store,
        cascade_repository=None,
        investigation_queue=investigation_queue,
    )
    relation = Relation(
        id=uuid4(),
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
        confidence=0.91,
        metadata={"source": "doc-a", "chunk_id": "chunk-a"},
    )

    await writer._after_relation_written(relation)

    assert [event.event_type.value for event in event_store.events] == ["FACT_ADDED"]
    assert investigation_queue.topics == []


@pytest.mark.asyncio
async def test_postgres_writer_relation_hooks_bind_to_canonical_connection() -> None:
    event_store = FakeGraphEventStore()
    cascade_service = FakeCascadeService()
    cascade_repository = FakeCascadeRepository()
    investigation_queue = FakeInvestigationQueue()
    writer = PostgresCanonicalGraphWriter(
        object(),
        event_store=event_store,
        cascade_service=cascade_service,
        cascade_repository=cascade_repository,
        investigation_queue=investigation_queue,
    )
    relation = Relation(
        id=uuid4(),
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
        confidence=0.64,
        metadata={
            "source": "doc-a",
            "keep_both": True,
            "graph_topic_id": "topic-a",
            "investigation_topic": "Acme disputed headquarters",
        },
    )
    connection = object()

    await writer._after_relation_written(relation, conn=connection, operation="create")

    assert event_store.bound_connections == [connection]
    assert cascade_repository.bound_connections == [connection]
    assert investigation_queue.bound_connections == [connection]
    assert [event.event_type.value for event in event_store.events] == [
        "FACT_ADDED",
        "CONTESTED",
    ]


@pytest.mark.asyncio
async def test_postgres_writer_update_and_delete_emit_lifecycle_events() -> None:
    event_store = FakeGraphEventStore()
    writer = PostgresCanonicalGraphWriter(
        object(),
        event_store=event_store,
        cascade_repository=None,
        investigation_queue=None,
    )
    relation = Relation(
        id=uuid4(),
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
        confidence=0.64,
        metadata={
            "source": "doc-a",
            "graph_topic_id": "topic-a",
            "superseded_by_fact_id": "replacement-fact",
            "graph_lifecycle_updated_at": "2026-09-07T10:00:00+00:00",
        },
    )

    await writer._after_relation_written(relation, operation="update")
    await writer._after_relation_written(relation, operation="delete")

    assert [event.event_type.value for event in event_store.events] == [
        "OVERRIDDEN",
        "EXPIRED",
    ]
    assert event_store.events[0].payload["superseded_by_fact_id"] == "replacement-fact"
    assert event_store.events[0].metadata["operation"] == "update"
    assert event_store.events[1].metadata["operation"] == "delete"
    assert event_store.events[1].metadata["reason"] == "relation_deleted"
