from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.puppygraph import PuppyGraphClient, PuppyGraphError
from triple_hybrid_rag.types import Entity, EntityType, Relation, RelationType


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
            entity = dict(params)
            self.entities[(entity["tenant_id"], entity["id"])] = entity
            return [{"entity": entity}]
        if "MATCH (e:Entity" in query and "SET e +=" in query and write:
            entity = self.entities.get((params["tenant_id"], params["id"]))
            if entity is None:
                return []
            entity.update(dict(params["updates"]))
            return [{"entity": entity}]
        if "DETACH DELETE" in query and write:
            removed = self.entities.pop((params["tenant_id"], params["id"]), None)
            return [{"deleted_count": 1 if removed else 0}]
        if "RETURN e AS entity" in query:
            entity = self.entities.get((params["tenant_id"], params["id"]))
            return [{"entity": entity}] if entity else []
        if "MERGE (subject:Entity" in query and write:
            relation = dict(params)
            self.relations[(relation["tenant_id"], relation["id"])] = relation
            self.entities.setdefault(
                (relation["tenant_id"], relation["subject_entity_id"]),
                _placeholder_entity(relation["tenant_id"], relation["subject_entity_id"]),
            )
            self.entities.setdefault(
                (relation["tenant_id"], relation["object_entity_id"]),
                _placeholder_entity(relation["tenant_id"], relation["object_entity_id"]),
            )
            return [self._relation_record(relation)]
        if "SET r +=" in query and write:
            relation = self.relations.get((params["tenant_id"], params["id"]))
            if relation is None:
                return []
            relation.update(dict(params["updates"]))
            return [self._relation_record(relation)]
        if "DELETE r" in query and write:
            removed = self.relations.pop((params["tenant_id"], params["id"]), None)
            return [{"deleted_count": 1 if removed else 0}]
        if "RETURN r AS relation" in query and "LIMIT 1" in query:
            relation = self.relations.get((params["tenant_id"], params["id"]))
            return [self._relation_record(relation)] if relation else []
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
    config = RAGConfig(_env_file=None, rag_graph_enabled=True)
    return PuppyGraphClient(config=config, session_factory=lambda: fake_session)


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
    )
    other_relation = Relation(
        id=uuid4(),
        tenant_id="tenant-b",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=subject_id,
        object_entity_id=uuid4(),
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
    assert tenant_b_read is None
    assert updated is not None
    assert updated.confidence == 0.9
    assert [item.id for item in traversed] == [relation_id]
    assert deleted is True
    assert all(call[1].get("tenant_id") in {None, "tenant-a", "tenant-b"} for call in fake_session.calls)
    traversal_query = fake_session.calls[-2][0]
    assert "node.tenant_id = $tenant_id" in traversal_query
    assert "rel.tenant_id = $tenant_id" in traversal_query


@pytest.mark.asyncio
async def test_write_failure_rolls_back_and_redacts_password(
    puppygraph: PuppyGraphClient,
    fake_session: FakeSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_session.fail_next_write = True
    entity = Entity(id=uuid4(), tenant_id="tenant-a", name="Failure")

    with pytest.raises(PuppyGraphError, match="write failed"):
        await puppygraph.create_entity(entity)

    assert fake_session.rollback_count == 1
    assert fake_session.entities == {}
    assert "secret-value" not in caplog.text
    assert "password" not in caplog.text


@pytest.mark.asyncio
async def test_optional_disabled_and_unscoped_query_plan_are_safe(
    fake_session: FakeSession,
) -> None:
    disabled = PuppyGraphClient(
        config=RAGConfig(_env_file=None, rag_graph_enabled=False),
        session_factory=lambda: fake_session,
    )
    scoped = PuppyGraphClient(
        config=RAGConfig(_env_file=None, rag_graph_enabled=True),
        session_factory=lambda: fake_session,
    )

    connected = await disabled.connect()
    results = await scoped.execute_query_plan_cypher("MATCH (c:Chunk) RETURN c.id AS chunk_id", "tenant-a")

    assert connected is False
    assert results == []
    assert fake_session.calls == []


def test_puppygraph_capability_is_optional_production_ready() -> None:
    capability = CAPABILITY_REGISTRY["puppygraph_client"]

    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.default_enabled is False
    assert capability.requires_eval_gate is False
    assert capability.metadata is not None
    assert capability.metadata["safe_default"] == "optional_not_default_graph_backend"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_puppygraph.py"
