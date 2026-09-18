from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.neo4j_adapter import Neo4jAdapter, Neo4jAdapterError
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
        transaction = FakeTransaction(self)
        self.transactions.append(transaction)
        return transaction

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
        if "RETURN 1 AS ok" in query or query.lstrip().startswith("CREATE "):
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
            return [
                self._relation_record(relation)
                for (tenant_id, _), relation in self.relations.items()
                if tenant_id == params["tenant_id"]
                and params.get("entity_id")
                in {relation["subject_entity_id"], relation["object_entity_id"]}
            ][: int(params.get("limit", 50))]
        if "MENTIONED_IN" in query:
            return [
                {
                    "chunk_id": str(uuid4()),
                    "parent_id": str(uuid4()),
                    "document_id": str(uuid4()),
                    "text": "tenant scoped graph result",
                    "modality": "text",
                    "graph_score": 1.0,
                }
            ]
        if "RETURN c.id AS chunk_id" in query:
            return [
                {
                    "chunk_id": str(uuid4()),
                    "parent_id": str(uuid4()),
                    "document_id": str(uuid4()),
                    "text": "tenant scoped planner result",
                    "modality": "text",
                    "graph_score": 1.0,
                }
            ]
        return []

    def _relation_record(self, relation: dict[str, Any]) -> dict[str, Any]:
        return {
            "relation": relation,
            "subject": self.entities[(relation["tenant_id"], relation["subject_entity_id"])],
            "object": self.entities[(relation["tenant_id"], relation["object_entity_id"])],
        }


class FakeDriver:
    def __init__(self, session: FakeSession) -> None:
        self.session_instance = session
        self.closed = False

    def session(self, **_kwargs: Any) -> FakeSession:
        return self.session_instance

    async def close(self) -> None:
        self.closed = True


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
def neo4j_adapter(fake_session: FakeSession) -> Neo4jAdapter:
    config = RAGConfig(_env_file=None, rag_graph_enabled=True)
    return Neo4jAdapter(config=config, session_factory=lambda: fake_session)


@pytest.mark.asyncio
async def test_entity_crud_is_tenant_scoped(neo4j_adapter: Neo4jAdapter) -> None:
    entity_id = uuid4()
    entity = Entity(
        id=entity_id,
        tenant_id="tenant-a",
        entity_type=EntityType.ORGANIZATION,
        name="Acme",
        canonical_name="acme",
    )

    created = await neo4j_adapter.create_entity(entity)
    tenant_a_read = await neo4j_adapter.get_entity(entity_id, "tenant-a")
    tenant_b_read = await neo4j_adapter.get_entity(entity_id, "tenant-b")
    updated = await neo4j_adapter.update_entity(entity_id, "tenant-a", {"name": "Acme Corp"})
    deleted = await neo4j_adapter.delete_entity(entity_id, "tenant-a")
    after_delete = await neo4j_adapter.get_entity(entity_id, "tenant-a")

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
    neo4j_adapter: Neo4jAdapter,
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

    created = await neo4j_adapter.create_relation(relation)
    await neo4j_adapter.create_relation(other_relation)
    tenant_a_read = await neo4j_adapter.get_relation(relation_id, "tenant-a")
    tenant_b_read = await neo4j_adapter.get_relation(relation_id, "tenant-b")
    updated = await neo4j_adapter.update_relation(relation_id, "tenant-a", {"confidence": 0.9})
    traversed = await neo4j_adapter.traverse_relations(subject_id, "tenant-a", hops=2, limit=10)
    deleted = await neo4j_adapter.delete_relation(relation_id, "tenant-a")

    assert created is not None
    assert created.tenant_id == "tenant-a"
    assert tenant_a_read is not None
    assert tenant_a_read.subject_entity_id == subject_id
    assert tenant_b_read is None
    assert updated is not None
    assert updated.confidence == 0.9
    assert [item.id for item in traversed] == [relation_id]
    assert deleted is True
    traversal_query = fake_session.calls[-2][0]
    assert "node.tenant_id = $tenant_id" in traversal_query
    assert "rel.tenant_id = $tenant_id" in traversal_query


@pytest.mark.asyncio
async def test_graph_search_helpers_preserve_tenant_isolation(
    neo4j_adapter: Neo4jAdapter,
    fake_session: FakeSession,
) -> None:
    subject_id = uuid4()
    relation = Relation(
        id=uuid4(),
        tenant_id="tenant-a",
        relation_type=RelationType.REFERENCES,
        subject_entity_id=subject_id,
        object_entity_id=uuid4(),
    )
    await neo4j_adapter.create_relation(relation)

    neighborhood = await neo4j_adapter.entity_neighborhood(str(subject_id), "tenant-a")
    lookup = await neo4j_adapter.entity_lookup("Acme", "tenant-a")
    path = await neo4j_adapter.relation_path("Acme", "Policy", "tenant-a")
    keyword = await neo4j_adapter.search_by_keywords_graph(["Acme"], "tenant-a")
    scoped_plan = await neo4j_adapter.execute_query_plan_cypher(
        "MATCH (c:Chunk {tenant_id: $tenant_id}) RETURN c.id AS chunk_id, c.text AS text",
        "tenant-a",
    )

    assert neighborhood[0].metadata["tenant_id"] == "tenant-a"
    assert lookup[0].metadata["tenant_id"] == "tenant-a"
    assert path[0].metadata["tenant_id"] == "tenant-a"
    assert keyword[0].metadata["tenant_id"] == "tenant-a"
    assert scoped_plan[0].metadata["tenant_id"] == "tenant-a"
    tenant_scoped_queries = [
        query for query, params in fake_session.calls if params.get("tenant_id") == "tenant-a"
    ]
    assert tenant_scoped_queries
    assert all("$tenant_id" in query for query in tenant_scoped_queries)
    assert any("MENTIONED_IN {tenant_id: $tenant_id}" in query for query in tenant_scoped_queries)


@pytest.mark.asyncio
async def test_write_failure_rolls_back_and_redacts_password(
    neo4j_adapter: Neo4jAdapter,
    fake_session: FakeSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_session.fail_next_write = True
    entity = Entity(id=uuid4(), tenant_id="tenant-a", name="Failure")

    with pytest.raises(Neo4jAdapterError, match="write failed"):
        await neo4j_adapter.create_entity(entity)

    assert fake_session.rollback_count == 1
    assert fake_session.entities == {}
    assert "secret-value" not in caplog.text
    assert "password" not in caplog.text


@pytest.mark.asyncio
async def test_disabled_missing_dependency_and_unscoped_query_plan_are_safe(
    fake_session: FakeSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disabled = Neo4jAdapter(
        config=RAGConfig(_env_file=None, rag_graph_enabled=False),
        session_factory=lambda: fake_session,
    )
    scoped = Neo4jAdapter(
        config=RAGConfig(_env_file=None, rag_graph_enabled=True),
        session_factory=lambda: fake_session,
    )
    missing_dependency = Neo4jAdapter(
        config=RAGConfig(
            _env_file=None,
            rag_graph_enabled=True,
            neo4j_uri="neo4j://example.test:7687",
            neo4j_username="neo4j",
            neo4j_password="secret-value",
        )
    )

    original_import_module = importlib.import_module

    def fake_import_module(name: str, package: str | None = None) -> Any:
        if name == "neo4j":
            raise ModuleNotFoundError(name)
        return original_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    connected = await disabled.connect()
    results = await scoped.execute_query_plan_cypher(
        "MATCH (c:Chunk) RETURN c.id AS chunk_id", "tenant-a"
    )

    with pytest.raises(Neo4jAdapterError, match="neo4j Python driver is not installed"):
        missing_dependency._create_driver()

    assert connected is False
    assert results == []
    assert fake_session.calls == []


@pytest.mark.asyncio
async def test_close_is_idempotent_for_injected_driver(fake_session: FakeSession) -> None:
    driver = FakeDriver(fake_session)
    adapter = Neo4jAdapter(config=RAGConfig(_env_file=None), driver=driver)

    await adapter.close()
    await adapter.close()

    assert driver.closed is False
    assert adapter.is_connected is False


def test_neo4j_adapter_capability_tracks_scaffold_and_default_backend_stays_postgres() -> None:
    capability = CAPABILITY_REGISTRY["neo4j_adapter"]
    config = RAGConfig(_env_file=None)

    assert config.rag_graph_store_provider == "postgres"
    assert capability.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert capability.default_enabled is False
    assert capability.requires_eval_gate is True
    assert capability.metadata is not None
    assert capability.metadata["safe_default"] == "optional_not_default_graph_backend"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_neo4j_adapter.py"
