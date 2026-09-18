"""Production Neo4j async graph adapter.

The adapter is safe to import without the optional ``neo4j`` package. Runtime
code may inject a driver or session factory for deterministic no-infrastructure
tests, while real deployments construct the async driver lazily on first use.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import re
from collections.abc import Mapping
from typing import Any, Protocol, cast
from uuid import UUID, uuid4

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.types import (
    Entity,
    EntityType,
    Modality,
    Relation,
    RelationType,
    SearchChannel,
    SearchResult,
    TripleProvenance,
)

logger = logging.getLogger(__name__)


class Neo4jAdapterError(RuntimeError):
    """Raised when Neo4j cannot complete a tenant-scoped operation."""


class _AsyncSessionLike(Protocol):
    async def run(self, query: object, parameters: Mapping[str, Any] | None = None) -> Any: ...

    async def close(self) -> None: ...


class _AsyncDriverLike(Protocol):
    def session(self, **kwargs: Any) -> Any: ...

    async def close(self) -> None: ...


class Neo4jAdapter:
    """Tenant-scoped async Neo4j adapter using the optional Neo4j driver."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        driver: _AsyncDriverLike | None = None,
        session_factory: Any | None = None,
    ) -> None:
        """Initialize a lazy Neo4j adapter.

        Args:
            config: Runtime configuration.
            driver: Optional injected async Neo4j driver for tests or managed pools.
            session_factory: Optional callable returning async sessions.
        """

        self.config = config or get_settings()
        self.uri = self.config.neo4j_uri or os.getenv("NEO4J_URI", "")
        self.username = self.config.neo4j_username or os.getenv("NEO4J_USERNAME", "")
        self.password = self.config.neo4j_password or os.getenv("NEO4J_PASSWORD", "")
        self.database = self.config.neo4j_database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.timeout = float(self.config.neo4j_timeout or os.getenv("NEO4J_TIMEOUT", "10"))
        self.enabled = self.config.rag_graph_enabled

        self._driver: _AsyncDriverLike | None = driver
        self._session_factory: Any | None = session_factory
        self._owns_driver = driver is None
        self._connected = driver is not None or session_factory is not None

    async def __aenter__(self) -> Neo4jAdapter:
        """Open the adapter for use in an async context manager."""

        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close the owned driver when leaving an async context manager."""

        await self.close()

    @property
    def is_connected(self) -> bool:
        """Return whether a driver or session factory is ready for operations."""

        return self._connected and (self._driver is not None or self._session_factory is not None)

    async def connect(self) -> bool:
        """Open and verify a Neo4j connection without importing the driver at import time."""

        if not self.enabled:
            logger.info("Graph search disabled, skipping Neo4j connection")
            return False
        if self.is_connected:
            return True
        if self._session_factory is not None:
            self._connected = True
            return True
        try:
            self._driver = self._driver or self._create_driver()
            records = await self.query_cypher("RETURN 1 AS ok", {})
            self._connected = bool(records) or self._driver is not None
            logger.info("Connected to Neo4j at %s", _redacted_uri(self.uri))
            return self._connected
        except Exception as exc:
            logger.error("Failed to connect to Neo4j: %s", _safe_error(exc))
            await self.close()
            return False

    async def close(self) -> None:
        """Close the owned Neo4j driver idempotently."""

        driver = self._driver
        self._driver = None
        self._connected = False
        if driver is not None and self._owns_driver:
            await _maybe_await(driver.close())

    async def ensure_schema(self) -> bool:
        """Create tenant-aware node and relation indexes/constraints when supported."""

        try:
            for statement in _schema_statements():
                await self.query_cypher(statement, {})
            return True
        except Exception as exc:
            logger.error("Neo4j schema validation failed: %s", _safe_error(exc))
            return False

    async def query_cypher(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return records as dictionaries."""

        session = await self._open_session()
        try:
            result = await _maybe_await(session.run(_query_object(cypher), dict(params or {})))
            return await _records_from_result(result)
        finally:
            await _close_session(session)

    async def create_entity(self, entity: Entity, tenant_id: str | None = None) -> Entity | None:
        """Create or replace a tenant-scoped entity node."""

        target_tenant = _tenant_for_entity(entity, tenant_id)
        if not target_tenant:
            raise Neo4jAdapterError("entity writes require a non-empty tenant_id")
        records = await self._write_with_rollback(
            """
            MERGE (e:Entity {id: $id, tenant_id: $tenant_id})
            SET e.document_id = $document_id,
                e.entity_type = $entity_type,
                e.name = $name,
                e.canonical_name = $canonical_name,
                e.description = $description,
                e.metadata = $metadata,
                e.updated_at = datetime()
            RETURN e AS entity
            """,
            _entity_to_payload(entity, target_tenant),
        )
        return self._record_to_entity(records[0]) if records else entity

    async def get_entity(self, entity_id: str | UUID, tenant_id: str) -> Entity | None:
        """Read one entity by id within a tenant."""

        records = await self.query_cypher(
            """
            MATCH (e:Entity {id: $id, tenant_id: $tenant_id})
            RETURN e AS entity
            LIMIT 1
            """,
            {"id": str(entity_id), "tenant_id": tenant_id},
        )
        return self._record_to_entity(records[0]) if records else None

    async def update_entity(
        self,
        entity_id: str | UUID,
        tenant_id: str,
        updates: Mapping[str, Any],
    ) -> Entity | None:
        """Patch safe mutable fields on one tenant-scoped entity."""

        allowed = {key: value for key, value in updates.items() if key in _ENTITY_UPDATE_FIELDS}
        if not allowed:
            return await self.get_entity(entity_id, tenant_id)
        records = await self._write_with_rollback(
            """
            MATCH (e:Entity {id: $id, tenant_id: $tenant_id})
            SET e += $updates,
                e.updated_at = datetime()
            RETURN e AS entity
            """,
            {"id": str(entity_id), "tenant_id": tenant_id, "updates": dict(allowed)},
        )
        return self._record_to_entity(records[0]) if records else None

    async def delete_entity(self, entity_id: str | UUID, tenant_id: str) -> bool:
        """Delete one tenant-scoped entity and its local relations."""

        records = await self._write_with_rollback(
            """
            MATCH (e:Entity {id: $id, tenant_id: $tenant_id})
            WITH e, count(e) AS matched
            DETACH DELETE e
            RETURN matched AS deleted_count
            """,
            {"id": str(entity_id), "tenant_id": tenant_id},
        )
        return bool(records and int(records[0].get("deleted_count", 0)) > 0)

    async def create_relation(
        self, relation: Relation, tenant_id: str | None = None
    ) -> Relation | None:
        """Create or replace a tenant-scoped relation edge."""

        target_tenant = _tenant_for_relation(relation, tenant_id)
        if not target_tenant:
            raise Neo4jAdapterError("relation writes require a non-empty tenant_id")
        records = await self._write_with_rollback(
            """
            MERGE (subject:Entity {id: $subject_entity_id, tenant_id: $tenant_id})
            ON CREATE SET subject.name = $subject_entity_id, subject.canonical_name = $subject_entity_id,
                          subject.entity_type = 'CONCEPT', subject.metadata = {}
            MERGE (object:Entity {id: $object_entity_id, tenant_id: $tenant_id})
            ON CREATE SET object.name = $object_entity_id, object.canonical_name = $object_entity_id,
                          object.entity_type = 'CONCEPT', object.metadata = {}
            MERGE (subject)-[r:RELATION {id: $id, tenant_id: $tenant_id}]->(object)
            SET r.document_id = $document_id,
                r.relation_type = $relation_type,
                r.confidence = $confidence,
                r.source_parent_id = $source_parent_id,
                r.metadata = $metadata,
                r.updated_at = datetime()
            RETURN r AS relation, subject AS subject, object AS object
            """,
            _relation_to_payload(relation, target_tenant),
        )
        return self._record_to_relation(records[0]) if records else relation

    async def get_relation(self, relation_id: str | UUID, tenant_id: str) -> Relation | None:
        """Read one relation by id within a tenant."""

        records = await self.query_cypher(
            """
            MATCH (subject:Entity {tenant_id: $tenant_id})-[r:RELATION {id: $id, tenant_id: $tenant_id}]->(object:Entity {tenant_id: $tenant_id})
            RETURN r AS relation, subject AS subject, object AS object
            LIMIT 1
            """,
            {"id": str(relation_id), "tenant_id": tenant_id},
        )
        return self._record_to_relation(records[0]) if records else None

    async def update_relation(
        self,
        relation_id: str | UUID,
        tenant_id: str,
        updates: Mapping[str, Any],
    ) -> Relation | None:
        """Patch safe mutable fields on one tenant-scoped relation."""

        allowed = {key: value for key, value in updates.items() if key in _RELATION_UPDATE_FIELDS}
        if not allowed:
            return await self.get_relation(relation_id, tenant_id)
        records = await self._write_with_rollback(
            """
            MATCH (subject:Entity {tenant_id: $tenant_id})-[r:RELATION {id: $id, tenant_id: $tenant_id}]->(object:Entity {tenant_id: $tenant_id})
            SET r += $updates,
                r.updated_at = datetime()
            RETURN r AS relation, subject AS subject, object AS object
            """,
            {"id": str(relation_id), "tenant_id": tenant_id, "updates": dict(allowed)},
        )
        return self._record_to_relation(records[0]) if records else None

    async def delete_relation(self, relation_id: str | UUID, tenant_id: str) -> bool:
        """Delete one tenant-scoped relation."""

        records = await self._write_with_rollback(
            """
            MATCH ()-[r:RELATION {id: $id, tenant_id: $tenant_id}]->()
            WITH r, count(r) AS matched
            DELETE r
            RETURN matched AS deleted_count
            """,
            {"id": str(relation_id), "tenant_id": tenant_id},
        )
        return bool(records and int(records[0].get("deleted_count", 0)) > 0)

    async def traverse_relations(
        self,
        entity_id: str | UUID,
        tenant_id: str,
        hops: int = 2,
        limit: int = 50,
        min_confidence: float | None = None,
        require_provenance: bool = False,
    ) -> list[Relation]:
        """Return tenant-scoped relations reachable from an entity."""

        depth = _bounded_depth(hops)
        records = await self.query_cypher(
            """
            MATCH path = (start:Entity {id: $entity_id, tenant_id: $tenant_id})-[rels:RELATION*1..__DEPTH__]-(neighbor:Entity {tenant_id: $tenant_id})
            WHERE all(node IN nodes(path) WHERE node.tenant_id = $tenant_id)
              AND all(rel IN relationships(path) WHERE rel.tenant_id = $tenant_id)
              AND all(rel IN relationships(path) WHERE $min_confidence IS NULL OR coalesce(rel.confidence, 1.0) >= $min_confidence)
              AND ($require_provenance = false OR all(rel IN relationships(path) WHERE rel.document_id IS NOT NULL AND rel.source_parent_id IS NOT NULL))
            UNWIND relationships(path) AS r
            WITH DISTINCT r
            MATCH (subject:Entity {tenant_id: $tenant_id})-[r]->(object:Entity {tenant_id: $tenant_id})
            RETURN r AS relation, subject AS subject, object AS object
            ORDER BY coalesce(r.confidence, 1.0) DESC, r.id ASC
            LIMIT $limit
            """.replace("__DEPTH__", str(depth)),
            {
                "entity_id": str(entity_id),
                "tenant_id": tenant_id,
                "limit": limit,
                "min_confidence": min_confidence,
                "require_provenance": require_provenance,
            },
        )
        return [self._record_to_relation(record) for record in records]

    async def entity_neighborhood(
        self,
        entity_id: str,
        tenant_id: str,
        hops: int = 2,
        limit: int = 50,
    ) -> list[SearchResult]:
        """Get chunks connected to an entity via tenant-scoped graph traversal."""

        depth = _bounded_depth(hops)
        try:
            records = await self.query_cypher(
                """
                MATCH path = (e:Entity {id: $entity_id, tenant_id: $tenant_id})-[rels:RELATION*1..__DEPTH__]-(related:Entity {tenant_id: $tenant_id})
                WHERE all(node IN nodes(path) WHERE node.tenant_id = $tenant_id)
                  AND all(rel IN relationships(path) WHERE rel.tenant_id = $tenant_id)
                MATCH (related)-[:MENTIONED_IN {tenant_id: $tenant_id}]->(c:Chunk {tenant_id: $tenant_id})
                WITH DISTINCT c, length(path) AS distance
                RETURN c.id AS chunk_id, c.parent_id AS parent_id, c.document_id AS document_id,
                       c.text AS text, c.page AS page, c.modality AS modality,
                       1.0 / (1.0 + distance) AS graph_score
                ORDER BY graph_score DESC
                LIMIT $limit
                """.replace("__DEPTH__", str(depth)),
                {"entity_id": entity_id, "tenant_id": tenant_id, "limit": limit},
            )
            return [
                self._record_to_search_result(record, tenant_id=tenant_id) for record in records
            ]
        except Exception as exc:
            logger.error("Neo4j entity neighborhood query failed: %s", _safe_error(exc))
            return []

    async def entity_lookup(
        self,
        entity_name: str,
        tenant_id: str,
        entity_type: str | None = None,
        limit: int = 50,
    ) -> list[SearchResult]:
        """Find chunks that mention a tenant-scoped entity by name."""

        type_filter = "AND e.entity_type = $entity_type" if entity_type else ""
        query = f"""
        MATCH (e:Entity)
        WHERE e.tenant_id = $tenant_id
          AND (toLower(e.name) CONTAINS toLower($entity_name)
               OR toLower(e.canonical_name) CONTAINS toLower($entity_name))
          {type_filter}
        MATCH (e)-[:MENTIONED_IN {{tenant_id: $tenant_id}}]->(c:Chunk {{tenant_id: $tenant_id}})
        RETURN DISTINCT c.id AS chunk_id, c.parent_id AS parent_id, c.document_id AS document_id,
               c.text AS text, c.page AS page, c.modality AS modality, 1.0 AS graph_score
        LIMIT $limit
        """
        params: dict[str, Any] = {
            "entity_name": entity_name,
            "tenant_id": tenant_id,
            "limit": limit,
        }
        if entity_type:
            params["entity_type"] = entity_type
        try:
            records = await self.query_cypher(query, params)
            return [
                self._record_to_search_result(record, tenant_id=tenant_id) for record in records
            ]
        except Exception as exc:
            logger.error("Neo4j entity lookup query failed: %s", _safe_error(exc))
            return []

    async def relation_path(
        self,
        subject_name: str,
        object_name: str,
        tenant_id: str,
        max_hops: int = 4,
    ) -> list[SearchResult]:
        """Find chunks along a tenant-scoped path between two entities."""

        depth = _bounded_depth(max_hops)
        try:
            records = await self.query_cypher(
                """
                MATCH (s:Entity), (o:Entity)
                WHERE s.tenant_id = $tenant_id AND o.tenant_id = $tenant_id
                  AND (toLower(s.name) CONTAINS toLower($subject) OR toLower(s.canonical_name) CONTAINS toLower($subject))
                  AND (toLower(o.name) CONTAINS toLower($object) OR toLower(o.canonical_name) CONTAINS toLower($object))
                MATCH path = shortestPath((s)-[:RELATION*1..__DEPTH__]-(o))
                WHERE all(node IN nodes(path) WHERE node.tenant_id = $tenant_id)
                  AND all(rel IN relationships(path) WHERE rel.tenant_id = $tenant_id)
                UNWIND nodes(path) AS n
                MATCH (n)-[:MENTIONED_IN {tenant_id: $tenant_id}]->(c:Chunk {tenant_id: $tenant_id})
                RETURN DISTINCT c.id AS chunk_id, c.parent_id AS parent_id, c.document_id AS document_id,
                       c.text AS text, c.page AS page, c.modality AS modality, 1.0 AS graph_score
                """.replace("__DEPTH__", str(depth)),
                {"subject": subject_name, "object": object_name, "tenant_id": tenant_id},
            )
            return [
                self._record_to_search_result(record, tenant_id=tenant_id) for record in records
            ]
        except Exception as exc:
            logger.error("Neo4j relation path query failed: %s", _safe_error(exc))
            return []

    async def related_entities(
        self,
        entity_name: str,
        tenant_id: str,
        relation_type: str | None = None,
        limit: int = 20,
    ) -> list[Entity]:
        """Find entities related to a tenant-scoped entity."""

        type_filter = "AND r.relation_type = $relation_type" if relation_type else ""
        query = f"""
        MATCH (e:Entity {{tenant_id: $tenant_id}})-[r:RELATION {{tenant_id: $tenant_id}}]-(related:Entity {{tenant_id: $tenant_id}})
        WHERE (toLower(e.name) CONTAINS toLower($entity_name) OR toLower(e.canonical_name) CONTAINS toLower($entity_name))
          {type_filter}
        RETURN DISTINCT related AS entity, r.relation_type AS relation
        LIMIT $limit
        """
        params: dict[str, Any] = {
            "entity_name": entity_name,
            "tenant_id": tenant_id,
            "limit": limit,
        }
        if relation_type:
            params["relation_type"] = relation_type
        try:
            records = await self.query_cypher(query, params)
            return [self._record_to_entity(record) for record in records]
        except Exception as exc:
            logger.error("Neo4j related entities query failed: %s", _safe_error(exc))
            return []

    async def search_by_keywords_graph(
        self,
        keywords: list[str],
        tenant_id: str,
        limit: int = 50,
    ) -> list[SearchResult]:
        """Search chunks via parameterized tenant-scoped entity keyword matching."""

        normalized = [keyword for keyword in keywords if keyword]
        if not normalized:
            return []
        try:
            records = await self.query_cypher(
                """
                MATCH (e:Entity {tenant_id: $tenant_id})
                WHERE any(keyword IN $keywords WHERE toLower(e.name) CONTAINS toLower(keyword)
                   OR toLower(e.canonical_name) CONTAINS toLower(keyword))
                MATCH (e)-[:MENTIONED_IN {tenant_id: $tenant_id}]->(c:Chunk {tenant_id: $tenant_id})
                RETURN c.id AS chunk_id, c.parent_id AS parent_id, c.document_id AS document_id,
                       c.text AS text, c.page AS page, c.modality AS modality,
                       e.name AS entity_name, 1.0 AS graph_score
                LIMIT $limit
                """,
                {"tenant_id": tenant_id, "keywords": normalized, "limit": limit},
            )
            return _dedupe_search_results(
                [self._record_to_search_result(record, tenant_id=tenant_id) for record in records],
                limit,
            )
        except Exception as exc:
            logger.error("Neo4j keyword graph search failed: %s", _safe_error(exc))
            return []

    async def execute_query_plan_cypher(
        self,
        cypher_query: str,
        tenant_id: str,
        limit: int = 50,
    ) -> list[SearchResult]:
        """Execute a planner-generated Cypher query that explicitly accepts tenant_id."""

        if "$tenant_id" not in cypher_query:
            logger.warning("Rejected unscoped Neo4j query plan")
            return []
        query = cypher_query if "LIMIT" in cypher_query.upper() else f"{cypher_query}\nLIMIT $limit"
        try:
            records = await self.query_cypher(query, {"tenant_id": tenant_id, "limit": limit})
            return [
                self._record_to_search_result(record, tenant_id=tenant_id)
                for record in records
                if "chunk_id" in record or "c" in record
            ]
        except Exception as exc:
            logger.error("Neo4j query planner Cypher failed: %s", _safe_error(exc))
            return []

    async def _open_session(self) -> _AsyncSessionLike:
        if self._session_factory is not None:
            return cast(_AsyncSessionLike, await _maybe_await(self._session_factory()))
        if self._driver is None:
            self._driver = self._create_driver()
            self._connected = True
        try:
            return cast(_AsyncSessionLike, self._driver.session(database=self.database))
        except TypeError:
            return cast(_AsyncSessionLike, self._driver.session())

    def _create_driver(self) -> _AsyncDriverLike:
        if not self.uri:
            raise Neo4jAdapterError("Neo4j adapter requires configured NEO4J_URI")
        if not self.username or not self.password:
            raise Neo4jAdapterError("Neo4j adapter requires configured username and password")
        try:
            neo4j_module = importlib.import_module("neo4j")
            async_graph_database = neo4j_module.AsyncGraphDatabase
        except Exception as exc:
            raise Neo4jAdapterError("neo4j Python driver is not installed") from exc
        try:
            return cast(
                _AsyncDriverLike,
                async_graph_database.driver(
                    self.uri,
                    auth=(self.username, self.password),
                    connection_timeout=self.timeout,
                ),
            )
        except Exception as exc:
            raise Neo4jAdapterError(f"Neo4j driver creation failed: {_safe_error(exc)}") from exc

    async def _write_with_rollback(
        self, query: str, params: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        session = await self._open_session()
        transaction_factory = getattr(session, "begin_transaction", None)
        if transaction_factory is None:
            try:
                result = await _maybe_await(session.run(_query_object(query), dict(params)))
                return await _records_from_result(result)
            except Exception as exc:
                logger.error("Neo4j write failed: %s", _safe_error(exc))
                raise Neo4jAdapterError(f"Neo4j write failed: {_safe_error(exc)}") from exc
            finally:
                await _close_session(session)

        transaction = await _maybe_await(transaction_factory())
        try:
            result = await _maybe_await(transaction.run(_query_object(query), dict(params)))
            records = await _records_from_result(result)
            await _maybe_await(transaction.commit())
            return records
        except Exception as exc:
            rollback = getattr(transaction, "rollback", None)
            if rollback is not None:
                await _maybe_await(rollback())
            logger.error("Neo4j write rolled back: %s", _safe_error(exc))
            raise Neo4jAdapterError(f"Neo4j write failed: {_safe_error(exc)}") from exc
        finally:
            await _close_session(session)

    def _record_to_search_result(
        self, record: Mapping[str, Any], *, tenant_id: str = ""
    ) -> SearchResult:
        data = _graph_object_data(record.get("c", record))
        modality_value = data.get("modality", record.get("modality", "text"))
        modality = (
            Modality(modality_value)
            if isinstance(modality_value, str) and modality_value in [m.value for m in Modality]
            else Modality.TEXT
        )
        return SearchResult(
            chunk_id=self._record_uuid(data, "chunk_id", fallback_key="id"),
            parent_id=self._record_uuid(data, "parent_id"),
            document_id=self._record_uuid(data, "document_id"),
            text=str(data.get("text") or record.get("text") or ""),
            page=data.get("page", record.get("page")),
            modality=modality,
            graph_score=float(data.get("graph_score", record.get("graph_score", 1.0)) or 1.0),
            source_channel=SearchChannel.GRAPH,
            metadata={"tenant_id": tenant_id, "provider": "neo4j"}
            if tenant_id
            else {"provider": "neo4j"},
        )

    def _record_to_entity(self, record: Mapping[str, Any]) -> Entity:
        data = _graph_object_data(record.get("entity", record.get("e", record)))
        entity_type_str = str(data.get("entity_type", "CONCEPT"))
        metadata = dict(data.get("metadata") or {})
        try:
            entity_type = EntityType(entity_type_str)
        except ValueError:
            entity_type = EntityType.CONCEPT
            metadata.setdefault("raw_entity_type", entity_type_str)
            metadata.setdefault("canonical_label", entity_type_str)
            metadata.setdefault("normalization_reason", "dynamic_label_not_static_enum")
        provenance = _provenance_from_read_metadata(
            metadata, default_confidence=metadata.get("confidence")
        )
        if provenance is not None:
            metadata.setdefault("provenance", provenance.to_metadata())
        return Entity(
            id=self._record_uuid(data, "id"),
            tenant_id=str(data.get("tenant_id", "")),
            document_id=_optional_uuid(data.get("document_id")),
            name=str(data.get("name", "")),
            canonical_name=str(data.get("canonical_name") or data.get("name") or ""),
            entity_type=entity_type,
            description=cast(str | None, data.get("description")),
            metadata=metadata,
        )

    def _record_to_relation(self, record: Mapping[str, Any]) -> Relation:
        data = _graph_object_data(record.get("relation", record.get("r", record)))
        subject = _graph_object_data(record.get("subject", {}))
        object_node = _graph_object_data(record.get("object", {}))
        relation_type_str = str(data.get("relation_type", "RELATED_TO"))
        metadata = dict(data.get("metadata") or {})
        try:
            relation_type = RelationType(relation_type_str)
        except ValueError:
            relation_type = RelationType.RELATED_TO
            metadata.setdefault("raw_relation_type", relation_type_str)
            metadata.setdefault("canonical_label", relation_type_str)
            metadata.setdefault("normalization_reason", "dynamic_label_not_static_enum")
        provenance = _provenance_from_read_metadata(
            metadata, default_confidence=float(data.get("confidence", 1.0) or 1.0)
        )
        if provenance is not None:
            metadata.setdefault("provenance", provenance.to_metadata())
        return Relation(
            id=self._record_uuid(data, "id"),
            tenant_id=str(data.get("tenant_id", "")),
            document_id=_optional_uuid(data.get("document_id")),
            relation_type=relation_type,
            subject_entity_id=self._record_uuid(
                subject or data, "subject_entity_id", fallback_key="id"
            ),
            object_entity_id=self._record_uuid(
                object_node or data, "object_entity_id", fallback_key="id"
            ),
            confidence=float(data.get("confidence", 1.0) or 1.0),
            source_parent_id=_optional_uuid(data.get("source_parent_id")),
            metadata=metadata,
        )

    def _record_uuid(
        self, record: Mapping[str, Any], key: str, *, fallback_key: str | None = None
    ) -> UUID:
        value = record.get(key)
        if value is None and fallback_key is not None:
            value = record.get(fallback_key)
        return _coerce_uuid(value)


_ENTITY_UPDATE_FIELDS = {"name", "canonical_name", "description", "entity_type", "metadata"}
_RELATION_UPDATE_FIELDS = {
    "relation_type",
    "confidence",
    "document_id",
    "source_parent_id",
    "metadata",
}


def _schema_statements() -> tuple[str, ...]:
    return (
        "CREATE CONSTRAINT entity_tenant_id IF NOT EXISTS FOR (e:Entity) REQUIRE (e.tenant_id, e.id) IS UNIQUE",
        "CREATE CONSTRAINT relation_tenant_id IF NOT EXISTS FOR ()-[r:RELATION]-() REQUIRE (r.tenant_id, r.id) IS UNIQUE",
        "CREATE INDEX entity_tenant_name IF NOT EXISTS FOR (e:Entity) ON (e.tenant_id, e.name)",
        "CREATE INDEX relation_tenant_document IF NOT EXISTS FOR ()-[r:RELATION]-() ON (r.tenant_id, r.document_id)",
    )


def _entity_to_payload(entity: Entity, tenant_id: str) -> dict[str, Any]:
    metadata = _provenance_metadata(
        getattr(entity, "provenance", None), entity.metadata, entity_type="entity"
    )
    return {
        "id": str(entity.id),
        "tenant_id": tenant_id,
        "document_id": str(entity.document_id) if entity.document_id else None,
        "entity_type": entity.entity_type.value
        if hasattr(entity.entity_type, "value")
        else str(entity.entity_type),
        "name": entity.name,
        "canonical_name": entity.canonical_name or entity.name,
        "description": entity.description,
        "metadata": metadata,
    }


def _relation_to_payload(relation: Relation, tenant_id: str) -> dict[str, Any]:
    metadata = _provenance_metadata(
        getattr(relation, "provenance", None),
        relation.metadata,
        default_confidence=relation.confidence,
        entity_type="relation",
    )
    return {
        "id": str(relation.id),
        "tenant_id": tenant_id,
        "document_id": str(relation.document_id) if relation.document_id else None,
        "relation_type": relation.relation_type.value
        if hasattr(relation.relation_type, "value")
        else str(relation.relation_type),
        "subject_entity_id": str(relation.subject_entity_id),
        "object_entity_id": str(relation.object_entity_id),
        "confidence": relation.confidence,
        "source_parent_id": str(relation.source_parent_id) if relation.source_parent_id else None,
        "metadata": metadata,
    }


def _provenance_metadata(
    provenance: TripleProvenance | None,
    metadata: Mapping[str, Any],
    *,
    entity_type: str,
    default_confidence: float | None = None,
) -> dict[str, Any]:
    values = dict(metadata)
    if provenance is not None:
        return values | provenance.to_metadata()
    try:
        return (
            TripleProvenance.from_metadata(
                values, default_confidence=default_confidence
            ).to_metadata()
            | values
        )
    except ValueError as exc:
        raise Neo4jAdapterError(f"{entity_type} graph writes require provenance metadata") from exc


def _provenance_from_read_metadata(
    metadata: dict[str, Any], *, default_confidence: float | None = None
) -> TripleProvenance | None:
    try:
        return TripleProvenance.from_metadata(metadata, default_confidence=default_confidence)
    except ValueError:
        metadata.setdefault("provenance_status", "missing_or_malformed")
        return None


def _tenant_for_entity(entity: Entity, tenant_id: str | None) -> str:
    if tenant_id and entity.tenant_id and tenant_id != entity.tenant_id:
        raise Neo4jAdapterError("entity tenant_id does not match explicit tenant scope")
    return tenant_id or entity.tenant_id


def _tenant_for_relation(relation: Relation, tenant_id: str | None) -> str:
    if tenant_id and relation.tenant_id and tenant_id != relation.tenant_id:
        raise Neo4jAdapterError("relation tenant_id does not match explicit tenant scope")
    return tenant_id or relation.tenant_id


def _bounded_depth(value: int) -> int:
    return min(max(int(value), 1), 5)


def _dedupe_search_results(results: list[SearchResult], limit: int) -> list[SearchResult]:
    deduped: dict[UUID, SearchResult] = {}
    for result in results:
        existing = deduped.get(result.chunk_id)
        if existing is None:
            deduped[result.chunk_id] = result
            continue
        existing.graph_score += result.graph_score
    return sorted(deduped.values(), key=lambda item: item.graph_score, reverse=True)[:limit]


def _graph_object_data(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    data = getattr(value, "data", None)
    if callable(data):
        raw = data()
        if isinstance(raw, Mapping):
            return dict(raw)
    if hasattr(value, "_properties"):
        return dict(value._properties)
    if hasattr(value, "__dict__"):
        return {str(key): item for key, item in vars(value).items() if not str(key).startswith("_")}
    return {key: getattr(value, key) for key in dir(value) if _safe_public_attr(value, key)}


def _safe_public_attr(value: Any, key: str) -> bool:
    if key.startswith("_"):
        return False
    try:
        return not callable(getattr(value, key))
    except Exception:
        return False


def _coerce_uuid(value: Any) -> UUID:
    if isinstance(value, UUID):
        return value
    if isinstance(value, str) and value:
        try:
            return UUID(value)
        except ValueError:
            logger.warning("Invalid UUID value from Neo4j: %s", value)
    return uuid4()


def _optional_uuid(value: Any) -> UUID | None:
    if value in {None, ""}:
        return None
    return _coerce_uuid(value)


def _query_object(cypher: str) -> object:
    try:
        neo4j_module = importlib.import_module("neo4j")
        query_class = neo4j_module.Query
    except Exception:
        return cypher
    return query_class(cypher)


async def _records_from_result(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, tuple):
        first = result[0]
        if isinstance(first, list):
            return [dict(record) for record in first]
    data = getattr(result, "data", None)
    if callable(data):
        return [dict(record) for record in await _maybe_await(data())]
    if isinstance(result, list):
        return [dict(record) for record in result]
    single = getattr(result, "single", None)
    if callable(single):
        record = await _maybe_await(single())
        return [dict(record)] if record else []
    return []


async def _close_session(session: _AsyncSessionLike) -> None:
    close = getattr(session, "close", None)
    if close is not None:
        await _maybe_await(close())


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _safe_error(exc: BaseException) -> str:
    text = str(exc) or exc.__class__.__name__
    for secret in (os.getenv("NEO4J_PASSWORD", ""),):
        if secret:
            text = text.replace(secret, "[redacted]")
    text = text.replace("password", "credential")
    return re.sub(r"(credential\s+)(\S+)", r"\1[redacted]", text, flags=re.IGNORECASE)


def _redacted_uri(uri: str) -> str:
    return re.sub(r"(://[^:/@]+:)([^@]+)(@)", r"\1[redacted]\3", uri)


__all__ = ["Neo4jAdapter", "Neo4jAdapterError"]
