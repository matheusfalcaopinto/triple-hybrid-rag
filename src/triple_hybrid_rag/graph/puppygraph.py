"""
PuppyGraph Client for Triple-Hybrid-RAG

Native Cypher queries via Bolt protocol (Neo4j compatible).
This replaces the SQL fallback from the original voice-agent implementation.

PuppyGraph provides a graph layer over PostgreSQL, exposing:
- Bolt protocol on port 7697 (configurable)
- Full Cypher query support
- Real-time sync with PostgreSQL tables
"""

import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, cast
from uuid import UUID

from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncSession
from neo4j.exceptions import AuthError, ServiceUnavailable

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.graph.backends import (
    GraphBackendError,
)
from triple_hybrid_rag.graph.backends import (
    _declared_evidence_links as _backend_declared_evidence_links,
)
from triple_hybrid_rag.graph.backends import (
    _matching_source_identifier as _backend_matching_source_identifier,
)
from triple_hybrid_rag.graph.backends import (
    _source_identifier_sequence as _backend_source_identifier_sequence,
)
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import (
    Entity,
    Modality,
    Relation,
    RelationType,
    SearchChannel,
    SearchResult,
)

logger = logging.getLogger(__name__)


class PuppyGraphError(RuntimeError):
    """Raised when PuppyGraph cannot complete a tenant-scoped operation."""


class _RelationWriteNoTargetError(RuntimeError):
    """Internal signal that rolls back relation writes while preserving public None."""


class CanonicalGraphWriter(Protocol):
    """Canonical PostgreSQL graph mutation surface used by PuppyGraph wrappers."""

    async def create_entity(self, entity: Entity) -> Entity | None: ...

    async def update_entity(
        self, entity_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Entity | None: ...

    async def delete_entity(self, entity_id: UUID, tenant_id: str) -> bool: ...

    async def create_relation(self, relation: Relation) -> Relation | None: ...

    async def update_relation(
        self, relation_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Relation | None: ...

    async def delete_relation(self, relation_id: UUID, tenant_id: str) -> bool: ...


class PostgresCanonicalGraphWriter:
    """Write graph mutations to the canonical PostgreSQL tables."""

    def __init__(
        self,
        pool: Any,
        *,
        event_store: Any | None = None,
        cascade_service: Any | None = None,
        cascade_repository: Any | None = None,
        investigation_queue: Any | None = None,
    ) -> None:
        self.pool = pool
        raw_pool = pool.raw_pool if isinstance(pool, TenantScopedPool) else pool
        if event_store is None:
            from triple_hybrid_rag.graph.event_sourcing import AuditEventGraphEventStore

            event_store = AuditEventGraphEventStore(raw_pool)
        if cascade_repository is None:
            from triple_hybrid_rag.graph.cascade_reeval import (
                AuditCascadeReevaluationRepository,
            )

            cascade_repository = AuditCascadeReevaluationRepository(raw_pool)
        if investigation_queue is None:
            from triple_hybrid_rag.graph.investigation_queue import (
                AsyncAuditInvestigationQueue,
            )

            investigation_queue = AsyncAuditInvestigationQueue(raw_pool)
        self.event_store = event_store
        self.cascade_service = cascade_service
        self.cascade_repository = cascade_repository
        self.investigation_queue = investigation_queue

    def bind_pool(self, pool: Any) -> "PostgresCanonicalGraphWriter":
        """Return a writer using an already tenant-bound pool/connection facade."""

        return type(self)(
            pool,
            event_store=self.event_store,
            cascade_service=self.cascade_service,
            cascade_repository=self.cascade_repository,
            investigation_queue=self.investigation_queue,
        )

    def bind_connection(self, connection: Any) -> "PostgresCanonicalGraphWriter":
        """Return a writer using root's public ConnectionBoundPool facade."""

        from triple_hybrid_rag.tenant import ConnectionBoundPool

        return self.bind_pool(ConnectionBoundPool(connection))

    def _tenant_pool(self, tenant_id: str) -> TenantScopedPool:
        if isinstance(self.pool, TenantScopedPool):
            return self.pool.for_tenant(tenant_id)
        return TenantScopedPool(self.pool, tenant_id)

    async def create_entity(self, entity: Entity) -> Entity | None:
        payload = _entity_to_payload(entity)
        async with self._tenant_pool(entity.tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO rag_entities (
                    id, tenant_id, document_id, entity_type, name, canonical_name,
                    description, metadata
                ) VALUES ($1::uuid, $2, $3::uuid, $4, $5, $6, $7, $8::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    entity_type = EXCLUDED.entity_type,
                    name = EXCLUDED.name,
                    canonical_name = EXCLUDED.canonical_name,
                    description = COALESCE(EXCLUDED.description, rag_entities.description),
                    metadata = COALESCE(rag_entities.metadata, '{}'::jsonb) || EXCLUDED.metadata
                WHERE rag_entities.tenant_id = EXCLUDED.tenant_id
                RETURNING id, tenant_id, document_id, entity_type, name, canonical_name,
                          description, metadata
                """,
                payload["id"],
                payload["tenant_id"],
                payload["document_id"],
                payload["entity_type"],
                payload["name"],
                payload["canonical_name"] or payload["name"],
                payload["description"],
                json.dumps(payload["metadata"]),
            )
        return _entity_from_record(row)

    async def update_entity(
        self, entity_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Entity | None:
        allowed = {
            key: value
            for key, value in dict(updates).items()
            if key in {"entity_type", "name", "canonical_name", "description", "metadata"}
        }
        if not allowed:
            return await self._get_entity(entity_id, tenant_id)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE rag_entities
                SET entity_type = COALESCE($3, entity_type),
                    name = COALESCE($4, name),
                    canonical_name = COALESCE($5, canonical_name),
                    description = COALESCE($6, description),
                    metadata = COALESCE(metadata, '{}'::jsonb) || COALESCE($7::jsonb, '{}'::jsonb)
                WHERE tenant_id = $1 AND id = $2::uuid
                RETURNING id, tenant_id, document_id, entity_type, name, canonical_name,
                          description, metadata
                """,
                tenant_id,
                str(entity_id),
                allowed.get("entity_type"),
                allowed.get("name"),
                allowed.get("canonical_name"),
                allowed.get("description"),
                json.dumps(allowed.get("metadata"))
                if allowed.get("metadata") is not None
                else None,
            )
        return _entity_from_record(row)

    async def delete_entity(self, entity_id: UUID, tenant_id: str) -> bool:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            result = await conn.execute(
                "DELETE FROM rag_entities WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                str(entity_id),
            )
        return str(result).endswith(" 1")

    async def create_relation(self, relation: Relation) -> Relation | None:
        try:
            return await self._create_relation(relation)
        except _RelationWriteNoTargetError:
            return None

    async def _create_relation(self, relation: Relation) -> Relation | None:
        payload = _relation_to_payload(relation, relation.tenant_id)
        async with self._tenant_pool(relation.tenant_id).acquire() as conn:
            async with _relation_write_transaction(conn):
                await _validate_relation_payload_references(conn, payload, materialize=True)
                await self._ensure_relation_entity(
                    conn, relation.tenant_id, relation.subject_entity_id
                )
                await self._ensure_relation_entity(
                    conn, relation.tenant_id, relation.object_entity_id
                )
                row = await conn.fetchrow(
                    """
                    INSERT INTO rag_relations (
                        id, tenant_id, document_id, relation_type, subject_entity_id,
                        object_entity_id, confidence, source_parent_id, metadata
                    ) VALUES ($1::uuid, $2, $3::uuid, $4, $5::uuid, $6::uuid, $7, $8::uuid, $9::jsonb)
                    ON CONFLICT (id) DO NOTHING
                    RETURNING id, tenant_id, document_id, relation_type, subject_entity_id,
                              object_entity_id, confidence, source_parent_id, metadata
                    """,
                    payload["id"],
                    payload["tenant_id"],
                    payload["document_id"],
                    payload["relation_type"],
                    payload["subject_entity_id"],
                    payload["object_entity_id"],
                    payload["confidence"],
                    payload["source_parent_id"],
                    json.dumps(payload["metadata"]),
                )
                if row is None:
                    existing_row = await _fetch_relation_for_update(
                        conn, tenant_id=payload["tenant_id"], relation_id=payload["id"]
                    )
                    if existing_row is None:
                        raise _RelationWriteNoTargetError
                    payload = _relation_payload_with_existing_metadata(payload, existing_row)
                    await _validate_relation_payload_references(conn, payload, materialize=False)
                    row = await _update_existing_relation_from_payload(conn, payload)
                created = _relation_from_record({"relation": row})
                if created is not None:
                    created.created_at = relation.created_at
                    await self._after_relation_written(created, conn=conn, operation="create")
                return created

    async def _after_relation_written(
        self,
        relation: Relation,
        *,
        conn: Any | None = None,
        operation: str = "create",
    ) -> None:
        event_store = _bind_connection(self.event_store, conn)
        cascade_repository = _bind_connection(self.cascade_repository, conn)
        investigation_queue = _bind_connection(self.investigation_queue, conn)
        events = _relation_lifecycle_events(relation, operation=operation)
        for event in events:
            if event_store is not None:
                await event_store.append_event(event)
            if self.cascade_service is not None and cascade_repository is not None:
                records = self.cascade_service.reevaluate_from_fact_update(
                    tenant_id=event.tenant_id,
                    fact_id=event.fact_id,
                    event_id=event.event_id,
                    occurred_at=event.occurred_at,
                    base_confidence=event.confidence,
                    metadata={
                        "source": "canonical_graph_writer",
                        "event_type": event.event_type.value,
                        "operation": operation,
                    },
                )
                if records:
                    await cascade_repository.put_records(records)
        if (
            operation != "delete"
            and _relation_requests_investigation(relation)
            and investigation_queue is not None
        ):
            from triple_hybrid_rag.graph.investigation_queue import InvestigationTopic

            metadata = dict(relation.metadata)
            topic = InvestigationTopic(
                tenant_id=relation.tenant_id,
                topic=_relation_topic_text(relation),
                contradiction_count=_positive_int(metadata.get("contradiction_count"), default=1),
                source_credibility_gap=_non_negative_float(
                    metadata.get("source_credibility_gap"), default=1.0
                ),
                metadata={
                    "relation_id": str(relation.id),
                    "evidence_ids": _metadata_list(metadata.get("evidence_ids")),
                    "keep_both": bool(metadata.get("keep_both")),
                    "source": metadata.get("source") or metadata.get("chunk_id") or "",
                },
            )
            await investigation_queue.enqueue_topic(topic, now=events[0].occurred_at)

    async def update_relation(
        self, relation_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Relation | None:
        allowed = {
            key: value
            for key, value in dict(updates).items()
            if key in {"relation_type", "confidence", "source_parent_id", "metadata"}
        }
        if not allowed:
            return await self._get_relation(relation_id, tenant_id)
        relation_type_value = allowed.get("relation_type")
        if isinstance(relation_type_value, RelationType):
            relation_type_value = relation_type_value.value
        elif relation_type_value is not None:
            relation_type_value = str(relation_type_value)
        metadata_update = allowed.get("metadata")
        if metadata_update is not None:
            metadata_update = _validated_relation_metadata(
                dict(metadata_update),
                relation_id=relation_id,
                tenant_id=tenant_id,
                strict_evidence_owner=False,
            )
            metadata_update.setdefault("graph_lifecycle_updated_at", datetime.now(UTC).isoformat())
        source_parent_update = allowed.get("source_parent_id")
        if source_parent_update is not None:
            source_parent_update = _required_storage_uuid(
                source_parent_update, field_name="source_parent_id"
            )
        try:
            return await self._update_relation(
                relation_id,
                tenant_id,
                allowed,
                relation_type_value,
                metadata_update,
                source_parent_update,
            )
        except _RelationWriteNoTargetError:
            return None

    async def _update_relation(
        self,
        relation_id: UUID,
        tenant_id: str,
        allowed: Mapping[str, Any],
        relation_type_value: str | None,
        metadata_update: Mapping[str, Any] | None,
        source_parent_update: str | None,
    ) -> Relation | None:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            async with _relation_write_transaction(conn):
                if metadata_update is not None:
                    incoming_payload = {
                        "id": str(relation_id),
                        "tenant_id": tenant_id,
                        "document_id": _uuid_string_or_none(metadata_update.get("document_id")),
                        "source_parent_id": source_parent_update,
                        "metadata": metadata_update,
                    }
                    await _validate_relation_payload_references(
                        conn,
                        incoming_payload,
                        materialize=True,
                    )
                existing_row = await _fetch_relation_for_update(
                    conn, tenant_id=tenant_id, relation_id=str(relation_id)
                )
                if existing_row is None:
                    raise _RelationWriteNoTargetError
                existing_metadata = _metadata_dict(_row_get(existing_row, "metadata"))
                incoming_metadata = dict(metadata_update) if metadata_update else {}
                merged_metadata = _merge_relation_provenance_metadata(
                    existing_metadata, incoming_metadata
                )
                existing_document_id = _uuid_string_or_none(_row_get(existing_row, "document_id"))
                final_document_id = _merged_relation_document_id(
                    incoming_metadata=incoming_metadata,
                    merged_metadata=merged_metadata,
                    existing_document_id=existing_document_id,
                )
                final_source_parent_id = _merged_relation_source_parent_id(
                    source_parent_update=source_parent_update,
                    merged_metadata=merged_metadata,
                    existing_source_parent_id=_uuid_string_or_none(
                        _row_get(existing_row, "source_parent_id")
                    ),
                    preserve_existing=final_document_id == existing_document_id,
                )
                if final_document_id is None and existing_document_id is not None:
                    merged_metadata.pop("document_id", None)
                    merged_metadata.pop("source_parent_id", None)
                    final_source_parent_id = None
                merged_metadata = _validated_relation_metadata(
                    merged_metadata,
                    relation_id=relation_id,
                    tenant_id=tenant_id,
                    document_id=final_document_id,
                    source_parent_id=final_source_parent_id,
                    strict_evidence_owner=False,
                )
                payload = {
                    "id": str(relation_id),
                    "tenant_id": tenant_id,
                    "document_id": final_document_id,
                    "source_parent_id": final_source_parent_id,
                    "metadata": merged_metadata,
                }
                await _validate_relation_payload_references(
                    conn,
                    payload,
                    materialize=False,
                )
                row = await conn.fetchrow(
                    """
                    UPDATE rag_relations
                    SET relation_type = COALESCE($3, relation_type),
                        confidence = COALESCE($4, confidence),
                        document_id = $5::uuid,
                        source_parent_id = $6::uuid,
                        metadata = $7::jsonb
                    WHERE tenant_id = $1 AND id = $2::uuid
                    RETURNING id, tenant_id, document_id, relation_type, subject_entity_id,
                              object_entity_id, confidence, source_parent_id, metadata
                    """,
                    tenant_id,
                    str(relation_id),
                    relation_type_value,
                    allowed.get("confidence"),
                    final_document_id,
                    final_source_parent_id,
                    json.dumps(merged_metadata),
                )
                updated = _relation_from_record({"relation": row})
                if updated is not None:
                    await self._after_relation_written(updated, conn=conn, operation="update")
                return updated

    async def delete_relation(self, relation_id: UUID, tenant_id: str) -> bool:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, tenant_id, document_id, relation_type, subject_entity_id,
                       object_entity_id, confidence, source_parent_id, metadata
                FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                FOR UPDATE
                """,
                tenant_id,
                str(relation_id),
            )
            relation = _relation_from_record({"relation": row})
            if relation is None:
                return False
            relation.metadata.setdefault(
                "graph_lifecycle_deleted_at", datetime.now(UTC).isoformat()
            )
            await self._after_relation_written(relation, conn=conn, operation="delete")
            result = await conn.execute(
                "DELETE FROM rag_relations WHERE tenant_id = $1 AND id = $2::uuid",
                tenant_id,
                str(relation_id),
            )
            return str(result).endswith(" 1")

    async def _get_entity(self, entity_id: UUID, tenant_id: str) -> Entity | None:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, tenant_id, document_id, entity_type, name, canonical_name,
                       description, metadata
                FROM rag_entities
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                str(entity_id),
            )
        return _entity_from_record(row)

    async def _get_relation(self, relation_id: UUID, tenant_id: str) -> Relation | None:
        async with self._tenant_pool(tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, tenant_id, document_id, relation_type, subject_entity_id,
                       object_entity_id, confidence, source_parent_id, metadata
                FROM rag_relations
                WHERE tenant_id = $1
                  AND id = $2::uuid
                  AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
                """,
                tenant_id,
                str(relation_id),
            )
        return _relation_from_record({"relation": row})

    @staticmethod
    async def _ensure_relation_entity(conn: Any, tenant_id: str, entity_id: UUID) -> None:
        await conn.execute(
            """
            INSERT INTO rag_entities (id, tenant_id, entity_type, name, canonical_name, metadata)
            VALUES ($1::uuid, $2, 'CONCEPT', $3, $3, $4::jsonb)
            ON CONFLICT (id) DO NOTHING
            """,
            str(entity_id),
            tenant_id,
            str(entity_id),
            json.dumps({"source": "puppygraph-canonical-writer", "placeholder": True}),
        )


class PuppyGraphClient:
    """
    Native PuppyGraph client using Bolt/Cypher protocol.

    PuppyGraph is a graph database that reads from PostgreSQL tables
    and exposes them as a property graph via Bolt protocol.

    This client provides:
    - Entity neighborhood traversal
    - Relation path finding
    - Chunk retrieval via graph connections
    - Full Cypher query support
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        session_factory: Callable[[], Any] | None = None,
        canonical_writer: CanonicalGraphWriter | None = None,
    ):
        """Initialize the PuppyGraph client."""
        self.config = config or get_settings()
        self.bolt_url = self.config.puppygraph_bolt_url
        self.username = self.config.puppygraph_username
        self.password = self.config.puppygraph_password
        self.timeout = self.config.puppygraph_timeout
        self.enabled = self.config.rag_graph_enabled
        self._session_factory = session_factory
        self._canonical_writer = canonical_writer

        self._driver: AsyncDriver | None = None
        self._connected = False

    async def connect(self) -> bool:
        """
        Connect to PuppyGraph via Bolt protocol.

        Returns:
            True if connection successful, False otherwise
        """
        if not self.enabled:
            logger.info("Graph search disabled, skipping PuppyGraph connection")
            return False
        if self._session_factory is not None:
            self._connected = True
            return True

        try:
            self._driver = AsyncGraphDatabase.driver(
                self.bolt_url,
                auth=(self.username, self.password),
                connection_timeout=self.timeout,
            )

            # Verify connection
            async with self._driver.session() as session:
                result = await session.run("RETURN 1 AS test")
                await result.single()

            self._connected = True
            logger.info(f"Connected to PuppyGraph at {self.bolt_url}")
            return True

        except (ServiceUnavailable, AuthError) as e:
            logger.error(f"Failed to connect to PuppyGraph: {e}")
            self._connected = False
            return False
        except Exception as e:
            logger.error(f"PuppyGraph connection error: {e}")
            self._connected = False
            return False

    def set_canonical_writer(self, writer: CanonicalGraphWriter | None) -> None:
        """Install or clear the canonical PostgreSQL mutation writer."""
        self._canonical_writer = writer

    async def close(self):
        """Close the PuppyGraph connection."""
        if self._driver:
            await self._driver.close()
            self._driver = None
            self._connected = False

    @property
    def is_connected(self) -> bool:
        """Check if connected to PuppyGraph."""
        return self._connected and self._driver is not None

    async def _get_session(self) -> Any:
        """Get a session, connecting if necessary."""
        if self._session_factory is not None:
            return self._session_factory()
        if not self.is_connected:
            connected = await self.connect()
            if not connected:
                raise ConnectionError("Cannot connect to PuppyGraph")

        driver = self._driver
        if driver is None:
            raise ConnectionError("Cannot connect to PuppyGraph")
        session: AsyncSession = driver.session()
        return session

    async def query_cypher(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Execute a Cypher query and return results.

        Args:
            cypher: Cypher query string
            params: Query parameters

        Returns:
            List of result records as dictionaries
        """
        params = params or {}

        async with await self._get_session() as session:
            result = await session.run(cypher, params)
            records = await result.data()
            return cast(list[dict[str, Any]], records)

    async def create_entity(self, entity: Entity) -> Entity | None:
        return await self._require_canonical_writer().create_entity(entity)

    async def get_entity(self, entity_id: UUID, tenant_id: str) -> Entity | None:
        record = await self._read_one(
            """
            MATCH (e:Entity {tenant_id: $tenant_id, id: $id})
            RETURN e AS entity
            """,
            {"tenant_id": tenant_id, "id": str(entity_id)},
        )
        return _entity_from_record(record.get("entity") if record else None)

    async def update_entity(
        self, entity_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Entity | None:
        return await self._require_canonical_writer().update_entity(entity_id, tenant_id, updates)

    async def delete_entity(self, entity_id: UUID, tenant_id: str) -> bool:
        return await self._require_canonical_writer().delete_entity(entity_id, tenant_id)

    async def create_relation(self, relation: Relation) -> Relation | None:
        return await self._require_canonical_writer().create_relation(relation)

    async def get_relation(self, relation_id: UUID, tenant_id: str) -> Relation | None:
        record = await self._read_one(
            """
            MATCH (subject:Entity)-[r {tenant_id: $tenant_id, id: $id}]->(object:Entity)
            RETURN r AS relation, subject AS subject, object AS object
            LIMIT 1
            """,
            {"tenant_id": tenant_id, "id": str(relation_id)},
        )
        return _relation_from_record(record)

    async def update_relation(
        self, relation_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Relation | None:
        return await self._require_canonical_writer().update_relation(
            relation_id, tenant_id, updates
        )

    async def delete_relation(self, relation_id: UUID, tenant_id: str) -> bool:
        return await self._require_canonical_writer().delete_relation(relation_id, tenant_id)

    def _require_canonical_writer(self) -> CanonicalGraphWriter:
        if self._canonical_writer is None:
            raise PuppyGraphError(
                "PuppyGraph mutations require an injected canonical PostgreSQL writer"
            )
        return self._canonical_writer

    async def traverse_relations(
        self, entity_id: UUID, tenant_id: str, *, hops: int = 2, limit: int = 50
    ) -> list[Relation]:
        query = """
        MATCH path = (node:Entity)-[*1..{hops}]-(related:Entity)
        WHERE node.tenant_id = $tenant_id
          AND node.id = $entity_id
        UNWIND relationships(path) AS r
        WITH DISTINCT r AS rel, node
        WHERE rel.tenant_id = $tenant_id
        RETURN rel AS relation, startNode(rel) AS subject, endNode(rel) AS object
        LIMIT $limit
        """.replace("{hops}", str(max(1, hops)))
        records = await self._read_many(
            query,
            {"tenant_id": tenant_id, "entity_id": str(entity_id), "limit": limit},
        )
        return [
            relation
            for record in records
            if (relation := _relation_from_record(record)) is not None
        ]

    async def _read_one(self, query: str, params: Mapping[str, Any]) -> dict[str, Any] | None:
        records = await self._read_many(query, params)
        return records[0] if records else None

    async def _read_many(self, query: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        session = await self._get_session()
        try:
            result = await session.run(query, dict(params))
            return cast(list[dict[str, Any]], await result.data())
        except Exception as exc:
            raise PuppyGraphError(_safe_error(exc)) from exc
        finally:
            close = getattr(session, "close", None)
            if close is not None and self._session_factory is not None:
                await close()

    async def _write_one(self, query: str, params: Mapping[str, Any]) -> dict[str, Any] | None:
        session = await self._get_session()
        tx = await session.begin_transaction()
        try:
            result = await tx.run(query, dict(params))
            rows = await result.data()
            await tx.commit()
            return rows[0] if rows else None
        except Exception as exc:
            await tx.rollback()
            message = _safe_error(exc)
            logger.error("PuppyGraph write failed: %s", message)
            raise PuppyGraphError(message) from exc
        finally:
            close = getattr(session, "close", None)
            if close is not None and self._session_factory is not None:
                await close()

    async def entity_neighborhood(
        self,
        entity_id: str,
        tenant_id: str,
        hops: int = 2,
        limit: int = 50,
    ) -> list[SearchResult]:
        """
        Get chunks connected to an entity via graph traversal.

        Traverses the graph from an entity node, following relationships
        up to N hops, and returns connected chunks.

        Args:
            entity_id: UUID of the entity
            tenant_id: Tenant ID for filtering
            hops: Maximum traversal depth (default 2)
            limit: Maximum results

        Returns:
            List of SearchResult objects with graph scores
        """
        cypher = """
        MATCH (e:Entity {id: $entity_id, tenant_id: $tenant_id})
        MATCH path = (e)-[*1..{hops}]-(related:Entity)
        MATCH (related)-[:MENTIONED_IN]->(c:Chunk)
        WITH DISTINCT c, length(path) as distance
        RETURN
            c.id as chunk_id,
            c.parent_id as parent_id,
            c.document_id as document_id,
            c.text as text,
            c.page as page,
            c.modality as modality,
            1.0 / (1.0 + distance) as graph_score
        ORDER BY graph_score DESC
        LIMIT $limit
        """.replace("{hops}", str(hops))

        try:
            records = await self.query_cypher(
                cypher,
                {
                    "entity_id": entity_id,
                    "tenant_id": tenant_id,
                    "limit": limit,
                },
            )

            return [self._record_to_search_result(r) for r in records]

        except Exception as e:
            logger.error(f"Entity neighborhood query failed: {e}")
            return []

    async def entity_lookup(
        self,
        entity_name: str,
        tenant_id: str,
        entity_type: str | None = None,
        limit: int = 50,
    ) -> list[SearchResult]:
        """
        Find chunks that mention a specific entity by name.

        Args:
            entity_name: Name to search for (case-insensitive)
            tenant_id: Tenant ID for filtering
            entity_type: Optional entity type filter
            limit: Maximum results

        Returns:
            List of SearchResult objects
        """
        type_filter = "AND e.entity_type = $entity_type" if entity_type else ""

        cypher = f"""
        MATCH (e:Entity)
        WHERE e.tenant_id = $tenant_id
          AND (
            toLower(e.name) CONTAINS toLower($entity_name)
            OR toLower(e.canonical_name) CONTAINS toLower($entity_name)
          )
          {type_filter}
        MATCH (e)-[:MENTIONED_IN]->(c:Chunk)
        RETURN DISTINCT
            c.id as chunk_id,
            c.parent_id as parent_id,
            c.document_id as document_id,
            c.text as text,
            c.page as page,
            c.modality as modality,
            1.0 as graph_score
        LIMIT $limit
        """

        params = {
            "entity_name": entity_name,
            "tenant_id": tenant_id,
            "limit": limit,
        }
        if entity_type:
            params["entity_type"] = entity_type

        try:
            records = await self.query_cypher(cypher, params)
            return [self._record_to_search_result(r) for r in records]
        except Exception as e:
            logger.error(f"Entity lookup query failed: {e}")
            return []

    async def relation_path(
        self,
        subject_name: str,
        object_name: str,
        tenant_id: str,
        max_hops: int = 4,
    ) -> list[SearchResult]:
        """
        Find chunks along the path between two entities.

        Uses shortest path algorithm to find connections.

        Args:
            subject_name: Name of the subject entity
            object_name: Name of the object entity
            tenant_id: Tenant ID for filtering
            max_hops: Maximum path length

        Returns:
            List of SearchResult objects from chunks along the path
        """
        cypher = """
        MATCH (s:Entity), (o:Entity)
        WHERE s.tenant_id = $tenant_id
          AND o.tenant_id = $tenant_id
          AND (toLower(s.name) CONTAINS toLower($subject) OR toLower(s.canonical_name) CONTAINS toLower($subject))
          AND (toLower(o.name) CONTAINS toLower($object) OR toLower(o.canonical_name) CONTAINS toLower($object))
        MATCH path = shortestPath((s)-[*1..{max_hops}]-(o))
        UNWIND nodes(path) as n
        MATCH (n)-[:MENTIONED_IN]->(c:Chunk)
        RETURN DISTINCT
            c.id as chunk_id,
            c.parent_id as parent_id,
            c.document_id as document_id,
            c.text as text,
            c.page as page,
            c.modality as modality,
            1.0 as graph_score
        """.replace("{max_hops}", str(max_hops))

        try:
            records = await self.query_cypher(
                cypher,
                {
                    "subject": subject_name,
                    "object": object_name,
                    "tenant_id": tenant_id,
                },
            )
            return [self._record_to_search_result(r) for r in records]
        except Exception as e:
            logger.error(f"Relation path query failed: {e}")
            return []

    async def related_entities(
        self,
        entity_name: str,
        tenant_id: str,
        relation_type: str | None = None,
        limit: int = 20,
    ) -> list[Entity]:
        """
        Find entities related to a given entity.

        Args:
            entity_name: Name of the source entity
            tenant_id: Tenant ID for filtering
            relation_type: Optional relation type filter
            limit: Maximum results

        Returns:
            List of related Entity objects
        """
        type_filter = "AND type(r) = $relation_type" if relation_type else ""

        cypher = f"""
        MATCH (e:Entity)-[r]-(related:Entity)
        WHERE e.tenant_id = $tenant_id
          AND (toLower(e.name) CONTAINS toLower($entity_name) OR toLower(e.canonical_name) CONTAINS toLower($entity_name))
          {type_filter}
        RETURN DISTINCT
            related.id as id,
            related.name as name,
            related.canonical_name as canonical_name,
            related.entity_type as entity_type,
            related.description as description,
            type(r) as relation
        LIMIT $limit
        """

        params = {
            "entity_name": entity_name,
            "tenant_id": tenant_id,
            "limit": limit,
        }
        if relation_type:
            params["relation_type"] = relation_type

        try:
            records = await self.query_cypher(cypher, params)
            return [self._record_to_entity(r) for r in records]
        except Exception as e:
            logger.error(f"Related entities query failed: {e}")
            return []

    async def search_by_keywords_graph(
        self,
        keywords: list[str],
        tenant_id: str,
        limit: int = 50,
    ) -> list[SearchResult]:
        """
        Search for chunks via entity name matching with keywords.

        This uses graph structure to find relevant chunks through
        entity connections rather than direct text search.

        Args:
            keywords: List of keywords to match against entity names
            tenant_id: Tenant ID for filtering
            limit: Maximum results

        Returns:
            List of SearchResult objects
        """
        # Create keyword pattern for matching
        keyword_conditions = " OR ".join(
            [f"toLower(e.name) CONTAINS toLower('{kw}')" for kw in keywords]
        )

        # PuppyGraph doesn't support DISTINCT with aggregates
        # Use simple query without aggregation
        cypher = f"""
        MATCH (e:Entity)
        WHERE e.tenant_id = $tenant_id
          AND ({keyword_conditions})
        MATCH (e)-[:MENTIONED_IN]->(c:Chunk)
        RETURN
            c.id as chunk_id,
            c.parent_id as parent_id,
            c.document_id as document_id,
            c.text as text,
            c.page as page,
            c.modality as modality,
            e.name as entity_name
        LIMIT $limit
        """

        try:
            records = await self.query_cypher(
                cypher,
                {
                    "tenant_id": tenant_id,
                    "limit": limit,
                },
            )

            # Deduplicate by chunk_id and count matches
            chunk_map: dict[str, dict[str, Any]] = {}
            for r in records:
                cid = r.get("chunk_id")
                if not isinstance(cid, str) or not cid:
                    continue
                if cid not in chunk_map:
                    chunk_map[cid] = {"record": r, "count": 0}
                chunk_map[cid]["count"] += 1

            results = []
            for data in sorted(chunk_map.values(), key=lambda x: x["count"], reverse=True):
                result = self._record_to_search_result(data["record"])
                result.graph_score = data["count"] / len(keywords)
                results.append(result)

            return results[:limit]
        except Exception as e:
            logger.error(f"Keyword graph search failed: {e}")
            return []

    async def execute_query_plan_cypher(
        self,
        cypher_query: str,
        tenant_id: str,
        limit: int = 50,
    ) -> list[SearchResult]:
        """
        Execute a Cypher query from the query planner.

        The query planner may generate custom Cypher queries for
        complex relational queries.

        Args:
            cypher_query: Cypher query from query planner
            tenant_id: Tenant ID for filtering
            limit: Maximum results

        Returns:
            List of SearchResult objects
        """
        if "$tenant_id" not in cypher_query:
            logger.warning("Rejecting unscoped PuppyGraph query plan without tenant_id parameter")
            return []

        # Inject tenant filter and limit if not present
        if "$tenant_id" in cypher_query and "LIMIT" not in cypher_query.upper():
            cypher_query += f" LIMIT {limit}"

        try:
            records = await self.query_cypher(
                cypher_query,
                {
                    "tenant_id": tenant_id,
                    "limit": limit,
                },
            )

            # Try to extract chunk info from results
            results = []
            for r in records:
                if "chunk_id" in r:
                    results.append(self._record_to_search_result(r))

            return results
        except Exception as e:
            logger.error(f"Query planner Cypher failed: {e}")
            return []

    def _record_to_search_result(self, record: dict[str, Any]) -> SearchResult:
        """Convert a Cypher result record to SearchResult."""
        modality = record.get("modality", "text")
        if isinstance(modality, str):
            modality = (
                Modality(modality) if modality in [m.value for m in Modality] else Modality.TEXT
            )

        return SearchResult(
            chunk_id=_required_uuid(record, "chunk_id"),
            parent_id=_required_uuid(record, "parent_id"),
            document_id=_required_uuid(record, "document_id"),
            text=str(record.get("text", "")),
            page=record.get("page"),
            modality=modality,
            graph_score=float(record.get("graph_score", 1.0)),
            source_channel=SearchChannel.GRAPH,
        )

    def _record_to_entity(self, record: dict[str, Any]) -> Entity:
        """Convert a Cypher result record to Entity."""
        from triple_hybrid_rag.types import EntityType

        entity_type_str = record.get("entity_type", "CONCEPT")
        try:
            entity_type = EntityType(entity_type_str)
        except ValueError:
            entity_type = EntityType.CONCEPT

        return Entity(
            id=_required_uuid(record, "id"),
            name=str(record.get("name", "")),
            canonical_name=str(record.get("canonical_name", "")),
            entity_type=entity_type,
            description=record.get("description"),
        )


def _relation_lifecycle_events(relation: Relation, *, operation: str = "create") -> tuple[Any, ...]:
    from triple_hybrid_rag.graph.event_sourcing import GraphEventType, graph_fact_event

    metadata = dict(relation.metadata)
    occurred_at = _relation_event_time(relation, operation=operation)
    payload = {
        "subject": str(relation.subject_entity_id),
        "predicate": relation.relation_type.value,
        "object_value": str(relation.object_entity_id),
    }
    common_metadata = {
        "relation_id": str(relation.id),
        "relation_type": relation.relation_type.value,
        "document_id": str(relation.document_id)
        if relation.document_id
        else metadata.get("document_id", ""),
        "source_parent_id": str(relation.source_parent_id) if relation.source_parent_id else "",
        "evidence_ids": _metadata_list(metadata.get("evidence_ids")),
        "keep_both": bool(metadata.get("keep_both")),
        "operation": operation,
    }
    actor = str(metadata.get("actor") or metadata.get("created_by") or "canonical-graph-writer")
    source_id = _relation_source_id(relation)
    topic_id = _relation_topic_id(relation)
    if operation == "delete":
        return (
            graph_fact_event(
                tenant_id=relation.tenant_id,
                topic_id=topic_id,
                fact_id=str(relation.id),
                event_type=GraphEventType.EXPIRED,
                occurred_at=occurred_at,
                actor=actor,
                source_id=source_id,
                confidence=relation.confidence,
                payload=payload,
                metadata={**common_metadata, "reason": "relation_deleted"},
                sequence=0,
            ),
        )

    if operation == "update":
        event_type = GraphEventType.FACT_ADDED
        update_payload = payload
        reason = "relation_updated"
        if metadata.get("superseded_by_fact_id"):
            event_type = GraphEventType.OVERRIDDEN
            update_payload = {
                **payload,
                "superseded_by_fact_id": str(metadata["superseded_by_fact_id"]),
            }
            reason = "relation_overridden"
        elif metadata.get("pinned"):
            event_type = GraphEventType.PINNED
            reason = "relation_pinned"
        elif _relation_requests_investigation(relation):
            event_type = GraphEventType.CONTESTED
            reason = "relation_contested"
        return (
            graph_fact_event(
                tenant_id=relation.tenant_id,
                topic_id=topic_id,
                fact_id=str(relation.id),
                event_type=event_type,
                occurred_at=occurred_at,
                actor=actor,
                source_id=source_id,
                confidence=relation.confidence,
                payload=update_payload,
                metadata={**common_metadata, "reason": reason},
                sequence=0,
            ),
        )

    added = graph_fact_event(
        tenant_id=relation.tenant_id,
        topic_id=topic_id,
        fact_id=str(relation.id),
        event_type=GraphEventType.FACT_ADDED,
        occurred_at=occurred_at,
        actor=actor,
        source_id=source_id,
        confidence=relation.confidence,
        payload=payload,
        metadata=common_metadata,
        sequence=0,
    )
    if not _relation_requests_investigation(relation):
        return (added,)
    contested = graph_fact_event(
        tenant_id=relation.tenant_id,
        topic_id=added.topic_id,
        fact_id=added.fact_id,
        event_type=GraphEventType.CONTESTED,
        occurred_at=occurred_at + timedelta(microseconds=1),
        actor=added.actor,
        source_id=added.source_id,
        confidence=relation.confidence,
        metadata={**common_metadata, "reason": "keep_both_contradiction"},
        sequence=1,
    )
    return (added, contested)


def _relation_topic_id(relation: Relation) -> str:
    metadata = dict(relation.metadata)
    for key in ("graph_topic_id", "topic_id", "claim_id", "document_id", "chunk_id"):
        value = metadata.get(key)
        if value:
            return str(value)
    if relation.document_id:
        return str(relation.document_id)
    if relation.source_parent_id:
        return str(relation.source_parent_id)
    return "relations"


def _relation_source_id(relation: Relation) -> str:
    metadata = dict(relation.metadata)
    evidence_ids = _metadata_list(metadata.get("evidence_ids"))
    if evidence_ids:
        return str(evidence_ids[0])
    for key in ("source", "chunk_id", "document_id"):
        value = metadata.get(key)
        if value:
            return str(value)
    if relation.source_parent_id:
        return str(relation.source_parent_id)
    return str(relation.id)


def _relation_topic_text(relation: Relation) -> str:
    metadata = dict(relation.metadata)
    for key in ("investigation_topic", "topic", "claim_text"):
        value = metadata.get(key)
        if value:
            return str(value)
    return (
        f"{relation.subject_entity_id} {relation.relation_type.value} {relation.object_entity_id}"
    )


def _relation_requests_investigation(relation: Relation) -> bool:
    metadata = dict(relation.metadata)
    return bool(
        metadata.get("keep_both")
        or metadata.get("contradiction_id")
        or metadata.get("contradiction_count")
        or metadata.get("investigation_topic")
    )


def _relation_event_time(relation: Relation, *, operation: str = "create") -> datetime:
    metadata = dict(relation.metadata)
    metadata_key = {
        "update": "graph_lifecycle_updated_at",
        "delete": "graph_lifecycle_deleted_at",
    }.get(operation)
    if metadata_key:
        metadata_value = metadata.get(metadata_key)
        if metadata_value:
            try:
                value = datetime.fromisoformat(str(metadata_value))
            except ValueError:
                value = relation.created_at
        else:
            value = relation.created_at
    else:
        value = relation.created_at
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _bind_connection(component: Any | None, conn: Any | None) -> Any | None:
    if component is None or conn is None:
        return component
    binder = getattr(component, "bind_connection", None)
    if callable(binder):
        return binder(conn)
    return component


def _metadata_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item)]
    return [str(value)] if str(value) else []


def _metadata_mapping_list(value: object) -> list[Mapping[str, Any]]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [item for item in value if isinstance(item, Mapping)]
    return []


def _positive_int(value: object, *, default: int) -> int:
    if not isinstance(value, (str, int, float)):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _non_negative_float(value: object, *, default: float) -> float:
    if not isinstance(value, (str, int, float)):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _metadata_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return dict(value or {})


def _row_get(row: Mapping[str, Any], key: str) -> Any:
    return row[key] if key in row else None


def _entity_to_payload(entity: Entity) -> dict[str, Any]:
    return {
        "id": str(entity.id),
        "tenant_id": entity.tenant_id,
        "document_id": str(entity.document_id) if entity.document_id else None,
        "entity_type": entity.entity_type.value,
        "name": entity.name,
        "canonical_name": entity.canonical_name,
        "description": entity.description,
        "metadata": dict(entity.metadata),
    }


def _entity_from_record(raw: Any) -> Entity | None:
    if not raw:
        return None
    record = dict(raw)
    from triple_hybrid_rag.types import EntityType

    try:
        entity_type = EntityType(record.get("entity_type", "CONCEPT"))
    except ValueError:
        entity_type = EntityType.CONCEPT
    return Entity(
        id=UUID(str(record["id"])),
        tenant_id=str(record.get("tenant_id", "")),
        document_id=UUID(str(record["document_id"])) if record.get("document_id") else None,
        entity_type=entity_type,
        name=str(record.get("name", "")),
        canonical_name=str(record.get("canonical_name", "")),
        description=record.get("description"),
        metadata=_metadata_dict(record.get("metadata")),
    )


def _relation_to_payload(
    relation: Relation,
    tenant_id: str,
    *,
    require_provenance: bool = True,
) -> dict[str, Any]:
    document_id = (
        _required_storage_uuid(relation.document_id, field_name="document_id")
        if relation.document_id is not None
        else None
    )
    source_parent_id = (
        _required_storage_uuid(relation.source_parent_id, field_name="source_parent_id")
        if relation.source_parent_id is not None
        else None
    )
    metadata = _validated_relation_metadata(
        dict(relation.metadata),
        relation_id=relation.id,
        tenant_id=tenant_id,
        document_id=document_id,
        source_parent_id=source_parent_id,
    )
    if require_provenance and not _has_relation_provenance_handle(
        metadata, document_id=document_id, source_parent_id=source_parent_id
    ):
        raise PuppyGraphError("relation requires provenance metadata")
    return {
        "id": str(relation.id),
        "tenant_id": tenant_id,
        "document_id": document_id,
        "relation_type": relation.relation_type.value,
        "subject_entity_id": str(relation.subject_entity_id),
        "object_entity_id": str(relation.object_entity_id),
        "confidence": relation.confidence,
        "source_parent_id": source_parent_id,
        "metadata": metadata,
    }


def _validated_relation_metadata(
    metadata: dict[str, Any],
    *,
    relation_id: UUID,
    tenant_id: str,
    document_id: str | None = None,
    source_parent_id: str | None = None,
    strict_evidence_owner: bool = True,
) -> dict[str, Any]:
    for key in (
        "source",
        "document_id",
        "chunk_id",
        "occurrence_id",
        "source_parent_id",
    ):
        value = _relation_identifier(metadata.get(key), field_name=key)
        if value is not None:
            metadata[key] = value
    _merge_relation_storage_identifier(metadata, "document_id", document_id)
    _merge_relation_storage_identifier(metadata, "source_parent_id", source_parent_id)
    if "evidence_ids" in metadata:
        metadata["evidence_ids"] = _relation_identifier_list(
            metadata["evidence_ids"], field_name="evidence_ids"
        )
    _validate_relation_evidence_links(
        metadata.get("evidence_links"),
        relation_id=relation_id,
        tenant_id=tenant_id,
        strict_owner=strict_evidence_owner,
    )
    _validate_relation_evidence_links(
        metadata.get("evidence"),
        relation_id=relation_id,
        tenant_id=tenant_id,
        strict_owner=strict_evidence_owner,
    )
    _validate_source_evidence_links_shape(
        metadata.get("source_evidence_links"), tenant_id=tenant_id
    )
    return metadata


def _merge_relation_storage_identifier(
    metadata: dict[str, Any], field_name: str, storage_value: str | None
) -> None:
    if storage_value is None:
        return
    metadata_value = _relation_identifier(metadata.get(field_name), field_name=field_name)
    if metadata_value is not None and metadata_value != storage_value:
        raise PuppyGraphError(f"conflicting relation provenance {field_name}")
    metadata[field_name] = storage_value


def _has_relation_provenance_handle(
    metadata: Mapping[str, Any],
    *,
    document_id: str | None,
    source_parent_id: str | None,
) -> bool:
    if document_id or source_parent_id:
        return True
    _relation_identifier(metadata.get("source"), field_name="source")
    for key in ("document_id", "chunk_id", "occurrence_id"):
        if _relation_identifier(metadata.get(key), field_name=key) is not None:
            return True
    if _relation_identifier_list(metadata.get("evidence_ids"), field_name="evidence_ids"):
        return True
    if _relation_evidence_link_sources(metadata.get("evidence_links"), field_name="evidence_links"):
        return True
    if _relation_evidence_link_sources(metadata.get("evidence"), field_name="evidence"):
        return True
    return False


def _required_storage_uuid(value: object, *, field_name: str) -> str:
    if isinstance(value, bool):
        raise PuppyGraphError(f"malformed relation provenance {field_name}")
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError, AttributeError) as exc:
        raise PuppyGraphError(f"malformed relation provenance {field_name}") from exc


def _relation_identifier(value: object, *, field_name: str) -> str | None:
    if value is not None and not isinstance(value, str | UUID):
        raise PuppyGraphError(f"malformed relation provenance {field_name}")
    try:
        return _backend_matching_source_identifier(field_name, value)
    except GraphBackendError as exc:
        message = str(exc).replace("relation evidence", "relation provenance")
        raise PuppyGraphError(message) from exc


def _relation_identifier_list(value: object, *, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str | UUID):
        identifier = _relation_identifier(value, field_name=field_name)
        return [identifier] if identifier is not None else []
    try:
        return list(_backend_source_identifier_sequence(value, field_name=field_name))
    except GraphBackendError as exc:
        raise PuppyGraphError(str(exc)) from exc


def _validate_relation_evidence_links(
    value: object, *, relation_id: UUID, tenant_id: str, strict_owner: bool = True
) -> None:
    if value is None:
        return
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise PuppyGraphError("malformed relation provenance evidence_links")
    for item in value:
        if not isinstance(item, Mapping):
            raise PuppyGraphError("malformed relation provenance evidence_links")
        for key in ("evidence_id", "document_id", "chunk_id", "occurrence_id"):
            _relation_identifier(item.get(key), field_name=f"evidence_links.{key}")
        link_tenant = _relation_identifier(
            item.get("tenant_id"), field_name="evidence_links.tenant_id"
        )
        if link_tenant is not None and link_tenant != tenant_id:
            raise PuppyGraphError("relation evidence link tenant mismatch")
        owner_type = item.get("owner_type")
        if owner_type is not None and str(owner_type) != "relation":
            raise PuppyGraphError("relation evidence link owner_type must be relation")
        owner_id = _relation_identifier(item.get("owner_id"), field_name="evidence_links.owner_id")
        if strict_owner and owner_id is not None and owner_id != str(relation_id):
            raise PuppyGraphError("relation evidence link owner mismatch")


def _validate_source_evidence_links_shape(value: object, *, tenant_id: str) -> None:
    if value is None:
        return
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise PuppyGraphError("malformed relation provenance source_evidence_links")
    for item in value:
        if not isinstance(item, Mapping):
            raise PuppyGraphError("malformed relation provenance source_evidence_links")
        evidence_id = _relation_identifier(
            item.get("evidence_id"), field_name="source_evidence_links.evidence_id"
        )
        if evidence_id is None:
            raise PuppyGraphError("malformed relation provenance source_evidence_links")
        link_tenant = _relation_identifier(
            item.get("tenant_id"), field_name="source_evidence_links.tenant_id"
        )
        if link_tenant is not None and link_tenant != tenant_id:
            raise PuppyGraphError("source evidence link tenant mismatch")
        for key in (
            "owner_type",
            "owner_id",
            "document_id",
            "chunk_id",
            "occurrence_id",
        ):
            _relation_identifier(item.get(key), field_name=f"source_evidence_links.{key}")


@asynccontextmanager
async def _relation_write_transaction(conn: Any) -> AsyncIterator[None]:
    transaction = getattr(conn, "transaction", None)
    if not callable(transaction):
        yield
        return
    async with transaction():
        yield


async def _fetch_relation_for_update(
    conn: Any, *, tenant_id: str, relation_id: str
) -> Mapping[str, Any] | None:
    row = await conn.fetchrow(
        """
        SELECT id, tenant_id, document_id, relation_type, subject_entity_id,
               object_entity_id, confidence, source_parent_id, metadata
        FROM rag_relations
        WHERE tenant_id = $1 AND id = $2::uuid
        FOR UPDATE
        """,
        tenant_id,
        relation_id,
    )
    return cast(Mapping[str, Any] | None, row)


async def _update_existing_relation_from_payload(
    conn: Any, payload: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    row = await conn.fetchrow(
        """
        UPDATE rag_relations
        SET relation_type = $3,
            confidence = $4,
            document_id = $5::uuid,
            source_parent_id = $6::uuid,
            metadata = $7::jsonb
        WHERE tenant_id = $1 AND id = $2::uuid
        RETURNING id, tenant_id, document_id, relation_type, subject_entity_id,
                  object_entity_id, confidence, source_parent_id, metadata
        """,
        payload["tenant_id"],
        payload["id"],
        payload["relation_type"],
        payload["confidence"],
        payload["document_id"],
        payload["source_parent_id"],
        json.dumps(payload["metadata"]),
    )
    return cast(Mapping[str, Any] | None, row)


def _relation_metadata_document_ids(metadata: Mapping[str, Any]) -> set[str]:
    document_ids: set[str] = set()
    document_id = _uuid_string_or_none(metadata.get("document_id"))
    if document_id is not None:
        document_ids.add(document_id)
    for key in ("evidence_links", "source_evidence_links"):
        for link in _metadata_mapping_list(metadata.get(key)):
            link_document_id = _uuid_string_or_none(link.get("document_id"))
            if link_document_id is not None:
                document_ids.add(link_document_id)
    return document_ids


def _relation_metadata_is_verified_multidoc(metadata: Mapping[str, Any]) -> bool:
    return len(_relation_metadata_document_ids(metadata)) > 1


def _merged_relation_document_id(
    *,
    incoming_metadata: Mapping[str, Any],
    merged_metadata: Mapping[str, Any],
    existing_document_id: str | None,
) -> str | None:
    incoming_document_id = _uuid_string_or_none(incoming_metadata.get("document_id"))
    if incoming_document_id is not None:
        return incoming_document_id
    if _relation_metadata_is_verified_multidoc(merged_metadata):
        return None
    return existing_document_id


def _merged_relation_source_parent_id(
    *,
    source_parent_update: str | None,
    merged_metadata: Mapping[str, Any],
    existing_source_parent_id: str | None,
    preserve_existing: bool,
) -> str | None:
    if source_parent_update is not None:
        return source_parent_update
    metadata_source_parent_id = _uuid_string_or_none(merged_metadata.get("source_parent_id"))
    if metadata_source_parent_id is not None:
        return metadata_source_parent_id
    if preserve_existing:
        return existing_source_parent_id
    return None


def _merge_relation_provenance_metadata(
    existing_metadata: Mapping[str, Any], incoming_metadata: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(existing_metadata) | dict(incoming_metadata)
    for key in ("evidence_ids", "candidate_fact_ids"):
        identifiers = _merge_identifier_lists(
            existing_metadata.get(key), incoming_metadata.get(key)
        )
        if identifiers:
            merged[key] = identifiers
    for key in ("evidence_links", "source_evidence_links"):
        merged_links = _merge_evidence_link_mappings(
            existing_metadata.get(key), incoming_metadata.get(key), field_name=key
        )
        if merged_links:
            merged[key] = merged_links
    return merged


def _merge_identifier_lists(existing_value: object, incoming_value: object) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in [*_metadata_list(existing_value), *_metadata_list(incoming_value)]:
        identifier = _relation_identifier(value, field_name="evidence_ids")
        if identifier is not None and identifier not in seen:
            merged.append(identifier)
            seen.add(identifier)
    return merged


def _merge_evidence_link_mappings(
    existing_value: object, incoming_value: object, *, field_name: str
) -> list[Mapping[str, Any]]:
    merged: list[Mapping[str, Any]] = []
    by_id: dict[str, Mapping[str, Any]] = {}
    for item in [
        *_metadata_mapping_list(existing_value),
        *_metadata_mapping_list(incoming_value),
    ]:
        evidence_id = _relation_identifier(
            item.get("evidence_id"), field_name=f"{field_name}.evidence_id"
        )
        if evidence_id is None:
            continue
        prior = by_id.get(evidence_id)
        if prior is not None:
            _validate_declared_row_identity(item, prior, message_prefix=f"{field_name} merge")
            continue
        item_dict = dict(item)
        by_id[evidence_id] = item_dict
        merged.append(item_dict)
    return merged


def _relation_payload_with_existing_metadata(
    payload: Mapping[str, Any], existing_row: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(payload)
    existing_metadata = _metadata_dict(_row_get(existing_row, "metadata"))
    incoming_metadata = _metadata_dict(payload.get("metadata"))
    merged_metadata = _merge_relation_provenance_metadata(existing_metadata, incoming_metadata)
    existing_document_id = _uuid_string_or_none(_row_get(existing_row, "document_id"))
    final_document_id = _merged_relation_document_id(
        incoming_metadata=incoming_metadata,
        merged_metadata=merged_metadata,
        existing_document_id=existing_document_id,
    )
    final_source_parent_id = _merged_relation_source_parent_id(
        source_parent_update=_uuid_string_or_none(payload.get("source_parent_id")),
        merged_metadata=merged_metadata,
        existing_source_parent_id=_uuid_string_or_none(_row_get(existing_row, "source_parent_id")),
        preserve_existing=final_document_id == existing_document_id,
    )
    if final_document_id is None and existing_document_id is not None:
        merged_metadata.pop("document_id", None)
        merged_metadata.pop("source_parent_id", None)
        final_source_parent_id = None
    merged["document_id"] = final_document_id
    merged["source_parent_id"] = final_source_parent_id
    merged["metadata"] = _validated_relation_metadata(
        merged_metadata,
        relation_id=UUID(str(payload["id"])),
        tenant_id=str(payload["tenant_id"]),
        document_id=final_document_id,
        source_parent_id=final_source_parent_id,
    )
    return merged


async def _validate_relation_payload_references(
    conn: Any,
    payload: Mapping[str, Any],
    *,
    materialize: bool = True,
) -> None:
    tenant_id = str(payload["tenant_id"])
    metadata = _metadata_dict(payload.get("metadata"))
    relation_id = str(payload["id"])
    document_id = _uuid_string_or_none(payload.get("document_id") or metadata.get("document_id"))
    source_parent_id = _uuid_string_or_none(
        payload.get("source_parent_id") or metadata.get("source_parent_id")
    )
    chunk_id = _uuid_string_or_none(metadata.get("chunk_id"))
    occurrence_id = _uuid_string_or_none(metadata.get("occurrence_id"))
    await _validate_document_reference(conn, tenant_id=tenant_id, document_id=document_id)
    await _validate_parent_reference(
        conn,
        tenant_id=tenant_id,
        parent_id=source_parent_id,
        document_id=document_id,
    )
    await _validate_child_reference(
        conn,
        tenant_id=tenant_id,
        chunk_id=chunk_id,
        parent_id=source_parent_id,
        document_id=document_id,
        occurrence_id=occurrence_id,
    )
    await _validate_occurrence_reference(
        conn,
        tenant_id=tenant_id,
        occurrence_id=occurrence_id,
        document_id=document_id,
        parent_id=source_parent_id,
        chunk_id=chunk_id,
    )
    await _validate_relation_evidence_link_references(
        conn,
        tenant_id=tenant_id,
        evidence_links=metadata.get("evidence_links"),
        relation_document_id=document_id,
    )
    await _validate_source_evidence_links_bridge(conn, tenant_id=tenant_id, metadata=metadata)
    if materialize:
        await _materialize_relation_evidence_links(
            conn,
            tenant_id=tenant_id,
            relation_id=relation_id,
            metadata=metadata,
        )
    if isinstance(payload, dict):
        payload["metadata"] = metadata
    await _validate_relation_evidence_link_rows(
        conn,
        tenant_id=tenant_id,
        relation_id=relation_id,
        evidence_links=metadata.get("evidence_links"),
    )


async def _validate_document_reference(
    conn: Any, *, tenant_id: str, document_id: str | None
) -> None:
    if document_id is None:
        return
    exists = await conn.fetchval(
        "SELECT TRUE FROM rag_documents WHERE tenant_id = $1 AND id = $2::uuid",
        tenant_id,
        document_id,
    )
    if not exists:
        raise PuppyGraphError("relation provenance document_id missing in tenant")


async def _validate_parent_reference(
    conn: Any, *, tenant_id: str, parent_id: str | None, document_id: str | None
) -> None:
    if parent_id is None:
        return
    row = await conn.fetchrow(
        """
        SELECT document_id::text AS document_id
        FROM rag_parent_chunks
        WHERE tenant_id = $1 AND id = $2::uuid
        """,
        tenant_id,
        parent_id,
    )
    if row is None:
        raise PuppyGraphError("relation provenance source_parent_id missing in tenant")
    if document_id is not None and str(row["document_id"]) != document_id:
        raise PuppyGraphError("relation provenance source_parent_id document mismatch")


async def _validate_child_reference(
    conn: Any,
    *,
    tenant_id: str,
    chunk_id: str | None,
    parent_id: str | None,
    document_id: str | None,
    occurrence_id: str | None = None,
) -> None:
    if chunk_id is None:
        return
    row = await conn.fetchrow(
        """
        SELECT parent_id::text AS parent_id, document_id::text AS document_id
        FROM rag_child_chunks
        WHERE tenant_id = $1 AND id = $2::uuid
        """,
        tenant_id,
        chunk_id,
    )
    if row is None:
        raise PuppyGraphError("relation provenance metadata.chunk_id missing in tenant")
    if occurrence_id is not None:
        return
    if parent_id is not None and str(row["parent_id"]) != parent_id:
        raise PuppyGraphError("relation provenance chunk parent mismatch")
    if document_id is not None and str(row["document_id"]) != document_id:
        raise PuppyGraphError("relation provenance chunk document mismatch")


async def _validate_occurrence_reference(
    conn: Any,
    *,
    tenant_id: str,
    occurrence_id: str | None,
    document_id: str | None,
    parent_id: str | None,
    chunk_id: str | None,
) -> None:
    if occurrence_id is None:
        return
    row = await conn.fetchrow(
        """
        SELECT document_id::text AS document_id,
               parent_id::text AS parent_id,
               chunk_id::text AS chunk_id
        FROM rag_chunk_occurrences
        WHERE tenant_id = $1 AND id = $2::uuid
        """,
        tenant_id,
        occurrence_id,
    )
    if row is None:
        raise PuppyGraphError("relation provenance metadata.occurrence_id missing in tenant")
    if document_id is not None and str(row["document_id"]) != document_id:
        raise PuppyGraphError("relation provenance occurrence document mismatch")
    if parent_id is not None and str(row["parent_id"]) != parent_id:
        raise PuppyGraphError("relation provenance occurrence parent mismatch")
    if chunk_id is not None and str(row["chunk_id"]) != chunk_id:
        raise PuppyGraphError("relation provenance occurrence chunk mismatch")


async def _validate_relation_evidence_link_references(
    conn: Any,
    *,
    tenant_id: str,
    evidence_links: object,
    relation_document_id: str | None,
) -> None:
    if evidence_links is None:
        return
    evidence_document_ids: set[str] = set()
    for link in cast(Sequence[Mapping[str, Any]], evidence_links):
        document_id = _uuid_string_or_none(link.get("document_id"))
        chunk_id = _uuid_string_or_none(link.get("chunk_id"))
        occurrence_id = _uuid_string_or_none(link.get("occurrence_id"))
        if document_id is not None:
            evidence_document_ids.add(document_id)
        await _validate_document_reference(conn, tenant_id=tenant_id, document_id=document_id)
        await _validate_child_reference(
            conn,
            tenant_id=tenant_id,
            chunk_id=chunk_id,
            parent_id=None,
            document_id=document_id,
            occurrence_id=occurrence_id,
        )
        await _validate_occurrence_reference(
            conn,
            tenant_id=tenant_id,
            occurrence_id=occurrence_id,
            document_id=document_id,
            parent_id=None,
            chunk_id=chunk_id,
        )
    if (
        relation_document_id is not None
        and evidence_document_ids
        and relation_document_id not in evidence_document_ids
    ):
        raise PuppyGraphError("relation provenance chunk document mismatch")


async def _materialize_typed_relation_evidence(
    conn: Any, typed_evidence: Sequence[Any], materialized: dict[str, Any]
) -> None:
    from triple_hybrid_rag.graph.fact_promotion_db import (
        _lock_evidence_writes,
        _upsert_evidence,
    )

    await _lock_evidence_writes(conn, typed_evidence)
    for item in typed_evidence:
        materialized[item.evidence_id] = await _upsert_evidence(conn, item)


async def _materialize_relation_evidence_links(
    conn: Any,
    *,
    tenant_id: str,
    relation_id: str,
    metadata: dict[str, Any],
) -> None:
    evidence_links = metadata.get("evidence_links")
    if evidence_links is None:
        return
    if isinstance(evidence_links, str | bytes | bytearray) or not isinstance(
        evidence_links, Sequence
    ):
        raise PuppyGraphError("malformed relation provenance evidence_links")
    links = [item for item in cast(Sequence[object], evidence_links) if isinstance(item, Mapping)]
    if len(links) != len(cast(Sequence[object], evidence_links)):
        raise PuppyGraphError("malformed relation provenance evidence_links")

    typed_by_id: dict[str, Any] = {}
    for link in links:
        if _has_textual_document_or_chunk_identity(link) or _declares_different_relation_owner(
            link, relation_id=relation_id
        ):
            continue
        try:
            typed = _relation_evidence_link_from_metadata(
                link, tenant_id=tenant_id, relation_id=relation_id
            )
        except PuppyGraphError:
            continue
        typed_by_id[typed.evidence_id] = typed

    materialized: dict[str, Any] = {}
    if typed_by_id:
        try:
            typed_evidence = list(typed_by_id.values())
            await _materialize_typed_relation_evidence(conn, typed_evidence, materialized)
        except Exception as exc:
            if isinstance(exc, PuppyGraphError):
                raise
            raise PuppyGraphError(f"failed to materialize relation evidence links: {exc}") from exc

    effective_links: list[Mapping[str, Any]] = []
    changed = False
    for link in links:
        evidence_id = _required_source_identifier(
            link.get("evidence_id"), field_name="evidence_links.evidence_id"
        )
        if evidence_id in materialized:
            effective = materialized[evidence_id].to_dict()
            effective_links.append(effective)
            changed = changed or dict(link) != effective
            continue
        persisted = await _persisted_relation_evidence_link_payload(
            conn, tenant_id=tenant_id, relation_id=relation_id, link=link
        )
        effective_links.append(persisted)
        changed = changed or dict(link) != dict(persisted)
    if changed:
        metadata["evidence_links"] = effective_links


def _has_textual_document_or_chunk_identity(link: Mapping[str, Any]) -> bool:
    for key in ("document_id", "chunk_id"):
        value = _relation_identifier(link.get(key), field_name=f"evidence_links.{key}")
        if value is not None and _uuid_string_or_none(value) is None:
            return True
    return False


def _declares_different_relation_owner(link: Mapping[str, Any], *, relation_id: str) -> bool:
    owner_id = link.get("owner_id")
    if owner_id is None or owner_id == "":
        return False
    if not isinstance(owner_id, str | UUID):
        raise PuppyGraphError("malformed relation provenance evidence_links.owner_id")
    return str(owner_id) != relation_id


def _relation_evidence_link_from_metadata(
    link: Mapping[str, Any], *, tenant_id: str, relation_id: str
) -> Any:
    try:
        declared = _declared_relation_evidence_links(
            [link], tenant_id=tenant_id, relation_id=relation_id
        )
    except PuppyGraphError:
        declared = []
    if declared:
        return declared[0]

    from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets

    evidence_id = _required_source_identifier(
        link.get("evidence_id"), field_name="evidence_links.evidence_id"
    )
    document_id = _required_storage_uuid(
        link.get("document_id"), field_name="evidence_links.document_id"
    )
    chunk_id = _required_storage_uuid(link.get("chunk_id"), field_name="evidence_links.chunk_id")
    occurrence_id = _uuid_string_or_none(link.get("occurrence_id"))
    span_payload = link.get("span_offsets")
    if isinstance(span_payload, Mapping):
        span_offsets = SpanOffsets.from_dict(span_payload)
    else:
        span_offsets = SpanOffsets(
            page_start=_positive_int_or_none(link.get("page_start")),
            page_end=_positive_int_or_none(link.get("page_end")),
            char_start=_non_negative_int_or_none(_first_present(link, "char_start", "span_start")),
            char_end=_non_negative_int_or_none(_first_present(link, "char_end", "span_end")),
        )
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=relation_id,
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=span_offsets,
        weight=_float_or_default(_first_present(link, "weight", "confidence"), default=1.0),
        extractor_id=_required_text(
            link.get("extractor_id"), field_name="evidence_links.extractor_id"
        ),
        model_id=_required_text(link.get("model_id"), field_name="evidence_links.model_id"),
        provider=_required_text(link.get("provider"), field_name="evidence_links.provider"),
        provider_version=_required_text(
            link.get("provider_version"), field_name="evidence_links.provider_version"
        ),
        citation_label=_required_text(
            link.get("citation_label"), field_name="evidence_links.citation_label"
        ),
        metadata=_metadata_dict(link.get("metadata")),
    )


async def _persisted_relation_evidence_link_payload(
    conn: Any, *, tenant_id: str, relation_id: str, link: Mapping[str, Any]
) -> Mapping[str, Any]:
    evidence_id = _required_source_identifier(
        link.get("evidence_id"), field_name="evidence_links.evidence_id"
    )
    row = await _fetch_relation_evidence_link_row(
        conn, tenant_id=tenant_id, evidence_id=evidence_id
    )
    if row is None:
        if _has_textual_document_or_chunk_identity(link):
            raise PuppyGraphError(
                "relation evidence textual identity requires persisted association"
            )
        raise PuppyGraphError("relation evidence link missing persisted association")
    if str(row["owner_type"] or "") != "relation" or str(row["owner_id"] or "") != relation_id:
        raise PuppyGraphError("relation evidence link owner mismatch")
    stored_payload = _metadata_dict(row.get("metadata")).get("evidence_link")
    if isinstance(stored_payload, Mapping):
        _validate_declared_row_identity(
            link, stored_payload, message_prefix="relation evidence link"
        )
        _validate_physical_uuid_row_identity(link, row, message_prefix="relation evidence link")
        return dict(stored_payload)
    _validate_declared_row_identity(link, row, message_prefix="relation evidence link")
    return dict(link)


async def _fetch_relation_evidence_link_row(
    conn: Any, *, tenant_id: str, evidence_id: str
) -> Mapping[str, Any] | None:
    row = await conn.fetchrow(
        """
        SELECT owner_type,
               owner_id::text AS owner_id,
               owner_public_id,
               document_id::text AS document_id,
               chunk_id::text AS chunk_id,
               occurrence_id::text AS occurrence_id,
               metadata
        FROM rag_evidence_links
        WHERE tenant_id = $1 AND evidence_id = $2
        """,
        tenant_id,
        evidence_id,
    )
    return cast(Mapping[str, Any] | None, row)


def _declared_relation_evidence_links(
    value: object, *, tenant_id: str, relation_id: str
) -> list[Any]:
    try:
        return _backend_declared_evidence_links(value, tenant_id=tenant_id, edge_id=relation_id)
    except GraphBackendError as exc:
        message = str(exc).replace("relation evidence", "relation provenance")
        raise PuppyGraphError(message) from exc


def _first_present(mapping: Mapping[str, Any], *keys: str) -> object:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _float_or_default(value: object, *, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        return float(str(value))
    except (TypeError, ValueError) as exc:
        raise PuppyGraphError("malformed relation provenance evidence_links.weight") from exc


def _required_text(value: object, *, field_name: str) -> str:
    if value is None:
        raise PuppyGraphError(f"malformed relation provenance {field_name}")
    text = str(value)
    if not text:
        raise PuppyGraphError(f"malformed relation provenance {field_name}")
    return text


def _positive_int_or_none(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(str(value))
    except ValueError as exc:
        raise PuppyGraphError("malformed relation provenance evidence_links.page") from exc
    if parsed < 1:
        raise PuppyGraphError("malformed relation provenance evidence_links.page")
    return parsed


def _non_negative_int_or_none(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(str(value))
    except ValueError as exc:
        raise PuppyGraphError("malformed relation provenance evidence_links.span") from exc
    if parsed < 0:
        raise PuppyGraphError("malformed relation provenance evidence_links.span")
    return parsed


async def _validate_relation_evidence_link_rows(
    conn: Any, *, tenant_id: str, relation_id: str, evidence_links: object
) -> None:
    if evidence_links is None:
        return
    _validate_relation_evidence_links(
        evidence_links, relation_id=UUID(relation_id), tenant_id=tenant_id
    )
    for link in cast(Sequence[Mapping[str, Any]], evidence_links):
        evidence_id = _required_source_identifier(
            link.get("evidence_id"), field_name="evidence_links.evidence_id"
        )
        row = await _fetch_relation_evidence_link_row(
            conn, tenant_id=tenant_id, evidence_id=evidence_id
        )
        if row is None:
            raise PuppyGraphError("relation evidence link missing persisted association")
        if str(row["owner_type"] or "") != "relation" or str(row["owner_id"] or "") != relation_id:
            raise PuppyGraphError("relation evidence link owner mismatch")
        stored_payload = _metadata_dict(row.get("metadata")).get("evidence_link")
        if isinstance(stored_payload, Mapping):
            _validate_declared_row_identity(
                link, stored_payload, message_prefix="relation evidence link"
            )
            _validate_physical_uuid_row_identity(link, row, message_prefix="relation evidence link")
            continue
        _validate_declared_row_identity(link, row, message_prefix="relation evidence link")


async def _validate_source_evidence_links_bridge(
    conn: Any, *, tenant_id: str, metadata: Mapping[str, Any]
) -> None:
    source_links = metadata.get("source_evidence_links")
    if source_links is None:
        return
    _validate_source_evidence_links_shape(source_links, tenant_id=tenant_id)
    candidate_fact_ids = _candidate_fact_uuid_list(metadata.get("candidate_fact_ids"))
    if not candidate_fact_ids:
        raise PuppyGraphError("source evidence links require persisted candidate_fact_ids")
    for source_link in cast(Sequence[Mapping[str, Any]], source_links):
        evidence_id = str(source_link["evidence_id"]).strip()
        rows = await conn.fetch(
            """
            SELECT cf.fact_id::text AS fact_id,
                   cf.metadata AS candidate_metadata,
                   l.document_id::text AS document_id,
                   l.chunk_id::text AS chunk_id,
                   l.occurrence_id::text AS occurrence_id,
                   l.owner_type AS owner_type,
                   l.owner_id::text AS owner_id,
                   l.owner_public_id AS owner_public_id
            FROM rag_candidate_facts cf
            JOIN rag_evidence_links l
              ON l.tenant_id = cf.tenant_id
             AND l.evidence_id = $3
            WHERE cf.tenant_id = $1
              AND cf.fact_id = ANY($2::uuid[])
              AND cf.deleted_at IS NULL
              AND $3 = ANY(cf.evidence_ids)
            ORDER BY cf.created_at, cf.fact_id
            """,
            tenant_id,
            candidate_fact_ids,
            evidence_id,
        )
        if not rows:
            raise PuppyGraphError("source evidence link lacks persisted candidate bridge")
        if not any(_source_link_matches_candidate_row(source_link, row) for row in rows):
            raise PuppyGraphError(
                "source evidence link lacks matching persisted candidate metadata"
            )


def _candidate_fact_uuid_list(value: object) -> list[str]:
    identifiers = _relation_identifier_list(value, field_name="candidate_fact_ids")
    result: list[str] = []
    for identifier in identifiers:
        try:
            result.append(str(UUID(identifier)))
        except ValueError as exc:
            raise PuppyGraphError("source evidence links require UUID candidate_fact_ids") from exc
    return result


def _matching_source_link(
    stored_links: Sequence[Any], *, evidence_id: str
) -> Mapping[str, Any] | None:
    for stored_link in stored_links:
        if (
            isinstance(stored_link, Mapping)
            and str(stored_link.get("evidence_id") or "") == evidence_id
        ):
            return stored_link
    return None


def _source_link_matches_candidate_row(declared: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    evidence_id = str(declared["evidence_id"]).strip()
    stored_links = _metadata_mapping_list(
        _metadata_dict(row["candidate_metadata"]).get("evidence_links")
    )
    stored_link = _matching_source_link(stored_links, evidence_id=evidence_id)
    if stored_link is None:
        return False
    try:
        _validate_source_link_matches(declared, stored_link, row)
    except PuppyGraphError:
        return False
    return True


def _validate_source_link_matches(
    declared: Mapping[str, Any], stored: Mapping[str, Any], row: Mapping[str, Any]
) -> None:
    for key in ("tenant_id", "owner_type", "owner_id", "document_id", "chunk_id"):
        _require_equal_source_identity(declared, stored, key)
    _require_equal_nullable_source_identity(declared, stored, "occurrence_id")
    _require_equal_source_identity(declared, row, "owner_type")
    _require_persisted_source_owner(declared, row)
    _validate_source_physical_row_identity(declared, row)


def _validate_physical_uuid_row_identity(
    declared: Mapping[str, Any], row: Mapping[str, Any], *, message_prefix: str
) -> None:
    for key in ("document_id", "chunk_id"):
        declared_uuid = _uuid_string_or_none(declared.get(key))
        if declared_uuid is None:
            continue
        row_value = row[key] if key in row else None
        if row_value in (None, ""):
            raise PuppyGraphError(f"{message_prefix} {key} missing persisted identity")
        if str(row_value) != declared_uuid:
            raise PuppyGraphError(f"{message_prefix} {key} mismatch")
    declared_occurrence = _uuid_string_or_none(declared.get("occurrence_id"))
    row_occurrence = row["occurrence_id"] if "occurrence_id" in row else None
    if declared_occurrence is None:
        if row_occurrence not in (None, ""):
            raise PuppyGraphError(f"{message_prefix} occurrence_id missing declared identity")
        return
    if row_occurrence in (None, ""):
        raise PuppyGraphError(f"{message_prefix} occurrence_id missing persisted identity")
    if str(row_occurrence) != declared_occurrence:
        raise PuppyGraphError(f"{message_prefix} occurrence_id mismatch")


def _validate_source_physical_row_identity(
    declared: Mapping[str, Any], row: Mapping[str, Any]
) -> None:
    for key in ("document_id", "chunk_id"):
        declared_value = declared.get(key)
        declared_uuid = _uuid_string_or_none(declared_value)
        if declared_uuid is None:
            continue
        row_value = row[key] if key in row else None
        if row_value in (None, ""):
            raise PuppyGraphError(f"source evidence link {key} missing persisted identity")
        if str(row_value) != declared_uuid:
            raise PuppyGraphError(f"source evidence link {key} mismatch")
    declared_occurrence = _uuid_string_or_none(declared.get("occurrence_id"))
    row_occurrence = row["occurrence_id"] if "occurrence_id" in row else None
    if declared_occurrence is None and row_occurrence in (None, ""):
        return
    if declared_occurrence is None or row_occurrence in (None, ""):
        raise PuppyGraphError("source evidence link occurrence_id mismatch")
    if str(row_occurrence) != declared_occurrence:
        raise PuppyGraphError("source evidence link occurrence_id mismatch")


def _require_equal_source_identity(
    declared: Mapping[str, Any], stored: Mapping[str, Any], key: str
) -> None:
    declared_value = declared.get(key)
    stored_value = stored.get(key)
    if declared_value is None or declared_value == "" or stored_value is None or stored_value == "":
        raise PuppyGraphError(f"source evidence link {key} missing persisted identity")
    if str(stored_value) != str(declared_value):
        raise PuppyGraphError(f"source evidence link {key} mismatch")


def _require_equal_nullable_source_identity(
    declared: Mapping[str, Any], stored: Mapping[str, Any], key: str
) -> None:
    declared_value = declared.get(key)
    stored_value = stored.get(key)
    if declared_value in (None, "") and stored_value in (None, ""):
        return
    if declared_value in (None, "") or stored_value in (None, ""):
        raise PuppyGraphError(f"source evidence link {key} mismatch")
    if str(stored_value) != str(declared_value):
        raise PuppyGraphError(f"source evidence link {key} mismatch")


def _require_persisted_source_owner(declared: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    owner_id = str(declared.get("owner_id") or "")
    if not owner_id:
        raise PuppyGraphError("source evidence link owner_id missing persisted identity")
    owner_public_id = row["owner_public_id"] if "owner_public_id" in row else None
    if owner_public_id not in (None, "") and str(owner_public_id) == owner_id:
        return
    persisted_owner_id = row["owner_id"] if "owner_id" in row else None
    if _uuid_string_or_none(owner_id) is not None and str(persisted_owner_id or "") == owner_id:
        return
    raise PuppyGraphError("source evidence link owner_id mismatch")


def _required_source_identifier(value: object, *, field_name: str) -> str:
    identifier = _relation_identifier(value, field_name=field_name)
    if identifier is None:
        raise PuppyGraphError(f"malformed relation provenance {field_name}")
    return identifier


def _validate_declared_row_identity(
    declared: Mapping[str, Any], row: Mapping[str, Any], *, message_prefix: str
) -> None:
    for key in ("document_id", "chunk_id", "occurrence_id"):
        declared_value = _relation_identifier(declared.get(key), field_name=key)
        row_value = row[key] if key in row else None
        if declared_value is None:
            if key == "occurrence_id" and row_value not in (None, ""):
                raise PuppyGraphError(f"{message_prefix} {key} missing declared identity")
            continue
        if row_value in (None, ""):
            raise PuppyGraphError(f"{message_prefix} {key} missing persisted identity")
        if str(row_value) != declared_value:
            raise PuppyGraphError(f"{message_prefix} {key} mismatch")


def _uuid_string_or_none(value: object) -> str | None:
    if value is None or value == "":
        return None
    try:
        return str(UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        return None


def _relation_evidence_link_sources(value: object, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise PuppyGraphError(f"malformed relation provenance {field_name}")
    sources: list[str] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise PuppyGraphError(f"malformed relation provenance {field_name}")
        item_sources: list[str] = []
        for key in ("evidence_id", "document_id", "chunk_id", "occurrence_id"):
            identifier = _relation_identifier(item.get(key), field_name=f"{field_name}.{key}")
            if identifier is not None:
                item_sources.append(identifier)
        if not item_sources:
            raise PuppyGraphError(f"malformed relation provenance {field_name}")
        sources.extend(item_sources)
    return tuple(sources)


def _relation_from_record(record: Mapping[str, Any] | None) -> Relation | None:
    if not record:
        return None
    raw = record.get("relation")
    if not raw:
        return None
    relation_data = dict(raw)
    try:
        relation_type = RelationType(relation_data.get("relation_type", "RELATED_TO"))
    except ValueError:
        relation_type = RelationType.RELATED_TO
    relation = Relation(
        id=UUID(str(relation_data["id"])),
        tenant_id=str(relation_data.get("tenant_id", "")),
        document_id=UUID(str(relation_data["document_id"]))
        if relation_data.get("document_id")
        else None,
        relation_type=relation_type,
        subject_entity_id=UUID(str(relation_data["subject_entity_id"])),
        object_entity_id=UUID(str(relation_data["object_entity_id"])),
        confidence=float(relation_data.get("confidence", 1.0)),
        source_parent_id=UUID(str(relation_data["source_parent_id"]))
        if relation_data.get("source_parent_id")
        else None,
        metadata=_metadata_dict(relation_data.get("metadata")),
    )
    relation.subject_entity = _entity_from_record(record.get("subject"))
    relation.object_entity = _entity_from_record(record.get("object"))
    return relation


def _safe_error(exc: BaseException | None) -> str:
    if exc is None:
        return "unknown PuppyGraph error"
    message = str(exc)
    message = re.sub(r"(?i)password\s+\S+", "[redacted]", message)
    message = re.sub(r"secret-[A-Za-z0-9_.-]+", "[redacted]", message)
    return message


def _required_uuid(record: Mapping[str, Any], key: str) -> UUID:
    value = record.get(key)
    if value is None or value == "":
        raise ValueError(f"PuppyGraph record is missing required UUID field: {key}")
    return UUID(str(value))
