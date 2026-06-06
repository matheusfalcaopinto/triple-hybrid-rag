"""Graph backend adapters for SQL baseline and optional SDK-backed stores.

PostgreSQL remains the required graph baseline. Optional graph backends are
SDK-free at import time and require explicit client injection before use.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg

from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.sql_fallback import GraphProjectionProvider, SQLGraphFallback
from triple_hybrid_rag.types import Modality, SearchChannel, SearchResult, TripleProvenance


class GraphBackendError(ValueError):
    """Raised when a graph backend cannot satisfy a safe tenant-scoped call."""


@dataclass(frozen=True)
class GraphNode:
    """Tenant-scoped graph node returned by backend characterization APIs."""

    node_id: str
    tenant_id: str
    name: str
    entity_type: str = "ENTITY"
    provenance: TripleProvenance | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    """Tenant-scoped graph edge with provenance metadata."""

    edge_id: str
    tenant_id: str
    source_id: str
    target_id: str
    relation_type: str
    confidence: float = 1.0
    document_id: str | None = None
    source_parent_id: str | None = None
    provenance: TripleProvenance | None = None
    evidence_links: list[EvidenceLink] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_provenance(self) -> bool:
        """Return whether this edge carries a usable evidence/provenance handle."""

        return bool(
            self.provenance
            or self.evidence_links
            or self.document_id
            or self.source_parent_id
            or self.metadata.get("evidence")
        )


@dataclass(frozen=True)
class GraphPath:
    """Bounded simple path through graph nodes and edges."""

    tenant_id: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    confidence: float


@dataclass(frozen=True)
class GraphBackendHealth:
    """Side-effect-light graph provider readiness summary."""

    provider_name: str
    ready: bool
    status: str
    conditions: dict[str, bool]
    message: str = ""


class SQLGraphStoreAdapter:
    """GraphStoreProtocol adapter around the existing PostgreSQL SQL fallback."""

    def __init__(
        self,
        pool: asyncpg.Pool | Any,
        *,
        namespace_prefix: str = "tenant",
        max_depth_cap: int = 3,
        max_path_cap: int = 25,
        event_projection_provider: GraphProjectionProvider | None = None,
    ) -> None:
        self.pool: asyncpg.Pool | Any = pool
        self.namespace_prefix: str = namespace_prefix
        self.max_depth_cap = max(1, int(max_depth_cap))
        self.max_path_cap = max(1, int(max_path_cap))
        self._fallback: SQLGraphFallback = SQLGraphFallback(
            pool,
            event_projection_provider=event_projection_provider,
        )

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search graph-related chunks through the SQL fallback contract."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        keywords = [term for term in query.split() if term]
        results = await self._fallback.find_related_chunks(
            keywords,
            tenant_id=tenant_id,
            limit=top_k,
            topic_id=_filter_str(filters, "topic_id"),
        )
        for result in results:
            result.metadata.setdefault("tenant_id", tenant_id)
            result.metadata.setdefault("provider", "postgres-sql-graph")
        return results

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        """Return evidence links for SQL graph relation owners."""

        if owner_type != ArtifactKind.RELATION:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, tenant_id, document_id, source_parent_id, confidence, metadata, created_at
                FROM rag_relations
                WHERE tenant_id = $1 AND id = $2::uuid
                """,
                tenant_id,
                owner_id,
            )
        return [_row_to_evidence(row, tenant_id=tenant_id) for row in rows]

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        """Return a bounded tenant-scoped relation neighborhood."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        max_depth = _bounded_graph_depth(radius, self.max_depth_cap)
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                WITH RECURSIVE walk AS (
                    SELECT r.*, 1 AS depth, ARRAY[r.subject_entity_id, r.object_entity_id] AS visited
                    FROM rag_relations r
                    WHERE r.tenant_id = $1 AND r.subject_entity_id = $2::uuid
                    UNION ALL
                    SELECT r.*, walk.depth + 1, walk.visited || r.object_entity_id
                    FROM rag_relations r
                    JOIN walk ON r.subject_entity_id = walk.object_entity_id
                    WHERE r.tenant_id = $1
                      AND walk.depth < $3
                      AND NOT r.object_entity_id = ANY(walk.visited)
                )
                SELECT * FROM walk
                ORDER BY depth ASC, confidence DESC, id ASC
                LIMIT $4
                """,
                tenant_id,
                center_entity_id,
                max_depth,
                limit,
            )
        return _filter_edges(
            [_row_to_edge(row, tenant_id=tenant_id) for row in rows], filters=filters
        )

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphPath]:
        """Return bounded simple paths without revisiting nodes."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        bounded_depth = _bounded_graph_depth(max_depth, self.max_depth_cap)
        bounded_limit = _bounded_graph_limit(limit, self.max_path_cap)
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                WITH RECURSIVE paths AS (
                    SELECT
                        ARRAY[r.subject_entity_id, r.object_entity_id] AS node_ids,
                        ARRAY[r.id] AS edge_ids,
                        r.object_entity_id AS current_id,
                        r.confidence::double precision AS path_confidence,
                        1 AS depth
                    FROM rag_relations r
                    WHERE r.tenant_id = $1 AND r.subject_entity_id = $2::uuid
                    UNION ALL
                    SELECT
                        paths.node_ids || r.object_entity_id,
                        paths.edge_ids || r.id,
                        r.object_entity_id,
                        paths.path_confidence * r.confidence,
                        paths.depth + 1
                    FROM paths
                    JOIN rag_relations r ON r.subject_entity_id = paths.current_id
                    WHERE r.tenant_id = $1
                      AND paths.depth < $4
                      AND NOT r.object_entity_id = ANY(paths.node_ids)
                )
                SELECT node_ids, edge_ids, path_confidence
                FROM paths
                WHERE current_id = $3::uuid
                ORDER BY path_confidence DESC, edge_ids ASC
                LIMIT $5
                """,
                tenant_id,
                source_entity_id,
                target_entity_id,
                bounded_depth,
                bounded_limit,
            )
        return _filter_paths(
            [_row_to_path(row, tenant_id=tenant_id) for row in rows], filters=filters
        )

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        """Return relation edges created inside a deterministic time slice."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT *
                FROM rag_relations
                WHERE tenant_id = $1
                  AND created_at >= $2
                  AND created_at <= $3
                ORDER BY created_at ASC, id ASC
                LIMIT $4
                """,
                tenant_id,
                start_time,
                end_time,
                limit,
            )
        return _filter_edges(
            [_row_to_edge(row, tenant_id=tenant_id) for row in rows], filters=filters
        )

    async def close(self) -> None:
        """SQL graph adapter does not own the shared asyncpg pool."""

        return None


class Neo4jGraphStore:
    """SDK-optional Neo4j graph store with tenant-scoped graph operations."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        uri: str = "",
        username: str = "",
        password: str = "",
        database: str | None = None,
        timeout: float = 10.0,
        namespace_prefix: str = "tenant",
        max_depth_cap: int = 3,
        max_path_cap: int = 25,
    ) -> None:
        self.client: Any | None = client
        self.uri: str = uri or os.getenv("NEO4J_URI", "")
        self.username: str = username or os.getenv("NEO4J_USERNAME", "")
        self.password: str = password or os.getenv("NEO4J_PASSWORD", "")
        self.database: str = database or os.getenv("NEO4J_DATABASE") or "neo4j"
        self.timeout: float = timeout
        self.namespace_prefix: str = namespace_prefix
        self.max_depth_cap = max(1, int(max_depth_cap))
        self.max_path_cap = max(1, int(max_path_cap))
        self.provider_name = "neo4j"

    async def ensure_schema(self) -> bool:
        """Validate connectivity/auth and create tenant-scoped constraints/indexes."""

        try:
            await self._execute("RETURN 1 AS ok", {})
            for statement in _neo4j_schema_statements():
                await self._execute(statement, {})
        except Exception as exc:
            raise GraphBackendError(f"neo4j schema validation failed: {_safe_error(exc)}") from exc
        return True

    async def health(self) -> GraphBackendHealth:
        """Return sanitized readiness state after auth/connectivity/schema validation."""

        try:
            await self.ensure_schema()
        except GraphBackendError as exc:
            return GraphBackendHealth(
                provider_name="neo4j",
                ready=False,
                status="not_ready",
                conditions={
                    "Configured": bool(
                        self.client or (self.uri and self.username and self.password)
                    ),
                    "Reachable": False,
                    "Authenticated": False,
                    "SchemaValidated": False,
                    "Ready": False,
                },
                message=str(exc),
            )
        return GraphBackendHealth(
            provider_name="neo4j",
            ready=True,
            status="ready",
            conditions={
                "Configured": True,
                "Reachable": True,
                "Authenticated": True,
                "SchemaValidated": True,
                "Ready": True,
            },
        )

    async def upsert_entities(
        self, entities: list[GraphNode | Mapping[str, Any]]
    ) -> list[GraphNode]:
        """Write tenant-scoped entity nodes and return app-level graph nodes."""

        if not entities:
            return []
        rows = [_entity_payload(entity) for entity in entities]
        tenant_ids = {row["tenant_id"] for row in rows}
        if "" in tenant_ids or len(tenant_ids) != 1:
            raise GraphBackendError("neo4j entity writes require one non-empty tenant_id")
        raw = await self._execute(
            """
            UNWIND $entities AS entity
            MERGE (n:GraphEntity {id: entity.node_id, tenant_id: entity.tenant_id})
            SET n.name = entity.name,
                n.entity_type = entity.entity_type,
                n.metadata = entity.metadata,
                n.namespace = entity.namespace,
                n.updated_at = datetime()
            RETURN n AS node
            """,
            {"entities": rows},
        )
        return [_record_to_node(record, tenant_id=rows[0]["tenant_id"]) for record in raw]

    async def upsert_relations(self, edges: list[GraphEdge | Mapping[str, Any]]) -> list[GraphEdge]:
        """Write tenant-scoped relation edges between existing or placeholder entities."""

        if not edges:
            return []
        rows = [_edge_payload(edge) for edge in edges]
        tenant_ids = {row["tenant_id"] for row in rows}
        if "" in tenant_ids or len(tenant_ids) != 1:
            raise GraphBackendError("neo4j relation writes require one non-empty tenant_id")
        raw = await self._execute(
            """
            UNWIND $edges AS edge
            MERGE (source:GraphEntity {id: edge.source_id, tenant_id: edge.tenant_id})
            ON CREATE SET source.name = edge.source_id, source.entity_type = 'ENTITY',
                          source.namespace = edge.namespace, source.metadata = {}
            MERGE (target:GraphEntity {id: edge.target_id, tenant_id: edge.tenant_id})
            ON CREATE SET target.name = edge.target_id, target.entity_type = 'ENTITY',
                          target.namespace = edge.namespace, target.metadata = {}
            MERGE (source)-[r:GRAPH_RELATION {id: edge.edge_id, tenant_id: edge.tenant_id}]->(target)
            SET r.relation_type = edge.relation_type,
                r.confidence = edge.confidence,
                r.document_id = edge.document_id,
                r.source_parent_id = edge.source_parent_id,
                r.metadata = edge.metadata,
                r.namespace = edge.namespace,
                r.updated_at = datetime()
            RETURN r AS edge, source AS source, target AS target
            """,
            {"edges": rows},
        )
        converted = [_record_to_edge(record, tenant_id=rows[0]["tenant_id"]) for record in raw]
        if not converted or any(edge.source_id in {"", "None"} for edge in converted):
            return [
                _row_to_edge(_payload_to_edge_row(row), tenant_id=rows[0]["tenant_id"])
                for row in rows
            ]
        return converted

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Delegate graph search to an explicitly injected Neo4j-compatible client."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        raw = await self._execute(
            """
            MATCH (n:GraphEntity {tenant_id: $tenant_id})
            WHERE toLower(n.name) CONTAINS toLower($query)
               OR toLower(coalesce(n.entity_type, '')) CONTAINS toLower($query)
            OPTIONAL MATCH (n)-[r:GRAPH_RELATION {tenant_id: $tenant_id}]-(neighbor:GraphEntity {tenant_id: $tenant_id})
            RETURN n AS node,
                   collect(DISTINCT r.id)[0..5] AS evidence_ids,
                   count(DISTINCT r) AS match_count
            ORDER BY match_count DESC, n.name ASC
            LIMIT $limit
            """,
            {"tenant_id": tenant_id, "query": query, "limit": top_k},
        )
        return [_record_to_search_result(record, tenant_id=tenant_id) for record in raw]

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        """Delegate evidence lookup to the injected client."""

        if owner_type != ArtifactKind.RELATION:
            return []
        raw = await self._execute(
            """
            MATCH ()-[r:GRAPH_RELATION {tenant_id: $tenant_id, id: $owner_id}]->()
            RETURN r AS edge
            """,
            {"tenant_id": tenant_id, "owner_id": owner_id},
        )
        return [
            _row_to_evidence(_record_to_edge_mapping(record), tenant_id=tenant_id) for record in raw
        ]

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        """Delegate tenant-scoped neighborhood lookup to the injected client."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        depth = _bounded_graph_depth(radius, self.max_depth_cap)
        raw = await self._execute(
            """
            MATCH path = (center:GraphEntity {id: $center_id, tenant_id: $tenant_id})
                -[relations:GRAPH_RELATION*1..__DEPTH__]-(neighbor:GraphEntity {tenant_id: $tenant_id})
            UNWIND relationships(path) AS r
            WITH DISTINCT r
            MATCH (source:GraphEntity {tenant_id: $tenant_id})-[r]->(target:GraphEntity {tenant_id: $tenant_id})
            RETURN r AS edge, source AS source, target AS target
            ORDER BY coalesce(r.confidence, 1.0) DESC, r.id ASC
            LIMIT $limit
            """.replace("__DEPTH__", str(depth)),
            {"center_id": center_entity_id, "tenant_id": tenant_id, "limit": limit},
        )
        return _filter_edges(
            [_record_to_edge(record, tenant_id=tenant_id) for record in raw], filters=filters
        )

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphPath]:
        """Delegate bounded path lookup to the injected client."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        depth = _bounded_graph_depth(max_depth, self.max_depth_cap)
        bounded_limit = _bounded_graph_limit(limit, self.max_path_cap)
        raw = await self._execute(
            """
            MATCH path = (source:GraphEntity {id: $source_id, tenant_id: $tenant_id})
                -[:GRAPH_RELATION*1..__DEPTH__]->(target:GraphEntity {id: $target_id, tenant_id: $tenant_id})
            WHERE all(node IN nodes(path) WHERE node.tenant_id = $tenant_id)
              AND all(rel IN relationships(path) WHERE rel.tenant_id = $tenant_id)
            RETURN nodes(path) AS nodes, relationships(path) AS edges,
                   reduce(score = 1.0, rel IN relationships(path) | score * coalesce(rel.confidence, 1.0)) AS path_confidence
            ORDER BY path_confidence DESC
            LIMIT $limit
            """.replace("__DEPTH__", str(depth)),
            {
                "source_id": source_entity_id,
                "target_id": target_entity_id,
                "tenant_id": tenant_id,
                "limit": bounded_limit,
            },
        )
        return _filter_paths(
            [_record_to_path(record, tenant_id=tenant_id) for record in raw], filters=filters
        )

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        """Delegate temporal graph slicing to the injected client."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        raw = await self._execute(
            """
            MATCH (source:GraphEntity {tenant_id: $tenant_id})-[r:GRAPH_RELATION {tenant_id: $tenant_id}]->(target:GraphEntity {tenant_id: $tenant_id})
            WHERE coalesce(r.created_at, r.updated_at, datetime()) >= datetime($start_time)
              AND coalesce(r.created_at, r.updated_at, datetime()) <= datetime($end_time)
            RETURN r AS edge, source AS source, target AS target
            ORDER BY coalesce(r.created_at, r.updated_at) ASC, r.id ASC
            LIMIT $limit
            """,
            {
                "tenant_id": tenant_id,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "limit": limit,
            },
        )
        return _filter_edges(
            [_record_to_edge(record, tenant_id=tenant_id) for record in raw], filters=filters
        )

    async def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            await _maybe_await(close())

    def _client(self) -> Any:
        if self.client is None:
            if not self.uri:
                raise GraphBackendError("neo4j graph store requires configured NEO4J_URI")
            if not self.username or not self.password:
                raise GraphBackendError(
                    "neo4j graph store requires configured username and password"
                )
            try:
                from neo4j import AsyncGraphDatabase
            except Exception as exc:
                raise GraphBackendError("neo4j Python driver is not installed") from exc
            try:
                self.client = AsyncGraphDatabase.driver(
                    self.uri,
                    auth=(self.username, self.password),
                    connection_timeout=self.timeout,
                )
            except Exception as exc:
                raise GraphBackendError(
                    f"neo4j driver creation failed: {_safe_error(exc)}"
                ) from exc
        return self.client

    async def _execute(self, query: str, parameters: Mapping[str, Any]) -> list[Any]:
        client = self._client()
        try:
            if hasattr(client, "execute_query"):
                result = await _call_execute_query(client, query, parameters, self.database)
                return _records_from_execute_result(result)
            if hasattr(client, "run"):
                result = await _maybe_await(client.run(query, **dict(parameters)))
                return await _records_from_result(result)
            session_factory = getattr(client, "session", None)
            if session_factory is None:
                raise GraphBackendError(
                    "neo4j client does not expose execute_query, run, or session"
                )
            session = session_factory(database=self.database)
            async with session:
                result = await _maybe_await(session.run(query, **dict(parameters)))
                return await _records_from_result(result)
        except GraphBackendError:
            raise
        except Exception as exc:
            raise GraphBackendError(f"neo4j operation failed: {_safe_error(exc)}") from exc


def _row_to_edge(row: Mapping[str, Any], *, tenant_id: str) -> GraphEdge:
    row_data = dict(row)
    edge_id = str(row_data.get("id") or row_data.get("edge_id"))
    metadata = dict(row_data.get("metadata") or {})
    provenance = _provenance_from_read_metadata(
        metadata, default_confidence=float(row_data.get("confidence", 1.0) or 1.0)
    )
    return GraphEdge(
        edge_id=edge_id,
        tenant_id=tenant_id,
        source_id=str(row_data.get("subject_entity_id") or row_data.get("source_id")),
        target_id=str(row_data.get("object_entity_id") or row_data.get("target_id")),
        relation_type=str(
            row_data.get("relation_type") or row_data.get("predicate") or "RELATED_TO"
        ),
        confidence=float(row_data.get("confidence", 1.0) or 1.0),
        document_id=_optional_str(row_data.get("document_id")),
        source_parent_id=_optional_str(row_data.get("source_parent_id")),
        provenance=provenance,
        evidence_links=[_row_to_evidence(row_data, tenant_id=tenant_id)]
        if row_data.get("document_id")
        else [],
        metadata=metadata,
    )


def _row_to_path(row: Mapping[str, Any], *, tenant_id: str) -> GraphPath:
    node_ids = [str(node_id) for node_id in row.get("node_ids", [])]
    edge_ids = [str(edge_id) for edge_id in row.get("edge_ids", [])]
    nodes = [GraphNode(node_id=node_id, tenant_id=tenant_id, name=node_id) for node_id in node_ids]
    edges = [
        GraphEdge(
            edge_id=edge_id,
            tenant_id=tenant_id,
            source_id=node_ids[index],
            target_id=node_ids[index + 1],
            relation_type="PATH_EDGE",
            metadata={"evidence": edge_id},
        )
        for index, edge_id in enumerate(edge_ids)
        if index + 1 < len(node_ids)
    ]
    return GraphPath(
        tenant_id=tenant_id,
        nodes=nodes,
        edges=edges,
        confidence=float(row.get("path_confidence", 1.0) or 1.0),
    )


def _row_to_evidence(row: Mapping[str, Any], *, tenant_id: str) -> EvidenceLink:
    row_data = dict(row)
    owner_id = str(row_data.get("id") or row_data.get("owner_id"))
    document_id = str(row_data.get("document_id") or f"graph-document:{owner_id}")
    chunk_id = str(
        row_data.get("source_parent_id") or row_data.get("chunk_id") or f"graph-relation:{owner_id}"
    )
    created_at = row_data.get("created_at")
    if not isinstance(created_at, datetime):
        created_at = datetime.utcnow()
    return EvidenceLink(
        evidence_id=f"graph-evidence-{uuid5(NAMESPACE_URL, tenant_id + ':' + owner_id)}",
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=owner_id,
        document_id=document_id,
        chunk_id=chunk_id,
        span_offsets=SpanOffsets(),
        weight=float(row_data.get("confidence", 1.0) or 1.0),
        extractor_id="sql-graph",
        model_id="postgres-sql",
        provider="postgres-sql-graph",
        provider_version="baseline-v1",
        citation_label=f"[G:{owner_id[:8]}]",
        created_at=created_at,
        metadata=dict(row_data.get("metadata") or {}),
    )


def _neo4j_schema_statements() -> tuple[str, ...]:
    return (
        "CREATE CONSTRAINT graph_entity_tenant_id IF NOT EXISTS FOR (n:GraphEntity) REQUIRE (n.tenant_id, n.id) IS UNIQUE",
        "CREATE CONSTRAINT graph_relation_tenant_id IF NOT EXISTS FOR ()-[r:GRAPH_RELATION]-() REQUIRE (r.tenant_id, r.id) IS UNIQUE",
        "CREATE INDEX graph_entity_tenant_name IF NOT EXISTS FOR (n:GraphEntity) ON (n.tenant_id, n.name)",
        "CREATE INDEX graph_relation_tenant_document IF NOT EXISTS FOR ()-[r:GRAPH_RELATION]-() ON (r.tenant_id, r.document_id)",
    )


def _entity_payload(entity: GraphNode | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(entity, GraphNode):
        node_id = entity.node_id
        tenant_id = entity.tenant_id
        name = entity.name
        entity_type = entity.entity_type
        metadata = _provenance_metadata(entity.provenance, entity.metadata, entity_type="entity")
    else:
        node_id = str(entity.get("node_id") or entity.get("id") or entity.get("entity_id") or "")
        tenant_id = str(entity.get("tenant_id") or "")
        name = str(entity.get("name") or node_id)
        entity_type = str(entity.get("entity_type") or entity.get("type") or "ENTITY")
        metadata = _provenance_metadata(
            None, dict(entity.get("metadata") or {}), entity_type="entity"
        )
    return {
        "node_id": str(node_id),
        "tenant_id": str(tenant_id),
        "name": str(name),
        "entity_type": str(entity_type),
        "namespace": f"tenant:{tenant_id}",
        "metadata": metadata,
    }


def _edge_payload(edge: GraphEdge | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(edge, GraphEdge):
        edge_id = edge.edge_id
        tenant_id = edge.tenant_id
        source_id = edge.source_id
        target_id = edge.target_id
        relation_type = edge.relation_type
        confidence = edge.confidence
        document_id = edge.document_id
        source_parent_id = edge.source_parent_id
        metadata = _provenance_metadata(
            edge.provenance,
            edge.metadata,
            default_confidence=edge.confidence,
            entity_type="relation",
        )
    else:
        edge_id = str(edge.get("edge_id") or edge.get("id") or "")
        tenant_id = str(edge.get("tenant_id") or "")
        source_id = str(
            edge.get("source_id") or edge.get("source") or edge.get("subject_entity_id") or ""
        )
        target_id = str(
            edge.get("target_id") or edge.get("target") or edge.get("object_entity_id") or ""
        )
        relation_type = str(edge.get("relation_type") or edge.get("type") or "RELATED_TO")
        confidence = float(edge.get("confidence", 1.0) or 1.0)
        document_id = _optional_str(edge.get("document_id"))
        source_parent_id = _optional_str(edge.get("source_parent_id"))
        metadata = _provenance_metadata(
            None,
            dict(edge.get("metadata") or {}),
            default_confidence=confidence,
            entity_type="relation",
        )
    if not edge_id:
        edge_id = str(uuid5(NAMESPACE_URL, f"{tenant_id}:{source_id}:{relation_type}:{target_id}"))
    return {
        "edge_id": str(edge_id),
        "tenant_id": str(tenant_id),
        "source_id": str(source_id),
        "target_id": str(target_id),
        "relation_type": str(relation_type),
        "confidence": float(confidence),
        "document_id": document_id,
        "source_parent_id": source_parent_id,
        "namespace": f"tenant:{tenant_id}",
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
        raise GraphBackendError(f"{entity_type} graph writes require provenance metadata") from exc


def _provenance_from_read_metadata(
    metadata: dict[str, Any], *, default_confidence: float | None = None
) -> TripleProvenance | None:
    try:
        return TripleProvenance.from_metadata(metadata, default_confidence=default_confidence)
    except ValueError:
        metadata.setdefault("provenance_status", "missing_or_malformed")
        return None


def _payload_to_edge_row(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": payload.get("edge_id"),
        "tenant_id": payload.get("tenant_id"),
        "subject_entity_id": payload.get("source_id"),
        "object_entity_id": payload.get("target_id"),
        "relation_type": payload.get("relation_type"),
        "confidence": payload.get("confidence", 1.0),
        "document_id": payload.get("document_id"),
        "source_parent_id": payload.get("source_parent_id"),
        "metadata": dict(payload.get("metadata") or {}),
    }


def _filter_edges(edges: list[GraphEdge], *, filters: Mapping[str, Any] | None) -> list[GraphEdge]:
    min_confidence = _filter_float(filters, "min_confidence")
    require_provenance = _filter_bool(filters, "require_provenance")
    filtered = edges
    if min_confidence is not None:
        filtered = [edge for edge in filtered if edge.confidence >= min_confidence]
    if require_provenance:
        filtered = [edge for edge in filtered if edge.has_provenance]
    return filtered


def _filter_paths(paths: list[GraphPath], *, filters: Mapping[str, Any] | None) -> list[GraphPath]:
    min_confidence = _filter_float(filters, "min_confidence")
    require_provenance = _filter_bool(filters, "require_provenance")
    filtered = paths
    if min_confidence is not None:
        filtered = [path for path in filtered if path.confidence >= min_confidence]
    if require_provenance:
        filtered = [path for path in filtered if all(edge.has_provenance for edge in path.edges)]
    return filtered


def _filter_float(filters: Mapping[str, Any] | None, key: str) -> float | None:
    if filters is None or key not in filters:
        return None
    value = float(filters[key])
    if not 0.0 <= value <= 1.0:
        raise GraphBackendError(f"{key} must be between 0.0 and 1.0")
    return value


def _filter_bool(filters: Mapping[str, Any] | None, key: str) -> bool:
    if filters is None:
        return False
    return bool(filters.get(key, False))


def _record_to_search_result(record: Any, *, tenant_id: str) -> SearchResult:
    if isinstance(record, SearchResult):
        return _coerce_result(record, tenant_id)
    node = _record_get(record, "node", record)
    data = _graph_object_data(node)
    key = data.get("chunk_id") or data.get("id") or data.get("node_id") or id(record)
    name = str(data.get("name") or data.get("text") or data.get("content") or key)
    match_count = _score_float(_record_get(record, "match_count", data.get("score", 1.0)))
    result = SearchResult(
        chunk_id=_stable_uuid(key),
        parent_id=_stable_uuid(data.get("parent_id") or f"parent:{key}"),
        document_id=_stable_uuid(data.get("document_id") or f"document:{key}"),
        text=str(data.get("text") or f"graph:{name}"),
        modality=Modality.TEXT,
        source_channel=SearchChannel.GRAPH,
        metadata={
            "tenant_id": tenant_id,
            "provider": "neo4j",
            "source_object_id": str(key),
            "entity_type": str(data.get("entity_type") or data.get("type") or "ENTITY"),
            **dict(data.get("metadata") or {}),
        },
    )
    result.graph_score = match_count
    result.final_score = match_count
    result.rrf_score = match_count
    return result


def _record_to_node(record: Any, *, tenant_id: str) -> GraphNode:
    data = _graph_object_data(_record_get(record, "node", record))
    return GraphNode(
        node_id=str(data.get("id") or data.get("node_id") or ""),
        tenant_id=str(data.get("tenant_id") or tenant_id),
        name=str(data.get("name") or data.get("id") or ""),
        entity_type=str(data.get("entity_type") or data.get("type") or "ENTITY"),
        metadata=dict(data.get("metadata") or {}),
    )


def _record_to_edge(record: Any, *, tenant_id: str) -> GraphEdge:
    return _row_to_edge(_record_to_edge_mapping(record), tenant_id=tenant_id)


def _record_to_edge_mapping(record: Any) -> dict[str, Any]:
    edge = _graph_object_data(_record_get(record, "edge", record))
    source = _graph_object_data(_record_get(record, "source", {}))
    target = _graph_object_data(_record_get(record, "target", {}))
    return {
        "id": edge.get("id") or edge.get("edge_id"),
        "tenant_id": edge.get("tenant_id"),
        "subject_entity_id": source.get("id") or edge.get("source_id") or edge.get("source"),
        "object_entity_id": target.get("id") or edge.get("target_id") or edge.get("target"),
        "relation_type": edge.get("relation_type") or edge.get("type") or "RELATED_TO",
        "confidence": edge.get("confidence", 1.0),
        "document_id": edge.get("document_id"),
        "source_parent_id": edge.get("source_parent_id"),
        "created_at": edge.get("created_at"),
        "metadata": dict(edge.get("metadata") or {}),
    }


def _record_to_path(record: Any, *, tenant_id: str) -> GraphPath:
    nodes = [
        _node_from_graph_object(node, tenant_id=tenant_id)
        for node in _record_get(record, "nodes", [])
    ]
    raw_edges = list(_record_get(record, "edges", []))
    edges: list[GraphEdge] = []
    for index, raw_edge in enumerate(raw_edges):
        edge_data = _graph_object_data(raw_edge)
        source_id = (
            nodes[index].node_id if index < len(nodes) else str(edge_data.get("source_id") or "")
        )
        target_id = (
            nodes[index + 1].node_id
            if index + 1 < len(nodes)
            else str(edge_data.get("target_id") or "")
        )
        edges.append(
            GraphEdge(
                edge_id=str(edge_data.get("id") or edge_data.get("edge_id") or id(raw_edge)),
                tenant_id=tenant_id,
                source_id=source_id,
                target_id=target_id,
                relation_type=str(
                    edge_data.get("relation_type") or edge_data.get("type") or "PATH_EDGE"
                ),
                confidence=float(edge_data.get("confidence", 1.0) or 1.0),
                document_id=_optional_str(edge_data.get("document_id")),
                source_parent_id=_optional_str(edge_data.get("source_parent_id")),
                evidence_links=[_row_to_evidence(edge_data, tenant_id=tenant_id)]
                if edge_data.get("document_id")
                else [],
                metadata=dict(edge_data.get("metadata") or {"evidence": edge_data.get("id")}),
            )
        )
    return GraphPath(
        tenant_id=tenant_id,
        nodes=nodes,
        edges=edges,
        confidence=float(_record_get(record, "path_confidence", 1.0) or 1.0),
    )


def _node_from_graph_object(value: Any, *, tenant_id: str) -> GraphNode:
    data = _graph_object_data(value)
    return GraphNode(
        node_id=str(data.get("id") or data.get("node_id") or id(value)),
        tenant_id=str(data.get("tenant_id") or tenant_id),
        name=str(data.get("name") or data.get("id") or id(value)),
        entity_type=str(data.get("entity_type") or data.get("type") or "ENTITY"),
        metadata=dict(data.get("metadata") or {}),
    )


async def _call_execute_query(
    client: Any, query: str, parameters: Mapping[str, Any], database: str
) -> Any:
    try:
        return await _maybe_await(
            client.execute_query(query, parameters_=dict(parameters), database_=database)
        )
    except TypeError:
        return await _maybe_await(client.execute_query(query, dict(parameters), database=database))


def _records_from_execute_result(result: Any) -> list[Any]:
    if isinstance(result, tuple) and result:
        return list(result[0] or [])
    if isinstance(result, Mapping):
        records = result.get("records") or result.get("data") or result.get("result")
        return list(records or [])
    records = getattr(result, "records", None)
    if records is not None:
        return list(records)
    return list(result or [])


async def _records_from_result(result: Any) -> list[Any]:
    data = getattr(result, "data", None)
    if data is not None:
        return list(await _maybe_await(data()))
    values = getattr(result, "values", None)
    if values is not None:
        return list(await _maybe_await(values()))
    return list(result or [])


def _record_get(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    if hasattr(record, "get"):
        try:
            return record.get(key, default)
        except TypeError:
            pass
    try:
        return record[key]
    except (KeyError, IndexError, TypeError):
        return getattr(record, key, default)


def _graph_object_data(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    data = getattr(value, "data", None)
    if callable(data):
        raw = data()
        if isinstance(raw, Mapping):
            return dict(raw)
    items = getattr(value, "items", None)
    if callable(items):
        raw_items = items()
        if isinstance(raw_items, Mapping):
            return dict(raw_items)
        if hasattr(raw_items, "__iter__"):
            iterable = cast(Iterable[tuple[object, object]], raw_items)
            return {str(key): item for key, item in iterable}
    if hasattr(value, "_properties"):
        return dict(value._properties)
    return {"id": str(value)} if value is not None else {}


def _safe_error(exc: BaseException) -> str:
    message = str(exc) or exc.__class__.__name__
    for secret in (os.getenv("NEO4J_PASSWORD", ""),):
        if secret:
            message = message.replace(secret, "<redacted>")
    for marker in ("password", "credentials", "auth"):
        if marker in message.lower():
            return f"{exc.__class__.__name__}: <redacted>"
    return message


def _coerce_result(result: Any, tenant_id: str) -> SearchResult:
    if isinstance(result, SearchResult):
        result.source_channel = SearchChannel.GRAPH
        result.metadata.setdefault("tenant_id", tenant_id)
        return result
    if isinstance(result, Mapping):
        key = result.get("chunk_id") or result.get("id") or id(result)
        text = str(result.get("text") or result.get("content") or "")
        score = _score_float(result.get("score"))
    else:
        key = getattr(result, "chunk_id", None) or getattr(result, "id", None) or id(result)
        text = str(getattr(result, "text", None) or getattr(result, "content", ""))
        score = _score_float(getattr(result, "score", None))
    coerced = SearchResult(
        chunk_id=_stable_uuid(key),
        parent_id=_stable_uuid(f"parent:{key}"),
        document_id=_stable_uuid(f"document:{key}"),
        text=text,
        modality=Modality.TEXT,
        source_channel=SearchChannel.GRAPH,
        metadata={"tenant_id": tenant_id, "source_object_id": str(key)},
    )
    coerced.graph_score = score
    coerced.final_score = score
    coerced.rrf_score = score
    return coerced


def _coerce_edge(edge: Any, tenant_id: str) -> GraphEdge:
    if isinstance(edge, GraphEdge):
        return edge
    if isinstance(edge, Mapping):
        return _row_to_edge(edge, tenant_id=tenant_id)
    return GraphEdge(
        edge_id=str(getattr(edge, "edge_id", getattr(edge, "id", id(edge)))),
        tenant_id=tenant_id,
        source_id=str(getattr(edge, "source_id", "")),
        target_id=str(getattr(edge, "target_id", "")),
        relation_type=str(getattr(edge, "relation_type", "RELATED_TO")),
        confidence=float(getattr(edge, "confidence", 1.0) or 1.0),
    )


def _assert_tenant_namespace(
    *,
    tenant_id: str,
    namespace: str | None,
    filters: Mapping[str, Any] | None = None,
    namespace_prefix: str = "tenant",
) -> None:
    if not tenant_id.strip():
        raise GraphBackendError("tenant_id is required for graph store calls")
    requested_tenant = _filter_str(filters, "tenant_id")
    if requested_tenant is not None and requested_tenant != tenant_id:
        raise GraphBackendError(
            f"tenant namespace mismatch: request tenant {tenant_id}, filter tenant {requested_tenant}"
        )
    if namespace is None:
        return
    expected = f"{namespace_prefix}:{tenant_id}"
    if namespace != expected:
        raise GraphBackendError(
            f"tenant namespace mismatch: request namespace {namespace}, expected {expected}"
        )


def _filter_str(filters: Mapping[str, Any] | None, key: str) -> str | None:
    if not filters or key not in filters or filters[key] is None:
        return None
    return str(filters[key])


def _bounded_graph_depth(requested_depth: int, max_depth_cap: int) -> int:
    depth = max(1, int(requested_depth))
    if depth > max_depth_cap:
        raise GraphBackendError(f"graph depth {depth} exceeds runtime budget {max_depth_cap}")
    return depth


def _bounded_graph_limit(requested_limit: int, max_path_cap: int) -> int:
    limit = max(1, int(requested_limit))
    if limit > max_path_cap:
        raise GraphBackendError(f"graph path limit {limit} exceeds runtime budget {max_path_cap}")
    return limit


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _score_float(value: object) -> float:
    if isinstance(value, int | float | str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _stable_uuid(value: object) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except ValueError:
        return uuid5(NAMESPACE_URL, f"triple-hybrid-rag:graph:{value}")


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class GraphBackend(Protocol):
    """Interface for graph data-store backends.

    Every registered graph backend must satisfy this protocol so that
    ``GraphDBRouter`` can dispatch tenant-scoped calls interchangeably.
    """

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]: ...

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]: ...

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]: ...

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphPath]: ...

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]: ...

    async def close(self) -> None: ...


class GraphDBRouter:
    """Multi-backend graph router that selects a backend per tenant.

    Usage::

        router = GraphDBRouter(default_backend="sql_fallback")
        router.register_backend("sql_fallback", sql_adapter)
        router.register_backend("neo4j", neo4j_store)

        backend = router.get_backend("tenant-42")  # → sql_adapter
        router.set_tenant_backend("tenant-42", "neo4j")
        backend = router.get_backend("tenant-42")  # → neo4j_store
    """

    def __init__(self, default_backend: str = "sql_fallback") -> None:
        self._backends: dict[str, GraphBackend] = {}
        self._tenant_map: dict[str, str] = {}
        self._default_backend: str = default_backend

    # ── public API ──────────────────────────────────────────────────────────

    def register_backend(self, name: str, backend: GraphBackend) -> None:
        """Register a named backend instance for later dispatch."""
        self._backends[name] = backend

    def set_tenant_backend(self, tenant_id: str, backend_name: str) -> None:
        """Pin a specific tenant to a registered backend.

        Raises ``GraphBackendError`` if *backend_name* has not been
        registered yet.
        """
        if backend_name not in self._backends:
            raise GraphBackendError(
                f"Graph backend {backend_name!r} is not registered; "
                f"registered backends: {set(self._backends)}"
            )
        self._tenant_map[tenant_id] = backend_name

    def get_backend(self, tenant_id: str) -> GraphBackend:
        """Return the backend assigned to *tenant_id*.

        Falls back to the router-level default if no per-tenant mapping
        has been set.
        """
        backend_name = self._tenant_map.get(tenant_id, self._default_backend)
        if backend_name not in self._backends:
            raise GraphBackendError(
                f"Graph backend {backend_name!r} is not registered for "
                f"tenant {tenant_id!r}; registered backends: {set(self._backends)}"
            )
        return self._backends[backend_name]

    def registered_backends(self) -> frozenset[str]:
        """Return the set of registered backend names."""
        return frozenset(self._backends)

    def tenant_backend(self, tenant_id: str) -> str:
        """Return the backend name assigned to *tenant_id*, or the default."""
        return self._tenant_map.get(tenant_id, self._default_backend)


__all__ = [
    "GraphBackend",
    "GraphBackendError",
    "GraphBackendHealth",
    "GraphDBRouter",
    "GraphEdge",
    "GraphNode",
    "GraphPath",
    "Neo4jGraphStore",
    "SQLGraphStoreAdapter",
]
