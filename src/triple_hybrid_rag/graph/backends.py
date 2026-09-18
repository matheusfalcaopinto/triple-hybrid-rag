"""Graph backend adapters for SQL baseline and optional SDK-backed stores.

PostgreSQL remains the required graph baseline. Optional graph backends are
SDK-free at import time and require explicit client injection before use.
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.sql_fallback import GraphProjectionProvider, SQLGraphFallback
from triple_hybrid_rag.graph.temporal_decay import TemporalDecayPolicy
from triple_hybrid_rag.tenant import TenantScopedPool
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
        temporal_decay_policy: TemporalDecayPolicy | None = None,
        config: RAGConfig | None = None,
    ) -> None:
        self.pool: asyncpg.Pool | Any = pool
        self.namespace_prefix: str = namespace_prefix
        self.max_depth_cap = max(1, int(max_depth_cap))
        self.max_path_cap = max(1, int(max_path_cap))
        self._fallback: SQLGraphFallback = SQLGraphFallback(
            pool,
            event_projection_provider=event_projection_provider,
            temporal_decay_policy=temporal_decay_policy,
            config=config,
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
        requested_depth = _filter_graph_depth(filters)
        if requested_depth is not None:
            _bounded_graph_depth(requested_depth, self.max_depth_cap)
        timeout_seconds = _filter_positive_float(filters, "timeout_seconds")
        if timeout_seconds is None:
            timeout_seconds = _filter_positive_float(filters, "timeout")
        keywords = [term for term in query.split() if term]
        results = await self._fallback.find_related_chunks(
            keywords,
            tenant_id=tenant_id,
            limit=top_k,
            topic_id=_filter_str(filters, "topic_id"),
            collection=_filter_str(filters, "collection"),
            temporal_decay_reference_timestamp=_filter_datetime(
                filters, "temporal_decay_reference_timestamp"
            ),
            timeout_seconds=timeout_seconds,
        )
        for result in results:
            result.metadata.setdefault("tenant_id", tenant_id)
            result.metadata.setdefault("provider", "postgres-sql-graph")
        return cast(list[SearchResult], results)

    async def list_nodes(
        self,
        *,
        tenant_id: str,
        limit: int = 200,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphNode]:
        """Return tenant-scoped entity nodes from the canonical SQL graph."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        async with TenantScopedPool(self.pool).for_tenant(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT e.*, COALESCE(mentions.mention_count, 0) AS mention_count
                FROM rag_entities e
                LEFT JOIN LATERAL (
                    SELECT COUNT(*)::integer AS mention_count
                    FROM rag_entity_mentions m
                    WHERE m.tenant_id = e.tenant_id AND m.entity_id = e.id
                ) mentions ON true
                WHERE e.tenant_id = $1
                ORDER BY e.name ASC, e.id ASC
                LIMIT $2
                """,
                tenant_id,
                limit,
            )
        return _filter_nodes(
            [_record_to_node(row, tenant_id=tenant_id) for row in rows], filters=filters
        )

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
        async with TenantScopedPool(self.pool).for_tenant(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, tenant_id, document_id, source_parent_id, confidence, metadata, created_at
                FROM rag_relations
                WHERE tenant_id = $1
                  AND id = $2::uuid
                  AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
                """,
                tenant_id,
                owner_id,
            )
        return _evidence_links_from_rows(rows, tenant_id=tenant_id)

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
        async with TenantScopedPool(self.pool).for_tenant(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                WITH RECURSIVE walk AS (
                    SELECT r.*, 1 AS depth, ARRAY[r.subject_entity_id, r.object_entity_id] AS visited
                    FROM rag_relations r
                    WHERE r.tenant_id = $1
                      AND r.subject_entity_id = $2::uuid
                      AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
                    UNION ALL
                    SELECT r.*, walk.depth + 1, walk.visited || r.object_entity_id
                    FROM rag_relations r
                    JOIN walk ON r.subject_entity_id = walk.object_entity_id
                    WHERE r.tenant_id = $1
                      AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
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
        async with TenantScopedPool(self.pool).for_tenant(tenant_id).acquire() as conn:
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
                    WHERE r.tenant_id = $1
                      AND r.subject_entity_id = $2::uuid
                      AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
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
                      AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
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
        async with TenantScopedPool(self.pool).for_tenant(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT *
                FROM rag_relations
                WHERE tenant_id = $1
                  AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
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
                n.metadata_json = entity.metadata_json,
                n.metadata_vault_id = entity.metadata_vault_id,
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
                          source.namespace = edge.namespace,
                          source.metadata_json = '{}', source.metadata_vault_id = null
            MERGE (target:GraphEntity {id: edge.target_id, tenant_id: edge.tenant_id})
            ON CREATE SET target.name = edge.target_id, target.entity_type = 'ENTITY',
                          target.namespace = edge.namespace,
                          target.metadata_json = '{}', target.metadata_vault_id = null
            MERGE (source)-[r:GRAPH_RELATION {id: edge.edge_id, tenant_id: edge.tenant_id}]->(target)
            ON CREATE SET r.created_at = datetime()
            SET r.relation_type = edge.relation_type,
                r.confidence = edge.confidence,
                r.document_id = edge.document_id,
                r.source_parent_id = edge.source_parent_id,
                r.metadata_json = edge.metadata_json,
                r.metadata_vault_id = edge.metadata_vault_id,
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

    async def list_nodes(
        self,
        *,
        tenant_id: str,
        limit: int = 200,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphNode]:
        """Return dashboard graph nodes from the tenant-scoped Neo4j graph."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        raw = await self._execute(
            """
            MATCH (n:GraphEntity {tenant_id: $tenant_id})
            WHERE ($entity_type IS NULL OR n.entity_type = $entity_type)
              AND ($vault_id IS NULL OR n.metadata_vault_id = $vault_id)
            OPTIONAL MATCH (n)-[r:GRAPH_RELATION {tenant_id: $tenant_id}]-()
            RETURN n AS node, count(DISTINCT r) AS mention_count
            ORDER BY n.name ASC, n.id ASC
            LIMIT $limit
            """,
            {
                "tenant_id": tenant_id,
                "entity_type": _filter_str(filters, "entity_type"),
                "vault_id": _filter_str(filters, "vault_id"),
                "limit": limit,
            },
        )
        return _filter_nodes(
            [_record_to_node(record, tenant_id=tenant_id) for record in raw], filters=filters
        )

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
        return _evidence_links_from_rows(
            [_record_to_edge_mapping(record) for record in raw], tenant_id=tenant_id
        )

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
    metadata = _metadata_from_graph_data(row_data)
    confidence = _confidence_value(row_data.get("confidence"), field_name="relation confidence")
    provenance = _provenance_from_read_metadata(metadata, default_confidence=confidence)
    evidence_links = _declared_evidence_links(
        metadata.get("evidence_links"), tenant_id=tenant_id, edge_id=edge_id
    )
    if not evidence_links:
        evidence_link = _row_to_evidence(row_data, tenant_id=tenant_id)
        evidence_links = [evidence_link] if evidence_link is not None else []
    return GraphEdge(
        edge_id=edge_id,
        tenant_id=tenant_id,
        source_id=str(row_data.get("subject_entity_id") or row_data.get("source_id")),
        target_id=str(row_data.get("object_entity_id") or row_data.get("target_id")),
        relation_type=str(
            row_data.get("relation_type") or row_data.get("predicate") or "RELATED_TO"
        ),
        confidence=confidence,
        document_id=_relation_storage_identifier(
            "document_id", row_data.get("document_id"), metadata.get("document_id")
        ),
        source_parent_id=_relation_storage_identifier(
            "source_parent_id",
            row_data.get("source_parent_id"),
            metadata.get("source_parent_id"),
        ),
        provenance=provenance,
        evidence_links=evidence_links,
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


def _evidence_links_from_rows(
    rows: Iterable[Mapping[str, Any]], *, tenant_id: str
) -> list[EvidenceLink]:
    links: list[EvidenceLink] = []
    for row in rows:
        metadata = _metadata_from_graph_data(row)
        declared = _declared_evidence_links(
            metadata.get("evidence_links"),
            tenant_id=tenant_id,
            edge_id=str(row.get("id") or row.get("owner_id")),
        )
        if declared:
            links.extend(declared)
            continue
        link = _row_to_evidence(row, tenant_id=tenant_id)
        if link is not None:
            links.append(link)
    return links


def _row_to_evidence(row: Mapping[str, Any], *, tenant_id: str) -> EvidenceLink | None:
    row_data = dict(row)
    metadata = _metadata_from_graph_data(row_data)
    owner_id = str(row_data.get("id") or row_data.get("owner_id"))
    document_id = _matching_source_identifier(
        "document_id", row_data.get("document_id"), metadata.get("document_id")
    )
    chunk_id = _matching_source_identifier(
        "chunk_id", row_data.get("chunk_id"), metadata.get("chunk_id")
    )
    if not document_id or not chunk_id:
        return None
    occurrence_id = _matching_source_identifier(
        "occurrence_id", row_data.get("occurrence_id"), metadata.get("occurrence_id")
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
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(),
        weight=_confidence_value(row_data.get("confidence"), field_name="evidence confidence"),
        extractor_id="sql-graph",
        model_id="postgres-sql",
        provider="postgres-sql-graph",
        provider_version="baseline-v1",
        citation_label=f"[G:{owner_id[:8]}]",
        created_at=created_at,
        metadata=metadata,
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
        "metadata_json": _metadata_json(metadata),
        "metadata_vault_id": _metadata_vault_id(metadata),
    }


def _edge_payload(edge: GraphEdge | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(edge, GraphEdge):
        edge_id = edge.edge_id
        tenant_id = edge.tenant_id
        source_id = edge.source_id
        target_id = edge.target_id
        relation_type = edge.relation_type
        confidence = _confidence_value(edge.confidence, field_name="relation confidence")
        relation_metadata = dict(edge.metadata)
        _merge_relation_identifier(
            relation_metadata, "document_id", edge.document_id, edge.metadata.get("document_id")
        )
        _merge_relation_identifier(
            relation_metadata,
            "source_parent_id",
            edge.source_parent_id,
            edge.metadata.get("source_parent_id"),
        )
        if edge.provenance is not None:
            _raise_on_conflicting_relation_source_ids(
                relation_metadata, edge.provenance.to_metadata()
            )
            for key in ("document_id", "chunk_id", "occurrence_id"):
                _merge_relation_identifier(relation_metadata, key, getattr(edge.provenance, key))
        _merge_typed_evidence_links(
            relation_metadata,
            edge.evidence_links,
            tenant_id=tenant_id,
            edge_id=str(edge_id),
        )
        _validate_relation_evidence_link_mappings(
            relation_metadata.get("evidence_links"), tenant_id=tenant_id, edge_id=str(edge_id)
        )
        metadata = _provenance_metadata(
            edge.provenance,
            relation_metadata,
            default_confidence=confidence,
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
        confidence = _confidence_value(edge.get("confidence"), field_name="relation confidence")
        relation_metadata = dict(edge.get("metadata") or {})
        for key in ("document_id", "source_parent_id", "chunk_id", "occurrence_id"):
            _merge_relation_identifier(
                relation_metadata, key, edge.get(key), relation_metadata.get(key)
            )
        _merge_relation_identifier_sequence(
            relation_metadata, "evidence_ids", edge.get("evidence_ids")
        )
        _merge_typed_evidence_links(
            relation_metadata,
            edge.get("evidence_links"),
            tenant_id=tenant_id,
            edge_id=str(edge_id),
        )
        _validate_relation_evidence_link_mappings(
            relation_metadata.get("evidence_links"), tenant_id=tenant_id, edge_id=str(edge_id)
        )
        metadata = _provenance_metadata(
            None,
            relation_metadata,
            default_confidence=confidence,
            entity_type="relation",
        )
    if not edge_id:
        edge_id = str(uuid5(NAMESPACE_URL, f"{tenant_id}:{source_id}:{relation_type}:{target_id}"))
    document_id = _relation_storage_identifier("document_id", metadata.get("document_id"))
    source_parent_id = _relation_storage_identifier(
        "source_parent_id", metadata.get("source_parent_id")
    )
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
        "metadata_json": _metadata_json(metadata),
        "metadata_vault_id": _metadata_vault_id(metadata),
    }


def _metadata_json(metadata: Mapping[str, Any]) -> str:
    return json.dumps(dict(metadata), sort_keys=True, separators=(",", ":"), default=str)


def _metadata_vault_id(metadata: Mapping[str, Any]) -> str | None:
    obsidian = metadata.get("obsidian")
    if isinstance(obsidian, Mapping):
        value = obsidian.get("vault_id")
        return str(value) if value is not None else None
    return None


def _relation_storage_identifier(field_name: str, *values: Any) -> str | None:
    try:
        return _matching_source_identifier(field_name, *values)
    except GraphBackendError as exc:
        message = str(exc)
        if "conflicting" in message:
            raise GraphBackendError(f"conflicting relation storage {field_name}") from exc
        raise GraphBackendError(f"malformed relation storage {field_name}") from exc


def _merge_relation_identifier(metadata: dict[str, Any], field_name: str, *values: Any) -> None:
    value = _matching_source_identifier(field_name, metadata.get(field_name), *values)
    if value is not None:
        metadata[field_name] = value


def _merge_relation_identifier_sequence(
    metadata: dict[str, Any], field_name: str, value: Any
) -> None:
    if value is None:
        return
    incoming = _source_identifier_sequence(value, field_name=field_name)
    current = _source_identifier_sequence(metadata.get(field_name), field_name=field_name)
    if current and incoming and current != incoming:
        raise GraphBackendError(f"conflicting relation provenance {field_name}")
    if incoming:
        metadata[field_name] = list(incoming)


def _merge_unique_typed_evidence_identifier(
    metadata: dict[str, Any], field_name: str, values: Sequence[str]
) -> bool:
    # Infer only a common, complete prefix of document / chunk / occurrence.
    # A corroborating document cannot supply the primary document's child.
    unique_values = tuple(dict.fromkeys(values))
    if len(unique_values) != 1 or not unique_values[0]:
        return False
    existing = _matching_source_identifier(field_name, metadata.get(field_name))
    if existing is not None:
        return existing == unique_values[0]
    metadata[field_name] = unique_values[0]
    return True


def _validate_relation_evidence_link_mapping(
    item: Mapping[str, Any], *, tenant_id: str, edge_id: str
) -> None:
    link_tenant = _matching_source_identifier("evidence_links.tenant_id", item.get("tenant_id"))
    if link_tenant is not None and link_tenant != tenant_id:
        raise GraphBackendError("relation evidence link tenant mismatch")
    owner_type = item.get("owner_type")
    if owner_type is not None:
        try:
            if ArtifactKind(str(owner_type)) != ArtifactKind.RELATION:
                raise GraphBackendError("relation evidence link owner_type must be relation")
        except ValueError as exc:
            raise GraphBackendError("relation evidence link owner_type must be relation") from exc
    link_owner = _matching_source_identifier("evidence_links.owner_id", item.get("owner_id"))
    if link_owner is not None and link_owner != edge_id:
        raise GraphBackendError("relation evidence link owner mismatch")


def _validate_relation_evidence_link_mappings(value: Any, *, tenant_id: str, edge_id: str) -> None:
    if value is None:
        return
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise GraphBackendError("malformed relation provenance evidence_links")
    for item in value:
        if not isinstance(item, Mapping):
            raise GraphBackendError("malformed relation provenance evidence_links")
        _validate_relation_evidence_link_mapping(item, tenant_id=tenant_id, edge_id=edge_id)


def _declared_evidence_links(value: Any, *, tenant_id: str, edge_id: str) -> list[EvidenceLink]:
    _validate_relation_evidence_link_mappings(value, tenant_id=tenant_id, edge_id=edge_id)
    if value is None:
        return []
    _evidence_link_sources(value, field_name="evidence_links")
    links: list[EvidenceLink] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise GraphBackendError("malformed relation provenance evidence_links")
        if not _mapping_has_complete_evidence_link_contract(item):
            continue
        try:
            link = EvidenceLink.from_dict(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise GraphBackendError("malformed relation provenance evidence_links") from exc
        if link.tenant_id != tenant_id:
            raise GraphBackendError("relation evidence link tenant mismatch")
        if link.owner_type != ArtifactKind.RELATION:
            raise GraphBackendError("relation evidence link owner_type must be relation")
        if link.owner_id != edge_id:
            raise GraphBackendError("relation evidence link owner mismatch")
        links.append(link)
    return links


def _mapping_has_complete_evidence_link_contract(item: Mapping[str, Any]) -> bool:
    required = (
        "evidence_id",
        "tenant_id",
        "owner_type",
        "owner_id",
        "document_id",
        "chunk_id",
        "span_offsets",
        "weight",
        "extractor_id",
        "model_id",
        "provider",
        "provider_version",
        "citation_label",
        "created_at",
    )
    return all(key in item for key in required)


def _merge_typed_evidence_links(
    metadata: dict[str, Any],
    value: object,
    *,
    tenant_id: str,
    edge_id: str,
) -> None:
    if value is None:
        return
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise GraphBackendError("malformed relation provenance evidence_links")
    if not value:
        return
    serialized: list[dict[str, Any]] = []
    typed_document_ids: list[str] = []
    typed_chunk_ids: list[str] = []
    typed_occurrence_ids: list[str] = []
    for item in value:
        if isinstance(item, EvidenceLink):
            if item.tenant_id != tenant_id:
                raise GraphBackendError("relation evidence link tenant mismatch")
            if item.owner_type != ArtifactKind.RELATION:
                raise GraphBackendError("relation evidence link owner_type must be relation")
            if item.owner_id != edge_id:
                raise GraphBackendError("relation evidence link owner mismatch")
            typed_document_ids.append(
                _matching_source_identifier("evidence_links.document_id", item.document_id) or ""
            )
            typed_chunk_ids.append(
                _matching_source_identifier("evidence_links.chunk_id", item.chunk_id) or ""
            )
            occurrence_id = _matching_source_identifier(
                "evidence_links.occurrence_id", item.occurrence_id
            )
            typed_occurrence_ids.append(occurrence_id or "")
            serialized.append(dict(item.to_dict()))
        elif isinstance(item, Mapping):
            _validate_relation_evidence_link_mapping(item, tenant_id=tenant_id, edge_id=edge_id)
            serialized.append(dict(item))
        else:
            raise GraphBackendError("malformed relation provenance evidence_links")
    _evidence_link_sources(serialized, field_name="evidence_links")
    for field_name, identifiers in (
        ("document_id", typed_document_ids),
        ("chunk_id", typed_chunk_ids),
        ("occurrence_id", typed_occurrence_ids),
    ):
        if not _merge_unique_typed_evidence_identifier(metadata, field_name, identifiers):
            break
    current = metadata.get("evidence_links")
    if current is not None:
        _evidence_link_sources(current, field_name="evidence_links")
        if current != serialized:
            raise GraphBackendError("conflicting relation provenance evidence_links")
    metadata["evidence_links"] = serialized


def _metadata_from_graph_data(data: Mapping[str, Any]) -> dict[str, Any]:
    metadata = data.get("metadata")
    if isinstance(metadata, Mapping):
        return dict(metadata)
    if isinstance(metadata, str) and metadata:
        try:
            decoded = json.loads(metadata)
        except json.JSONDecodeError:
            return {"metadata_parse_error": "invalid_json"}
        return dict(decoded) if isinstance(decoded, Mapping) else {}
    metadata_json = data.get("metadata_json")
    if isinstance(metadata_json, str) and metadata_json:
        try:
            decoded = json.loads(metadata_json)
        except json.JSONDecodeError:
            return {"metadata_parse_error": "invalid_json"}
        return dict(decoded) if isinstance(decoded, Mapping) else {}
    return {}


def _provenance_metadata(
    provenance: TripleProvenance | None,
    metadata: Mapping[str, Any],
    *,
    entity_type: str,
    default_confidence: float | None = None,
) -> dict[str, Any]:
    values = _metadata_from_graph_data({"metadata": metadata})
    try:
        if provenance is not None:
            provenance_values = {
                key: value
                for key, value in provenance.to_metadata().items()
                if _provenance_value_present(value)
            }
            if entity_type == "relation":
                _raise_on_conflicting_relation_source_ids(values, provenance_values)
            merged = values | provenance_values
        else:
            provenance_values = {
                key: value
                for key, value in TripleProvenance.from_metadata(
                    values, default_confidence=default_confidence
                )
                .to_metadata()
                .items()
                if _provenance_value_present(value)
            }
            merged = provenance_values | values
    except GraphBackendError:
        raise
    except ValueError as exc:
        raise GraphBackendError(f"{entity_type} graph writes require provenance metadata") from exc
    if entity_type == "relation" and not _has_relation_source_handle(merged):
        raise GraphBackendError(
            "relation graph writes require provenance metadata with a source handle"
        )
    return merged


def _raise_on_conflicting_relation_source_ids(
    metadata: Mapping[str, Any], provenance_metadata: Mapping[str, Any]
) -> None:
    for key in ("source", "document_id", "chunk_id", "occurrence_id"):
        try:
            metadata_value = _matching_source_identifier(key, metadata.get(key))
            provenance_value = _matching_source_identifier(key, provenance_metadata.get(key))
        except GraphBackendError as exc:
            raise GraphBackendError(f"malformed relation provenance {key}") from exc
        if metadata_value and provenance_value and metadata_value != provenance_value:
            raise GraphBackendError(f"conflicting relation provenance {key}")
    metadata_evidence = set(
        _source_identifier_sequence(metadata.get("evidence_ids"), field_name="evidence_ids")
    )
    provenance_evidence = set(
        _source_identifier_sequence(
            provenance_metadata.get("evidence_ids"), field_name="evidence_ids"
        )
    )
    if metadata_evidence and provenance_evidence and metadata_evidence != provenance_evidence:
        raise GraphBackendError("conflicting relation provenance evidence_ids")


def _confidence_value(value: Any, *, field_name: str, default: float = 1.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise GraphBackendError(f"{field_name} must be numeric")
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise GraphBackendError(f"{field_name} must be numeric") from exc
    if not isfinite(confidence):
        raise GraphBackendError(f"{field_name} must be finite")
    if confidence < 0.0 or confidence > 1.0:
        raise GraphBackendError(f"{field_name} must be between 0 and 1")
    return confidence


def _provenance_value_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list | tuple | set):
        return bool(value)
    return True


def _source_identifier(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, UUID):
        return str(value)
    return None


def _matching_source_identifier(field_name: str, *values: Any) -> str | None:
    identifiers: list[str] = []
    for value in values:
        identifier = _source_identifier(value)
        if identifier is None:
            if _provenance_value_present(value):
                raise GraphBackendError(f"malformed relation evidence {field_name}")
            continue
        if identifier not in identifiers:
            identifiers.append(identifier)
    if len(identifiers) > 1:
        raise GraphBackendError(f"conflicting relation evidence {field_name}")
    return identifiers[0] if identifiers else None


def _source_identifier_sequence(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise GraphBackendError(f"malformed relation provenance {field_name}")
    identifiers: list[str] = []
    for item in value:
        identifier = _source_identifier(item)
        if identifier is None:
            raise GraphBackendError(f"malformed relation provenance {field_name}")
        identifiers.append(identifier)
    return tuple(identifiers)


def _evidence_link_sources(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        return ()
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        return ()
    identifiers: list[str] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise GraphBackendError(f"malformed relation provenance {field_name}")
        item_identifiers: list[str] = []
        for key in ("evidence_id", "document_id", "chunk_id", "occurrence_id"):
            identifier = _matching_source_identifier(f"{field_name}.{key}", item.get(key))
            if identifier is not None:
                item_identifiers.append(identifier)
        if not item_identifiers:
            raise GraphBackendError(f"malformed relation provenance {field_name}")
        identifiers.extend(item_identifiers)
    return tuple(identifiers)


def _has_relation_source_handle(metadata: Mapping[str, Any]) -> bool:
    _matching_source_identifier("source", metadata.get("source"))
    source_fields = tuple(
        _matching_source_identifier(key, metadata.get(key))
        for key in ("document_id", "chunk_id", "occurrence_id")
    )
    evidence_ids = _source_identifier_sequence(
        metadata.get("evidence_ids"), field_name="evidence_ids"
    )
    evidence_links = _evidence_link_sources(
        metadata.get("evidence_links"), field_name="evidence_links"
    )
    evidence = _evidence_link_sources(metadata.get("evidence"), field_name="evidence")
    return bool(any(source_fields) or evidence_ids or evidence_links or evidence)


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


def _filter_nodes(nodes: list[GraphNode], *, filters: Mapping[str, Any] | None) -> list[GraphNode]:
    entity_type = _filter_str(filters, "entity_type")
    vault_id = _filter_str(filters, "vault_id")
    filtered = nodes
    if entity_type is not None:
        filtered = [node for node in filtered if node.entity_type == entity_type]
    if vault_id is not None:
        filtered = [
            node
            for node in filtered
            if isinstance(node.metadata.get("obsidian"), Mapping)
            and node.metadata["obsidian"].get("vault_id") == vault_id
        ]
    return filtered


def _filter_edges(edges: list[GraphEdge], *, filters: Mapping[str, Any] | None) -> list[GraphEdge]:
    min_confidence = _filter_float(filters, "min_confidence")
    require_provenance = _filter_bool(filters, "require_provenance")
    relation_type = _filter_str(filters, "relation_type")
    vault_id = _filter_str(filters, "vault_id")
    filtered = edges
    if relation_type is not None:
        filtered = [edge for edge in filtered if edge.relation_type == relation_type]
    if vault_id is not None:
        filtered = [
            edge
            for edge in filtered
            if isinstance(edge.metadata.get("obsidian"), Mapping)
            and edge.metadata["obsidian"].get("vault_id") == vault_id
        ]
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


def _filter_graph_depth(filters: Mapping[str, Any] | None) -> int | None:
    if filters is None:
        return None
    value = filters.get("depth", filters.get("max_depth"))
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise GraphBackendError("graph depth must be an integer") from exc


def _filter_positive_float(filters: Mapping[str, Any] | None, key: str) -> float | None:
    if filters is None or key not in filters:
        return None
    try:
        value = float(filters[key])
    except (TypeError, ValueError) as exc:
        raise GraphBackendError(f"{key} must be numeric") from exc
    if value <= 0:
        raise GraphBackendError(f"{key} must be greater than 0")
    return value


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
            **_metadata_from_graph_data(data),
            "tenant_id": tenant_id,
            "provider": "neo4j",
            "source_object_id": str(key),
            "entity_type": str(data.get("entity_type") or data.get("type") or "ENTITY"),
        },
    )
    result.graph_score = match_count
    result.final_score = match_count
    result.rrf_score = match_count
    return result


def _record_to_node(record: Any, *, tenant_id: str) -> GraphNode:
    data = _graph_object_data(_record_get(record, "node", record))
    metadata = _metadata_from_graph_data(data)
    mention_count = _record_get(record, "mention_count")
    if mention_count is not None:
        metadata.setdefault("mentions", int(mention_count or 0))
    return GraphNode(
        node_id=str(data.get("id") or data.get("node_id") or ""),
        tenant_id=str(data.get("tenant_id") or tenant_id),
        name=str(data.get("name") or data.get("id") or ""),
        entity_type=str(data.get("entity_type") or data.get("type") or "ENTITY"),
        metadata=metadata,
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
        "metadata": _metadata_from_graph_data(edge),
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
            _row_to_edge(
                {
                    **edge_data,
                    "id": edge_data.get("id") or edge_data.get("edge_id") or str(id(raw_edge)),
                    "source_id": source_id,
                    "target_id": target_id,
                    "relation_type": edge_data.get("relation_type")
                    or edge_data.get("type")
                    or "PATH_EDGE",
                },
                tenant_id=tenant_id,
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


def _coerce_node(node: Any, tenant_id: str) -> GraphNode:
    if isinstance(node, GraphNode):
        if node.tenant_id != tenant_id:
            raise GraphBackendError(
                f"tenant namespace mismatch: request tenant {tenant_id}, node tenant {node.tenant_id}"
            )
        return node
    if isinstance(node, Mapping):
        data = _graph_object_data(node.get("node", node))
        metadata = dict(data.get("metadata") or data.get("attributes") or {})
        attributes = data.get("attributes")
        if isinstance(attributes, Mapping):
            merged = dict(attributes)
            merged.update(metadata)
            metadata = merged
        node_tenant = str(data.get("tenant_id") or metadata.get("tenant_id") or tenant_id)
        if node_tenant != tenant_id:
            raise GraphBackendError(
                f"tenant namespace mismatch: request tenant {tenant_id}, node tenant {node_tenant}"
            )
        return GraphNode(
            node_id=str(data.get("node_id") or data.get("id") or data.get("entity_id") or ""),
            tenant_id=tenant_id,
            name=str(data.get("name") or metadata.get("name") or data.get("id") or ""),
            entity_type=str(
                data.get("entity_type")
                or data.get("type")
                or metadata.get("entity_type")
                or "ENTITY"
            ),
            metadata=metadata,
        )
    return GraphNode(
        node_id=str(getattr(node, "node_id", getattr(node, "id", id(node)))),
        tenant_id=tenant_id,
        name=str(getattr(node, "name", getattr(node, "id", id(node)))),
        entity_type=str(getattr(node, "entity_type", "ENTITY")),
        metadata=dict(getattr(node, "metadata", {}) or {}),
    )


def _coerce_edge(edge: Any, tenant_id: str) -> GraphEdge:
    if isinstance(edge, GraphEdge):
        if edge.tenant_id != tenant_id:
            raise GraphBackendError(
                f"tenant namespace mismatch: request tenant {tenant_id}, edge tenant {edge.tenant_id}"
            )
        return edge
    if isinstance(edge, Mapping):
        edge_data = _graph_object_data(edge.get("edge", edge))
        metadata = edge_data.get("metadata")
        attributes = edge_data.get("attributes")
        tenant_value = edge_data.get("tenant_id")
        if tenant_value is None and isinstance(metadata, Mapping):
            tenant_value = metadata.get("tenant_id")
        if tenant_value is None and isinstance(attributes, Mapping):
            tenant_value = attributes.get("tenant_id")
        if tenant_value is not None and str(tenant_value) != tenant_id:
            raise GraphBackendError(
                f"tenant namespace mismatch: request tenant {tenant_id}, edge tenant {tenant_value}"
            )
        return _row_to_edge(_record_to_edge_mapping(edge), tenant_id=tenant_id)
    edge_tenant = getattr(edge, "tenant_id", tenant_id)
    if str(edge_tenant) != tenant_id:
        raise GraphBackendError(
            f"tenant namespace mismatch: request tenant {tenant_id}, edge tenant {edge_tenant}"
        )
    return GraphEdge(
        edge_id=str(getattr(edge, "edge_id", getattr(edge, "id", id(edge)))),
        tenant_id=tenant_id,
        source_id=str(getattr(edge, "source_id", "")),
        target_id=str(getattr(edge, "target_id", "")),
        relation_type=str(getattr(edge, "relation_type", "RELATED_TO")),
        confidence=_confidence_value(
            getattr(edge, "confidence", 1.0), field_name="relation confidence"
        ),
        metadata=dict(getattr(edge, "metadata", {}) or {}),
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


def _filter_datetime(filters: Mapping[str, Any] | None, key: str) -> datetime | None:
    if filters is None or key not in filters or filters[key] is None:
        return None
    value = filters[key]
    if isinstance(value, datetime):
        return value
    return None


def _filter_sequence(filters: Mapping[str, Any] | None, key: str) -> list[str]:
    if filters is None or key not in filters or filters[key] is None:
        return []
    value = filters[key]
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [str(item) for item in value if str(item)]
    return []


def _query_terms(query: str, filters: Mapping[str, Any] | None = None) -> list[str]:
    terms = _filter_sequence(filters, "keywords")
    if terms:
        return terms
    return [term for term in query.split() if term]


def _flatten_graph_rows(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        for key in ("chunks", "results", "data", "records"):
            nested = value.get(key)
            if nested is not None:
                return _flatten_graph_rows(nested)
        return [value]
    if isinstance(value, list | tuple):
        rows: list[Any] = []
        for item in value:
            rows.extend(_flatten_graph_rows(item))
        return rows
    return [value]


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


class PuppyGraphStoreAdapter:
    """GraphStoreProtocol adapter around the PuppyGraph Cypher client."""

    provider_name = "puppygraph"

    def __init__(self, client: Any, *, fallback_store: Any | None = None) -> None:
        self.client = client
        self.fallback_store = fallback_store

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        keywords = _query_terms(query, filters)
        if not keywords:
            return []
        records = await self.client.query_cypher(
            """
            MATCH (e:Entity)
            WHERE e.tenant_id = $tenant_id
              AND any(keyword IN $keywords WHERE
                    toLower(coalesce(e.name, '')) CONTAINS toLower(keyword)
                    OR toLower(coalesce(e.canonical_name, '')) CONTAINS toLower(keyword)
                    OR toLower(coalesce(e.entity_type, '')) CONTAINS toLower(keyword))
            MATCH (e)-[:MENTIONED_IN]->(c:Chunk)
            RETURN DISTINCT
                c.id AS chunk_id,
                c.parent_id AS parent_id,
                c.document_id AS document_id,
                c.text AS text,
                c.page AS page,
                c.modality AS modality,
                1.0 AS graph_score,
                e.name AS entity_name
            LIMIT $limit
            """,
            {"tenant_id": tenant_id, "keywords": keywords, "limit": top_k},
        )
        results = [self.client._record_to_search_result(dict(record)) for record in records]
        for result in results:
            result.source_channel = SearchChannel.GRAPH
            result.metadata.setdefault("tenant_id", tenant_id)
            result.metadata.setdefault("provider", self.provider_name)
        return results

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        if self.fallback_store is not None:
            return cast(
                list[EvidenceLink],
                await self.fallback_store.evidence_for_owner(
                    tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id
                ),
            )
        return []

    async def list_nodes(
        self,
        *,
        tenant_id: str,
        limit: int = 200,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphNode]:
        """Return tenant-scoped entity nodes from PuppyGraph's federated graph."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        records = await self.client.query_cypher(
            """
            MATCH (e:Entity)
            WHERE e.tenant_id = $tenant_id
              AND ($entity_type IS NULL OR e.entity_type = $entity_type)
              AND ($vault_id IS NULL OR e.metadata.obsidian.vault_id = $vault_id)
            OPTIONAL MATCH (e)-[m:MENTIONED_IN]->()
            RETURN e AS node, count(m) AS mention_count
            ORDER BY e.name ASC, e.id ASC
            LIMIT $limit
            """,
            {
                "tenant_id": tenant_id,
                "entity_type": _filter_str(filters, "entity_type"),
                "vault_id": _filter_str(filters, "vault_id"),
                "limit": limit,
            },
        )
        return _filter_nodes(
            [_record_to_node(record, tenant_id=tenant_id) for record in records], filters=filters
        )

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        depth = _bounded_graph_depth(radius, 3)
        records = await self.client.query_cypher(
            """
            MATCH path = (center:Entity {id: $center_id, tenant_id: $tenant_id})-[relations*1..__DEPTH__]-(neighbor:Entity {tenant_id: $tenant_id})
            UNWIND relationships(path) AS r
            WITH DISTINCT r
            MATCH (source:Entity {tenant_id: $tenant_id})-[r]->(target:Entity {tenant_id: $tenant_id})
            RETURN r AS edge, source AS source, target AS target
            ORDER BY coalesce(r.confidence, 1.0) DESC, r.id ASC
            LIMIT $limit
            """.replace("__DEPTH__", str(depth)),
            {"center_id": center_entity_id, "tenant_id": tenant_id, "limit": limit},
        )
        return _filter_edges(
            [_record_to_edge(record, tenant_id=tenant_id) for record in records], filters=filters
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
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        depth = _bounded_graph_depth(max_depth, 3)
        bounded_limit = _bounded_graph_limit(limit, 25)
        records = await self.client.query_cypher(
            """
            MATCH path = (source:Entity {id: $source_id, tenant_id: $tenant_id})-[*1..__DEPTH__]->(target:Entity {id: $target_id, tenant_id: $tenant_id})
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
            [_record_to_path(record, tenant_id=tenant_id) for record in records], filters=filters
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
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        records = await self.client.query_cypher(
            """
            MATCH (source:Entity {tenant_id: $tenant_id})-[r]->(target:Entity {tenant_id: $tenant_id})
            WHERE r.tenant_id = $tenant_id
              AND ($relation_type IS NULL OR r.relation_type = $relation_type)
              AND ($vault_id IS NULL OR r.metadata_vault_id = $vault_id)
              AND coalesce(r.created_at, r.updated_at, datetime()) >= datetime($start_time)
              AND coalesce(r.created_at, r.updated_at, datetime()) <= datetime($end_time)
            RETURN r AS edge, source AS source, target AS target
            ORDER BY coalesce(r.created_at, r.updated_at) ASC, r.id ASC
            LIMIT $limit
            """,
            {
                "tenant_id": tenant_id,
                "relation_type": _filter_str(filters, "relation_type"),
                "vault_id": _filter_str(filters, "vault_id"),
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "limit": limit,
            },
        )
        return _filter_edges(
            [_record_to_edge(record, tenant_id=tenant_id) for record in records], filters=filters
        )

    async def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            await _maybe_await(close())


class TigerGraphStoreAdapter:
    """GraphStoreProtocol adapter around the optional TigerGraph REST client."""

    provider_name = "tigergraph"

    def __init__(
        self,
        client: Any,
        *,
        search_query_name: str = "search_chunks_by_text",
        fallback_store: Any | None = None,
    ) -> None:
        self.client = client
        self.search_query_name = search_query_name
        self.fallback_store = fallback_store

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        query_name = _filter_str(filters, "query_name") or self.search_query_name
        payload = await self.client.execute_gsql(
            query_name,
            tenant_id=tenant_id,
            params={"query": query, "keywords": _query_terms(query, filters), "limit": top_k},
        )
        raw_rows = getattr(payload, "data", payload)
        rows = _flatten_graph_rows(raw_rows)
        results = [_coerce_result(row, tenant_id) for row in rows[:top_k]]
        for result in results:
            result.metadata.setdefault("provider", self.provider_name)
        return results

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        if self.fallback_store is not None:
            return cast(
                list[EvidenceLink],
                await self.fallback_store.evidence_for_owner(
                    tenant_id=tenant_id, owner_type=owner_type, owner_id=owner_id
                ),
            )
        return []

    async def list_nodes(
        self,
        *,
        tenant_id: str,
        limit: int = 200,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphNode]:
        """Return dashboard graph nodes from a tenant-scoped TigerGraph query."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        payload = await self.client.execute_gsql(
            _filter_str(filters, "node_query_name") or "list_dashboard_nodes",
            tenant_id=tenant_id,
            params={
                "tenant_id": tenant_id,
                "entity_type": _filter_str(filters, "entity_type"),
                "vault_id": _filter_str(filters, "vault_id"),
                "limit": limit,
            },
        )
        rows = _flatten_graph_rows(getattr(payload, "data", payload))
        return _filter_nodes(
            [_coerce_node(row, tenant_id) for row in rows[:limit]], filters=filters
        )

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        payload = await self.client.execute_gsql(
            _filter_str(filters, "neighborhood_query_name") or "list_dashboard_neighborhood",
            tenant_id=tenant_id,
            params={"center_entity_id": center_entity_id, "radius": radius, "limit": limit},
        )
        rows = _flatten_graph_rows(getattr(payload, "data", payload))
        return _filter_edges(
            [_coerce_edge(row, tenant_id) for row in rows[:limit]], filters=filters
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
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        payload = await self.client.execute_gsql(
            _filter_str(filters, "paths_query_name") or "list_dashboard_paths",
            tenant_id=tenant_id,
            params={
                "source_entity_id": source_entity_id,
                "target_entity_id": target_entity_id,
                "max_depth": max_depth,
                "limit": limit,
            },
        )
        rows = _flatten_graph_rows(getattr(payload, "data", payload))
        return _filter_paths(
            [_record_to_path(row, tenant_id=tenant_id) for row in rows[:limit]], filters=filters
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
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        payload = await self.client.execute_gsql(
            _filter_str(filters, "edge_query_name") or "list_dashboard_edges",
            tenant_id=tenant_id,
            params={
                "tenant_id": tenant_id,
                "relation_type": _filter_str(filters, "relation_type"),
                "vault_id": _filter_str(filters, "vault_id"),
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "limit": limit,
            },
        )
        rows = _flatten_graph_rows(getattr(payload, "data", payload))
        return _filter_edges(
            [_coerce_edge(row, tenant_id) for row in rows[:limit]], filters=filters
        )

    async def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            await _maybe_await(close())


class NetworkXGraphStoreAdapter:
    """GraphStoreProtocol adapter for no-infrastructure NetworkX traversal."""

    provider_name = "networkx"

    def __init__(self, traversal: Any) -> None:
        self.traversal = traversal

    async def list_nodes(
        self,
        *,
        tenant_id: str,
        limit: int = 200,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphNode]:
        """Return dashboard nodes from the in-process tenant graph."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        entities = getattr(self.traversal, "_entities", ())
        nodes = [
            GraphNode(
                node_id=str(entity.entity_id),
                tenant_id=tenant_id,
                name=str(entity.name or entity.entity_id),
                entity_type=str(dict(entity.metadata).get("entity_type", "ENTITY")),
                metadata=dict(entity.metadata),
            )
            for entity in entities
            if getattr(entity, "tenant_id", None) == tenant_id
        ]
        return _filter_nodes(
            sorted(nodes, key=lambda node: (node.name, node.node_id)), filters=filters
        )[:limit]

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        terms = _query_terms(query, filters)
        start_entity_ids = _filter_sequence(filters, "start_entity_ids") or terms
        related_ids = await self.traversal.traverse_relations(
            tenant_id=tenant_id,
            start_entity_ids=start_entity_ids,
            max_depth=int(filters.get("max_depth", 1)) if filters else 1,
            limit=top_k,
        )
        results: list[SearchResult] = []
        for entity_id in related_ids[:top_k]:
            result = SearchResult(
                chunk_id=_stable_uuid(f"networkx:{tenant_id}:{entity_id}"),
                parent_id=_stable_uuid(f"networkx-parent:{tenant_id}:{entity_id}"),
                document_id=_stable_uuid(f"networkx-document:{tenant_id}:{entity_id}"),
                text=f"graph:{entity_id}",
                modality=Modality.TEXT,
                source_channel=SearchChannel.GRAPH,
                metadata={
                    "tenant_id": tenant_id,
                    "provider": self.provider_name,
                    "entity_id": str(entity_id),
                },
            )
            result.graph_score = 1.0
            result.final_score = 1.0
            result.rrf_score = 1.0
            results.append(result)
        return results

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        del tenant_id, owner_type, owner_id
        return []

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        del filters
        paths = await self.traversal.simple_paths(
            tenant_id=tenant_id,
            start_entity_ids=[center_entity_id],
            max_depth=radius,
            limit=limit,
        )
        edges: list[GraphEdge] = []
        for path in paths:
            for idx, relation_id in enumerate(path.relation_ids):
                target_idx = min(idx + 1, len(path.node_ids) - 1)
                edges.append(
                    GraphEdge(
                        edge_id=relation_id,
                        tenant_id=tenant_id,
                        source_id=path.node_ids[idx],
                        target_id=path.node_ids[target_idx],
                        relation_type="related_to",
                    )
                )
        return edges[:limit]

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
        del filters
        paths = await self.traversal.simple_paths(
            tenant_id=tenant_id,
            start_entity_ids=[source_entity_id],
            target_entity_ids=[target_entity_id],
            max_depth=max_depth,
            limit=limit,
        )
        return [
            GraphPath(
                tenant_id=tenant_id,
                nodes=[
                    GraphNode(node_id=node_id, tenant_id=tenant_id, name=node_id)
                    for node_id in path.node_ids
                ],
                edges=[
                    GraphEdge(
                        edge_id=relation_id,
                        tenant_id=tenant_id,
                        source_id=path.node_ids[index],
                        target_id=path.node_ids[min(index + 1, len(path.node_ids) - 1)],
                        relation_type="related_to",
                    )
                    for index, relation_id in enumerate(path.relation_ids)
                ],
                confidence=1.0,
            )
            for path in paths
        ]

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphEdge]:
        """Return in-memory tenant relations in the requested dashboard window."""

        _assert_tenant_namespace(
            tenant_id=tenant_id, namespace=_filter_str(filters, "namespace"), filters=filters
        )
        del start_time, end_time
        relations = getattr(self.traversal, "_relations", ())
        edges = [
            GraphEdge(
                edge_id=str(relation.relation_id),
                tenant_id=tenant_id,
                source_id=str(relation.source_entity_id),
                target_id=str(relation.target_entity_id),
                relation_type=str(relation.relation_type),
                confidence=float(relation.confidence),
                metadata=dict(relation.metadata),
            )
            for relation in relations
            if getattr(relation, "tenant_id", None) == tenant_id
        ]
        return _filter_edges(
            sorted(edges, key=lambda edge: (edge.relation_type, edge.edge_id)), filters=filters
        )[:limit]

    async def close(self) -> None:
        return None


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

    async def list_nodes(
        self,
        *,
        tenant_id: str,
        limit: int = 200,
        filters: Mapping[str, Any] | None = None,
    ) -> list[GraphNode]: ...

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
    "NetworkXGraphStoreAdapter",
    "PuppyGraphStoreAdapter",
    "SQLGraphStoreAdapter",
    "TigerGraphStoreAdapter",
]
