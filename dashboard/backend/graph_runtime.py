"""Dashboard graph runtime helpers.

This module keeps the /v1/graphs data-shaping contract out of ``main.py`` so the
route can use the same provider factory as the canonical retrieval runtime.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import create_graph_store
from triple_hybrid_rag.tenant import TenantScopedPool

GraphStoreFactory = Callable[..., object]


class GraphDashboardRuntimeError(RuntimeError):
    """Raised when a configured dashboard graph provider cannot serve the UI contract."""


@dataclass(frozen=True)
class DashboardGraphFilters:
    """Supported /v1/graphs filters shared by SQL and provider-backed paths."""

    entity_type: str | None = None
    relation_type: str | None = None
    vault_id: str | None = None

    def as_sql_params(self) -> tuple[str | None, str | None, str | None]:
        return self.entity_type, self.relation_type, self.vault_id

    def as_provider_filters(self, tenant_id: str) -> dict[str, Any]:
        filters: dict[str, Any] = {"tenant_id": tenant_id, "namespace": f"tenant:{tenant_id}"}
        if self.entity_type:
            filters["entity_type"] = self.entity_type
        if self.relation_type:
            filters["relation_type"] = self.relation_type
        if self.vault_id:
            filters["vault_id"] = self.vault_id
        return filters


async def build_dashboard_graph_payload(
    *,
    config: RAGConfig,
    tenant_id: str,
    pool: Any,
    filters: DashboardGraphFilters | Mapping[str, Any] | None = None,
    limit: int = 200,
    graph_store_factory: GraphStoreFactory = create_graph_store,
    graph_store_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the stable /v1/graphs response from the configured graph provider.

    ``postgres`` uses the canonical SQL graph tables directly because it is the
    baseline dashboard source of truth. Other explicitly named providers are
    resolved through ``create_graph_store`` and must expose the dashboard's
    list/slice contract; if they do not, the caller gets an explicit error
    instead of an implicit SQL fallback.
    """

    bounded_limit = max(1, min(int(limit), 500))
    dashboard_filters = _coerce_filters(filters)
    if not bool(getattr(config, "rag_graph_enabled", True)):
        return _dashboard_payload(
            [],
            [],
            graph_status="disabled",
            metadata={"message": "Graph retrieval is disabled by rag_graph_enabled"},
        )
    provider_name = _configured_graph_provider(config)
    scoped_pool = _tenant_scoped_pool(pool, tenant_id)
    if provider_name == "postgres":
        return await _postgres_graph_payload(
            pool=scoped_pool,
            tenant_id=tenant_id,
            filters=dashboard_filters,
            limit=bounded_limit,
        )
    store = graph_store_factory(
        provider_name=provider_name,
        config=config,
        tenant_id=tenant_id,
        metadata={"pool": scoped_pool, **dict(graph_store_metadata or {})},
    )
    try:
        return await _provider_graph_payload(
            store=store,
            provider_name=provider_name,
            tenant_id=tenant_id,
            filters=dashboard_filters,
            limit=bounded_limit,
        )
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            await _maybe_await(close())


async def create_dashboard_graph_store(
    *,
    config: RAGConfig,
    tenant_id: str,
    pool: Any,
    graph_store_factory: GraphStoreFactory = create_graph_store,
    graph_store_metadata: Mapping[str, Any] | None = None,
) -> object:
    """Resolve a tenant-scoped graph store for dashboard routes.

    Backend routes can use this when they need lower-level store operations such
    as entity detail lookups. The returned store is tenant-scoped through the
    metadata pool and should be closed by the caller when it exposes ``close``.
    """

    provider_name = _configured_graph_provider(config)
    return graph_store_factory(
        provider_name=provider_name,
        config=config,
        tenant_id=tenant_id,
        metadata={"pool": _tenant_scoped_pool(pool, tenant_id), **dict(graph_store_metadata or {})},
    )


def dashboard_graph_filters_from_query(query_params: Mapping[str, Any]) -> DashboardGraphFilters:
    """Create graph filters from a FastAPI request ``query_params`` mapping."""

    return DashboardGraphFilters(
        entity_type=_optional_text(query_params.get("entity_type")),
        relation_type=_optional_text(query_params.get("relation_type")),
        vault_id=_optional_text(query_params.get("vault_id")),
    )


async def _postgres_graph_payload(
    *,
    pool: Any,
    tenant_id: str,
    filters: DashboardGraphFilters,
    limit: int,
) -> dict[str, Any]:
    entity_type, relation_type, vault_id = filters.as_sql_params()
    async with pool.acquire() as conn:
        entity_rows = await conn.fetch(
            """
            SELECT e.id, e.name, e.entity_type, e.metadata, e.document_id,
                   COALESCE(mentions.mention_count, 0) AS mention_count
            FROM rag_entities e
            LEFT JOIN LATERAL (
                SELECT COUNT(*)::integer AS mention_count
                FROM rag_entity_mentions m
                WHERE m.tenant_id = e.tenant_id AND m.entity_id = e.id
            ) mentions ON true
            WHERE e.tenant_id = $1
              AND ($2::text IS NULL OR e.entity_type = $2)
              AND ($3::text IS NULL OR e.metadata->'obsidian'->>'vault_id' = $3)
            ORDER BY e.name ASC, e.id ASC
            LIMIT $4
            """,
            tenant_id,
            entity_type,
            vault_id,
            limit,
        )
        relation_rows = await conn.fetch(
            """
            SELECT r.id, r.subject_entity_id, r.object_entity_id, r.relation_type, r.confidence,
                   r.document_id, r.source_parent_id, r.metadata, r.created_at,
                   source.name AS source_name, source.entity_type AS source_type,
                   target.name AS target_name, target.entity_type AS target_type
            FROM rag_relations r
            JOIN rag_entities source ON source.tenant_id = r.tenant_id AND source.id = r.subject_entity_id
            JOIN rag_entities target ON target.tenant_id = r.tenant_id AND target.id = r.object_entity_id
            WHERE r.tenant_id = $1
              AND ($2::text IS NULL OR r.relation_type = $2)
              AND ($3::text IS NULL OR r.metadata->'obsidian'->>'vault_id' = $3)
            ORDER BY r.created_at DESC, r.id ASC
            LIMIT $4
            """,
            tenant_id,
            relation_type,
            vault_id,
            limit,
        )
    nodes = [_node_payload_from_row(row) for row in entity_rows]
    edges = [_edge_payload_from_row(row) for row in relation_rows]
    return _dashboard_payload(nodes, edges)


async def _provider_graph_payload(
    *,
    store: object,
    provider_name: str,
    tenant_id: str,
    filters: DashboardGraphFilters,
    limit: int,
) -> dict[str, Any]:
    list_nodes = getattr(store, "list_nodes", None)
    temporal_slice = getattr(store, "temporal_slice", None)
    if list_nodes is None or temporal_slice is None:
        raise GraphDashboardRuntimeError(
            f"Graph provider '{provider_name}' cannot serve /v1/graphs: "
            "required list_nodes() and temporal_slice() methods are unavailable"
        )
    provider_filters = filters.as_provider_filters(tenant_id)
    nodes_raw = await _maybe_await(list_nodes(tenant_id=tenant_id, limit=limit))
    edges_raw = await _call_temporal_slice(
        temporal_slice,
        tenant_id=tenant_id,
        limit=limit,
        filters=provider_filters,
    )
    nodes = [_node_payload_from_graph_node(node) for node in nodes_raw]
    edges = [_edge_payload_from_graph_edge(edge) for edge in edges_raw]
    return _dashboard_payload(nodes, edges)


async def _call_temporal_slice(
    temporal_slice: Callable[..., Any],
    *,
    tenant_id: str,
    limit: int,
    filters: Mapping[str, Any],
) -> Any:
    end_time = datetime.now(UTC)
    start_time = datetime(1970, 1, 1, tzinfo=UTC)
    parameters = inspect.signature(temporal_slice).parameters
    kwargs: dict[str, Any] = {"tenant_id": tenant_id, "limit": limit, "filters": dict(filters)}
    if "start_time" in parameters:
        kwargs["start_time"] = start_time
    if "end_time" in parameters:
        kwargs["end_time"] = end_time
    return await _maybe_await(temporal_slice(**kwargs))


def _dashboard_payload(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    graph_status: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    status = graph_status or ("ok" if nodes or edges else "empty")
    return {
        "api_version": "v1",
        "nodes": nodes,
        "edges": edges,
        "metadata": {"graph_status": status, **dict(metadata or {})},
        "stats": {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "entity_types": sorted({str(node["type"]) for node in nodes if node.get("type")}),
        },
        "pagination": {
            "next_cursor": None,
            "has_more": False,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
        },
    }


def _node_payload_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _dict_or_empty(_row_get(row, "metadata"))
    if _row_get(row, "document_id") is not None:
        metadata.setdefault("document_id", str(_row_get(row, "document_id")))
    return {
        "id": str(_row_get(row, "id")),
        "name": _row_get(row, "name"),
        "type": _row_get(row, "entity_type"),
        "mentions": _row_get(row, "mention_count", 0) or metadata.get("mentions", 0) or 0,
        "metadata": metadata,
        "overlay": _empty_overlay(),
    }


def _edge_payload_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _dict_or_empty(_row_get(row, "metadata"))
    _metadata_set_str(metadata, "document_id", _row_get(row, "document_id"))
    _metadata_set_str(metadata, "source_parent_id", _row_get(row, "source_parent_id"))
    _metadata_set_str(metadata, "source_name", _row_get(row, "source_name"))
    _metadata_set_str(metadata, "source_type", _row_get(row, "source_type"))
    _metadata_set_str(metadata, "target_name", _row_get(row, "target_name"))
    _metadata_set_str(metadata, "target_type", _row_get(row, "target_type"))
    return {
        "id": str(_row_get(row, "id")),
        "source": str(_row_get(row, "subject_entity_id")),
        "target": str(_row_get(row, "object_entity_id")),
        "type": _row_get(row, "relation_type"),
        "confidence": float(_row_get(row, "confidence", 0.0) or 0.0),
        "metadata": metadata,
        "overlay": _empty_overlay(),
    }


def _node_payload_from_graph_node(node: Any) -> dict[str, Any]:
    if isinstance(node, Mapping):
        metadata = _dict_or_empty(node.get("metadata"))
        node_id = node.get("node_id", node.get("id"))
        name = node.get("name", node_id)
        entity_type = node.get("entity_type", node.get("type", "ENTITY"))
    else:
        metadata = _dict_or_empty(getattr(node, "metadata", None))
        node_id = getattr(node, "node_id", getattr(node, "id", None))
        name = getattr(node, "name", node_id)
        entity_type = getattr(node, "entity_type", getattr(node, "type", "ENTITY"))
    return {
        "id": str(node_id),
        "name": name,
        "type": entity_type,
        "mentions": metadata.get("mentions", 0) or 0,
        "metadata": metadata,
        "overlay": _empty_overlay(),
    }


def _edge_payload_from_graph_edge(edge: Any) -> dict[str, Any]:
    if isinstance(edge, Mapping):
        metadata = _dict_or_empty(edge.get("metadata"))
        edge_id = edge.get("edge_id", edge.get("id"))
        source_id = edge.get("source_id", edge.get("source"))
        target_id = edge.get("target_id", edge.get("target"))
        relation_type = edge.get("relation_type", edge.get("type"))
        confidence = edge.get("confidence", 0.0)
        document_id = edge.get("document_id")
        source_parent_id = edge.get("source_parent_id")
        evidence_links = edge.get("evidence_links")
    else:
        metadata = _dict_or_empty(getattr(edge, "metadata", None))
        edge_id = getattr(edge, "edge_id", getattr(edge, "id", None))
        source_id = getattr(edge, "source_id", getattr(edge, "source", None))
        target_id = getattr(edge, "target_id", getattr(edge, "target", None))
        relation_type = getattr(edge, "relation_type", getattr(edge, "type", None))
        confidence = getattr(edge, "confidence", 0.0)
        document_id = getattr(edge, "document_id", None)
        source_parent_id = getattr(edge, "source_parent_id", None)
        evidence_links = getattr(edge, "evidence_links", None)
    _metadata_set_str(metadata, "document_id", document_id)
    _metadata_set_str(metadata, "source_parent_id", source_parent_id)
    if evidence_links:
        metadata.setdefault("evidence_links", [_evidence_payload(link) for link in evidence_links])
    return {
        "id": str(edge_id),
        "source": str(source_id),
        "target": str(target_id),
        "type": relation_type,
        "confidence": float(confidence or 0.0),
        "metadata": metadata,
        "overlay": _empty_overlay(),
    }


def _coerce_filters(
    filters: DashboardGraphFilters | Mapping[str, Any] | None,
) -> DashboardGraphFilters:
    if isinstance(filters, DashboardGraphFilters):
        return filters
    if filters is None:
        return DashboardGraphFilters()
    return DashboardGraphFilters(
        entity_type=_optional_text(filters.get("entity_type")),
        relation_type=_optional_text(filters.get("relation_type")),
        vault_id=_optional_text(filters.get("vault_id")),
    )


def _configured_graph_provider(config: RAGConfig) -> str:
    provider = str(getattr(config, "rag_graph_store_provider", "postgres") or "postgres")
    return provider.strip().lower() or "postgres"


def _tenant_scoped_pool(pool: Any, tenant_id: str) -> Any:
    if isinstance(pool, TenantScopedPool):
        return pool.for_tenant(tenant_id)
    return TenantScopedPool(pool, tenant_id)


def _row_get(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, TypeError):
        return default


def _dict_or_empty(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(decoded) if isinstance(decoded, Mapping) else {}
    return {}


def _metadata_set_str(metadata: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        metadata.setdefault(key, str(value))


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


async def _maybe_await(value: Awaitable[Any] | Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _evidence_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    payload: dict[str, Any] = {}
    for key in ("evidence_id", "artifact_id", "artifact_kind", "document_id", "span"):
        if hasattr(value, key):
            payload[key] = getattr(value, key)
    return payload


def _empty_overlay() -> dict[str, Any]:
    return {
        "reviewStatus": None,
        "claimStatus": None,
        "sourceType": None,
        "relationType": None,
        "temporalValidity": None,
        "authoritative": None,
        "obsidianState": None,
        "claimIds": [],
        "conflictIds": [],
        "supersedesId": None,
        "supersededById": None,
        "invalidatedById": None,
        "currentClaimId": None,
        "evidenceId": None,
        "reviewItemId": None,
        "sourceId": None,
        "exportSnapshotId": None,
        "indicators": [],
    }


__all__ = [
    "DashboardGraphFilters",
    "GraphDashboardRuntimeError",
    "build_dashboard_graph_payload",
    "create_dashboard_graph_store",
    "dashboard_graph_filters_from_query",
]
