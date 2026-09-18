"""No-infrastructure NetworkX graph traversal helpers.

This module builds an in-memory directed graph from records shaped like the
``rag_entities`` and ``rag_relations`` tables. Public async APIs offload the
NetworkX work to a worker thread so callers do not block the event loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast


@dataclass(frozen=True)
class NetworkXEntityRecord:
    """Tenant-scoped graph entity record."""

    tenant_id: str
    entity_id: str
    name: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise ValueError("tenant_id is required")
        if not self.entity_id.strip():
            raise ValueError("entity_id is required")


@dataclass(frozen=True)
class NetworkXRelationRecord:
    """Tenant-scoped directed relation record."""

    tenant_id: str
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: str = "related_to"
    confidence: float = 1.0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise ValueError("tenant_id is required")
        if not self.relation_id.strip():
            raise ValueError("relation_id is required")
        if not self.source_entity_id.strip():
            raise ValueError("source_entity_id is required")
        if not self.target_entity_id.strip():
            raise ValueError("target_entity_id is required")
        if self.confidence < 0.0 or self.confidence > 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class NetworkXTraversalPath:
    """Cycle-free directed path through tenant-scoped entity ids."""

    tenant_id: str
    node_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]

    @property
    def depth(self) -> int:
        """Return the number of directed edges in this path."""

        return len(self.relation_ids)


@dataclass(frozen=True)
class NetworkXComponent:
    """Directed graph component result."""

    tenant_id: str
    component_type: str
    node_ids: tuple[str, ...]

    @property
    def size(self) -> int:
        """Return the number of entities in the component."""

        return len(self.node_ids)


@dataclass(frozen=True)
class NetworkXCentralityScore:
    """Centrality score for one tenant-scoped entity."""

    tenant_id: str
    entity_id: str
    metric: str
    score: float


class _InMemoryDiGraph:
    """Small directed-graph seam used when no third-party graph runtime is installed."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str], dict[str, Any]] = {}

    def add_node(self, node_id: str, **metadata: Any) -> None:
        self.nodes[node_id] = metadata

    def add_edge(self, source_id: str, target_id: str, **metadata: Any) -> None:
        self.nodes.setdefault(source_id, {})
        self.nodes.setdefault(target_id, {})
        self.edges[(source_id, target_id)] = metadata

    def has_edge(self, source_id: str, target_id: str) -> bool:
        return (source_id, target_id) in self.edges

    def successors(self, node_id: str) -> tuple[str, ...]:
        return tuple(target for source, target in self.edges if source == node_id)

    def predecessors(self, node_id: str) -> tuple[str, ...]:
        return tuple(source for source, target in self.edges if target == node_id)

    def get_edge_data(
        self,
        source_id: str,
        target_id: str,
        default: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        return self.edges.get((source_id, target_id), default or {})

    def number_of_nodes(self) -> int:
        return len(self.nodes)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self.nodes


class NetworkXGraphTraversal:
    """In-memory NetworkX traversal over graph table-shaped records."""

    def __init__(
        self,
        entities: Iterable[NetworkXEntityRecord | Mapping[str, Any]] | None = None,
        relations: Iterable[NetworkXRelationRecord | Mapping[str, Any]] | None = None,
    ) -> None:
        self._entities = tuple(_coerce_entity(record) for record in entities or ())
        self._relations = tuple(_coerce_relation(record) for record in relations or ())

    async def simple_paths(
        self,
        *,
        tenant_id: str,
        start_entity_ids: Sequence[str],
        target_entity_ids: Sequence[str] | None = None,
        max_depth: int = 2,
        limit: int = 50,
        min_confidence: float | None = None,
    ) -> tuple[NetworkXTraversalPath, ...]:
        """Return deterministic cycle-free paths without blocking the event loop."""

        return await asyncio.to_thread(
            self.find_simple_paths,
            tenant_id=tenant_id,
            start_entity_ids=start_entity_ids,
            target_entity_ids=target_entity_ids,
            max_depth=max_depth,
            limit=limit,
            min_confidence=min_confidence,
        )

    async def traverse_relations(
        self,
        *,
        tenant_id: str,
        start_entity_ids: Sequence[str],
        max_depth: int = 1,
        limit: int = 50,
        min_confidence: float | None = None,
    ) -> tuple[str, ...]:
        """Return deterministic related entity ids reachable from start entities."""

        return await asyncio.to_thread(
            self.find_related_entity_ids,
            tenant_id=tenant_id,
            start_entity_ids=start_entity_ids,
            max_depth=max_depth,
            limit=limit,
            min_confidence=min_confidence,
        )

    async def components(
        self,
        *,
        tenant_id: str,
        component_type: str = "weak",
        limit: int = 50,
    ) -> tuple[NetworkXComponent, ...]:
        """Return weakly or strongly connected components off the event loop."""

        return await asyncio.to_thread(
            self.find_components,
            tenant_id=tenant_id,
            component_type=component_type,
            limit=limit,
        )

    async def centrality(
        self,
        *,
        tenant_id: str,
        metric: str = "degree",
        limit: int = 50,
    ) -> tuple[NetworkXCentralityScore, ...]:
        """Return deterministic centrality scores off the event loop."""

        return await asyncio.to_thread(
            self.compute_centrality,
            tenant_id=tenant_id,
            metric=metric,
            limit=limit,
        )

    def find_simple_paths(
        self,
        *,
        tenant_id: str,
        start_entity_ids: Sequence[str],
        target_entity_ids: Sequence[str] | None = None,
        max_depth: int = 2,
        limit: int = 50,
        min_confidence: float | None = None,
    ) -> tuple[NetworkXTraversalPath, ...]:
        """Return deterministic cycle-free paths for one tenant."""

        _validate_limits(max_depth=max_depth, limit=limit)
        if not tenant_id.strip() or not start_entity_ids:
            return ()
        graph = self._build_graph(tenant_id=tenant_id, min_confidence=min_confidence)
        if graph.number_of_nodes() == 0:
            return ()
        target_ids = tuple(dict.fromkeys(target_entity_ids or ()))
        if target_ids:
            paths = self._targeted_simple_paths(
                graph, tenant_id, start_entity_ids, target_ids, max_depth
            )
        else:
            paths = self._bounded_simple_paths(graph, tenant_id, start_entity_ids, max_depth)
        return tuple(sorted(paths, key=_path_sort_key)[:limit])

    def find_related_entity_ids(
        self,
        *,
        tenant_id: str,
        start_entity_ids: Sequence[str],
        max_depth: int = 1,
        limit: int = 50,
        min_confidence: float | None = None,
    ) -> tuple[str, ...]:
        """Return distinct reachable entity ids from cycle-safe simple paths."""

        paths = self.find_simple_paths(
            tenant_id=tenant_id,
            start_entity_ids=start_entity_ids,
            max_depth=max_depth,
            limit=max(limit, 1_000),
            min_confidence=min_confidence,
        )
        start_ids = set(start_entity_ids)
        related = sorted(
            {path.node_ids[-1] for path in paths if path.node_ids[-1] not in start_ids}
        )
        return tuple(related[:limit])

    def find_components(
        self,
        *,
        tenant_id: str,
        component_type: str = "weak",
        limit: int = 50,
    ) -> tuple[NetworkXComponent, ...]:
        """Return deterministic weakly or strongly connected components."""

        if limit < 1:
            raise ValueError("limit must be at least 1")
        normalized_type = component_type.strip().lower()
        if normalized_type not in {"weak", "strong"}:
            raise ValueError("component_type must be 'weak' or 'strong'")
        graph = self._build_graph(tenant_id=tenant_id)
        if graph.number_of_nodes() == 0:
            return ()
        component_sets = _component_sets(graph, normalized_type)
        components = [
            NetworkXComponent(
                tenant_id=tenant_id,
                component_type=normalized_type,
                node_ids=tuple(sorted(str(node_id) for node_id in component)),
            )
            for component in component_sets
        ]
        return tuple(
            sorted(components, key=lambda component: (-component.size, component.node_ids))[:limit]
        )

    def compute_centrality(
        self,
        *,
        tenant_id: str,
        metric: str = "degree",
        limit: int = 50,
    ) -> tuple[NetworkXCentralityScore, ...]:
        """Return centrality scores sorted by score descending then entity id."""

        if limit < 1:
            raise ValueError("limit must be at least 1")
        normalized_metric = metric.strip().lower()
        graph = self._build_graph(tenant_id=tenant_id)
        if graph.number_of_nodes() == 0:
            return ()
        if normalized_metric not in {
            "degree",
            "in_degree",
            "out_degree",
            "betweenness",
            "pagerank",
        }:
            raise ValueError(
                "metric must be degree, in_degree, out_degree, betweenness, or pagerank"
            )
        scores = _centrality_scores(graph, normalized_metric)
        results = [
            NetworkXCentralityScore(
                tenant_id=tenant_id,
                entity_id=str(entity_id),
                metric=normalized_metric,
                score=float(score),
            )
            for entity_id, score in scores.items()
        ]
        return tuple(sorted(results, key=lambda item: (-item.score, item.entity_id))[:limit])

    def _build_graph(self, *, tenant_id: str, min_confidence: float | None = None) -> Any:
        if min_confidence is not None and (min_confidence < 0.0 or min_confidence > 1.0):
            raise ValueError("min_confidence must be between 0.0 and 1.0")
        graph = _InMemoryDiGraph()
        tenant_entities = [entity for entity in self._entities if entity.tenant_id == tenant_id]
        for entity in sorted(tenant_entities, key=lambda item: item.entity_id):
            graph.add_node(entity.entity_id, name=entity.name, metadata=dict(entity.metadata))
        tenant_relations = [
            relation
            for relation in self._relations
            if relation.tenant_id == tenant_id
            and (min_confidence is None or relation.confidence >= min_confidence)
        ]
        for relation in sorted(tenant_relations, key=_relation_sort_key):
            if graph.has_edge(relation.source_entity_id, relation.target_entity_id):
                continue
            graph.add_edge(
                relation.source_entity_id,
                relation.target_entity_id,
                relation_id=relation.relation_id,
                relation_type=relation.relation_type,
                confidence=relation.confidence,
                metadata=dict(relation.metadata),
            )
        return graph

    def _targeted_simple_paths(
        self,
        graph: Any,
        tenant_id: str,
        start_entity_ids: Sequence[str],
        target_entity_ids: Sequence[str],
        max_depth: int,
    ) -> list[NetworkXTraversalPath]:
        paths: list[NetworkXTraversalPath] = []
        targets = set(target_entity_ids)
        for start_id in sorted(dict.fromkeys(start_entity_ids)):
            if start_id not in graph:
                continue
            paths.extend(
                path
                for path in _walk_simple_paths(graph, tenant_id, (start_id,), max_depth)
                if path.node_ids[-1] in targets
            )
        return paths

    def _bounded_simple_paths(
        self,
        graph: Any,
        tenant_id: str,
        start_entity_ids: Sequence[str],
        max_depth: int,
    ) -> list[NetworkXTraversalPath]:
        paths: list[NetworkXTraversalPath] = []
        for start_id in sorted(dict.fromkeys(start_entity_ids)):
            if start_id not in graph:
                continue
            paths.extend(_walk_simple_paths(graph, tenant_id, (start_id,), max_depth))
        return paths


def _graph_node_ids(graph: _InMemoryDiGraph) -> tuple[str, ...]:
    return tuple(sorted(graph.nodes))


def _component_sets(graph: _InMemoryDiGraph, component_type: str) -> list[set[str]]:
    nodes = _graph_node_ids(graph)
    if component_type == "weak":
        remaining = set(nodes)
        components: list[set[str]] = []
        while remaining:
            root = min(remaining)
            component: set[str] = set()
            pending = [root]
            while pending:
                node_id = pending.pop()
                if node_id in component:
                    continue
                component.add(node_id)
                neighbours = {*graph.successors(node_id), *graph.predecessors(node_id)}
                pending.extend(sorted(neighbours - component, reverse=True))
            remaining.difference_update(component)
            components.append(component)
        return components

    order: list[str] = []
    visited: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in visited:
            return
        visited.add(node_id)
        for successor_id in sorted(graph.successors(node_id)):
            visit(successor_id)
        order.append(node_id)

    for node_id in nodes:
        visit(node_id)

    components = []
    visited.clear()
    for root in reversed(order):
        if root in visited:
            continue
        strong_component: set[str] = set()
        pending = [root]
        while pending:
            node_id = pending.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            strong_component.add(node_id)
            pending.extend(sorted(graph.predecessors(node_id), reverse=True))
        components.append(strong_component)
    return components


def _centrality_scores(graph: _InMemoryDiGraph, metric: str) -> dict[str, float]:
    nodes = _graph_node_ids(graph)
    if not nodes:
        return {}
    denominator = max(len(nodes) - 1, 1)
    if metric == "degree":
        return {
            node_id: (len(graph.predecessors(node_id)) + len(graph.successors(node_id)))
            / denominator
            for node_id in nodes
        }
    if metric == "in_degree":
        return {node_id: len(graph.predecessors(node_id)) / denominator for node_id in nodes}
    if metric == "out_degree":
        return {node_id: len(graph.successors(node_id)) / denominator for node_id in nodes}
    if metric == "pagerank":
        return _pagerank_scores(graph, nodes)
    return _betweenness_scores(graph, nodes)


def _pagerank_scores(
    graph: _InMemoryDiGraph,
    nodes: tuple[str, ...],
    *,
    damping: float = 0.85,
    iterations: int = 100,
) -> dict[str, float]:
    node_count = len(nodes)
    scores = dict.fromkeys(nodes, 1.0 / node_count)
    for _ in range(iterations):
        dangling = sum(scores[node_id] for node_id in nodes if not graph.successors(node_id))
        updated: dict[str, float] = {}
        for node_id in nodes:
            inbound = sum(
                scores[source_id] / len(graph.successors(source_id))
                for source_id in graph.predecessors(node_id)
                if graph.successors(source_id)
            )
            updated[node_id] = (
                (1.0 - damping) / node_count + damping * inbound + damping * dangling / node_count
            )
        scores = updated
    return scores


def _betweenness_scores(
    graph: _InMemoryDiGraph,
    nodes: tuple[str, ...],
) -> dict[str, float]:
    scores = dict.fromkeys(nodes, 0.0)
    for source_id in nodes:
        stack: list[str] = []
        predecessors: dict[str, list[str]] = {node_id: [] for node_id in nodes}
        path_counts = dict.fromkeys(nodes, 0.0)
        distances = dict.fromkeys(nodes, -1)
        path_counts[source_id] = 1.0
        distances[source_id] = 0
        queue = [source_id]
        while queue:
            node_id = queue.pop(0)
            stack.append(node_id)
            for successor_id in sorted(graph.successors(node_id)):
                if distances[successor_id] < 0:
                    queue.append(successor_id)
                    distances[successor_id] = distances[node_id] + 1
                if distances[successor_id] == distances[node_id] + 1:
                    path_counts[successor_id] += path_counts[node_id]
                    predecessors[successor_id].append(node_id)
        dependencies = dict.fromkeys(nodes, 0.0)
        while stack:
            node_id = stack.pop()
            for predecessor_id in predecessors[node_id]:
                if path_counts[node_id]:
                    dependencies[predecessor_id] += (
                        path_counts[predecessor_id]
                        / path_counts[node_id]
                        * (1.0 + dependencies[node_id])
                    )
            if node_id != source_id:
                scores[node_id] += dependencies[node_id]
    scale = 1.0 / max((len(nodes) - 1) * (len(nodes) - 2), 1)
    return {node_id: score * scale for node_id, score in scores.items()}


def entity_record_from_mapping(record: Mapping[str, Any]) -> NetworkXEntityRecord:
    """Create an entity record from ``rag_entities``-shaped mappings."""

    entity_id = record.get("entity_id", record.get("id"))
    name = record.get("name", record.get("canonical_name", ""))
    return NetworkXEntityRecord(
        tenant_id=str(record.get("tenant_id", "")),
        entity_id=str(entity_id or ""),
        name=str(name or ""),
        metadata=_mapping_value(record.get("metadata")),
    )


def relation_record_from_mapping(record: Mapping[str, Any]) -> NetworkXRelationRecord:
    """Create a relation record from ``rag_relations``-shaped mappings."""

    relation_id = record.get("relation_id", record.get("id"))
    source_entity_id = record.get("source_entity_id", record.get("subject_entity_id"))
    target_entity_id = record.get("target_entity_id", record.get("object_entity_id"))
    relation_type = record.get("relation_type", "related_to")
    confidence = record.get("confidence", 1.0)
    return NetworkXRelationRecord(
        tenant_id=str(record.get("tenant_id", "")),
        relation_id=str(relation_id or ""),
        source_entity_id=str(source_entity_id or ""),
        target_entity_id=str(target_entity_id or ""),
        relation_type=str(relation_type or "related_to"),
        confidence=float(confidence),
        metadata=_mapping_value(record.get("metadata")),
    )


def _coerce_entity(record: NetworkXEntityRecord | Mapping[str, Any]) -> NetworkXEntityRecord:
    if isinstance(record, NetworkXEntityRecord):
        return record
    return entity_record_from_mapping(record)


def _coerce_relation(record: NetworkXRelationRecord | Mapping[str, Any]) -> NetworkXRelationRecord:
    if isinstance(record, NetworkXRelationRecord):
        return record
    return relation_record_from_mapping(record)


def _walk_simple_paths(
    graph: Any,
    tenant_id: str,
    node_path: tuple[str, ...],
    remaining_depth: int,
) -> list[NetworkXTraversalPath]:
    if remaining_depth <= 0:
        return []
    current_id = node_path[-1]
    paths: list[NetworkXTraversalPath] = []
    for successor_id in sorted(str(successor) for successor in graph.successors(current_id)):
        if successor_id in node_path:
            continue
        next_path = (*node_path, successor_id)
        paths.append(_node_path_to_result(graph, tenant_id, next_path))
        paths.extend(_walk_simple_paths(graph, tenant_id, next_path, remaining_depth - 1))
    return paths


def _node_path_to_result(
    graph: Any, tenant_id: str, node_path: Sequence[str]
) -> NetworkXTraversalPath:
    relation_ids = []
    for source_id, target_id in zip(node_path, node_path[1:], strict=False):
        edge_data = cast(Mapping[str, Any], graph.get_edge_data(source_id, target_id, default={}))
        relation_ids.append(str(edge_data.get("relation_id", f"{source_id}->{target_id}")))
    return NetworkXTraversalPath(
        tenant_id=tenant_id,
        node_ids=tuple(str(node_id) for node_id in node_path),
        relation_ids=tuple(relation_ids),
    )


def _mapping_value(value: Any) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _validate_limits(*, max_depth: int, limit: int) -> None:
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
    if limit < 1:
        raise ValueError("limit must be at least 1")


def _relation_sort_key(relation: NetworkXRelationRecord) -> tuple[str, str, str, str]:
    return (
        relation.source_entity_id,
        relation.target_entity_id,
        relation.relation_type,
        relation.relation_id,
    )


def _path_sort_key(path: NetworkXTraversalPath) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    return (path.depth, path.node_ids, path.relation_ids)


__all__ = [
    "NetworkXCentralityScore",
    "NetworkXComponent",
    "NetworkXEntityRecord",
    "NetworkXGraphTraversal",
    "NetworkXRelationRecord",
    "NetworkXTraversalPath",
    "entity_record_from_mapping",
    "relation_record_from_mapping",
]
