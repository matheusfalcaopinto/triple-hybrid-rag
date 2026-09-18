"""
Lightweight schema helper for PuppyGraph configuration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

GRAPH_LAYERS: tuple[str, ...] = (
    "Macro-Economic",
    "Corporate-Market",
    "Geopolitical",
    "Elite-Individual",
    "Information-Media",
)

CROSS_LAYER_EDGE_TYPES: tuple[str, ...] = (
    "causes",
    "enables",
    "contradicts",
    "correlates_with",
    "funded_by",
)


def validate_graph_layer(layer: str) -> str:
    """Return a valid graph layer or raise a contract error."""

    if layer not in GRAPH_LAYERS:
        raise ValueError(f"unsupported graph layer: {layer}")
    return layer


def validate_cross_layer_edge_type(edge_type: str) -> str:
    """Return a valid cross-layer edge type or raise a contract error."""

    if edge_type not in CROSS_LAYER_EDGE_TYPES:
        raise ValueError(f"unsupported cross-layer edge type: {edge_type}")
    return edge_type


@dataclass
class GraphSchema:
    """Represents a PuppyGraph schema JSON file."""

    path: Path

    def load(self) -> dict[str, Any]:
        """Load the schema JSON from disk."""
        return cast(dict[str, Any], json.loads(self.path.read_text(encoding="utf-8")))

    @classmethod
    def from_path(cls, path: str | Path) -> GraphSchema:
        return cls(Path(path))


@dataclass(frozen=True)
class HierarchicalGraphEntity:
    tenant_id: str
    entity_id: str
    name: str
    layer: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_graph_layer(self.layer)


@dataclass(frozen=True)
class HierarchicalGraphRelation:
    tenant_id: str
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    confidence: float = 1.0
    source_layer: str | None = None
    target_layer: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_cross_layer_edge_type(self.relation_type)
        if self.source_layer is not None:
            validate_graph_layer(self.source_layer)
        if self.target_layer is not None:
            validate_graph_layer(self.target_layer)


@dataclass(frozen=True)
class HierarchicalGraphTraversalQuery:
    tenant_id: str
    start_entity_ids: tuple[str, ...]
    layer_filter: frozenset[str] = frozenset()
    relation_type_filter: frozenset[str] = frozenset()
    max_hops: int = 1
    limit: int = 50


class InMemoryHierarchicalGraphIndex:
    """Tenant-safe deterministic in-memory index used by unit contracts."""

    def __init__(
        self,
        entities: Iterable[HierarchicalGraphEntity] = (),
        relations: Iterable[HierarchicalGraphRelation] = (),
    ) -> None:
        self._entities = {(entity.tenant_id, entity.entity_id): entity for entity in entities}
        self._relations: list[HierarchicalGraphRelation] = []
        for relation in relations:
            self.add_relation(relation)

    def add_relation(self, relation: HierarchicalGraphRelation) -> None:
        subject = self._entities.get((relation.tenant_id, relation.source_entity_id))
        target = self._entities.get((relation.tenant_id, relation.target_entity_id))
        source_layer = relation.source_layer or (subject.layer if subject else None)
        target_layer = relation.target_layer or (target.layer if target else None)
        self._relations.append(
            HierarchicalGraphRelation(
                tenant_id=relation.tenant_id,
                relation_id=relation.relation_id,
                source_entity_id=relation.source_entity_id,
                target_entity_id=relation.target_entity_id,
                relation_type=relation.relation_type,
                confidence=relation.confidence,
                source_layer=source_layer,
                target_layer=target_layer,
                metadata=relation.metadata,
            )
        )

    def traverse(
        self, query: HierarchicalGraphTraversalQuery
    ) -> tuple[HierarchicalGraphRelation, ...]:
        start = set(query.start_entity_ids)
        results: list[HierarchicalGraphRelation] = []
        for relation in self._relations:
            if relation.tenant_id != query.tenant_id:
                continue
            if relation.source_entity_id not in start and relation.target_entity_id not in start:
                continue
            if (
                query.relation_type_filter
                and relation.relation_type not in query.relation_type_filter
            ):
                continue
            relation_layers = {relation.source_layer, relation.target_layer}
            if query.layer_filter and not (relation_layers & set(query.layer_filter)):
                continue
            results.append(relation)
        return tuple(sorted(results, key=lambda item: item.relation_id)[: query.limit])


@dataclass(frozen=True)
class BitemporalFact:
    tenant_id: str
    fact_id: str
    subject: str
    predicate: str
    object_value: str
    confidence: float
    t_valid: datetime
    t_learned: datetime
    valid_until: datetime | None = None
    status: str = "canonical"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if self.valid_until is not None and self.valid_until <= self.t_valid:
            raise ValueError("valid_until must be after t_valid")

    @property
    def bitemporal_metadata(self) -> dict[str, Any]:
        data = dict(self.metadata)
        data.setdefault("bitemporal_contract", "bitemporal-fact/v1")
        data.setdefault("t_valid", self.t_valid.isoformat())
        data.setdefault("t_learned", self.t_learned.isoformat())
        if self.valid_until is not None:
            data.setdefault("valid_until", self.valid_until.isoformat())
        return data

    def valid_at(self, moment: datetime) -> bool:
        if moment < self.t_valid:
            return False
        return self.valid_until is None or moment < self.valid_until

    def learned_by(self, moment: datetime) -> bool:
        return self.t_learned <= moment


@dataclass(frozen=True)
class BitemporalQuery:
    tenant_id: str
    topic: str
    valid_at: datetime | None = None
    learned_as_of: datetime | None = None
    include_deleted: bool = False
    limit: int = 50


class InMemoryBitemporalFactIndex:
    def __init__(self, facts: Iterable[BitemporalFact] = ()) -> None:
        self._facts = tuple(facts)

    def query_known(self, query: BitemporalQuery) -> tuple[BitemporalFact, ...]:
        topic = query.topic.lower()
        results: list[BitemporalFact] = []
        for fact in self._facts:
            if fact.tenant_id != query.tenant_id:
                continue
            if not query.include_deleted and fact.status == "deleted":
                continue
            if topic not in f"{fact.subject} {fact.predicate} {fact.object_value}".lower():
                continue
            if query.valid_at is not None and not fact.valid_at(query.valid_at):
                continue
            if query.learned_as_of is not None and not fact.learned_by(query.learned_as_of):
                continue
            results.append(fact)
        return tuple(
            sorted(results, key=lambda item: (item.t_learned, item.fact_id))[: query.limit]
        )


def stable_bitemporal_fact_id(
    *,
    tenant_id: str,
    subject: str,
    predicate: str,
    object_value: str,
    t_valid: datetime,
) -> str:
    material = "|".join(
        [tenant_id, subject.lower(), predicate.upper(), object_value.lower(), t_valid.isoformat()]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def bitemporal_fact_from_extraction(
    *,
    tenant_id: str,
    subject: str,
    predicate: str,
    object_value: str,
    confidence: float,
    valid_at: datetime,
    learned_at: datetime,
    metadata: Mapping[str, Any] | None = None,
) -> BitemporalFact:
    merged = dict(metadata or {})
    merged.update(
        {
            "fact_source": "entity_relation_extraction",
            "t_valid": valid_at.isoformat(),
            "t_learned": learned_at.isoformat(),
            "bitemporal_contract": "bitemporal-fact/v1",
        }
    )
    return BitemporalFact(
        tenant_id=tenant_id,
        fact_id=stable_bitemporal_fact_id(
            tenant_id=tenant_id,
            subject=subject,
            predicate=predicate,
            object_value=object_value,
            t_valid=valid_at,
        ),
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        t_valid=valid_at,
        t_learned=learned_at,
        metadata=merged,
    )


def bitemporal_fact_from_promotion(
    *,
    tenant_id: str,
    relation_id: str,
    subject: str,
    predicate: str,
    object_value: str,
    confidence: float,
    valid_from: datetime,
    learned_at: datetime,
    metadata: Mapping[str, Any] | None = None,
) -> BitemporalFact:
    merged = dict(metadata or {})
    merged.update(
        {
            "fact_source": "graph_fact_promotion",
            "t_valid": valid_from.isoformat(),
            "t_learned": learned_at.isoformat(),
            "bitemporal_contract": "bitemporal-fact/v1",
        }
    )
    return BitemporalFact(
        tenant_id=tenant_id,
        fact_id=relation_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        confidence=confidence,
        t_valid=valid_from,
        t_learned=learned_at,
        metadata=merged,
    )
