from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest


def _load_graph_schema_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "schema.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.schema_hierarchical_test", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


schema = _load_graph_schema_module()
GRAPH_LAYERS = cast(tuple[str, ...], schema.GRAPH_LAYERS)
CROSS_LAYER_EDGE_TYPES = cast(tuple[str, ...], schema.CROSS_LAYER_EDGE_TYPES)
HierarchicalGraphEntity = cast(Any, schema.HierarchicalGraphEntity)
HierarchicalGraphRelation = cast(Any, schema.HierarchicalGraphRelation)
HierarchicalGraphTraversalQuery = cast(Any, schema.HierarchicalGraphTraversalQuery)
InMemoryHierarchicalGraphIndex = cast(Any, schema.InMemoryHierarchicalGraphIndex)
validate_graph_layer = cast(Any, schema.validate_graph_layer)
validate_cross_layer_edge_type = cast(Any, schema.validate_cross_layer_edge_type)


def test_graph_schema_exposes_exact_five_layers_and_edge_types() -> None:
    assert GRAPH_LAYERS == (
        "Macro-Economic",
        "Corporate-Market",
        "Geopolitical",
        "Elite-Individual",
        "Information-Media",
    )
    assert CROSS_LAYER_EDGE_TYPES == (
        "causes",
        "enables",
        "contradicts",
        "correlates_with",
        "funded_by",
    )


def test_graph_package_reexports_puppygraph_client() -> None:
    from triple_hybrid_rag.graph import PuppyGraphClient
    from triple_hybrid_rag.graph.puppygraph import PuppyGraphClient as DirectPuppyGraphClient

    assert PuppyGraphClient is DirectPuppyGraphClient


def test_hierarchical_graph_rejects_invalid_layer_and_edge_type() -> None:
    with pytest.raises(ValueError, match="unsupported graph layer"):
        validate_graph_layer("Technology")
    with pytest.raises(ValueError, match="unsupported cross-layer edge type"):
        validate_cross_layer_edge_type("supports")
    with pytest.raises(ValueError, match="unsupported graph layer"):
        HierarchicalGraphEntity(
            tenant_id="tenant-a",
            entity_id="entity-a",
            name="Entity A",
            layer="Technology",
        )
    with pytest.raises(ValueError, match="unsupported cross-layer edge type"):
        HierarchicalGraphRelation(
            tenant_id="tenant-a",
            relation_id="relation-a",
            source_entity_id="entity-a",
            target_entity_id="entity-b",
            relation_type="supports",
        )


def test_hierarchical_graph_traversal_is_layer_filtered_tenant_safe_and_deterministic() -> None:
    index = InMemoryHierarchicalGraphIndex(
        entities=(
            HierarchicalGraphEntity(
                tenant_id="tenant-a",
                entity_id="macro",
                name="Rates",
                layer="Macro-Economic",
            ),
            HierarchicalGraphEntity(
                tenant_id="tenant-a",
                entity_id="market",
                name="Liquidity",
                layer="Corporate-Market",
            ),
            HierarchicalGraphEntity(
                tenant_id="tenant-a",
                entity_id="media",
                name="Narrative",
                layer="Information-Media",
            ),
            HierarchicalGraphEntity(
                tenant_id="tenant-b",
                entity_id="market",
                name="Other Tenant Liquidity",
                layer="Corporate-Market",
            ),
        )
    )
    index.add_relation(
        HierarchicalGraphRelation(
            tenant_id="tenant-a",
            relation_id="relation-2",
            source_entity_id="macro",
            target_entity_id="media",
            relation_type="contradicts",
            confidence=0.7,
        )
    )
    index.add_relation(
        HierarchicalGraphRelation(
            tenant_id="tenant-a",
            relation_id="relation-1",
            source_entity_id="macro",
            target_entity_id="market",
            relation_type="causes",
            confidence=0.9,
        )
    )
    index.add_relation(
        HierarchicalGraphRelation(
            tenant_id="tenant-b",
            relation_id="relation-other-tenant",
            source_entity_id="market",
            target_entity_id="market",
            relation_type="causes",
        )
    )

    query = HierarchicalGraphTraversalQuery(
        tenant_id="tenant-a",
        start_entity_ids=("macro",),
        layer_filter=frozenset({"Corporate-Market"}),
    )

    relations = index.traverse(query)

    assert [relation.relation_id for relation in relations] == ["relation-1"]
    assert relations[0].source_layer == "Macro-Economic"
    assert relations[0].target_layer == "Corporate-Market"
    assert all(relation.tenant_id == "tenant-a" for relation in relations)


def test_hierarchical_graph_relation_type_filter_is_exact() -> None:
    index = InMemoryHierarchicalGraphIndex(
        entities=(
            HierarchicalGraphEntity("tenant-a", "macro", "Rates", "Macro-Economic"),
            HierarchicalGraphEntity("tenant-a", "market", "Liquidity", "Corporate-Market"),
            HierarchicalGraphEntity("tenant-a", "elite", "Executive", "Elite-Individual"),
        ),
        relations=(
            HierarchicalGraphRelation(
                "tenant-a", "funded", "elite", "market", "funded_by", confidence=0.8
            ),
            HierarchicalGraphRelation(
                "tenant-a", "enabled", "macro", "market", "enables", confidence=0.6
            ),
        ),
    )

    relations = index.traverse(
        HierarchicalGraphTraversalQuery(
            tenant_id="tenant-a",
            start_entity_ids=("macro", "elite"),
            relation_type_filter=frozenset({"funded_by"}),
        )
    )

    assert [relation.relation_id for relation in relations] == ["funded"]


def test_database_schema_contains_additive_hierarchical_graph_persistence() -> None:
    schema_sql = (Path(__file__).resolve().parents[1] / "database" / "schema.sql").read_text(
        encoding="utf-8"
    )

    assert "ADD COLUMN IF NOT EXISTS graph_layer TEXT" in schema_sql
    assert "ADD COLUMN IF NOT EXISTS source_layer TEXT" in schema_sql
    assert "ADD COLUMN IF NOT EXISTS target_layer TEXT" in schema_sql
    assert "rag_entities_graph_layer_check" in schema_sql
    assert "rag_relations_cross_layer_type_check" in schema_sql
    for layer in GRAPH_LAYERS:
        assert layer in schema_sql
    for edge_type in CROSS_LAYER_EDGE_TYPES:
        assert edge_type in schema_sql
