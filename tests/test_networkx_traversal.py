from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from pydantic import ValidationError

from triple_hybrid_rag.config import RAGConfig


def _load_networkx_traversal_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "networkx_traversal.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.networkx_traversal_test", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


networkx_traversal = _load_networkx_traversal_module()
NetworkXEntityRecord = cast(Any, networkx_traversal.NetworkXEntityRecord)
NetworkXGraphTraversal = cast(Any, networkx_traversal.NetworkXGraphTraversal)
NetworkXRelationRecord = cast(Any, networkx_traversal.NetworkXRelationRecord)


def _entity(tenant_id: str, entity_id: str) -> Any:
    return NetworkXEntityRecord(tenant_id=tenant_id, entity_id=entity_id, name=entity_id.upper())


def _relation(
    tenant_id: str,
    relation_id: str,
    source_entity_id: str,
    target_entity_id: str,
    confidence: float = 1.0,
) -> Any:
    return NetworkXRelationRecord(
        tenant_id=tenant_id,
        relation_id=relation_id,
        source_entity_id=source_entity_id,
        target_entity_id=target_entity_id,
        relation_type="causes",
        confidence=confidence,
    )


def test_simple_paths_are_cycle_safe_depth_limited_and_deterministic() -> None:
    traversal = NetworkXGraphTraversal(
        entities=[_entity("tenant-a", entity_id) for entity_id in ("a", "b", "c", "d")],
        relations=[
            _relation("tenant-a", "r1", "a", "b"),
            _relation("tenant-a", "r2", "b", "c"),
            _relation("tenant-a", "r3", "c", "a"),
            _relation("tenant-a", "r4", "c", "d"),
        ],
    )

    paths = traversal.find_simple_paths(
        tenant_id="tenant-a",
        start_entity_ids=("a",),
        target_entity_ids=("d",),
        max_depth=4,
        limit=10,
    )

    assert [path.node_ids for path in paths] == [("a", "b", "c", "d")]
    assert paths[0].relation_ids == ("r1", "r2", "r4")
    assert len(set(paths[0].node_ids)) == len(paths[0].node_ids)


def test_unbounded_simple_paths_match_relation_traversal_parity() -> None:
    traversal = NetworkXGraphTraversal(
        entities=[_entity("tenant-a", entity_id) for entity_id in ("a", "b", "c", "d")],
        relations=[
            _relation("tenant-a", "r2", "a", "c"),
            _relation("tenant-a", "r1", "a", "b"),
            _relation("tenant-a", "r3", "b", "d"),
        ],
    )

    paths = traversal.find_simple_paths(
        tenant_id="tenant-a",
        start_entity_ids=("a",),
        max_depth=1,
        limit=10,
    )
    related = traversal.find_related_entity_ids(
        tenant_id="tenant-a",
        start_entity_ids=("a",),
        max_depth=1,
        limit=10,
    )

    assert [path.node_ids for path in paths] == [("a", "b"), ("a", "c")]
    assert related == ("b", "c")


def test_mapping_records_support_graph_table_shapes_and_tenant_isolation() -> None:
    traversal = NetworkXGraphTraversal(
        entities=[
            {"tenant_id": "tenant-a", "id": "shared", "name": "Shared A"},
            {"tenant_id": "tenant-a", "id": "target", "name": "Target"},
            {"tenant_id": "tenant-b", "id": "shared", "name": "Shared B"},
            {"tenant_id": "tenant-b", "id": "other", "name": "Other"},
        ],
        relations=[
            {
                "tenant_id": "tenant-a",
                "id": "tenant-a-edge",
                "subject_entity_id": "shared",
                "object_entity_id": "target",
                "relation_type": "SUPPLIES",
            },
            {
                "tenant_id": "tenant-b",
                "id": "tenant-b-edge",
                "subject_entity_id": "shared",
                "object_entity_id": "other",
                "relation_type": "SUPPLIES",
            },
        ],
    )

    paths = traversal.find_simple_paths(
        tenant_id="tenant-a",
        start_entity_ids=("shared",),
        max_depth=2,
        limit=10,
    )

    assert [path.node_ids for path in paths] == [("shared", "target")]
    assert paths[0].relation_ids == ("tenant-a-edge",)


def test_components_discover_weak_and_strong_directed_groups() -> None:
    traversal = NetworkXGraphTraversal(
        entities=[_entity("tenant-a", entity_id) for entity_id in ("a", "b", "c", "d", "e")],
        relations=[
            _relation("tenant-a", "r1", "a", "b"),
            _relation("tenant-a", "r2", "b", "c"),
            _relation("tenant-a", "r3", "c", "a"),
            _relation("tenant-a", "r4", "d", "e"),
        ],
    )

    weak_components = traversal.find_components(tenant_id="tenant-a", component_type="weak")
    strong_components = traversal.find_components(tenant_id="tenant-a", component_type="strong")

    assert [component.node_ids for component in weak_components] == [("a", "b", "c"), ("d", "e")]
    assert strong_components[0].node_ids == ("a", "b", "c")
    assert ("d",) in [component.node_ids for component in strong_components]
    assert ("e",) in [component.node_ids for component in strong_components]


def test_centrality_orders_by_score_then_entity_id() -> None:
    traversal = NetworkXGraphTraversal(
        entities=[_entity("tenant-a", entity_id) for entity_id in ("a", "b", "c", "d")],
        relations=[
            _relation("tenant-a", "r1", "b", "a"),
            _relation("tenant-a", "r2", "b", "c"),
            _relation("tenant-a", "r3", "d", "b"),
        ],
    )

    scores = traversal.compute_centrality(tenant_id="tenant-a", metric="degree", limit=3)

    assert [score.entity_id for score in scores] == ["b", "a", "c"]
    assert scores[0].score > scores[1].score
    assert scores[1].score == pytest.approx(scores[2].score)


def test_empty_graph_returns_empty_results() -> None:
    traversal = NetworkXGraphTraversal()

    assert traversal.find_simple_paths(tenant_id="tenant-a", start_entity_ids=("a",)) == ()
    assert traversal.find_components(tenant_id="tenant-a") == ()
    assert traversal.compute_centrality(tenant_id="tenant-a") == ()


@pytest.mark.asyncio
async def test_async_public_apis_offload_networkx_work(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def fake_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        calls.append(func.__name__)
        return func(*args, **kwargs)

    monkeypatch.setattr(networkx_traversal.asyncio, "to_thread", fake_to_thread)
    traversal = NetworkXGraphTraversal(
        entities=[_entity("tenant-a", "a"), _entity("tenant-a", "b")],
        relations=[_relation("tenant-a", "r1", "a", "b")],
    )

    paths = await traversal.simple_paths(tenant_id="tenant-a", start_entity_ids=("a",))
    related = await traversal.traverse_relations(tenant_id="tenant-a", start_entity_ids=("a",))
    components = await traversal.components(tenant_id="tenant-a")
    scores = await traversal.centrality(tenant_id="tenant-a")

    assert paths[0].node_ids == ("a", "b")
    assert related == ("b",)
    assert components[0].node_ids == ("a", "b")
    assert scores[0].entity_id in {"a", "b"}
    assert calls == [
        "find_simple_paths",
        "find_related_entity_ids",
        "find_components",
        "compute_centrality",
    ]


def test_graph_traversal_engine_config_defaults_to_cte_and_accepts_networkx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_GRAPH_TRAVERSAL_ENGINE", raising=False)

    default_config = RAGConfig(_env_file=None)
    networkx_config = RAGConfig(_env_file=None, rag_graph_traversal_engine="NETWORKX")

    assert default_config.rag_graph_traversal_engine == "cte"
    assert networkx_config.rag_graph_traversal_engine == "networkx"


def test_graph_traversal_engine_config_rejects_unknown_engine() -> None:
    with pytest.raises(ValidationError, match="Graph traversal engine"):
        RAGConfig(_env_file=None, rag_graph_traversal_engine="puppygraph")
