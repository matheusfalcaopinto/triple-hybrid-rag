from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, cast

import pytest

from triple_hybrid_rag.graph.voting import FactVoteOutcome, VoteTallyResult


def _load_cascade_reeval_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "cascade_reeval.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.cascade_reeval", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cascade_reeval = _load_cascade_reeval_module()
CascadeReevalConfig = cast(Any, cascade_reeval).CascadeReevalConfig
CascadeReevaluationService = cast(Any, cascade_reeval).CascadeReevaluationService
CascadeTriggerType = cast(Any, cascade_reeval).CascadeTriggerType
FactDependency = cast(Any, cascade_reeval).FactDependency
InMemoryFactDependencyStore = cast(Any, cascade_reeval).InMemoryFactDependencyStore


NOW = datetime(2026, 5, 15, 12, 0, 0)


def test_fact_update_traverses_downstream_dependencies_breadth_first() -> None:
    service = CascadeReevaluationService(config=CascadeReevalConfig(max_depth=3))
    service.add_dependency(_dependency("root", "b-child"))
    service.add_dependency(_dependency("root", "a-child"))
    service.add_dependency(_dependency("a-child", "a-grandchild"))
    service.add_dependency(_dependency("b-child", "b-grandchild"))

    records = service.reevaluate_from_fact_update(
        tenant_id="tenant-a",
        fact_id="root",
        event_id="event-update-1",
        occurred_at=NOW,
        base_confidence=1.0,
    )

    assert [record.fact_id for record in records] == [
        "a-child",
        "b-child",
        "a-grandchild",
        "b-grandchild",
    ]
    assert [record.depth for record in records] == [1, 1, 2, 2]
    assert records[0].dependency_path == ("root", "a-child")
    assert records[2].dependency_path == ("root", "a-child", "a-grandchild")
    assert records[0].trigger_type == CascadeTriggerType.FACT_UPDATED
    assert records[0].reason == "upstream_fact_updated"


def test_contested_blind_vote_tally_triggers_fact_contested_records() -> None:
    service = CascadeReevaluationService(config=CascadeReevalConfig(max_depth=2))
    service.add_dependency(_dependency("candidate-1", "dependent-1", confidence=0.8))
    tally = _tally(
        outcome=FactVoteOutcome.CONTESTED,
        support_ratio=0.52,
        reject_ratio=0.48,
    )

    records = service.reevaluate_from_vote_tally(tally)

    assert len(records) == 1
    assert records[0].fact_id == "dependent-1"
    assert records[0].trigger_type == CascadeTriggerType.FACT_CONTESTED
    assert records[0].trigger_event_id == tally.audit_event_id
    assert records[0].reason == "blind_vote_contested"
    assert records[0].base_confidence == pytest.approx(0.96)
    assert records[0].metadata["root_trigger_metadata"] == MappingProxyType(
        {
            "fact_type": "relation",
            "outcome": "contested",
            "threshold": 0.67,
            "support_ratio": 0.52,
            "reject_ratio": 0.48,
            "claim_chain_records": tally.claim_chain_records,
        }
    )


def test_fact_promotion_event_uses_promotion_trigger_contract() -> None:
    service = CascadeReevaluationService(config=CascadeReevalConfig(max_depth=1))
    service.add_dependency(_dependency("promoted-relation", "dependent-claim"))

    records = service.reevaluate_from_fact_promotion(
        tenant_id="tenant-a",
        fact_id="promoted-relation",
        event_id="promotion:event-1",
        occurred_at=NOW,
        confidence=0.91,
        metadata={"promotion_policy": "evidence_corroborated_v1"},
    )

    assert len(records) == 1
    assert records[0].trigger_type == CascadeTriggerType.FACT_PROMOTED
    assert records[0].reason == "upstream_fact_promoted"
    assert records[0].claim_chain_metadata["source_type"] == "fact_promoted"
    assert records[0].claim_chain_metadata["target_fact_id"] == "dependent-claim"


def test_depth_limit_excludes_facts_beyond_configured_hops() -> None:
    service = CascadeReevaluationService(config=CascadeReevalConfig(max_depth=2))
    service.add_dependency(_dependency("root", "level-1"))
    service.add_dependency(_dependency("level-1", "level-2"))
    service.add_dependency(_dependency("level-2", "level-3"))

    records = service.reevaluate_from_fact_update(
        tenant_id="tenant-a",
        fact_id="root",
        event_id="event-depth",
        occurred_at=NOW,
        base_confidence=1.0,
    )

    assert [record.fact_id for record in records] == ["level-1", "level-2"]
    assert all(record.depth <= 2 for record in records)


def test_cycle_protection_emits_each_downstream_fact_once() -> None:
    service = CascadeReevaluationService(config=CascadeReevalConfig(max_depth=5))
    service.add_dependency(_dependency("root", "a"))
    service.add_dependency(_dependency("a", "b"))
    service.add_dependency(_dependency("b", "a"))
    service.add_dependency(_dependency("b", "root"))
    service.add_dependency(_dependency("b", "c"))

    records = service.reevaluate_from_fact_update(
        tenant_id="tenant-a",
        fact_id="root",
        event_id="event-cycle",
        occurred_at=NOW,
        base_confidence=1.0,
    )

    assert [record.fact_id for record in records] == ["a", "b", "c"]
    assert len({record.fact_id for record in records}) == len(records)


def test_hop_confidence_decay_compounds_with_dependency_confidence() -> None:
    service = CascadeReevaluationService(
        config=CascadeReevalConfig(max_depth=3, hop_confidence_decay=0.5)
    )
    service.add_dependency(_dependency("root", "child", confidence=0.8))
    service.add_dependency(_dependency("child", "grandchild", confidence=0.5))

    records = service.reevaluate_from_fact_update(
        tenant_id="tenant-a",
        fact_id="root",
        event_id="event-decay",
        occurred_at=NOW,
        base_confidence=0.9,
    )

    assert records[0].fact_id == "child"
    assert records[0].dependency_confidence == pytest.approx(0.8)
    assert records[0].reevaluation_confidence == pytest.approx(0.9 * 0.8 * 0.5)
    assert records[1].fact_id == "grandchild"
    assert records[1].dependency_confidence == pytest.approx(0.4)
    assert records[1].reevaluation_confidence == pytest.approx(0.9 * 0.8 * 0.5 * 0.25)


def test_store_is_tenant_scoped_and_filters_low_confidence_edges() -> None:
    store = InMemoryFactDependencyStore()
    service = CascadeReevaluationService(
        store=store,
        config=CascadeReevalConfig(max_depth=1, min_dependency_confidence=0.5),
    )
    service.add_dependency(_dependency("root", "kept", confidence=0.5))
    service.add_dependency(_dependency("root", "filtered", confidence=0.49))
    service.add_dependency(_dependency("root", "other-tenant", tenant_id="tenant-b"))

    records = service.reevaluate_from_fact_update(
        tenant_id="tenant-a",
        fact_id="root",
        event_id="event-filter",
        occurred_at=NOW,
        base_confidence=1.0,
    )

    assert [record.fact_id for record in records] == ["kept"]
    assert [dependency.downstream_fact_id for dependency in store.dependencies_for_tenant("tenant-a")] == [
        "filtered",
        "kept",
    ]


def test_fact_dependencies_schema_is_additive_tenant_scoped_and_rls_enabled() -> None:
    schema = (Path(__file__).resolve().parents[1] / "database" / "schema.sql").read_text()

    assert "CREATE TABLE IF NOT EXISTS fact_dependencies" in schema
    assert "tenant_id TEXT NOT NULL" in schema
    assert "CHECK (upstream_fact_id <> downstream_fact_id)" in schema
    assert "CREATE INDEX IF NOT EXISTS fact_dependencies_upstream_idx" in schema
    assert "CREATE INDEX IF NOT EXISTS fact_dependencies_downstream_idx" in schema
    assert "ALTER TABLE fact_dependencies ENABLE ROW LEVEL SECURITY" in schema
    assert "CREATE POLICY fact_dependencies_tenant_isolation" in schema
    assert "rag_tenant_matches_current(tenant_id)" in schema


def _dependency(
    upstream_fact_id: str,
    downstream_fact_id: str,
    *,
    tenant_id: str = "tenant-a",
    confidence: float = 1.0,
) -> Any:
    return FactDependency(
        tenant_id=tenant_id,
        upstream_fact_id=upstream_fact_id,
        downstream_fact_id=downstream_fact_id,
        dependency_type="derived_from",
        confidence=confidence,
        created_at=NOW,
        metadata={"source": "unit-test"},
    )


def _tally(
    *,
    outcome: FactVoteOutcome,
    support_ratio: float,
    reject_ratio: float,
) -> VoteTallyResult:
    return VoteTallyResult(
        tenant_id="tenant-a",
        fact_id="candidate-1",
        fact_type="relation",
        outcome=outcome,
        threshold=0.67,
        support_score=support_ratio,
        reject_score=reject_ratio,
        abstain_score=0.0,
        support_ratio=support_ratio,
        reject_ratio=reject_ratio,
        tally_timestamp=NOW,
        ballot_count=2,
        audit_event_id="blind-vote-audit:event-1",
        claim_chain_records=(
            MappingProxyType(
                {
                    "tenant_id": "tenant-a",
                    "owner_type": "candidate_fact",
                    "owner_id": "candidate-1",
                    "source_type": "blind_vote_tally",
                    "source_event_id": "blind-vote-audit:event-1",
                    "link_type": "contradicts",
                    "status_effect": "disputed",
                    "metadata": {"outcome": outcome.value},
                }
            ),
        ),
        metadata={"source_weights_version": "test"},
    )
