from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest


def _load_importance_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "importance.py"
    )
    spec = importlib.util.spec_from_file_location("triple_hybrid_rag.graph.importance", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


importance = _load_importance_module()
TEXXRImportanceConfig = cast(Any, importance).TEXXRImportanceConfig
TEXXRImportanceScorer = cast(Any, importance).TEXXRImportanceScorer
TEXXRImportanceWeights = cast(Any, importance).TEXXRImportanceWeights
TEXXR_SIGNAL_NAMES = cast(Any, importance).TEXXR_SIGNAL_NAMES
TEXXRFact = cast(Any, importance).TEXXRFact
rank_facts_by_importance = cast(Any, importance).rank_facts_by_importance
score_fact_importance = cast(Any, importance).score_fact_importance

NOW = datetime(2026, 5, 15, 12, 0, 0)


@dataclass(frozen=True)
class FakeFact:
    fact_id: str
    tenant_id: str
    subject: str
    predicate: str
    object_value: str
    observed_at: datetime
    source_id: str
    source_credibility: float
    entity_relevance: float | None = None
    entity_scores: dict[str, float] = field(default_factory=dict)
    corroborating_sources: tuple[str, ...] = ()
    retrieval_layers: tuple[str, ...] = ()
    impacted_layers: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)


def _fact(**overrides: object) -> Any:
    values: dict[str, object] = {
        "fact_id": "fact-1",
        "tenant_id": "tenant-a",
        "subject": "Acme",
        "predicate": "located_in",
        "object_value": "Paris",
        "observed_at": NOW,
        "source_id": "source-a",
        "source_credibility": 0.8,
        "entity_relevance": 0.7,
        "corroborating_sources": ("source-a", "source-b"),
        "retrieval_layers": ("lexical",),
        "impacted_layers": ("semantic",),
    }
    values.update(overrides)
    return TEXXRFact(**values)


def test_weighted_sum_math_and_auditable_components() -> None:
    config = TEXXRImportanceConfig(
        weights=TEXXRImportanceWeights(
            time_recency=0.1,
            entity_relevance=0.2,
            cross_source_corroboration=0.3,
            cross_layer_impact=0.15,
            source_credibility=0.25,
        ),
        corroboration_target_sources=4,
        cross_layer_target_count=4,
    )
    scorer = TEXXRImportanceScorer(config)

    result = scorer.score_fact(_fact(), reference_time=NOW)

    assert tuple(result.components) == TEXXR_SIGNAL_NAMES
    assert result.components == {
        "time_recency": 1.0,
        "entity_relevance": 0.7,
        "cross_source_corroboration": 0.5,
        "cross_layer_impact": 0.5,
        "source_credibility": 0.8,
    }
    assert result.score == pytest.approx(0.665)
    assert result.priority_score == result.score
    assert result.priority_signal == result.score
    assert result.to_record()["tenant_id"] == "tenant-a"
    assert result.to_record()["priority_signal"] == result.score


def test_time_recency_decays_by_configured_half_life() -> None:
    config = TEXXRImportanceConfig(recency_half_life=timedelta(days=10))
    fact = _fact(observed_at=NOW - timedelta(days=10))

    result = TEXXRImportanceScorer(config).score_fact(fact, reference_time=NOW)

    assert result.components["time_recency"] == pytest.approx(0.5)


def test_entity_relevance_uses_explicit_score_scores_or_query_overlap() -> None:
    scorer = TEXXRImportanceScorer()

    explicit = scorer.score_fact(_fact(entity_relevance=0.42), reference_time=NOW)
    by_scores = scorer.score_fact(
        _fact(entity_relevance=None, entity_scores={"Acme": 0.3, "Paris": 0.9}),
        reference_time=NOW,
    )
    by_overlap = scorer.score_fact(
        _fact(entity_relevance=None, entity_scores={}),
        reference_time=NOW,
        query_entities=("Acme", "Globex"),
    )

    assert explicit.components["entity_relevance"] == 0.42
    assert by_scores.components["entity_relevance"] == 0.9
    assert by_overlap.components["entity_relevance"] == 0.5


def test_corroboration_counts_unique_primary_and_supporting_sources() -> None:
    config = TEXXRImportanceConfig(corroboration_target_sources=3)
    fact = _fact(corroborating_sources=("source-a", "source-b", "source-b"))

    result = score_fact_importance(fact, config=config, reference_time=NOW)

    assert result.components["cross_source_corroboration"] == pytest.approx(2 / 3)


def test_cross_layer_impact_counts_unique_layers_and_caps_at_one() -> None:
    config = TEXXRImportanceConfig(cross_layer_target_count=3)
    fact = _fact(
        retrieval_layers=("lexical", "semantic"),
        impacted_layers=("semantic", "graph", "metadata"),
    )

    result = score_fact_importance(fact, config=config, reference_time=NOW)

    assert result.components["cross_layer_impact"] == 1.0


def test_source_credibility_uses_numeric_input_and_default_seam() -> None:
    config = TEXXRImportanceConfig(default_source_credibility=0.35)

    explicit = score_fact_importance(_fact(source_credibility=0.91), reference_time=NOW)
    defaulted = score_fact_importance(
        _fact(source_credibility=None), config=config, reference_time=NOW
    )

    assert explicit.components["source_credibility"] == 0.91
    assert defaulted.components["source_credibility"] == 0.35


def test_mapping_payloads_and_dataclass_facts_are_supported_without_infrastructure() -> None:
    mapping_result = score_fact_importance(
        {
            "fact_id": "fact-map",
            "tenant_id": "tenant-map",
            "subject": "Device 7",
            "predicate": "battery_percent",
            "object": "85",
            "t_valid": NOW.isoformat(),
            "source_id": "source-map",
            "metadata": {
                "source_credibility": 0.6,
                "entity_scores": {"Device 7": 0.75},
                "sources": ("source-map", "source-peer"),
                "layers": ("graph", "semantic"),
            },
        },
        reference_time=NOW,
    )
    dataclass_result = score_fact_importance(
        FakeFact(
            fact_id="fact-dc",
            tenant_id="tenant-dc",
            subject="Acme",
            predicate="owned_by",
            object_value="Globex",
            observed_at=NOW,
            source_id="source-dc",
            source_credibility=0.7,
            entity_relevance=0.4,
            corroborating_sources=("source-dc", "source-peer"),
            retrieval_layers=("graph",),
        ),
        reference_time=NOW,
    )

    assert mapping_result.fact_id == "fact-map"
    assert mapping_result.tenant_id == "tenant-map"
    assert mapping_result.components["entity_relevance"] == 0.75
    assert dataclass_result.fact_id == "fact-dc"
    assert dataclass_result.tenant_id == "tenant-dc"
    assert dataclass_result.components["source_credibility"] == 0.7


def test_rank_facts_by_importance_is_deterministic_for_priority_consumers() -> None:
    facts = [
        _fact(fact_id="fact-low", source_credibility=0.2, entity_relevance=0.2),
        _fact(fact_id="fact-tie-b", source_credibility=0.5, entity_relevance=0.5),
        _fact(fact_id="fact-high", source_credibility=1.0, entity_relevance=1.0),
        _fact(fact_id="fact-tie-a", source_credibility=0.5, entity_relevance=0.5),
    ]

    ranked = rank_facts_by_importance(facts, reference_time=NOW)

    assert [score.fact_id for score in ranked] == [
        "fact-high",
        "fact-tie-a",
        "fact-tie-b",
        "fact-low",
    ]
    assert all(isinstance(score.priority_signal, float) for score in ranked)


def test_invalid_weights_and_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="time_recency"):
        TEXXRImportanceWeights(time_recency=-0.1)
    with pytest.raises(ValueError, match="at least one TEXXR weight"):
        TEXXRImportanceWeights(
            time_recency=0,
            entity_relevance=0,
            cross_source_corroboration=0,
            cross_layer_impact=0,
            source_credibility=0,
        )
    with pytest.raises(ValueError, match="source_credibility"):
        _fact(source_credibility=1.1)
    with pytest.raises(ValueError, match="observed_at cannot be after reference_time"):
        score_fact_importance(_fact(observed_at=NOW + timedelta(seconds=1)), reference_time=NOW)
    with pytest.raises(ValueError, match="fact_id is required"):
        score_fact_importance({"subject": "Acme", "predicate": "located_in", "object": "Paris"})


def test_investigation_queue_compatible_priority_signal_preserves_formula_boundary() -> None:
    score = score_fact_importance(
        _fact(fact_id="fact-priority", source_credibility=0.95, entity_relevance=0.9),
        reference_time=NOW,
    )

    contradiction_count = 2
    source_credibility_gap = score.priority_signal
    queue_priority = contradiction_count * source_credibility_gap

    assert score.to_record()["priority_score"] == score.score
    assert queue_priority == pytest.approx(contradiction_count * score.score)
