from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest


def _load_credibility_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "credibility.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.credibility", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


credibility = _load_credibility_module()
InMemorySourceCredibilityStore = cast(Any, credibility).InMemorySourceCredibilityStore
SOURCE_CREDIBILITY_BASE_SCORES = cast(Any, credibility).SOURCE_CREDIBILITY_BASE_SCORES
SourceCredibilityRecord = cast(Any, credibility).SourceCredibilityRecord
SourceCredibilityScore = cast(Any, credibility).SourceCredibilityScore
SourceCredibilityTier = cast(Any, credibility).SourceCredibilityTier
build_source_weight_mapping = cast(Any, credibility).build_source_weight_mapping
score_source_credibility = cast(Any, credibility).score_source_credibility
source_credibility_base_score = cast(Any, credibility).source_credibility_base_score
stable_source_credibility_id = cast(Any, credibility).stable_source_credibility_id


def _record(**overrides: object) -> Any:
    values: dict[str, object] = {
        "tenant_id": "tenant-a",
        "source_id": "source-a",
        "tier": "academic",
    }
    values.update(overrides)
    return SourceCredibilityRecord(**values)


def test_exact_seven_tier_baseline_scores() -> None:
    assert dict(SOURCE_CREDIBILITY_BASE_SCORES) == {
        "government_data": 1.0,
        "wire_services": 0.9,
        "academic": 0.8,
        "established_media": 0.6,
        "specialist_blog": 0.4,
        "social_media_verified": 0.2,
        "unverified": 0.1,
    }
    assert source_credibility_base_score(SourceCredibilityTier.GOVERNMENT_DATA) == 1.0
    assert source_credibility_base_score("unverified") == 0.1


def test_topic_adjustment_changes_effective_score_without_changing_baseline() -> None:
    global_record = _record(tier="specialist_blog")
    topic_record = global_record.for_topic("supply-chain", 0.3)

    assert global_record.topic_id is None
    assert global_record.base_score == 0.4
    assert global_record.score == 0.4
    assert topic_record.topic_id == "supply-chain"
    assert topic_record.base_score == 0.4
    assert topic_record.score == 0.7
    assert source_credibility_base_score("specialist_blog") == 0.4


def test_no_infra_store_falls_back_to_global_and_overrides_by_topic() -> None:
    store = InMemorySourceCredibilityStore(
        [
            _record(source_id="source-a", tier="academic"),
            _record(
                source_id="source-a", tier="academic", topic_id="sports", topic_adjustment=-0.2
            ),
            _record(source_id="source-b", tier="wire_services"),
        ]
    )

    global_score = store.score(tenant_id="tenant-a", source_id="source-a")
    topic_score = store.score(tenant_id="tenant-a", source_id="source-a", topic_id="sports")
    fallback_score = store.score(tenant_id="tenant-a", source_id="source-b", topic_id="sports")
    missing_score = store.score(tenant_id="tenant-a", source_id="missing", topic_id="sports")

    assert global_score.score == 0.8
    assert topic_score.score == 0.6
    assert topic_score.topic_id == "sports"
    assert fallback_score.score == 0.9
    assert fallback_score.topic_id is None
    assert missing_score is None


def test_store_ranking_and_ids_are_deterministic() -> None:
    first = _record(source_id="source-b", tier="established_media")
    second = _record(source_id="source-a", tier="wire_services")
    third = _record(source_id="source-c", tier="wire_services")
    store = InMemorySourceCredibilityStore([first, second, third])

    ranked = store.list_scores(tenant_id="tenant-a")

    assert [score.source_id for score in ranked] == ["source-a", "source-c", "source-b"]
    assert first.record_id == stable_source_credibility_id("tenant-a", "source-b")
    assert _record(source_id="source-b", tier="unverified").record_id == first.record_id
    assert ranked[0].to_record()["record_id"] == stable_source_credibility_id(
        "tenant-a", "source-a"
    )


def test_invalid_inputs_raise_clear_validation_errors() -> None:
    with pytest.raises(ValueError, match="unsupported source credibility tier"):
        _record(tier="influencer")
    with pytest.raises(ValueError, match="tenant_id is required"):
        _record(tenant_id="")
    with pytest.raises(ValueError, match="source_id is required"):
        _record(source_id=" ")
    with pytest.raises(ValueError, match="topic_id is required"):
        _record(topic_id="")
    with pytest.raises(ValueError, match="topic_adjustment must be finite"):
        _record(topic_adjustment=float("nan"))
    with pytest.raises(ValueError, match="score"):
        _record(tier="government_data", topic_adjustment=0.01)
    with pytest.raises(ValueError, match="score"):
        SourceCredibilityScore(
            record_id="score-1",
            tenant_id="tenant-a",
            source_id="source-a",
            tier="academic",
            base_score=0.8,
            score=1.2,
        )


def test_scores_are_numeric_inputs_for_texxr_and_blind_voting() -> None:
    record = _record(
        source_id="source-a", tier="academic", topic_id="medicine", topic_adjustment=0.1
    )
    score = score_source_credibility(record)

    texxr_fact_payload = {
        "fact_id": "fact-1",
        "source_id": score.source_id,
        "source_credibility": score.source_credibility,
    }
    source_weights = build_source_weight_mapping([score])

    assert isinstance(score.source_credibility, float)
    assert texxr_fact_payload["source_credibility"] == 0.9
    assert source_weights == {"source-a": 0.9}
    assert score.to_record()["source_weight"] == 0.9
    assert record.to_record()["source_credibility"] == 0.9


def test_source_weights_merge_topic_specific_and_global_records() -> None:
    store = InMemorySourceCredibilityStore(
        [
            _record(source_id="alpha", tier="unverified"),
            _record(source_id="alpha", tier="specialist_blog", topic_id="energy"),
            _record(source_id="beta", tier="established_media"),
        ]
    )

    assert store.source_weights(tenant_id="tenant-a", topic_id="energy") == {
        "alpha": 0.4,
        "beta": 0.6,
    }
    assert store.source_weights(tenant_id="tenant-a") == {"alpha": 0.1, "beta": 0.6}
