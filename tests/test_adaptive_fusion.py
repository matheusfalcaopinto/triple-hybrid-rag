from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    CapabilityStatus,
    GateStatus,
)


def _load_adaptive_fusion_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "retrieval"
        / "adaptive_fusion.py"
    )
    spec = importlib.util.spec_from_file_location("test_adaptive_fusion_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_adaptive_fusion_module = _load_adaptive_fusion_module()
AdaptiveFusion = _adaptive_fusion_module.AdaptiveFusion
AdaptiveFusionConfig = _adaptive_fusion_module.AdaptiveFusionConfig
QueryFeatures = _adaptive_fusion_module.QueryFeatures
QueryIntent = _adaptive_fusion_module.QueryIntent


def _exploratory_features() -> Any:
    return QueryFeatures(
        word_count=6,
        char_count=42,
        primary_intent=QueryIntent.EXPLORATORY,
        intent_confidence=0.8,
        keyword_density=0.5,
        abstraction_level="medium",
    )


def test_score_variance_penalizes_noisy_channel_weight() -> None:
    fusion = AdaptiveFusion()

    weights = fusion.compute_weights(
        _exploratory_features(),
        {
            "lexical": [0.80, 0.79, 0.81, 0.80],
            "semantic": [1.00, 0.05, 0.95, 0.10],
            "graph": [0.70, 0.69, 0.71, 0.70],
        },
    )

    assert weights.lexical_weight > weights.semantic_weight
    assert "semantic:confidence" in weights.reasoning
    assert weights.confidence < 0.8


def test_empty_channel_scores_preserve_baseline_fallback() -> None:
    fusion = AdaptiveFusion()
    features = _exploratory_features()

    no_scores = fusion.compute_weights(features, {})
    empty_scores = fusion.compute_weights(
        features,
        {"lexical": [], "semantic": [], "graph": []},
    )

    assert empty_scores.to_dict() == no_scores.to_dict()
    assert empty_scores.confidence == no_scores.confidence
    assert "no channel score distributions" in empty_scores.reasoning


def test_disabled_mode_uses_safe_static_defaults() -> None:
    config = AdaptiveFusionConfig(
        enabled=False,
        default_lexical_weight=0.2,
        default_semantic_weight=0.3,
        default_graph_weight=0.5,
    )
    fusion = AdaptiveFusion(config)

    weights = fusion.compute_weights(
        _exploratory_features(),
        {"lexical": [0.1, 0.9], "semantic": [0.8, 0.8], "graph": [0.7, 0.7]},
    )

    assert weights.lexical_weight == 0.2
    assert weights.semantic_weight == 0.3
    assert weights.graph_weight == 0.5
    assert weights.confidence == 1.0
    assert "disabled" in weights.reasoning


def test_adaptive_fusion_capability_is_production_ready_with_eval_evidence() -> None:
    capability = CAPABILITY_REGISTRY["research.adaptive_search_depth"]

    assert capability.status == CapabilityStatus.IMPLEMENTED
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.runtime_selectable is True
    assert capability.requires_eval_gate is False
    assert capability.metadata is not None
    assert capability.metadata["ledger_feature_id"] == "6"
    assert capability.metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_adaptive_fusion.py"
