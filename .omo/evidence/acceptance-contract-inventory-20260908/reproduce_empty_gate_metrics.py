"""Read-only, synthetic public-resolver reproduction; never persists a gate."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, resolve_capability
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding


def main() -> None:
    capability_id = "research.memory_compression"
    capability = CAPABILITY_REGISTRY[capability_id]
    assert capability.eval_gate is not None
    binding = EvalGateBinding(
        tenant_id="acceptance-inventory-synthetic",
        config_fingerprint="synthetic-config",
        model_fingerprint="synthetic-model",
        corpus_fingerprint="synthetic-corpus",
        schema_revision="synthetic-schema",
        code_revision="synthetic-code",
    )
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path=str(Path(__file__).with_name("nonexistent-config.toml")),
        rag_memory_compression_enabled=True,
        rag_feature_rollback_enabled=False,
    )
    metadata = {
        **binding.to_dict(),
        "capability_id": capability_id,
        "threshold_version": "retrieval_quality.v1",
        "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
        "pass_explicit": True,
        "validation_tier": "candidate_runtime_real_provider",
        "real_provider_validation": True,
        "promotion_eligible": True,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
    }
    cases = (
        ("empty_required_metrics", [], {"pass": True}),
        ("canonical_names_missing_values", ["ndcg", "mrr", "recall"], {"pass": True}),
        ("metadata_selects_unrelated_metric", ["unrelated"], {"pass": True, "unrelated": 0.1}),
        ("canonical_values_control", ["ndcg", "mrr", "recall"],
         {"pass": True, "ndcg": 1.0, "mrr": 1.0, "recall": 1.0}),
    )
    results = []
    for name, required_metrics, metrics in cases:
        gate = {
            "status": "passing",
            "metrics": metrics,
            "metadata": {**metadata, "required_metrics": required_metrics},
        }
        resolution = resolve_capability(
            capability_id,
            config=config,
            eval_gate_binding=binding,
            eval_gate_status={capability.eval_gate.gate_id: gate},
        )
        results.append({
            "case": name,
            "supplied_required_metrics": required_metrics,
            "supplied_metrics": metrics,
            "public_resolution": asdict(resolution),
        })
    payload = {
        "scope": "Synthetic resolver-only reproduction. No provider, DB, or activation side effect.",
        "note": "Validation booleans are deliberately untrusted synthetic inputs, not real evidence.",
        "capability_id": capability_id,
        "registry_requires_eval_gate": capability.requires_eval_gate,
        "cases": results,
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
