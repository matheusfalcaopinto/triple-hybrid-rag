"""Contract tests for eval-gated capability metric promotion."""

from copy import deepcopy
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, GateStatus, resolve_capability
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding

CAPABILITY_ID = "research.memory_compression"


def _gate_binding() -> EvalGateBinding:
    return EvalGateBinding(
        tenant_id="gate-metric-contract",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _base_gate() -> dict[str, Any]:
    binding = _gate_binding()
    return {
        "status": GateStatus.PASSING.value,
        "metrics": {
            "pass": True,
            "ndcg@5": 1.0,
            "mrr": 1.0,
            "recall@10": 1.0,
            "p95_latency_ms": 1.0,
            "provider_calls": 0,
        },
        "metadata": {
            **binding.to_dict(),
            "capability_id": CAPABILITY_ID,
            "required_metrics": ["ndcg", "mrr", "recall"],
            "threshold_version": "retrieval_quality.v1",
            "metric_thresholds": {"min_ndcg": 1.0, "min_mrr": 1.0, "min_recall": 1.0},
            "pass_explicit": True,
            "validation_tier": "candidate_runtime_real_provider",
            "real_provider_validation": True,
            "promotion_eligible": True,
            "controlled_degradation_detected": True,
            "feature_exercised": True,
        },
    }


def _resolve(gate: dict[str, Any]):
    capability = CAPABILITY_REGISTRY[CAPABILITY_ID]
    assert capability.eval_gate is not None
    config_kwargs: dict[str, Any] = {
        "_env_file": None,
        "rag_memory_compression_enabled": True,
        "rag_feature_rollback_enabled": False,
    }
    return resolve_capability(
        CAPABILITY_ID,
        config=RAGConfig(**config_kwargs),
        eval_gate_binding=_gate_binding(),
        eval_gate_status={capability.eval_gate.gate_id: gate},
    )


def _gate_with(
    *,
    required_metrics: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    remove_required_metrics: bool = False,
) -> dict[str, Any]:
    gate = deepcopy(_base_gate())
    if remove_required_metrics:
        gate["metadata"].pop("required_metrics")
    elif required_metrics is not None:
        gate["metadata"]["required_metrics"] = required_metrics
    if metrics is not None:
        gate["metrics"] = metrics
    return gate


def test_memory_compression_gate_accepts_complete_canonical_metric_contract() -> None:
    resolution = _resolve(_base_gate())

    assert resolution.enabled is True
    assert resolution.reason == "enabled"


@pytest.mark.parametrize(
    ("gate", "expected_reason"),
    (
        (
            _gate_with(required_metrics=[]),
            "eval_gate_required_metrics_invalid",
        ),
        (
            _gate_with(required_metrics=["ndcg", "mrr"]),
            "eval_gate_required_metrics_invalid",
        ),
        (
            _gate_with(required_metrics=["ndcg", "mrr", "recall", "foreign_metric"]),
            "eval_gate_required_metrics_invalid",
        ),
        (
            _gate_with(required_metrics=["ndcg", "mrr", "recall", "recall"]),
            "eval_gate_required_metrics_invalid",
        ),
        (
            _gate_with(remove_required_metrics=True),
            "eval_gate_metadata_missing",
        ),
        (
            _gate_with(metrics={"pass": True, "ndcg": float("nan"), "mrr": 1.0, "recall": 1.0}),
            "eval_gate_required_metrics_invalid",
        ),
        (
            _gate_with(metrics={"pass": True, "ndcg": True, "mrr": 1.0, "recall": 1.0}),
            "eval_gate_required_metrics_invalid",
        ),
    ),
)
def test_memory_compression_gate_rejects_untrusted_metric_contracts(
    gate: dict[str, Any],
    expected_reason: str,
) -> None:
    resolution = _resolve(gate)

    assert resolution.enabled is False
    assert resolution.reason == expected_reason


def test_memory_compression_gate_accepts_public_metric_aliases_when_unambiguous() -> None:
    gate = _gate_with(
        required_metrics=["ndcg@5", "mrr", "recall@10"],
        metrics={
            "pass": True,
            "ndcg@5": 1.0,
            "mrr": 1.0,
            "recall@10": 1.0,
            "p95_latency_ms": 1.0,
            "provider_calls": 0,
        },
    )

    resolution = _resolve(gate)

    assert resolution.enabled is True
    assert resolution.reason == "enabled"


def test_memory_compression_gate_rejects_ambiguous_public_metric_aliases() -> None:
    gate = _gate_with(
        metrics={"pass": True, "ndcg": 1.0, "ndcg@5": 1.0, "mrr": 1.0, "recall": 1.0},
    )

    resolution = _resolve(gate)

    assert resolution.enabled is False
    assert resolution.reason == "eval_gate_required_metrics_invalid"
