from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import pytest

import triple_hybrid_rag.capabilities as module
from triple_hybrid_rag.capabilities import LatencyCostBudget
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding


def gate_binding() -> EvalGateBinding:
    return EvalGateBinding(
        tenant_id="tenant-a",
        config_fingerprint="config:real-pg",
        model_fingerprint="model:no-provider-calls",
        corpus_fingerprint="corpus:id45-real-pg",
        schema_revision="schema:v014",
        code_revision="code:b464103",
    )


def graph_write_capability_with_test_budget(capability: Any) -> Any:
    return replace(
        capability,
        latency_cost_budget=LatencyCostBudget(
            max_latency_ms=500, cost_tier="test", max_provider_calls=0
        ),
    )


def graph_gate_payload(module: Any, *, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    binding = gate_binding().to_dict()
    metrics: dict[str, Any] = {
        "pass": True,
        "serialization_violations": 0,
        "duplicate_effects": 0,
        "tenant_leaks": 0,
        "recovery_failures": 0,
        "provider_calls": 0,
        "p95_latency_ms": 500,
    }
    metadata: dict[str, Any] = {
        **binding,
        "capability_id": "graph_write_serialization",
        "required_metrics": [
            "serialization_violations",
            "duplicate_effects",
            "tenant_leaks",
            "recovery_failures",
            "provider_calls",
            "p95_latency_ms",
        ],
        "threshold_version": "graph_write_serialization.v1",
        "metric_thresholds": {
            "serialization_violations": {"max": 0.0},
            "duplicate_effects": {"max": 0.0},
            "tenant_leaks": {"max": 0.0},
            "recovery_failures": {"max": 0.0},
            "provider_calls": {"max": 0.0},
            "p95_latency_ms": {"max": 500.0},
        },
        "pass_explicit": True,
        "validation_tier": "candidate_runtime_real_postgresql",
        "real_provider_validation": True,
        "real_postgresql_validation": True,
        "promotion_eligible": True,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
    }
    payload = {"status": "passing", "metrics": metrics, "metadata": metadata}
    if overrides:
        for key, value in overrides.items():
            if key.startswith("metrics."):
                metrics[key.removeprefix("metrics.")] = value
            elif key.startswith("metadata."):
                metadata[key.removeprefix("metadata.")] = value
            else:
                payload[key] = value
    return payload


def test_id45_completion_record_declares_graph_write_metrics_and_latency_budget() -> None:
    records = {record["feature_id"]: record for record in module.feature_completion_records()}

    id45 = records[45]
    assert id45["capability_id"] == "graph_write_serialization"
    assert id45["threshold_version"] == "graph_write_serialization.v1"
    assert id45["required_metrics"] == [
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
        "p95_latency_ms",
    ]
    assert id45["metric_thresholds"] == {
        "serialization_violations": {"max": 0.0},
        "duplicate_effects": {"max": 0.0},
        "tenant_leaks": {"max": 0.0},
        "recovery_failures": {"max": 0.0},
        "provider_calls": {"max": 0.0},
        "p95_latency_ms": {"max": 500.0},
    }
    assert (
        id45["metric_thresholds"]["p95_latency_ms"]["max"]
        == module.CAPABILITY_REGISTRY[
            "graph_write_serialization"
        ].latency_cost_budget.max_latency_ms
    )


def test_retrieval_gate_contract_remains_unchanged_for_id135() -> None:
    records = {record["feature_id"]: record for record in module.feature_completion_records()}

    id135 = records[135]
    assert id135["threshold_version"] == "retrieval_quality.v1"
    assert id135["required_metrics"] == ["ndcg", "mrr", "recall"]
    assert id135["metric_thresholds"] == {
        "ndcg": {"min": 1.0},
        "mrr": {"min": 1.0},
        "recall": {"min": 1.0},
    }


def test_graph_write_gate_allows_real_postgresql_zero_violation_evidence() -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = graph_write_capability_with_test_budget(
        module.replace(
            capability,
            lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
            status=module.CapabilityStatus.IMPLEMENTED,
            runtime_selectable=True,
        )
    )
    original = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted
    try:
        gate_id = promoted.eval_gate.gate_id
        result = module.resolve_capability(
            "graph_write_serialization",
            config=cast(Any, RAGConfig)(_env_file=None),
            tenant_overrides={"graph_write_serialization": True},
            eval_gate_status={gate_id: graph_gate_payload(module)},
            eval_gate_binding=gate_binding(),
        )
    finally:
        module.CAPABILITY_REGISTRY["graph_write_serialization"] = original

    assert result.enabled is True
    assert result.reason == "enabled"


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"metrics.duplicate_effects": 1}, "eval_gate_required_metrics_invalid"),
        ({"metrics.tenant_leaks": 1}, "eval_gate_required_metrics_invalid"),
        ({"metrics.recovery_failures": 1}, "eval_gate_required_metrics_invalid"),
        ({"metrics.serialization_violations": 1}, "eval_gate_required_metrics_invalid"),
        ({"metrics.provider_calls": 1}, "eval_gate_required_metrics_invalid"),
        ({"metrics.p95_latency_ms": 501}, "eval_gate_required_metrics_invalid"),
        ({"metadata.real_provider_validation": False}, "eval_gate_not_real_provider_validated"),
        ({"metadata.real_postgresql_validation": False}, "eval_gate_not_real_postgresql_validated"),
        (
            {"metadata.controlled_degradation_detected": False},
            "eval_gate_controlled_degradation_missing",
        ),
        ({"metadata.feature_exercised": False}, "eval_gate_feature_not_exercised"),
    ],
)
def test_graph_write_gate_rejects_non_promotable_evidence(
    override: dict[str, Any], reason: str
) -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = module.replace(
        capability,
        lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
        status=module.CapabilityStatus.IMPLEMENTED,
        runtime_selectable=True,
    )
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted

    gate_id = promoted.eval_gate.gate_id
    result = module.resolve_capability(
        "graph_write_serialization",
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={gate_id: graph_gate_payload(module, overrides=override)},
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == reason


def test_graph_write_gate_rejects_retrieval_metric_substitution() -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = module.replace(
        capability,
        lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
        status=module.CapabilityStatus.IMPLEMENTED,
        runtime_selectable=True,
    )
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted

    gate_id = promoted.eval_gate.gate_id
    payload = graph_gate_payload(module)
    payload["metrics"] = {"pass": True, "ndcg": 1.0, "mrr": 1.0, "recall": 1.0}
    payload["metadata"]["required_metrics"] = ["ndcg", "mrr", "recall"]
    payload["metadata"]["threshold_version"] = "retrieval_quality.v1"
    payload["metadata"]["metric_thresholds"] = {
        "ndcg": {"min": 1.0},
        "mrr": {"min": 1.0},
        "recall": {"min": 1.0},
    }

    result = module.resolve_capability(
        "graph_write_serialization",
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={gate_id: payload},
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_threshold_version_mismatch"


@pytest.mark.parametrize(
    "override",
    [
        {"metrics.serialization_violations": -1},
        {"metrics.duplicate_effects": -1.0},
        {"metrics.tenant_leaks": -0.1},
        {"metrics.recovery_failures": math.nan},
        {"metrics.provider_calls": math.inf},
        {"metrics.p95_latency_ms": -1},
        {"metrics.provider_calls": True},
        {"metrics.provider_calls": 0.5},
        {"metrics.serialization_violations": 0.5},
    ],
)
def test_graph_write_gate_rejects_negative_nonfinite_bool_or_fractional_count_metrics(
    override: dict[str, Any],
) -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = module.replace(
        capability,
        lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
        status=module.CapabilityStatus.IMPLEMENTED,
        runtime_selectable=True,
    )
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted

    result = module.resolve_capability(
        "graph_write_serialization",
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={
            promoted.eval_gate.gate_id: graph_gate_payload(module, overrides=override)
        },
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_required_metrics_invalid"


@pytest.mark.parametrize(
    "required_metrics",
    [
        [
            "serialization_violations",
            "duplicate_effects",
            "tenant_leaks",
            "recovery_failures",
            "provider_calls",
            "provider_calls",
            "p95_latency_ms",
        ],
        [
            "serialization_violations",
            "duplicate_effects",
            "tenant_leaks",
            "recovery_failures",
            "p95_latency_ms",
        ],
    ],
)
def test_graph_write_gate_rejects_duplicate_or_missing_metric_contract(
    required_metrics: list[str],
) -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = module.replace(
        capability,
        lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
        status=module.CapabilityStatus.IMPLEMENTED,
        runtime_selectable=True,
    )
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted

    result = module.resolve_capability(
        "graph_write_serialization",
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={
            promoted.eval_gate.gate_id: graph_gate_payload(
                module,
                overrides={"metadata.required_metrics": required_metrics},
            )
        },
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_required_metrics_invalid"


def test_graph_write_gate_rejects_missing_metric_value() -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = module.replace(
        capability,
        lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
        status=module.CapabilityStatus.IMPLEMENTED,
        runtime_selectable=True,
    )
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted
    payload = graph_gate_payload(module)
    del payload["metrics"]["provider_calls"]

    result = module.resolve_capability(
        "graph_write_serialization",
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={promoted.eval_gate.gate_id: payload},
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_required_metrics_invalid"


@pytest.mark.parametrize(
    "threshold_patch",
    [
        {"provider_calls": {"max": 0.0, "min": 0.0}},
        {"provider_calls": {"min": 0.0}},
        {"provider_calls": {"max": -1.0}},
        {"provider_calls": {"max": math.inf}},
        {"provider_calls": {"max": True}},
    ],
)
def test_graph_write_gate_rejects_noncanonical_threshold_shapes(
    threshold_patch: dict[str, Any],
) -> None:
    capability = module.CAPABILITY_REGISTRY["graph_write_serialization"]
    promoted = module.replace(
        capability,
        lifecycle_state=module.CapabilityLifecycle.PRODUCTION_READY,
        status=module.CapabilityStatus.IMPLEMENTED,
        runtime_selectable=True,
    )
    module.CAPABILITY_REGISTRY["graph_write_serialization"] = promoted
    payload = graph_gate_payload(module)
    payload["metadata"]["metric_thresholds"] = {
        **payload["metadata"]["metric_thresholds"],
        **threshold_patch,
    }

    result = module.resolve_capability(
        "graph_write_serialization",
        config=cast(Any, RAGConfig)(_env_file=None),
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={promoted.eval_gate.gate_id: payload},
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_threshold_version_mismatch"


def test_retrieval_promotion_validator_still_rejects_nested_threshold_metadata() -> None:
    payload = {
        "status": "passing",
        "metrics": {"pass": True, "ndcg": 1.0, "mrr": 1.0, "recall": 1.0},
        "metadata": {
            **gate_binding().to_dict(),
            "capability_id": "bm25",
            "required_metrics": ["ndcg", "mrr", "recall"],
            "threshold_version": "retrieval_quality.v1",
            "metric_thresholds": {
                "ndcg": {"min": 1.0},
                "mrr": {"min": 1.0},
                "recall": {"min": 1.0},
            },
            "pass_explicit": True,
            "validation_tier": "candidate_runtime_real_provider",
            "real_provider_validation": True,
            "promotion_eligible": True,
            "controlled_degradation_detected": True,
            "feature_exercised": True,
        },
    }

    result = module.resolve_capability(
        "bm25",
        config=cast(Any, RAGConfig)(_env_file=None, rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status={"eval.bm25.retrieval_quality": payload},
        eval_gate_binding=gate_binding(),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_threshold_version_mismatch"
