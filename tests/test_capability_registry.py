"""Contract tests for the Task-6 capability registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from triple_hybrid_rag.capabilities import (
    ADVANCED_CAPABILITY_IDS,
    CAPABILITY_REGISTRY,
    CapabilityKind,
    CapabilityLifecycle,
    capability_matrix,
    resolve_capability,
    transition_capability_lifecycle,
    transition_lifecycle_state,
)
from triple_hybrid_rag.config import RAGConfig

EXPECTED_LEDGER_CAPABILITY_COUNT = 168

EXPECTED_ADVANCED_CAPABILITIES = {
    "bm25",
    "hyde",
    "query_expansion",
    "splade",
    "multi_stage_rerank",
    "self_rag",
    "corrective_rag",
    "agentic_rag",
    "web_search",
    "graph_promotion",
    "temporal_memory",
    "multimodal_retrieval",
}


def test_advanced_capabilities_require_eval_gates() -> None:
    """Every advanced feature is gated and defaults off until evals pass."""

    assert set(ADVANCED_CAPABILITY_IDS) == EXPECTED_ADVANCED_CAPABILITIES

    for capability_id in ADVANCED_CAPABILITY_IDS:
        capability = CAPABILITY_REGISTRY[capability_id]

        assert capability.kind == CapabilityKind.FEATURE
        assert capability.default_enabled is False
        assert capability.eval_gate is not None
        assert capability.eval_gate.gate_id.startswith("eval.")
        assert capability.eval_gate.required_status == "passing"


def test_capability_matrix_is_machine_readable_and_complete() -> None:
    """Registry metadata is data, not comments, and can drive product surfaces."""

    matrix = capability_matrix()
    _ = json.dumps(matrix, sort_keys=True)

    for capability_id, capability in matrix.items():
        assert capability_id == capability["capability_id"]
        assert capability["name"]
        assert capability["maturity"]
        assert "dependencies" in capability
        assert capability["risk"]
        assert capability["latency_cost_budget"]["max_latency_ms"] > 0
        assert capability["tenant_sensitivity"]["rule"]
        assert "default_enabled" in capability
        assert "eval_gate" in capability
        assert capability["rollback_path"]
        assert "dashboard_exposure" in capability
        assert capability["lifecycle_state"] in {state.value for state in CapabilityLifecycle}
        assert "requires_eval_gate" in capability
        assert "rollback_state" in capability
        assert capability["metadata"]["lifecycle"] == capability["lifecycle_state"]
        assert capability["metadata"]["requires_eval_gate"] == str(
            capability["requires_eval_gate"]
        ).lower()


def test_capability_registry_covers_feature_ledger_lifecycle_entries() -> None:
    """Every canonical ledger feature has one registry lifecycle entry."""

    ledger_path = Path(__file__).resolve().parents[1] / "docs" / "FEATURE_LEDGER.md"
    ledger_text = ledger_path.read_text(encoding="utf-8")
    ledger_payload = json.loads(ledger_text.split("```yaml", 1)[1].split("```", 1)[0])
    ledger_features = ledger_payload["features"]
    matrix = capability_matrix()

    assert len(ledger_features) == EXPECTED_LEDGER_CAPABILITY_COUNT
    assert len(CAPABILITY_REGISTRY) == EXPECTED_LEDGER_CAPABILITY_COUNT
    assert len(matrix) == EXPECTED_LEDGER_CAPABILITY_COUNT

    ledger_feature_ids = {str(feature["id"]) for feature in ledger_features}
    registry_feature_ids = {
        capability["metadata"].get("ledger_feature_id") for capability in matrix.values()
    }

    assert registry_feature_ids == ledger_feature_ids
    for capability in matrix.values():
        metadata = capability["metadata"]
        assert capability["lifecycle_state"] in {state.value for state in CapabilityLifecycle}
        assert metadata["lifecycle"] == capability["lifecycle_state"]
        assert metadata["requires_eval_gate"] == str(capability["requires_eval_gate"]).lower()
        assert "rollback_state" in metadata or capability["rollback_state"] is None


def test_provider_capabilities_are_declared_without_sdk_dependencies() -> None:
    """Provider metadata belongs in the matrix without adapter implementation work."""

    providers = {
        capability_id: capability
        for capability_id, capability in CAPABILITY_REGISTRY.items()
        if capability.kind == CapabilityKind.PROVIDER
    }

    assert {"provider.local_vrag", "provider.jina_embedding", "provider.jina_rerank"}.issubset(
        providers
    )
    assert providers["provider.local_vrag"].tenant_sensitivity.requires_policy_check is True
    assert providers["provider.jina_embedding"].tenant_sensitivity.external_provider == "jina"


def test_bm25_experiment_disabled_until_eval() -> None:
    """BM25 cannot be selected for production routes without a passing eval gate."""

    from triple_hybrid_rag.capabilities import GateStatus

    capability = CAPABILITY_REGISTRY["bm25"]

    assert capability.config_flag == "rag_bm25_enabled"
    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.requires_eval_gate is True
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["lifecycle"] == "production_ready"
    assert capability.metadata["requires_eval_gate"] == "true"
    assert capability.metadata["rollback_state"] == "implemented_disabled"
    assert capability.metadata["safe_default"] == "disabled"
    assert capability.metadata["eval_gate_evidence_status"] == "passing"
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_bm25_backend.py"
    assert capability.metadata["ledger_feature_id"] == "5"

    blocked = resolve_capability("bm25", tenant_overrides={"bm25": True})

    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.gate_id == "eval.bm25.retrieval_quality"
    assert blocked.gate_status == GateStatus.UNKNOWN.value

    allowed = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status={"eval.bm25.retrieval_quality": GateStatus.PASSING},
    )

    assert allowed.enabled is True


def test_lifecycle_transitions_valid() -> None:
    """Sequential lifecycle promotion is accepted and reflected on copied entries."""

    assert (
        transition_lifecycle_state(
            CapabilityLifecycle.ABSENT,
            CapabilityLifecycle.SCAFFOLD_ONLY,
        )
        == CapabilityLifecycle.SCAFFOLD_ONLY
    )

    capability = CAPABILITY_REGISTRY["code_aware_ingestion"]
    transitioned = transition_capability_lifecycle(
        capability,
        CapabilityLifecycle.IMPLEMENTED_DISABLED,
    )

    assert transitioned is not capability
    assert transitioned.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert transitioned.metadata is not None
    assert transitioned.metadata["lifecycle"] == CapabilityLifecycle.IMPLEMENTED_DISABLED.value


def test_lifecycle_skip_guard() -> None:
    """Lifecycle promotion cannot skip required safety states."""

    with pytest.raises(ValueError, match="absent -> production_ready"):
        _ = transition_lifecycle_state(
            CapabilityLifecycle.ABSENT,
            CapabilityLifecycle.PRODUCTION_READY,
        )


def test_scaffold_only_never_enabled() -> None:
    """Scaffold-only lifecycle blocks runtime selection even when explicitly enabled."""

    blocked = resolve_capability(
        "code_aware_ingestion",
        config=RAGConfig(rag_code_ingestion_enabled=True),
    )

    assert blocked.enabled is False
    assert blocked.requested_enabled is True
    assert blocked.config_enabled is True
    assert blocked.reason == "lifecycle_scaffold_only"
