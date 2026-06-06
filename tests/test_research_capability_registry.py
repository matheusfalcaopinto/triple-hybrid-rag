"""Tests for research-derived gated capability scaffolds."""

from __future__ import annotations

from pathlib import Path

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    RESEARCH_CAPABILITY_IDS,
    CapabilityKind,
    CapabilityLifecycle,
    CapabilityStatus,
    GateStatus,
    capability_matrix,
    resolve_capability,
)

EXPECTED_RESEARCH_CAPABILITIES = {
    "research.retrieve_then_verify_routing",
    "research.adaptive_search_depth",
    "research.graph_text_evidence_localization",
    "research.multimodal_kg",
    "research.dag_execution_plans",
    "research.planner_executor_verifier_agents",
    "research.abstain_clarify_policy",
    "research.memory_compression",
    "research.citation_url_health_checks",
    "research.rag_extraction_defenses",
}


def test_research_capabilities_are_registered_as_safe_scaffolds() -> None:
    matrix = capability_matrix()

    assert set(RESEARCH_CAPABILITY_IDS) == EXPECTED_RESEARCH_CAPABILITIES
    assert EXPECTED_RESEARCH_CAPABILITIES.issubset(matrix)

    for capability_id in RESEARCH_CAPABILITY_IDS:
        capability = CAPABILITY_REGISTRY[capability_id]
        payload = matrix[capability_id]

        assert capability.kind == CapabilityKind.FEATURE
        assert capability.default_enabled is False
        if capability.status != CapabilityStatus.SCAFFOLD_ONLY:
            assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
            assert capability.metadata is not None
            assert capability.metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
            assert payload["lifecycle_state"] == CapabilityLifecycle.PRODUCTION_READY.value
            continue

        assert capability.config_flag == f"feature.{capability_id}"
        assert capability.eval_gate is not None
        assert capability.eval_gate.required_status == GateStatus.PASSING.value
        assert capability.risk.value in {"medium", "high"}
        assert capability.status == CapabilityStatus.SCAFFOLD_ONLY
        assert capability.runtime_selectable is False
        assert capability.owner_contract
        assert capability.metadata is not None
        assert capability.metadata["research_derived"] == "true"
        assert payload["status"] == CapabilityStatus.SCAFFOLD_ONLY.value
        assert payload["runtime_selectable"] is False
        assert payload["owner_contract"] == capability.owner_contract


def test_research_capabilities_require_source_references() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    for capability_id in RESEARCH_CAPABILITY_IDS:
        capability = CAPABILITY_REGISTRY[capability_id]

        assert capability.source_references, capability_id
        assert any(reference.startswith("paper:") for reference in capability.source_references)
        for reference in capability.source_references:
            if reference.startswith("paper:"):
                assert reference.removeprefix("paper:")
                continue
            source_path, _, locator = reference.partition(":")
            assert locator, reference
            assert (repo_root / source_path).is_file(), reference


def test_adaptive_query_routing_capability_is_production_ready_with_evidence() -> None:
    capability_id = "research.retrieve_then_verify_routing"
    capability = CAPABILITY_REGISTRY[capability_id]

    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.requires_eval_gate is False
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.runtime_selectable is True
    assert capability.metadata is not None
    assert capability.metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_query_features.py"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-7.2-query-routing.txt"

    allowed = resolve_capability(capability_id, tenant_overrides={capability_id: True})

    assert allowed.enabled is True


def test_research_capability_flag_alone_is_not_enough() -> None:
    capability_id = "research.memory_compression"

    blocked = resolve_capability(capability_id, tenant_overrides={capability_id: True})

    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.gate_status == GateStatus.UNKNOWN.value
