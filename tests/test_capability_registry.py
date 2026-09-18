"""Contract tests for the Task-6 capability registry."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pytest

from triple_hybrid_rag.capabilities import (
    _FEATURE_ACCEPTANCE_REQUIREMENTS,
    ADVANCED_CAPABILITY_IDS,
    CAPABILITY_REGISTRY,
    CapabilityKind,
    CapabilityLifecycle,
    GateStatus,
    capability_matrix,
    feature_completion_records,
    resolve_capability,
    transition_capability_lifecycle,
    transition_lifecycle_state,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.evaluation.harness import publish_eval_gate

EXPECTED_LEDGER_CAPABILITY_COUNT = 168
EXPECTED_INTERNAL_CAPABILITIES = {
    "multimodal_retrieval",
    "research.abstain_clarify_policy",
    "research.adaptive_search_depth",
    "research.citation_url_health_checks",
    "research.dag_execution_plans",
    "research.graph_text_evidence_localization",
    "research.multimodal_kg",
    "research.planner_executor_verifier_agents",
    "research.rag_extraction_defenses",
    "research.retrieve_then_verify_routing",
    "temporal_memory",
}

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


def _gate_binding(capability_id: str = "default") -> EvalGateBinding:
    _ = capability_id
    return EvalGateBinding(
        tenant_id="default",
        config_fingerprint="config:test",
        model_fingerprint="model:test",
        corpus_fingerprint="corpus:test",
        schema_revision="schema:test",
        code_revision="code:test",
    )


def _passing_gate(capability_id: str, gate_id: str) -> dict[str, dict[str, object]]:
    return {
        gate_id: {
            "status": "passing",
            "metrics": {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 1.0,
                "provider_calls": 0,
                "pass": True,
            },
            "metadata": {
                "tenant_id": "default",
                "capability_id": capability_id,
                "config_fingerprint": "config:test",
                "model_fingerprint": "model:test",
                "corpus_fingerprint": "corpus:test",
                "schema_revision": "schema:test",
                "code_revision": "code:test",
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
        assert (
            capability["metadata"]["requires_eval_gate"]
            == str(capability["requires_eval_gate"]).lower()
        )


def test_capability_registry_covers_feature_ledger_lifecycle_entries() -> None:
    """Every canonical ledger feature has one registry lifecycle entry."""

    ledger_path = Path(__file__).resolve().parents[1] / "docs" / "FEATURE_LEDGER.md"
    ledger_text = ledger_path.read_text(encoding="utf-8")
    ledger_payload = json.loads(ledger_text.split("```yaml", 1)[1].split("```", 1)[0])
    ledger_features = ledger_payload["features"]
    matrix = capability_matrix()

    assert len(ledger_features) == EXPECTED_LEDGER_CAPABILITY_COUNT
    assert len(CAPABILITY_REGISTRY) == EXPECTED_LEDGER_CAPABILITY_COUNT + len(
        EXPECTED_INTERNAL_CAPABILITIES
    )
    assert len(matrix) == EXPECTED_LEDGER_CAPABILITY_COUNT + len(EXPECTED_INTERNAL_CAPABILITIES)

    ledger_feature_ids = {str(feature["id"]) for feature in ledger_features}
    registry_feature_ids = {
        capability["metadata"].get("ledger_feature_id") for capability in matrix.values()
    }

    assert registry_feature_ids - {None} == ledger_feature_ids
    assert {
        capability_id
        for capability_id, capability in CAPABILITY_REGISTRY.items()
        if "ledger_feature_id" not in dict(capability.metadata or {})
    } == EXPECTED_INTERNAL_CAPABILITIES
    for capability in matrix.values():
        metadata = capability["metadata"]
        assert capability["lifecycle_state"] in {state.value for state in CapabilityLifecycle}
        assert metadata["lifecycle"] == capability["lifecycle_state"]
        assert metadata["requires_eval_gate"] == str(capability["requires_eval_gate"]).lower()
        assert "rollback_state" in metadata or capability["rollback_state"] is None


def test_feature_completion_records_cover_non_excluded_plan_scope() -> None:
    records = feature_completion_records()

    assert len(records) == 166
    assert {record["feature_id"] for record in records}.isdisjoint({74, 130})

    for record in records:
        assert record["capability_id"]
        assert record["declared_interfaces"]
        assert record["implementation_state"] in {state.value for state in CapabilityLifecycle}
        assert record["validation_state"] == "pending"
        assert isinstance(record["interface_evidence"], dict)
        assert isinstance(record["verified_evidence"], list)
        assert isinstance(record["candidate_code_references"], list)
        assert isinstance(record["candidate_evidence"], list)
        assert isinstance(record["candidate_interface_references"], dict)
        assert isinstance(record["interface_bindings"], dict)
        assert isinstance(record["missing_interfaces"], list)
        assert record["ledger_flag"] is None or isinstance(record["ledger_flag"], str)
        assert isinstance(record["runtime_flags"], list)
        assert isinstance(record["ledger_dependencies"], list)
        assert isinstance(record["runtime_dependencies"], list)
        assert isinstance(record["dependencies"], list)
        assert isinstance(record["ledger_storage_impact"], dict)
        assert isinstance(record["storage_impact"], dict)
        assert isinstance(record["requires_durable_restart"], bool)
        assert isinstance(record["requires_dependency_unavailable_case"], bool)
        assert isinstance(record["acceptance_requirements"], dict)
        assert isinstance(record["required_metrics"], list)
        assert isinstance(record["threshold_version"], str)
        assert isinstance(record["metric_thresholds"], dict)
        assert isinstance(record["acceptance"], dict)
        assert record["acceptance"]["validation_state"] == "pending"
        assert record["acceptance"]["accepted"] is False

    assert any(record["actual_module_evidence"] for record in records)
    assert any(
        item.get("symbols") or item.get("routes") or item["kind"] == "test"
        for record in records
        for item in record["verified_evidence"]
    )
    assert any(record["candidate_code_references"] for record in records)

    declared_counts: Counter[str] = Counter()
    verified_interface_counts: Counter[str] = Counter()
    candidate_interface_counts: Counter[str] = Counter()
    binding_interface_counts: Counter[str] = Counter()

    for record in records:
        declared = set(record["declared_interfaces"])
        assert set(record["interface_evidence"]).issubset(declared)
        assert set(record["candidate_interface_references"]).issubset(declared)
        assert set(record["interface_bindings"]).issubset(declared)
        declared_counts.update(record["declared_interfaces"])
        verified_interface_counts.update(record["interface_evidence"].keys())
        candidate_interface_counts.update(record["candidate_interface_references"].keys())
        binding_interface_counts.update(record["interface_bindings"].keys())
        for paths in record["interface_evidence"].values():
            assert all(not path.startswith("tests/") and "/tests/" not in path for path in paths)
        for paths in record["candidate_interface_references"].values():
            assert all(not path.startswith("tests/") and "/tests/" not in path for path in paths)
        for interface, items in record["interface_bindings"].items():
            identities = set()
            for item in items:
                path = item["path"]
                assert not path.startswith("tests/") and "/tests/" not in path
                assert item.get("symbols") or item.get("routes")
                identity = (
                    interface,
                    path,
                    tuple(item.get("symbols", ())),
                    tuple(item.get("routes", ())),
                )
                assert identity not in identities
                identities.add(identity)

    for interface, count in verified_interface_counts.items():
        assert count <= declared_counts[interface], (
            interface,
            count,
            declared_counts[interface],
        )
    for interface, count in candidate_interface_counts.items():
        assert count <= declared_counts[interface], (
            interface,
            count,
            declared_counts[interface],
        )
    for interface, count in binding_interface_counts.items():
        assert count <= declared_counts[interface], (
            interface,
            count,
            declared_counts[interface],
        )

    history = next(record for record in records if record["feature_id"] == 129)
    assert "dashboard/frontend/src/components/HistoryPanel.tsx" in history["actual_module_evidence"]
    assert history["missing_interfaces"] == []

    tigergraph = next(record for record in records if record["feature_id"] == 44)
    assert "src/triple_hybrid_rag/graph/tigergraph.py" in tigergraph["actual_module_evidence"]
    assert tigergraph["missing_interfaces"] == []
    assert "src/triple_hybrid_rag/cli_graph.py" in tigergraph["interface_evidence"]["CLI"]
    assert "dashboard/backend/main.py" in tigergraph["interface_evidence"]["API"]
    assert (
        "dashboard/frontend/src/components/GraphViewer.tsx"
        in tigergraph["interface_evidence"]["dashboard"]
    )

    table_aware = next(record for record in records if record["feature_id"] == 36)
    assert table_aware["missing_interfaces"] == []
    assert "src/triple_hybrid_rag/cli_ingestion.py" in table_aware["interface_evidence"]["CLI"]
    assert "dashboard/backend/main.py" in table_aware["interface_evidence"]["API"]
    assert (
        "dashboard/frontend/src/components/FileUpload.tsx"
        in table_aware["interface_evidence"]["dashboard"]
    )

    code_aware = next(record for record in records if record["feature_id"] == 37)
    assert code_aware["missing_interfaces"] == []
    assert "dashboard/backend/main.py" in code_aware["interface_evidence"]["API"]
    assert "src/triple_hybrid_rag/cli.py" in code_aware["interface_evidence"]["CLI"]

    feeds = next(record for record in records if record["feature_id"] == 39)
    assert feeds["missing_interfaces"] == []
    assert "dashboard/backend/main.py" in feeds["interface_evidence"]["API"]
    assert (
        "dashboard/frontend/src/components/FileUpload.tsx"
        in feeds["interface_evidence"]["dashboard"]
    )

    analytics = next(record for record in records if record["feature_id"] == 86)
    assert analytics["missing_interfaces"] == []
    assert "dashboard/backend/main.py" in analytics["interface_evidence"]["API"]
    assert (
        "dashboard/frontend/src/components/AnalyticsPanel.tsx"
        in analytics["interface_evidence"]["dashboard"]
    )

    eval_framework = next(record for record in records if record["feature_id"] == 135)
    assert eval_framework["missing_interfaces"] == []
    assert "src/triple_hybrid_rag/cli_evaluation.py" in eval_framework["interface_evidence"]["CLI"]

    vcr = next(record for record in records if record["feature_id"] == 137)
    assert "src/triple_hybrid_rag/testing/cassettes.py" in vcr["actual_module_evidence"]
    assert "src/triple_hybrid_rag/cli.py" in vcr["interface_evidence"]["CLI"]
    assert "src/triple_hybrid_rag/cli_quality.py" in vcr["interface_evidence"]["CLI"]
    assert vcr["missing_interfaces"] == []

    parity = next(record for record in records if record["feature_id"] == 138)
    assert "src/triple_hybrid_rag/testing/parity.py" in parity["actual_module_evidence"]
    assert "src/triple_hybrid_rag/cli.py" in parity["interface_evidence"]["CLI"]
    assert "src/triple_hybrid_rag/cli_quality.py" in parity["interface_evidence"]["CLI"]
    assert parity["missing_interfaces"] == []

    config_overrides = next(record for record in records if record["feature_id"] == 156)
    assert config_overrides["missing_interfaces"] == []
    assert "dashboard/backend/main.py" in config_overrides["interface_evidence"]["API"]
    assert (
        "dashboard/frontend/src/components/ConfigPanel.tsx"
        in config_overrides["interface_evidence"]["dashboard"]
    )

    graph_cli_features = {
        41: "graph-provider-status",
        42: "graph-provider-status",
        43: "graph-provider-status",
        44: "graph-provider-status",
        46: "graph-evidence-localize",
        47: "graph-provider-status",
        48: "graph-provider-status",
        49: "graph-extract",
        50: "graph-ontology-suggest",
        51: "graph-fact-promote",
        52: "graph-vote-tally",
        53: "graph-cascade-reevaluate",
        57: "graph-contradictions",
        58: "graph-claim-dispute",
        59: "graph-investigation-enqueue",
        60: "graph-importance-score",
        61: "graph-credibility-score",
        55: "graph-temporal-decay",
        56: "graph-event-append",
    }
    for feature_id, command in graph_cli_features.items():
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert "CLI" not in record["missing_interfaces"]
        assert "src/triple_hybrid_rag/cli_graph.py" in record["interface_evidence"]["CLI"]
        assert any(
            item["path"] == "src/triple_hybrid_rag/cli_graph.py"
            and command in item.get("symbols", ())
            for item in record["interface_bindings"]["CLI"]
        )

    feed_api_features = {114, 115, 116, 117}
    for feature_id in feed_api_features:
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert "API" not in record["missing_interfaces"]
        assert "dashboard/backend/main.py" in record["interface_evidence"]["API"]
        assert any(
            item["path"] == "dashboard/backend/main.py"
            and "POST /v1/ingestion/feeds" in item.get("routes", ())
            for item in record["interface_bindings"]["API"]
        )

    agent_api_routes = {
        70: "GET /v1/agents/budget/sessions/{session_id}",
        72: "POST /v1/agents/human-reviews/{review_id}/decision",
        75: "POST /v1/agents/dual-platform/runs",
    }
    for feature_id, route in agent_api_routes.items():
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert "API" not in record["missing_interfaces"]
        assert any(route in item.get("routes", ()) for item in record["interface_bindings"]["API"])

    web_search_api_features = {108, 109, 110, 111}
    for feature_id in web_search_api_features:
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert "API" not in record["missing_interfaces"]
        assert "src/triple_hybrid_rag/api/web.py" in record["interface_evidence"]["API"]
        assert any(
            item["path"] == "src/triple_hybrid_rag/api/web.py"
            and "POST /v1/web/search" in item.get("routes", ())
            and "POST /v1/web/runs/{run_id}/resume" in item.get("routes", ())
            for item in record["interface_bindings"]["API"]
        )

    tool_validator = next(record for record in records if record["feature_id"] == 139)
    assert tool_validator["missing_interfaces"] == []
    assert "src/triple_hybrid_rag/governance/lint.py" in tool_validator["interface_evidence"]["CLI"]

    capability_registry_record = next(record for record in records if record["feature_id"] == 154)
    assert capability_registry_record["missing_interfaces"] == []
    assert (
        "src/triple_hybrid_rag/governance/lint.py"
        in capability_registry_record["interface_evidence"]["CLI"]
    )

    secret_redaction = next(record for record in records if record["feature_id"] == 143)
    assert "API" not in secret_redaction["missing_interfaces"]
    assert any(
        item["path"] == "src/triple_hybrid_rag/api/redaction.py"
        and "POST /v1/security/redaction/preview" in item.get("routes", ())
        for item in secret_redaction["interface_bindings"]["API"]
    )

    provider_endpoint_security = next(record for record in records if record["feature_id"] == 142)
    assert provider_endpoint_security["capability_id"] == "provider_endpoint_security"
    assert provider_endpoint_security["missing_interfaces"] == []
    assert (
        "dashboard/frontend/src/components/ProvidersPage.tsx"
        in provider_endpoint_security["interface_evidence"]["dashboard"]
    )
    assert any(
        item["path"] == "dashboard/frontend/src/components/ProvidersPage.tsx"
        and "EndpointSafe" in item.get("symbols", ())
        for item in provider_endpoint_security["interface_bindings"]["dashboard"]
    )

    workflow_jobs = next(record for record in records if record["feature_id"] == 151)
    assert workflow_jobs["ledger_capability_id"] == "workflow_jobs"
    assert workflow_jobs["capability_id"] == "workflow_jobs"
    assert workflow_jobs["flag"] is None
    assert workflow_jobs["missing_interfaces"] == []
    assert "src/triple_hybrid_rag/workflows.py" in workflow_jobs["interface_evidence"]["library"]
    assert "src/triple_hybrid_rag/api/workforce.py" in workflow_jobs["interface_evidence"]["API"]
    assert "src/triple_hybrid_rag/api/adversarial.py" in workflow_jobs["interface_evidence"]["API"]
    assert (
        "dashboard/frontend/src/components/WorkforcePanel.tsx"
        in workflow_jobs["interface_evidence"]["dashboard"]
    )
    assert any(
        item["path"] == "src/triple_hybrid_rag/workflows.py"
        and "AsyncDBWorkflowJobStore" in item.get("symbols", ())
        for item in workflow_jobs["interface_bindings"]["library"]
    )

    workflow_capability = CAPABILITY_REGISTRY["workflow_jobs"]
    assert workflow_capability.config_flag is None
    assert workflow_capability.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_GATED
    assert "workflow_job_store" in workflow_capability.dependencies
    assert "memory_store" not in workflow_capability.dependencies

    temporal_memory_capability = CAPABILITY_REGISTRY["temporal_memory"]
    assert temporal_memory_capability.config_flag == "rag_temporal_memory_enabled"
    assert "memory_store" in temporal_memory_capability.dependencies

    for feature_id, capability_id in {
        100: "postgres_backed_memory",
        101: "graphiti_memory",
        102: "mem0_memory",
        164: "continuous_loop_design",
        165: "file_based_ipc_for_workers",
    }.items():
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert record["capability_id"] == capability_id
        assert record["ledger_capability_id"] == capability_id
        assert record["missing_interfaces"] == []

    operation_cli_features = {
        140: "e2e-status",
        141: "tenant-context",
        143: "redact",
        144: "observability-status",
        145: "observability-status",
        146: "trace-export",
        148: "rate-limit-check",
        149: "request-id",
        155: "config-migrate",
        157: "toml-check",
        158: "openapi-export",
    }
    for feature_id, command in operation_cli_features.items():
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert "CLI" not in record["missing_interfaces"]
        assert "src/triple_hybrid_rag/cli_operations.py" in record["interface_evidence"]["CLI"]
        assert any(
            item["path"] == "src/triple_hybrid_rag/cli_operations.py"
            and f"operations {command}" in item.get("routes", ())
            for item in record["interface_bindings"]["CLI"]
        )

    request_id = next(record for record in records if record["feature_id"] == 149)
    assert "library" not in request_id["missing_interfaces"]
    assert "src/triple_hybrid_rag/observability.py" in request_id["interface_evidence"]["library"]

    openapi_docs = next(record for record in records if record["feature_id"] == 158)
    assert openapi_docs["missing_interfaces"] == []
    assert "dashboard/backend/main.py" in openapi_docs["interface_evidence"]["library"]

    for feature_id, route in {
        73: "POST /v1/agents/loop",
        112: "POST /v1/web/fetch",
        113: "POST /v1/web/fetch",
    }.items():
        record = next(record for record in records if record["feature_id"] == feature_id)
        assert "API" not in record["missing_interfaces"]
        assert any(route in item.get("routes", ()) for item in record["interface_bindings"]["API"])

    changedetection = next(record for record in records if record["feature_id"] == 118)
    assert changedetection["capability_id"] == "institutional_monitoring_changedetection_io"
    assert changedetection["missing_interfaces"] == []
    assert {
        "src/triple_hybrid_rag/api/web_monitoring.py",
        "dashboard/backend/main.py",
    }.issubset(set(changedetection["interface_evidence"]["API"]))
    assert any(
        item["path"] == "src/triple_hybrid_rag/api/web_monitoring.py"
        and "POST /v1/web/monitoring/changedetection" in item.get("routes", ())
        and "configured_changedetection_profiles" in item.get("symbols", ())
        for item in changedetection["interface_bindings"]["API"]
    )

    langfuse = next(record for record in records if record["feature_id"] == 145)
    assert langfuse["capability_id"] == "langfuse_observability"
    assert langfuse["missing_interfaces"] == []
    assert {
        "src/triple_hybrid_rag/api/observability.py",
        "dashboard/backend/main.py",
    }.issubset(set(langfuse["interface_evidence"]["API"]))
    assert (
        "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        in langfuse["interface_evidence"]["dashboard"]
    )
    assert any(
        item["path"] == "src/triple_hybrid_rag/api/observability.py"
        and "GET /v1/observability/langfuse/status" in item.get("routes", ())
        and "POST /v1/observability/langfuse/export-preview" in item.get("routes", ())
        for item in langfuse["interface_bindings"]["API"]
    )
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "/v1/observability/langfuse/status" in item.get("symbols", ())
        and "api_langfuse" in item.get("symbols", ())
        for item in langfuse["interface_bindings"]["dashboard"]
    )
    assert langfuse["validation_state"] == "pending"

    temporal_workflows = next(record for record in records if record["feature_id"] == 152)
    assert temporal_workflows["capability_id"] == "temporal_workflows"
    assert temporal_workflows["missing_interfaces"] == []
    assert {
        "src/triple_hybrid_rag/cli_workflows.py",
        "src/triple_hybrid_rag/cli.py",
    }.issubset(set(temporal_workflows["interface_evidence"]["CLI"]))
    assert any(
        item["path"] == "src/triple_hybrid_rag/cli_workflows.py"
        and "workflows status" in item.get("routes", ())
        and "workflows submit" in item.get("routes", ())
        and "workflow_backend_status" in item.get("symbols", ())
        for item in temporal_workflows["interface_bindings"]["CLI"]
    )

    http_inference = next(record for record in records if record["feature_id"] == 92)
    assert http_inference["capability_id"] == "http_inference_client"
    assert http_inference["missing_interfaces"] == []
    assert {
        "dashboard/frontend/src/components/ProvidersPage.tsx",
        "dashboard/frontend/src/hooks/useApi.ts",
    }.issubset(set(http_inference["interface_evidence"]["dashboard"]))
    assert any(
        item["path"] == "dashboard/frontend/src/components/ProvidersPage.tsx"
        and "local_vrag" in item.get("symbols", ())
        and "Check Readiness" in item.get("symbols", ())
        for item in http_inference["interface_bindings"]["dashboard"]
    )

    governance_api = next(record for record in records if record["feature_id"] == 125)
    assert governance_api["capability_id"] == "governance_cli_v1"
    assert governance_api["missing_interfaces"] == []
    assert {
        "src/triple_hybrid_rag/api/governance.py",
        "dashboard/backend/main.py",
    }.issubset(set(governance_api["interface_evidence"]["API"]))
    assert {
        "dashboard/frontend/src/App.tsx",
        "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
        "dashboard/frontend/src/hooks/useApi.ts",
    }.issubset(set(governance_api["interface_evidence"]["dashboard"]))
    assert any(
        item["path"] == "src/triple_hybrid_rag/api/governance.py"
        and "GET /v1/governance/commands" in item.get("routes", ())
        and "POST /v1/governance/reports" in item.get("routes", ())
        for item in governance_api["interface_bindings"]["API"]
    )
    assert any(
        item["path"] == "dashboard/frontend/src/hooks/useApi.ts"
        and "GET /v1/governance/commands" in item.get("routes", ())
        and "POST /v1/governance/reports" in item.get("routes", ())
        for item in governance_api["interface_bindings"]["dashboard"]
    )
    assert governance_api["validation_state"] == "pending"

    llm_cost_routing = next(record for record in records if record["feature_id"] == 98)
    assert llm_cost_routing["capability_id"] == "2_tier_llm_cost_routing"
    assert llm_cost_routing["missing_interfaces"] == []
    assert {
        "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
        "dashboard/frontend/src/hooks/useApi.ts",
    }.issubset(set(llm_cost_routing["interface_evidence"]["dashboard"]))
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "rag_llm_cost_routing_enabled" in item.get("symbols", ())
        and "rag_llm_cost_route_overrides" in item.get("symbols", ())
        for item in llm_cost_routing["interface_bindings"]["dashboard"]
    )
    assert llm_cost_routing["validation_state"] == "pending"

    grammar_guardrails = next(record for record in records if record["feature_id"] == 97)
    assert grammar_guardrails["capability_id"] == "grammar_constrained_llm_output"
    assert grammar_guardrails["missing_interfaces"] == []
    assert any(
        item["path"] == "src/triple_hybrid_rag/core/structured_output.py"
        and "validate_json_schema_output" in item.get("symbols", ())
        for item in grammar_guardrails["interface_bindings"]["library"]
    )
    assert any(
        item["path"] == "src/triple_hybrid_rag/api/structured_output.py"
        and "POST /v1/providers/structured-output" in item.get("routes", ())
        for item in grammar_guardrails["interface_bindings"]["API"]
    )
    assert any(
        item["path"] == "dashboard/frontend/src/components/ProvidersPage.tsx"
        and "generateStructuredOutput" in item.get("symbols", ())
        for item in grammar_guardrails["interface_bindings"]["dashboard"]
    )
    assert grammar_guardrails["validation_state"] == "pending"

    dual_platform = next(record for record in records if record["feature_id"] == 75)
    assert dual_platform["capability_id"] == "dual_platform_parallel_execution"
    assert dual_platform["missing_interfaces"] == []
    assert "dashboard" in dual_platform["interface_bindings"]
    assert any(
        item["path"] == "dashboard/frontend/src/components/BidirectionalChat.tsx"
        and "POST /v1/agents/dual-platform/runs" in item.get("routes", ())
        for item in dual_platform["interface_bindings"]["dashboard"]
    )

    mcp_adapter = next(record for record in records if record["feature_id"] == 124)
    assert mcp_adapter["capability_id"] == "mcp_read_only_adapter"
    assert mcp_adapter["missing_interfaces"] == []
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "GET /v1/mcp/status" in item.get("routes", ())
        for item in mcp_adapter["interface_bindings"]["dashboard"]
    )

    tls_status = next(record for record in records if record["feature_id"] == 127)
    assert tls_status["capability_id"] == "https_with_tls"
    assert tls_status["missing_interfaces"] == []
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "GET /v1/security/tls/status" in item.get("routes", ())
        for item in tls_status["interface_bindings"]["dashboard"]
    )

    otel = next(record for record in records if record["feature_id"] == 144)
    assert otel["capability_id"] == "observability_otel"
    assert otel["missing_interfaces"] == []
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "rag_retrieval_observability_export_enabled" in item.get("symbols", ())
        for item in otel["interface_bindings"]["dashboard"]
    )

    rate_limiting = next(record for record in records if record["feature_id"] == 148)
    assert rate_limiting["capability_id"] == "rate_limiting"
    assert rate_limiting["missing_interfaces"] == []
    assert "CLI" in rate_limiting["interface_bindings"]
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "GET /v1/admin/rate-limit/status" in item.get("routes", ())
        for item in rate_limiting["interface_bindings"]["dashboard"]
    )

    vault_governance = next(record for record in records if record["feature_id"] == 150)
    assert vault_governance["capability_id"] == "vault_governance_agent_schema_md"
    assert vault_governance["missing_interfaces"] == []
    assert any(
        item["path"] == "src/triple_hybrid_rag/cli_vault.py"
        and "vault-governance" in item.get("routes", ())
        for item in vault_governance["interface_bindings"]["CLI"]
    )
    assert any(
        item["path"] == "src/triple_hybrid_rag/api/vault_governance.py"
        and "POST /v1/vault-governance/reports" in item.get("routes", ())
        for item in vault_governance["interface_bindings"]["API"]
    )
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "POST /v1/vault-governance/reports" in item.get("routes", ())
        for item in vault_governance["interface_bindings"]["dashboard"]
    )

    docker_runtime = next(record for record in records if record["feature_id"] == 153)
    assert docker_runtime["capability_id"] == "docker_runtime_management"
    assert docker_runtime["missing_interfaces"] == []
    assert any(
        item["path"] == "src/triple_hybrid_rag/cli.py"
        and "workers status" in item.get("routes", ())
        for item in docker_runtime["interface_bindings"]["CLI"]
    )
    assert any(
        item["path"] == "dashboard/backend/docker_runtime_api.py"
        and "GET /v1/admin/docker/status" in item.get("routes", ())
        for item in docker_runtime["interface_bindings"]["API"]
    )
    assert any(
        item["path"] == "dashboard/frontend/src/components/OperationsGovernancePage.tsx"
        and "POST /v1/admin/docker/drain" in item.get("routes", ())
        for item in docker_runtime["interface_bindings"]["dashboard"]
    )

    dashboard_feedback = next(record for record in records if record["feature_id"] == 147)
    assert dashboard_feedback["capability_id"] == "dashboard_feedback"
    assert dashboard_feedback["missing_interfaces"] == []
    assert {"library", "CLI"}.issubset(set(dashboard_feedback["interface_bindings"]))
    assert {"API", "dashboard"}.issubset(set(dashboard_feedback["interface_evidence"]))
    assert any(
        item["path"] == "src/triple_hybrid_rag/feedback.py"
        and "DashboardFeedbackRepository" in item.get("symbols", ())
        for item in dashboard_feedback["interface_bindings"]["library"]
    )
    assert any(
        item["path"] == "src/triple_hybrid_rag/cli.py"
        and "feedback submit" in item.get("routes", ())
        for item in dashboard_feedback["interface_bindings"]["CLI"]
    )


def _write_feature_acceptance_artifact(
    root: Path,
    *,
    interface: str,
    case_name: str,
    binding: EvalGateBinding,
    capability_id: str,
) -> dict[str, object]:
    command = (
        "uv run --no-sync pytest tests/test_capability_registry.py"
        f"::test_feature_acceptance_{interface}_{case_name}"
    )
    testcase = f"tests/test_capability_registry.py::test_feature_acceptance_{interface}_{case_name}"
    relative_path = f"feature-acceptance/{capability_id}/{interface}/{case_name}.json"
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "feature-acceptance/v1",
        "testcase": testcase,
        "command": command,
        "result": "pass",
        "execution_returncode": 0,
        "checks": ["assertion-observed"],
        "context": {
            **binding.to_dict(),
            "capability_id": capability_id,
            "command": command,
            "interface": interface,
            "case": case_name,
        },
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return {
        "case": case_name,
        "command": command,
        "result": "pass",
        "testcase": testcase,
        "capability_id": capability_id,
        "eval_gate_binding": binding.to_dict(),
        "artifact_path": relative_path,
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _feature_acceptance_gate_payload(
    root: Path,
    *,
    record: dict[str, object],
    binding: EvalGateBinding,
    cases: tuple[str, ...] = ("valid_input", "invalid_input", "tenant_a_b"),
) -> dict[str, object]:
    capability_id = str(record["capability_id"])
    declared_interfaces = record["declared_interfaces"]
    assert isinstance(declared_interfaces, list)
    assert all(isinstance(interface, str) for interface in declared_interfaces)
    coverage = {
        interface: [
            _write_feature_acceptance_artifact(
                root,
                interface=interface,
                case_name=case_name,
                binding=binding,
                capability_id=capability_id,
            )
            for case_name in cases
        ]
        for interface in declared_interfaces
    }
    acceptance_requirements = record.get("acceptance_requirements")
    metric_requirements: dict[str, Any] = {}
    if isinstance(acceptance_requirements, dict):
        maybe_metrics = acceptance_requirements.get("metric_requirements")
        if isinstance(maybe_metrics, dict):
            metric_requirements = {
                key: maybe_metrics[key]
                for key in ("required_metrics", "threshold_version", "metric_thresholds")
                if key in maybe_metrics
            }
    metrics: dict[str, object] = {"pass": True}
    if metric_requirements:
        for metric_name in metric_requirements.get("required_metrics", []):
            metrics[str(metric_name)] = 1.0
    metadata = {
        "capability_id": capability_id,
        "eval_gate_binding": binding.to_dict(),
        **metric_requirements,
        "feature_acceptance": {
            "capability_id": capability_id,
            "coverage": coverage,
        },
    }
    return {
        "gate_id": f"eval.{capability_id}.acceptance",
        "status": "passing",
        "required_for": [capability_id],
        "latest_run_id": "run-acceptance-1",
        "metrics": metrics,
        "metadata": metadata,
        "last_run": {
            "run_id": "run-acceptance-1",
            "status": "passing",
            "metrics": metrics,
            "metadata": metadata,
        },
    }


def test_feature_completion_records_integrate_acceptance_evidence(tmp_path: Path) -> None:
    base_record = next(
        record for record in feature_completion_records() if record["feature_id"] == 135
    )
    binding = _gate_binding(base_record["capability_id"])
    payload = _feature_acceptance_gate_payload(
        tmp_path,
        record=base_record,
        binding=binding,
        cases=(
            "valid_input",
            "invalid_input",
            "tenant_a_b",
            "dependency_unavailable",
            "durable_restart",
        ),
    )

    accepted_record = next(
        record
        for record in feature_completion_records(
            acceptance_bindings={base_record["feature_id"]: binding},
            acceptance_payloads={base_record["capability_id"]: payload},
            artifact_root=tmp_path,
        )
        if record["feature_id"] == 135
    )

    assert accepted_record["validation_state"] == "accepted"
    assert accepted_record["acceptance"]["accepted"] is True
    assert (
        accepted_record["acceptance"]["evidence"]["capability_id"] == base_record["capability_id"]
    )

    stale_binding = EvalGateBinding(
        tenant_id=binding.tenant_id,
        config_fingerprint=binding.config_fingerprint,
        model_fingerprint=binding.model_fingerprint,
        corpus_fingerprint="corpus:stale",
        schema_revision=binding.schema_revision,
        code_revision=binding.code_revision,
    )
    stale_payload = _feature_acceptance_gate_payload(
        tmp_path / "stale",
        record=base_record,
        binding=stale_binding,
        cases=(
            "valid_input",
            "invalid_input",
            "tenant_a_b",
            "dependency_unavailable",
            "durable_restart",
        ),
    )
    pending_record = next(
        record
        for record in feature_completion_records(
            acceptance_bindings={base_record["feature_id"]: binding},
            acceptance_payloads={base_record["feature_id"]: stale_payload},
            artifact_root=tmp_path,
        )
        if record["feature_id"] == 135
    )

    assert pending_record["validation_state"] == "pending"
    assert pending_record["acceptance"]["accepted"] is False
    assert "gate_binding_mismatch:corpus_fingerprint" in pending_record["acceptance"]["blockers"]


def test_feature_completion_records_keep_acceptance_pending_without_explicit_inputs() -> None:
    record = next(record for record in feature_completion_records() if record["feature_id"] == 161)

    assert record["validation_state"] == "pending"
    assert record["acceptance"] == {
        "validation_state": "pending",
        "accepted": False,
        "blockers": ["acceptance_not_supplied"],
        "evidence": {},
    }


def test_effective_acceptance_requirements_include_runtime_storage_and_dependencies() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}

    dashboard_feedback = records[147]
    assert dashboard_feedback["ledger_storage_impact"] == {"yes": False, "tables": []}
    assert dashboard_feedback["storage_impact"]["yes"] is True
    assert dashboard_feedback["storage_impact"]["tables"] == ["rag_dashboard_feedback"]
    assert dashboard_feedback["requires_durable_restart"] is True
    assert set(dashboard_feedback["runtime_dependencies"]) == {
        "feedback_repository",
        "tenant_scoped_pool",
    }
    assert {
        "feedback_repository",
        "ledger.feature.141",
        "tenant_scoped_pool",
    }.issubset(set(dashboard_feedback["dependencies"]))

    structured_output = records[97]
    assert structured_output["ledger_dependencies"] == []
    assert set(structured_output["runtime_dependencies"]) == {"jsonschema", "structured_extra"}
    assert set(structured_output["dependencies"]) == {"jsonschema", "structured_extra"}
    assert structured_output["storage_impact"]["yes"] is False
    assert structured_output["requires_durable_restart"] is False

    expected_durable_tables = {
        36: {
            "rag_child_chunks",
            "rag_chunk_occurrences",
            "rag_documents",
            "rag_parent_chunks",
            "rag_workflow_jobs",
        },
        39: {"rag_audit_events", "rag_workflow_jobs"},
        53: {"rag_audit_events"},
        56: {"rag_audit_events"},
        59: {"rag_audit_events"},
        65: {
            "thr_langgraph.checkpoints",
            "thr_langgraph.checkpoint_blobs",
            "thr_langgraph.checkpoint_writes",
        },
        67: {"rag_workflow_jobs"},
        69: {"rag_workflow_jobs"},
        71: {"rag_workflow_jobs"},
        73: {"rag_candidate_facts", "rag_workflow_jobs"},
        76: {"rag_analytics_runs"},
        77: {"rag_analytics_runs"},
        78: {"rag_analytics_runs"},
        79: {"rag_analytics_runs"},
        80: {"rag_analytics_runs"},
        81: {"rag_analytics_runs"},
        82: {"rag_analytics_runs"},
        83: {"rag_analytics_runs"},
        84: {"rag_analytics_runs"},
        85: {"rag_analytics_runs"},
        86: {"rag_analytics_runs"},
        45: {"graph_write_queue"},
        93: {"rag_llm_provider_profiles", "rag_provider_readiness_snapshots"},
        95: {"rag_audit_events", "rag_runtime_config_overrides"},
        96: {"rag_audit_events", "rag_runtime_config_overrides"},
        114: {"rag_audit_events", "rag_workflow_jobs"},
        115: {"rag_audit_events", "rag_workflow_jobs"},
        116: {"rag_audit_events", "rag_workflow_jobs"},
        117: {"rag_audit_events", "rag_workflow_jobs"},
        118: {"rag_audit_events", "rag_workflow_jobs"},
        128: {"rag_audit_events", "rag_runtime_config_overrides"},
        135: {"rag_eval_runs"},
        136: {"rag_eval_gates", "rag_eval_runs"},
        148: {"rag_rate_limit_buckets"},
        150: {"rag_audit_events"},
        151: {"rag_workflow_jobs"},
        152: {"rag_workflow_jobs"},
        156: {"rag_audit_events", "rag_runtime_config_overrides"},
        163: {"rag_workflow_jobs"},
        164: {"rag_workflow_jobs", "rag_candidate_facts"},
        168: {"rag_workflow_jobs"},
    }
    for feature_id, expected_tables in expected_durable_tables.items():
        record = records[feature_id]
        assert record["storage_impact"]["yes"] is True
        assert expected_tables.issubset(set(record["storage_impact"]["tables"]))
        assert record["requires_durable_restart"] is True

    langgraph_checkpointing = records[65]
    assert {
        "langgraph",
        "langgraph_checkpoint_postgres",
        "psycopg",
        "tenant_scoped_pool",
    }.issubset(set(langgraph_checkpointing["runtime_dependencies"]))

    orchestration_loop = records[73]
    assert {
        "jsonschema",
        "structured_extra",
        "tenant_scoped_pool",
        "workflow_job_store",
        "workflow_runner",
    }.issubset(set(orchestration_loop["runtime_dependencies"]))

    multimodal_embeddings = records[28]
    assert {"embedding_provider", "multimodal_embedder"}.issubset(
        set(multimodal_embeddings["runtime_dependencies"])
    )

    graph_write_serialization = records[45]
    assert graph_write_serialization["storage_impact"]["tables"] == ["graph_write_queue"]
    assert graph_write_serialization["requires_durable_restart"] is True

    react_agent_pattern = records[64]
    assert {"agent_orchestration_loop", "structured_tool_registry"}.issubset(
        set(react_agent_pattern["runtime_dependencies"])
    )

    temporal_workflows = records[152]
    assert {
        "temporalio",
        "temporal_address",
        "temporal_client",
        "tenant_scoped_pool",
        "workflow_job_store",
        "workflow_runner",
    }.issubset(set(temporal_workflows["runtime_dependencies"]))
    assert temporal_workflows["flag"] == "rag_workflow_provider"
    assert temporal_workflows["runtime_flags"] == []

    expected_effective_flags = {
        28: ("rag_multimodal_embedding_enabled",),
        36: ("rag_semantic_chunking_preserve_tables",),
        39: ("rag_feed_ingestion_enabled", "feed_rss_enabled", "feed_gdelt_enabled"),
        64: ("rag_agentic_rag_enabled",),
        65: ("rag_agentic_rag_checkpointing_enabled",),
        67: ("rag_adversarial_synthesis_enabled",),
        69: ("rag_adversarial_synthesis_enabled",),
        71: ("rag_agentic_rag_enabled",),
        73: ("rag_loop_enabled",),
        85: ("rag_evidence_chain_confidence_enabled",),
        86: ("rag_brier_calibration_enabled",),
        98: ("rag_llm_cost_routing_enabled",),
        99: ("rag_answer_streaming_enabled",),
        114: ("rag_feed_ingestion_enabled", "feed_gdelt_enabled"),
        115: ("rag_feed_ingestion_enabled", "feed_rss_enabled"),
        116: ("rag_feed_ingestion_enabled", "feed_bluesky_enabled"),
        117: ("rag_feed_ingestion_enabled", "feed_markets_enabled"),
        118: ("rag_institutional_monitor_enabled",),
        134: ("rag_gpu_telemetry_enabled",),
        164: ("rag_loop_enabled",),
        167: ("rag_project_oracle_enabled",),
    }
    for feature_id, expected_flags in expected_effective_flags.items():
        record = records[feature_id]
        assert record["flag"] == expected_flags[0]
        assert tuple(record["runtime_flags"]) == expected_flags
        assert record["acceptance_requirements"]["runtime_flags"] == list(expected_flags)

    assert records[85]["ledger_flag"] is None
    assert records[64]["ledger_flag"] is None
    assert records[152]["ledger_flag"] is None
    assert records[116]["ledger_flag"] is None
    assert records[117]["ledger_flag"] is None

    workforce = records[71]
    assert workforce["capability_id"] == "multi_agent_workforce"
    assert {
        "tenant_scoped_pool",
        "workflow_job_store",
        "workflow_runner",
    }.issubset(set(workforce["runtime_dependencies"]))

    evaluation_framework = records[135]
    metric_requirements = evaluation_framework["acceptance_requirements"]["metric_requirements"]
    assert metric_requirements == {
        "required_metrics": ["ndcg", "mrr", "recall"],
        "threshold_version": "retrieval_quality.v1",
        "metric_thresholds": {
            "ndcg": {"min": 1.0},
            "mrr": {"min": 1.0},
            "recall": {"min": 1.0},
        },
        "sources": [
            "src/triple_hybrid_rag/capabilities.py:_GATE_THRESHOLD_VERSION",
            "src/triple_hybrid_rag/evaluation/harness.py:_CANONICAL_GATE_THRESHOLDS",
            "src/triple_hybrid_rag/evaluation/harness.py:_REQUIRED_RETRIEVAL_METRICS",
        ],
    }


def test_evidence_chain_confidence_public_id_is_semantically_separate() -> None:
    """ID85 keeps graph evidence-chain confidence separate from extraction defense research."""

    records = {record["feature_id"]: record for record in feature_completion_records()}
    record = records[85]
    capability = CAPABILITY_REGISTRY["evidence_chain_confidence_computation"]
    research = CAPABILITY_REGISTRY["research.rag_extraction_defenses"]

    assert capability.capability_id == "evidence_chain_confidence_computation"
    assert capability is not research
    assert capability.config_flag == "rag_evidence_chain_confidence_enabled"
    assert capability.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
    assert capability.runtime_selectable is False
    assert capability.eval_gate is not None
    assert research.eval_gate is not None
    assert capability.eval_gate.gate_id != research.eval_gate.gate_id

    assert record["capability_id"] == "evidence_chain_confidence_computation"
    assert record["ledger_capability_id"] == "evidence_chain_confidence_computation"
    assert record["ledger_flag"] is None
    assert record["flag"] == "rag_evidence_chain_confidence_enabled"
    assert record["runtime_flags"] == ["rag_evidence_chain_confidence_enabled"]
    assert record["required_metrics"] == []
    assert record["acceptance_requirements"]["metric_requirements"] == {}
    assert "src/triple_hybrid_rag/graph/evidence_chain.py" in record["actual_module_evidence"]
    assert "dashboard/backend/main.py" in record["actual_module_evidence"]
    assert "candidate_fact_store" not in record["dependencies"]
    assert "promotion_policy" not in record["dependencies"]
    assert "security_eval" not in record["dependencies"]

    blocked = resolve_capability(
        "evidence_chain_confidence_computation",
        config=cast(Any, RAGConfig)(
            _env_file=None,
            rag_evidence_chain_confidence_enabled=True,
        ),
        eval_gate_status={
            "eval.research.rag_extraction_defenses.security_quality": GateStatus.PASSING
        },
    )

    assert blocked.enabled is False
    assert blocked.requested_enabled is True
    assert blocked.config_enabled is True
    assert blocked.gate_id == "eval.evidence_chain_confidence_computation.confidence_quality"
    assert blocked.gate_status == GateStatus.UNKNOWN.value
    assert blocked.reason == "lifecycle_scaffold_only"


@pytest.mark.parametrize(
    (
        "feature_id",
        "capability_id",
        "old_capability_id",
        "lifecycle",
        "runtime_selectable",
        "ledger_flag",
        "effective_flag",
        "runtime_flags",
        "expected_source",
        "forbidden_dependencies",
    ),
    [
        (
            6,
            "adaptive_fusion",
            "research.adaptive_search_depth",
            CapabilityLifecycle.PRODUCTION_READY,
            True,
            None,
            None,
            [],
            "src/triple_hybrid_rag/retrieval/adaptive_fusion.py",
            ("runtime_budget",),
        ),
        (
            7,
            "adaptive_query_routing",
            "research.retrieve_then_verify_routing",
            CapabilityLifecycle.PRODUCTION_READY,
            True,
            None,
            None,
            [],
            "src/triple_hybrid_rag/retrieval/query_router.py",
            ("citation_verifier",),
        ),
        (
            28,
            "multimodal_embeddings",
            "multimodal_retrieval",
            CapabilityLifecycle.IMPLEMENTED_GATED,
            True,
            "rag_multimodal_embedding_enabled",
            "rag_multimodal_embedding_enabled",
            ["rag_multimodal_embedding_enabled"],
            "src/triple_hybrid_rag/core/embedder.py",
            ("multimodal_retrieval", "provenance_store"),
        ),
        (
            45,
            "graph_write_serialization",
            "research.multimodal_kg",
            CapabilityLifecycle.IMPLEMENTED_GATED,
            True,
            None,
            "rag_graph_write_queue_enabled",
            ["rag_graph_write_queue_enabled"],
            "src/triple_hybrid_rag/graph/durable_queue.py",
            ("layout_artifacts", "multimodal_embeddings"),
        ),
        (
            46,
            "per_triple_provenance",
            "research.citation_url_health_checks",
            CapabilityLifecycle.SCAFFOLD_ONLY,
            False,
            None,
            None,
            [],
            "src/triple_hybrid_rag/provenance.py",
            ("ssrf_defense", "web_search_provider"),
        ),
        (
            58,
            "claim_chains",
            "research.graph_text_evidence_localization",
            CapabilityLifecycle.SCAFFOLD_ONLY,
            False,
            None,
            None,
            [],
            "src/triple_hybrid_rag/graph/claim_chains.py",
            ("citation_verifier",),
        ),
        (
            64,
            "react_agent_pattern",
            "research.planner_executor_verifier_agents",
            CapabilityLifecycle.SCAFFOLD_ONLY,
            False,
            None,
            "rag_agentic_rag_enabled",
            ["rag_agentic_rag_enabled"],
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            ("citation_verifier", "runtime_budget", "tool_policy"),
        ),
        (
            66,
            "structured_tool_registry",
            "research.abstain_clarify_policy",
            CapabilityLifecycle.SCAFFOLD_ONLY,
            False,
            None,
            None,
            [],
            "src/triple_hybrid_rag/agents/tool_registry.py",
            ("citation_verifier", "eval_artifact", "query_planner"),
        ),
        (
            152,
            "temporal_workflows",
            "research.dag_execution_plans",
            CapabilityLifecycle.SCAFFOLD_ONLY,
            False,
            None,
            "rag_workflow_provider",
            [],
            "src/triple_hybrid_rag/temporal_worker.py",
            ("query_planner", "trace_store"),
        ),
    ],
)
def test_semantic_ledger_ids_resolve_to_their_own_canonical_capabilities(
    feature_id: int,
    capability_id: str,
    old_capability_id: str,
    lifecycle: CapabilityLifecycle,
    runtime_selectable: bool,
    ledger_flag: str | None,
    effective_flag: str | None,
    runtime_flags: list[str],
    expected_source: str,
    forbidden_dependencies: tuple[str, ...],
) -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    record = records[feature_id]
    capability = CAPABILITY_REGISTRY[capability_id]
    old_capability = CAPABILITY_REGISTRY[old_capability_id]

    assert capability.capability_id == capability_id
    assert capability is not old_capability
    assert capability.lifecycle_state == lifecycle
    assert capability.runtime_selectable is runtime_selectable
    if capability.eval_gate is not None and old_capability.eval_gate is not None:
        assert capability.eval_gate.gate_id != old_capability.eval_gate.gate_id

    assert record["capability_id"] == capability_id
    assert record["ledger_capability_id"] == capability_id
    assert record["implementation_state"] == lifecycle.value
    assert record["ledger_flag"] == ledger_flag
    assert record["flag"] == effective_flag
    assert record["runtime_flags"] == runtime_flags
    assert expected_source in record["actual_module_evidence"]
    for dependency in forbidden_dependencies:
        assert dependency not in record["dependencies"]


@pytest.mark.parametrize(
    ("capability_id", "old_gate_id", "config", "tenant_overrides", "expected_reason"),
    [
        (
            "multimodal_embeddings",
            "eval.multimodal_retrieval.retrieval_quality",
            cast(Any, RAGConfig)(_env_file=None, rag_multimodal_embedding_enabled=True),
            None,
            "eval_gate_not_passing",
        ),
        (
            "graph_write_serialization",
            "eval.research.multimodal_kg.multimodal_quality",
            None,
            {"graph_write_serialization": True},
            "eval_gate_not_passing",
        ),
        (
            "per_triple_provenance",
            "eval.research.citation_url_health_checks.citation_security",
            None,
            {"per_triple_provenance": True},
            "lifecycle_scaffold_only",
        ),
        (
            "claim_chains",
            "eval.research.graph_text_evidence_localization.citation_quality",
            None,
            {"claim_chains": True},
            "lifecycle_scaffold_only",
        ),
        (
            "react_agent_pattern",
            "eval.research.planner_executor_verifier_agents.agent_security_quality",
            cast(Any, RAGConfig)(_env_file=None, rag_agentic_rag_enabled=True),
            {"react_agent_pattern": True},
            "lifecycle_scaffold_only",
        ),
        (
            "structured_tool_registry",
            "eval.research.abstain_clarify_policy.answer_quality",
            None,
            {"structured_tool_registry": True},
            "lifecycle_scaffold_only",
        ),
        (
            "temporal_workflows",
            "eval.research.dag_execution_plans.orchestration_quality",
            cast(Any, RAGConfig)(_env_file=None, rag_workflow_provider="temporal"),
            None,
            "lifecycle_scaffold_only",
        ),
    ],
)
def test_old_research_gates_do_not_enable_semantically_repaired_ledger_ids(
    capability_id: str,
    old_gate_id: str,
    config: RAGConfig | None,
    tenant_overrides: dict[str, bool] | None,
    expected_reason: str,
) -> None:
    result = resolve_capability(
        capability_id,
        config=config,
        tenant_overrides=tenant_overrides,
        eval_gate_status={old_gate_id: GateStatus.PASSING},
    )

    assert result.enabled is False
    assert result.requested_enabled is True
    assert result.gate_status == GateStatus.UNKNOWN.value
    assert result.reason == expected_reason


def test_graph_write_serialization_uses_dedicated_gate_and_pending_acceptance() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    record = records[45]
    capability = CAPABILITY_REGISTRY["graph_write_serialization"]

    assert capability.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_GATED
    assert capability.runtime_selectable is True
    assert capability.config_flag == "rag_graph_write_queue_enabled"
    assert capability.eval_gate is not None
    assert capability.eval_gate.gate_id == "eval.graph_write_serialization.serialization_quality"
    assert capability.eval_gate.gate_id != "eval.research.multimodal_kg.multimodal_quality"
    assert record["implementation_state"] == "implemented_gated"
    assert record["validation_state"] == "pending"
    assert record["flag"] == "rag_graph_write_queue_enabled"
    assert record["runtime_flags"] == ["rag_graph_write_queue_enabled"]
    assert record["threshold_version"] == "graph_write_serialization.v1"
    assert record["required_metrics"] == [
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
        "p95_latency_ms",
    ]
    assert record["metric_thresholds"]["provider_calls"] == {"max": 0.0}
    assert record["metric_thresholds"]["p95_latency_ms"] == {"max": 500.0}
    assert "database/migrations/V014__graph_write_queue.sql" in record["actual_module_evidence"]
    assert "src/triple_hybrid_rag/graph/durable_queue.py" in record["actual_module_evidence"]


def test_graph_write_serialization_does_not_pass_on_old_research_gate() -> None:
    result = resolve_capability(
        "graph_write_serialization",
        tenant_overrides={"graph_write_serialization": True},
        eval_gate_status={"eval.research.multimodal_kg.multimodal_quality": GateStatus.PASSING},
    )

    assert result.enabled is False
    assert result.requested_enabled is True
    assert result.gate_id == "eval.graph_write_serialization.serialization_quality"
    assert result.gate_status == GateStatus.UNKNOWN.value
    assert result.reason == "eval_gate_not_passing"


def test_temporal_workflows_string_selector_requests_temporal_without_borrowing_dag_gate() -> None:
    default_result = resolve_capability(
        "temporal_workflows",
        config=cast(Any, RAGConfig)(_env_file=None, rag_workflow_provider="db"),
    )
    requested_result = resolve_capability(
        "temporal_workflows",
        config=cast(Any, RAGConfig)(_env_file=None, rag_workflow_provider="temporal"),
        eval_gate_status={
            "eval.research.dag_execution_plans.orchestration_quality": GateStatus.PASSING
        },
    )

    assert default_result.config_enabled is False
    assert default_result.requested_enabled is False
    assert requested_result.config_enabled is True
    assert requested_result.requested_enabled is True
    assert requested_result.enabled is False
    assert requested_result.gate_id == "eval.temporal_workflows.workflow_quality"
    assert requested_result.gate_status == GateStatus.UNKNOWN.value
    assert requested_result.reason == "lifecycle_scaffold_only"


def test_general_markdown_vault_export_storage_contract_matches_persisted_snapshot() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    record = records[120]

    expected_tables = {
        "rag_documents",
        "rag_document_sources",
        "rag_document_collections",
        "rag_child_chunks",
        "rag_chunk_occurrences",
        "rag_entities",
        "rag_relations",
        "rag_entity_mentions",
        "rag_evidence_links",
        "rag_candidate_facts",
        "rag_claims",
        "rag_claim_chains",
        "rag_answer_citations",
        "rag_query_traces",
        "rag_eval_gates",
        "rag_code_files",
        "rag_code_modules",
        "rag_code_symbols",
        "rag_code_edges",
    }

    assert record["capability_id"] == "general_markdown_vault_export"
    assert set(record["declared_interfaces"]) == {"library", "CLI"}
    assert record["ledger_flag"] is None
    assert record["flag"] == "rag_vault_export_enabled"
    assert record["runtime_flags"] == ["rag_vault_export_enabled"]
    assert {"tenant_scoped_pool", "wiki_export_snapshot_repository"}.issubset(
        set(record["runtime_dependencies"])
    )
    assert record["ledger_storage_impact"] == {"tables": [], "yes": False}
    assert expected_tables <= set(record["storage_impact"]["tables"])
    assert "rag_parent_chunks" not in record["storage_impact"]["tables"]
    assert record["storage_impact"]["resources"] == ["filesystem:vault_export_dir"]
    assert expected_tables <= set(record["acceptance_requirements"]["storage_tables"])
    assert "rag_parent_chunks" not in record["acceptance_requirements"]["storage_tables"]
    assert record["acceptance_requirements"]["storage_resources"] == ["filesystem:vault_export_dir"]
    assert record["requires_durable_restart"] is True
    assert any(
        source.startswith("src/triple_hybrid_rag/cli_vault.py:run_vault_export")
        for source in record["storage_impact"]["sources"]
    )
    assert any(
        source.startswith(
            "src/triple_hybrid_rag/export/wiki.py:AsyncPGWikiExportSnapshotRepository"
        )
        for source in record["storage_impact"]["sources"]
    )
    assert any(
        source.startswith("src/triple_hybrid_rag/export/vault_export.py:export_vault")
        for source in record["storage_impact"]["sources"]
    )


def test_general_markdown_vault_export_acceptance_requires_flag_dependency_and_restart(
    tmp_path: Path,
) -> None:
    base_record = next(
        record for record in feature_completion_records() if record["feature_id"] == 120
    )
    binding = _gate_binding(base_record["capability_id"])
    payload = _feature_acceptance_gate_payload(
        tmp_path,
        record=base_record,
        binding=binding,
        cases=("valid_input", "invalid_input", "tenant_a_b"),
    )

    pending_record = next(
        record
        for record in feature_completion_records(
            acceptance_bindings={base_record["feature_id"]: binding},
            acceptance_payloads={base_record["capability_id"]: payload},
            artifact_root=tmp_path,
        )
        if record["feature_id"] == 120
    )

    blockers = pending_record["acceptance"]["blockers"]
    assert pending_record["validation_state"] == "pending"
    assert pending_record["acceptance"]["accepted"] is False
    assert any(blocker.endswith(":flag_off") for blocker in blockers)
    assert any(blocker.endswith(":dependency_unavailable") for blocker in blockers)
    assert any(blocker.endswith(":durable_restart") for blocker in blockers)


def test_feature_acceptance_requirement_sources_resolve_to_real_anchors() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    missing: list[tuple[str, str, str]] = []

    for capability_id, requirement in _FEATURE_ACCEPTANCE_REQUIREMENTS.items():
        for source in requirement.get("sources", ()):  # type: ignore[union-attr]
            source_text = str(source)
            path_text, separator, anchor = source_text.partition(":")
            path = repo_root / path_text
            if not path.is_file():
                missing.append((capability_id, source_text, "missing_file"))
                continue
            if separator and anchor not in path.read_text(encoding="utf-8"):
                missing.append((capability_id, source_text, "missing_anchor"))

    assert missing == []


@pytest.mark.parametrize("feature_id", [147, 165, 167])
def test_feature_completion_records_require_durable_restart_for_effective_storage(
    tmp_path: Path,
    feature_id: int,
) -> None:
    base_record = next(
        record for record in feature_completion_records() if record["feature_id"] == feature_id
    )
    binding = _gate_binding(base_record["capability_id"])
    payload = _feature_acceptance_gate_payload(
        tmp_path,
        record=base_record,
        binding=binding,
        cases=("valid_input", "invalid_input", "tenant_a_b", "dependency_unavailable"),
    )

    pending_record = next(
        record
        for record in feature_completion_records(
            acceptance_bindings={base_record["feature_id"]: binding},
            acceptance_payloads={base_record["capability_id"]: payload},
            artifact_root=tmp_path,
        )
        if record["feature_id"] == feature_id
    )

    assert pending_record["validation_state"] == "pending"
    assert pending_record["acceptance"]["accepted"] is False
    assert any(
        blocker.endswith(":durable_restart") for blocker in pending_record["acceptance"]["blockers"]
    )


def test_filesystem_acceptance_requires_restart_without_inventing_sql_tables() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    for feature_id, resource in (
        (165, "filesystem:ipc_commands_and_responses"),
        (167, "filesystem:project_oracle_json_exports"),
    ):
        record = records[feature_id]
        assert record["ledger_storage_impact"]["yes"] is False
        assert record["storage_impact"]["yes"] is True
        assert record["storage_impact"]["tables"] == []
        assert record["storage_impact"]["resources"] == [resource]
        assert record["acceptance_requirements"]["storage_resources"] == [resource]
        assert record["requires_durable_restart"] is True
    assert records[161]["runtime_flags"] == []
    assert records[165]["runtime_flags"] == []


def test_feature_completion_records_require_flag_off_for_effective_runtime_flags(
    tmp_path: Path,
) -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    for feature_id in (39, 86, 99):
        base_record = records[feature_id]
        binding = _gate_binding(base_record["capability_id"])
        payload = _feature_acceptance_gate_payload(
            tmp_path / str(feature_id),
            record=base_record,
            binding=binding,
            cases=("valid_input", "invalid_input", "tenant_a_b", "dependency_unavailable"),
        )

        pending_record = next(
            record
            for record in feature_completion_records(
                acceptance_bindings={base_record["feature_id"]: binding},
                acceptance_payloads={base_record["capability_id"]: payload},
                artifact_root=tmp_path / str(feature_id),
            )
            if record["feature_id"] == feature_id
        )

        assert pending_record["validation_state"] == "pending"
        assert pending_record["acceptance"]["accepted"] is False
        assert any(
            blocker.endswith(":flag_off") for blocker in pending_record["acceptance"]["blockers"]
        )


def test_named_external_memory_records_require_runtime_dependency_flags_and_restart() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    expectations = {
        101: {
            "runtime_dependencies": {"graphiti-core"},
            "runtime_flags": ["rag_memory_store_provider=graphiti", "graphiti_use_sdk"],
            "storage_resources": ["external:graphiti_memory_store"],
            "flag": "rag_memory_store_provider=graphiti",
        },
        102: {
            "runtime_dependencies": {"mem0ai"},
            "runtime_flags": ["rag_memory_store_provider=mem0", "mem0_use_sdk"],
            "storage_resources": ["external:mem0_memory_store"],
            "flag": "rag_memory_store_provider=mem0",
        },
        104: {
            "runtime_dependencies": {"zep-cloud"},
            "runtime_flags": ["rag_memory_store_provider=zep", "rag_zep_enabled"],
            "storage_resources": ["external:zep_cloud_memory"],
            "flag": "rag_memory_store_provider=zep",
        },
    }

    for feature_id, expected in expectations.items():
        record = records[feature_id]
        assert expected["runtime_dependencies"].issubset(set(record["runtime_dependencies"]))
        assert record["runtime_flags"] == expected["runtime_flags"]
        assert record["flag"] == expected["flag"]
        assert record["ledger_storage_impact"] == {"yes": False, "tables": []}
        assert record["storage_impact"]["tables"] == []
        assert record["storage_impact"]["resources"] == expected["storage_resources"]
        assert (
            record["acceptance_requirements"]["storage_resources"] == expected["storage_resources"]
        )
        assert record["requires_durable_restart"] is True


def test_named_external_memory_acceptance_requires_applicable_cases(tmp_path: Path) -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    for feature_id in (101, 102, 104):
        base_record = records[feature_id]
        binding = _gate_binding(base_record["capability_id"])
        payload = _feature_acceptance_gate_payload(
            tmp_path / str(feature_id),
            record=base_record,
            binding=binding,
            cases=("valid_input", "invalid_input", "tenant_a_b"),
        )

        pending_record = next(
            record
            for record in feature_completion_records(
                acceptance_bindings={base_record["feature_id"]: binding},
                acceptance_payloads={base_record["capability_id"]: payload},
                artifact_root=tmp_path / str(feature_id),
            )
            if record["feature_id"] == feature_id
        )

        blockers = pending_record["acceptance"]["blockers"]
        assert pending_record["validation_state"] == "pending"
        assert pending_record["acceptance"]["accepted"] is False
        assert any(blocker.endswith(":flag_off") for blocker in blockers)
        assert any(blocker.endswith(":dependency_unavailable") for blocker in blockers)
        assert any(blocker.endswith(":durable_restart") for blocker in blockers)


def test_feature_completion_records_exempt_only_157_160_catalog_dependency_cases() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}

    for feature_id in (157, 160):
        record = records[feature_id]
        assert record["dependencies"] == ["ledger.feature.154"]
        assert record["ledger_dependencies"] == ["ledger.feature.154"]
        assert record["runtime_dependencies"] == []
        assert record["acceptance_requirements"]["dependencies"] == []
        assert record["requires_dependency_unavailable_case"] is False

    for feature_id, record in records.items():
        if feature_id in {157, 160} or not record["dependencies"]:
            continue
        assert record["requires_dependency_unavailable_case"] is True, feature_id


def test_feature_completion_records_do_not_add_dependency_blocker_for_157_160(
    tmp_path: Path,
) -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}

    for feature_id in (157, 160):
        base_record = records[feature_id]
        binding = _gate_binding(base_record["capability_id"])
        payload = _feature_acceptance_gate_payload(
            tmp_path / str(feature_id),
            record=base_record,
            binding=binding,
            cases=("valid_input", "invalid_input", "tenant_a_b"),
        )

        checked_record = next(
            record
            for record in feature_completion_records(
                acceptance_bindings={base_record["feature_id"]: binding},
                acceptance_payloads={base_record["capability_id"]: payload},
                artifact_root=tmp_path / str(feature_id),
            )
            if record["feature_id"] == feature_id
        )

        assert not any(
            blocker.endswith(":dependency_unavailable")
            for blocker in checked_record["acceptance"]["blockers"]
        )
        assert checked_record["acceptance"]["accepted"] is True


@pytest.mark.parametrize("feature_id", [97, 99])
def test_feature_completion_records_require_dependency_case_for_runtime_dependencies(
    tmp_path: Path,
    feature_id: int,
) -> None:
    base_record = next(
        record for record in feature_completion_records() if record["feature_id"] == feature_id
    )
    binding = _gate_binding(base_record["capability_id"])
    payload = _feature_acceptance_gate_payload(tmp_path, record=base_record, binding=binding)

    pending_record = next(
        record
        for record in feature_completion_records(
            acceptance_bindings={base_record["feature_id"]: binding},
            acceptance_payloads={base_record["capability_id"]: payload},
            artifact_root=tmp_path,
        )
        if record["feature_id"] == feature_id
    )

    assert pending_record["validation_state"] == "pending"
    assert pending_record["acceptance"]["accepted"] is False
    assert any(
        blocker.endswith(":dependency_unavailable")
        for blocker in pending_record["acceptance"]["blockers"]
    )


def test_feature_completion_records_require_dependency_case_for_orchestration_loop_runtime_deps(
    tmp_path: Path,
) -> None:
    base_record = next(
        record for record in feature_completion_records() if record["feature_id"] == 73
    )
    binding = _gate_binding(base_record["capability_id"])
    payload = _feature_acceptance_gate_payload(
        tmp_path,
        record=base_record,
        binding=binding,
        cases=("valid_input", "invalid_input", "tenant_a_b", "durable_restart"),
    )

    pending_record = next(
        record
        for record in feature_completion_records(
            acceptance_bindings={base_record["feature_id"]: binding},
            acceptance_payloads={base_record["capability_id"]: payload},
            artifact_root=tmp_path,
        )
        if record["feature_id"] == 73
    )

    assert pending_record["validation_state"] == "pending"
    assert pending_record["acceptance"]["accepted"] is False
    assert any(
        blocker.endswith(":dependency_unavailable")
        for blocker in pending_record["acceptance"]["blockers"]
    )


def test_feature_completion_records_require_durable_restart_for_agent_state_tables(
    tmp_path: Path,
) -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    for feature_id in (65, 73):
        base_record = records[feature_id]
        binding = _gate_binding(base_record["capability_id"])
        payload = _feature_acceptance_gate_payload(
            tmp_path / str(feature_id),
            record=base_record,
            binding=binding,
            cases=("valid_input", "invalid_input", "tenant_a_b", "dependency_unavailable"),
        )

        pending_record = next(
            record
            for record in feature_completion_records(
                acceptance_bindings={base_record["feature_id"]: binding},
                acceptance_payloads={base_record["capability_id"]: payload},
                artifact_root=tmp_path / str(feature_id),
            )
            if record["feature_id"] == feature_id
        )

        assert pending_record["validation_state"] == "pending"
        assert pending_record["acceptance"]["accepted"] is False
        assert any(
            blocker.endswith(":durable_restart")
            for blocker in pending_record["acceptance"]["blockers"]
        )


def test_governance_scope_records_use_explicit_verified_evidence() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}

    expected_paths = {
        125: "src/triple_hybrid_rag/governance/framework.py",
        135: "src/triple_hybrid_rag/evaluation/harness.py",
        136: "src/triple_hybrid_rag/governance/eval_gates.py",
        137: "tests/cassettes/cassette_policy.py",
        138: "tests/parity/framework.py",
        139: "src/triple_hybrid_rag/tool_validator.py",
        154: "src/triple_hybrid_rag/capabilities.py",
        155: "tests/test_config_migration.py",
        156: "src/triple_hybrid_rag/governance/config_governance.py",
        157: "tests/test_toml_config.py",
        158: "scripts/export_openapi.py",
        159: "src/triple_hybrid_rag/cli.py",
        160: "skills/triple-hybrid-rag/SKILL.md",
    }

    for feature_id, expected_path in expected_paths.items():
        record = records[feature_id]
        assert expected_path in record["actual_module_evidence"]
        assert any(
            item["path"] == expected_path and item["status"] == "verified_reference"
            for item in record["verified_evidence"]
        )
        assert record["validation_state"] == "pending"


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
        eval_gate_status=_passing_gate("bm25", "eval.bm25.retrieval_quality"),
        eval_gate_binding=_gate_binding("bm25"),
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
        "research.graph_text_evidence_localization",
        tenant_overrides={"research.graph_text_evidence_localization": True},
    )

    assert blocked.enabled is False
    assert blocked.requested_enabled is True
    assert blocked.tenant_override is True
    assert blocked.reason == "lifecycle_scaffold_only"


def test_eval_gate_evidence_above_latency_budget_does_not_enable_capability() -> None:
    """Capability gates must enforce the registry latency budget, not only quality."""

    gate = _passing_gate("bm25", "eval.bm25.retrieval_quality")
    gate["eval.bm25.retrieval_quality"]["metrics"]["p95_latency_ms"] = 10_000.0

    result = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status=gate,
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_latency_budget_exceeded"


def test_eval_gate_evidence_above_provider_call_budget_does_not_enable_capability() -> None:
    """Capability gates must enforce the registry provider-call budget."""

    gate = _passing_gate("bm25", "eval.bm25.retrieval_quality")
    gate["eval.bm25.retrieval_quality"]["metrics"]["provider_calls"] = 1

    result = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status=gate,
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_provider_call_budget_exceeded"


def test_eval_gate_evidence_missing_budget_metrics_does_not_enable_capability() -> None:
    """Promotion evidence without runtime budget metrics is incomplete."""

    gate = _passing_gate("bm25", "eval.bm25.retrieval_quality")
    gate["eval.bm25.retrieval_quality"]["metrics"].pop("p95_latency_ms")

    result = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status=gate,
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_latency_budget_missing"


def test_publish_eval_gate_preserves_budget_metrics_for_runtime_gate_resolution() -> None:
    """Public gate publishing must not discard runtime budget evidence."""

    record = publish_eval_gate(
        "bm25",
        {
            "ndcg@5": 1.0,
            "mrr": 1.0,
            "recall@10": 1.0,
            "p95_latency_ms": 1.0,
            "provider_calls": 0,
            "pass": True,
            "evaluation_mode": "candidate_runtime",
            "validation_tier": "candidate_runtime_real_provider",
            "real_provider_validation": True,
            "promotion_eligible": True,
            "controlled_degradation_detected": True,
            "feature_exercised": True,
        },
        tenant_id="default",
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert record.metrics["p95_latency_ms"] == 1.0
    assert record.metrics["provider_calls"] == 0

    result = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status={record.gate_id: record.to_dict()},
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert result.enabled is True


def test_publish_eval_gate_rejects_pass_outside_capability_latency_budget() -> None:
    """Public gate publishing must apply the capability latency budget."""

    with pytest.raises(ValueError, match="latency budget"):
        publish_eval_gate(
            "bm25",
            {
                "ndcg@5": 1.0,
                "mrr": 1.0,
                "recall@10": 1.0,
                "p95_latency_ms": 10_000.0,
                "provider_calls": 0,
                "pass": True,
                "evaluation_mode": "candidate_runtime",
                "validation_tier": "candidate_runtime_real_provider",
                "real_provider_validation": True,
                "promotion_eligible": True,
                "controlled_degradation_detected": True,
                "feature_exercised": True,
            },
            tenant_id="default",
            eval_gate_binding=_gate_binding("bm25"),
        )


def test_ledger_placeholder_budget_blocks_runtime_gate_promotion_reason() -> None:
    capability = CAPABILITY_REGISTRY["multimodal_embeddings"]
    assert capability.requires_eval_gate is True
    assert capability.latency_cost_budget.configured is False

    gate = _passing_gate("multimodal_embeddings", "eval.multimodal_embeddings.embedding_quality")
    gate["eval.multimodal_embeddings.embedding_quality"]["metrics"]["provider_calls"] = 1

    result = resolve_capability(
        "multimodal_embeddings",
        config=RAGConfig(rag_multimodal_embedding_enabled=True),
        tenant_overrides={"multimodal_embeddings": True},
        eval_gate_status=gate,
        eval_gate_binding=_gate_binding("multimodal_embeddings"),
    )

    assert result.enabled is False
    assert result.reason == "runtime_budget_unconfigured"


def test_explicit_nonledger_budget_still_blocks_provider_call_overrun() -> None:
    gate = _passing_gate("bm25", "eval.bm25.retrieval_quality")
    gate["eval.bm25.retrieval_quality"]["metrics"]["provider_calls"] = 1

    result = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        tenant_overrides={"bm25": True},
        eval_gate_status=gate,
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert result.enabled is False
    assert result.reason == "eval_gate_provider_call_budget_exceeded"


@pytest.mark.parametrize("metric", ["p95_latency_ms", "provider_calls"])
def test_eval_budget_metric_overflow_is_rejected_without_crashing(metric: str) -> None:
    gate = _passing_gate("bm25", "eval.bm25.retrieval_quality")
    gate["eval.bm25.retrieval_quality"]["metrics"][metric] = 10**1000
    result = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        eval_gate_status=gate,
        eval_gate_binding=_gate_binding("bm25"),
    )
    assert result.enabled is False
    assert result.reason in {
        "eval_gate_latency_budget_missing",
        "eval_gate_provider_call_budget_missing",
    }


@pytest.mark.parametrize("metric", ["p95_latency_ms", "provider_calls"])
def test_eval_budget_metric_overflow_cannot_be_published(metric: str) -> None:
    metrics = {
        "ndcg@5": 1.0,
        "mrr": 1.0,
        "recall@10": 1.0,
        "p95_latency_ms": 1,
        "provider_calls": 0,
        "pass": True,
    }
    metrics[metric] = 10**1000
    with pytest.raises(ValueError, match="runtime budget metric"):
        publish_eval_gate("bm25", metrics)


def test_code_wiki_export_storage_contract_matches_persisted_code_snapshot() -> None:
    records = {record["feature_id"]: record for record in feature_completion_records()}
    record = records[119]

    expected_tables = {
        "rag_code_files",
        "rag_code_modules",
        "rag_code_symbols",
        "rag_code_edges",
    }

    assert record["capability_id"] == "code_wiki_export"
    assert set(record["declared_interfaces"]) == {"library", "CLI"}
    assert record["requires_durable_restart"] is True
    assert set(record["ledger_storage_impact"]["tables"]) == expected_tables
    assert "rag_wiki_exports" not in record["ledger_storage_impact"]["tables"]
    assert expected_tables <= set(record["storage_impact"]["tables"])
    assert "rag_wiki_exports" not in record["storage_impact"]["tables"]
    assert record["storage_impact"]["resources"] == ["filesystem:wiki_export_bundle"]
    assert expected_tables <= set(record["acceptance_requirements"]["storage_tables"])
    assert record["acceptance_requirements"]["storage_resources"] == [
        "filesystem:wiki_export_bundle"
    ]
    assert any(
        source.startswith("src/triple_hybrid_rag/export/wiki.py:")
        for source in record["storage_impact"]["sources"]
    )
    assert any(
        source.startswith("src/triple_hybrid_rag/cli.py:")
        for source in record["storage_impact"]["sources"]
    )
