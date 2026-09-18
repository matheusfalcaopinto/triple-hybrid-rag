"""Tests for Task-6 feature flag and eval-gate resolution."""

from __future__ import annotations

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, GateStatus, resolve_capability
from triple_hybrid_rag.config import (
    RAGConfig,
    get_feature_flag_report,
    validate_runtime_config_overrides,
)
from triple_hybrid_rag.contracts import PolicyDecision, ProviderKind
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.policy import SubjectContext, TenantPolicyService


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
            "status": GateStatus.PASSING.value,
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


def test_gated_feature_defaults_off_until_eval_gate_passes() -> None:
    config = RAGConfig(rag_hyde_enabled=True)

    blocked = resolve_capability("hyde", config=config)

    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.config_enabled is True

    allowed = resolve_capability(
        "hyde",
        config=config,
        eval_gate_status=_passing_gate("hyde", "eval.hyde.retrieval_quality"),
        eval_gate_binding=_gate_binding("hyde"),
    )

    assert allowed.enabled is True
    assert allowed.reason == "enabled"


def test_passing_gate_status_without_metadata_does_not_promote() -> None:
    resolution = resolve_capability(
        "hyde",
        config=RAGConfig(rag_hyde_enabled=True),
        eval_gate_status={"eval.hyde.retrieval_quality": GateStatus.PASSING},
    )

    assert resolution.enabled is False
    assert resolution.gate_status == GateStatus.PASSING.value
    assert resolution.reason == "eval_gate_metadata_missing"


def test_advanced_beta_config_flags_default_off() -> None:
    fields = RAGConfig.model_fields

    for field_name in (
        "rag_hyde_enabled",
        "rag_query_expansion_enabled",
        "rag_multistage_rerank_enabled",
        "rag_diversity_enabled",
        "rag_multimodal_embedding_enabled",
    ):
        assert fields[field_name].default is False


def test_eval_gated_boolean_capabilities_default_off() -> None:
    fields = RAGConfig.model_fields

    enabled_by_default = {
        capability_id: capability.config_flag
        for capability_id, capability in CAPABILITY_REGISTRY.items()
        if capability.requires_eval_gate
        and capability.config_flag is not None
        and capability.config_flag in fields
        and fields[capability.config_flag].default is True
    }

    assert enabled_by_default == {}


def test_tenant_override_requires_passing_eval_gate() -> None:
    config = RAGConfig(rag_hyde_enabled=False)

    blocked = resolve_capability(
        "hyde",
        config=config,
        tenant_overrides={"hyde": True},
    )

    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.tenant_override is True

    allowed = resolve_capability(
        "hyde",
        config=config,
        tenant_overrides={"hyde": True},
        eval_gate_status=_passing_gate("hyde", "eval.hyde.retrieval_quality"),
        eval_gate_binding=_gate_binding("hyde"),
    )
    assert allowed.enabled is True


def test_bm25_config_flag_defaults_off_and_requires_eval_gate() -> None:
    default_resolution = resolve_capability("bm25", config=RAGConfig())

    assert default_resolution.enabled is False
    assert default_resolution.reason == "flag_disabled"
    assert default_resolution.config_enabled is False

    gated_resolution = resolve_capability("bm25", config=RAGConfig(rag_bm25_enabled=True))

    assert gated_resolution.enabled is False
    assert gated_resolution.reason == "eval_gate_not_passing"
    assert gated_resolution.config_enabled is True

    enabled_resolution = resolve_capability(
        "bm25",
        config=RAGConfig(rag_bm25_enabled=True),
        eval_gate_status=_passing_gate("bm25", "eval.bm25.retrieval_quality"),
        eval_gate_binding=_gate_binding("bm25"),
    )

    assert enabled_resolution.enabled is True
    assert enabled_resolution.reason == "enabled"


def test_global_rollback_disables_gated_feature_capabilities() -> None:
    config = RAGConfig(
        rag_feature_rollback_enabled=True,
        rag_hyde_enabled=True,
        rag_query_expansion_enabled=True,
        rag_splade_enabled=True,
    )
    for capability_id in ("hyde", "query_expansion", "splade"):
        resolution = resolve_capability(
            capability_id,
            config=config,
            eval_gate_status=_passing_gate(
                capability_id,
                f"eval.{capability_id}.retrieval_quality",
            ),
        )

        assert resolution.enabled is False
        assert resolution.reason == "global_rollback_active"
        assert resolution.requested_enabled is True


def test_feature_flag_report_includes_effective_states_and_rollback() -> None:
    config = RAGConfig(
        rag_feature_rollback_enabled=True,
        rag_hyde_enabled=True,
        rag_query_expansion_enabled=True,
        rag_splade_enabled=True,
    )
    report = get_feature_flag_report(
        config,
        eval_gate_status={
            **_passing_gate("hyde", "eval.hyde.retrieval_quality"),
            **_passing_gate("query_expansion", "eval.query_expansion.retrieval_quality"),
            **_passing_gate("splade", "eval.splade.retrieval_quality"),
        },
    )

    assert report["global_rollback_enabled"] is True
    assert report["feature_count"] >= 3
    assert report["flags"]["rag_hyde_enabled"]["config_env_var"] == "RAG_HYDE_ENABLED"
    assert report["capabilities"]["hyde"]["effective_enabled"] is False
    assert report["capabilities"]["hyde"]["reason"] == "global_rollback_active"
    assert report["capabilities"]["query_expansion"]["reason"] == "global_rollback_active"
    assert report["capabilities"]["splade"]["reason"] == "global_rollback_active"


def test_runtime_override_rejects_scaffold_only_feature_enablement() -> None:
    valid_updates, result = validate_runtime_config_overrides(
        RAGConfig(),
        {"RAG_CODE_INGESTION_ENABLED": True},
    )

    assert valid_updates == {}
    assert result.persisted is False
    assert result.rejected_keys == ("RAG_CODE_INGESTION_ENABLED",)
    assert "scaffold_only" in result.errors["RAG_CODE_INGESTION_ENABLED"]


def test_runtime_override_allows_scaffold_only_feature_disablement() -> None:
    valid_updates, result = validate_runtime_config_overrides(
        RAGConfig(rag_code_ingestion_enabled=True),
        {"RAG_CODE_INGESTION_ENABLED": False},
    )

    assert valid_updates == {"rag_code_ingestion_enabled": False}
    assert result.persisted is True
    assert result.rejected_keys == ()


@pytest.mark.asyncio
async def test_tenant_flag_cannot_override_policy_deny() -> None:
    """Task-5 sensitive-provider denial has final precedence over tenant flags."""

    policy_service = TenantPolicyService(
        config=RAGConfig(default_tenant_id="default"),
        tenant_configs={
            "tenant-a": {
                "policy": {"sensitive_collections": ["payroll"]},
                "feature_flags": {"web_search": True},
            }
        },
    )
    context = await policy_service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=SubjectContext(subject_id="alice", allowed_tenant_ids=("tenant-a",)),
        collection="payroll",
    )
    policy_decision = policy_service.evaluate_provider(
        context=context,
        provider_name="jina",
        provider_kind=ProviderKind.WEB_SEARCH,
    )

    resolution = resolve_capability(
        "web_search",
        config=RAGConfig(),
        tenant_overrides={"web_search": True},
        eval_gate_status=_passing_gate("web_search", "eval.web_search.security_quality"),
        eval_gate_binding=_gate_binding("web_search"),
        policy_decision=policy_decision,
    )

    assert policy_decision.decision == PolicyDecision.DENY
    assert policy_decision.reason == "sensitive_external_provider_blocked"
    assert resolution.enabled is False
    assert resolution.reason == "policy_denied"
    assert resolution.policy_reason == "sensitive_external_provider_blocked"
    assert resolution.tenant_override is True
