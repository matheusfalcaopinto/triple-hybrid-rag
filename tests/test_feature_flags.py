"""Tests for Task-6 feature flag and eval-gate resolution."""

from __future__ import annotations

import pytest

from triple_hybrid_rag.capabilities import GateStatus, resolve_capability
from triple_hybrid_rag.config import (
    RAGConfig,
    get_feature_flag_report,
    validate_runtime_config_overrides,
)
from triple_hybrid_rag.contracts import PolicyDecision, ProviderKind
from triple_hybrid_rag.policy import SubjectContext, TenantPolicyService


def test_gated_feature_defaults_off_until_eval_gate_passes() -> None:
    config = RAGConfig(rag_hyde_enabled=True)

    blocked = resolve_capability("hyde", config=config)

    assert blocked.enabled is False
    assert blocked.reason == "eval_gate_not_passing"
    assert blocked.config_enabled is True

    allowed = resolve_capability(
        "hyde",
        config=config,
        eval_gate_status={"eval.hyde.retrieval_quality": GateStatus.PASSING},
    )

    assert allowed.enabled is True
    assert allowed.reason == "enabled"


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
        eval_gate_status={"eval.hyde.retrieval_quality": "passing"},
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
        eval_gate_status={"eval.bm25.retrieval_quality": GateStatus.PASSING},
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
    passing_gates = {
        "eval.hyde.retrieval_quality": GateStatus.PASSING,
        "eval.query_expansion.retrieval_quality": GateStatus.PASSING,
        "eval.splade.retrieval_quality": GateStatus.PASSING,
    }

    for capability_id in ("hyde", "query_expansion", "splade"):
        resolution = resolve_capability(
            capability_id,
            config=config,
            eval_gate_status=passing_gates,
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
            "eval.hyde.retrieval_quality": "passing",
            "eval.query_expansion.retrieval_quality": "passing",
            "eval.splade.retrieval_quality": "passing",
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
        eval_gate_status={"eval.web_search.security_quality": GateStatus.PASSING},
        policy_decision=policy_decision,
    )

    assert policy_decision.decision == PolicyDecision.DENY
    assert policy_decision.reason == "sensitive_external_provider_blocked"
    assert resolution.enabled is False
    assert resolution.reason == "policy_denied"
    assert resolution.policy_reason == "sensitive_external_provider_blocked"
    assert resolution.tenant_override is True
