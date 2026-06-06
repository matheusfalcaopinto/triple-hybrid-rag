"""Capability registry and feature-flag gate resolution.

The registry is intentionally SDK-free and machine-readable. It declares the
metadata needed before advanced RAG features or providers are exposed through
runtime configuration, tenant overrides, or dashboard/API controls.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from triple_hybrid_rag.code_ingestion_contract import (
    CODE_GRAPH_NODE_TYPES,
    CODE_GRAPH_RELATION_TYPES,
    CODE_GRAPH_TABLES,
    CODE_INGESTION_DEPENDENCY_REVIEW_REQUIREMENT,
    CODE_INGESTION_LICENSE_REVIEW_REQUIREMENT,
    CODE_INGESTION_PARSE_STATUSES,
    CODE_INGESTION_SUPPORTED_LANGUAGES,
)
from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import PolicyCheck, PolicyDecision


class CapabilityKind(str, Enum):
    """Capability registry entry categories."""

    FEATURE = "feature"
    PROVIDER = "provider"


class Maturity(str, Enum):
    """Operational maturity levels for capability rollout."""

    STABLE = "stable"
    BETA = "beta"
    EXPERIMENTAL = "experimental"


class CapabilityStatus(str, Enum):
    """Implementation status values for runtime capability selection."""

    IMPLEMENTED = "implemented"
    SCAFFOLD_ONLY = "scaffold_only"


class CapabilityLifecycle(str, Enum):
    """Explicit lifecycle states for capability promotion and rollback."""

    ABSENT = "absent"
    SCAFFOLD_ONLY = "scaffold_only"
    IMPLEMENTED_DISABLED = "implemented_disabled"
    IMPLEMENTED_GATED = "implemented_gated"
    PRODUCTION_READY = "production_ready"


class RiskLevel(str, Enum):
    """Risk posture used by policy and dashboard surfaces."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class GateStatus(str, Enum):
    """Allowed evaluation-gate status values."""

    UNKNOWN = "unknown"
    FAILING = "failing"
    PASSING = "passing"


class _EvalGateRecordLike(Protocol):
    gate_id: str
    status: str
    completed_at: str


@dataclass(frozen=True)
class LatencyCostBudget:
    """Runtime budget advertised by a capability."""

    max_latency_ms: int
    cost_tier: str
    max_provider_calls: int = 0

    def to_dict(self) -> dict[str, int | str]:
        """Return JSON-compatible budget metadata."""

        return {
            "max_latency_ms": self.max_latency_ms,
            "cost_tier": self.cost_tier,
            "max_provider_calls": self.max_provider_calls,
        }


@dataclass(frozen=True)
class TenantSensitivityRule:
    """Tenant and collection sensitivity constraints for a capability."""

    rule: str
    allow_sensitive_collections: bool
    requires_policy_check: bool = True
    external_provider: str | None = None

    def to_dict(self) -> dict[str, bool | str | None]:
        """Return JSON-compatible sensitivity metadata."""

        return {
            "rule": self.rule,
            "allow_sensitive_collections": self.allow_sensitive_collections,
            "requires_policy_check": self.requires_policy_check,
            "external_provider": self.external_provider,
        }


@dataclass(frozen=True)
class EvaluationGate:
    """Evaluation gate required before a capability may run."""

    gate_id: str
    description: str
    required_status: str = GateStatus.PASSING.value

    def to_dict(self) -> dict[str, str]:
        """Return JSON-compatible eval gate metadata."""

        return {
            "gate_id": self.gate_id,
            "description": self.description,
            "required_status": self.required_status,
        }


@dataclass(frozen=True)
class CapabilityDefinition:
    """Machine-readable metadata for a feature or provider capability."""

    capability_id: str
    name: str
    kind: CapabilityKind
    maturity: Maturity
    dependencies: tuple[str, ...]
    risk: RiskLevel
    latency_cost_budget: LatencyCostBudget
    tenant_sensitivity: TenantSensitivityRule
    default_enabled: bool
    eval_gate: EvaluationGate | None
    rollback_path: str
    dashboard_exposure: bool
    config_flag: str | None = None
    metadata: Mapping[str, str] | None = None
    status: CapabilityStatus = CapabilityStatus.IMPLEMENTED
    lifecycle_state: CapabilityLifecycle = CapabilityLifecycle.IMPLEMENTED_GATED
    requires_eval_gate: bool = True
    rollback_state: CapabilityLifecycle | None = CapabilityLifecycle.IMPLEMENTED_DISABLED
    owner_contract: str = "Capability owner must maintain eval evidence and rollback instructions."
    source_references: tuple[str, ...] = ()
    runtime_selectable: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return stable JSON-compatible metadata for tests and API surfaces."""

        return {
            "capability_id": self.capability_id,
            "name": self.name,
            "kind": self.kind.value,
            "maturity": self.maturity.value,
            "dependencies": list(self.dependencies),
            "risk": self.risk.value,
            "latency_cost_budget": self.latency_cost_budget.to_dict(),
            "tenant_sensitivity": self.tenant_sensitivity.to_dict(),
            "default_enabled": self.default_enabled,
            "eval_gate": self.eval_gate.to_dict() if self.eval_gate is not None else None,
            "rollback_path": self.rollback_path,
            "dashboard_exposure": self.dashboard_exposure,
            "config_flag": self.config_flag,
            "status": self.status.value,
            "lifecycle_state": self.lifecycle_state.value,
            "requires_eval_gate": self.requires_eval_gate,
            "rollback_state": self.rollback_state.value if self.rollback_state is not None else None,
            "owner_contract": self.owner_contract,
            "source_references": list(self.source_references),
            "runtime_selectable": self.runtime_selectable,
            "metadata": dict(self.metadata or {}),
        }


@dataclass(frozen=True)
class CapabilityResolution:
    """Deterministic result of resolving registry, flags, gates, and policy."""

    capability_id: str
    enabled: bool
    reason: str
    requested_enabled: bool
    default_enabled: bool
    config_enabled: bool | None
    tenant_override: bool | None
    gate_id: str | None
    gate_status: str | None
    policy_decision: str | None
    policy_reason: str | None


ADVANCED_CAPABILITY_IDS: tuple[str, ...] = (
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
)

RESEARCH_CAPABILITY_IDS: tuple[str, ...] = (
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
)

_LIFECYCLE_ORDER: dict[CapabilityLifecycle, int] = {
    CapabilityLifecycle.ABSENT: 0,
    CapabilityLifecycle.SCAFFOLD_ONLY: 1,
    CapabilityLifecycle.IMPLEMENTED_DISABLED: 2,
    CapabilityLifecycle.IMPLEMENTED_GATED: 3,
    CapabilityLifecycle.PRODUCTION_READY: 4,
}


def _gate(capability_id: str, dimension: str) -> EvaluationGate:
    return EvaluationGate(
        gate_id=f"eval.{capability_id}.{dimension}",
        description=f"{capability_id.replace('_', ' ')} {dimension.replace('_', ' ')} gate",
    )


def _coerce_lifecycle_state(state: CapabilityLifecycle | str) -> CapabilityLifecycle:
    if isinstance(state, CapabilityLifecycle):
        return state
    return CapabilityLifecycle(str(state).strip().lower())


def transition_lifecycle_state(
    current_state: CapabilityLifecycle | str,
    target_state: CapabilityLifecycle | str,
) -> CapabilityLifecycle:
    """Validate and return a capability lifecycle transition target.

    Raises:
        ValueError: If the requested transition skips a required promotion state.
    """

    current = _coerce_lifecycle_state(current_state)
    target = _coerce_lifecycle_state(target_state)
    current_order = _LIFECYCLE_ORDER[current]
    target_order = _LIFECYCLE_ORDER[target]

    if target_order <= current_order or target_order == current_order + 1:
        return target

    msg = f"Invalid capability lifecycle transition: {current.value} -> {target.value}"
    raise ValueError(msg)


def transition_capability_lifecycle(
    capability: CapabilityDefinition,
    target_state: CapabilityLifecycle | str,
) -> CapabilityDefinition:
    """Return a copy of a capability with a validated lifecycle transition."""

    next_state = transition_lifecycle_state(capability.lifecycle_state, target_state)
    metadata = _capability_metadata(
        capability.metadata,
        lifecycle_state=next_state,
        requires_eval_gate=capability.requires_eval_gate,
        rollback_state=capability.rollback_state,
    )
    return replace(capability, lifecycle_state=next_state, metadata=metadata)


def _capability_metadata(
    metadata: Mapping[str, str] | None,
    *,
    lifecycle_state: CapabilityLifecycle,
    requires_eval_gate: bool,
    rollback_state: CapabilityLifecycle | None,
) -> Mapping[str, str]:
    lifecycle_metadata = {
        "lifecycle": lifecycle_state.value,
        "requires_eval_gate": str(requires_eval_gate).lower(),
    }
    if rollback_state is not None:
        lifecycle_metadata["rollback_state"] = rollback_state.value
    return {**dict(metadata or {}), **lifecycle_metadata}


def _feature(
    capability_id: str,
    *,
    name: str,
    config_flag: str | None,
    dependencies: tuple[str, ...],
    risk: RiskLevel,
    budget: LatencyCostBudget,
    sensitivity: TenantSensitivityRule,
    gate_dimension: str,
    rollback_path: str,
    maturity: Maturity = Maturity.EXPERIMENTAL,
    dashboard_exposure: bool = True,
    metadata: Mapping[str, str] | None = None,
    status: CapabilityStatus = CapabilityStatus.IMPLEMENTED,
    lifecycle_state: CapabilityLifecycle = CapabilityLifecycle.IMPLEMENTED_GATED,
    requires_eval_gate: bool = True,
    rollback_state: CapabilityLifecycle | None = CapabilityLifecycle.IMPLEMENTED_DISABLED,
    owner_contract: str = "Capability owner must maintain eval evidence and rollback instructions.",
    source_references: tuple[str, ...] = (),
    runtime_selectable: bool = True,
) -> CapabilityDefinition:
    return CapabilityDefinition(
        capability_id=capability_id,
        name=name,
        kind=CapabilityKind.FEATURE,
        maturity=maturity,
        dependencies=dependencies,
        risk=risk,
        latency_cost_budget=budget,
        tenant_sensitivity=sensitivity,
        default_enabled=False,
        eval_gate=_gate(capability_id, gate_dimension),
        rollback_path=rollback_path,
        dashboard_exposure=dashboard_exposure,
        config_flag=config_flag,
        metadata=_capability_metadata(
            metadata,
            lifecycle_state=lifecycle_state,
            requires_eval_gate=requires_eval_gate,
            rollback_state=rollback_state,
        ),
        status=status,
        lifecycle_state=lifecycle_state,
        requires_eval_gate=requires_eval_gate,
        rollback_state=rollback_state,
        owner_contract=owner_contract,
        source_references=source_references,
        runtime_selectable=runtime_selectable,
    )


def _research_feature(
    capability_id: str,
    *,
    name: str,
    dependencies: tuple[str, ...],
    risk: RiskLevel,
    budget: LatencyCostBudget,
    gate_dimension: str,
    rollback_path: str,
    source_references: tuple[str, ...],
    owner_contract: str,
    metadata: Mapping[str, str],
) -> CapabilityDefinition:
    return _feature(
        capability_id,
        name=name,
        config_flag=f"feature.{capability_id}",
        dependencies=dependencies,
        risk=risk,
        budget=budget,
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension=gate_dimension,
        rollback_path=rollback_path,
        dashboard_exposure=False,
        metadata={**metadata, "research_derived": "true"},
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        owner_contract=owner_contract,
        source_references=source_references,
        runtime_selectable=False,
    )


def _provider(
    capability_id: str,
    *,
    name: str,
    dependencies: tuple[str, ...],
    risk: RiskLevel,
    budget: LatencyCostBudget,
    sensitivity: TenantSensitivityRule,
    default_enabled: bool,
    rollback_path: str,
    config_flag: str | None = None,
    metadata: Mapping[str, str] | None = None,
    lifecycle_state: CapabilityLifecycle | None = None,
    rollback_state: CapabilityLifecycle | None = CapabilityLifecycle.IMPLEMENTED_DISABLED,
) -> CapabilityDefinition:
    resolved_lifecycle_state = lifecycle_state or (
        CapabilityLifecycle.PRODUCTION_READY
        if default_enabled
        else CapabilityLifecycle.IMPLEMENTED_DISABLED
    )
    return CapabilityDefinition(
        capability_id=capability_id,
        name=name,
        kind=CapabilityKind.PROVIDER,
        maturity=Maturity.BETA,
        dependencies=dependencies,
        risk=risk,
        latency_cost_budget=budget,
        tenant_sensitivity=sensitivity,
        default_enabled=default_enabled,
        eval_gate=None,
        rollback_path=rollback_path,
        dashboard_exposure=True,
        config_flag=config_flag,
        metadata=_capability_metadata(
            metadata,
            lifecycle_state=resolved_lifecycle_state,
            requires_eval_gate=False,
            rollback_state=rollback_state,
        ),
        lifecycle_state=resolved_lifecycle_state,
        requires_eval_gate=False,
        rollback_state=rollback_state,
    )


LOCAL_ONLY_RULE = TenantSensitivityRule(
    rule="Allowed for sensitive collections when provider policy allows local execution.",
    allow_sensitive_collections=True,
)
REMOTE_POLICY_RULE = TenantSensitivityRule(
    rule="Denied for sensitive collections unless TenantPolicyService explicitly allows provider.",
    allow_sensitive_collections=False,
    external_provider="jina",
)


CAPABILITY_REGISTRY: dict[str, CapabilityDefinition] = {
    "research.retrieve_then_verify_routing": _feature(
        "research.retrieve_then_verify_routing",
        name="Retrieve-then-verify routing",
        config_flag=None,
        dependencies=("query_planner", "citation_verifier", "eval_artifact"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1800, cost_tier="medium", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="routing_quality",
        rollback_path="Use deterministic Task-20 route policies without verification rerouting.",
        dashboard_exposure=False,
        maturity=Maturity.STABLE,
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:39",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:21",
            "paper:2604.20860",
        ),
        owner_contract="Search platform owner must supply routing evals, verifier traces, and rollback thresholds before execution.",
        metadata={
            "research_method": "retrieve_then_verify",
            "research_derived": "true",
            "safe_default": "enabled_local_deterministic_features",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_query_features.py",
            "evidence_file": ".sisyphus/evidence/task-7.2-query-routing.txt",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        runtime_selectable=True,
    ),
    "research.adaptive_search_depth": _feature(
        "research.adaptive_search_depth",
        name="Adaptive search depth control",
        config_flag=None,
        dependencies=("runtime_budget", "query_planner", "eval_artifact"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=1200, cost_tier="medium"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="routing_quality",
        rollback_path="Clamp to static RuntimeBudget route caps from Task 28.",
        dashboard_exposure=False,
        maturity=Maturity.STABLE,
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:39",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:20",
            "paper:2602.00296",
        ),
        owner_contract="Retrieval owner must prove depth decisions improve recall without breaching latency or cost budgets.",
        metadata={
            "research_method": "adaptive_depth",
            "safe_default": "disabled",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_adaptive_fusion.py",
            "evidence_file": ".sisyphus/evidence/task-7.1-adaptive-fusion.txt",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        runtime_selectable=True,
    ),
    "research.graph_text_evidence_localization": _research_feature(
        "research.graph_text_evidence_localization",
        name="Graph-text evidence localization",
        dependencies=("graph_store", "provenance_store", "citation_verifier"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=1600, cost_tier="medium"),
        gate_dimension="citation_quality",
        rollback_path="Return existing text citations and bounded SQL graph paths only.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:21",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:44",
            "paper:2602.20926",
        ),
        owner_contract="Graph owner must maintain source-span evidence and graph path precision evals.",
        metadata={"research_method": "graph_text_localization", "safe_default": "disabled"},
    ),
    "research.multimodal_kg": _research_feature(
        "research.multimodal_kg",
        name="Multimodal knowledge graph",
        dependencies=("layout_artifacts", "graph_store", "multimodal_embeddings"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=2200, cost_tier="medium", max_provider_calls=1),
        gate_dimension="multimodal_quality",
        rollback_path="Use text/OCR evidence and candidate fact promotion without multimodal graph writes.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:3",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:37",
            "paper:2509.10467",
        ),
        owner_contract="Graph and ingestion owners must prove multimodal provenance, tenant isolation, and extraction precision before writes.",
        metadata={"research_method": "multimodal_kg", "safe_default": "disabled"},
    ),
    "research.dag_execution_plans": _research_feature(
        "research.dag_execution_plans",
        name="DAG execution plans",
        dependencies=("workflow_runner", "query_planner", "trace_store"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=3000, cost_tier="high", max_provider_calls=3),
        gate_dimension="orchestration_quality",
        rollback_path="Use the current single-pass bounded planner and workflow jobs.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:47",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:22",
            "paper:2603.14229",
        ),
        owner_contract="Platform owner must define deterministic DAG limits, trace schema, and failure rollback before runtime selection.",
        metadata={"research_method": "dag_execution", "safe_default": "disabled"},
    ),
    "research.planner_executor_verifier_agents": _research_feature(
        "research.planner_executor_verifier_agents",
        name="Planner-executor-verifier agents",
        dependencies=("tool_policy", "citation_verifier", "runtime_budget"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=4500, cost_tier="high", max_provider_calls=5),
        gate_dimension="agent_security_quality",
        rollback_path="Disable agent loop and use bounded canonical retrieval with abstention.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:57",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:52",
            "hf_papers_research/deep-research-report.md:357",
            "paper:2604.05952",
        ),
        owner_contract="Agent owner must prove bounded tools, verifier handoff, budget compliance, and prompt-injection defenses.",
        metadata={"research_method": "planner_executor_verifier", "safe_default": "disabled"},
    ),
    "research.abstain_clarify_policy": _research_feature(
        "research.abstain_clarify_policy",
        name="Abstain and clarify policy",
        dependencies=("citation_verifier", "query_planner", "eval_artifact"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="low"),
        gate_dimension="answer_quality",
        rollback_path="Use the existing post-rerank safety threshold and citation verifier abstention.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:93",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:20",
            "paper:2604.04565",
        ),
        owner_contract="Reliability owner must publish calibration, false-abstain, and clarification-quality eval records.",
        metadata={"research_method": "abstain_clarify", "safe_default": "disabled"},
    ),
    "research.memory_compression": _feature(
        "research.memory_compression",
        name="Memory compression",
        config_flag="rag_memory_compression_enabled",
        dependencies=("memory_store", "trace_store", "privacy_policy"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1200, cost_tier="medium", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="memory_quality",
        rollback_path="Keep raw scoped memory records and disable compression-derived recall.",
        dashboard_exposure=False,
        maturity=Maturity.STABLE,
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:75",
            "hf_papers_research/output/ultimate_rag_group_priorities.md:65",
            "paper:2603.15421",
        ),
        owner_contract="Memory owner must prove retention, deletion, contradiction, and tenant-isolation behavior for compressed records.",
        metadata={
            "research_method": "memory_compression",
            "safe_default": "disabled",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_memory_compression.py",
            "evidence_file": ".sisyphus/evidence/task-5.7-memory-compression.txt",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        runtime_selectable=True,
    ),
    "research.selective_forgetting": _feature(
        "research.selective_forgetting",
        name="Selective forgetting / decay-based archiving",
        config_flag="rag_selective_forgetting_enabled",
        dependencies=("memory_store",),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="low", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="memory_quality",
        rollback_path="Disable rag_selective_forgetting_enabled and keep all memory records unpruned.",
        dashboard_exposure=False,
        maturity=Maturity.BETA,
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:106",
            "paper:2603.15421",
        ),
        owner_contract="Memory owner must prove TTL expiry, cold archival, pinned-record protection, and archive retrieval.",
        metadata={
            "research_method": "selective_forgetting",
            "safe_default": "disabled",
        },
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        runtime_selectable=True,
    ),
    "research.citation_url_health_checks": _research_feature(
        "research.citation_url_health_checks",
        name="Citation URL health checks",
        dependencies=("citation_verifier", "web_search_provider", "ssrf_defense"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=900, cost_tier="medium", max_provider_calls=2),
        gate_dimension="citation_security",
        rollback_path="Report stored citations without live URL checks.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:183",
            "hf_papers_research/deep-research-report.md:326",
            "paper:2604.03173",
        ),
        owner_contract="Citation owner must prove no-network default behavior, SSRF blocking, and stale-reference handling.",
        metadata={"research_method": "citation_url_health", "safe_default": "disabled"},
    ),
    "research.rag_extraction_defenses": _research_feature(
        "research.rag_extraction_defenses",
        name="RAG extraction defenses",
        dependencies=("candidate_fact_store", "promotion_policy", "security_eval"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1400, cost_tier="medium", max_provider_calls=1),
        gate_dimension="security_quality",
        rollback_path="Keep extracted facts pending review and skip automatic promotion.",
        source_references=(
            "hf_papers_research/output/ultimate_rag_feature_checklist.md:165",
            "hf_papers_research/deep-research-report.md:155",
            "hf_papers_research/deep-research-report.md:379",
            "paper:2601.15678",
        ),
        owner_contract="Security owner must prove poisoning resistance, corroboration thresholds, and reversible promotion semantics.",
        metadata={"research_method": "rag_extraction_defense", "safe_default": "disabled"},
    ),
    "bm25": _feature(
        "bm25",
        name="BM25 lexical retrieval",
        config_flag="rag_bm25_enabled",
        dependencies=("rank_bm25", "lexical_retrieval", "eval_artifact"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=350, cost_tier="low"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Disable rag_bm25_enabled and use the stable Postgres FTS lexical backend.",
        metadata={
            "lifecycle": "production_ready",
            "safe_default": "disabled",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_bm25_backend.py",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "hyde": _feature(
        "hyde",
        name="HyDE query transformation",
        config_flag="rag_hyde_enabled",
        dependencies=("semantic_retrieval", "optional_llm_provider", "query_expansion"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=900, cost_tier="medium", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Disable rag_hyde_enabled and route original query directly to retrieval.",
        metadata={
            "lifecycle": "production_ready",
            "safe_default": "local_no_network_fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_query_expansion_hyde_unification.py",
            "evidence_file": ".sisyphus/evidence/task-7.3-query-expansion-hyde.txt",
            "unified_generation_path": "QueryExpander.generate_unified",
            "rollback_metadata": "disable rag_hyde_enabled; unified generator falls back to original query",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "query_expansion": _feature(
        "query_expansion",
        name="Query expansion",
        config_flag="rag_query_expansion_enabled",
        dependencies=("lexical_retrieval", "semantic_retrieval"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=700, cost_tier="medium", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Disable rag_query_expansion_enabled and use the original query only.",
        metadata={
            "lifecycle": "production_ready",
            "safe_default": "local_no_network_fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_query_expansion_hyde_unification.py",
            "evidence_file": ".sisyphus/evidence/task-7.3-query-expansion-hyde.txt",
            "unified_generation_path": "QueryExpander.generate_unified",
            "rollback_metadata": "disable rag_query_expansion_enabled; retrieval uses original query only",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "splade": _feature(
        "splade",
        name="SPLADE sparse retrieval",
        config_flag="rag_splade_enabled",
        dependencies=("lexical_retrieval", "sparse_index"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=450, cost_tier="low"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Remove SPLADE channel from fusion weights and use BM25/vector channels.",
        metadata={
            "lifecycle": "production_ready",
            "safe_default": "disabled_local_fallback_only",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_splade.py",
            "evidence_file": ".sisyphus/evidence/task-7.4-splade.txt",
            "model_path": "lazy_optional_local_model",
            "fallback_path": "deterministic local sparse fallback, not model readiness",
            "rollback_metadata": "disable rag_splade_enabled; retrieval continues through BM25/FTS and dense channels",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "multi_stage_rerank": _feature(
        "multi_stage_rerank",
        name="Multi-stage reranking",
        config_flag="rag_multistage_rerank_enabled",
        dependencies=("reranker_provider", "candidate_fusion", "eval_artifact"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=1200, cost_tier="medium", max_provider_calls=2),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Disable rag_multistage_rerank_enabled and fall back to single-stage rerank/RRF.",
        maturity=Maturity.STABLE,
        metadata={
            "safe_default": "disabled_or_eval_gated_no_network_fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_multi_stage_rerank.py",
            "evidence_file": ".sisyphus/evidence/task-7.5-multi-stage-rerank.txt",
            "calibration_contract": "RerankStage optional calibrate(scores) output applied per stage",
            "latency_budget_metadata": "stage_metrics latency_ms budget_ms budget_exceeded cumulative_latency_ms",
            "rollback_metadata": "disable rag_multistage_rerank_enabled; retrieval keeps RRF/single-stage rerank path",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "diversity_optimization": _feature(
        "diversity_optimization",
        name="Diversity optimization",
        config_flag="rag_diversity_enabled",
        dependencies=("lexical_retrieval", "semantic_retrieval", "graph_retrieval", "fusion"),
        risk=RiskLevel.LOW,
        budget=LatencyCostBudget(max_latency_ms=300, cost_tier="low"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Set rag_diversity_enabled=false to return post-rerank retrieval order unchanged.",
        maturity=Maturity.STABLE,
        metadata={
            "safe_default": "enabled_local_deterministic_mmr",
            "methods": "mmr,dpp,source",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_diversity.py",
            "evidence_file": ".sisyphus/evidence/task-7.9-diversity-optimization.txt",
            "rollback_metadata": "disable rag_diversity_enabled; retrieval skips DiversityOptimizer and keeps fused/reranked order",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "context_compression": _feature(
        "context_compression",
        name="Context compression",
        config_flag="rag_context_compression_enabled",
        dependencies=("retrieval_service", "context_packing", "eval_artifact"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=400, cost_tier="low"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Set rag_context_compression_enabled=false to return packed context unchanged.",
        maturity=Maturity.STABLE,
        metadata={
            "safe_default": "disabled_local_deterministic_extract_or_truncate",
            "methods": "extractive,abstractive,truncate",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_context_compression.py",
            "evidence_file": ".sisyphus/evidence/task-7.10-context-compression.txt",
            "token_budget_contract": "rag_context_compression_max_tokens enforced before final safety top_k",
            "fallback_metadata": "abstractive without provider falls back to deterministic extractive compression",
            "rollback_metadata": "disable rag_context_compression_enabled; retrieval skips ContextCompressor and preserves packed order/text",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "batch_retrieval": _feature(
        "batch_retrieval",
        name="Batch retrieval processing",
        config_flag="rag_batch_coalesce_window_ms",
        dependencies=("retrieval_service", "semantic_retrieval", "eval_artifact"),
        risk=RiskLevel.LOW,
        budget=LatencyCostBudget(max_latency_ms=250, cost_tier="low"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Set rag_batch_coalesce_window_ms=0 to return to one-request/one-retrieval behavior.",
        maturity=Maturity.STABLE,
        metadata={
            "ledger_feature_id": "18",
            "safe_default": "disabled_zero_ms_coalesce_window",
            "coalescing_contract": "conservative token-overlap grouping with deterministic no-sleep planning seam",
            "dedupe_contract": "chunk_id parent_id document_id metadata hash then text hash fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_batch_retrieval.py",
            "evidence_file": ".sisyphus/evidence/task-7.11-batch-retrieval.txt",
            "rollback_metadata": "set rag_batch_coalesce_window_ms=0; CanonicalRetrievalService.retrieve_batch executes each request independently",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "self_rag": _feature(
        "self_rag",
        name="Self-RAG reflection",
        config_flag="rag_self_rag_enabled",
        dependencies=("retrieval_service", "structured_reflection", "citation_verifier"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=2500, cost_tier="high", max_provider_calls=3),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="answer_quality",
        rollback_path="Disable rag_self_rag_enabled and return standard retrieved context.",
        maturity=Maturity.STABLE,
        metadata={
            "safe_default": "disabled_or_eval_gated_no_network_fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_self_rag.py",
            "evidence_file": ".sisyphus/evidence/task-7.6-self-rag.txt",
            "reflection_contract": "SelfRAGReflection factuality relevance hallucination structured checks",
            "rollback_metadata": "disable rag_self_rag_enabled; SelfRAG remains opt-in and standard retrieval/generation continues",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "corrective_rag": _feature(
        "corrective_rag",
        name="Corrective RAG",
        config_flag="rag_corrective_rag_enabled",
        dependencies=("self_rag", "retrieval_service", "citation_verifier"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=3000, cost_tier="high", max_provider_calls=4),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="answer_quality",
        rollback_path="Disable correction loop and use standard retrieval with abstention.",
        maturity=Maturity.STABLE,
        metadata={
            "safe_default": "disabled_or_eval_gated_no_network_fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_corrective_rag.py",
            "evidence_file": ".sisyphus/evidence/task-7.7-corrective-rag.txt",
            "scoring_contract": "deterministic chunk confidence source authority contradiction checks",
            "fallback_contract": "injected bounded web_search_fn only when confidence is below threshold and enabled",
            "rollback_metadata": "disable rag_corrective_rag_enabled; CorrectiveRAG remains opt-in and standard retrieval/generation continues",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "agentic_rag": _feature(
        "agentic_rag",
        name="Agentic RAG",
        config_flag="rag_agentic_rag_enabled",
        dependencies=("retrieval_service", "tool_policy", "llm_provider"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=5000, cost_tier="high", max_provider_calls=6),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="security_quality",
        rollback_path="Disable agent loop and route through bounded retrieval service.",
        maturity=Maturity.STABLE,
        metadata={
            "safe_default": "disabled_or_eval_gated_sandboxed_tools_only",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_agentic_rag_sandbox.py",
            "evidence_file": ".sisyphus/evidence/task-7.8-agentic-rag-sandbox.txt",
            "sandbox_contract": "ToolPolicy allowlist tenant collection limits timeout output cap audit trail",
            "rollback_metadata": "disable rag_agentic_rag_enabled; AgenticRAG remains opt-in and bounded retrieval continues",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "web_search": _feature(
        "web_search",
        name="Safe web search",
        config_flag="rag_web_search_enabled",
        dependencies=("web_search_provider", "redaction_policy"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=3500, cost_tier="high", max_provider_calls=2),
        sensitivity=REMOTE_POLICY_RULE,
        gate_dimension="security_quality",
        rollback_path="Disable web search and answer from indexed tenant collections only.",
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        metadata={
            "safe_default": "disabled",
            "feature_family": "optional_external",
            "provider_factory": "WebSearcher",
            "ssrf_active": "true",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_web_search.py",
        },
    ),
    "web_fetch": _feature(
        "web_fetch",
        name="Playwright web page fetcher",
        config_flag="rag_web_fetch_enabled",
        dependencies=("playwright", "readability_lxml"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=30000, cost_tier="external", max_provider_calls=1),
        sensitivity=REMOTE_POLICY_RULE,
        gate_dimension="security_quality",
        rollback_path="Disable rag_web_fetch_enabled and use text-only document sources.",
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=True,
        metadata={
            "safe_default": "disabled",
            "feature_family": "optional_external",
        },
    ),
    "prediction_markets": _feature(
        "prediction_markets",
        name="Prediction market odds extraction",
        config_flag="rag_prediction_markets_enabled",
        dependencies=("prediction_market_client",),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=5000, cost_tier="external", max_provider_calls=2),
        sensitivity=REMOTE_POLICY_RULE,
        gate_dimension="data_quality",
        rollback_path="Disable prediction market odds fetching.",
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=True,
        metadata={
            "safe_default": "disabled",
            "feature_family": "optional_external",
        },
    ),
    "bluesky_jetstream": _feature(
        "bluesky_jetstream",
        name="Bluesky Jetstream social media firehose",
        config_flag="rag_bluesky_jetstream_enabled",
        dependencies=("websockets", "ssrf_defense"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=10000, cost_tier="external", max_provider_calls=1),
        sensitivity=REMOTE_POLICY_RULE,
        gate_dimension="security_quality",
        rollback_path="Disable rag_bluesky_jetstream_enabled and keep indexed document sources.",
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=True,
        metadata={
            "safe_default": "disabled",
            "feature_family": "optional_external",
        },
    ),
    "graph_promotion": _feature(
        "graph_promotion",
        name="Candidate graph fact promotion",
        config_flag="rag_graph_promotion_enabled",
        dependencies=("provenance_store", "tenant_policy", "graph_store"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1500, cost_tier="medium", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="citation_security",
        rollback_path="Keep extracted facts as candidates and skip canonical graph writes.",
    ),
    "temporal_memory": _feature(
        "temporal_memory",
        name="Temporal memory retrieval",
        config_flag="rag_temporal_memory_enabled",
        dependencies=("memory_store", "provenance_store", "tenant_policy"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=800, cost_tier="medium"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="isolation_quality",
        rollback_path="Disable memory channel and use document/graph retrieval only.",
    ),
    "multimodal_retrieval": _feature(
        "multimodal_retrieval",
        name="Multimodal retrieval",
        config_flag="rag_multimodal_embedding_enabled",
        dependencies=("multimodal_embeddings", "provenance_store"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=1000, cost_tier="medium", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="retrieval_quality",
        rollback_path="Disable rag_multimodal_embedding_enabled and use OCR/text retrieval.",
    ),
    "batch_embeddings": _feature(
        "batch_embeddings",
        name="Batch embeddings",
        config_flag=None,
        dependencies=("local_vrag_api", "embedding_provider", "eval_artifact"),
        risk=RiskLevel.LOW,
        budget=LatencyCostBudget(max_latency_ms=1000, cost_tier="local", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="embedding_behavior",
        rollback_path="Set rag_embed_batch_size <= 1 to force the single /v1/embeddings path.",
        maturity=Maturity.STABLE,
        metadata={
            "lifecycle": "production_ready",
            "safe_default": "enabled_when_rag_embed_batch_size_gt_1",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_batch_embeddings.py",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
    ),
    "code_aware_ingestion": _feature(
        "code_aware_ingestion",
        name="Code-Aware Ingestion",
        config_flag="rag_code_ingestion_enabled",
        dependencies=("code_parser_review", "tenant_policy", "code_graph_namespace"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1200, cost_tier="local"),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="ingestion_security",
        rollback_path="Disable rag_code_ingestion_enabled and use normal document ingestion only.",
        dashboard_exposure=False,
        metadata={
            "feature_family": "feature_f",
            "safe_default": "disabled",
            "contract_status": "implemented_gated_no_infra",
            "languages": ",".join(CODE_INGESTION_SUPPORTED_LANGUAGES),
            "node_types": ",".join(CODE_GRAPH_NODE_TYPES),
            "relation_types": ",".join(CODE_GRAPH_RELATION_TYPES),
            "parse_statuses": ",".join(CODE_INGESTION_PARSE_STATUSES),
            "graph_namespace": ",".join(CODE_GRAPH_TABLES),
            "lifecycle_evidence_status": GateStatus.PASSING.value,
            "lifecycle_evidence_source": "tests/test_code_ingestion.py",
            "implementation_module": "triple_hybrid_rag.ingestion.code_aware",
            "dependency_review_required": CODE_INGESTION_DEPENDENCY_REVIEW_REQUIREMENT,
            "license_review_required": CODE_INGESTION_LICENSE_REVIEW_REQUIREMENT,
        },
        status=CapabilityStatus.IMPLEMENTED,
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_GATED,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        owner_contract=(
            "Ingestion and security owners must prove parser dependency/license review, "
            "tenant-isolated repository scanning, secret filtering, and code graph namespace "
            "safety before runtime enablement."
        ),
        source_references=("docs/research/open-source-rag-inspiration.md:496",),
        runtime_selectable=True,
    ),
    "provider.local_vrag": _provider(
        "provider.local_vrag",
        name="Local Visual RAG provider",
        dependencies=("local_vrag_api",),
        risk=RiskLevel.LOW,
        budget=LatencyCostBudget(max_latency_ms=1000, cost_tier="local", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        default_enabled=True,
        rollback_path="Switch rag_embed_provider/rag_rerank_provider to another allowed local provider.",
        metadata={"provider_family": "local_vrag", "network_scope": "local"},
    ),
    "provider.jina_embedding": _provider(
        "provider.jina_embedding",
        name="Jina embedding provider",
        dependencies=("jina_api_key",),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1600, cost_tier="external", max_provider_calls=1),
        sensitivity=REMOTE_POLICY_RULE,
        default_enabled=False,
        rollback_path="Use local_vrag embeddings or skip external embedding route.",
        config_flag="rag_embed_provider",
        metadata={"provider_family": "jina", "provider_kind": "embedding"},
    ),
    "provider.jina_rerank": _provider(
        "provider.jina_rerank",
        name="Jina reranker provider",
        dependencies=("jina_api_key",),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=1600, cost_tier="external", max_provider_calls=1),
        sensitivity=REMOTE_POLICY_RULE,
        default_enabled=False,
        rollback_path="Use local_vrag reranking or disable rerank for the route.",
        config_flag="rag_rerank_provider",
        metadata={"provider_family": "jina", "provider_kind": "reranker"},
    ),
    "provider.ollama": _provider(
        "provider.ollama",
        name="Ollama local provider",
        dependencies=("ollama_api",),
        risk=RiskLevel.LOW,
        budget=LatencyCostBudget(max_latency_ms=1200, cost_tier="local", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        default_enabled=False,
        rollback_path="Switch rag_llm_provider or rag_embed_provider away from ollama.",
        config_flag="rag_llm_provider",
        metadata={"provider_family": "ollama", "provider_kind": "llm_embedding"},
    ),
}


def _load_feature_ledger() -> list[dict[str, Any]]:
    ledger_path = Path(__file__).resolve().parents[2] / "docs" / "FEATURE_LEDGER.md"
    if not ledger_path.is_file():
        return []

    ledger_text = ledger_path.read_text(encoding="utf-8")
    marker = "```yaml"
    start = ledger_text.find(marker)
    if start == -1:
        return []
    json_start = start + len(marker)
    json_end = ledger_text.find("```", json_start)
    if json_end == -1:
        return []

    payload = json.loads(ledger_text[json_start:json_end])
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list):
        return []
    return [feature for feature in features if isinstance(feature, dict)]


def _ledger_lifecycle(feature: Mapping[str, Any]) -> CapabilityLifecycle:
    if feature.get("capability_id") in {
        "batch_embeddings",
        "puppygraph_client",
        "neo4j_adapter",
        "tigergraph_integration",
        "graphiti_memory",
        "mem0_memory",
        "memory_compression",
        "brave_search_provider",
        "exa_search_provider",
        "searxng_provider",
        "langfuse_observability",
        "temporal_workflows",
        "3_tier_deduplication",
        "context_compression",
        "semantic_boundary_planning",
        "graph_write_serialization",
    }:
        return CapabilityLifecycle.PRODUCTION_READY

    excluded = feature.get("excluded")
    if isinstance(excluded, Mapping) and excluded.get("value") is True:
        return CapabilityLifecycle.ABSENT

    matrix_status = str(feature.get("matrix_status", "ABSENT")).strip().upper()
    if matrix_status == "DONE":
        return CapabilityLifecycle.PRODUCTION_READY
    if matrix_status == "GATED":
        return CapabilityLifecycle.IMPLEMENTED_GATED
    if matrix_status == "PARTIAL":
        return CapabilityLifecycle.IMPLEMENTED_DISABLED
    if matrix_status == "SCAFFOLD":
        return CapabilityLifecycle.SCAFFOLD_ONLY
    return CapabilityLifecycle.ABSENT


def _ledger_requires_eval_gate(lifecycle_state: CapabilityLifecycle) -> bool:
    return lifecycle_state in {
        CapabilityLifecycle.SCAFFOLD_ONLY,
        CapabilityLifecycle.IMPLEMENTED_DISABLED,
        CapabilityLifecycle.IMPLEMENTED_GATED,
    }


def _ledger_rollback_state(
    lifecycle_state: CapabilityLifecycle,
) -> CapabilityLifecycle | None:
    if lifecycle_state == CapabilityLifecycle.PRODUCTION_READY:
        return CapabilityLifecycle.IMPLEMENTED_DISABLED
    if lifecycle_state == CapabilityLifecycle.IMPLEMENTED_GATED:
        return CapabilityLifecycle.IMPLEMENTED_DISABLED
    if lifecycle_state == CapabilityLifecycle.IMPLEMENTED_DISABLED:
        return CapabilityLifecycle.SCAFFOLD_ONLY
    if lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY:
        return CapabilityLifecycle.ABSENT
    return None


_LEDGER_CAPABILITY_ALIASES: dict[str, str] = {
    "adaptive_fusion": "research.adaptive_search_depth",
    "adaptive_query_routing": "research.retrieve_then_verify_routing",
    "bm25_lexical_backend": "bm25",
    "batch_retrieval_processing": "batch_retrieval",
    "evidence_chain_confidence_computation": "research.rag_extraction_defenses",
    "fact_promotion_pipeline": "graph_promotion",
    "hyde_query_transformation": "hyde",
    "jina_embedding_provider": "provider.jina_embedding",
    "jina_reranker_provider": "provider.jina_rerank",
    "local_vrag_provider": "provider.local_vrag",
    "ollama_adapter": "provider.ollama",
    "ollama_provider": "provider.ollama",
    "memory_compression": "research.memory_compression",
    "selective_forgetting_decay_based_archiving": "research.selective_forgetting",
    "multi_stage_reranking": "multi_stage_rerank",
    "diversity_optimization_mmr_dpp": "diversity_optimization",
    "multimodal_embeddings": "multimodal_retrieval",
    "observability_in_retrieval": "research.graph_text_evidence_localization",
    "per_triple_provenance": "research.citation_url_health_checks",
    "react_agent_pattern": "research.planner_executor_verifier_agents",
    "self_rag_reflection": "self_rag",
    "splade_sparse_retrieval": "splade",
    "structured_tool_registry": "research.abstain_clarify_policy",
    "temporal_workflows": "research.dag_execution_plans",
    "bluesky_jetstream_social_sentiment": "bluesky_jetstream",
    "prediction_markets_integration": "prediction_markets",
    "web_result_fetching_playwright": "web_fetch",
    "web_search_framework": "web_search",
    "workflow_jobs": "temporal_memory",
    "graph_write_serialization": "research.multimodal_kg",
}


def _ledger_maturity(lifecycle_state: CapabilityLifecycle) -> Maturity:
    if lifecycle_state == CapabilityLifecycle.PRODUCTION_READY:
        return Maturity.STABLE
    if lifecycle_state == CapabilityLifecycle.IMPLEMENTED_DISABLED:
        return Maturity.BETA
    return Maturity.EXPERIMENTAL


def _ledger_risk(lifecycle_state: CapabilityLifecycle) -> RiskLevel:
    if lifecycle_state in {CapabilityLifecycle.ABSENT, CapabilityLifecycle.SCAFFOLD_ONLY}:
        return RiskLevel.HIGH
    if lifecycle_state == CapabilityLifecycle.PRODUCTION_READY:
        return RiskLevel.LOW
    return RiskLevel.MEDIUM


def _string_list(raw_values: Any) -> tuple[str, ...]:
    if not isinstance(raw_values, list):
        return ()
    return tuple(str(value) for value in raw_values)


def _ledger_metadata(
    feature: Mapping[str, Any],
    *,
    lifecycle_state: CapabilityLifecycle,
    requires_eval_gate: bool,
    rollback_state: CapabilityLifecycle | None,
) -> Mapping[str, str]:
    storage_impact = feature.get("storage_impact")
    storage_tables: tuple[str, ...] = ()
    if isinstance(storage_impact, Mapping):
        storage_tables = _string_list(storage_impact.get("tables"))

    excluded = feature.get("excluded")
    excluded_value = False
    excluded_reason = ""
    if isinstance(excluded, Mapping):
        excluded_value = excluded.get("value") is True
        excluded_reason = str(excluded.get("reason") or "")

    metadata = {
        "ledger_feature_id": str(feature.get("id", "")),
        "ledger_category": str(feature.get("category", "")),
        "matrix_status": str(feature.get("matrix_status", "")),
        "plan_task_ref": str(feature.get("plan_task_ref", "")),
        "source_matrix": "docs/FEATURE_LEDGER.md",
        "source_repo": ",".join(_string_list(feature.get("source_repo"))),
        "public_surface": ",".join(_string_list(feature.get("public_surface"))),
        "storage_tables": ",".join(storage_tables),
        "excluded": str(excluded_value).lower(),
        "excluded_reason": excluded_reason,
    }
    if feature.get("capability_id") == "batch_embeddings":
        metadata.update(
            {
                "safe_default": "enabled_when_rag_embed_batch_size_gt_1",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_batch_embeddings.py",
            }
        )
    if feature.get("capability_id") == "puppygraph_client":
        metadata.update(
            {
                "safe_default": "optional_not_default_graph_backend",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_puppygraph.py",
                "rollback_path": "Keep rag_graph_store_provider=postgres or disable rag_graph_enabled for SQL fallback only.",
            }
        )
    if feature.get("capability_id") == "neo4j_adapter":
        metadata.update(
            {
                "safe_default": "optional_not_default_graph_backend",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_neo4j_adapter.py",
                "rollback_path": "Keep rag_graph_store_provider=postgres or disable rag_graph_enabled for SQL fallback only.",
            }
        )
    if feature.get("capability_id") == "tigergraph_integration":
        metadata.update(
            {
                "safe_default": "optional_not_default_graph_backend",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_tigergraph.py",
                "rollback_path": "Keep rag_graph_store_provider=postgres or disable rag_graph_enabled for SQL fallback only.",
                "graph_layers": ",".join(
                    (
                        "Macro-Economic",
                        "Corporate-Market",
                        "Geopolitical",
                        "Elite-Individual",
                        "Information-Media",
                    )
                ),
            }
        )
    if feature.get("capability_id") == "graphiti_memory":
        metadata.update(
            {
                "safe_default": "optional_not_default_memory_backend",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_graphiti_memory.py",
                "rollback_path": "Keep temporal memory disabled or use the postgres temporal memory baseline.",
                "storage_boundary": "graphiti_memory_not_corpus_graph",
            }
        )
    if feature.get("capability_id") == "mem0_memory":
        metadata.update(
            {
                "safe_default": "optional_not_default_memory_backend",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_mem0_memory.py",
                "rollback_path": "Keep temporal memory disabled or use the postgres temporal memory baseline.",
                "storage_boundary": "mem0_memory_not_corpus_graph",
            }
        )
    if feature.get("capability_id") == "memory_compression":
        metadata.update(
            {
                "safe_default": "disabled",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_memory_compression.py",
                "evidence_file": ".sisyphus/evidence/task-5.7-memory-compression.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-5.7-memory-compression-disabled.txt",
                "rollback_path": "Set rag_memory_compression_enabled=false and keep raw scoped memory records.",
                "storage_boundary": "temporal_memory_not_corpus_graph",
            }
        )
    if feature.get("capability_id") == "searxng_provider":
        metadata.update(
            {
                "safe_default": "optional_not_default_web_search_provider",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_searxng_search.py",
                "evidence_file": ".sisyphus/evidence/task-5.8-searxng.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-5.8-searxng-disabled.txt",
                "rollback_path": "Keep rag_web_search_enabled=false or rag_web_search_provider=disabled.",
                "security_boundary": "ssrf_safe_base_and_result_urls",
            }
        )
    if feature.get("capability_id") == "brave_search_provider":
        metadata.update(
            {
                "safe_default": "optional_not_default_web_search_provider",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_brave_search.py",
                "evidence_file": ".sisyphus/evidence/task-5.9-brave.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-5.9-brave-disabled.txt",
                "rollback_path": "Keep rag_web_search_enabled=false or rag_web_search_provider=disabled.",
                "security_boundary": "ssrf_safe_base_and_result_urls",
            }
        )
    if feature.get("capability_id") == "exa_search_provider":
        metadata.update(
            {
                "safe_default": "optional_not_default_web_search_provider",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_exa_search.py",
                "evidence_file": ".sisyphus/evidence/task-5.10-exa.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-5.10-exa-disabled.txt",
                "rollback_path": "Keep rag_web_search_enabled=false or rag_web_search_provider=disabled.",
                "security_boundary": "ssrf_safe_base_and_result_urls",
            }
        )
    if feature.get("capability_id") == "langfuse_observability":
        metadata.update(
            {
                "safe_default": "optional_not_default_observability_provider",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_langfuse_export.py",
                "evidence_file": ".sisyphus/evidence/task-5.11-langfuse.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-5.11-langfuse-disabled.txt",
                "rollback_path": "Keep rag_observability_provider=db_otel or remove Langfuse credentials.",
                "security_boundary": "redacted_payloads_only",
            }
        )
    if feature.get("capability_id") == "temporal_workflows":
        metadata.update(
            {
                "safe_default": "optional_not_default_workflow_provider",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_temporal_workflows.py",
                "evidence_file": ".sisyphus/evidence/task-5.12-temporal.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-5.12-temporal-disabled.txt",
                "rollback_path": "Keep rag_workflow_provider=db or remove Temporal address/configuration.",
                "baseline_provider": "db",
                "security_boundary": "sdk_lazy_redacted_payloads_no_network_tests",
            }
        )
    if feature.get("capability_id") == "3_tier_deduplication":
        metadata.update(
            {
                "safe_default": "explicit_invocation_only_tier3_disabled_without_vector_seam",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_dedup_tiers.py",
                "evidence_file": ".sisyphus/evidence/task-6.2-dedup-tiers.txt",
                "disabled_evidence_file": ".sisyphus/evidence/task-6.2-dedup-disabled.txt",
                "rollback_path": "Set rag_dedup_enabled=false or keep the existing ingestion path without invoking DedupOrchestrator.",
                "dependency_posture": "datasketch_optional_lazy_pgvector_injected",
            }
        )
    if feature.get("capability_id") == "context_compression":
        metadata.update(
            {
                "safe_default": "disabled_local_deterministic_extract_or_truncate",
                "methods": "extractive,abstractive,truncate",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_context_compression.py",
                "evidence_file": ".sisyphus/evidence/task-7.10-context-compression.txt",
                "rollback_path": "Set rag_context_compression_enabled=false to return packed context unchanged.",
                "rollback_metadata": "disable rag_context_compression_enabled; retrieval skips ContextCompressor and preserves packed order/text",
            }
        )
    if feature.get("capability_id") == "semantic_boundary_planning":
        metadata.update(
            {
                "safe_default": "enabled_deterministic_boundary_planner",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_semantic_boundary_planner.py",
                "evidence_file": ".sisyphus/evidence/task-7.13-semantic-boundary-planning.txt",
                "rollback_path": "Set rag_semantic_chunking_enabled=false to use fixed-size hierarchical chunking without semantic metadata.",
                "rollback_metadata": "disabled flag bypasses SemanticBoundaryPlanner while preserving ParentChunk and ChildChunk storage contracts",
                "production_readiness": "default ingestion path when rag_semantic_chunking_enabled=true",
            }
        )
    if feature.get("capability_id") == "observability_in_retrieval":
        metadata.update(
            {
                "safe_default": "disabled_no_network_export_sinks",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_retrieval_observability_export.py",
                "evidence_file": ".sisyphus/evidence/task-7.12-retrieval-observability-export.txt",
                "rollback_path": "Set rag_retrieval_observability_export_enabled=false or clear rag_retrieval_observability_export_sinks.",
                "rollback_metadata": "disabled exporter preserves local redacted query trace behavior and makes no network calls",
                "security_boundary": "redacted_payloads_only_no_network_by_default",
            }
        )
    if feature.get("capability_id") == "graph_write_serialization":
        metadata.update(
            {
                "safe_default": "enabled_in_memory_no_infra_status",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_write_queue.py",
                "evidence_file": ".sisyphus/evidence/task-8.13-graph-write-queue.txt",
                "rollback_path": "Bypass GraphWriteQueue only for explicit single-threaded maintenance; keep Postgres SQL graph as default.",
                "serialization_contract": "tenant topic entity scoped async locks with fail-closed unscoped writes",
                "storage_tables": "graph_write_queue",
            }
        )
    return _capability_metadata(
        metadata,
        lifecycle_state=lifecycle_state,
        requires_eval_gate=requires_eval_gate,
        rollback_state=rollback_state,
    )


def _ledger_dependencies(feature: Mapping[str, Any]) -> tuple[str, ...]:
    dependencies = feature.get("dependencies")
    if not isinstance(dependencies, list):
        return ()
    return tuple(f"ledger.feature.{dependency}" for dependency in dependencies)


def _ledger_capability(feature: Mapping[str, Any]) -> CapabilityDefinition:
    capability_id = str(feature.get("capability_id") or f"ledger.feature.{feature.get('id')}")
    lifecycle_state = _ledger_lifecycle(feature)
    requires_eval_gate = _ledger_requires_eval_gate(lifecycle_state)
    rollback_state = _ledger_rollback_state(lifecycle_state)
    eval_gate = _gate(capability_id, "ledger_lifecycle") if requires_eval_gate else None
    public_surface = _string_list(feature.get("public_surface"))

    return CapabilityDefinition(
        capability_id=capability_id,
        name=str(feature.get("name") or capability_id.replace("_", " ").title()),
        kind=CapabilityKind.FEATURE,
        maturity=_ledger_maturity(lifecycle_state),
        dependencies=_ledger_dependencies(feature),
        risk=_ledger_risk(lifecycle_state),
        latency_cost_budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger"),
        tenant_sensitivity=LOCAL_ONLY_RULE,
        default_enabled=False,
        eval_gate=eval_gate,
        rollback_path=f"Disable {capability_id} and keep the previous stable retrieval path.",
        dashboard_exposure="dashboard" in public_surface and lifecycle_state != CapabilityLifecycle.ABSENT,
        config_flag=(
            str(feature.get("config_flag")) if feature.get("config_flag") is not None else None
        ),
        metadata=_ledger_metadata(
            feature,
            lifecycle_state=lifecycle_state,
            requires_eval_gate=requires_eval_gate,
            rollback_state=rollback_state,
        ),
        status=(
            CapabilityStatus.SCAFFOLD_ONLY
            if lifecycle_state in {CapabilityLifecycle.ABSENT, CapabilityLifecycle.SCAFFOLD_ONLY}
            else CapabilityStatus.IMPLEMENTED
        ),
        lifecycle_state=lifecycle_state,
        requires_eval_gate=requires_eval_gate,
        rollback_state=rollback_state,
        owner_contract="Ledger-derived capability must be promoted through lifecycle gates before runtime use.",
        runtime_selectable=False,
    )


def _ledger_capability_registry() -> dict[str, CapabilityDefinition]:
    ledger_registry: dict[str, CapabilityDefinition] = {}
    for feature in _load_feature_ledger():
        ledger_capability = _ledger_capability(feature)
        registry_capability_id = _LEDGER_CAPABILITY_ALIASES.get(
            ledger_capability.capability_id,
            ledger_capability.capability_id,
        )
        existing = CAPABILITY_REGISTRY.get(registry_capability_id)
        if existing is None:
            if ledger_capability.capability_id == "observability_in_retrieval":
                promoted_lifecycle_state = CapabilityLifecycle.PRODUCTION_READY
                promoted_requires_eval_gate = False
                promoted_rollback_state = CapabilityLifecycle.IMPLEMENTED_DISABLED
                metadata = _ledger_metadata(
                    feature,
                    lifecycle_state=promoted_lifecycle_state,
                    requires_eval_gate=promoted_requires_eval_gate,
                    rollback_state=promoted_rollback_state,
                )
                ledger_registry[ledger_capability.capability_id] = replace(
                    ledger_capability,
                    metadata=metadata,
                    maturity=_ledger_maturity(promoted_lifecycle_state),
                    lifecycle_state=promoted_lifecycle_state,
                    requires_eval_gate=promoted_requires_eval_gate,
                    rollback_state=promoted_rollback_state,
                    eval_gate=None,
                )
                continue
            ledger_registry[ledger_capability.capability_id] = ledger_capability
            continue

        lifecycle_state = existing.lifecycle_state
        requires_eval_gate = existing.requires_eval_gate
        rollback_state = existing.rollback_state
        if ledger_capability.capability_id == "temporal_workflows":
            lifecycle_state = CapabilityLifecycle.PRODUCTION_READY
            requires_eval_gate = False
            rollback_state = CapabilityLifecycle.IMPLEMENTED_DISABLED
        if ledger_capability.capability_id == "observability_in_retrieval":
            lifecycle_state = CapabilityLifecycle.PRODUCTION_READY
            requires_eval_gate = False
            rollback_state = CapabilityLifecycle.IMPLEMENTED_DISABLED
        if ledger_capability.capability_id == "graph_write_serialization":
            lifecycle_state = CapabilityLifecycle.PRODUCTION_READY
            requires_eval_gate = False
            rollback_state = CapabilityLifecycle.IMPLEMENTED_DISABLED
        metadata = _ledger_metadata(
            feature,
            lifecycle_state=lifecycle_state,
            requires_eval_gate=requires_eval_gate,
            rollback_state=rollback_state,
        )
        ledger_registry[existing.capability_id] = replace(
            existing,
            metadata={**dict(existing.metadata or {}), **dict(metadata)},
            maturity=_ledger_maturity(lifecycle_state),
            lifecycle_state=lifecycle_state,
            requires_eval_gate=requires_eval_gate,
            rollback_state=rollback_state,
        )
    return ledger_registry


CAPABILITY_REGISTRY.update(_ledger_capability_registry())


def capability_matrix() -> dict[str, dict[str, Any]]:
    """Return the full capability registry as stable machine-readable data."""

    return {
        capability_id: capability.to_dict()
        for capability_id, capability in CAPABILITY_REGISTRY.items()
    }


def eval_gate_status_from_records(
    records: list[_EvalGateRecordLike] | tuple[_EvalGateRecordLike, ...],
) -> dict[str, str]:
    """Return latest eval-gate status values consumable by capability resolution."""

    latest: dict[str, _EvalGateRecordLike] = {}
    for record in records:
        existing = latest.get(record.gate_id)
        if existing is None or record.completed_at >= existing.completed_at:
            latest[record.gate_id] = record
    return {gate_id: record.status for gate_id, record in latest.items()}


def resolve_capability(
    capability_id: str,
    *,
    config: RAGConfig | None = None,
    tenant_overrides: Mapping[str, bool] | None = None,
    eval_gate_status: Mapping[str, GateStatus | str] | None = None,
    policy_decision: PolicyCheck | None = None,
) -> CapabilityResolution:
    """Resolve whether a capability may run.

    Resolution order is deterministic: registry default, config flag, tenant
    override, Task-5 policy decision, then eval gate. Policy denial has final
    precedence over tenant or dashboard-enabled flags.
    """

    capability = CAPABILITY_REGISTRY[capability_id]
    settings = config or get_settings()
    config_enabled = _config_enabled(capability, settings)
    tenant_override = _tenant_override(capability_id, tenant_overrides)
    requested_enabled = _requested_enabled(capability, config_enabled, tenant_override)
    policy_status = policy_decision.decision.value if policy_decision is not None else None
    policy_reason = policy_decision.reason if policy_decision is not None else None
    gate_id = capability.eval_gate.gate_id if capability.eval_gate is not None else None
    gate_status = _gate_status(capability.eval_gate, eval_gate_status)

    if _global_rollback_active(capability, settings):
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="global_rollback_active",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    if policy_decision is not None and policy_decision.decision == PolicyDecision.DENY:
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="policy_denied",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    if not requested_enabled:
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="flag_disabled",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    if (
        capability.lifecycle_state == CapabilityLifecycle.SCAFFOLD_ONLY
        and config_enabled is True
        and (capability.eval_gate is None or gate_status != capability.eval_gate.required_status)
    ):
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="lifecycle_scaffold_only",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    if capability.lifecycle_state == CapabilityLifecycle.ABSENT:
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="lifecycle_absent",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    if (
        capability.requires_eval_gate
        and capability.eval_gate is not None
        and gate_status != capability.eval_gate.required_status
    ):
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="eval_gate_not_passing",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    if not capability.runtime_selectable or capability.status == CapabilityStatus.SCAFFOLD_ONLY:
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason="capability_not_implemented",
            requested_enabled=requested_enabled,
            default_enabled=capability.default_enabled,
            config_enabled=config_enabled,
            tenant_override=tenant_override,
            gate_id=gate_id,
            gate_status=gate_status,
            policy_decision=policy_status,
            policy_reason=policy_reason,
        )

    return CapabilityResolution(
        capability_id=capability_id,
        enabled=True,
        reason="enabled",
        requested_enabled=requested_enabled,
        default_enabled=capability.default_enabled,
        config_enabled=config_enabled,
        tenant_override=tenant_override,
        gate_id=gate_id,
        gate_status=gate_status,
        policy_decision=policy_status,
        policy_reason=policy_reason,
    )


def _config_enabled(capability: CapabilityDefinition, config: RAGConfig) -> bool | None:
    if capability.config_flag is None:
        return None
    raw_value = getattr(config, capability.config_flag, None)
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, str):
        provider_family = (
            capability.metadata.get("provider_family") if capability.metadata else None
        )
        if provider_family is not None:
            return raw_value.strip().lower() == provider_family
    return None


def _global_rollback_active(capability: CapabilityDefinition, config: RAGConfig) -> bool:
    if not config.rag_feature_rollback_enabled or capability.kind != CapabilityKind.FEATURE:
        return False
    return capability.lifecycle_state in {
        CapabilityLifecycle.SCAFFOLD_ONLY,
        CapabilityLifecycle.IMPLEMENTED_DISABLED,
        CapabilityLifecycle.IMPLEMENTED_GATED,
    }


def _tenant_override(
    capability_id: str,
    tenant_overrides: Mapping[str, bool] | None,
) -> bool | None:
    if tenant_overrides is None or capability_id not in tenant_overrides:
        return None
    return bool(tenant_overrides[capability_id])


def _requested_enabled(
    capability: CapabilityDefinition,
    config_enabled: bool | None,
    tenant_override: bool | None,
) -> bool:
    if tenant_override is not None:
        return tenant_override
    if config_enabled is not None:
        return config_enabled
    return capability.default_enabled


def _gate_status(
    eval_gate: EvaluationGate | None,
    eval_gate_status: Mapping[str, GateStatus | str] | None,
) -> str | None:
    if eval_gate is None:
        return None
    if eval_gate_status is None or eval_gate.gate_id not in eval_gate_status:
        return GateStatus.UNKNOWN.value
    raw_status = eval_gate_status[eval_gate.gate_id]
    if isinstance(raw_status, GateStatus):
        return raw_status.value
    return str(raw_status).strip().lower() or GateStatus.UNKNOWN.value


__all__ = [
    "ADVANCED_CAPABILITY_IDS",
    "CAPABILITY_REGISTRY",
    "CapabilityDefinition",
    "CapabilityKind",
    "CapabilityLifecycle",
    "CapabilityResolution",
    "CapabilityStatus",
    "EvaluationGate",
    "GateStatus",
    "LatencyCostBudget",
    "Maturity",
    "RESEARCH_CAPABILITY_IDS",
    "RiskLevel",
    "TenantSensitivityRule",
    "capability_matrix",
    "eval_gate_status_from_records",
    "resolve_capability",
    "transition_capability_lifecycle",
    "transition_lifecycle_state",
]
