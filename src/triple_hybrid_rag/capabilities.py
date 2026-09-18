"""Capability registry and feature-flag gate resolution.

The registry is intentionally SDK-free and machine-readable. It declares the
metadata needed before advanced RAG features or providers are exposed through
runtime configuration, tenant overrides, or dashboard/API controls.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from importlib import resources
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
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding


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
    @property
    def gate_id(self) -> str: ...

    @property
    def status(self) -> str: ...

    @property
    def completed_at(self) -> str: ...

    @property
    def metrics(self) -> Mapping[str, Any]: ...

    @property
    def metadata(self) -> Mapping[str, Any]: ...


GateEvidenceValue = GateStatus | str | Mapping[str, Any]


_REQUIRED_GATE_METADATA_FIELDS = frozenset(
    {
        "tenant_id",
        "capability_id",
        "config_fingerprint",
        "model_fingerprint",
        "corpus_fingerprint",
        "schema_revision",
        "code_revision",
        "required_metrics",
        "pass_explicit",
        "validation_tier",
        "real_provider_validation",
        "promotion_eligible",
        "controlled_degradation_detected",
        "feature_exercised",
        "threshold_version",
        "metric_thresholds",
    }
)

_LEGACY_GATE_METADATA_ALIASES = {
    "model_fingerprint": "model_id",
    "corpus_fingerprint": "corpus_id",
}

_GATE_THRESHOLD_VERSION = "retrieval_quality.v1"
_CANONICAL_GATE_THRESHOLDS: dict[str, float] = {
    "ndcg": 1.0,
    "mrr": 1.0,
    "recall": 1.0,
}
_REQUIRED_RETRIEVAL_GATE_METRICS = frozenset(_CANONICAL_GATE_THRESHOLDS)
_GRAPH_WRITE_SERIALIZATION_THRESHOLD_VERSION = "graph_write_serialization.v1"
_GRAPH_WRITE_SERIALIZATION_LATENCY_BUDGET_MS = 500
_GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS: dict[str, dict[str, float]] = {
    "serialization_violations": {"max": 0.0},
    "duplicate_effects": {"max": 0.0},
    "tenant_leaks": {"max": 0.0},
    "recovery_failures": {"max": 0.0},
    "provider_calls": {"max": 0.0},
    "p95_latency_ms": {"max": float(_GRAPH_WRITE_SERIALIZATION_LATENCY_BUDGET_MS)},
}
_GRAPH_WRITE_SERIALIZATION_COUNT_METRICS = frozenset(
    {
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
    }
)
_REQUIRED_GRAPH_WRITE_SERIALIZATION_METRICS = frozenset(
    _GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS
)
_CANONICAL_GATE_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "ndcg": ("ndcg", "ndcg@5", "ndcg@10", "ndcg_at_5", "ndcg_at_10"),
    "mrr": ("mrr",),
    "recall": ("recall", "recall@5", "recall@10", "recall_at_5", "recall_at_10"),
}


@dataclass(frozen=True)
class LatencyCostBudget:
    """Runtime budget advertised by a capability."""

    max_latency_ms: int
    cost_tier: str
    max_provider_calls: int = 0

    @property
    def configured(self) -> bool:
        """Return whether this capability advertises a configured runtime budget."""

        return self.cost_tier != "ledger"

    def to_dict(self) -> dict[str, bool | int | str]:
        """Return JSON-compatible budget metadata."""

        return {
            "max_latency_ms": self.max_latency_ms,
            "cost_tier": self.cost_tier,
            "max_provider_calls": self.max_provider_calls,
            "configured": self.configured,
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
            "rollback_state": self.rollback_state.value
            if self.rollback_state is not None
            else None,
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
    "evidence_chain_confidence_computation": _feature(
        "evidence_chain_confidence_computation",
        name="Evidence chain confidence computation",
        config_flag="rag_evidence_chain_confidence_enabled",
        dependencies=("graph_evidence_chain",),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="low", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="confidence_quality",
        rollback_path="Set rag_evidence_chain_confidence_enabled=false and report evidence chains without confidence scoring.",
        dashboard_exposure=False,
        maturity=Maturity.EXPERIMENTAL,
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        source_references=(
            "src/triple_hybrid_rag/graph/evidence_chain.py:compute_evidence_chain_confidence",
            "dashboard/backend/main.py:_analytics_evidence_chain_confidence",
        ),
        owner_contract="Graph analytics owner must supply source-backed evidence-chain confidence acceptance before enabling runtime selection.",
        metadata={
            "safe_default": "disabled",
            "runtime_source": "triple_hybrid_rag.graph.evidence_chain",
        },
        runtime_selectable=False,
    ),
    "adaptive_fusion": _feature(
        "adaptive_fusion",
        name="Adaptive fusion",
        config_flag=None,
        dependencies=("lexical_retrieval", "semantic_retrieval", "graph_retrieval", "rrf_fusion"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="routing_quality",
        rollback_path="Use static RRF fusion weights without adaptive fusion selection.",
        dashboard_exposure=True,
        maturity=Maturity.STABLE,
        source_references=(
            "src/triple_hybrid_rag/retrieval/adaptive_fusion.py:AdaptiveRRFFusion",
            "src/triple_hybrid_rag/retrieval/adaptive_fusion.py:fuse",
            "tests/test_adaptive_fusion.py",
        ),
        owner_contract="Retrieval owner must keep adaptive fusion deterministic and covered by routing regression evidence.",
        metadata={
            "safe_default": "enabled_local_deterministic_features",
            "runtime_source": "triple_hybrid_rag.retrieval.adaptive_fusion",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_adaptive_fusion.py",
            "evidence_file": ".sisyphus/evidence/task-7.1-adaptive-fusion.txt",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        runtime_selectable=True,
    ),
    "adaptive_query_routing": _feature(
        "adaptive_query_routing",
        name="Adaptive query routing",
        config_flag=None,
        dependencies=("query_router", "query_features"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="routing_quality",
        rollback_path="Use the default deterministic retrieval route without adaptive query routing.",
        dashboard_exposure=True,
        maturity=Maturity.STABLE,
        source_references=(
            "src/triple_hybrid_rag/retrieval/query_router.py:QueryRouter",
            "src/triple_hybrid_rag/retrieval/query_router.py:route",
            "src/triple_hybrid_rag/retrieval/query_features.py",
            "tests/test_query_features.py",
        ),
        owner_contract="Retrieval owner must keep query routing deterministic and covered by routing regression evidence.",
        metadata={
            "safe_default": "enabled_local_deterministic_features",
            "runtime_source": "triple_hybrid_rag.retrieval.query_router",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_query_features.py",
            "evidence_file": ".sisyphus/evidence/task-7.2-query-routing.txt",
        },
        lifecycle_state=CapabilityLifecycle.PRODUCTION_READY,
        requires_eval_gate=False,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        runtime_selectable=True,
    ),
    "multimodal_embeddings": _feature(
        "multimodal_embeddings",
        name="Multimodal embeddings",
        config_flag="rag_multimodal_embedding_enabled",
        dependencies=("embedding_provider", "multimodal_embedder"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="embedding_quality",
        rollback_path="Set rag_multimodal_embedding_enabled=false and embed text chunks only.",
        dashboard_exposure=True,
        maturity=Maturity.BETA,
        source_references=(
            "src/triple_hybrid_rag/core/embedder.py:embed_images",
            "src/triple_hybrid_rag/core/embedder.py:embed_mixed",
            "src/triple_hybrid_rag/config.py:rag_multimodal_embedding_enabled",
        ),
        owner_contract="Embedding owner must provide source-backed multimodal embedding acceptance before default runtime use.",
        metadata={
            "safe_default": "disabled",
            "runtime_source": "triple_hybrid_rag.core.embedder",
        },
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_GATED,
        requires_eval_gate=True,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        runtime_selectable=True,
    ),
    "graph_write_serialization": _feature(
        "graph_write_serialization",
        name="Graph write serialization",
        config_flag="rag_graph_write_queue_enabled",
        dependencies=("graph_write_queue",),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="serialization_quality",
        rollback_path="Disable queued writes with the rollback switch; preserve durable queue rows and use a compatible release.",
        dashboard_exposure=True,
        maturity=Maturity.EXPERIMENTAL,
        source_references=(
            "src/triple_hybrid_rag/graph/durable_queue.py:PostgresGraphWriteQueue",
            "src/triple_hybrid_rag/graph/queued_writer.py:handle_graph_write",
            "src/triple_hybrid_rag/graph/write_runtime.py:ensure_graph_write_allowed",
            "database/migrations/V014__graph_write_queue.sql",
            "tests/test_write_queue.py",
        ),
        owner_contract="Graph owner must publish source-backed serialization acceptance before runtime selection.",
        metadata={
            "safe_default": "disabled",
            "runtime_source": "triple_hybrid_rag.graph.durable_queue",
        },
        status=CapabilityStatus.IMPLEMENTED,
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_GATED,
        rollback_state=CapabilityLifecycle.IMPLEMENTED_DISABLED,
        requires_eval_gate=True,
        runtime_selectable=True,
    ),
    "per_triple_provenance": _feature(
        "per_triple_provenance",
        name="Per-triple provenance",
        config_flag=None,
        dependencies=("provenance_store", "graph_evidence_chain"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="provenance_quality",
        rollback_path="Return graph triples without per-triple provenance enrichment.",
        dashboard_exposure=False,
        maturity=Maturity.EXPERIMENTAL,
        source_references=(
            "src/triple_hybrid_rag/provenance.py:ProvenanceRepository",
            "src/triple_hybrid_rag/graph/evidence_chain.py",
            "tests/test_claim_chain_workflows.py",
        ),
        owner_contract="Graph owner must publish provenance acceptance before runtime selection.",
        metadata={
            "safe_default": "disabled",
            "runtime_source": "triple_hybrid_rag.provenance",
        },
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=False,
    ),
    "claim_chains": _feature(
        "claim_chains",
        name="Claim chains",
        config_flag=None,
        dependencies=("claim_chain_store", "provenance_store"),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="claim_chain_quality",
        rollback_path="Disable claim-chain traversal and report individual claims only.",
        dashboard_exposure=False,
        maturity=Maturity.EXPERIMENTAL,
        source_references=(
            "src/triple_hybrid_rag/graph/claim_chains.py",
            "src/triple_hybrid_rag/provenance.py:create_audited_claim_chain",
            "tests/test_claim_chain_workflows.py",
        ),
        owner_contract="Graph owner must publish claim-chain acceptance before runtime selection.",
        metadata={
            "safe_default": "disabled",
            "runtime_source": "triple_hybrid_rag.graph.claim_chains",
        },
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=False,
    ),
    "react_agent_pattern": _feature(
        "react_agent_pattern",
        name="ReAct agent pattern",
        config_flag="rag_agentic_rag_enabled",
        dependencies=("agent_orchestration_loop", "structured_tool_registry"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="agent_pattern_quality",
        rollback_path="Set rag_agentic_rag_enabled=false and use non-agentic retrieval.",
        dashboard_exposure=False,
        maturity=Maturity.EXPERIMENTAL,
        source_references=(
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "src/triple_hybrid_rag/config.py:rag_agentic_rag_enabled",
            "tests/test_tool_registry.py",
        ),
        owner_contract="Agent owner must publish ReAct-loop acceptance before runtime selection.",
        metadata={
            "safe_default": "disabled",
            "runtime_flag": "rag_agentic_rag_enabled",
            "runtime_source": "triple_hybrid_rag.agents.orchestration_loop",
        },
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=False,
    ),
    "structured_tool_registry": _feature(
        "structured_tool_registry",
        name="Structured tool registry",
        config_flag=None,
        dependencies=("tool_registry",),
        risk=RiskLevel.MEDIUM,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="tool_registry_quality",
        rollback_path="Disable structured agent tool registry exposure.",
        dashboard_exposure=False,
        maturity=Maturity.EXPERIMENTAL,
        source_references=(
            "src/triple_hybrid_rag/agents/tool_registry.py:ToolRegistry",
            "src/triple_hybrid_rag/agents/tool_registry.py:ToolSchema",
            "src/triple_hybrid_rag/api/agent_tools.py:build_agent_tools_router",
        ),
        owner_contract="Agent owner must publish structured tool registry acceptance before runtime selection.",
        metadata={
            "safe_default": "disabled",
            "runtime_source": "triple_hybrid_rag.agents.tool_registry",
        },
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=False,
    ),
    "temporal_workflows": _feature(
        "temporal_workflows",
        name="Temporal workflows",
        config_flag="rag_workflow_provider",
        dependencies=("workflow_job_store", "workflow_runner", "temporal_worker"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=500, cost_tier="ledger", max_provider_calls=0),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="workflow_quality",
        rollback_path="Set rag_workflow_provider=db and use database-backed workflow jobs only.",
        dashboard_exposure=False,
        maturity=Maturity.EXPERIMENTAL,
        source_references=(
            "src/triple_hybrid_rag/temporal_worker.py:create_temporal_db_worker",
            "src/triple_hybrid_rag/workflow_controls.py:workflow_backend_status",
            "src/triple_hybrid_rag/config.py:rag_workflow_provider",
        ),
        owner_contract="Workflow owner must publish Temporal backend acceptance before runtime selection.",
        metadata={
            "provider_family": "temporal",
            "safe_default": "disabled",
            "runtime_selector": "rag_workflow_provider=temporal",
            "runtime_source": "triple_hybrid_rag.temporal_worker",
        },
        status=CapabilityStatus.SCAFFOLD_ONLY,
        lifecycle_state=CapabilityLifecycle.SCAFFOLD_ONLY,
        rollback_state=CapabilityLifecycle.ABSENT,
        runtime_selectable=False,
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
            "lifecycle": "implemented_gated",
            "safe_default": "local_no_network_fallback",
            "eval_gate_evidence_status": GateStatus.PASSING.value,
            "eval_gate_evidence_source": "tests/test_query_expansion_hyde_unification.py",
            "evidence_file": ".sisyphus/evidence/task-7.3-query-expansion-hyde.txt",
            "unified_generation_path": "QueryExpander.generate_unified",
            "rollback_metadata": "disable rag_hyde_enabled; unified generator falls back to original query",
        },
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_GATED,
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
        lifecycle_state=CapabilityLifecycle.IMPLEMENTED_GATED,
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
            "safe_default": "disabled_until_explicit_eval_gated_enablement",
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
    "workflow_jobs": _feature(
        "workflow_jobs",
        name="Workflow jobs",
        config_flag=None,
        dependencies=("tenant_policy", "workflow_job_store", "workflow_runner"),
        risk=RiskLevel.HIGH,
        budget=LatencyCostBudget(max_latency_ms=2500, cost_tier="local", max_provider_calls=1),
        sensitivity=LOCAL_ONLY_RULE,
        gate_dimension="durability_quality",
        rollback_path=(
            "Disable durable workflow job endpoints and keep synchronous agent execution paths."
        ),
        metadata={
            "safe_default": "gated_durable_jobs_require_tenant_context",
            "storage_boundary": "workflow_jobs_not_memory_store",
        },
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
    packaged_features = _load_packaged_feature_ledger()
    if packaged_features:
        return packaged_features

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


def _load_packaged_feature_ledger() -> list[dict[str, Any]]:
    try:
        ledger_text = (
            resources.files("triple_hybrid_rag.resources")
            .joinpath("feature_ledger.json")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError):
        return []
    payload: object = json.loads(ledger_text)
    features: object
    if isinstance(payload, list):
        features = payload
    else:
        features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list):
        return []
    return [feature for feature in features if isinstance(feature, dict)]


def _ledger_lifecycle(feature: Mapping[str, Any]) -> CapabilityLifecycle:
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
    "bm25_lexical_backend": "bm25",
    "batch_retrieval_processing": "batch_retrieval",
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
    "self_rag_reflection": "self_rag",
    "splade_sparse_retrieval": "splade",
    "bluesky_jetstream_social_sentiment": "bluesky_jetstream",
    "prediction_markets_integration": "prediction_markets",
    "web_result_fetching_playwright": "web_fetch",
    "web_search_framework": "web_search",
}


_LEDGER_CATEGORY_MODULE_EVIDENCE: dict[str, tuple[str, ...]] = {
    "Retrieval & Search": (
        "src/triple_hybrid_rag/retrieval/service.py",
        "src/triple_hybrid_rag/retrieval/strategies.py",
        "src/triple_hybrid_rag/rag.py",
        "tests/test_retrieval_pipeline.py",
    ),
    "Ingestion & Document Processing": (
        "src/triple_hybrid_rag/ingestion/service.py",
        "src/triple_hybrid_rag/ingestion/pipeline.py",
        "src/triple_hybrid_rag/ingestion/ingest.py",
    ),
    "Graph & Knowledge Representation": (
        "src/triple_hybrid_rag/graph/backends.py",
        "src/triple_hybrid_rag/graph/schema.py",
        "tests/test_graph_backends.py",
    ),
    "Agent Orchestration & Multi-Agent": (
        "src/triple_hybrid_rag/agents/tool_registry.py",
        "src/triple_hybrid_rag/agents/orchestration_loop.py",
        "src/triple_hybrid_rag/workflows.py",
    ),
    "Quantitative & Analytical Layer": (
        "src/triple_hybrid_rag/analytics/__init__.py",
        "dashboard/backend/tests/test_analytics_api.py",
    ),
    "LLM, Model & Provider Infrastructure": (
        "src/triple_hybrid_rag/providers.py",
        "src/triple_hybrid_rag/core/http_client.py",
        "dashboard/backend/tests/test_llm_provider_profiles_api.py",
    ),
    "Memory, Persistence & State": (
        "src/triple_hybrid_rag/memory/base.py",
        "src/triple_hybrid_rag/core/session_manager.py",
    ),
    "Web Search & External Data": (
        "src/triple_hybrid_rag/web_search.py",
        "src/triple_hybrid_rag/web/fetcher.py",
        "tests/contracts/test_web_search_contract.py",
    ),
    "Vault, Export & Knowledge Management": (
        "src/triple_hybrid_rag/export/wiki.py",
        "src/triple_hybrid_rag/export/vault_export.py",
        "src/triple_hybrid_rag/export/vault_lint.py",
    ),
    "API, Dashboard & UI": (
        "dashboard/backend/main.py",
        "dashboard/frontend/src/App.tsx",
    ),
    "Evaluation, Testing & Quality": (
        "src/triple_hybrid_rag/evaluation/harness.py",
        "src/triple_hybrid_rag/governance/eval_gates.py",
    ),
    "Security, Observability & Operations": (
        "src/triple_hybrid_rag/governance/redaction.py",
        "src/triple_hybrid_rag/observability.py",
        "src/triple_hybrid_rag/core/rate_limiter.py",
    ),
    "Configuration & Developer Experience": (
        "src/triple_hybrid_rag/capabilities.py",
        "src/triple_hybrid_rag/config.py",
        "src/triple_hybrid_rag/cli.py",
    ),
    "Cross-Cutting Architectural Patterns": (
        "src/triple_hybrid_rag/pipeline/enhanced_rag.py",
        "src/triple_hybrid_rag/infrastructure/ipc.py",
    ),
}

_LEDGER_TOKEN_MODULE_EVIDENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("lexical", ("src/triple_hybrid_rag/retrieval/stores.py", "tests/test_retrieval_pipeline.py")),
    (
        "semantic",
        ("src/triple_hybrid_rag/core/embedder.py", "src/triple_hybrid_rag/retrieval/stores.py"),
    ),
    (
        "pgvector",
        (
            "src/triple_hybrid_rag/retrieval/stores.py",
            "tests/test_embedding_dimension_compatibility.py",
        ),
    ),
    (
        "graph_retrieval",
        (
            "src/triple_hybrid_rag/graph/sql_fallback.py",
            "src/triple_hybrid_rag/retrieval/service.py",
        ),
    ),
    ("rrf", ("src/triple_hybrid_rag/core/fusion.py", "tests/test_fusion.py")),
    (
        "bm25",
        (
            "src/triple_hybrid_rag/retrieval/query_features.py",
            "src/triple_hybrid_rag/retrieval/stores.py",
        ),
    ),
    ("adaptive_fusion", ("src/triple_hybrid_rag/retrieval/adaptive_fusion.py",)),
    ("adaptive_query", ("src/triple_hybrid_rag/retrieval/query_router.py",)),
    ("query_expansion", ("src/triple_hybrid_rag/retrieval/query_expansion.py",)),
    ("hyde", ("src/triple_hybrid_rag/retrieval/hyde.py", "tests/test_retrieval_enhancements.py")),
    ("splade", ("src/triple_hybrid_rag/retrieval/splade.py",)),
    (
        "rerank",
        (
            "src/triple_hybrid_rag/retrieval/multi_stage_rerank.py",
            "src/triple_hybrid_rag/core/reranker.py",
        ),
    ),
    ("self_rag", ("src/triple_hybrid_rag/retrieval/self_rag.py",)),
    ("corrective", ("src/triple_hybrid_rag/retrieval/corrective_rag.py",)),
    ("agentic_rag", ("src/triple_hybrid_rag/retrieval/agentic_rag.py",)),
    ("diversity", ("src/triple_hybrid_rag/retrieval/diversity.py",)),
    (
        "context_compression",
        (
            "src/triple_hybrid_rag/retrieval/context_compression.py",
            "tests/test_context_compression.py",
        ),
    ),
    (
        "batch_retrieval",
        ("src/triple_hybrid_rag/retrieval/batch.py", "tests/test_batch_retrieval.py"),
    ),
    ("retrieval_caching", ("src/triple_hybrid_rag/retrieval/caching.py",)),
    (
        "observability_in_retrieval",
        (
            "src/triple_hybrid_rag/retrieval/observability.py",
            "tests/test_retrieval_observability_export.py",
        ),
    ),
    (
        "context_packing",
        ("src/triple_hybrid_rag/retrieval/context_packing.py", "tests/test_context_packing.py"),
    ),
    (
        "hierarchical",
        (
            "src/triple_hybrid_rag/retrieval/hierarchical.py",
            "src/triple_hybrid_rag/core/chunker.py",
        ),
    ),
    ("parent_child", ("src/triple_hybrid_rag/core/chunker.py",)),
    ("receipts", ("src/triple_hybrid_rag/ingestion/service.py",)),
    (
        "ocr",
        ("src/triple_hybrid_rag/ingestion/ocr.py", "src/triple_hybrid_rag/core/local_vrag_ocr.py"),
    ),
    (
        "multimodal",
        ("src/triple_hybrid_rag/retrieval/multimodal.py", "tests/test_p6_multimodal_agentic.py"),
    ),
    (
        "embedding",
        ("src/triple_hybrid_rag/core/embedder.py", "src/triple_hybrid_rag/core/embedding_cache.py"),
    ),
    ("matryoshka", ("src/triple_hybrid_rag/core/embedder.py",)),
    ("pipelined_ingestion", ("src/triple_hybrid_rag/ingestion/pipeline.py",)),
    ("retry", ("src/triple_hybrid_rag/ingestion/pipeline.py",)),
    ("dedup", ("src/triple_hybrid_rag/ingestion/dedup.py", "tests/test_dedup_tiers.py")),
    ("table", ("src/triple_hybrid_rag/ingestion/table_aware.py",)),
    (
        "code_aware",
        (
            "src/triple_hybrid_rag/ingestion/code_aware.py",
            "tests/test_code_retrieval_provenance.py",
        ),
    ),
    (
        "obsidian",
        (
            "src/triple_hybrid_rag/ingestion/obsidian.py",
            "src/triple_hybrid_rag/ingestion/obsidian_sync.py",
        ),
    ),
    (
        "feed_ingestion",
        (
            "src/triple_hybrid_rag/ingestion/feed_ingestion.py",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py",
        ),
    ),
    (
        "pdf",
        ("src/triple_hybrid_rag/ingestion/loaders.py", "src/triple_hybrid_rag/ingestion/layout.py"),
    ),
    ("postgres_sql_graph", ("src/triple_hybrid_rag/graph/sql_fallback.py",)),
    ("puppygraph", ("src/triple_hybrid_rag/graph/puppygraph.py", "tests/test_puppygraph.py")),
    ("neo4j", ("src/triple_hybrid_rag/graph/neo4j_adapter.py", "tests/test_neo4j_adapter.py")),
    ("tigergraph", ("src/triple_hybrid_rag/graph/tigergraph.py", "tests/test_tigergraph.py")),
    (
        "write_serialization",
        ("src/triple_hybrid_rag/graph/write_queue.py", "tests/test_write_queue.py"),
    ),
    (
        "triple_provenance",
        ("src/triple_hybrid_rag/provenance.py", "src/triple_hybrid_rag/graph/evidence_chain.py"),
    ),
    ("networkx", ("src/triple_hybrid_rag/graph/networkx_traversal.py",)),
    ("entity_extraction", ("src/triple_hybrid_rag/core/entity_extractor.py",)),
    ("ontology", ("src/triple_hybrid_rag/graph/ontology_suggestions.py",)),
    (
        "promotion",
        ("src/triple_hybrid_rag/graph/fact_promotion.py", "tests/test_graph_fact_promotion.py"),
    ),
    (
        "blind_voting",
        ("src/triple_hybrid_rag/graph/blind_voting.py", "src/triple_hybrid_rag/graph/voting.py"),
    ),
    ("cascade", ("src/triple_hybrid_rag/graph/cascade_reeval.py", "tests/test_cascade_reeval.py")),
    ("bi_temporal", ("src/triple_hybrid_rag/graph/schema.py", "tests/test_bitemporal.py")),
    ("temporal_decay", ("src/triple_hybrid_rag/graph/temporal_decay.py",)),
    ("event_sourced", ("src/triple_hybrid_rag/graph/event_sourcing.py",)),
    ("contradiction", ("src/triple_hybrid_rag/graph/contradiction_detection.py",)),
    (
        "claim_chains",
        ("src/triple_hybrid_rag/graph/claim_chains.py", "tests/test_claim_chain_workflows.py"),
    ),
    ("investigation", ("src/triple_hybrid_rag/graph/investigation_queue.py",)),
    ("importance", ("src/triple_hybrid_rag/graph/importance.py",)),
    ("credibility", ("src/triple_hybrid_rag/graph/credibility.py",)),
    (
        "5_layer",
        ("src/triple_hybrid_rag/graph/schema.py", "src/triple_hybrid_rag/graph/tigergraph.py"),
    ),
    (
        "granger",
        (
            "src/triple_hybrid_rag/graph/granger_causality.py",
            "src/triple_hybrid_rag/analytics/time_series.py",
        ),
    ),
    ("react", ("src/triple_hybrid_rag/agents/orchestration_loop.py",)),
    (
        "langgraph",
        (
            "src/triple_hybrid_rag/workflows.py",
            "src/triple_hybrid_rag/retrieval/agentic_rag_checkpointing.py",
        ),
    ),
    ("tool_registry", ("src/triple_hybrid_rag/agents/tool_registry.py",)),
    ("adversarial", ("src/triple_hybrid_rag/agents/adversarial.py",)),
    ("bias", ("src/triple_hybrid_rag/agents/bias_system.py",)),
    ("contrarian", ("src/triple_hybrid_rag/agents/adversarial.py",)),
    ("budget", ("src/triple_hybrid_rag/agents/budget_enforcer.py",)),
    ("workforce", ("src/triple_hybrid_rag/agents/workforce.py",)),
    ("human", ("src/triple_hybrid_rag/agents/orchestration_loop.py",)),
    ("dual_platform", ("src/triple_hybrid_rag/agents/dual_platform.py",)),
    (
        "monte_carlo",
        (
            "src/triple_hybrid_rag/analytics/monte_carlo.py",
            "src/triple_hybrid_rag/analytics/monte_carlo_enhanced.py",
        ),
    ),
    ("bayesian", ("src/triple_hybrid_rag/analytics/bayesian.py",)),
    ("network_centrality", ("src/triple_hybrid_rag/analytics/network_analytics.py",)),
    ("extreme_value", ("src/triple_hybrid_rag/analytics/evt.py",)),
    ("markov", ("src/triple_hybrid_rag/analytics/hmm.py",)),
    ("information_theory", ("src/triple_hybrid_rag/analytics/information_theory.py",)),
    ("copula", ("src/triple_hybrid_rag/analytics/copula.py",)),
    ("game_theory", ("src/triple_hybrid_rag/analytics/game_theory.py",)),
    ("evidence_chain", ("src/triple_hybrid_rag/graph/evidence_chain_confidence.py",)),
    ("brier", ("src/triple_hybrid_rag/evaluation/brier_calibration.py",)),
    (
        "local_vrag",
        (
            "src/triple_hybrid_rag/core/local_vrag_embedder.py",
            "src/triple_hybrid_rag/core/local_vrag_reranker.py",
        ),
    ),
    ("jina_embedding", ("src/triple_hybrid_rag/core/jina_embedder.py",)),
    ("jina_reranker", ("src/triple_hybrid_rag/core/jina_reranker.py",)),
    ("openai_compatible", ("src/triple_hybrid_rag/providers.py",)),
    ("ollama", ("src/triple_hybrid_rag/core/ollama_adapter.py",)),
    ("http_inference", ("src/triple_hybrid_rag/core/http_client.py",)),
    ("readiness", ("src/triple_hybrid_rag/providers.py",)),
    ("variant", ("src/triple_hybrid_rag/core/model_swap.py",)),
    ("runtime_db_overlay", ("src/triple_hybrid_rag/governance/config_governance.py",)),
    (
        "admin_model",
        (
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_admin_models_api.py",
        ),
    ),
    ("grammar", ("src/triple_hybrid_rag/core/structured_output.py",)),
    ("cost", ("src/triple_hybrid_rag/core/cost_router.py",)),
    (
        "streaming",
        ("dashboard/frontend/src/components/BidirectionalChat.tsx", "dashboard/backend/main.py"),
    ),
    ("postgres_backed_memory", ("src/triple_hybrid_rag/memory/base.py",)),
    ("graphiti", ("src/triple_hybrid_rag/memory_graphiti.py", "tests/test_graphiti_memory.py")),
    ("mem0", ("src/triple_hybrid_rag/memory_mem0.py", "tests/test_mem0_memory.py")),
    (
        "session_state",
        ("src/triple_hybrid_rag/core/session_manager.py", "dashboard/backend/session_store.py"),
    ),
    ("zep", ("src/triple_hybrid_rag/memory/zep_adapter.py",)),
    ("selective_forgetting", ("src/triple_hybrid_rag/memory/selective_forgetting.py",)),
    ("index_md", ("src/triple_hybrid_rag/export/index_log.py",)),
    ("web_search_framework", ("src/triple_hybrid_rag/web_search.py", "tests/test_web_search.py")),
    ("searxng", ("src/triple_hybrid_rag/web_search.py", "tests/test_searxng_search.py")),
    ("brave", ("src/triple_hybrid_rag/web_search.py", "tests/test_brave_search.py")),
    ("exa", ("src/triple_hybrid_rag/web_search.py", "tests/test_exa_search.py")),
    ("ssrf", ("src/triple_hybrid_rag/web/fetcher.py", "tests/test_web_search_security.py")),
    ("web_result_fetching", ("src/triple_hybrid_rag/web/fetcher.py", "tests/test_web_fetcher.py")),
    ("gdelt", ("src/triple_hybrid_rag/ingestion/gdelt.py", "tests/test_gdelt.py")),
    ("rss", ("src/triple_hybrid_rag/ingestion/feed_ingestion.py",)),
    (
        "bluesky",
        ("src/triple_hybrid_rag/web/bluesky_jetstream.py", "tests/test_bluesky_jetstream.py"),
    ),
    (
        "prediction_markets",
        ("src/triple_hybrid_rag/web/prediction_markets.py", "tests/test_prediction_markets.py"),
    ),
    ("changedetection", ("src/triple_hybrid_rag/web/institutional_monitor.py",)),
    ("wiki", ("src/triple_hybrid_rag/export/wiki.py", "tests/test_governance_cli_export_wiki.py")),
    (
        "vault",
        (
            "src/triple_hybrid_rag/export/vault_export.py",
            "src/triple_hybrid_rag/export/vault_governance.py",
        ),
    ),
    ("file_answer", ("src/triple_hybrid_rag/ingestion/answer_to_corpus.py",)),
    (
        "rag_studio",
        (
            "dashboard/frontend/src/components/RagStudio.tsx",
            "dashboard/backend/tests/test_dashboard_rag_studio_api.py",
        ),
    ),
    (
        "mcp",
        (
            "src/triple_hybrid_rag/mcp_adapter.py",
            "src/triple_hybrid_rag/mcp_contract.py",
            "tests/test_mcp_adapter.py",
        ),
    ),
    (
        "governance_cli",
        ("src/triple_hybrid_rag/cli.py", "src/triple_hybrid_rag/governance/framework.py"),
    ),
    ("htmx", ("dashboard/frontend/src/components/HTMXDashboard.tsx",)),
    ("https", ("dashboard/backend/main.py",)),
    (
        "wizard",
        (
            "dashboard/frontend/src/components/WizardFlow.tsx",
            "dashboard/backend/tests/test_pipeline_wizard_actions.py",
        ),
    ),
    (
        "history",
        (
            "dashboard/frontend/src/components/HistoryPanel.tsx",
            "dashboard/backend/tests/test_session_state.py",
        ),
    ),
    (
        "flow_editor",
        (
            "dashboard/frontend/src/components/PipelineFlowEditor.tsx",
            "src/triple_hybrid_rag/pipeline/builder.py",
        ),
    ),
    ("bidirectional_chat", ("dashboard/frontend/src/components/BidirectionalChat.tsx",)),
    (
        "prometheus",
        (
            "src/triple_hybrid_rag/prometheus_metrics.py",
            "dashboard/frontend/src/components/MetricsDashboard.tsx",
        ),
    ),
    ("gpu", ("dashboard/frontend/src/components/GPUTelemetry.tsx",)),
    (
        "evaluation_framework",
        ("src/triple_hybrid_rag/evaluation/harness.py", "tests/test_evaluation_harness.py"),
    ),
    (
        "eval_gate",
        (
            "src/triple_hybrid_rag/governance/eval_gates.py",
            "src/triple_hybrid_rag/evaluation/harness.py",
        ),
    ),
    ("vcr", ("tests/test_vcr_record_provider_calls.py", "tests/cassettes/record_modes.md")),
    ("parity", ("tests/test_database_migrations.py",)),
    ("tool_validation", ("src/triple_hybrid_rag/tool_validator.py",)),
    ("end_to_end", ("scripts/run_test_group.py",)),
    (
        "tenant_isolation",
        ("src/triple_hybrid_rag/tenant.py", "dashboard/backend/tests/test_tenant_routes.py"),
    ),
    ("provider_endpoint_security", ("tests/test_provider_endpoint_security.py",)),
    (
        "secret_redaction",
        ("src/triple_hybrid_rag/governance/redaction.py", "tests/test_observability_redaction.py"),
    ),
    ("observability_otel", ("src/triple_hybrid_rag/observability.py",)),
    ("langfuse", ("src/triple_hybrid_rag/observability.py", "tests/test_langfuse_export.py")),
    (
        "query_traces",
        (
            "src/triple_hybrid_rag/citations.py",
            "dashboard/frontend/src/components/TraceDetailPanel.tsx",
        ),
    ),
    ("feedback", ("dashboard/backend/tests/test_api_contracts.py",)),
    ("rate_limiting", ("src/triple_hybrid_rag/core/rate_limiter.py", "tests/test_rate_limiter.py")),
    (
        "request_id",
        ("dashboard/backend/auth_middleware.py", "dashboard/backend/tests/test_middleware.py"),
    ),
    ("workflow_jobs", ("src/triple_hybrid_rag/workflows.py", "tests/test_workflow_jobs.py")),
    (
        "temporal_workflows",
        ("src/triple_hybrid_rag/workflows.py", "tests/test_temporal_workflows.py"),
    ),
    ("docker_runtime", ("src/triple_hybrid_rag/infrastructure/docker_runtime.py",)),
    (
        "capability_registry",
        ("src/triple_hybrid_rag/capabilities.py", "tests/test_capability_registry.py"),
    ),
    ("config_migration", ("src/triple_hybrid_rag/config.py",)),
    (
        "runtime_config",
        (
            "src/triple_hybrid_rag/governance/config_governance.py",
            "tests/test_config_governance.py",
        ),
    ),
    ("toml", ("src/triple_hybrid_rag/config.py",)),
    ("openapi", ("dashboard/backend/main.py", "dashboard/backend/tests/test_api_contracts.py")),
    ("cli_thr", ("src/triple_hybrid_rag/cli.py",)),
    ("hermes", ("skills/triple-hybrid-rag/SKILL.md",)),
    ("pluggable_strategy", ("src/triple_hybrid_rag/retrieval/strategies.py",)),
    ("keep_both", ("src/triple_hybrid_rag/graph/blind_voting.py",)),
    ("dual_db", ("src/triple_hybrid_rag/infrastructure/docker_runtime.py",)),
    (
        "continuous_loop",
        (
            "src/triple_hybrid_rag/core/loop_manager.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
        ),
    ),
    ("ipc", ("src/triple_hybrid_rag/infrastructure/ipc.py",)),
    ("dynamic_centrality", ("src/triple_hybrid_rag/analytics/network_analytics.py",)),
    ("symbiotic", ("src/triple_hybrid_rag/integration/project_oracle.py",)),
    ("filing_answers", ("src/triple_hybrid_rag/ingestion/answer_to_corpus.py",)),
)

_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE = (
    "src/triple_hybrid_rag/cli.py",
    "dashboard/backend/main.py",
    "dashboard/frontend/src/components/RagStudio.tsx",
    "dashboard/frontend/src/components/QueryInterface.tsx",
    "dashboard/frontend/src/hooks/useApi.ts",
    "tests/test_cli_compatibility.py",
    "tests/test_retrieval_pipeline.py",
)

_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE = (
    "src/triple_hybrid_rag/cli.py",
    "dashboard/backend/main.py",
    "dashboard/frontend/src/components/FileUpload.tsx",
    "dashboard/frontend/src/components/WizardFlow.tsx",
    "dashboard/frontend/src/hooks/useApi.ts",
    "tests/test_cli_compatibility.py",
    "tests/test_unified_ingestion_service.py",
    "tests/test_canonical_ingestion_durability.py",
)

_LEDGER_EXPLICIT_MODULE_EVIDENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "lexical_retrieval_postgres_fts",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/stores.py",
        ),
    ),
    (
        "semantic_retrieval_pgvector_hnsw",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/embedder.py",
            "src/triple_hybrid_rag/retrieval/stores.py",
            "tests/test_embedding_dimension_compatibility.py",
        ),
    ),
    (
        "graph_retrieval_sql_cte",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/graph/sql_fallback.py",
            "dashboard/frontend/src/components/GraphPathSummary.tsx",
        ),
    ),
    (
        "rrf_fusion",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/fusion.py",
            "tests/test_fusion.py",
        ),
    ),
    (
        "bm25",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/stores.py",
            "tests/test_bm25_backend.py",
        ),
    ),
    (
        "adaptive_fusion",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/adaptive_fusion.py",
            "tests/test_adaptive_fusion.py",
        ),
    ),
    (
        "adaptive_query_routing",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/query_router.py",
            "src/triple_hybrid_rag/retrieval/query_features.py",
            "tests/test_query_features.py",
        ),
    ),
    (
        "query_expansion",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/query_expansion.py",
            "tests/test_query_expansion_hyde_unification.py",
        ),
    ),
    (
        "hyde",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/hyde.py",
            "tests/test_query_expansion_hyde_unification.py",
            "tests/test_retrieval_enhancements.py",
        ),
    ),
    (
        "splade",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/splade.py",
            "tests/test_splade.py",
        ),
    ),
    (
        "multi_stage_rerank",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/reranker.py",
            "src/triple_hybrid_rag/retrieval/multi_stage_rerank.py",
            "tests/test_multi_stage_rerank.py",
        ),
    ),
    (
        "staged_reranking_contracts",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/reranker.py",
            "src/triple_hybrid_rag/retrieval/multi_stage_rerank.py",
            "tests/test_multi_stage_rerank.py",
        ),
    ),
    (
        "self_rag",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/self_rag.py",
            "tests/test_self_rag.py",
        ),
    ),
    (
        "corrective_rag",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/corrective_rag.py",
            "tests/test_corrective_rag.py",
        ),
    ),
    (
        "agentic_rag",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/agentic_rag.py",
            "src/triple_hybrid_rag/retrieval/agentic_rag_checkpointing.py",
            "tests/test_agentic_rag.py",
            "tests/test_agentic_rag_sandbox.py",
        ),
    ),
    (
        "diversity_optimization",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/diversity.py",
            "tests/test_diversity.py",
        ),
    ),
    (
        "context_compression",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/context_compression.py",
            "tests/test_context_compression.py",
        ),
    ),
    (
        "batch_retrieval",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/batch.py",
            "tests/test_batch_retrieval.py",
        ),
    ),
    (
        "retrieval_caching",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/caching.py",
            "src/triple_hybrid_rag/retrieval/service.py",
            "tests/test_canonical_cache_contract.py",
            "tests/test_unified_retrieval_service.py",
            "tests/test_canonical_retrieval_live.py",
        ),
    ),
    (
        "observability_in_retrieval",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/observability.py",
            "tests/test_retrieval_observability_export.py",
        ),
    ),
    (
        "context_packing",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/retrieval/context_packing.py",
            "tests/test_context_packing.py",
        ),
    ),
    (
        "hierarchical_retrieval",
        (
            *_LEDGER_RETRIEVAL_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/chunker.py",
            "src/triple_hybrid_rag/retrieval/hierarchical.py",
            "tests/test_hierarchical_graph.py",
        ),
    ),
    (
        "hierarchical_parent_child_chunking",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/chunker.py",
            "src/triple_hybrid_rag/ingestion/service.py",
            "tests/test_provenance_live.py",
        ),
    ),
    (
        "semantic_boundary_planning",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/semantic_boundary_planner.py",
            "tests/test_semantic_boundary_planner.py",
        ),
    ),
    (
        "document_receipts_plus_idempotency",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/service.py",
            "src/triple_hybrid_rag/ingestion/ingest.py",
            "tests/test_provenance_live.py",
        ),
    ),
    (
        "ocr_gundam_tiling",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/local_vrag_ocr.py",
            "src/triple_hybrid_rag/ingestion/ocr.py",
            "tests/test_ocr_processor.py",
        ),
    ),
    (
        "ocr_backend_switching",
        (
            "src/triple_hybrid_rag/cli.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/FileUpload.tsx",
            "dashboard/frontend/src/hooks/useApi.ts",
            "src/triple_hybrid_rag/ingestion/ingest.py",
            "src/triple_hybrid_rag/ingestion/ocr.py",
            "tests/test_ocr_backends.py",
            "tests/test_ocr_mode.py",
            "tests/test_ocr_processor.py",
        ),
    ),
    (
        "multimodal_embeddings",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/embedder.py",
            "src/triple_hybrid_rag/core/local_vrag_embedder.py",
            "tests/test_p6_multimodal_agentic.py",
        ),
    ),
    (
        "batch_embeddings",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/embedder.py",
            "src/triple_hybrid_rag/core/jina_embedder.py",
            "src/triple_hybrid_rag/core/local_vrag_embedder.py",
            "tests/test_batch_embeddings.py",
        ),
    ),
    (
        "embedding_cache",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/embedding_cache.py",
            "tests/test_embedding_cache.py",
            "tests/test_l2_cache.py",
        ),
    ),
    (
        "matryoshka_embedding_truncation",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/core/embedder.py",
            "src/triple_hybrid_rag/core/jina_embedder.py",
            "tests/test_embedding_dimension_compatibility.py",
        ),
    ),
    (
        "pipelined_ingestion",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/pipeline.py",
        ),
    ),
    (
        "retry_logic_tenacity",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/service.py",
            "tests/test_ingestion_retries.py",
            "tests/test_ingestion_db_retry.py",
        ),
    ),
    (
        "3_tier_deduplication",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/dedup.py",
            "tests/test_dedup_tiers.py",
        ),
    ),
    (
        "ocr_quality_validation",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/ocr.py",
            "tests/test_ocr_backends.py",
        ),
    ),
    (
        "table_aware_ingestion",
        (
            "src/triple_hybrid_rag/ingestion/service.py",
            "src/triple_hybrid_rag/ingestion/table_aware.py",
            "tests/test_table_aware_ingestion.py",
            "tests/test_table_aware_canonical_ingestion.py",
        ),
    ),
    (
        "code_aware_ingestion",
        (
            "src/triple_hybrid_rag/cli.py",
            "src/triple_hybrid_rag/ingestion/code_aware.py",
            "src/triple_hybrid_rag/retrieval/service.py",
            "tests/test_code_ingestion.py",
            "tests/test_code_ingestion_contract.py",
            "tests/test_code_retrieval_provenance.py",
        ),
    ),
    (
        "obsidian_vault_ingestion",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/obsidian.py",
            "src/triple_hybrid_rag/ingestion/obsidian_sync.py",
            "dashboard/frontend/src/components/ObsidianVaultManager.tsx",
            "tests/test_obsidian_parser.py",
            "tests/test_obsidian_sync.py",
            "tests/test_obsidian_security.py",
        ),
    ),
    (
        "feed_ingestion_rss_gdelt",
        (
            "src/triple_hybrid_rag/cli.py",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py",
            "src/triple_hybrid_rag/ingestion/feed_ingestion.py",
            "src/triple_hybrid_rag/ingestion/gdelt.py",
            "tests/test_cli_compatibility.py",
            "tests/test_feed_coordinator.py",
            "tests/test_feed_ingestion.py",
            "tests/test_gdelt.py",
            "tests/test_provenance_live.py",
        ),
    ),
    (
        "pdf_rendering_with_ocr_fallback",
        (
            *_LEDGER_INGESTION_FLOW_INTERFACE_EVIDENCE,
            "src/triple_hybrid_rag/ingestion/layout.py",
            "src/triple_hybrid_rag/ingestion/loaders.py",
            "src/triple_hybrid_rag/ingestion/ocr.py",
            "tests/test_layout_aware_ingestion.py",
            "tests/test_pdf_ocr_threshold.py",
        ),
    ),
    (
        "governance_cli_v1",
        (
            "src/triple_hybrid_rag/cli.py",
            "src/triple_hybrid_rag/governance/framework.py",
            "src/triple_hybrid_rag/governance/graph_check.py",
            "src/triple_hybrid_rag/governance/provenance_check.py",
            "src/triple_hybrid_rag/governance/read_only_db.py",
            "src/triple_hybrid_rag/governance/schema.py",
            "src/triple_hybrid_rag/governance/rendering.py",
            "tests/test_governance_cli_contract.py",
            "tests/test_governance_cli_doctor_lint.py",
            "tests/test_governance_cli_eval_claims.py",
            "tests/test_governance_cli_export_wiki.py",
            "tests/test_governance_cli_graph_provenance.py",
            "tests/test_governance_cli_no_mutation.py",
        ),
    ),
    (
        "evaluation_framework",
        (
            "src/triple_hybrid_rag/evaluation/harness.py",
            "src/triple_hybrid_rag/evaluation/runtime_runner.py",
            "src/triple_hybrid_rag/evaluation/metrics.py",
            "src/triple_hybrid_rag/evaluation/judge.py",
            "scripts/run_eval_suite.py",
            "tests/test_evaluation_harness.py",
            "tests/test_evaluation_framework.py",
        ),
    ),
    (
        "eval_gate_system",
        (
            "src/triple_hybrid_rag/evaluation/gate_binding.py",
            "src/triple_hybrid_rag/evaluation/harness.py",
            "src/triple_hybrid_rag/governance/eval_gates.py",
            "tests/test_evaluation_harness.py",
            "tests/test_evaluation_gate_repository_live.py",
            "tests/test_governance_cli_eval_claims.py",
        ),
    ),
    (
        "vcr_cassette_testing",
        (
            "src/triple_hybrid_rag/testing/cassettes.py",
            "src/triple_hybrid_rag/cli_quality.py",
            "tests/cassettes/cassette_policy.py",
            "tests/cassettes/conftest.py",
            "tests/cassettes/record_modes.md",
            "tests/cassettes/test_cassette_policy.py",
            "tests/test_quality_cli.py",
            "tests/test_vcr_pytest_options.py",
            "tests/test_vcr_record_provider_calls.py",
        ),
    ),
    (
        "parity_migration_testing",
        (
            "src/triple_hybrid_rag/testing/parity.py",
            "src/triple_hybrid_rag/cli_quality.py",
            "tests/parity/framework.py",
            "tests/parity/test_no_regression.py",
            "tests/test_quality_cli.py",
            "tests/test_parity_framework.py",
            "tests/test_database_migrations.py",
            "tests/test_migration_runner_live.py",
        ),
    ),
    (
        "tool_validation_harness",
        (
            "src/triple_hybrid_rag/tool_validator.py",
            "tests/test_tool_validator.py",
        ),
    ),
    (
        "capability_registry",
        (
            "src/triple_hybrid_rag/capabilities.py",
            "src/triple_hybrid_rag/resources/feature_ledger.json",
            "src/triple_hybrid_rag/resources/feature_implementation_matrix.json",
            "tests/test_capability_registry.py",
            "tests/test_governance_cli_doctor_lint.py",
        ),
    ),
    (
        "config_migration_for_legacy_keys",
        (
            "src/triple_hybrid_rag/config.py",
            "tests/test_config_migration.py",
            "tests/test_toml_config.py",
        ),
    ),
    (
        "runtime_config_overrides",
        (
            "src/triple_hybrid_rag/config.py",
            "src/triple_hybrid_rag/core/runtime_audit.py",
            "src/triple_hybrid_rag/governance/config_governance.py",
            "tests/test_config_governance.py",
            "tests/test_runtime_config_audit.py",
        ),
    ),
    (
        "config_file_toml_alternative",
        (
            "src/triple_hybrid_rag/config.py",
            "tests/test_toml_config.py",
        ),
    ),
    (
        "fastapi_openapi_docs",
        (
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_api_contracts.py",
            "scripts/export_openapi.py",
            "tests/test_docs_consistency.py",
        ),
    ),
    (
        "cli_thr",
        (
            "src/triple_hybrid_rag/cli.py",
            "tests/test_cli_compatibility.py",
            "tests/test_governance_cli_contract.py",
        ),
    ),
    (
        "hermes_compatible_agent_skill",
        (
            "skills/triple-hybrid-rag/SKILL.md",
            "src/triple_hybrid_rag/agent_skill.py",
            "src/triple_hybrid_rag/cli.py",
            "tests/test_agent_skill.py",
            "tests/test_installed_wheel_live.py",
        ),
    ),
    (
        "postgres_backed_memory",
        (
            "src/triple_hybrid_rag/memory/base.py",
            "src/triple_hybrid_rag/memory/types.py",
            "src/triple_hybrid_rag/api/memory.py",
            "dashboard/backend/main.py",
            "tests/test_memory_api.py",
        ),
    ),
    (
        "graphiti_memory",
        (
            "src/triple_hybrid_rag/memory/base.py",
            "src/triple_hybrid_rag/memory/__init__.py",
            "src/triple_hybrid_rag/memory_graphiti.py",
            "src/triple_hybrid_rag/api/memory.py",
            "dashboard/backend/main.py",
            "tests/test_graphiti_memory.py",
            "tests/test_memory_api.py",
        ),
    ),
    (
        "mem0_memory",
        (
            "src/triple_hybrid_rag/memory/base.py",
            "src/triple_hybrid_rag/memory/__init__.py",
            "src/triple_hybrid_rag/memory_mem0.py",
            "src/triple_hybrid_rag/api/memory.py",
            "dashboard/backend/main.py",
            "tests/test_mem0_memory.py",
            "tests/test_memory_api.py",
        ),
    ),
    (
        "session_state_sqlite_supabase",
        (
            "src/triple_hybrid_rag/session_backends.py",
            "dashboard/backend/main.py",
            "dashboard/backend/session_store.py",
            "tests/test_session_backends.py",
            "dashboard/backend/tests/test_session_state.py",
        ),
    ),
    (
        "general_markdown_vault_export",
        (
            "src/triple_hybrid_rag/cli_vault.py",
            "src/triple_hybrid_rag/export/vault_export.py",
            "src/triple_hybrid_rag/export/wiki.py",
            "tests/test_vault_cli.py",
            "tests/test_vault_export.py",
            "tests/test_provenance_live.py",
        ),
    ),
    (
        "vault_linting",
        (
            "src/triple_hybrid_rag/cli_vault.py",
            "src/triple_hybrid_rag/export/vault_lint.py",
            "tests/test_vault_cli.py",
            "tests/test_vault_export.py",
        ),
    ),
    (
        "file_answer_to_vault",
        (
            "src/triple_hybrid_rag/cli_vault.py",
            "src/triple_hybrid_rag/export/vault_export.py",
            "src/triple_hybrid_rag/ingestion/answer_to_corpus.py",
            "tests/test_vault_cli.py",
            "tests/test_vault_export.py",
            "tests/test_provenance_live.py",
        ),
    ),
    (
        "filing_answers_back_into_corpus",
        (
            "src/triple_hybrid_rag/api/answer_filing.py",
            "src/triple_hybrid_rag/ingestion/answer_to_corpus.py",
            "dashboard/backend/tests/test_answer_filing_mount.py",
            "tests/test_answer_to_corpus.py",
            "tests/test_provenance_live.py",
        ),
    ),
)


# Reconciled by source inspection for the completion matrix. These references are
# concrete modules, routes, components, or focused tests for the named capability;
# they do not change lifecycle or validation state.
_LEDGER_RECONCILED_MODULE_EVIDENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "postgres_sql_graph_store",
        (
            "src/triple_hybrid_rag/graph/sql_fallback.py",
            "src/triple_hybrid_rag/graph/backends.py",
            "src/triple_hybrid_rag/graph/schema.py",
            "tests/test_sql_graph_fallback.py",
            "tests/test_graph_backends.py",
        ),
    ),
    (
        "puppygraph_client",
        (
            "src/triple_hybrid_rag/graph/puppygraph.py",
            "src/triple_hybrid_rag/graph/backends.py",
            "src/triple_hybrid_rag/graph/schema.py",
            "tests/test_puppygraph.py",
            "tests/test_graph_backends.py",
        ),
    ),
    (
        "neo4j_adapter",
        (
            "src/triple_hybrid_rag/graph/neo4j_adapter.py",
            "src/triple_hybrid_rag/graph/backends.py",
            "src/triple_hybrid_rag/graph/schema.py",
            "tests/test_neo4j_adapter.py",
            "tests/contracts/test_neo4j_graph_store_contract.py",
        ),
    ),
    (
        "tigergraph_integration",
        (
            "src/triple_hybrid_rag/graph/tigergraph.py",
            "src/triple_hybrid_rag/graph/backends.py",
            "src/triple_hybrid_rag/graph/schema.py",
            "tests/test_tigergraph.py",
            "tests/test_graph_backends.py",
        ),
    ),
    (
        "graph_write_serialization",
        (
            "src/triple_hybrid_rag/graph/write_queue.py",
            "tests/test_write_queue.py",
        ),
    ),
    (
        "per_triple_provenance",
        (
            "src/triple_hybrid_rag/graph/evidence_chain.py",
            "src/triple_hybrid_rag/provenance.py",
            "tests/test_claim_chain_workflows.py",
        ),
    ),
    (
        "sql_fallback_adapter",
        (
            "src/triple_hybrid_rag/graph/backends.py",
            "src/triple_hybrid_rag/graph/sql_fallback.py",
            "tests/test_sql_graph_fallback.py",
            "tests/test_graph_backends.py",
        ),
    ),
    (
        "networkx_traversals",
        ("src/triple_hybrid_rag/graph/networkx_traversal.py", "tests/test_graph_backends.py"),
    ),
    (
        "entity_extraction_ner_plus_relations",
        ("src/triple_hybrid_rag/core/entity_extractor.py", "tests/test_graph_characterization.py"),
    ),
    (
        "ontology_suggestions",
        (
            "src/triple_hybrid_rag/graph/ontology_suggestions.py",
            "tests/test_graph_characterization.py",
        ),
    ),
    (
        "graph_promotion",
        (
            "src/triple_hybrid_rag/graph/fact_promotion.py",
            "src/triple_hybrid_rag/graph/fact_promotion_db.py",
            "tests/test_graph_fact_promotion.py",
            "tests/test_graph_fact_promotion_db.py",
        ),
    ),
    (
        "contested_graph_with_blind_voting",
        (
            "src/triple_hybrid_rag/graph/blind_voting.py",
            "src/triple_hybrid_rag/graph/voting.py",
            "tests/test_graph_characterization.py",
        ),
    ),
    (
        "cascade_re_evaluation",
        ("src/triple_hybrid_rag/graph/cascade_reeval.py", "tests/test_cascade_reeval.py"),
    ),
    ("bi_temporal_facts", ("src/triple_hybrid_rag/graph/backends.py", "tests/test_bitemporal.py")),
    (
        "temporal_decay_by_information_type",
        ("src/triple_hybrid_rag/graph/temporal_decay.py", "tests/test_temporal_decay.py"),
    ),
    (
        "event_sourced_graph",
        ("src/triple_hybrid_rag/graph/event_sourcing.py", "tests/test_graph_characterization.py"),
    ),
    (
        "contradiction_detection",
        (
            "src/triple_hybrid_rag/graph/contradiction_detection.py",
            "tests/test_graph_characterization.py",
        ),
    ),
    (
        "claim_chains",
        (
            "src/triple_hybrid_rag/graph/claim_chains.py",
            "src/triple_hybrid_rag/graph/evidence_chain.py",
            "tests/test_claim_chain_workflows.py",
        ),
    ),
    (
        "investigation_queue",
        (
            "src/triple_hybrid_rag/graph/investigation_queue.py",
            "tests/test_graph_characterization.py",
        ),
    ),
    (
        "importance_scoring_texxr",
        ("src/triple_hybrid_rag/graph/importance.py", "tests/test_graph_characterization.py"),
    ),
    (
        "source_credibility_hierarchy",
        ("src/triple_hybrid_rag/graph/credibility.py", "tests/test_graph_characterization.py"),
    ),
    (
        "5_layer_hierarchical_graph",
        (
            "src/triple_hybrid_rag/retrieval/hierarchical.py",
            "src/triple_hybrid_rag/core/chunker.py",
            "src/triple_hybrid_rag/graph/tigergraph.py",
            "tests/test_hierarchical_graph.py",
        ),
    ),
    (
        "granger_causality_edge_validation",
        (
            "src/triple_hybrid_rag/graph/granger_causality.py",
            "src/triple_hybrid_rag/analytics/time_series.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "react_agent_pattern",
        (
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "src/triple_hybrid_rag/agents/tool_registry.py",
            "tests/test_tool_registry.py",
        ),
    ),
    (
        "langgraph_checkpointing",
        (
            "src/triple_hybrid_rag/retrieval/agentic_rag_checkpointing.py",
            "src/triple_hybrid_rag/workflows.py",
            "tests/test_langgraph_checkpointing.py",
            "tests/test_langgraph_checkpointing_live.py",
        ),
    ),
    (
        "structured_tool_registry",
        (
            "src/triple_hybrid_rag/agents/tool_registry.py",
            "src/triple_hybrid_rag/api/agent_tools.py",
            "tests/test_tool_registry.py",
        ),
    ),
    (
        "adversarial_synthesis_protocol",
        (
            "src/triple_hybrid_rag/agents/adversarial.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "tests/test_tool_registry.py",
        ),
    ),
    (
        "agent_bias_system_with_track_records",
        ("src/triple_hybrid_rag/agents/bias_system.py", "tests/test_bias_system.py"),
    ),
    (
        "contrarian_agent",
        (
            "src/triple_hybrid_rag/agents/adversarial.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "tests/test_tool_registry.py",
        ),
    ),
    (
        "budget_enforcement_agent",
        (
            "src/triple_hybrid_rag/agents/budget_enforcer.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "tests/test_workflow_jobs.py",
        ),
    ),
    (
        "multi_agent_workforce",
        (
            "src/triple_hybrid_rag/agents/workforce.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "tests/test_workflow_jobs.py",
        ),
    ),
    (
        "human_in_the_loop",
        (
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "src/triple_hybrid_rag/workflows.py",
            "tests/test_workflow_jobs.py",
        ),
    ),
    (
        "autonomous_orchestration_loop",
        (
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "src/triple_hybrid_rag/core/loop_manager.py",
            "tests/test_workflow_jobs.py",
        ),
    ),
    (
        "dual_platform_parallel_execution",
        (
            "src/triple_hybrid_rag/agents/dual_platform.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "tests/test_workflow_jobs.py",
        ),
    ),
    (
        "monte_carlo_simulation",
        (
            "src/triple_hybrid_rag/analytics/monte_carlo.py",
            "src/triple_hybrid_rag/analytics/monte_carlo_enhanced.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_enhanced.py",
        ),
    ),
    (
        "bayesian_networks_plus_do_calculus",
        (
            "src/triple_hybrid_rag/analytics/bayesian.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "network_centrality_plus_contagion",
        (
            "src/triple_hybrid_rag/analytics/network_analytics.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_network_analytics.py",
        ),
    ),
    (
        "extreme_value_theory_tail_risk",
        (
            "src/triple_hybrid_rag/analytics/evt.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "hidden_markov_models_regime_detection",
        (
            "src/triple_hybrid_rag/analytics/hmm.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "information_theory_metrics",
        (
            "src/triple_hybrid_rag/analytics/information_theory.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "granger_causality_plus_var",
        (
            "src/triple_hybrid_rag/analytics/time_series.py",
            "src/triple_hybrid_rag/graph/granger_causality.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "copula_models_joint_tail_risk",
        (
            "src/triple_hybrid_rag/analytics/copula.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "game_theory_nash_equilibrium",
        (
            "src/triple_hybrid_rag/analytics/game_theory.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_analytics_advanced.py",
        ),
    ),
    (
        "evidence_chain_confidence_computation",
        (
            "src/triple_hybrid_rag/graph/evidence_chain.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_evidence_chain.py",
        ),
    ),
    (
        "brier_score_calibration",
        (
            "src/triple_hybrid_rag/evaluation/brier_calibration.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_analytics_api.py",
            "tests/test_brier_calibration.py",
        ),
    ),
    (
        "provider.local_vrag",
        (
            "src/triple_hybrid_rag/core/local_vrag_embedder.py",
            "src/triple_hybrid_rag/core/local_vrag_reranker.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "tests/test_local_semantic_inference_live.py",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "provider.jina_embedding",
        (
            "src/triple_hybrid_rag/core/jina_embedder.py",
            "src/triple_hybrid_rag/core/embedder.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "provider.jina_rerank",
        (
            "src/triple_hybrid_rag/core/jina_reranker.py",
            "src/triple_hybrid_rag/core/reranker.py",
            "src/triple_hybrid_rag/retrieval/multi_stage_rerank.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "openai_compatible_llm",
        (
            "src/triple_hybrid_rag/core/http_client.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "provider.ollama",
        (
            "src/triple_hybrid_rag/core/ollama_adapter.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "http_inference_client",
        (
            "src/triple_hybrid_rag/core/http_client.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "model_readiness_pre_flight",
        (
            "src/triple_hybrid_rag/core/http_client.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "model_variant_swapping",
        (
            "src/triple_hybrid_rag/core/model_swap.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "runtime_db_overlay_for_config",
        (
            "src/triple_hybrid_rag/governance/config_governance.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_provider_config_api.py",
        ),
    ),
    (
        "admin_model_setup_dashboard",
        (
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/AdminModelSetup.tsx",
            "dashboard/backend/tests/test_admin_models_api.py",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "grammar_constrained_llm_output",
        (
            "src/triple_hybrid_rag/core/structured_output.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "2_tier_llm_cost_routing",
        (
            "src/triple_hybrid_rag/core/cost_router.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "streaming_chat_sse",
        (
            "src/triple_hybrid_rag/core/http_client.py",
            "src/triple_hybrid_rag/providers.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/BidirectionalChat.tsx",
            "dashboard/backend/tests/test_llm_provider_profiles_api.py",
        ),
    ),
    (
        "zep_cloud_integration",
        (
            "src/triple_hybrid_rag/memory/zep_adapter.py",
            "src/triple_hybrid_rag/memory/base.py",
            "src/triple_hybrid_rag/api/memory.py",
            "tests/contracts/test_memory_provider_contract.py",
        ),
    ),
    (
        "research.memory_compression",
        (
            "src/triple_hybrid_rag/memory_compression.py",
            "src/triple_hybrid_rag/memory/base.py",
            "src/triple_hybrid_rag/api/memory.py",
            "tests/test_memory_compression.py",
        ),
    ),
    (
        "research.selective_forgetting",
        (
            "src/triple_hybrid_rag/memory/selective_forgetting.py",
            "src/triple_hybrid_rag/memory/base.py",
            "src/triple_hybrid_rag/api/memory.py",
            "tests/test_memory_boundaries.py",
        ),
    ),
    (
        "index_md_plus_log_md_for_retrieval",
        (
            "src/triple_hybrid_rag/export/index_log.py",
            "src/triple_hybrid_rag/api/memory.py",
            "tests/test_vault_export.py",
        ),
    ),
    (
        "web_search",
        (
            "src/triple_hybrid_rag/web_search.py",
            "src/triple_hybrid_rag/web/fetcher.py",
            "tests/test_web_search.py",
            "tests/contracts/test_web_search_contract.py",
        ),
    ),
    (
        "searxng_provider",
        (
            "src/triple_hybrid_rag/web_search.py",
            "src/triple_hybrid_rag/web/fetcher.py",
            "tests/test_web_search_providers.py",
            "tests/test_searxng_search.py",
        ),
    ),
    (
        "brave_search_provider",
        (
            "src/triple_hybrid_rag/web_search.py",
            "src/triple_hybrid_rag/web/fetcher.py",
            "tests/test_web_search_providers.py",
            "tests/test_brave_search.py",
        ),
    ),
    (
        "exa_search_provider",
        (
            "src/triple_hybrid_rag/web_search.py",
            "src/triple_hybrid_rag/web/fetcher.py",
            "tests/test_web_search_providers.py",
            "tests/test_exa_search.py",
        ),
    ),
    (
        "web_search_security_ssrf_url_validation",
        (
            "src/triple_hybrid_rag/web_search.py",
            "src/triple_hybrid_rag/web/fetcher.py",
            "tests/test_web_search_security.py",
            "tests/contracts/test_web_search_contract.py",
        ),
    ),
    ("web_fetch", ("src/triple_hybrid_rag/web/fetcher.py", "tests/test_web_fetcher.py")),
    (
        "gdelt_event_ingestion",
        (
            "src/triple_hybrid_rag/ingestion/gdelt.py",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py",
            "tests/test_gdelt.py",
            "tests/test_feed_coordinator.py",
        ),
    ),
    (
        "rss_feed_ingestion",
        (
            "src/triple_hybrid_rag/ingestion/feed_ingestion.py",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py",
            "tests/test_feed_ingestion.py",
            "tests/test_feed_coordinator.py",
        ),
    ),
    (
        "bluesky_jetstream",
        ("src/triple_hybrid_rag/web/bluesky_jetstream.py", "tests/test_bluesky_jetstream.py"),
    ),
    (
        "prediction_markets",
        ("src/triple_hybrid_rag/web/prediction_markets.py", "tests/test_prediction_markets.py"),
    ),
    (
        "institutional_monitoring_changedetection_io",
        (
            "src/triple_hybrid_rag/web/institutional_monitor.py",
            "tests/test_institutional_monitor.py",
        ),
    ),
    (
        "code_wiki_export",
        (
            "src/triple_hybrid_rag/export/wiki.py",
            "src/triple_hybrid_rag/export/vault_export.py",
            "src/triple_hybrid_rag/cli.py",
            "tests/test_governance_cli_export_wiki.py",
        ),
    ),
    (
        "dashboard_rag_studio",
        (
            "dashboard/backend/main.py",
            "dashboard/frontend/src/App.tsx",
            "dashboard/frontend/src/components/RagStudio.tsx",
            "dashboard/backend/tests/test_dashboard_rag_studio_api.py",
        ),
    ),
    (
        "mcp_read_only_adapter",
        (
            "src/triple_hybrid_rag/mcp_adapter.py",
            "src/triple_hybrid_rag/mcp_contract.py",
            "src/triple_hybrid_rag/mcp_server.py",
            "dashboard/backend/main.py",
            "tests/test_mcp_adapter.py",
            "tests/mcp/test_mcp_readonly_tools.py",
        ),
    ),
    (
        "htmx_dashboard",
        (
            "dashboard/backend/main.py",
            "dashboard/frontend/src/App.tsx",
            "dashboard/frontend/src/components/HTMXDashboard.tsx",
            "dashboard/backend/tests/test_middleware.py",
            "dashboard/backend/tests/test_task_12_runtime_surfaces.py",
            "dashboard/frontend/src/components/HTMXDashboard.test.tsx",
            "dashboard/frontend/e2e/htmx.spec.ts",
            "tests/test_installed_wheel_live.py",
        ),
    ),
    ("https_with_tls", ("dashboard/backend/main.py", "tests/test_packaged_tls_live.py")),
    (
        "multi_step_wizard_ui",
        (
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/WizardFlow.tsx",
            "dashboard/backend/tests/test_pipeline_wizard_actions.py",
        ),
    ),
    (
        "history_replay_ui",
        (
            "dashboard/backend/main.py",
            "dashboard/backend/session_store.py",
            "dashboard/frontend/src/components/HistoryPanel.tsx",
            "dashboard/backend/tests/test_session_state.py",
        ),
    ),
    (
        "flow_editor_for_pipeline_builder",
        (
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/PipelineFlowEditor.tsx",
            "src/triple_hybrid_rag/pipeline/builder.py",
            "dashboard/backend/tests/test_pipeline_wizard_actions.py",
        ),
    ),
    (
        "bidirectional_chat_ui",
        (
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/BidirectionalChat.tsx",
            "dashboard/backend/tests/test_query_answer_synthesis.py",
        ),
    ),
    (
        "prometheus_metrics",
        (
            "src/triple_hybrid_rag/prometheus_metrics.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/MetricsDashboard.tsx",
            "dashboard/frontend/src/hooks/useMetrics.test.tsx",
            "tests/test_prometheus_metrics.py",
        ),
    ),
    (
        "gpu_telemetry_dashboard",
        (
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/GPUTelemetry.tsx",
            "dashboard/backend/tests/test_dashboard_read_authorization.py",
            "dashboard/backend/tests/test_task_12_runtime_surfaces.py",
            "dashboard/backend/tests/test_task_14_backend_contract_regressions.py",
            "tests/test_gpu_telemetry.py",
        ),
    ),
    (
        "end_to_end_platform_tests",
        (
            "scripts/run_test_group.py",
            "src/triple_hybrid_rag/evaluation/harness.py",
            "tests/test_local_runtime_evaluation_live.py",
        ),
    ),
    (
        "tenant_isolation",
        (
            "src/triple_hybrid_rag/tenant.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/context/tenantHelpers.ts",
            "tests/test_tenant.py",
            "tests/test_tenant_isolation.py",
            "dashboard/backend/tests/test_tenant_routes.py",
        ),
    ),
    (
        "provider_endpoint_security",
        (
            "src/triple_hybrid_rag/provider_secrets.py",
            "src/triple_hybrid_rag/core/http_client.py",
            "src/triple_hybrid_rag/governance/redaction.py",
            "dashboard/backend/main.py",
            "tests/test_provider_endpoint_security.py",
        ),
    ),
    (
        "secret_redaction",
        (
            "src/triple_hybrid_rag/governance/redaction.py",
            "src/triple_hybrid_rag/observability.py",
            "tests/test_observability_redaction.py",
        ),
    ),
    (
        "observability_otel",
        (
            "src/triple_hybrid_rag/observability.py",
            "dashboard/backend/main.py",
            "tests/test_retrieval_observability_export.py",
        ),
    ),
    (
        "langfuse_observability",
        (
            "src/triple_hybrid_rag/observability.py",
            "src/triple_hybrid_rag/providers.py",
            "tests/test_langfuse_export.py",
            "tests/test_langfuse_observability_provider.py",
        ),
    ),
    (
        "query_traces",
        (
            "src/triple_hybrid_rag/observability.py",
            "src/triple_hybrid_rag/citations.py",
            "dashboard/backend/main.py",
            "dashboard/frontend/src/components/TraceDetailPanel.tsx",
            "tests/test_query_traces.py",
        ),
    ),
    (
        "dashboard_feedback",
        (
            "src/triple_hybrid_rag/feedback.py",
            "dashboard/backend/main.py",
            "tests/test_feedback_service_cli.py",
            "dashboard/backend/tests/test_api_contracts.py",
        ),
    ),
    (
        "rate_limiting",
        (
            "src/triple_hybrid_rag/core/rate_limiter.py",
            "dashboard/backend/main.py",
            "tests/test_rate_limiter.py",
        ),
    ),
    (
        "request_id_middleware",
        (
            "dashboard/backend/auth_middleware.py",
            "dashboard/backend/main.py",
            "dashboard/backend/tests/test_middleware.py",
        ),
    ),
    (
        "vault_governance_agent_schema_md",
        (
            "src/triple_hybrid_rag/export/vault_governance.py",
            "src/triple_hybrid_rag/export/vault_export.py",
            "tests/test_vault_governance.py",
        ),
    ),
    (
        "workflow_jobs",
        (
            "src/triple_hybrid_rag/workflows.py",
            "tests/test_workflow_jobs.py",
            "tests/test_workflow_jobs_live.py",
        ),
    ),
    (
        "temporal_workflows",
        (
            "src/triple_hybrid_rag/workflows.py",
            "src/triple_hybrid_rag/temporal_worker.py",
            "src/triple_hybrid_rag/workflow_controls.py",
            "tests/test_temporal_workflows.py",
            "tests/test_temporal_worker_sdk.py",
        ),
    ),
    (
        "docker_runtime_management",
        ("src/triple_hybrid_rag/infrastructure/docker_runtime.py", "tests/test_docker_runtime.py"),
    ),
    (
        "pluggable_strategy_pattern",
        (
            "src/triple_hybrid_rag/retrieval/strategies.py",
            "src/triple_hybrid_rag/pipeline/enhanced_rag.py",
            "tests/test_strategies.py",
        ),
    ),
    (
        "keep_both_dispute_semantics",
        (
            "src/triple_hybrid_rag/graph/blind_voting.py",
            "src/triple_hybrid_rag/retrieval/stores.py",
            "tests/test_graph_characterization.py",
        ),
    ),
    (
        "dual_db_separation",
        (
            "src/triple_hybrid_rag/workflow_controls.py",
            "src/triple_hybrid_rag/agents/orchestration_runtime.py",
            "dashboard/backend/workforce_runtime.py",
            "tests/test_human_review_live.py",
            "dashboard/backend/tests/test_workforce_checkpoint_scope.py",
        ),
    ),
    (
        "continuous_loop_design",
        (
            "src/triple_hybrid_rag/core/loop_manager.py",
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "src/triple_hybrid_rag/agents/orchestration_runtime.py",
            "src/triple_hybrid_rag/workflows.py",
            "tests/test_orchestration_api.py",
            "tests/test_orchestration_api_live.py",
            "tests/test_workflow_jobs.py",
        ),
    ),
    (
        "file_based_ipc_for_workers",
        ("src/triple_hybrid_rag/infrastructure/ipc.py", "tests/test_ipc.py"),
    ),
    (
        "dynamic_centrality_recomputation",
        ("src/triple_hybrid_rag/analytics/network_analytics.py", "tests/test_network_analytics.py"),
    ),
    (
        "symbiotic_reuse",
        (
            "src/triple_hybrid_rag/integration/project_oracle.py",
            "src/triple_hybrid_rag/pipeline/enhanced_rag.py",
            "tests/test_project_oracle_integration.py",
        ),
    ),
)

_LEDGER_EXPLICIT_MODULE_EVIDENCE = (
    _LEDGER_EXPLICIT_MODULE_EVIDENCE + _LEDGER_RECONCILED_MODULE_EVIDENCE
)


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
    if not isinstance(raw_values, list | tuple):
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
                "provider_family": "temporal",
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
                "safe_default": "disabled_explicit_opt_in_boundary_planner",
                "eval_gate_evidence_status": GateStatus.PASSING.value,
                "eval_gate_evidence_source": "tests/test_semantic_boundary_planner.py",
                "evidence_file": ".sisyphus/evidence/task-7.13-semantic-boundary-planning.txt",
                "rollback_path": "Set rag_semantic_chunking_enabled=false to use fixed-size hierarchical chunking without semantic metadata.",
                "rollback_metadata": "disabled flag bypasses SemanticBoundaryPlanner while preserving ParentChunk and ChildChunk storage contracts",
                "production_readiness": "gated ingestion path when rag_semantic_chunking_enabled=true",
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
        dashboard_exposure="dashboard" in public_surface
        and lifecycle_state != CapabilityLifecycle.ABSENT,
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
            ledger_registry[ledger_capability.capability_id] = ledger_capability
            continue

        lifecycle_state = existing.lifecycle_state
        requires_eval_gate = existing.requires_eval_gate
        rollback_state = existing.rollback_state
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


def _repo_root() -> Path:
    package_parent = Path(__file__).resolve().parent.parent
    return package_parent.parent if package_parent.name == "src" else package_parent


def _evidence_path(reference: str) -> Path:
    """Resolve stable ledger references in a checkout or installed wheel."""
    root = _repo_root()
    package = root / "triple_hybrid_rag"
    if (package / "capabilities.py").is_file():
        if reference.startswith("src/triple_hybrid_rag/"):
            return root / reference.removeprefix("src/")
        if reference.startswith(("database/", "skills/")):
            return package / reference
    return root / reference


def _existing_repo_paths(paths: tuple[str, ...] | list[str]) -> list[str]:
    existing: list[str] = []
    for candidate in paths:
        if candidate and _evidence_path(candidate).exists():
            existing.append(candidate)
    return existing


def _ledger_module_references(
    feature: Mapping[str, Any],
    capability: CapabilityDefinition,
    metadata: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    verified_candidates: list[str] = list(capability.source_references)
    capability_ids = {str(feature.get("capability_id") or ""), capability.capability_id}
    for explicit_capability_id, explicit_paths in _LEDGER_EXPLICIT_MODULE_EVIDENCE:
        if explicit_capability_id in capability_ids:
            verified_candidates.extend(explicit_paths)
    for metadata_key in (
        "eval_gate_evidence_source",
        "evidence_file",
        "disabled_evidence_file",
        "lifecycle_evidence_source",
    ):
        value = metadata.get(metadata_key)
        if value:
            verified_candidates.append(value)

    verified = _existing_repo_paths(tuple(verified_candidates))

    inferred_candidates: list[str] = []
    inferred_candidates.extend(
        _LEDGER_CATEGORY_MODULE_EVIDENCE.get(str(feature.get("category") or ""), ())
    )
    token_source = " ".join(
        (
            str(feature.get("capability_id") or ""),
            str(capability.capability_id),
            str(feature.get("name") or ""),
        )
    ).lower()
    for token, paths in _LEDGER_TOKEN_MODULE_EVIDENCE:
        if token in token_source:
            inferred_candidates.extend(paths)

    verified_set = set(verified)
    candidate_refs = [
        path for path in _existing_repo_paths(inferred_candidates) if path not in verified_set
    ]
    return sorted(verified_set), sorted(set(candidate_refs))


def _python_evidence_details(path: Path) -> dict[str, list[str]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return {}

    symbols: list[str] = []
    routes: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            symbols.append(node.name)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            symbols.append(node.name)
            for decorator in node.decorator_list:
                route = _route_from_decorator(decorator)
                if route:
                    routes.append(f"{node.name}:{route}")
    details: dict[str, list[str]] = {}
    if symbols:
        details["symbols"] = sorted(set(symbols))[:20]
    if routes:
        details["routes"] = sorted(set(routes))[:20]
    return details


def _route_from_decorator(decorator: ast.AST) -> str | None:
    if not isinstance(decorator, ast.Call):
        return None
    func = decorator.func
    method = ""
    if isinstance(func, ast.Attribute) and func.attr.lower() in {
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "route",
        "websocket",
    }:
        method = func.attr.upper()
    if not method or not decorator.args:
        return None
    first_arg = decorator.args[0]
    if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
        return f"{method} {first_arg.value}"
    return None


def _text_evidence_details(path: Path) -> dict[str, list[str]]:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    symbols: list[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("export function "):
            symbols.append(stripped.removeprefix("export function ").split("(", 1)[0].strip())
        elif stripped.startswith("function "):
            symbols.append(stripped.removeprefix("function ").split("(", 1)[0].strip())
        elif stripped.startswith("export const "):
            symbols.append(stripped.removeprefix("export const ").split("=", 1)[0].strip())
        elif stripped.startswith("const ") and "=>" in stripped:
            symbols.append(stripped.removeprefix("const ").split("=", 1)[0].strip())
    if symbols:
        return {"symbols": sorted({item for item in symbols if item})[:20]}
    return {}


def _evidence_item(path_text: str, *, status: str) -> dict[str, Any]:
    path = _evidence_path(path_text)
    if path_text.startswith("tests/") or "/tests/" in path_text:
        kind = "test"
    elif path.suffix == ".py":
        kind = "python_module"
    elif path.suffix in {".tsx", ".ts", ".jsx", ".js"}:
        kind = "frontend_or_script"
    else:
        kind = "resource"
    item: dict[str, Any] = {"path": path_text, "kind": kind, "status": status}
    details: dict[str, list[str]] = {}
    if path.suffix == ".py":
        details = _python_evidence_details(path)
    elif path.suffix in {".tsx", ".ts", ".jsx", ".js"}:
        details = _text_evidence_details(path)
    item.update(details)
    return item


def _evidence_items(
    paths: list[str],
    *,
    status: str,
    cache: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    items = []
    for path in paths:
        key = (path, status)
        if key not in cache:
            cache[key] = _evidence_item(path, status=status)
        items.append(deepcopy(cache[key]))
    return items


def _is_test_evidence_path(path: str) -> bool:
    return path.startswith("tests/") or "/tests/" in path


_LEDGER_EXPLICIT_INTERFACE_BINDINGS: dict[str, dict[str, tuple[dict[str, Any], ...]]] = {
    "table_aware_ingestion": {
        "CLI": (
            {
                "path": "src/triple_hybrid_rag/cli_ingestion.py",
                "symbols": (
                    "add_table_aware_ingest_arguments",
                    "table_aware_options_from_args",
                    "--table-aware",
                ),
            },
            {
                "path": "src/triple_hybrid_rag/cli.py",
                "symbols": ("add_table_aware_ingest_arguments", "ingest --table-aware"),
            },
        ),
        "API": (
            {
                "path": "dashboard/backend/main.py",
                "symbols": ("upload_file", "app_capabilities"),
                "routes": ("POST /api/ingest/upload", "GET /v1/ingestion/capabilities"),
            },
        ),
        "dashboard": (
            {
                "path": "dashboard/frontend/src/components/FileUpload.tsx",
                "symbols": (
                    "normalizeTableExtraction",
                    "tablePreserveTablesEnabled",
                    "Table extraction summary",
                ),
            },
        ),
    },
    "code_aware_ingestion": {
        "CLI": (
            {
                "path": "src/triple_hybrid_rag/cli.py",
                "symbols": ("_run_code_ingest", "code-ingest", "ingest --code-aware"),
            },
        ),
        "API": (
            {
                "path": "dashboard/backend/main.py",
                "symbols": ("v1_code_archive_ingestion", "app_capabilities"),
                "routes": (
                    "POST /v1/ingestion/code",
                    "POST /v1/ingestion/code-aware",
                    "GET /v1/ingestion/capabilities",
                ),
            },
        ),
        "dashboard": (
            {
                "path": "dashboard/frontend/src/components/FileUpload.tsx",
                "symbols": ("handleCodeSubmit", "Code-aware ingestion"),
            },
        ),
    },
    "feed_ingestion_rss_gdelt": {
        "CLI": (
            {
                "path": "src/triple_hybrid_rag/cli.py",
                "symbols": ("_run_feed_ingest", "feed-ingest"),
            },
        ),
        "API": (
            {
                "path": "dashboard/backend/main.py",
                "symbols": ("v1_feed_coordinator_poll", "app_capabilities"),
                "routes": (
                    "POST /v1/ingestion/feeds",
                    "POST /v1/ingestion/feeds/poll",
                    "GET /v1/ingestion/capabilities",
                ),
            },
        ),
        "dashboard": (
            {
                "path": "dashboard/frontend/src/components/FileUpload.tsx",
                "symbols": ("handleFeedSubmit", "Feed ingestion"),
            },
        ),
    },
    "evaluation_framework": {
        "CLI": (
            {
                "path": "src/triple_hybrid_rag/cli.py",
                "symbols": ("register_eval_command", "eval"),
            },
            {
                "path": "src/triple_hybrid_rag/cli_evaluation.py",
                "symbols": ("register_eval_command", "run_eval_command", "evaluate_from_args"),
            },
        ),
    },
    "vcr_cassette_testing": {
        "CLI": (
            {
                "path": "src/triple_hybrid_rag/cli.py",
                "symbols": ("register_quality_commands", "quality cassette"),
            },
            {
                "path": "src/triple_hybrid_rag/cli_quality.py",
                "symbols": ("register_quality_commands", "run_quality_command"),
            },
        ),
    },
    "parity_migration_testing": {
        "CLI": (
            {
                "path": "src/triple_hybrid_rag/cli.py",
                "symbols": ("register_quality_commands", "quality parity"),
            },
            {
                "path": "src/triple_hybrid_rag/cli_quality.py",
                "symbols": ("register_quality_commands", "run_quality_command"),
            },
        ),
    },
    "runtime_config_overrides": {
        "API": (
            {
                "path": "dashboard/backend/main.py",
                "symbols": ("get_config", "update_config", "reset_config_overrides"),
                "routes": ("GET /api/config", "POST /api/config", "POST /api/config/reset"),
            },
        ),
        "dashboard": (
            {
                "path": "dashboard/frontend/src/components/ConfigPanel.tsx",
                "symbols": ("ConfigPanel", "handleSave", "handleReset"),
            },
            {
                "path": "dashboard/frontend/src/hooks/useApi.ts",
                "symbols": ("useConfig",),
            },
        ),
    },
}

_GRAPH_DASHBOARD_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "API": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("v1_graphs", "v1_graph_entity"),
            "routes": ("GET /v1/graphs", "GET /v1/graphs/entities/{entity_id}"),
        },
        {
            "path": "dashboard/backend/graph_runtime.py",
            "symbols": (
                "build_dashboard_graph_payload",
                "create_dashboard_graph_store",
                "dashboard_graph_filters_from_query",
            ),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/GraphViewer.tsx",
            "symbols": ("GraphViewer",),
        },
        {
            "path": "dashboard/frontend/src/components/GraphConfigDrawer.tsx",
            "symbols": ("GraphConfigDrawer",),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useGraph", "getGraphData", "getEntityDetails"),
        },
    ),
}
_GRAPH_PROVIDER_CLI_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/cli.py",
        "symbols": ("register_graph_commands",),
    },
    {
        "path": "src/triple_hybrid_rag/cli_graph.py",
        "symbols": (
            "register_graph_commands",
            "graph-provider-status",
            "graph_provider_status_payload",
        ),
    },
)

for _graph_capability_id in (
    "postgres_sql_graph_store",
    "puppygraph_client",
    "neo4j_adapter",
    "tigergraph_integration",
    "sql_fallback_adapter",
    "networkx_traversals",
):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_graph_capability_id] = {
        **_GRAPH_DASHBOARD_BINDINGS,
        "CLI": _GRAPH_PROVIDER_CLI_BINDINGS,
    }

_GRAPH_REVIEW_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "API": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": (
                "list_candidate_facts",
                "get_candidate_fact",
                "promote_candidate_fact",
                "approve_candidate_fact",
                "reject_candidate_fact",
                "supersede_candidate_fact",
            ),
            "routes": (
                "GET /v1/ingestion/review/candidate-facts",
                "GET /v1/ingestion/review/candidate-facts/{fact_id}",
                "POST /v1/ingestion/review/candidate-facts/{fact_id}/promote",
                "POST /v1/ingestion/review/candidate-facts/{fact_id}/approve",
                "POST /v1/ingestion/review/candidate-facts/{fact_id}/reject",
                "POST /v1/ingestion/review/candidate-facts/{fact_id}/supersede",
            ),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useReviewQueue",),
        },
        {
            "path": "dashboard/frontend/src/components/ReviewQueue.tsx",
            "symbols": ("ReviewQueue",),
        },
    ),
}

for _review_capability_id in (
    "entity_extraction_ner_plus_relations",
    "ontology_suggestions",
    "graph_promotion",
    "contested_graph_with_blind_voting",
    "contradiction_detection",
    "claim_chains",
    "investigation_queue",
    "importance_scoring_texxr",
    "source_credibility_hierarchy",
):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_review_capability_id] = _GRAPH_REVIEW_BINDINGS

_LEDGER_EXPLICIT_INTERFACE_BINDINGS["ontology_suggestions"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS["ontology_suggestions"],
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS["ontology_suggestions"]["API"],
        {
            "path": "dashboard/backend/main.py",
            "symbols": (
                "v1_list_ontology_suggestions",
                "v1_approve_ontology_suggestion",
                "v1_ontology_labels",
                "v1_induce_ontology_suggestions",
            ),
            "routes": (
                "GET /v1/ontology/suggestions",
                "POST /v1/ontology/suggestions/{suggestion_id}/approve",
                "GET /v1/ontology/labels",
                "POST /v1/ontology/suggestions/induce",
            ),
        },
    ),
    "dashboard": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS["ontology_suggestions"]["dashboard"],
        {
            "path": "dashboard/frontend/src/components/OntologyReview.tsx",
            "symbols": ("OntologyReview",),
        },
    ),
}

_LEDGER_EXPLICIT_INTERFACE_BINDINGS["graph_write_serialization"] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/graph/durable_queue.py",
            "symbols": ("PostgresGraphWriteQueue",),
        },
        {
            "path": "src/triple_hybrid_rag/graph/queued_writer.py",
            "symbols": ("create_canonical_graph_writer", "handle_graph_write"),
        },
    ),
    "CLI": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph_queue_status_payload",
                "graph_queue_recover_payload",
                "graph_queue_retry_payload",
            ),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/graph_operations.py",
            "symbols": ("build_graph_write_queue_router",),
            "routes": (
                "GET /v1/graph/write-queue",
                "POST /v1/graph/write-queue/recover",
                "POST /v1/graph/write-queue/retry",
            ),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/GraphWriteQueuePanel.tsx",
            "symbols": ("GraphWriteQueuePanel",),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["temporal_decay_by_information_type"] = (
    _GRAPH_DASHBOARD_BINDINGS
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["event_sourced_graph"] = _GRAPH_DASHBOARD_BINDINGS

_AGENT_CHAT_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "API": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("v1_query", "query_stream", "chat_stream"),
            "routes": ("POST /v1/query", "GET /v1/query/stream", "GET /v1/chat/stream"),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/BidirectionalChat.tsx",
            "symbols": ("BidirectionalChat", "streamEndpoint", "checkpoint_backend"),
        },
    ),
}

for _agent_capability_id in (
    "react_agent_pattern",
    "langgraph_checkpointing",
):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_agent_capability_id] = _AGENT_CHAT_BINDINGS

_LEDGER_EXPLICIT_INTERFACE_BINDINGS["langgraph_checkpointing"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS["langgraph_checkpointing"],
    "library": (
        {
            "path": "src/triple_hybrid_rag/config.py",
            "symbols": (
                "rag_agentic_rag_checkpointing_enabled",
                "rag_agentic_require_langgraph_checkpoint_dependency",
            ),
        },
    ),
}


_AGENT_TOOLS_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/agents/tool_registry.py",
            "symbols": ("ToolRegistry", "ToolSchema", "CapabilityGate"),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/agent_tools.py",
            "symbols": ("build_agent_tools_router", "list_tools_endpoint"),
            "routes": ("GET /v1/agents/tools",),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_agent_tools_request", "build_agent_tools_router"),
            "routes": ("GET /v1/agents/tools",),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/WorkforcePanel.tsx",
            "symbols": ("WorkforcePanel", "loadToolRegistry"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useAgentTools", "loadTools"),
        },
    ),
}
for _tool_capability_id in ("structured_tool_registry",):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_tool_capability_id] = _AGENT_TOOLS_BINDINGS

_ADVERSARIAL_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/agents/adversarial.py",
            "symbols": ("AdversarialSynthesisProtocol", "ChallengerAgent", "SynthesizerAgent"),
        },
        {
            "path": "src/triple_hybrid_rag/agents/adversarial_runtime.py",
            "symbols": ("AdversarialSynthesisRuntime", "AdversarialPhaseCheckpoint"),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/adversarial.py",
            "symbols": (
                "build_adversarial_router",
                "run_adversarial_endpoint",
                "get_adversarial_job_endpoint",
                "resume_adversarial_job_endpoint",
            ),
            "routes": (
                "POST /v1/agents/adversarial",
                "GET /v1/agents/adversarial/{job_id}",
                "POST /v1/agents/adversarial/{job_id}/resume",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_adversarial_request", "build_adversarial_router"),
            "routes": (
                "POST /v1/agents/adversarial",
                "GET /v1/agents/adversarial/{job_id}",
                "POST /v1/agents/adversarial/{job_id}/resume",
            ),
        },
        {
            "path": "dashboard/backend/adversarial_runtime.py",
            "symbols": ("build_dashboard_adversarial_executor", "DashboardAdversarialExecutor"),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/AdversarialPanel.tsx",
            "symbols": ("AdversarialPanel", "submit", "resume"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useAdversarialAgent", "submitAdversarial", "resumeAdversarial"),
        },
    ),
}
for _adversarial_capability_id in ("adversarial_synthesis_protocol", "contrarian_agent"):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_adversarial_capability_id] = _ADVERSARIAL_BINDINGS

_BIAS_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/agents/bias_system.py",
            "symbols": ("BiasTracker", "PredictionRecord", "BrierScorer"),
        },
        {
            "path": "src/triple_hybrid_rag/agents/bias_calibration.py",
            "symbols": ("calibrate_agent_bias", "BIAS_ALGORITHM_VERSION"),
        },
    ),
    "API": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("analytics_brier_calibration", "_analytics_brier_calibration"),
            "routes": ("POST /v1/analytics/brier-calibration",),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/AnalyticsPanel.tsx",
            "symbols": ("BrierCalibrationResults", "brier-calibration"),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["agent_bias_system_with_track_records"] = _BIAS_BINDINGS

_WORKFORCE_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/agents/workforce.py",
            "symbols": ("WorkforceOrchestrator", "default_workforce_agents", "WorkforceTask"),
        },
        {
            "path": "src/triple_hybrid_rag/agents/workforce_runtime.py",
            "symbols": ("PostgresWorkflowRunner", "WorkflowExecutionState"),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/workforce.py",
            "symbols": (
                "build_workforce_router",
                "run_workforce_endpoint",
                "get_workforce_job_endpoint",
                "resume_workforce_job_endpoint",
            ),
            "routes": (
                "POST /v1/agents/workforce",
                "GET /v1/agents/workforce/{job_id}",
                "POST /v1/agents/workforce/{job_id}/resume",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_workforce_request", "build_workforce_router"),
            "routes": (
                "POST /v1/agents/workforce",
                "GET /v1/agents/workforce/{job_id}",
                "POST /v1/agents/workforce/{job_id}/resume",
            ),
        },
        {
            "path": "dashboard/backend/workforce_runtime.py",
            "symbols": (
                "build_dashboard_workforce_executor",
                "build_dashboard_workforce_tool_registry",
            ),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/WorkforcePanel.tsx",
            "symbols": ("WorkforcePanel", "submitWorkforce", "resumeWorkforce"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useWorkforce", "submitWorkforce", "resumeWorkforce"),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["multi_agent_workforce"] = _WORKFORCE_BINDINGS

_WORKFLOW_JOBS_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/workflows.py",
            "symbols": (
                "WorkflowJobStore",
                "AsyncDBWorkflowJobStore",
                "LocalDBWorkflowRunner",
                "WorkflowJobState",
            ),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/workforce.py",
            "symbols": (
                "build_workforce_router",
                "run_workforce_endpoint",
                "get_workforce_job_endpoint",
                "resume_workforce_job_endpoint",
            ),
            "routes": (
                "POST /v1/agents/workforce",
                "GET /v1/agents/workforce/{job_id}",
                "POST /v1/agents/workforce/{job_id}/resume",
            ),
        },
        {
            "path": "src/triple_hybrid_rag/api/adversarial.py",
            "symbols": (
                "build_adversarial_router",
                "run_adversarial_endpoint",
                "get_adversarial_job_endpoint",
                "resume_adversarial_job_endpoint",
            ),
            "routes": (
                "POST /v1/agents/adversarial",
                "GET /v1/agents/adversarial/{job_id}",
                "POST /v1/agents/adversarial/{job_id}/resume",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": (
                "_authorize_workforce_request",
                "build_workforce_router",
                "_authorize_adversarial_request",
                "build_adversarial_router",
            ),
            "routes": (
                "POST /v1/agents/workforce",
                "GET /v1/agents/workforce/{job_id}",
                "POST /v1/agents/workforce/{job_id}/resume",
                "POST /v1/agents/adversarial",
                "GET /v1/agents/adversarial/{job_id}",
                "POST /v1/agents/adversarial/{job_id}/resume",
            ),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/WorkforcePanel.tsx",
            "symbols": ("WorkforcePanel", "submitWorkforce", "resumeWorkforce"),
        },
        {
            "path": "dashboard/frontend/src/components/AdversarialPanel.tsx",
            "symbols": ("AdversarialPanel", "submitAdversarial", "resumeAdversarial"),
        },
        {
            "path": "dashboard/frontend/src/components/BidirectionalChat.tsx",
            "symbols": ("WorkforcePanel", "AdversarialPanel"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": (
                "useWorkforce",
                "getWorkforceJob",
                "resumeWorkforce",
                "useAdversarialAgent",
                "getAdversarialJob",
                "resumeAdversarial",
            ),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["workflow_jobs"] = _WORKFLOW_JOBS_BINDINGS

_PROVIDER_ENDPOINT_SECURITY_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/ProvidersPage.tsx",
            "symbols": (
                "CONDITION_ORDER",
                "EndpointSafe",
                "handleCheckReadiness",
                "Check Readiness",
            ),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useLlmProfiles", "checkReadiness"),
            "routes": ("POST /v1/llm-profiles/{id}/readiness",),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["provider_endpoint_security"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("provider_endpoint_security", {}),
    "dashboard": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("provider_endpoint_security", {}).get(
            "dashboard", ()
        ),
        *_PROVIDER_ENDPOINT_SECURITY_BINDINGS["dashboard"],
    ),
}

_AGENT_GOVERNANCE_API_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "budget_enforcement_agent": (
        {
            "path": "src/triple_hybrid_rag/api/agent_budget.py",
            "symbols": (
                "AuthorizedAgentBudgetContext",
                "AgentBudgetResponse",
                "build_agent_budget_router",
            ),
            "routes": (
                "GET /v1/agents/budget/current",
                "GET /v1/agents/budget/sessions/{session_id}",
                "POST /v1/agents/budget/sessions/{session_id}/reset",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_agent_budget_request", "build_agent_budget_router"),
            "routes": (
                "GET /v1/agents/budget/current",
                "GET /v1/agents/budget/sessions/{session_id}",
                "POST /v1/agents/budget/sessions/{session_id}/reset",
            ),
        },
    ),
    "human_in_the_loop": (
        {
            "path": "src/triple_hybrid_rag/api/human_review.py",
            "symbols": (
                "AuthorizedHumanReviewContext",
                "HumanReviewDecisionRequest",
                "build_human_review_router",
                "decide_human_review",
            ),
            "routes": (
                "GET /v1/agents/human-reviews",
                "GET /v1/agents/human-reviews/{review_id}",
                "POST /v1/agents/human-reviews/{review_id}/decision",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_human_review_request", "build_human_review_router"),
            "routes": (
                "GET /v1/agents/human-reviews",
                "GET /v1/agents/human-reviews/{review_id}",
                "POST /v1/agents/human-reviews/{review_id}/decision",
            ),
        },
    ),
    "dual_platform_parallel_execution": (
        {
            "path": "src/triple_hybrid_rag/api/dual_platform.py",
            "symbols": (
                "AuthorizedDualPlatformContext",
                "DualPlatformRunRequest",
                "build_dual_platform_router",
            ),
            "routes": (
                "GET /v1/agents/dual-platform/platforms",
                "POST /v1/agents/dual-platform/runs",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_dual_platform_request", "build_dual_platform_router"),
            "routes": (
                "GET /v1/agents/dual-platform/platforms",
                "POST /v1/agents/dual-platform/runs",
            ),
        },
        {
            "path": "dashboard/backend/dual_platform_runtime.py",
            "symbols": ("build_dashboard_dual_platform_executor",),
        },
    ),
}
for _agent_api_capability_id, _agent_api_bindings in _AGENT_GOVERNANCE_API_BINDINGS.items():
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_agent_api_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_agent_api_capability_id, {}),
        "API": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_agent_api_capability_id, {}).get("API", ()),
            *_agent_api_bindings,
        ),
    }


_SECURITY_REDACTION_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/redaction.py",
        "symbols": (
            "AuthorizedRedactionContext",
            "RedactionPreviewRequest",
            "build_redaction_router",
        ),
        "routes": ("POST /v1/security/redaction/preview",),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("_authorize_redaction_request", "build_redaction_router"),
        "routes": ("POST /v1/security/redaction/preview",),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["secret_redaction"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("secret_redaction", {}),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("secret_redaction", {}).get("API", ()),
        *_SECURITY_REDACTION_API_BINDINGS,
    ),
}


_HTTP_INFERENCE_CLIENT_DASHBOARD_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "dashboard/frontend/src/components/ProvidersPage.tsx",
        "symbols": (
            "PRESET_CATALOG",
            "openai_compatible",
            "local_vrag",
            "base_url",
            "Check Readiness",
        ),
    },
    {
        "path": "dashboard/frontend/src/hooks/useApi.ts",
        "symbols": ("useLlmProfiles",),
        "routes": (
            "GET /v1/llm-profiles",
            "POST /v1/llm-profiles",
            "POST /v1/llm-profiles/{id}/readiness",
        ),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["http_inference_client"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("http_inference_client", {}),
    "dashboard": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("http_inference_client", {}).get("dashboard", ()),
        *_HTTP_INFERENCE_CLIENT_DASHBOARD_BINDINGS,
    ),
}

_WEB_SEARCH_API_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "web_search": (
        {
            "path": "src/triple_hybrid_rag/api/web.py",
            "symbols": ("build_web_router", "WebSearchRequest", "search", "resume"),
            "routes": (
                "POST /v1/web/search",
                "GET /v1/web/runs/{run_id}",
                "POST /v1/web/runs/{run_id}/resume",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_web_request", "build_web_router"),
            "routes": (
                "POST /v1/web/search",
                "GET /v1/web/runs/{run_id}",
                "POST /v1/web/runs/{run_id}/resume",
            ),
        },
    ),
    "searxng_provider": (
        {
            "path": "src/triple_hybrid_rag/api/web.py",
            "symbols": ("build_web_router", "WebSearchRequest", "context.search_factory"),
            "routes": (
                "POST /v1/web/search",
                "GET /v1/web/runs/{run_id}",
                "POST /v1/web/runs/{run_id}/resume",
            ),
        },
    ),
    "brave_search_provider": (
        {
            "path": "src/triple_hybrid_rag/api/web.py",
            "symbols": ("build_web_router", "WebSearchRequest", "context.search_factory"),
            "routes": (
                "POST /v1/web/search",
                "GET /v1/web/runs/{run_id}",
                "POST /v1/web/runs/{run_id}/resume",
            ),
        },
    ),
    "exa_search_provider": (
        {
            "path": "src/triple_hybrid_rag/api/web.py",
            "symbols": ("build_web_router", "WebSearchRequest", "context.search_factory"),
            "routes": (
                "POST /v1/web/search",
                "GET /v1/web/runs/{run_id}",
                "POST /v1/web/runs/{run_id}/resume",
            ),
        },
    ),
}
for _web_search_capability_id, _web_search_api_bindings in _WEB_SEARCH_API_BINDINGS.items():
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_web_search_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_web_search_capability_id, {}),
        "API": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_web_search_capability_id, {}).get("API", ()),
            *_web_search_api_bindings,
        ),
    }

_GRAPH_OPERATIONS_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/graph_operations.py",
            "symbols": (
                "build_graph_operations_router",
                "provider_status_endpoint",
                "provenance_url_health_endpoint",
                "cascade_reevaluate_endpoint",
                "temporal_decay_endpoint",
                "append_event_endpoint",
                "replay_events_endpoint",
            ),
            "routes": (
                "GET /v1/graphs/provider-status",
                "POST /v1/graphs/provenance-url-health",
                "POST /v1/graphs/cascade-reevaluate",
                "POST /v1/graphs/temporal-decay",
                "POST /v1/graphs/events",
                "GET /v1/graphs/events/replay",
            ),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/GraphViewer.tsx",
            "symbols": ("GraphViewer", "cascadeReevaluate", "appendGraphEvent"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": (
                "providerStatus",
                "provenanceUrlHealth",
                "cascadeReevaluate",
                "temporalDecay",
                "appendGraphEvent",
                "replayGraphEvents",
            ),
        },
    ),
}
_GRAPH_OPERATION_CLI_BINDINGS_BY_CAPABILITY: dict[str, tuple[dict[str, Any], ...]] = {
    "per_triple_provenance": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-evidence-localize",
                "graph_evidence_localize_payload",
            ),
        },
    ),
    "cascade_re_evaluation": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-cascade-reevaluate",
                "graph_cascade_reevaluate_payload",
            ),
        },
    ),
    "temporal_decay_by_information_type": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-temporal-decay",
                "graph_temporal_decay_payload",
            ),
        },
    ),
    "event_sourced_graph": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-event-append",
                "graph-event-replay",
                "graph_event_append_payload",
                "graph_event_replay_payload",
            ),
        },
    ),
    "entity_extraction_ner_plus_relations": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": ("register_graph_commands", "graph-extract", "graph_extract_payload"),
        },
    ),
    "ontology_suggestions": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-ontology-suggest",
                "graph_ontology_suggest_payload",
            ),
        },
    ),
    "graph_promotion": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-fact-promote",
                "graph_fact_promote_payload",
            ),
        },
    ),
    "contested_graph_with_blind_voting": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-vote-tally",
                "graph-claim-dispute",
                "graph_vote_tally_payload",
                "graph_claim_dispute_payload",
            ),
        },
    ),
    "contradiction_detection": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-contradictions",
                "graph_contradictions_payload",
            ),
        },
    ),
    "claim_chains": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-claim-dispute",
                "graph_claim_dispute_payload",
            ),
        },
    ),
    "investigation_queue": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-investigation-enqueue",
                "graph-investigation-next",
                "graph-investigation-status",
                "graph_investigation_enqueue_payload",
                "graph_investigation_next_payload",
                "graph_investigation_status_payload",
            ),
        },
    ),
    "importance_scoring_texxr": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-importance-score",
                "graph_importance_score_payload",
            ),
        },
    ),
    "source_credibility_hierarchy": (
        {
            "path": "src/triple_hybrid_rag/cli_graph.py",
            "symbols": (
                "register_graph_commands",
                "graph-credibility-score",
                "graph_credibility_score_payload",
            ),
        },
    ),
}
for _graph_operations_capability_id in (
    "per_triple_provenance",
    "cascade_re_evaluation",
    "temporal_decay_by_information_type",
    "event_sourced_graph",
    "entity_extraction_ner_plus_relations",
    "ontology_suggestions",
    "graph_promotion",
    "contested_graph_with_blind_voting",
    "contradiction_detection",
    "claim_chains",
    "investigation_queue",
    "importance_scoring_texxr",
    "source_credibility_hierarchy",
):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_graph_operations_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_graph_operations_capability_id, {}),
        "CLI": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_graph_operations_capability_id, {}).get(
                "CLI", ()
            ),
            *_GRAPH_OPERATION_CLI_BINDINGS_BY_CAPABILITY[_graph_operations_capability_id],
        ),
        "API": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_graph_operations_capability_id, {}).get(
                "API", ()
            ),
            *_GRAPH_OPERATIONS_BINDINGS["API"],
        ),
        "dashboard": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_graph_operations_capability_id, {}).get(
                "dashboard", ()
            ),
            *_GRAPH_OPERATIONS_BINDINGS["dashboard"],
        ),
    }

_MEMORY_GRAPHITI_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/memory_graphiti.py",
            "symbols": ("GraphitiMemoryStore", "_graphiti_add_episode_payload"),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/memory.py",
            "symbols": ("build_memory_router", "create_memory_endpoint", "search_memory_endpoint"),
            "routes": ("POST /v1/memory", "POST /v1/memory/search", "GET /v1/memory/export"),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_memory_request", "build_memory_router"),
            "routes": ("POST /v1/memory", "POST /v1/memory/search", "GET /v1/memory/export"),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["graphiti_memory"] = _MEMORY_GRAPHITI_BINDINGS

_WEB_FEED_SOURCE_API_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "gdelt_event_ingestion": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("FeedCoordinatorApiRequest", "v1_feed_coordinator_poll", "gdelt_query"),
            "routes": ("POST /v1/ingestion/feeds", "POST /v1/ingestion/feeds/poll"),
        },
    ),
    "rss_feed_ingestion": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("FeedCoordinatorApiRequest", "v1_feed_coordinator_poll", "feed_urls"),
            "routes": ("POST /v1/ingestion/feeds", "POST /v1/ingestion/feeds/poll"),
        },
    ),
    "bluesky_jetstream": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("FeedCoordinatorApiRequest", "v1_feed_coordinator_poll", "bluesky_topics"),
            "routes": ("POST /v1/ingestion/feeds", "POST /v1/ingestion/feeds/poll"),
        },
    ),
    "prediction_markets": (
        {
            "path": "dashboard/backend/main.py",
            "symbols": (
                "FeedCoordinatorApiRequest",
                "v1_feed_coordinator_poll",
                "markets_query",
                "markets_source",
            ),
            "routes": ("POST /v1/ingestion/feeds", "POST /v1/ingestion/feeds/poll"),
        },
    ),
}
for _web_feed_capability_id, _web_feed_api_bindings in _WEB_FEED_SOURCE_API_BINDINGS.items():
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_web_feed_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_web_feed_capability_id, {}),
        "API": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_web_feed_capability_id, {}).get("API", ()),
            *_web_feed_api_bindings,
        ),
    }

_GOVERNANCE_LINT_CLI_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/cli.py",
        "symbols": ("GOVERNANCE_COMMANDS", "lint", "_run_governance"),
    },
    {
        "path": "src/triple_hybrid_rag/governance/framework.py",
        "symbols": ("GOVERNANCE_COMMANDS", "run_governance_command", "lint"),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["tool_validation_harness"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("tool_validation_harness", {}),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("tool_validation_harness", {}).get("CLI", ()),
        *_GOVERNANCE_LINT_CLI_BINDINGS,
        {
            "path": "src/triple_hybrid_rag/governance/lint.py",
            "symbols": (
                "run_lint",
                "_validate_repository_tool_contracts",
                "_lint_tool_validation_report",
            ),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["capability_registry"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("capability_registry", {}),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("capability_registry", {}).get("CLI", ()),
        *_GOVERNANCE_LINT_CLI_BINDINGS,
        {
            "path": "src/triple_hybrid_rag/governance/lint.py",
            "symbols": (
                "feature_completion_records",
                "_lint_capability_metadata_contract",
            ),
        },
    ),
}


_OPERATIONS_CLI_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "end_to_end_platform_tests": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("register_operations_commands", "run_operations_command"),
            "routes": ("operations e2e-status",),
        },
    ),
    "tenant_isolation": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("register_operations_commands", "run_operations_command"),
            "routes": ("operations tenant-context",),
        },
    ),
    "secret_redaction": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("redact_payload", "run_operations_command"),
            "routes": ("operations redact",),
        },
    ),
    "observability_otel": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("RetrievalObservabilityConfig", "run_operations_command"),
            "routes": ("operations observability-status", "operations trace-export"),
        },
    ),
    "langfuse_observability": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("RetrievalObservabilityConfig", "run_operations_command"),
            "routes": ("operations observability-status",),
        },
    ),
    "query_traces": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": (
                "RedactedObservabilityService",
                "query_trace_to_dict",
                "run_operations_command",
            ),
            "routes": ("operations trace-export",),
        },
    ),
    "rate_limiting": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": (
                "RateLimiter",
                "RateLimitPolicy",
                "RateLimitScope",
                "run_operations_command",
            ),
            "routes": ("operations rate-limit-check",),
        },
    ),
    "request_id_middleware": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("bind_request_id", "get_request_id", "run_operations_command"),
            "routes": ("operations request-id",),
        },
    ),
    "config_migration_for_legacy_keys": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("migrate_legacy_config_keys", "run_operations_command"),
            "routes": ("operations config-migrate",),
        },
    ),
    "config_file_toml_alternative": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("RAGConfig", "run_operations_command"),
            "routes": ("operations toml-check",),
        },
    ),
    "fastapi_openapi_docs": (
        {
            "path": "src/triple_hybrid_rag/cli_operations.py",
            "symbols": ("run_operations_command",),
            "routes": ("operations openapi-export",),
        },
    ),
}
for _operations_capability_id, _operations_cli_bindings in _OPERATIONS_CLI_BINDINGS.items():
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_operations_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_operations_capability_id, {}),
        "CLI": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_operations_capability_id, {}).get("CLI", ()),
            *_operations_cli_bindings,
        ),
    }

_LEDGER_EXPLICIT_INTERFACE_BINDINGS["dashboard_feedback"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("dashboard_feedback", {}),
    "library": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("dashboard_feedback", {}).get("library", ()),
        {
            "path": "src/triple_hybrid_rag/feedback.py",
            "symbols": (
                "DashboardFeedbackRepository",
                "FeedbackSubmission",
                "FeedbackValidationError",
                "validate_feedback_submission",
            ),
        },
    ),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("dashboard_feedback", {}).get("CLI", ()),
        {
            "path": "src/triple_hybrid_rag/cli.py",
            "symbols": ("register_feedback_commands", "feedback"),
            "routes": ("feedback submit",),
        },
        {
            "path": "src/triple_hybrid_rag/cli_feedback.py",
            "symbols": ("register_feedback_commands", "run_feedback_command"),
            "routes": ("feedback submit",),
        },
    ),
}

_LEDGER_EXPLICIT_INTERFACE_BINDINGS["request_id_middleware"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("request_id_middleware", {}),
    "library": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("request_id_middleware", {}).get("library", ()),
        {
            "path": "src/triple_hybrid_rag/observability.py",
            "symbols": ("new_request_id", "bind_request_id", "get_request_id"),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["fastapi_openapi_docs"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("fastapi_openapi_docs", {}),
    "library": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("fastapi_openapi_docs", {}).get("library", ()),
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("app",),
            "routes": ("GET /openapi.json",),
        },
    ),
}

_GOVERNANCE_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/governance.py",
        "symbols": (
            "AuthorizedGovernanceContext",
            "GovernanceReportRequest",
            "build_governance_router",
        ),
        "routes": (
            "GET /v1/governance/commands",
            "POST /v1/governance/reports",
            "GET /v1/governance/reports",
            "GET /v1/governance/reports/{report_id}",
        ),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("_authorize_governance_request", "build_governance_router"),
        "routes": (
            "GET /v1/governance/commands",
            "POST /v1/governance/reports",
            "GET /v1/governance/reports",
            "GET /v1/governance/reports/{report_id}",
        ),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["governance_cli_v1"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("governance_cli_v1", {}),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("governance_cli_v1", {}).get("API", ()),
        *_GOVERNANCE_API_BINDINGS,
    ),
}

_AGENT_LOOP_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/orchestration.py",
        "symbols": ("build_orchestration_router", "AuthorizedOrchestrationContext"),
        "routes": (
            "POST /v1/agents/loop",
            "GET /v1/agents/loop/{job_id}",
            "POST /v1/agents/loop/{job_id}/resume",
        ),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("build_orchestration_router", "_authorize_orchestration_request"),
        "routes": ("POST /v1/agents/loop",),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["autonomous_orchestration_loop"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("autonomous_orchestration_loop", {}),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("autonomous_orchestration_loop", {}).get(
            "API", ()
        ),
        *_AGENT_LOOP_API_BINDINGS,
    ),
}

_OPERATIONS_DASHBOARD_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "dual_platform_parallel_execution": (
        {
            "path": "dashboard/frontend/src/components/BidirectionalChat.tsx",
            "symbols": ("runDualPlatform", "dualPlatformRuns", "Dual platform"),
            "routes": (
                "GET /v1/agents/dual-platform/platforms",
                "POST /v1/agents/dual-platform/runs",
            ),
        },
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("dualPlatformStatus", "Dual-platform workforce", "runDualPlatform"),
            "routes": (
                "GET /v1/agents/dual-platform/platforms",
                "POST /v1/agents/dual-platform/runs",
            ),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("listDualPlatformPlatforms", "runDualPlatformTask"),
            "routes": (
                "GET /v1/agents/dual-platform/platforms",
                "POST /v1/agents/dual-platform/runs",
            ),
        },
    ),
    "mcp_read_only_adapter": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("/v1/mcp/status", "mcpStatus", "MCP read-only adapter"),
            "routes": ("GET /v1/mcp/status",),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("getOptionalOperationalStatus",),
            "routes": ("GET /v1/mcp/status",),
        },
    ),
    "https_with_tls": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("/v1/security/tls/status", "tlsStatus", "TLS"),
            "routes": ("GET /v1/security/tls/status",),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("getOptionalOperationalStatus",),
            "routes": ("GET /v1/security/tls/status",),
        },
    ),
    "observability_otel": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": (
                "rag_retrieval_observability_export_enabled",
                "rag_retrieval_observability_export_sinks",
                "rag_retrieval_observability_service_name",
                "Langfuse observability",
            ),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("getLangfuseReport", "getLangfuseExportPreview", "getConfig"),
            "routes": (
                "GET /v1/observability/langfuse/status",
                "POST /v1/observability/langfuse/export-preview",
                "GET /api/config",
            ),
        },
    ),
    "rate_limiting": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("/v1/admin/rate-limit/status", "rateStatus", "Rate limiting"),
            "routes": ("GET /v1/admin/rate-limit/status",),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("getOptionalOperationalStatus",),
            "routes": ("GET /v1/admin/rate-limit/status",),
        },
    ),
    "vault_governance_agent_schema_md": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": (
                "Vault governance",
                "runVaultGovernanceReport",
                "reloadVaultGovernancePolicy",
            ),
            "routes": ("GET /v1/vault-governance/policy", "POST /v1/vault-governance/reports"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("getVaultGovernancePolicy", "runVaultGovernanceReport"),
            "routes": ("GET /v1/vault-governance/policy", "POST /v1/vault-governance/reports"),
        },
    ),
    "docker_runtime_management": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("Docker runtime", "dockerRuntime", "setDockerWorkerDrain"),
            "routes": (
                "GET /v1/admin/docker/status",
                "POST /v1/admin/docker/drain",
                "POST /v1/admin/docker/resume",
            ),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("getDockerRuntimeStatus", "setDockerWorkerDrain"),
            "routes": (
                "GET /v1/admin/docker/status",
                "POST /v1/admin/docker/drain",
                "POST /v1/admin/docker/resume",
            ),
        },
    ),
    "budget_enforcement_agent": (
        {
            "path": "dashboard/frontend/src/components/AutonomousLoopPanel.tsx",
            "symbols": ("AgentBudgetPanel", "Reload Current Budget", "Reset Budget Session"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useAgentBudget", "getCurrentBudgetSession", "resetBudgetSession"),
            "routes": (
                "GET /v1/agents/budget/current",
                "GET /v1/agents/budget/sessions/{session_id}",
                "POST /v1/agents/budget/sessions/{session_id}/reset",
            ),
        },
    ),
    "human_in_the_loop": (
        {
            "path": "dashboard/frontend/src/components/AutonomousLoopPanel.tsx",
            "symbols": ("HumanReviewPanel", "Approve Review", "Reject Review"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useHumanReviews", "listHumanReviews", "decideHumanReview"),
            "routes": (
                "GET /v1/agents/human-reviews",
                "GET /v1/agents/human-reviews/{review_id}",
                "POST /v1/agents/human-reviews/{review_id}/decision",
            ),
        },
    ),
    "autonomous_orchestration_loop": (
        {
            "path": "dashboard/frontend/src/components/AutonomousLoopPanel.tsx",
            "symbols": ("AutonomousLoopPanel", "Submit Loop", "Resume Loop", "Stop Loop"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useOrchestrationLoop", "submitLoop", "resumeLoopJob", "stopLoopJob"),
            "routes": (
                "POST /v1/agents/loop",
                "GET /v1/agents/loop/{job_id}",
                "POST /v1/agents/loop/{job_id}/resume",
                "POST /v1/agents/loop/{job_id}/stop",
            ),
        },
        {
            "path": "dashboard/frontend/src/components/BidirectionalChat.tsx",
            "symbols": ("AutonomousLoopPanel",),
        },
    ),
    "2_tier_llm_cost_routing": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": (
                "OperationsGovernancePage",
                "rag_llm_cost_routing_enabled",
                "rag_llm_cheap_model",
                "rag_llm_expensive_model",
                "rag_llm_cost_route_overrides",
            ),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useOperationalStatus", "getProviderConfig", "useConfig"),
            "routes": ("GET /v1/providers/config", "GET /api/config", "PUT /api/config"),
        },
    ),
    "governance_cli_v1": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("OperationsGovernancePage", "Run persisted report", "Reload"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": (
                "getGovernanceCommands",
                "listGovernanceReports",
                "runGovernanceReport",
                "reloadGovernanceReport",
            ),
            "routes": (
                "GET /v1/governance/commands",
                "GET /v1/governance/reports",
                "POST /v1/governance/reports",
                "GET /v1/governance/reports/{report_id}",
            ),
        },
        {
            "path": "dashboard/frontend/src/App.tsx",
            "symbols": ("OperationsGovernancePage", "operations"),
        },
    ),
    "secret_redaction": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": (
                "OperationsGovernancePage",
                "Governance redaction preview",
                "runRedactionPreview",
            ),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("previewRedaction", "RedactionPreviewResponse"),
            "routes": ("POST /v1/security/redaction/preview",),
        },
    ),
    "dashboard_feedback": (
        {
            "path": "dashboard/frontend/src/components/FeedbackControls.tsx",
            "symbols": ("FeedbackControls", "submitFeedback"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("useFeedback", "submitFeedback"),
            "routes": ("POST /v1/feedback",),
        },
        {
            "path": "dashboard/frontend/src/components/QueryInterface.tsx",
            "symbols": ("FeedbackControls",),
        },
        {
            "path": "dashboard/frontend/src/components/RagStudio.tsx",
            "symbols": ("FeedbackControls",),
        },
        {
            "path": "dashboard/frontend/src/components/HistoryPanel.tsx",
            "symbols": ("FeedbackControls",),
        },
    ),
    "request_id_middleware": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("probeRequestId", "x_request_id", "Probe Request ID"),
        },
    ),
    "temporal_workflows": (
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": ("Durable workflow controls", "submitWorkflow", "workflowDecision"),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": (
                "getWorkflowStatus",
                "listWorkflowJobs",
                "submitWorkflowJob",
                "decideWorkflowJob",
            ),
            "routes": (
                "GET /v1/workflows/status",
                "GET /v1/workflows/jobs",
                "POST /v1/workflows/jobs",
                "GET /v1/workflows/jobs/{job_id}",
                "POST /v1/workflows/jobs/{job_id}/cancel",
                "POST /v1/workflows/jobs/{job_id}/retry",
            ),
        },
    ),
}
for (
    _operations_dashboard_capability_id,
    _operations_dashboard_bindings,
) in _OPERATIONS_DASHBOARD_BINDINGS.items():
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_operations_dashboard_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_operations_dashboard_capability_id, {}),
        "dashboard": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_operations_dashboard_capability_id, {}).get(
                "dashboard", ()
            ),
            *_operations_dashboard_bindings,
        ),
    }

_WORKFLOW_CONTROLS_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/workflows.py",
        "symbols": (
            "AuthorizedWorkflowControlContext",
            "WorkflowSubmitRequest",
            "build_workflows_router",
        ),
        "routes": (
            "GET /v1/workflows/status",
            "GET /v1/workflows/jobs",
            "POST /v1/workflows/jobs",
            "GET /v1/workflows/jobs/{job_id}",
            "POST /v1/workflows/jobs/{job_id}/cancel",
            "POST /v1/workflows/jobs/{job_id}/retry",
        ),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("_authorize_workflow_controls_request", "build_workflows_router"),
        "routes": (
            "GET /v1/workflows/status",
            "GET /v1/workflows/jobs",
            "POST /v1/workflows/jobs",
            "GET /v1/workflows/jobs/{job_id}",
            "POST /v1/workflows/jobs/{job_id}/cancel",
            "POST /v1/workflows/jobs/{job_id}/retry",
        ),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["research.dag_execution_plans"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("research.dag_execution_plans", {}),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("research.dag_execution_plans", {}).get("CLI", ()),
        {
            "path": "src/triple_hybrid_rag/cli_dag.py",
            "symbols": (
                "register_dag_commands",
                "run_dag_command",
                "parse_dag_plan",
                "load_dag_plan",
            ),
            "routes": (
                "dag validate",
                "dag submit",
                "dag execute",
                "dag status",
            ),
        },
        {
            "path": "src/triple_hybrid_rag/cli.py",
            "symbols": ("register_dag_commands", "run_dag_command"),
            "routes": ("dag",),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["temporal_workflows"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("temporal_workflows", {}),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("temporal_workflows", {}).get("CLI", ()),
        {
            "path": "src/triple_hybrid_rag/cli_workflows.py",
            "symbols": (
                "register_workflow_commands",
                "run_workflow_command",
                "workflow_backend_status",
            ),
            "routes": (
                "workflows status",
                "workflows jobs",
                "workflows submit",
                "workflows cancel",
                "workflows retry",
            ),
        },
        {
            "path": "src/triple_hybrid_rag/cli.py",
            "symbols": ("register_workflow_commands", "run_workflow_command"),
            "routes": ("workflows",),
        },
    ),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("temporal_workflows", {}).get("API", ()),
        *_WORKFLOW_CONTROLS_API_BINDINGS,
    ),
}

_STRUCTURED_OUTPUT_INTERFACE_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "library": (
        {
            "path": "src/triple_hybrid_rag/core/structured_output.py",
            "symbols": (
                "StructuredOutputMixin",
                "openai_json_schema_response_format",
                "validate_json_schema",
                "validate_json_schema_output",
            ),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/structured_output.py",
            "symbols": ("AuthorizedStructuredOutputContext", "build_structured_output_router"),
            "routes": ("POST /v1/providers/structured-output",),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_structured_output_request", "build_structured_output_router"),
            "routes": ("POST /v1/providers/structured-output",),
        },
    ),
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/ProvidersPage.tsx",
            "symbols": (
                "Structured output",
                "generateStructuredOutput",
                "structured-output-schema",
            ),
            "routes": ("POST /v1/providers/structured-output",),
        },
        {
            "path": "dashboard/frontend/src/hooks/useApi.ts",
            "symbols": ("generateStructuredOutput", "StructuredOutputRequest"),
            "routes": ("POST /v1/providers/structured-output",),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["grammar_constrained_llm_output"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("grammar_constrained_llm_output", {}),
    "library": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("grammar_constrained_llm_output", {}).get(
            "library", ()
        ),
        *_STRUCTURED_OUTPUT_INTERFACE_BINDINGS["library"],
    ),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("grammar_constrained_llm_output", {}).get(
            "API", ()
        ),
        *_STRUCTURED_OUTPUT_INTERFACE_BINDINGS["API"],
    ),
    "dashboard": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("grammar_constrained_llm_output", {}).get(
            "dashboard", ()
        ),
        *_STRUCTURED_OUTPUT_INTERFACE_BINDINGS["dashboard"],
    ),
}

_LANGFUSE_OBSERVABILITY_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/observability.py",
        "symbols": (
            "AuthorizedObservabilityContext",
            "LangfuseExportPreviewRequest",
            "build_observability_router",
        ),
        "routes": (
            "GET /v1/observability/langfuse/status",
            "GET /v1/observability/langfuse/report",
            "POST /v1/observability/langfuse/export-preview",
        ),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("_authorize_observability_request", "build_observability_router"),
        "routes": (
            "GET /v1/observability/langfuse/status",
            "GET /v1/observability/langfuse/report",
            "POST /v1/observability/langfuse/export-preview",
        ),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["langfuse_observability"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("langfuse_observability", {}),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("langfuse_observability", {}).get("API", ()),
        *_LANGFUSE_OBSERVABILITY_API_BINDINGS,
    ),
    "dashboard": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("langfuse_observability", {}).get("dashboard", ()),
        {
            "path": "dashboard/frontend/src/components/OperationsGovernancePage.tsx",
            "symbols": (
                "Langfuse observability",
                "/v1/observability/langfuse/status",
                "api_langfuse",
                "api_readiness",
            ),
            "routes": ("GET /v1/observability/langfuse/status",),
        },
    ),
}

_VAULT_GOVERNANCE_INTERFACE_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "CLI": (
        {
            "path": "src/triple_hybrid_rag/cli_vault.py",
            "symbols": ("register_vault_commands", "run_vault_governance"),
            "routes": ("vault-governance",),
        },
        {
            "path": "src/triple_hybrid_rag/cli.py",
            "symbols": ("run_vault_governance",),
            "routes": ("vault-governance",),
        },
    ),
    "API": (
        {
            "path": "src/triple_hybrid_rag/api/vault_governance.py",
            "symbols": ("AuthorizedVaultGovernanceContext", "build_vault_governance_router"),
            "routes": (
                "GET /v1/vault-governance/policy",
                "POST /v1/vault-governance/reports",
                "GET /v1/vault-governance/reports",
                "GET /v1/vault-governance/reports/{report_id}",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("_authorize_vault_governance_request", "build_vault_governance_router"),
            "routes": (
                "GET /v1/vault-governance/policy",
                "POST /v1/vault-governance/reports",
                "GET /v1/vault-governance/reports",
                "GET /v1/vault-governance/reports/{report_id}",
            ),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["vault_governance_agent_schema_md"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("vault_governance_agent_schema_md", {}),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("vault_governance_agent_schema_md", {}).get(
            "CLI", ()
        ),
        *_VAULT_GOVERNANCE_INTERFACE_BINDINGS["CLI"],
    ),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("vault_governance_agent_schema_md", {}).get(
            "API", ()
        ),
        *_VAULT_GOVERNANCE_INTERFACE_BINDINGS["API"],
    ),
}

_DOCKER_RUNTIME_INTERFACE_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "CLI": (
        {
            "path": "src/triple_hybrid_rag/cli.py",
            "symbols": (
                "get_docker_runtime_manager",
                "workers status",
                "workers drain",
                "workers resume",
            ),
            "routes": ("workers status", "workers drain", "workers resume"),
        },
    ),
    "API": (
        {
            "path": "dashboard/backend/docker_runtime_api.py",
            "symbols": ("DockerWorkerControlRequest", "build_docker_runtime_router"),
            "routes": (
                "GET /v1/admin/docker/status",
                "POST /v1/admin/docker/drain",
                "POST /v1/admin/docker/resume",
            ),
        },
        {
            "path": "dashboard/backend/main.py",
            "symbols": ("build_docker_runtime_router", "_authorize_admin_runtime_request"),
            "routes": (
                "GET /v1/admin/docker/status",
                "POST /v1/admin/docker/drain",
                "POST /v1/admin/docker/resume",
            ),
        },
    ),
}
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["docker_runtime_management"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("docker_runtime_management", {}),
    "CLI": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("docker_runtime_management", {}).get("CLI", ()),
        *_DOCKER_RUNTIME_INTERFACE_BINDINGS["CLI"],
    ),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("docker_runtime_management", {}).get("API", ()),
        *_DOCKER_RUNTIME_INTERFACE_BINDINGS["API"],
    ),
}

_CHANGEDETECTION_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/web_monitoring.py",
        "symbols": (
            "AuthorizedWebMonitoringContext",
            "ChangedetectionRunRequest",
            "build_web_monitoring_router",
            "configured_changedetection_profiles",
        ),
        "routes": (
            "GET /v1/web/monitoring/changedetection",
            "POST /v1/web/monitoring/changedetection",
            "GET /v1/web/monitoring/changedetection/{run_id}",
        ),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("_authorize_web_monitoring_request", "build_web_monitoring_router"),
        "routes": (
            "GET /v1/web/monitoring/changedetection",
            "POST /v1/web/monitoring/changedetection",
            "GET /v1/web/monitoring/changedetection/{run_id}",
        ),
    },
)
_LEDGER_EXPLICIT_INTERFACE_BINDINGS["institutional_monitoring_changedetection_io"] = {
    **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get("institutional_monitoring_changedetection_io", {}),
    "API": (
        *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(
            "institutional_monitoring_changedetection_io", {}
        ).get("API", ()),
        *_CHANGEDETECTION_API_BINDINGS,
    ),
}

_WEB_FETCH_API_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "src/triple_hybrid_rag/api/web.py",
        "symbols": ("build_web_router", "WebFetchRequest", "AuthorizedWebContext"),
        "routes": (
            "POST /v1/web/fetch",
            "GET /v1/web/runs/{run_id}",
            "POST /v1/web/runs/{run_id}/resume",
        ),
    },
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("build_web_router", "_authorize_web_request"),
        "routes": ("POST /v1/web/fetch",),
    },
)
for _web_fetch_capability_id in ("web_search_security_ssrf_url_validation", "web_fetch"):
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_web_fetch_capability_id] = {
        **_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_web_fetch_capability_id, {}),
        "API": (
            *_LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(_web_fetch_capability_id, {}).get("API", ()),
            *_WEB_FETCH_API_BINDINGS,
        ),
    }

_ANALYTICS_BINDINGS: dict[str, tuple[dict[str, Any], ...]] = {
    "dashboard": (
        {
            "path": "dashboard/frontend/src/components/AnalyticsPanel.tsx",
            "symbols": ("AnalyticsPanel", "engines"),
        },
    ),
}
_ANALYTICS_ROUTES: dict[str, tuple[str, str]] = {
    "monte_carlo_simulation": ("analytics_monte_carlo", "POST /v1/analytics/monte-carlo"),
    "bayesian_networks_plus_do_calculus": ("analytics_causal", "POST /v1/analytics/causal"),
    "network_centrality_plus_contagion": ("analytics_centrality", "POST /v1/analytics/centrality"),
    "extreme_value_theory_tail_risk": ("analytics_tail_risk", "POST /v1/analytics/tail-risk"),
    "hidden_markov_models_regime_detection": ("analytics_regime", "POST /v1/analytics/regime"),
    "information_theory_metrics": ("analytics_info_metrics", "POST /v1/analytics/info-metrics"),
    "granger_causality_plus_var": ("analytics_time_series", "POST /v1/analytics/time-series"),
    "copula_models_joint_tail_risk": ("analytics_copula", "POST /v1/analytics/copula"),
    "game_theory_nash_equilibrium": ("analytics_game_theory", "POST /v1/analytics/game-theory"),
    "evidence_chain_confidence_computation": (
        "analytics_evidence_chain_confidence",
        "POST /v1/analytics/evidence-chain-confidence",
    ),
    "brier_score_calibration": (
        "analytics_brier_calibration",
        "POST /v1/analytics/brier-calibration",
    ),
}
_ANALYTICS_RUN_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "path": "dashboard/backend/main.py",
        "symbols": ("list_analytics_runs", "get_analytics_run", "AnalyticsRunRepository"),
        "routes": ("GET /v1/analytics/runs", "GET /v1/analytics/runs/{run_id}"),
    },
)
for _analytics_capability_id, (_symbol, _route) in _ANALYTICS_ROUTES.items():
    _LEDGER_EXPLICIT_INTERFACE_BINDINGS[_analytics_capability_id] = {
        "API": (
            {
                "path": "dashboard/backend/main.py",
                "symbols": (_symbol,),
                "routes": (_route,),
            },
            *_ANALYTICS_RUN_BINDINGS,
        ),
        **_ANALYTICS_BINDINGS,
    }


def _ledger_interface_bindings(
    capability_ids: set[str],
) -> dict[str, list[dict[str, Any]]]:
    bindings: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    for capability_id in capability_ids:
        for interface, items in _LEDGER_EXPLICIT_INTERFACE_BINDINGS.get(capability_id, {}).items():
            for item in items:
                path = str(item.get("path") or "")
                if not path or _is_test_evidence_path(path) or not _evidence_path(path).exists():
                    continue
                symbols = tuple(str(symbol) for symbol in item.get("symbols", ()))
                routes = tuple(str(route) for route in item.get("routes", ()))
                identity = (interface, path, symbols, routes)
                if identity in seen:
                    continue
                seen.add(identity)
                binding = dict(item)
                binding["path"] = path
                binding["interface"] = interface
                bindings.setdefault(interface, []).append(binding)
    return {
        interface: sorted(values, key=lambda item: (str(item["path"]), str(item.get("symbols"))))
        for interface, values in sorted(bindings.items())
    }


def _ledger_interface_binding_paths(
    interface_bindings: Mapping[str, list[dict[str, Any]]],
) -> list[str]:
    return sorted(
        {
            str(item.get("path") or "")
            for items in interface_bindings.values()
            for item in items
            if item.get("path")
        }
    )


def _merge_interface_evidence(
    inferred: Mapping[str, list[str]],
    interface_bindings: Mapping[str, list[dict[str, Any]]],
) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {interface: list(paths) for interface, paths in inferred.items()}
    for interface, items in interface_bindings.items():
        for item in items:
            path = str(item.get("path") or "")
            if path:
                merged.setdefault(interface, []).append(path)
    return {interface: sorted(set(paths)) for interface, paths in merged.items() if paths}


def _filter_declared_interface_paths(
    interface_paths: Mapping[str, list[str]], declared_interfaces: list[str]
) -> dict[str, list[str]]:
    declared = set(declared_interfaces)
    return {
        interface: sorted(set(paths))
        for interface, paths in interface_paths.items()
        if interface in declared and paths
    }


def _filter_declared_interface_bindings(
    interface_bindings: Mapping[str, list[dict[str, Any]]], declared_interfaces: list[str]
) -> dict[str, list[dict[str, Any]]]:
    declared = set(declared_interfaces)
    return {
        interface: list(items)
        for interface, items in interface_bindings.items()
        if interface in declared and items
    }


def _ledger_interface_evidence(paths: list[str]) -> dict[str, list[str]]:
    interface_paths: dict[str, list[str]] = {
        "library": [],
        "CLI": [],
        "API": [],
        "dashboard": [],
    }
    for path in paths:
        if _is_test_evidence_path(path):
            continue
        if path.startswith("src/triple_hybrid_rag/"):
            interface_paths["library"].append(path)
        if path in {
            "src/triple_hybrid_rag/cli.py",
            "src/triple_hybrid_rag/cli_quality.py",
            "src/triple_hybrid_rag/cli_vault.py",
            "src/triple_hybrid_rag/dev.py",
        } or path.startswith("src/triple_hybrid_rag/governance/"):
            interface_paths["CLI"].append(path)
        if (
            path.startswith("dashboard/backend/")
            or path.startswith("src/triple_hybrid_rag/api/")
            or path
            in {
                "src/triple_hybrid_rag/mcp_adapter.py",
                "src/triple_hybrid_rag/mcp_contract.py",
            }
        ):
            interface_paths["API"].append(path)
        if path.startswith("dashboard/frontend/"):
            interface_paths["dashboard"].append(path)
    return {
        interface: sorted(set(values)) for interface, values in interface_paths.items() if values
    }


def _missing_declared_interfaces(
    declared_interfaces: list[str], interface_evidence: Mapping[str, list[str]]
) -> list[str]:
    return [interface for interface in declared_interfaces if interface not in interface_evidence]


_RETRIEVAL_QUALITY_METRIC_REQUIREMENTS: dict[str, Any] = {
    "required_metrics": ("ndcg", "mrr", "recall"),
    "threshold_version": _GATE_THRESHOLD_VERSION,
    "metric_thresholds": {
        "ndcg": {"min": _CANONICAL_GATE_THRESHOLDS["ndcg"]},
        "mrr": {"min": _CANONICAL_GATE_THRESHOLDS["mrr"]},
        "recall": {"min": _CANONICAL_GATE_THRESHOLDS["recall"]},
    },
    "sources": (
        "src/triple_hybrid_rag/evaluation/harness.py:_REQUIRED_RETRIEVAL_METRICS",
        "src/triple_hybrid_rag/evaluation/harness.py:_CANONICAL_GATE_THRESHOLDS",
        "src/triple_hybrid_rag/capabilities.py:_GATE_THRESHOLD_VERSION",
    ),
}


_GRAPH_WRITE_SERIALIZATION_METRIC_REQUIREMENTS: dict[str, Any] = {
    "required_metrics": (
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
        "p95_latency_ms",
    ),
    "threshold_version": _GRAPH_WRITE_SERIALIZATION_THRESHOLD_VERSION,
    "metric_thresholds": _GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS,
    "sources": (
        "src/triple_hybrid_rag/capabilities.py:_GRAPH_WRITE_SERIALIZATION_THRESHOLD_VERSION",
        "src/triple_hybrid_rag/capabilities.py:_GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS",
        "src/triple_hybrid_rag/capabilities.py:CAPABILITY_REGISTRY.graph_write_serialization.latency_cost_budget",
    ),
}


_ANALYTICS_ACCEPTANCE_REQUIREMENT: dict[str, Any] = {
    "dependencies": ("analytics_run_store", "tenant_scoped_pool"),
    "storage_tables": ("rag_analytics_runs",),
    "sources": (
        "src/triple_hybrid_rag/analytics/repository.py:AnalyticsRunRepository",
        "dashboard/backend/main.py:_run_durable_analytics",
        "database/migrations/V009__workflow_leases_and_analytics.sql:rag_analytics_runs",
    ),
}


_FEATURE_ACCEPTANCE_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "code_wiki_export": {
        "dependencies": ("tenant_scoped_pool", "code_graph_store"),
        "storage_tables": (
            "rag_code_files",
            "rag_code_modules",
            "rag_code_symbols",
            "rag_code_edges",
        ),
        "storage_resources": ("filesystem:wiki_export_bundle",),
        "sources": (
            "src/triple_hybrid_rag/export/wiki.py:AsyncPGWikiExportSnapshotRepository",
            "src/triple_hybrid_rag/export/wiki.py:_build_code_wiki_files",
            "src/triple_hybrid_rag/export/wiki.py:write_to_directory",
            "src/triple_hybrid_rag/cli.py:_run_export_wiki",
            "database/migrations/V006__code_and_citation_contracts.sql:rag_code_files",
        ),
    },
    "general_markdown_vault_export": {
        "flags": ("rag_vault_export_enabled",),
        "dependencies": ("tenant_scoped_pool", "wiki_export_snapshot_repository"),
        "storage_tables": (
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
        ),
        "storage_resources": ("filesystem:vault_export_dir",),
        "sources": (
            "src/triple_hybrid_rag/cli_vault.py:run_vault_export",
            "src/triple_hybrid_rag/cli_vault.py:snapshot_documents",
            "src/triple_hybrid_rag/export/wiki.py:AsyncPGWikiExportSnapshotRepository",
            "src/triple_hybrid_rag/export/wiki.py:rag_documents",
            "src/triple_hybrid_rag/export/wiki.py:rag_document_sources",
            "src/triple_hybrid_rag/export/wiki.py:rag_document_collections",
            "src/triple_hybrid_rag/export/wiki.py:rag_child_chunks",
            "src/triple_hybrid_rag/export/wiki.py:rag_chunk_occurrences",
            "src/triple_hybrid_rag/export/wiki.py:rag_entities",
            "src/triple_hybrid_rag/export/wiki.py:rag_relations",
            "src/triple_hybrid_rag/export/wiki.py:rag_entity_mentions",
            "src/triple_hybrid_rag/export/wiki.py:rag_evidence_links",
            "src/triple_hybrid_rag/export/wiki.py:rag_candidate_facts",
            "src/triple_hybrid_rag/export/wiki.py:rag_claims",
            "src/triple_hybrid_rag/export/wiki.py:rag_claim_chains",
            "src/triple_hybrid_rag/export/wiki.py:rag_answer_citations",
            "src/triple_hybrid_rag/export/wiki.py:rag_query_traces",
            "src/triple_hybrid_rag/export/wiki.py:rag_eval_gates",
            "src/triple_hybrid_rag/export/wiki.py:rag_code_files",
            "src/triple_hybrid_rag/export/wiki.py:rag_code_modules",
            "src/triple_hybrid_rag/export/wiki.py:rag_code_symbols",
            "src/triple_hybrid_rag/export/wiki.py:rag_code_edges",
            "src/triple_hybrid_rag/export/vault_export.py:export_vault",
            "src/triple_hybrid_rag/config.py:rag_vault_export_enabled",
            "database/migrations/V002__provenance_and_durable_state.sql:rag_chunk_occurrences",
            "database/migrations/V006__code_and_citation_contracts.sql:rag_code_files",
        ),
    },
    "dual_db_separation": {
        "dependencies": ("workflow_job_store", "workflow_database", "tenant_scoped_pool"),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/workflow_controls.py:resolve_workflow_database",
            "dashboard/backend/workforce_runtime.py:build_workforce_checkpoint_store",
            "src/triple_hybrid_rag/agents/orchestration_runtime.py:workflow_pool",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "continuous_loop_design": {
        "flags": ("rag_loop_enabled",),
        "dependencies": (
            "workflow_job_store",
            "tenant_scoped_pool",
            "workflow_runner",
            "structured_extra",
            "jsonschema",
        ),
        "storage_tables": ("rag_workflow_jobs", "rag_candidate_facts"),
        "sources": (
            "src/triple_hybrid_rag/api/orchestration.py:rag_loop_enabled",
            "src/triple_hybrid_rag/agents/orchestration_runtime.py:DurableOrchestrationRuntime",
            "src/triple_hybrid_rag/workflows.py:AsyncDBWorkflowJobStore",
            "database/schema.sql:rag_workflow_jobs",
            "database/schema.sql:rag_candidate_facts",
        ),
    },
    "file_based_ipc_for_workers": {
        "storage_resources": ("filesystem:ipc_commands_and_responses",),
        "sources": ("src/triple_hybrid_rag/infrastructure/ipc.py:IPCWorker",),
    },
    "symbiotic_reuse": {
        "flags": ("rag_project_oracle_enabled",),
        "storage_resources": ("filesystem:project_oracle_json_exports",),
        "sources": (
            "src/triple_hybrid_rag/integration/project_oracle.py:export_json",
            "src/triple_hybrid_rag/config.py:rag_project_oracle_enabled",
        ),
    },
    "table_aware_ingestion": {
        "flags": ("rag_semantic_chunking_preserve_tables",),
        "dependencies": ("ingestion_job_store", "tenant_scoped_pool", "workflow_job_store"),
        "storage_tables": (
            "rag_documents",
            "rag_parent_chunks",
            "rag_child_chunks",
            "rag_chunk_occurrences",
            "rag_workflow_jobs",
        ),
        "sources": (
            "src/triple_hybrid_rag/ingestion/service.py:WorkflowBackedIngestionJobStore",
            "src/triple_hybrid_rag/ingestion/service.py:_extract_table_metadata",
            "src/triple_hybrid_rag/rag.py:ingest_file",
            "database/schema.sql:rag_chunk_occurrences",
        ),
    },
    "feed_ingestion_rss_gdelt": {
        "flags": (
            "rag_feed_ingestion_enabled",
            "feed_rss_enabled",
            "feed_gdelt_enabled",
        ),
        "dependencies": (
            "audit_event_store",
            "feed_coordinator",
            "tenant_scoped_pool",
            "workflow_job_store",
        ),
        "storage_tables": ("rag_audit_events", "rag_workflow_jobs"),
        "sources": (
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py:AuditFeedStateRepository",
            "dashboard/backend/main.py:_ensure_feed_ingestion_enabled",
            "dashboard/backend/main.py:v1_feed_coordinator_poll",
            "database/schema.sql:rag_audit_events",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "cascade_re_evaluation": {
        "dependencies": ("audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_audit_events",),
        "sources": (
            "src/triple_hybrid_rag/graph/cascade_reeval.py:AuditCascadeReevaluationRepository",
            "src/triple_hybrid_rag/api/graph_operations.py:cascade_reevaluate_payload",
            "database/schema.sql:rag_audit_events",
        ),
    },
    "event_sourced_graph": {
        "dependencies": ("audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_audit_events",),
        "sources": (
            "src/triple_hybrid_rag/graph/event_sourcing.py:AuditEventGraphEventStore",
            "database/schema.sql:rag_audit_events",
        ),
    },
    "investigation_queue": {
        "dependencies": ("audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_audit_events",),
        "sources": (
            "src/triple_hybrid_rag/graph/investigation_queue.py:AsyncAuditInvestigationQueue",
            "database/schema.sql:rag_audit_events",
        ),
    },
    "adversarial_synthesis_protocol": {
        "flags": ("rag_adversarial_synthesis_enabled",),
        "dependencies": ("tenant_scoped_pool", "workflow_job_store", "workflow_runner"),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/api/adversarial.py:_ensure_adversarial_enabled",
            "src/triple_hybrid_rag/api/adversarial.py:LocalDBWorkflowRunner",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "contrarian_agent": {
        "flags": ("rag_adversarial_synthesis_enabled",),
        "dependencies": ("tenant_scoped_pool", "workflow_job_store", "workflow_runner"),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/api/adversarial.py:_ensure_adversarial_enabled",
            "src/triple_hybrid_rag/api/adversarial.py:LocalDBWorkflowRunner",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "monte_carlo_simulation": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "bayesian_networks_plus_do_calculus": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "network_centrality_plus_contagion": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "extreme_value_theory_tail_risk": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "hidden_markov_models_regime_detection": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "information_theory_metrics": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "granger_causality_plus_var": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "copula_models_joint_tail_risk": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "game_theory_nash_equilibrium": _ANALYTICS_ACCEPTANCE_REQUIREMENT,
    "evidence_chain_confidence_computation": {
        **_ANALYTICS_ACCEPTANCE_REQUIREMENT,
        "flags": ("rag_evidence_chain_confidence_enabled",),
        "sources": (
            *_ANALYTICS_ACCEPTANCE_REQUIREMENT["sources"],
            "src/triple_hybrid_rag/graph/evidence_chain.py:compute_evidence_chain_confidence",
            "dashboard/backend/main.py:_analytics_evidence_chain_confidence",
        ),
    },
    "adaptive_fusion": {
        "sources": (
            "src/triple_hybrid_rag/retrieval/adaptive_fusion.py:AdaptiveRRFFusion",
            "src/triple_hybrid_rag/retrieval/adaptive_fusion.py:fuse",
            "tests/test_adaptive_fusion.py",
        ),
    },
    "adaptive_query_routing": {
        "sources": (
            "src/triple_hybrid_rag/retrieval/query_router.py:QueryRouter",
            "src/triple_hybrid_rag/retrieval/query_router.py:route",
            "src/triple_hybrid_rag/retrieval/query_features.py",
            "tests/test_query_features.py",
        ),
    },
    "multimodal_embeddings": {
        "flags": ("rag_multimodal_embedding_enabled",),
        "dependencies": ("embedding_provider", "multimodal_embedder"),
        "sources": (
            "src/triple_hybrid_rag/core/embedder.py:embed_images",
            "src/triple_hybrid_rag/core/embedder.py:embed_mixed",
            "src/triple_hybrid_rag/config.py:rag_multimodal_embedding_enabled",
        ),
    },
    "graph_write_serialization": {
        "storage_tables": ("graph_write_queue",),
        "flags": ("rag_graph_write_queue_enabled",),
        "dependencies": ("postgresql",),
        "metric_requirements": _GRAPH_WRITE_SERIALIZATION_METRIC_REQUIREMENTS,
        "sources": (
            "src/triple_hybrid_rag/graph/durable_queue.py:PostgresGraphWriteQueue",
            "src/triple_hybrid_rag/graph/queued_writer.py:handle_graph_write",
            "src/triple_hybrid_rag/graph/write_runtime.py:ensure_graph_write_allowed",
            "database/migrations/V014__graph_write_queue.sql",
            "tests/test_write_queue.py",
        ),
    },
    "per_triple_provenance": {
        "sources": (
            "src/triple_hybrid_rag/provenance.py:ProvenanceRepository",
            "src/triple_hybrid_rag/graph/evidence_chain.py",
            "tests/test_claim_chain_workflows.py",
        ),
    },
    "claim_chains": {
        "sources": (
            "src/triple_hybrid_rag/graph/claim_chains.py",
            "src/triple_hybrid_rag/provenance.py:create_audited_claim_chain",
            "tests/test_claim_chain_workflows.py",
        ),
    },
    "react_agent_pattern": {
        "flags": ("rag_agentic_rag_enabled",),
        "dependencies": ("agent_orchestration_loop", "structured_tool_registry"),
        "sources": (
            "src/triple_hybrid_rag/agents/orchestration_loop.py",
            "src/triple_hybrid_rag/config.py:rag_agentic_rag_enabled",
            "tests/test_tool_registry.py",
        ),
    },
    "structured_tool_registry": {
        "sources": (
            "src/triple_hybrid_rag/agents/tool_registry.py:ToolRegistry",
            "src/triple_hybrid_rag/agents/tool_registry.py:ToolSchema",
            "src/triple_hybrid_rag/api/agent_tools.py:build_agent_tools_router",
        ),
    },
    "temporal_workflows": {
        "dependencies": (
            "workflow_job_store",
            "tenant_scoped_pool",
            "workflow_runner",
            "temporalio",
            "temporal_address",
            "temporal_client",
        ),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/workflow_controls.py:workflow_backend_status",
            "src/triple_hybrid_rag/temporal_worker.py:create_temporal_db_worker",
            "src/triple_hybrid_rag/config.py:rag_workflow_provider",
            "src/triple_hybrid_rag/workflows.py:_get_client",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "brier_score_calibration": {
        **_ANALYTICS_ACCEPTANCE_REQUIREMENT,
        "flags": ("rag_brier_calibration_enabled",),
        "sources": (
            *_ANALYTICS_ACCEPTANCE_REQUIREMENT["sources"],
            "dashboard/backend/main.py:_analytics_brier_calibration",
        ),
    },
    "model_readiness_pre_flight": {
        "dependencies": ("provider_readiness_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_llm_provider_profiles", "rag_provider_readiness_snapshots"),
        "sources": (
            "dashboard/backend/main.py:rag_provider_readiness_snapshots",
            "dashboard/backend/main.py:rag_llm_provider_profiles",
            "database/schema.sql:rag_provider_readiness_snapshots",
        ),
    },
    "runtime_db_overlay_for_config": {
        "dependencies": ("runtime_config_store", "audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_runtime_config_overrides", "rag_audit_events"),
        "sources": (
            "dashboard/backend/main.py:_persist_runtime_config_overrides",
            "database/schema.sql:rag_runtime_config_overrides",
            "database/schema.sql:rag_audit_events",
        ),
    },
    "admin_model_setup_dashboard": {
        "dependencies": ("runtime_config_store", "audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_runtime_config_overrides", "rag_audit_events"),
        "sources": (
            "dashboard/backend/main.py:_persist_runtime_config_overrides",
            "dashboard/backend/main.py:save_admin_model",
            "database/schema.sql:rag_runtime_config_overrides",
        ),
    },
    "2_tier_llm_cost_routing": {
        "flags": ("rag_llm_cost_routing_enabled",),
        "dependencies": ("cost_router",),
        "sources": ("src/triple_hybrid_rag/core/cost_router.py:CostRouter",),
    },
    "streaming_chat_sse": {
        "flags": ("rag_answer_streaming_enabled",),
        "dependencies": ("llm_provider",),
        "sources": (
            "src/triple_hybrid_rag/config.py:rag_answer_streaming_enabled",
            "dashboard/backend/main.py:query_stream",
            "dashboard/backend/main.py:chat_stream",
            "dashboard/backend/chat_runtime.py:rag_answer_streaming_enabled",
            "src/triple_hybrid_rag/providers.py:OpenAICompatibleLLMProvider",
            "src/triple_hybrid_rag/providers.py:stream_generate",
            "src/triple_hybrid_rag/core/ollama_adapter.py:stream_generate",
            "tests/test_sse_streaming.py:test_streaming_uses_native_factory_grounding_and_canonical_trace",
            "tests/test_openai_compatible_llm_streaming.py:test_openai_compatible_stream_generate_sends_stream_payload_and_yields_deltas",
            "tests/test_ollama_streaming.py:test_ollama_stream_generate_posts_native_chat_payload_and_yields_content",
        ),
    },
    "institutional_monitoring_changedetection_io": {
        "flags": ("rag_institutional_monitor_enabled",),
        "dependencies": ("audit_event_store", "tenant_scoped_pool", "workflow_job_store"),
        "storage_tables": ("rag_audit_events", "rag_workflow_jobs"),
        "sources": (
            "src/triple_hybrid_rag/api/web_monitoring.py:build_web_monitoring_router",
            "src/triple_hybrid_rag/api/web_monitoring.py:AuditFeedStateRepository",
            "src/triple_hybrid_rag/api/web_monitoring.py:AsyncDBWorkflowJobStore",
            "database/schema.sql:rag_audit_events",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "gdelt_event_ingestion": {
        "flags": ("rag_feed_ingestion_enabled", "feed_gdelt_enabled"),
        "dependencies": (
            "audit_event_store",
            "feed_coordinator",
            "tenant_scoped_pool",
            "workflow_job_store",
        ),
        "storage_tables": ("rag_audit_events", "rag_workflow_jobs"),
        "sources": (
            "dashboard/backend/main.py:_ensure_feed_ingestion_enabled",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py:AuditFeedStateRepository",
        ),
    },
    "rss_feed_ingestion": {
        "flags": ("rag_feed_ingestion_enabled", "feed_rss_enabled"),
        "dependencies": (
            "audit_event_store",
            "feed_coordinator",
            "tenant_scoped_pool",
            "workflow_job_store",
        ),
        "storage_tables": ("rag_audit_events", "rag_workflow_jobs"),
        "sources": (
            "dashboard/backend/main.py:_ensure_feed_ingestion_enabled",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py:AuditFeedStateRepository",
        ),
    },
    "bluesky_jetstream": {
        "flags": ("rag_feed_ingestion_enabled", "feed_bluesky_enabled"),
        "dependencies": (
            "audit_event_store",
            "feed_coordinator",
            "tenant_scoped_pool",
            "workflow_job_store",
        ),
        "storage_tables": ("rag_audit_events", "rag_workflow_jobs"),
        "sources": (
            "dashboard/backend/main.py:_ensure_feed_ingestion_enabled",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py:AuditFeedStateRepository",
        ),
    },
    "prediction_markets": {
        "flags": ("rag_feed_ingestion_enabled", "feed_markets_enabled"),
        "dependencies": (
            "audit_event_store",
            "feed_coordinator",
            "tenant_scoped_pool",
            "workflow_job_store",
        ),
        "storage_tables": ("rag_audit_events", "rag_workflow_jobs"),
        "sources": (
            "dashboard/backend/main.py:_ensure_feed_ingestion_enabled",
            "src/triple_hybrid_rag/ingestion/feed_coordinator.py:AuditFeedStateRepository",
        ),
    },
    "multi_step_wizard_ui": {
        "dependencies": ("runtime_config_store", "audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_runtime_config_overrides", "rag_audit_events"),
        "sources": (
            "dashboard/backend/main.py:_persist_runtime_config_overrides",
            "dashboard/backend/main.py:deploy_dashboard_wizard",
            "database/schema.sql:rag_runtime_config_overrides",
        ),
    },
    "gpu_telemetry_dashboard": {
        "flags": ("rag_gpu_telemetry_enabled",),
        "sources": ("dashboard/backend/main.py:gpu_telemetry_stream",),
    },
    "filing_answers_back_into_corpus": {
        "dependencies": ("tenant_scoped_pool", "workflow_job_store"),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/ingestion/answer_to_corpus.py:AnswerToCorpus",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "grammar_constrained_llm_output": {
        "dependencies": ("structured_extra", "jsonschema"),
        "sources": (
            "pyproject.toml:structured",
            "src/triple_hybrid_rag/core/structured_output.py:_jsonschema_validator",
            "src/triple_hybrid_rag/api/structured_output.py:StructuredOutputRequest",
        ),
    },
    "dashboard_feedback": {
        "dependencies": ("feedback_repository", "tenant_scoped_pool"),
        "storage_tables": ("rag_dashboard_feedback",),
        "sources": (
            "src/triple_hybrid_rag/feedback.py:DASHBOARD_FEEDBACK_TABLE",
            "database/schema.sql:rag_dashboard_feedback",
        ),
    },
    "rate_limiting": {
        "dependencies": ("rate_limit_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_rate_limit_buckets",),
        "sources": (
            "src/triple_hybrid_rag/core/rate_limiter.py:PostgresRateLimiter",
            "database/migrations/V013__rate_limit_buckets.sql",
        ),
    },
    "vault_governance_agent_schema_md": {
        "dependencies": ("audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_audit_events",),
        "sources": (
            "src/triple_hybrid_rag/api/vault_governance.py:rag_audit_events",
            "database/schema.sql:rag_audit_events",
        ),
    },
    "langgraph_checkpointing": {
        "flags": ("rag_agentic_rag_checkpointing_enabled",),
        "dependencies": (
            "langgraph",
            "langgraph_checkpoint_postgres",
            "psycopg",
            "tenant_scoped_pool",
        ),
        "storage_tables": (
            "thr_langgraph.checkpoints",
            "thr_langgraph.checkpoint_blobs",
            "thr_langgraph.checkpoint_writes",
        ),
        "sources": (
            "src/triple_hybrid_rag/retrieval/agentic_rag_checkpointing.py:LangGraphPostgresCheckpointStore",
            "database/migrations/V010__langgraph_checkpoints.sql",
        ),
    },
    "multi_agent_workforce": {
        "flags": ("rag_agentic_rag_enabled",),
        "dependencies": ("workflow_job_store", "tenant_scoped_pool", "workflow_runner"),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/api/workforce.py:LocalDBWorkflowRunner",
            "src/triple_hybrid_rag/workflows.py:AsyncDBWorkflowJobStore",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "autonomous_orchestration_loop": {
        "flags": ("rag_loop_enabled",),
        "dependencies": (
            "workflow_job_store",
            "tenant_scoped_pool",
            "workflow_runner",
            "structured_extra",
            "jsonschema",
        ),
        "storage_tables": ("rag_workflow_jobs", "rag_candidate_facts"),
        "sources": (
            "src/triple_hybrid_rag/agents/orchestration_runtime.py:_checkpoint_state",
            "src/triple_hybrid_rag/agents/orchestration_runtime.py:_insert_candidate_fact",
            "src/triple_hybrid_rag/core/structured_output.py:validate_json_schema_output",
            "database/schema.sql:rag_workflow_jobs",
            "database/schema.sql:rag_candidate_facts",
        ),
    },
    "graphiti_memory": {
        "flags": ("rag_memory_store_provider=graphiti", "graphiti_use_sdk"),
        "dependencies": ("graphiti-core",),
        "storage_resources": ("external:graphiti_memory_store",),
        "sources": (
            "pyproject.toml:graphiti-core",
            "src/triple_hybrid_rag/config.py:rag_memory_store_provider",
            "src/triple_hybrid_rag/config.py:graphiti_use_sdk",
            "src/triple_hybrid_rag/memory/base.py:_graphiti_sdk_client",
            "src/triple_hybrid_rag/memory_graphiti.py:GraphitiMemoryStore",
            "src/triple_hybrid_rag/providers.py:_create_graphiti_memory_store",
        ),
    },
    "mem0_memory": {
        "flags": ("rag_memory_store_provider=mem0", "mem0_use_sdk"),
        "dependencies": ("mem0ai",),
        "storage_resources": ("external:mem0_memory_store",),
        "sources": (
            "pyproject.toml:mem0ai",
            "src/triple_hybrid_rag/config.py:rag_memory_store_provider",
            "src/triple_hybrid_rag/config.py:mem0_use_sdk",
            "src/triple_hybrid_rag/memory/base.py:_mem0_sdk_client",
            "src/triple_hybrid_rag/memory_mem0.py:Mem0MemoryStore",
            "src/triple_hybrid_rag/providers.py:_create_mem0_memory_store",
        ),
    },
    "zep_cloud_integration": {
        "flags": ("rag_memory_store_provider=zep", "rag_zep_enabled"),
        "dependencies": ("zep-cloud",),
        "storage_resources": ("external:zep_cloud_memory",),
        "sources": (
            "pyproject.toml:zep-cloud",
            "src/triple_hybrid_rag/config.py:rag_memory_store_provider",
            "src/triple_hybrid_rag/config.py:rag_zep_enabled",
            "src/triple_hybrid_rag/memory/zep_adapter.py:ZepMemoryStore",
            "src/triple_hybrid_rag/providers.py:_create_zep_memory_store",
        ),
    },
    "workflow_jobs": {
        "dependencies": ("workflow_job_store", "tenant_scoped_pool", "workflow_runner"),
        "storage_tables": ("rag_workflow_jobs",),
        "sources": (
            "src/triple_hybrid_rag/workflows.py:AsyncDBWorkflowJobStore",
            "database/schema.sql:rag_workflow_jobs",
        ),
    },
    "evaluation_framework": {
        "dependencies": ("eval_run_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_eval_runs",),
        "metric_requirements": _RETRIEVAL_QUALITY_METRIC_REQUIREMENTS,
        "sources": (
            "src/triple_hybrid_rag/evaluation/harness.py:persist_eval_gate_record",
            "database/schema.sql:rag_eval_runs",
        ),
    },
    "eval_gate_system": {
        "dependencies": ("eval_gate_store", "eval_run_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_eval_gates", "rag_eval_runs"),
        "metric_requirements": _RETRIEVAL_QUALITY_METRIC_REQUIREMENTS,
        "sources": (
            "src/triple_hybrid_rag/evaluation/harness.py:persist_eval_gate_record",
            "src/triple_hybrid_rag/evaluation/feature_acceptance.py:load_feature_acceptance_payload",
            "database/schema.sql:rag_eval_gates",
        ),
    },
    "runtime_config_overrides": {
        "dependencies": ("runtime_config_store", "audit_event_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_runtime_config_overrides", "rag_audit_events"),
        "sources": (
            "dashboard/backend/main.py:_persist_runtime_config_overrides",
            "database/schema.sql:rag_runtime_config_overrides",
        ),
    },
    "observability_otel": {
        "dependencies": ("query_trace_store",),
        "storage_tables": ("rag_query_traces",),
        "sources": (
            "src/triple_hybrid_rag/observability.py",
            "database/schema.sql:rag_query_traces",
        ),
    },
    "query_traces": {
        "dependencies": ("query_trace_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_query_traces",),
        "sources": (
            "dashboard/backend/main.py:rag_query_traces",
            "database/schema.sql:rag_query_traces",
        ),
    },
    "provider_readiness_api": {
        "dependencies": ("provider_readiness_store", "tenant_scoped_pool"),
        "storage_tables": ("rag_provider_readiness_snapshots",),
        "sources": (
            "dashboard/backend/main.py:rag_provider_readiness_snapshots",
            "database/schema.sql:rag_provider_readiness_snapshots",
        ),
    },
}


def _ledger_storage_impact(feature: Mapping[str, Any]) -> dict[str, Any]:
    storage_impact = feature.get("storage_impact")
    return dict(storage_impact) if isinstance(storage_impact, Mapping) else {}


def _acceptance_requirements(capability_ids: set[str]) -> dict[str, Any]:
    dependencies: set[str] = set()
    tables: set[str] = set()
    storage_resources: set[str] = set()
    sources: set[str] = set()
    flags: list[str] = []
    metric_requirements: dict[str, Any] = {}
    metric_sources: set[str] = set()
    for capability_id in capability_ids:
        requirement = _FEATURE_ACCEPTANCE_REQUIREMENTS.get(capability_id)
        if not requirement:
            continue
        dependencies.update(_string_list(requirement.get("dependencies")))
        tables.update(_string_list(requirement.get("storage_tables")))
        storage_resources.update(_string_list(requirement.get("storage_resources")))
        sources.update(_string_list(requirement.get("sources")))
        for flag in _string_list(requirement.get("flags")):
            if flag not in flags:
                flags.append(flag)
        candidate_metrics = requirement.get("metric_requirements")
        if isinstance(candidate_metrics, Mapping):
            candidate_thresholds = candidate_metrics.get("metric_thresholds")
            normalized_candidate_metrics = {
                "required_metrics": list(_string_list(candidate_metrics.get("required_metrics"))),
                "threshold_version": str(candidate_metrics.get("threshold_version") or ""),
                "metric_thresholds": dict(candidate_thresholds)
                if isinstance(candidate_thresholds, Mapping)
                else {},
            }
            if (
                metric_requirements
                and {
                    "required_metrics": metric_requirements.get("required_metrics"),
                    "threshold_version": metric_requirements.get("threshold_version"),
                    "metric_thresholds": metric_requirements.get("metric_thresholds"),
                }
                != normalized_candidate_metrics
            ):
                msg = f"Conflicting acceptance metric requirements for {sorted(capability_ids)}"
                raise ValueError(msg)
            metric_requirements = dict(normalized_candidate_metrics)
            metric_sources.update(_string_list(candidate_metrics.get("sources")))
    if metric_requirements:
        metric_requirements["sources"] = sorted(metric_sources)
    return {
        "dependencies": sorted(dependencies),
        "storage_tables": sorted(tables),
        "storage_resources": sorted(storage_resources),
        "sources": sorted(sources),
        "runtime_flags": flags,
        "metric_requirements": metric_requirements,
    }


def _effective_storage_impact(
    ledger_storage_impact: Mapping[str, Any], acceptance_requirements: Mapping[str, Any]
) -> dict[str, Any]:
    ledger_tables = set(_string_list(ledger_storage_impact.get("tables")))
    runtime_tables = set(_string_list(acceptance_requirements.get("storage_tables")))
    tables = sorted(ledger_tables | runtime_tables)
    storage_resources = sorted(
        set(_string_list(ledger_storage_impact.get("resources")))
        | set(_string_list(acceptance_requirements.get("storage_resources")))
    )
    ledger_yes = ledger_storage_impact.get("yes") is True
    return {
        **dict(ledger_storage_impact),
        "yes": ledger_yes or bool(tables) or bool(storage_resources),
        "tables": tables,
        "resources": storage_resources,
        "sources": list(_string_list(acceptance_requirements.get("sources"))),
    }


def _effective_dependencies(
    *,
    ledger_dependencies: list[str],
    capability: CapabilityDefinition,
    acceptance_requirements: Mapping[str, Any],
) -> list[str]:
    return sorted(
        {
            *ledger_dependencies,
            *capability.dependencies,
            *_string_list(acceptance_requirements.get("dependencies")),
        }
    )


# These standalone paths use RAGConfig/toml-check and read/export_agent_skill.
# Their registry prerequisite orders catalogue work, without an optional runtime.
# Re-review the classification if either capability gains another dependency.
_CATALOG_ONLY_DEPENDENCY_CASE_EXEMPT_CAPABILITIES = frozenset(
    {"config_file_toml_alternative", "hermes_compatible_agent_skill"}
)


def _requires_dependency_unavailable_case_for_record(
    *,
    capability_id: str,
    dependencies: list[str],
    runtime_dependencies: list[str],
) -> bool:
    if runtime_dependencies:
        return True
    if capability_id in _CATALOG_ONLY_DEPENDENCY_CASE_EXEMPT_CAPABILITIES and dependencies == [
        "ledger.feature.154"
    ]:
        return False
    return bool(dependencies)


def _effective_feature_flag(
    *,
    ledger_flag: str | None,
    capability: CapabilityDefinition,
    acceptance_requirements: Mapping[str, Any],
) -> str | None:
    runtime_flags = _string_list(acceptance_requirements.get("runtime_flags"))
    if runtime_flags:
        return runtime_flags[0]
    return ledger_flag or capability.config_flag


def _acceptance_lookup_keys(
    feature_id: int, capability_id: str, ledger_capability_id: str
) -> tuple[Any, ...]:
    return (
        feature_id,
        str(feature_id),
        capability_id,
        ledger_capability_id,
    )


def _lookup_feature_acceptance_value(
    values: Mapping[int | str, Any] | None,
    *,
    feature_id: int,
    capability_id: str,
    ledger_capability_id: str,
) -> Any:
    if values is None:
        return None
    for key in _acceptance_lookup_keys(feature_id, capability_id, ledger_capability_id):
        if key in values:
            return values[key]
    return None


def _pending_feature_acceptance(blocker: str) -> dict[str, Any]:
    return {
        "validation_state": "pending",
        "accepted": False,
        "blockers": [blocker],
        "evidence": {},
    }


def _evaluate_feature_record_acceptance(
    record: Mapping[str, Any],
    *,
    acceptance_bindings: Mapping[int | str, Any] | None,
    acceptance_payloads: Mapping[int | str, Mapping[str, Any] | None] | None,
    artifact_root: str | Path | None,
) -> dict[str, Any]:
    if acceptance_bindings is None and acceptance_payloads is None and artifact_root is None:
        return _pending_feature_acceptance("acceptance_not_supplied")
    if acceptance_bindings is None or acceptance_payloads is None or artifact_root is None:
        return _pending_feature_acceptance("acceptance_args_incomplete")

    feature_id = int(record["feature_id"])
    binding = _lookup_feature_acceptance_value(
        acceptance_bindings,
        feature_id=feature_id,
        capability_id=str(record["capability_id"]),
        ledger_capability_id=str(record["ledger_capability_id"]),
    )
    if binding is None:
        return _pending_feature_acceptance("missing_acceptance_binding")
    payload = _lookup_feature_acceptance_value(
        acceptance_payloads,
        feature_id=feature_id,
        capability_id=str(record["capability_id"]),
        ledger_capability_id=str(record["ledger_capability_id"]),
    )

    from triple_hybrid_rag.evaluation.feature_acceptance import validate_feature_acceptance

    return validate_feature_acceptance(
        feature=record,
        binding=binding,
        persisted_payload=payload,
        artifact_root=artifact_root,
    ).to_dict()


def feature_completion_records(
    *,
    include_excluded: bool = False,
    acceptance_bindings: Mapping[int | str, Any] | None = None,
    acceptance_payloads: Mapping[int | str, Mapping[str, Any] | None] | None = None,
    artifact_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return auditable completion records for ledger features.

    The default view matches the approved completion scope: every non-excluded
    ledger feature. It records interfaces, implementation evidence, flags,
    dependencies, tests, evaluation status and lifecycle without promoting work
    by status-only ledger edits.
    """

    records: list[dict[str, Any]] = []
    # Scope inspection reuse to this call so source edits are visible next time.
    evidence_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for feature in _load_feature_ledger():
        excluded = feature.get("excluded")
        is_excluded = isinstance(excluded, Mapping) and excluded.get("value") is True
        if is_excluded and not include_excluded:
            continue

        ledger_capability = _ledger_capability(feature)
        registry_id = _LEDGER_CAPABILITY_ALIASES.get(
            ledger_capability.capability_id,
            ledger_capability.capability_id,
        )
        capability = CAPABILITY_REGISTRY.get(registry_id, ledger_capability)
        metadata = dict(capability.metadata or {})
        evidence, candidate_code_references = _ledger_module_references(
            feature, capability, metadata
        )
        capability_ids = {
            str(feature.get("capability_id") or ""),
            capability.capability_id,
            ledger_capability.capability_id,
        }
        declared_interfaces = list(_string_list(feature.get("public_surface")))
        interface_bindings = _filter_declared_interface_bindings(
            _ledger_interface_bindings(capability_ids), declared_interfaces
        )
        inferred_interface_evidence = _ledger_interface_evidence(evidence)
        explicit_interface_paths = _ledger_interface_binding_paths(interface_bindings)
        evidence = sorted({*evidence, *explicit_interface_paths})
        candidate_code_references = sorted(
            path for path in candidate_code_references if path not in set(evidence)
        )
        verified_evidence = _evidence_items(
            evidence, status="verified_reference", cache=evidence_cache
        )
        candidate_evidence = _evidence_items(
            candidate_code_references, status="candidate_reference", cache=evidence_cache
        )
        interface_evidence = _filter_declared_interface_paths(
            _merge_interface_evidence(inferred_interface_evidence, interface_bindings),
            declared_interfaces,
        )
        candidate_interface_references = _filter_declared_interface_paths(
            _ledger_interface_evidence(candidate_code_references), declared_interfaces
        )

        validation_state = "excluded" if is_excluded else "pending"
        feature_id = int(feature.get("id", 0))
        acceptance_requirements = _acceptance_requirements(capability_ids)
        ledger_dependencies = list(_ledger_dependencies(feature))
        ledger_storage_impact = _ledger_storage_impact(feature)
        effective_storage_impact = _effective_storage_impact(
            ledger_storage_impact, acceptance_requirements
        )
        ledger_flag = feature.get("config_flag")
        effective_flag = _effective_feature_flag(
            ledger_flag=str(ledger_flag) if ledger_flag is not None else None,
            capability=capability,
            acceptance_requirements=acceptance_requirements,
        )
        effective_dependencies = _effective_dependencies(
            ledger_dependencies=ledger_dependencies,
            capability=capability,
            acceptance_requirements=acceptance_requirements,
        )
        runtime_dependencies = acceptance_requirements["dependencies"]
        requires_dependency_unavailable_case = _requires_dependency_unavailable_case_for_record(
            capability_id=capability.capability_id,
            dependencies=effective_dependencies,
            runtime_dependencies=runtime_dependencies,
        )
        record: dict[str, Any] = {
            "feature_id": feature_id,
            "capability_id": capability.capability_id,
            "ledger_capability_id": ledger_capability.capability_id,
            "name": str(feature.get("name") or capability.name),
            "category": str(feature.get("category") or ""),
            "declared_interfaces": declared_interfaces,
            "actual_module_evidence": evidence,
            "verified_evidence": verified_evidence,
            "candidate_code_references": candidate_code_references,
            "candidate_evidence": candidate_evidence,
            "interface_evidence": interface_evidence,
            "interface_bindings": interface_bindings,
            "candidate_interface_references": candidate_interface_references,
            "missing_interfaces": _missing_declared_interfaces(
                declared_interfaces, interface_evidence
            ),
            "flag": effective_flag,
            "ledger_flag": str(ledger_flag) if ledger_flag is not None else None,
            "runtime_flags": acceptance_requirements["runtime_flags"],
            "ledger_dependencies": ledger_dependencies,
            "runtime_dependencies": runtime_dependencies,
            "dependencies": effective_dependencies,
            "requires_dependency_unavailable_case": requires_dependency_unavailable_case,
            "ledger_storage_impact": ledger_storage_impact,
            "storage_impact": effective_storage_impact,
            "requires_durable_restart": effective_storage_impact.get("yes") is True,
            "acceptance_requirements": acceptance_requirements,
            "required_metrics": acceptance_requirements["metric_requirements"].get(
                "required_metrics", []
            ),
            "threshold_version": acceptance_requirements["metric_requirements"].get(
                "threshold_version", ""
            ),
            "metric_thresholds": acceptance_requirements["metric_requirements"].get(
                "metric_thresholds", {}
            ),
            "implementation_state": capability.lifecycle_state.value,
            "runtime_selectable": capability.runtime_selectable,
            "evaluation_gate": capability.eval_gate.to_dict()
            if capability.eval_gate is not None
            else None,
            "validation_state": validation_state,
            "matrix_status": str(feature.get("matrix_status", "")),
            "excluded": is_excluded,
            "excluded_reason": str(excluded.get("reason") or "")
            if isinstance(excluded, Mapping)
            else "",
        }
        acceptance = _evaluate_feature_record_acceptance(
            record,
            acceptance_bindings=acceptance_bindings,
            acceptance_payloads=acceptance_payloads,
            artifact_root=artifact_root,
        )
        record["acceptance"] = acceptance
        if not is_excluded:
            record["validation_state"] = str(acceptance.get("validation_state") or "pending")
        records.append(record)
    return sorted(records, key=lambda record: int(record["feature_id"]))


def eval_gate_status_from_records(
    records: list[_EvalGateRecordLike] | tuple[_EvalGateRecordLike, ...],
) -> dict[str, dict[str, Any]]:
    """Return latest eval-gate evidence values consumable by capability resolution."""

    latest: dict[str, _EvalGateRecordLike] = {}
    for record in records:
        existing = latest.get(record.gate_id)
        if existing is None or record.completed_at >= existing.completed_at:
            latest[record.gate_id] = record
    return {
        gate_id: {
            "status": record.status,
            "completed_at": record.completed_at,
            "metrics": dict(getattr(record, "metrics", {}) or {}),
            "metadata": dict(getattr(record, "metadata", {}) or {}),
        }
        for gate_id, record in latest.items()
    }


def resolve_capability(
    capability_id: str,
    *,
    config: RAGConfig | None = None,
    tenant_overrides: Mapping[str, bool] | None = None,
    eval_gate_status: Mapping[str, GateEvidenceValue] | None = None,
    policy_decision: PolicyCheck | None = None,
    eval_gate_binding: EvalGateBinding | Mapping[str, str] | None = None,
    tenant_id: str | None = None,
    config_fingerprint: str | None = None,
    model_fingerprint: str | None = None,
    corpus_fingerprint: str | None = None,
    schema_revision: str | None = None,
    code_revision: str | None = None,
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
    promotion_problem = _gate_promotion_problem(
        capability=capability,
        eval_gate_status=eval_gate_status,
        eval_gate_binding=eval_gate_binding,
        tenant_id=tenant_id,
        config_fingerprint=config_fingerprint,
        model_fingerprint=model_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        schema_revision=schema_revision,
        code_revision=code_revision,
    )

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
        and requested_enabled is True
        and (
            capability.eval_gate is None
            or gate_status != capability.eval_gate.required_status
            or promotion_problem is not None
        )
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

    if capability.requires_eval_gate and capability.eval_gate is not None and promotion_problem:
        return CapabilityResolution(
            capability_id=capability_id,
            enabled=False,
            reason=promotion_problem,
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
    return (
        capability.lifecycle_state
        in {
            CapabilityLifecycle.SCAFFOLD_ONLY,
            CapabilityLifecycle.IMPLEMENTED_DISABLED,
            CapabilityLifecycle.IMPLEMENTED_GATED,
        }
        or capability.requires_eval_gate
    )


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
    eval_gate_status: Mapping[str, GateEvidenceValue] | None,
) -> str | None:
    if eval_gate is None:
        return None
    if eval_gate_status is None or eval_gate.gate_id not in eval_gate_status:
        return GateStatus.UNKNOWN.value
    raw_status = eval_gate_status[eval_gate.gate_id]
    if isinstance(raw_status, Mapping):
        raw_status = raw_status.get("status", GateStatus.UNKNOWN.value)
    # Accept equivalent string-enum instances loaded through a second module
    # identity (for example by contract tests or plugin loaders).  Checking
    # only this module's GateStatus class would stringify those values as
    # ``GateStatus.PASSING`` and incorrectly close an otherwise passing gate.
    normalized = getattr(raw_status, "value", raw_status)
    return str(normalized).strip().lower() or GateStatus.UNKNOWN.value


def _gate_promotion_problem(
    *,
    capability: CapabilityDefinition,
    eval_gate_status: Mapping[str, GateEvidenceValue] | None,
    eval_gate_binding: EvalGateBinding | Mapping[str, str] | None,
    tenant_id: str | None,
    config_fingerprint: str | None,
    model_fingerprint: str | None,
    corpus_fingerprint: str | None,
    schema_revision: str | None,
    code_revision: str | None,
) -> str | None:
    if not capability.requires_eval_gate or capability.eval_gate is None:
        return None
    if eval_gate_status is None or capability.eval_gate.gate_id not in eval_gate_status:
        return None
    evidence = eval_gate_status[capability.eval_gate.gate_id]
    if not isinstance(evidence, Mapping):
        return "eval_gate_metadata_missing"
    metrics = evidence.get("metrics")
    metadata = evidence.get("metadata")
    if not isinstance(metrics, Mapping) or not isinstance(metadata, Mapping):
        return "eval_gate_metadata_missing"
    normalized_metadata = _normalized_gate_metadata(metadata)
    if normalized_metadata.get("capability_id") != capability.capability_id:
        return "eval_gate_context_mismatch"
    missing_fields = [
        field for field in _REQUIRED_GATE_METADATA_FIELDS if field not in normalized_metadata
    ]
    if missing_fields:
        return "eval_gate_metadata_missing"
    if metrics.get("pass") is not True or normalized_metadata.get("pass_explicit") is not True:
        return "eval_gate_pass_not_explicit"
    threshold_version = str(normalized_metadata.get("threshold_version") or "")
    if capability.capability_id == "graph_write_serialization":
        if threshold_version != _GRAPH_WRITE_SERIALIZATION_THRESHOLD_VERSION:
            return "eval_gate_threshold_version_mismatch"
        if normalized_metadata.get("real_provider_validation") is not True:
            return "eval_gate_not_real_provider_validated"
        if normalized_metadata.get("real_postgresql_validation") is not True:
            return "eval_gate_not_real_postgresql_validated"
        if normalized_metadata.get("controlled_degradation_detected") is not True:
            return "eval_gate_controlled_degradation_missing"
        if normalized_metadata.get("validation_tier") != "candidate_runtime_real_postgresql":
            return "eval_gate_validation_tier_not_promotable"
    else:
        if normalized_metadata.get("real_provider_validation") is not True:
            return "eval_gate_not_real_provider_validated"
        if normalized_metadata.get("controlled_degradation_detected") is not True:
            return "eval_gate_controlled_degradation_missing"
        if normalized_metadata.get("validation_tier") != "candidate_runtime_real_provider":
            return "eval_gate_validation_tier_not_promotable"
    if normalized_metadata.get("feature_exercised") is not True:
        return "eval_gate_feature_not_exercised"
    if normalized_metadata.get("promotion_eligible") is not True:
        return "eval_gate_not_promotion_eligible"
    required_metrics = normalized_metadata.get("required_metrics")
    if not isinstance(required_metrics, list) or not all(
        isinstance(metric, str) and metric for metric in required_metrics
    ):
        return "eval_gate_metadata_missing"
    threshold_version = str(normalized_metadata.get("threshold_version") or "")
    metric_thresholds = normalized_metadata.get("metric_thresholds")
    if not isinstance(metric_thresholds, Mapping):
        return "eval_gate_metadata_missing"
    if not _gate_metric_thresholds_match(
        capability=capability,
        threshold_version=threshold_version,
        metric_thresholds=metric_thresholds,
    ):
        return "eval_gate_threshold_version_mismatch"
    if not _required_gate_metrics_valid(
        metrics,
        required_metrics,
        threshold_version=threshold_version,
    ):
        return "eval_gate_required_metrics_invalid"
    budget_problem = _gate_runtime_budget_problem(capability=capability, metrics=metrics)
    if budget_problem is not None:
        return budget_problem
    expected_context = _expected_gate_context(
        eval_gate_binding=eval_gate_binding,
        tenant_id=tenant_id,
        config_fingerprint=config_fingerprint,
        model_fingerprint=model_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        schema_revision=schema_revision,
        code_revision=code_revision,
    )
    if any(_is_missing_context_value(value) for value in expected_context.values()):
        return "eval_gate_context_missing"
    for key, expected_value in expected_context.items():
        if normalized_metadata.get(key) != expected_value:
            return "eval_gate_context_mismatch"
        if _is_missing_context_value(str(normalized_metadata.get(key) or "")):
            return "eval_gate_context_missing"
    return None


def _gate_runtime_budget_problem(
    *, capability: CapabilityDefinition, metrics: Mapping[str, Any]
) -> str | None:
    if not capability.latency_cost_budget.configured:
        return "runtime_budget_unconfigured"

    latency = _finite_budget_metric(metrics.get("p95_latency_ms"))
    if latency is None:
        return "eval_gate_latency_budget_missing"
    if latency > capability.latency_cost_budget.max_latency_ms:
        return "eval_gate_latency_budget_exceeded"

    provider_calls = _finite_budget_metric(metrics.get("provider_calls"))
    if provider_calls is None:
        return "eval_gate_provider_call_budget_missing"
    if not provider_calls.is_integer():
        return "eval_gate_provider_call_budget_invalid"
    if provider_calls > capability.latency_cost_budget.max_provider_calls:
        return "eval_gate_provider_call_budget_exceeded"
    return None


def _finite_budget_metric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return numeric


def _expected_gate_context(
    *,
    eval_gate_binding: EvalGateBinding | Mapping[str, str] | None,
    tenant_id: str | None,
    config_fingerprint: str | None,
    model_fingerprint: str | None,
    corpus_fingerprint: str | None,
    schema_revision: str | None,
    code_revision: str | None,
) -> dict[str, str | None]:
    if eval_gate_binding is not None:
        if isinstance(eval_gate_binding, EvalGateBinding):
            binding_values = eval_gate_binding.to_dict()
        else:
            binding_values = dict(eval_gate_binding)
        return {
            "tenant_id": str(binding_values.get("tenant_id") or "") or None,
            "config_fingerprint": str(binding_values.get("config_fingerprint") or "") or None,
            "model_fingerprint": str(binding_values.get("model_fingerprint") or "") or None,
            "corpus_fingerprint": str(binding_values.get("corpus_fingerprint") or "") or None,
            "schema_revision": str(binding_values.get("schema_revision") or "") or None,
            "code_revision": str(binding_values.get("code_revision") or "") or None,
        }
    return {
        "tenant_id": tenant_id,
        "config_fingerprint": config_fingerprint,
        "model_fingerprint": model_fingerprint,
        "corpus_fingerprint": corpus_fingerprint,
        "schema_revision": schema_revision,
        "code_revision": code_revision,
    }


def _normalized_gate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(metadata)
    for canonical, legacy in _LEGACY_GATE_METADATA_ALIASES.items():
        if canonical not in normalized and legacy in normalized:
            normalized[canonical] = normalized[legacy]
    return normalized


def _required_gate_metrics_valid(
    metrics: Mapping[str, Any],
    required_metrics: list[str],
    *,
    threshold_version: str,
) -> bool:
    if threshold_version == _GRAPH_WRITE_SERIALIZATION_THRESHOLD_VERSION:
        return _graph_write_serialization_metrics_valid(metrics, required_metrics)
    canonical_metrics = [_canonical_metric_name(metric) for metric in required_metrics]
    if set(canonical_metrics) != _REQUIRED_RETRIEVAL_GATE_METRICS:
        return False
    if len(canonical_metrics) != len(set(canonical_metrics)):
        return False
    return all(
        _metric_value_is_promotion_quality(metrics, metric)
        for metric in sorted(_REQUIRED_RETRIEVAL_GATE_METRICS)
    )


def _graph_write_serialization_metrics_valid(
    metrics: Mapping[str, Any], required_metrics: list[str]
) -> bool:
    if set(required_metrics) != _REQUIRED_GRAPH_WRITE_SERIALIZATION_METRICS:
        return False
    if len(required_metrics) != len(set(required_metrics)):
        return False
    for metric, threshold in _GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS.items():
        value = metrics.get(metric)
        if not isinstance(value, int | float) or isinstance(value, bool):
            return False
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            return False
        if metric in _GRAPH_WRITE_SERIALIZATION_COUNT_METRICS and not numeric.is_integer():
            return False
        max_value = threshold.get("max")
        if isinstance(max_value, int | float) and numeric > float(max_value):
            return False
    return True


def _metric_value_is_promotion_quality(metrics: Mapping[str, Any], metric: str) -> bool:
    aliases = _CANONICAL_GATE_METRIC_ALIASES.get(metric, (metric,))
    matching_values = [metrics[alias] for alias in aliases if alias in metrics]
    if len(matching_values) != 1:
        return False
    value = matching_values[0]
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    if not math.isfinite(float(value)):
        return False
    threshold = _CANONICAL_GATE_THRESHOLDS.get(metric)
    if threshold is None:
        return False
    return float(value) >= threshold


def _gate_metric_thresholds_match(
    *,
    capability: CapabilityDefinition,
    threshold_version: str,
    metric_thresholds: Mapping[str, Any],
) -> bool:
    if threshold_version == _GRAPH_WRITE_SERIALIZATION_THRESHOLD_VERSION:
        return (
            capability.capability_id == "graph_write_serialization"
            and _graph_write_serialization_thresholds_match(metric_thresholds)
        )
    if threshold_version == _GATE_THRESHOLD_VERSION:
        return _canonical_thresholds_match(metric_thresholds)
    return False


def _graph_write_serialization_thresholds_match(metric_thresholds: Mapping[str, Any]) -> bool:
    if set(metric_thresholds) != _REQUIRED_GRAPH_WRITE_SERIALIZATION_METRICS:
        return False
    for metric, expected_threshold in _GRAPH_WRITE_SERIALIZATION_METRIC_THRESHOLDS.items():
        threshold = metric_thresholds.get(metric)
        if not isinstance(threshold, Mapping) or set(threshold) != {"max"}:
            return False
        max_value = threshold.get("max")
        expected_max = expected_threshold.get("max")
        if not isinstance(max_value, int | float) or isinstance(max_value, bool):
            return False
        if not math.isfinite(float(max_value)) or float(max_value) < 0:
            return False
        if float(max_value) != expected_max:
            return False
    return True


def _canonical_thresholds_match(metric_thresholds: Mapping[str, Any]) -> bool:
    metadata_thresholds = {
        "ndcg": metric_thresholds.get("min_ndcg"),
        "mrr": metric_thresholds.get("min_mrr"),
        "recall": metric_thresholds.get("min_recall"),
    }
    for metric, threshold in _CANONICAL_GATE_THRESHOLDS.items():
        value = metadata_thresholds.get(metric)
        if not isinstance(value, int | float) or isinstance(value, bool):
            return False
        if not math.isfinite(float(value)) or float(value) != threshold:
            return False
    return True


def _canonical_metric_name(metric: str) -> str:
    normalized = metric.strip().lower().replace("_at_", "@").replace("_", "@")
    if normalized in {"ndcg", "ndcg@5", "ndcg@10"}:
        return "ndcg"
    if normalized in {"recall", "recall@5", "recall@10"}:
        return "recall"
    if normalized == "mrr":
        return "mrr"
    return metric


def _is_missing_context_value(value: object) -> bool:
    if value is None:
        return True
    text = str(value).strip().lower()
    return text in {"", "missing", "unknown"} or text.startswith(("missing:", "unknown:"))


__all__ = [
    "ADVANCED_CAPABILITY_IDS",
    "CAPABILITY_REGISTRY",
    "CapabilityDefinition",
    "CapabilityKind",
    "CapabilityLifecycle",
    "CapabilityResolution",
    "CapabilityStatus",
    "EvaluationGate",
    "GateEvidenceValue",
    "EvalGateBinding",
    "GateStatus",
    "LatencyCostBudget",
    "Maturity",
    "RESEARCH_CAPABILITY_IDS",
    "RiskLevel",
    "TenantSensitivityRule",
    "capability_matrix",
    "eval_gate_status_from_records",
    "feature_completion_records",
    "resolve_capability",
    "transition_capability_lifecycle",
    "transition_lifecycle_state",
]
