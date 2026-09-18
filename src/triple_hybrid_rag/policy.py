"""
Tenant and provider policy enforcement for RAG contracts.

The policy service is intentionally lightweight and SDK-free.  It centralizes
tenant resolution, subject authorization, collection sensitivity, provider
allow/deny decisions, and store namespace construction so dashboard/API code and
contract adapters do not treat client-supplied tenant ids as authority.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    EmbeddingArtifact,
    PolicyCheck,
    PolicyDecision,
    ProviderCapabilities,
    ProviderKind,
)
from triple_hybrid_rag.observability import stable_hash
from triple_hybrid_rag.tenant import TenantScopeError, assert_tenant_scope

if TYPE_CHECKING:
    from triple_hybrid_rag.contracts import GraphStoreProtocol, SearchResult, VectorStoreProtocol


class _TenantRecordProtocol(Protocol):
    @property
    def config(self) -> Mapping[str, Any]: ...


class _TenantServiceProtocol(Protocol):
    async def validate_tenant(self, tenant_id: str) -> _TenantRecordProtocol: ...


logger = logging.getLogger(__name__)

REMOTE_PROVIDER_NAMES = frozenset({"jina", "openai", "cohere", "mistral"})
DEFAULT_SUBJECT_ID = "anonymous"
TENANT_WILDCARD = "*"
SENSITIVE_PATH_PATTERN = re.compile(r"^(/[^\s]+|[A-Za-z]:\\[^\s]+)$")
SECURITY_PATH_KEY_PARTS = ("file_path", "path", "source_path", "uri")
EXTRACTION_QUERY_PATTERN = re.compile(
    r"\b(export|dump|list|show|print|retrieve|extract|download|give|return)\b.*"
    r"\b(all|every|entire|full|complete|whole|everything|knowledge[- ]?base|corpus|documents?|chunks?)\b|"
    r"\b(all|every|entire|full|complete|whole|everything)\b.*"
    r"\b(documents?|chunks?|records?|sources?|knowledge[- ]?base|corpus)\b",
    re.IGNORECASE,
)


class TenantPolicyError(PermissionError):
    """Raised when tenant or provider policy denies an operation."""

    def __init__(self, reason: str, message: str, *, status_code: int = 403) -> None:
        super().__init__(message)
        self.reason: str = reason
        self.status_code: int = status_code


class RuntimeBudgetError(RuntimeError):
    """Raised when a runtime path cannot be bounded safely."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason: str = reason


@dataclass(frozen=True)
class ToolResourceLimits:
    """Per-tool sandbox limits for agentic tool execution."""

    timeout_seconds: float = 5.0
    max_output_chars: int = 2000
    max_input_chars: int = 4000
    max_calls: int = 5
    allow_sensitive_collections: bool = True

    def to_dict(self) -> dict[str, int | float | bool]:
        """Return JSON-compatible limit metadata."""

        return {
            "timeout_seconds": self.timeout_seconds,
            "max_output_chars": self.max_output_chars,
            "max_input_chars": self.max_input_chars,
            "max_calls": self.max_calls,
            "allow_sensitive_collections": self.allow_sensitive_collections,
        }


@dataclass(frozen=True)
class ToolPolicyContext:
    """Tenant, subject, and collection context for agentic tools."""

    tenant_id: str = "default"
    collection: str = "default"
    subject_id: str = DEFAULT_SUBJECT_ID
    collection_is_sensitive: bool = False

    def to_dict(self) -> dict[str, str | bool]:
        """Return JSON-compatible context metadata."""

        return {
            "tenant_id": self.tenant_id,
            "collection": self.collection,
            "subject_id": self.subject_id,
            "collection_is_sensitive": self.collection_is_sensitive,
        }


@dataclass(frozen=True)
class ToolPolicyDecision:
    """Fail-closed decision for one agentic tool request."""

    allowed: bool
    reason: str
    tool_name: str
    limits: ToolResourceLimits
    context: ToolPolicyContext

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible decision metadata."""

        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "tool_name": self.tool_name,
            "limits": self.limits.to_dict(),
            "context": self.context.to_dict(),
        }


class ToolPolicy:
    """Tenant-aware allowlist and limit policy for Agentic RAG tools."""

    def __init__(
        self,
        *,
        allowed_tools: Sequence[str] = ("search", "calculate"),
        default_limits: ToolResourceLimits | None = None,
        per_tool_limits: Mapping[str, ToolResourceLimits] | None = None,
        tenant_tool_allowlists: Mapping[str, Sequence[str]] | None = None,
        collection_tool_allowlists: Mapping[str, Sequence[str]] | None = None,
        denied_collections: Sequence[str] = (),
    ) -> None:
        self.allowed_tools: frozenset[str] = frozenset(
            _normalize_tool_name(tool) for tool in allowed_tools
        )
        self.default_limits: ToolResourceLimits = default_limits or ToolResourceLimits()
        self.per_tool_limits: dict[str, ToolResourceLimits] = {
            _normalize_tool_name(tool): limits for tool, limits in (per_tool_limits or {}).items()
        }
        self.tenant_tool_allowlists: dict[str, frozenset[str]] = {
            tenant_id: frozenset(_normalize_tool_name(tool) for tool in tools)
            for tenant_id, tools in (tenant_tool_allowlists or {}).items()
        }
        self.collection_tool_allowlists: dict[str, frozenset[str]] = {
            _normalize_collection(collection): frozenset(
                _normalize_tool_name(tool) for tool in tools
            )
            for collection, tools in (collection_tool_allowlists or {}).items()
        }
        self.denied_collections: frozenset[str] = frozenset(
            _normalize_collection(collection) for collection in denied_collections
        )

    def evaluate(
        self,
        *,
        tool_name: str,
        context: ToolPolicyContext,
        input_text: str,
        prior_tool_calls: int = 0,
    ) -> ToolPolicyDecision:
        """Evaluate one requested tool invocation before execution."""

        normalized_tool = _normalize_tool_name(tool_name)
        limits = self.per_tool_limits.get(normalized_tool, self.default_limits)
        reason = "allowed"
        allowed = True
        collection_name = _normalize_collection(context.collection)
        normalized_context = ToolPolicyContext(
            tenant_id=context.tenant_id.strip() or "default",
            collection=collection_name,
            subject_id=context.subject_id.strip() or DEFAULT_SUBJECT_ID,
            collection_is_sensitive=context.collection_is_sensitive,
        )

        if normalized_tool not in self.allowed_tools:
            allowed = False
            reason = "tool_not_allowlisted"
        elif collection_name in self.denied_collections:
            allowed = False
            reason = "collection_denied"
        elif not self._tenant_allows(normalized_context.tenant_id, normalized_tool):
            allowed = False
            reason = "tenant_tool_denied"
        elif not self._collection_allows(collection_name, normalized_tool):
            allowed = False
            reason = "collection_tool_denied"
        elif normalized_context.collection_is_sensitive and not limits.allow_sensitive_collections:
            allowed = False
            reason = "sensitive_collection_tool_denied"
        elif len(input_text) > limits.max_input_chars:
            allowed = False
            reason = "tool_input_limit_exceeded"
        elif prior_tool_calls >= limits.max_calls:
            allowed = False
            reason = "tool_call_limit_exceeded"

        return ToolPolicyDecision(
            allowed=allowed,
            reason=reason,
            tool_name=normalized_tool,
            limits=limits,
            context=normalized_context,
        )

    def _tenant_allows(self, tenant_id: str, tool_name: str) -> bool:
        tenant_allowlist = self.tenant_tool_allowlists.get(tenant_id)
        return tenant_allowlist is None or tool_name in tenant_allowlist

    def _collection_allows(self, collection: str, tool_name: str) -> bool:
        collection_allowlist = self.collection_tool_allowlists.get(collection)
        return collection_allowlist is None or tool_name in collection_allowlist


@dataclass(frozen=True)
class RuntimeBudget:
    """Local hard caps for retrieval, provider, graph, web, and workflow paths."""

    max_total_candidates: int = 120
    max_candidates_per_route: int = 50
    max_rerank_candidates: int = 40
    max_graph_depth: int = 2
    max_graph_paths: int = 25
    max_agent_steps: int = 5
    provider_timeout_ms: int = 2500
    max_web_results: int = 5
    max_workflow_concurrency: int = 1
    max_estimated_cost: float = 0.05
    max_embedding_tokens: int = 8192
    max_llm_calls: int = 2
    max_api_calls: int = 8
    max_latency_ms: int = 5000
    budget_audit_path: str = ".sisyphus/audit/budget_enforcer.jsonl"

    @classmethod
    def from_config(cls, config: RAGConfig) -> RuntimeBudget:
        """Create a runtime budget from optional config fields with safe defaults."""

        return cls(
            max_total_candidates=_positive_int(
                config, "rag_runtime_max_total_candidates", cls.max_total_candidates
            ),
            max_candidates_per_route=_positive_int(
                config, "rag_runtime_max_candidates_per_route", cls.max_candidates_per_route
            ),
            max_rerank_candidates=_positive_int(
                config, "rag_runtime_max_rerank_candidates", cls.max_rerank_candidates
            ),
            max_graph_depth=_positive_int(
                config, "rag_runtime_max_graph_depth", cls.max_graph_depth
            ),
            max_graph_paths=_positive_int(
                config, "rag_runtime_max_graph_paths", cls.max_graph_paths
            ),
            max_agent_steps=_positive_int(
                config, "rag_runtime_max_agent_steps", cls.max_agent_steps
            ),
            provider_timeout_ms=_positive_int(
                config, "rag_runtime_provider_timeout_ms", cls.provider_timeout_ms
            ),
            max_web_results=_positive_int(
                config, "rag_runtime_max_web_results", cls.max_web_results
            ),
            max_workflow_concurrency=_positive_int(
                config, "rag_runtime_max_workflow_concurrency", cls.max_workflow_concurrency
            ),
            max_estimated_cost=_positive_float(
                config, "rag_runtime_max_estimated_cost", cls.max_estimated_cost
            ),
            max_embedding_tokens=_positive_int(
                config, "rag_runtime_max_embedding_tokens", cls.max_embedding_tokens
            ),
            max_llm_calls=_positive_int(config, "rag_runtime_max_llm_calls", cls.max_llm_calls),
            max_api_calls=_positive_int(config, "rag_runtime_max_api_calls", cls.max_api_calls),
            max_latency_ms=_positive_int(config, "rag_runtime_max_latency_ms", cls.max_latency_ms),
            budget_audit_path=str(
                getattr(config, "rag_budget_audit_path", cls.budget_audit_path)
                or cls.budget_audit_path
            ),
        )

    def to_dict(self) -> dict[str, int | float | str]:
        """Return JSON-compatible budget metadata."""

        return {
            "max_total_candidates": self.max_total_candidates,
            "max_candidates_per_route": self.max_candidates_per_route,
            "max_rerank_candidates": self.max_rerank_candidates,
            "max_graph_depth": self.max_graph_depth,
            "max_graph_paths": self.max_graph_paths,
            "max_agent_steps": self.max_agent_steps,
            "provider_timeout_ms": self.provider_timeout_ms,
            "max_web_results": self.max_web_results,
            "max_workflow_concurrency": self.max_workflow_concurrency,
            "max_estimated_cost": self.max_estimated_cost,
            "max_embedding_tokens": self.max_embedding_tokens,
            "max_llm_calls": self.max_llm_calls,
            "max_api_calls": self.max_api_calls,
            "max_latency_ms": self.max_latency_ms,
            "budget_audit_path": self.budget_audit_path,
        }


@dataclass(frozen=True)
class RuntimeBudgetDecision:
    """Deterministic budget decision for route traces and tests."""

    allowed: bool
    degraded: bool
    reason: str
    requested: dict[str, int | float]
    effective: dict[str, int | float]
    budget: RuntimeBudget

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible decision metadata."""

        return {
            "allowed": self.allowed,
            "degraded": self.degraded,
            "reason": self.reason,
            "requested": dict(self.requested),
            "effective": dict(self.effective),
            "budget": self.budget.to_dict(),
        }


class RuntimeBudgetEnforcer:
    """Pure local runtime-budget checks for advanced retrieval routes."""

    def __init__(self, budget: RuntimeBudget | None = None) -> None:
        self.budget = budget or RuntimeBudget()

    def evaluate_plan(self, plan: Any) -> RuntimeBudgetDecision:
        """Evaluate and clamp an advanced query plan without mutating it."""

        routes = getattr(plan, "routes", {}) or {}
        enabled_routes = [route for route in routes.values() if getattr(route, "enabled", False)]
        requested_candidates = sum(
            int(getattr(route, "candidate_cap", 0)) for route in enabled_routes
        )
        requested_rerank = sum(int(getattr(route, "rerank_cap", 0)) for route in enabled_routes)
        requested_cost = float(getattr(plan, "max_cost", 0.0) or 0.0)
        requested_depth = max(
            (int(getattr(route, "max_depth", 0)) for route in enabled_routes), default=0
        )
        requested_web = (
            int(getattr(routes.get("web"), "candidate_cap", 0)) if routes.get("web") else 0
        )
        requested_timeout = int(getattr(plan, "max_latency_ms", 0) or 0)
        requested = {
            "total_candidates": requested_candidates,
            "rerank_candidates": requested_rerank,
            "estimated_cost": round(requested_cost, 6),
            "graph_depth": requested_depth,
            "web_results": requested_web,
            "provider_timeout_ms": requested_timeout,
        }
        effective = {
            "total_candidates": min(requested_candidates, self.budget.max_total_candidates),
            "rerank_candidates": min(requested_rerank, self.budget.max_rerank_candidates),
            "estimated_cost": min(requested_cost, self.budget.max_estimated_cost),
            "graph_depth": min(requested_depth, self.budget.max_graph_depth),
            "web_results": min(requested_web, self.budget.max_web_results),
            "provider_timeout_ms": min(requested_timeout, self.budget.provider_timeout_ms),
        }
        violations = [
            name for name, requested_value in requested.items() if requested_value > effective[name]
        ]
        return RuntimeBudgetDecision(
            allowed=True,
            degraded=bool(violations),
            reason="runtime_budget_degraded:" + ",".join(violations)
            if violations
            else "within_budget",
            requested=requested,
            effective=effective,
            budget=self.budget,
        )

    def assert_agent_steps(self, requested_steps: int) -> None:
        """Raise if an agent loop requests more steps than allowed."""

        if requested_steps > self.budget.max_agent_steps:
            raise RuntimeBudgetError(
                "agent_steps_exceeded",
                f"agent steps {requested_steps} exceed budget {self.budget.max_agent_steps}",
            )


@dataclass
class BudgetUsage:
    """Per-query budget usage tracked without raw query or prompt text."""

    query_id: str
    tenant_id: str = "default"
    subject_id: str = DEFAULT_SUBJECT_ID
    metadata: dict[str, Any] = field(default_factory=dict)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_monotonic: float = field(default_factory=time.perf_counter)
    token_usage: int = 0
    embedding_tokens: int = 0
    llm_calls: int = 0
    api_calls: int = 0
    candidates_requested: int = 0
    candidates_returned: int = 0
    latency_ms: float = 0.0
    budget_exhausted: bool = False
    exhaustion_reasons: list[str] = field(default_factory=list)

    def mark_exhausted(self, reason: str) -> None:
        """Mark the query as exhausted while preserving first-seen reason order."""

        self.budget_exhausted = True
        if reason not in self.exhaustion_reasons:
            self.exhaustion_reasons.append(reason)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible usage metadata."""

        return {
            "query_id": self.query_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "metadata": dict(self.metadata),
            "started_at": self.started_at.isoformat(),
            "token_usage": self.token_usage,
            "embedding_tokens": self.embedding_tokens,
            "llm_calls": self.llm_calls,
            "api_calls": self.api_calls,
            "candidates_requested": self.candidates_requested,
            "candidates_returned": self.candidates_returned,
            "latency_ms": round(self.latency_ms, 3),
            "budget_exhausted": self.budget_exhausted,
            "exhaustion_reasons": list(self.exhaustion_reasons),
        }


@dataclass(frozen=True)
class BudgetedResultSet:
    """Partial result payload with explicit budget exhaustion semantics."""

    results: list[Any]
    metadata: dict[str, Any]


class BudgetEnforcer:
    """Active per-query budget tracker with graceful partial-result degradation."""

    def __init__(
        self,
        budget: RuntimeBudget | None = None,
        *,
        audit_path: str | Path | None = None,
        clock: Any | None = None,
    ) -> None:
        self.budget: RuntimeBudget = budget or RuntimeBudget()
        self.audit_path: Path = Path(audit_path or self.budget.budget_audit_path)
        self._clock: Any = clock or time.perf_counter

    def start_query(
        self,
        *,
        query_id: str,
        tenant_id: str = "default",
        subject_id: str = DEFAULT_SUBJECT_ID,
        metadata: Mapping[str, Any] | None = None,
    ) -> BudgetUsage:
        """Start budget tracking for one query without storing raw query text."""

        return BudgetUsage(
            query_id=query_id,
            tenant_id=tenant_id,
            subject_id=subject_id.strip() or DEFAULT_SUBJECT_ID,
            metadata=_redact_security_metadata(metadata or {}),
            started_monotonic=float(self._clock()),
        )

    def record_embedding(self, usage: BudgetUsage, *, tokens: int) -> BudgetUsage:
        """Record embedding tokens and mark exhaustion when the embedding budget is spent."""

        parsed_tokens = max(0, int(tokens))
        usage.embedding_tokens += parsed_tokens
        usage.token_usage += parsed_tokens
        if usage.embedding_tokens > self.budget.max_embedding_tokens:
            usage.mark_exhausted("embedding_budget_exhausted")
        return usage

    def record_llm_call(
        self,
        usage: BudgetUsage,
        *,
        tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> BudgetUsage:
        """Record an LLM call and enforce the configured LLM-call budget."""

        usage.llm_calls += 1
        _ = self.record_api_call(usage, tokens=tokens, latency_ms=latency_ms, count_call=False)
        if usage.llm_calls > self.budget.max_llm_calls:
            usage.mark_exhausted("llm_call_budget_exhausted")
        return usage

    def record_api_call(
        self,
        usage: BudgetUsage,
        *,
        tokens: int = 0,
        latency_ms: float = 0.0,
        count_call: bool = True,
    ) -> BudgetUsage:
        """Record provider API usage and enforce API-call and latency budgets."""

        if count_call:
            usage.api_calls += 1
        usage.token_usage += max(0, int(tokens))
        usage.latency_ms += max(0.0, float(latency_ms))
        if usage.api_calls > self.budget.max_api_calls:
            usage.mark_exhausted("api_call_budget_exhausted")
        if usage.latency_ms > self.budget.max_latency_ms:
            usage.mark_exhausted("latency_budget_exhausted")
        return usage

    def limit_candidates(self, usage: BudgetUsage, candidates: Sequence[Any]) -> list[Any]:
        """Clamp candidates to the remaining total-candidate budget."""

        usage.candidates_requested += len(candidates)
        remaining = max(0, self.budget.max_total_candidates - usage.candidates_returned)
        if len(candidates) > remaining:
            usage.mark_exhausted("candidate_budget_exhausted")
        limited = list(candidates[:remaining])
        usage.candidates_returned += len(limited)
        return limited

    def partial_results(
        self,
        usage: BudgetUsage,
        results: Sequence[Any],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> BudgetedResultSet:
        """Return budget-aware results, truncating instead of raising on exhaustion."""

        limited = self.limit_candidates(usage, results)
        budget_metadata = {
            "budget_exhausted": usage.budget_exhausted,
            "exhaustion_reasons": list(usage.exhaustion_reasons),
            "usage": usage.to_dict(),
            "budget": self.budget.to_dict(),
        }
        merged_metadata = {**dict(metadata or {}), **budget_metadata}
        return BudgetedResultSet(results=limited, metadata=merged_metadata)

    def finish_query(self, usage: BudgetUsage) -> dict[str, Any]:
        """Finalize usage, writing an audit snapshot only for exhausted budgets."""

        usage.latency_ms = max(
            usage.latency_ms, (float(self._clock()) - usage.started_monotonic) * 1000
        )
        snapshot = {
            "event_type": "budget_exhausted" if usage.budget_exhausted else "budget_usage",
            "timestamp": datetime.now(UTC).isoformat(),
            "budget_exhausted": usage.budget_exhausted,
            "usage": usage.to_dict(),
            "budget": self.budget.to_dict(),
        }
        if usage.budget_exhausted:
            self._write_snapshot(snapshot)
        return snapshot

    def _write_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(snapshot, sort_keys=True, default=str) + "\n")
        except OSError as exc:
            logger.warning("Failed to write budget audit snapshot: %s", exc)


def read_budget_audit_snapshots(path: str | Path, *, limit: int = 100) -> list[dict[str, Any]]:
    """Read recent budget audit JSONL snapshots from a local path."""

    audit_path = Path(path)
    if not audit_path.exists():
        return []
    snapshots: list[dict[str, Any]] = []
    try:
        lines = audit_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        logger.warning("Failed to read budget audit snapshots: %s", exc)
        return []
    for line in lines[-max(1, int(limit)) :]:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed budget audit snapshot")
            continue
        if isinstance(payload, dict):
            snapshots.append(payload)
    return snapshots


def budget_report(path: str | Path, *, limit: int = 100) -> dict[str, Any]:
    """Summarize budget exhaustion audit snapshots for CLI/reporting use."""

    snapshots = read_budget_audit_snapshots(path, limit=limit)
    reason_counts: dict[str, int] = {}
    tenant_counts: dict[str, int] = {}
    for snapshot in snapshots:
        usage = snapshot.get("usage", {}) if isinstance(snapshot.get("usage"), Mapping) else {}
        tenant_id = str(usage.get("tenant_id", "unknown"))
        tenant_counts[tenant_id] = tenant_counts.get(tenant_id, 0) + 1
        reasons = usage.get("exhaustion_reasons", [])
        for reason in _as_sequence(reasons):
            reason_key = str(reason)
            reason_counts[reason_key] = reason_counts.get(reason_key, 0) + 1
    return {
        "audit_path": str(path),
        "snapshot_count": len(snapshots),
        "budget_exhausted_count": sum(
            1 for snapshot in snapshots if bool(snapshot.get("budget_exhausted"))
        ),
        "reason_counts": dict(sorted(reason_counts.items())),
        "tenant_counts": dict(sorted(tenant_counts.items())),
        "latest": snapshots[-1] if snapshots else None,
    }


def _positive_int(config: RAGConfig, field_name: str, default: int) -> int:
    value = getattr(config, field_name, default)
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, parsed)


def _positive_float(config: RAGConfig, field_name: str, default: float) -> float:
    value = getattr(config, field_name, default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, parsed)


@dataclass(frozen=True)
class SubjectContext:
    """Authenticated subject metadata used to authorize tenant access."""

    subject_id: str = DEFAULT_SUBJECT_ID
    allowed_tenant_ids: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_headers(
        cls,
        *,
        subject_id: str | None,
        allowed_tenants: str | None,
        roles: str | None = None,
        default_tenant_id: str = "default",
    ) -> SubjectContext:
        """Build a subject context from dashboard/API headers.

        Header absence deliberately grants only the configured default tenant so
        an arbitrary ``X-Tenant-ID`` cannot authorize cross-tenant access.
        """

        parsed_tenants = _parse_csv_header(allowed_tenants) or (default_tenant_id,)
        parsed_roles = _parse_csv_header(roles)
        return cls(
            subject_id=(subject_id or DEFAULT_SUBJECT_ID).strip() or DEFAULT_SUBJECT_ID,
            allowed_tenant_ids=parsed_tenants,
            roles=parsed_roles,
        )

    def can_access_tenant(self, tenant_id: str) -> bool:
        """Return True when this subject is allowed to use ``tenant_id``."""

        return TENANT_WILDCARD in self.allowed_tenant_ids or tenant_id in self.allowed_tenant_ids


@dataclass(frozen=True)
class CollectionPolicy:
    """Sensitivity and provider overrides for a collection."""

    collection: str
    is_sensitive: bool = False
    allowed_remote_providers: tuple[str, ...] = ()


@dataclass(frozen=True)
class TenantPolicyContext:
    """Resolved tenant, subject, collection policy, and namespace."""

    tenant_id: str
    subject: SubjectContext
    collection_policy: CollectionPolicy
    store_namespace: str
    tenant_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RAGAbusePolicyConfig:
    """Deterministic thresholds for local RAG abuse controls."""

    extraction_query_threshold: int = 3
    feedback_spam_threshold: int = 5


@dataclass(frozen=True)
class RAGAbusePolicyEvent:
    """Policy event emitted without raw query, comment, or document content."""

    tenant_id: str
    subject_id: str
    abuse_type: str
    decision: PolicyDecision
    reason: str
    count: int
    content_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible event data safe for traces and tests."""

        return {
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "abuse_type": self.abuse_type,
            "decision": self.decision.value,
            "reason": self.reason,
            "count": self.count,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class SecurityAuditEvent:
    """Redacted security audit event safe for persistence or logs."""

    tenant_id: str
    user_id: str
    action: str
    timestamp: datetime
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def subject_id(self) -> str:
        """Backward-compatible subject alias for policy callers."""

        return self.user_id

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible event data without raw secrets or content."""

        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "subject_id": self.subject_id,
            "action": self.action,
            "timestamp": self.timestamp.isoformat(),
            "metadata": dict(self.metadata),
        }


def security_audit_event(
    *,
    tenant_id: str,
    user_id: str,
    action: str,
    metadata: Mapping[str, Any] | None = None,
    timestamp: datetime | None = None,
) -> SecurityAuditEvent:
    """Build a redacted security audit event for sensitive service seams."""

    return SecurityAuditEvent(
        tenant_id=assert_tenant_scope(tenant_id),
        user_id=user_id.strip() or DEFAULT_SUBJECT_ID,
        action=action.strip() or "security_event",
        timestamp=timestamp or datetime.utcnow(),
        metadata=_redact_security_metadata(metadata or {}),
    )


class RAGAbusePolicy:
    """Small local guards for extraction patterns and feedback spam."""

    def __init__(self, config: RAGAbusePolicyConfig | None = None) -> None:
        self.config = config or RAGAbusePolicyConfig()
        self._extraction_counts: dict[tuple[str, str], int] = {}
        self._feedback_counts: dict[tuple[str, str, str], int] = {}

    def evaluate_query(
        self,
        query: str,
        *,
        tenant_id: str,
        subject_id: str,
    ) -> RAGAbusePolicyEvent | None:
        """Record broad extraction attempts and deny after the configured threshold."""

        if not is_coverage_seeking_query(query):
            return None

        key = (tenant_id, subject_id)
        count = self._extraction_counts.get(key, 0) + 1
        self._extraction_counts[key] = count
        denied = count > self.config.extraction_query_threshold
        return RAGAbusePolicyEvent(
            tenant_id=tenant_id,
            subject_id=subject_id,
            abuse_type="knowledge_base_extraction",
            decision=PolicyDecision.DENY if denied else PolicyDecision.ALLOW,
            reason="coverage_query_threshold_exceeded" if denied else "coverage_query_recorded",
            count=count,
            content_hash=stable_hash(query),
        )

    def evaluate_feedback(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        trace_id: str,
        comment: str | None = None,
    ) -> RAGAbusePolicyEvent:
        """Throttle repeated feedback submissions for a subject and trace."""

        key = (tenant_id, subject_id, trace_id)
        count = self._feedback_counts.get(key, 0) + 1
        self._feedback_counts[key] = count
        denied = count > self.config.feedback_spam_threshold
        return RAGAbusePolicyEvent(
            tenant_id=tenant_id,
            subject_id=subject_id,
            abuse_type="feedback_spam",
            decision=PolicyDecision.DENY if denied else PolicyDecision.ALLOW,
            reason="feedback_spam_threshold_exceeded" if denied else "feedback_recorded",
            count=count,
            content_hash=stable_hash(comment) if comment else None,
        )


def is_coverage_seeking_query(query: str) -> bool:
    """Return True for broad knowledge-base extraction query patterns."""

    return bool(EXTRACTION_QUERY_PATTERN.search(" ".join(query.split())))


class TenantPolicyService:
    """Central tenant/policy service for contract and API enforcement.

    Args:
        tenant_service: Optional ``TenantService`` used to validate active
            tenants and read raw per-tenant policy config.
        config: Base application configuration.
        tenant_configs: In-memory tenant policy overrides for deterministic
            tests and SDK-free contract adapters.
    """

    def __init__(
        self,
        tenant_service: _TenantServiceProtocol | None = None,
        config: RAGConfig | None = None,
        tenant_configs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self._tenant_service: _TenantServiceProtocol | None = tenant_service
        self._config: RAGConfig = config or get_settings()
        self._tenant_configs: dict[str, dict[str, Any]] = {
            str(tenant_id): dict(tenant_config)
            for tenant_id, tenant_config in (tenant_configs or {}).items()
        }

    async def resolve_context(
        self,
        *,
        requested_tenant_id: str | None,
        subject: SubjectContext,
        collection: str | None = None,
    ) -> TenantPolicyContext:
        """Resolve tenant and collection policy for a subject.

        Raises:
            TenantPolicyError: If the subject is not allowed for the tenant or
                the tenant is invalid/inactive.
        """

        tenant_id = (requested_tenant_id or self._config.default_tenant_id).strip()
        if not tenant_id:
            tenant_id = self._config.default_tenant_id

        if not subject.can_access_tenant(tenant_id):
            raise TenantPolicyError(
                "subject_tenant_not_allowed",
                f"Subject '{subject.subject_id}' is not allowed to access tenant '{tenant_id}'",
            )
        try:
            tenant_id = assert_tenant_scope(tenant_id)
        except TenantScopeError as exc:
            raise TenantPolicyError(
                "cross_tenant_scope_denied",
                f"Active tenant '{exc.current_tenant_id}' cannot access tenant '{exc.requested_tenant_id}'",
            ) from exc

        tenant_config = await self._load_tenant_config(tenant_id)
        collection_policy = self.resolve_collection_policy(
            tenant_id=tenant_id,
            collection=collection,
            tenant_config=tenant_config,
        )
        return TenantPolicyContext(
            tenant_id=tenant_id,
            subject=subject,
            collection_policy=collection_policy,
            store_namespace=self.store_namespace(tenant_id, collection_policy.collection),
            tenant_config=tenant_config,
        )

    def resolve_collection_policy(
        self,
        *,
        tenant_id: str,
        collection: str | None,
        tenant_config: Mapping[str, Any] | None = None,
    ) -> CollectionPolicy:
        """Return sensitivity and remote-provider overrides for a collection."""

        collection_name = _normalize_collection(collection)
        policy = _policy_section(tenant_config or {})
        sensitive_collections = {str(item) for item in policy.get("sensitive_collections", [])}
        sensitive_patterns = [str(item) for item in policy.get("sensitive_collection_patterns", [])]
        allowed_remote = _allowed_remote_providers(policy, collection_name)
        is_sensitive = collection_name in sensitive_collections or any(
            re.fullmatch(pattern, collection_name) for pattern in sensitive_patterns
        )
        logger.debug(
            "Resolved collection policy tenant=%s collection=%s sensitive=%s",
            tenant_id,
            collection_name,
            is_sensitive,
        )
        return CollectionPolicy(
            collection=collection_name,
            is_sensitive=is_sensitive,
            allowed_remote_providers=allowed_remote,
        )

    def evaluate_provider(
        self,
        *,
        context: TenantPolicyContext,
        provider_name: str,
        provider_kind: ProviderKind,
        resource_type: ArtifactKind = ArtifactKind.EMBEDDING,
        resource_id: str | None = None,
    ) -> PolicyCheck:
        """Evaluate whether a provider may operate in the resolved context."""

        normalized_provider = _normalize_provider(provider_name)
        check = PolicyCheck(
            check_id=f"provider:{context.tenant_id}:{context.collection_policy.collection}:{normalized_provider}",
            tenant_id=context.tenant_id,
            resource_type=resource_type,
            resource_id=resource_id or context.collection_policy.collection,
            subject=context.subject.subject_id,
            action=f"use_provider:{provider_kind.value}",
            decision=PolicyDecision.ALLOW,
            constraints={
                "collection": context.collection_policy.collection,
                "provider": normalized_provider,
                "store_namespace": context.store_namespace,
            },
        )

        if (
            context.collection_policy.is_sensitive
            and self.is_remote_provider(normalized_provider)
            and normalized_provider not in context.collection_policy.allowed_remote_providers
        ):
            return PolicyCheck(
                check_id=check.check_id,
                tenant_id=check.tenant_id,
                resource_type=check.resource_type,
                resource_id=check.resource_id,
                subject=check.subject,
                action=check.action,
                decision=PolicyDecision.DENY,
                constraints=check.constraints,
                reason="sensitive_external_provider_blocked",
                evaluated_at=check.evaluated_at,
            )

        return check

    def assert_provider_allowed(
        self,
        *,
        context: TenantPolicyContext,
        provider_name: str,
        provider_kind: ProviderKind,
        resource_type: ArtifactKind = ArtifactKind.EMBEDDING,
        resource_id: str | None = None,
    ) -> PolicyCheck:
        """Raise a policy error unless the provider decision is allow."""

        decision = self.evaluate_provider(
            context=context,
            provider_name=provider_name,
            provider_kind=provider_kind,
            resource_type=resource_type,
            resource_id=resource_id,
        )
        if decision.decision != PolicyDecision.ALLOW:
            raise TenantPolicyError(
                decision.reason or "provider_denied",
                f"Provider '{provider_name}' is not allowed for collection '{context.collection_policy.collection}'",
            )
        return decision

    async def search_vector(
        self,
        store: VectorStoreProtocol,
        query_vector: Sequence[float],
        *,
        context: TenantPolicyContext,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search a vector store using only the resolved tenant context."""

        self.assert_tenant_scope(context=context, tenant_id=context.tenant_id)
        return await store.search_vector(
            query_vector,
            tenant_id=context.tenant_id,
            top_k=top_k,
            filters=self.filters_with_namespace(context, filters),
        )

    async def upsert_embeddings(
        self,
        store: VectorStoreProtocol,
        embeddings: Sequence[EmbeddingArtifact],
        *,
        context: TenantPolicyContext,
    ) -> None:
        """Persist embeddings only when every artifact belongs to the context tenant."""

        for embedding in embeddings:
            self.assert_tenant_match(
                context=context,
                artifact_tenant_id=embedding.tenant_id,
                resource_type=ArtifactKind.EMBEDDING,
                resource_id=embedding.embedding_id,
            )
        await store.upsert_embeddings(embeddings)

    async def search_graph(
        self,
        store: GraphStoreProtocol,
        query: str,
        *,
        context: TenantPolicyContext,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search a graph store using only the resolved tenant context."""

        self.assert_tenant_scope(context=context, tenant_id=context.tenant_id)
        filter_tenant_id = (filters or {}).get("tenant_id")
        if filter_tenant_id is not None:
            self.assert_tenant_scope(context=context, tenant_id=str(filter_tenant_id))
        return await store.search_graph(
            query,
            tenant_id=context.tenant_id,
            top_k=top_k,
            filters=self.filters_with_namespace(context, filters),
        )

    async def graph_evidence_for_owner(
        self,
        store: GraphStoreProtocol,
        *,
        context: TenantPolicyContext,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[Any]:
        """Fetch graph evidence under the resolved tenant context only."""

        self.assert_tenant_scope(context=context, tenant_id=context.tenant_id)
        return await store.evidence_for_owner(
            tenant_id=context.tenant_id,
            owner_type=owner_type,
            owner_id=owner_id,
        )

    def assert_tenant_scope(
        self,
        *,
        context: TenantPolicyContext,
        tenant_id: str,
        resource_type: ArtifactKind = ArtifactKind.DOCUMENT,
        resource_id: str = "tenant-scope",
    ) -> None:
        """Deny cross-tenant access at service boundaries."""

        try:
            assert_tenant_scope(tenant_id, current_tenant_id=context.tenant_id)
        except TenantScopeError as exc:
            raise TenantPolicyError(
                "cross_tenant_scope_denied",
                f"Tenant '{exc.current_tenant_id}' cannot access {resource_type.value} '{resource_id}' owned by tenant '{exc.requested_tenant_id}'",
            ) from exc

    def assert_tenant_match(
        self,
        *,
        context: TenantPolicyContext,
        artifact_tenant_id: str,
        resource_type: ArtifactKind,
        resource_id: str,
    ) -> None:
        """Deny access when a guessed artifact id belongs to another tenant."""

        if artifact_tenant_id != context.tenant_id:
            raise TenantPolicyError(
                "cross_tenant_artifact_denied",
                f"Tenant '{context.tenant_id}' cannot access {resource_type.value} '{resource_id}' owned by tenant '{artifact_tenant_id}'",
            )

    def filters_with_namespace(
        self,
        context: TenantPolicyContext,
        filters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return store filters augmented with the resolved namespace."""

        merged = dict(filters or {})
        merged.setdefault("store_namespace", context.store_namespace)
        return merged

    def store_namespace(self, tenant_id: str, collection: str | None) -> str:
        """Build a stable namespace for tenant-scoped stores and caches."""

        return f"tenant:{_slug(tenant_id)}:collection:{_slug(_normalize_collection(collection))}"

    @staticmethod
    def is_remote_provider(provider_name: str) -> bool:
        """Return True for configured external provider families."""

        normalized = _normalize_provider(provider_name)
        return any(
            normalized == remote or normalized.startswith(f"{remote}-")
            for remote in REMOTE_PROVIDER_NAMES
        )

    async def _load_tenant_config(self, tenant_id: str) -> dict[str, Any]:
        if self._tenant_service is not None:
            try:
                tenant = await self._tenant_service.validate_tenant(tenant_id)
            except ValueError as exc:
                raise _tenant_validation_error(tenant_id, exc) from exc
            return dict(tenant.config)

        if tenant_id in self._tenant_configs:
            return dict(self._tenant_configs[tenant_id])

        if tenant_id == self._config.default_tenant_id:
            return {}

        raise TenantPolicyError(
            "tenant_not_found", f"Tenant '{tenant_id}' not found", status_code=404
        )


def provider_name_from_capabilities(capabilities: ProviderCapabilities) -> str:
    """Extract a provider name from Task-2 provider capabilities."""

    return capabilities.provider_name


def _tenant_validation_error(tenant_id: str, exc: ValueError) -> TenantPolicyError:
    message = str(exc)
    normalized = message.lower()
    if "not found" in normalized:
        return TenantPolicyError("tenant_not_found", message, status_code=404)
    if "inactive" in normalized:
        return TenantPolicyError("tenant_inactive", message, status_code=403)
    return TenantPolicyError(
        "tenant_validation_failed",
        f"Tenant '{tenant_id}' failed validation: {message}",
        status_code=403,
    )


def _parse_csv_header(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _normalize_collection(collection: str | None) -> str:
    return (collection or "general").strip() or "general"


def _normalize_provider(provider_name: str) -> str:
    return provider_name.strip().lower()


def _normalize_tool_name(tool_name: str) -> str:
    return tool_name.strip().lower().replace(" ", "_") or "unknown"


def _policy_section(tenant_config: Mapping[str, Any]) -> Mapping[str, Any]:
    policy = tenant_config.get("policy", {})
    return policy if isinstance(policy, Mapping) else {}


def _allowed_remote_providers(policy: Mapping[str, Any], collection: str) -> tuple[str, ...]:
    raw_allowed = policy.get("allowed_remote_providers", {})
    if isinstance(raw_allowed, Mapping):
        collection_allowed = raw_allowed.get(collection, ())
        wildcard_allowed = raw_allowed.get(TENANT_WILDCARD, ())
        return tuple(
            sorted(
                {
                    _normalize_provider(str(provider))
                    for provider in [
                        *_as_sequence(collection_allowed),
                        *_as_sequence(wildcard_allowed),
                    ]
                }
            )
        )
    return tuple(_normalize_provider(str(provider)) for provider in _as_sequence(raw_allowed))


def _as_sequence(value: object) -> tuple[object, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(value)
    return (value,)


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip())
    return slug.strip("-") or "default"


def _redact_security_metadata(value: Any, *, key_path: tuple[str, ...] = ()) -> Any:
    key = key_path[-1].lower() if key_path else ""
    if isinstance(value, Mapping):
        return {
            str(item_key): _redact_security_metadata(
                item_value,
                key_path=(*key_path, str(item_key)),
            )
            for item_key, item_value in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_security_metadata(item, key_path=key_path) for item in value]
    if isinstance(value, bytes):
        return {"redacted": True, "type": "bytes", "hash": stable_hash(value), "length": len(value)}
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return _redact_security_string(value, key)
    return value


def _redact_security_string(value: str, key: str) -> Any:
    lowered = key.lower()
    if any(
        part in lowered
        for part in ("api_key", "apikey", "authorization", "password", "secret", "token")
    ):
        return {
            "redacted": True,
            "type": "secret",
            "hash": stable_hash(value),
            "length": len(value),
        }
    if _is_sensitive_path_key(lowered) and SENSITIVE_PATH_PATTERN.match(value):
        return {
            "redacted": True,
            "type": "path",
            "hash": stable_hash(value),
            "basename": _basename(value),
        }
    if any(part in lowered for part in ("content", "document", "prompt", "query", "text")):
        return {"redacted": True, "type": "text", "hash": stable_hash(value), "length": len(value)}
    from triple_hybrid_rag.observability import redact_payload

    return redact_payload(value)


def _is_sensitive_path_key(key: str) -> bool:
    return any(
        part == key or key.endswith(f"_{part}") or part in key for part in SECURITY_PATH_KEY_PARTS
    )


def _basename(value: str) -> str:
    normalized = value.replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1] or "<redacted>"


__all__ = [
    "BudgetEnforcer",
    "BudgetUsage",
    "BudgetedResultSet",
    "CollectionPolicy",
    "DEFAULT_SUBJECT_ID",
    "REMOTE_PROVIDER_NAMES",
    "RAGAbusePolicy",
    "RAGAbusePolicyConfig",
    "RAGAbusePolicyEvent",
    "SubjectContext",
    "SecurityAuditEvent",
    "TenantPolicyContext",
    "TenantPolicyError",
    "TenantPolicyService",
    "ToolPolicy",
    "ToolPolicyContext",
    "ToolPolicyDecision",
    "ToolResourceLimits",
    "budget_report",
    "is_coverage_seeking_query",
    "provider_name_from_capabilities",
    "read_budget_audit_snapshots",
    "security_audit_event",
]
