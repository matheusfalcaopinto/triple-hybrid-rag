"""Canonical async retrieval service shared by RAG, dashboard, and pipelines."""

from __future__ import annotations

import copy
import importlib
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import asyncpg

from triple_hybrid_rag.capabilities import GateStatus, resolve_capability
from triple_hybrid_rag.citations import (
    evidence_map_from_citations,
    format_citations,
    source_spans_from_citations,
)
from triple_hybrid_rag.code_ingestion_contract import CODE_INGESTION_EXPLICIT_MODE
from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, ProviderKind, SpanOffsets
from triple_hybrid_rag.core import QueryPlanner, Reranker, RRFFusion, get_embedder
from triple_hybrid_rag.core.reranker import get_reranker
from triple_hybrid_rag.graph import SQLGraphFallback
from triple_hybrid_rag.graph.temporal_decay import TemporalDecayPolicy
from triple_hybrid_rag.policy import (
    BudgetEnforcer,
    BudgetUsage,
    RuntimeBudget,
    RuntimeBudgetEnforcer,
    SubjectContext,
    TenantPolicyService,
)
from triple_hybrid_rag.retrieval.batch import BatchRetrievalConfig, BatchRetrievalPlanner
from triple_hybrid_rag.retrieval.context_compression import CompressionConfig, ContextCompressor
from triple_hybrid_rag.retrieval.diversity import DiversityConfig, DiversityOptimizer
from triple_hybrid_rag.retrieval.observability import RetrievalObservabilityExporter
from triple_hybrid_rag.types import (
    Modality,
    QueryPlan,
    RetrievalResult,
    SearchChannel,
    SearchResult,
)

logger = logging.getLogger(__name__)
SearchFn = Callable[..., Sequence[Any] | Awaitable[Sequence[Any]]]
_observability = importlib.import_module("triple_hybrid_rag.observability")
RedactedObservabilityService = cast(Any, _observability).RedactedObservabilityService
query_trace_to_dict = cast(Any, _observability).query_trace_to_dict


@dataclass(frozen=True)
class RetrievalServiceRequest:
    """Request accepted by the canonical retrieval service."""

    query: str
    tenant_id: str = "default"
    collection: str | None = None
    top_k: int | None = None
    subject: SubjectContext | None = None
    trace_id: str | None = None
    explain: bool = False


@dataclass
class RetrievalTrace:
    """Trace metadata exposed on retrieval results."""

    trace_id: str = field(default_factory=lambda: f"retrieval-{uuid4()}")
    stages: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    route_policy: dict[str, Any] = field(default_factory=dict)
    channel_counts: dict[str, int] = field(default_factory=dict)
    enhancement_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def mark(self, stage: str, started: float) -> None:
        self.stages.append(stage)
        self.timings_ms[stage] = round((time.perf_counter() - started) * 1000, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "stages": list(self.stages),
            "timings_ms": dict(self.timings_ms),
            "route_policy": dict(self.route_policy),
            "channel_counts": dict(self.channel_counts),
            "enhancement_status": dict(self.enhancement_status),
            "warnings": [dict(warning) for warning in self.warnings],
        }

    def warn(self, *, channel: str, stage: str, reason: str) -> None:
        self.warnings.append(
            {
                "channel": channel,
                "stage": stage,
                "reason": reason,
                "degraded": True,
            }
        )


class CanonicalRetrievalService:
    """Async policy-aware orchestration for all production retrieval entrypoints."""

    def __init__(
        self,
        *,
        config: RAGConfig | None = None,
        pool: asyncpg.Pool | None = None,
        policy_service: TenantPolicyService | None = None,
        embedder: Any | None = None,
        query_planner: QueryPlanner | None = None,
        fusion: RRFFusion | None = None,
        reranker: Reranker | None = None,
        hyde_generator: Any | None = None,
        query_expander: Any | None = None,
        semantic_search_fn: SearchFn | None = None,
        lexical_search_fn: SearchFn | None = None,
        graph_search_fn: SearchFn | None = None,
        sparse_search_fn: SearchFn | None = None,
        memory_search_fn: SearchFn | None = None,
        eval_gate_status: Mapping[str, GateStatus | str] | None = None,
        tenant_overrides: Mapping[str, bool] | None = None,
        trace_service: Any | None = None,
        runtime_budget: RuntimeBudget | None = None,
        diversity_optimizer: DiversityOptimizer | None = None,
        context_compressor: ContextCompressor | None = None,
        observability_exporter: RetrievalObservabilityExporter | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.pool = pool
        self.policy_service = policy_service
        self.embedder = embedder
        self.query_planner = query_planner or QueryPlanner(self.config)
        self.fusion = fusion or RRFFusion(self.config)
        self.reranker = reranker
        self.hyde_generator = hyde_generator
        self.query_expander = query_expander
        self.semantic_search_fn = semantic_search_fn
        self.lexical_search_fn = lexical_search_fn
        self.graph_search_fn = graph_search_fn
        self.sparse_search_fn = sparse_search_fn
        self.memory_search_fn = memory_search_fn
        self.eval_gate_status = eval_gate_status
        self.tenant_overrides = tenant_overrides
        self.trace_service = trace_service or RedactedObservabilityService()
        self.runtime_budget = runtime_budget or RuntimeBudget.from_config(self.config)
        self.diversity_optimizer = diversity_optimizer or DiversityOptimizer(
            DiversityConfig.from_rag_config(self.config)
        )
        self.context_compressor = context_compressor or ContextCompressor(
            CompressionConfig.from_rag_config(self.config)
        )
        self.observability_exporter = observability_exporter or RetrievalObservabilityExporter.from_rag_config(
            self.config
        )
        self.batch_retrieval_planner = BatchRetrievalPlanner(
            BatchRetrievalConfig.from_rag_config(self.config)
        )
        self.budget_enforcer = RuntimeBudgetEnforcer(self.runtime_budget)
        self.active_budget_enforcer = BudgetEnforcer(self.runtime_budget)
        self._owned_components: list[Any] = []

    async def close(self) -> None:
        """Close components created lazily by the service."""

        for component in self._owned_components:
            close = getattr(component, "close", None)
            if close is not None:
                await _maybe_await(close())
        self._owned_components.clear()

    async def retrieve_batch(
        self,
        requests: Sequence[RetrievalServiceRequest],
    ) -> list[RetrievalResult]:
        """Retrieve multiple requests with optional conservative batch coalescing."""

        if not requests:
            return []
        plan = self.batch_retrieval_planner.plan([request.query for request in requests])
        if not plan.enabled:
            return [await self.retrieve(request) for request in requests]

        grouped_requests = _requests_by_coalesced_group(requests, plan)
        responses_by_query_index: dict[int, RetrievalResult] = {}
        for group, group_requests in grouped_requests:
            representative_request = _representative_request(group_requests)
            representative_result = await self.retrieve(representative_request)
            for original_index, request in group_requests:
                responses_by_query_index[original_index] = _clone_batch_retrieval_result(
                    representative_result,
                    request=request,
                    representative_query=group.representative,
                    planner=self.batch_retrieval_planner,
                    coalesced_count=plan.coalesced_count,
                )
        return [responses_by_query_index[index] for index in range(len(requests))]

    async def retrieve(self, request: RetrievalServiceRequest) -> RetrievalResult:
        started_total = time.perf_counter()
        trace = RetrievalTrace(request.trace_id or f"retrieval-{uuid4()}")
        budget_usage = self.active_budget_enforcer.start_query(
            query_id=trace.trace_id,
            tenant_id=request.tenant_id,
            subject_id=(request.subject.subject_id if request.subject is not None else "retrieval-service"),
            metadata={"collection": request.collection, "top_k": request.top_k},
        )
        tenant_id = request.tenant_id
        top_k = request.top_k or self.config.rag_final_top_k

        if self.policy_service is not None:
            started = time.perf_counter()
            subject = request.subject or SubjectContext(
                subject_id="retrieval-service",
                allowed_tenant_ids=(tenant_id,),
            )
            context = await self.policy_service.resolve_context(
                requested_tenant_id=tenant_id,
                subject=subject,
                collection=request.collection,
            )
            tenant_id = context.tenant_id
            budget_usage.tenant_id = tenant_id
            self.policy_service.assert_provider_allowed(
                context=context,
                provider_name=self.config.rag_embed_provider,
                provider_kind=ProviderKind.EMBEDDING,
            )
            if self.config.rag_rerank_enabled:
                self.policy_service.assert_provider_allowed(
                    context=context,
                    provider_name=self.config.rag_rerank_provider,
                    provider_kind=ProviderKind.RERANKER,
                )
            trace.route_policy = {
                "tenant_id": tenant_id,
                "collection": context.collection_policy.collection,
                "store_namespace": context.store_namespace,
                "policy_checked": True,
            }
            trace.mark("policy", started)
        else:
            trace.route_policy = {
                "tenant_id": tenant_id,
                "collection": request.collection,
                "policy_checked": False,
            }

        started = time.perf_counter()
        plan = await self.query_planner.plan(request.query)
        advanced_planner = getattr(self.query_planner, "plan_advanced", None)
        advanced_plan = (
            advanced_planner(request.query)
            if advanced_planner is not None
            else QueryPlanner(self.config).plan_advanced(request.query)
        )
        budget_decision = self.budget_enforcer.evaluate_plan(advanced_plan)
        _apply_budget_to_query_plan(plan, advanced_plan, budget_decision, self.runtime_budget)
        trace.route_policy["advanced_plan"] = advanced_plan.to_dict()
        trace.route_policy["runtime_budget"] = budget_decision.to_dict()
        trace.mark("planning", started)
        hyde_query, expanded_queries = await self._enhance_query(request.query, plan, trace)
        _record_enhancement_budget(
            self.active_budget_enforcer,
            budget_usage,
            query=request.query,
            hyde_query=hyde_query,
            expanded_queries=expanded_queries,
        )

        lexical: list[SearchResult] = []
        semantic: list[SearchResult] = []
        graph: list[SearchResult] = []
        if self.config.rag_lexical_enabled:
            started = time.perf_counter()
            try:
                lexical = await self._lexical_candidates(
                    plan, request.query, expanded_queries, tenant_id, request.collection
                )
            except Exception as exc:
                _record_channel_warning(trace, "lexical", "search", exc)
            trace.mark("lexical", started)
        if self.config.rag_semantic_enabled:
            started = time.perf_counter()
            query_text = hyde_query or plan.semantic_query_text or request.query
            try:
                semantic = await self._semantic_candidates(
                    query_text, expanded_queries, plan, tenant_id, request.collection
                )
            except Exception as exc:
                _record_channel_warning(trace, "semantic", "search", exc)
            trace.mark("semantic", started)
        if self.config.rag_graph_enabled:
            started = time.perf_counter()
            try:
                graph = await self._graph_candidates(plan, request.query, tenant_id)
            except Exception as exc:
                if plan.requires_graph:
                    raise
                _record_channel_warning(trace, "graph", "search", exc)
            trace.mark("graph", started)

        code_gate = _resolve_code_retrieval_gate(
            self.config,
            eval_gate_status=self.eval_gate_status,
            tenant_overrides=self.tenant_overrides,
        )
        trace.enhancement_status["code_aware_retrieval"] = code_gate
        lexical, semantic, graph = _apply_code_retrieval_gate(
            lexical,
            semantic,
            graph,
            enabled=bool(code_gate["enabled"]),
        )
        lexical, semantic, graph = _apply_active_budget_to_channels(
            self.active_budget_enforcer,
            budget_usage,
            lexical,
            semantic,
            graph,
        )
        trace.channel_counts = {
            "lexical": len(lexical),
            "semantic": len(semantic),
            "graph": len(graph),
        }

        started = time.perf_counter()
        fused = self.fusion.fuse(
            lexical_results=lexical,
            semantic_results=semantic,
            graph_results=graph,
            query_plan=plan,
            top_k=min(
                self.config.rag_rerank_top_k,
                int(getattr(plan, "runtime_rerank_top_k", self.config.rag_rerank_top_k)),
            ),
            apply_safety=False,
            apply_denoise=False,
        )
        trace.mark("fusion", started)

        started = time.perf_counter()
        packed = await _expand_to_parents(self.pool, fused, tenant_id=tenant_id)
        trace.mark("context_packing", started)

        if self.config.rag_rerank_enabled and packed:
            started = time.perf_counter()
            try:
                packed = await _rerank_parents(await self._get_reranker(), request.query, packed)
            except Exception as exc:
                _record_channel_warning(trace, "rerank", "rerank", exc)
            trace.mark("rerank", started)

        if self.config.rag_diversity_enabled and packed:
            started = time.perf_counter()
            try:
                diversity_result = self.diversity_optimizer.optimize(
                    packed,
                    query=request.query,
                    top_k=top_k,
                )
                packed = diversity_result.results
                trace.enhancement_status["diversity_optimization"] = {
                    "enabled": True,
                    "method": diversity_result.metadata.get("method"),
                    "removed_count": diversity_result.removed_count,
                    "diversity_score": diversity_result.diversity_score,
                }
            except Exception as exc:
                _record_channel_warning(trace, "diversity", "optimize", exc)
            trace.mark("diversity", started)

        if packed:
            started = time.perf_counter()
            try:
                compression_metadata = _compress_packed_context(
                    packed,
                    query=request.query,
                    compressor=self.context_compressor,
                    config=self.config,
                )
                trace.enhancement_status["context_compression"] = compression_metadata
            except Exception as exc:
                _record_channel_warning(trace, "context_compression", "compress", exc)
            trace.mark("context_compression", started)

        started = time.perf_counter()
        final, refused, reason, max_score = _apply_post_rerank_safety(
            packed,
            safety_threshold=self.config.rag_safety_threshold,
            denoise_alpha=self.config.rag_denoise_alpha,
            denoise_enabled=self.config.rag_denoise_enabled,
            top_k=top_k,
        )
        trace.mark("abstention_policy", started)
        if budget_usage.budget_exhausted:
            trace.warn(
                channel="runtime_budget",
                stage="budget_enforcement",
                reason=",".join(budget_usage.exhaustion_reasons),
            )

        explain_payload = _citation_explain_payload(final, tenant_id=tenant_id, refused=refused)
        citation_objects = explain_payload.pop("_citation_objects")
        metadata: dict[str, Any] = {
            "trace_id": trace.trace_id,
            "trace": trace.to_dict(),
            "citations": explain_payload["citations"],
            "context_pack": _context_pack_payload(final),
            "abstention": {"refused": refused, "reason": reason, "max_score": max_score},
            "warnings": [dict(warning) for warning in trace.warnings],
        }
        budget_snapshot = self.active_budget_enforcer.finish_query(budget_usage)
        metadata["budget"] = {
            "budget_exhausted": budget_usage.budget_exhausted,
            "exhaustion_reasons": list(budget_usage.exhaustion_reasons),
            "usage": budget_usage.to_dict(),
            "snapshot": budget_snapshot,
        }
        if budget_usage.budget_exhausted:
            metadata["budget_exhausted"] = True
        if request.explain:
            metadata.update(explain_payload)
        if refused:
            metadata.update({"refused": True, "refusal_reason": reason, "max_score": max_score})
        query_trace = self.trace_service.build_retrieval_query_trace(
            trace_id=trace.trace_id,
            tenant_id=tenant_id,
            query=request.query,
            trace_metadata={**trace.to_dict(), "providers": _trace_provider_payload(self.config)},
            citations=citation_objects,
            metadata={
                "evidence_ids": list(explain_payload["evidence"].keys()),
                "citation_ids": [
                    citation["citation_id"] for citation in explain_payload["citations"]
                ],
                "source_span_ids": list(explain_payload["source_spans"].keys()),
                "verification_status": explain_payload["verification_status"],
                "abstention": metadata["abstention"],
                "warnings": metadata["warnings"],
            },
        )
        metadata["query_trace"] = query_trace_to_dict(query_trace)
        await self.trace_service.record_query_trace(query_trace)
        metadata["observability_export"] = await self.observability_exporter.export_retrieval_trace(
            trace_id=trace.trace_id,
            tenant_id=tenant_id,
            query=request.query,
            trace_metadata={**trace.to_dict(), "providers": _trace_provider_payload(self.config)},
            result_count=len(final),
            refused=refused,
            total_duration_ms=(time.perf_counter() - started_total) * 1000,
        )
        return RetrievalResult(
            query=request.query,
            query_plan=plan,
            results=final,
            lexical_results=lexical,
            semantic_results=semantic,
            graph_results=graph,
            total_duration_ms=(time.perf_counter() - started_total) * 1000,
            metadata=metadata,
        )

    async def _enhance_query(
        self, query: str, plan: QueryPlan, trace: RetrievalTrace
    ) -> tuple[str | None, list[str]]:
        hyde_query: str | None = None
        expanded_queries: list[str] = []
        if self.hyde_generator is not None:
            resolution = resolve_capability(
                "hyde",
                config=self.config,
                tenant_overrides=self.tenant_overrides,
                eval_gate_status=self.eval_gate_status,
            )
            trace.enhancement_status["hyde"] = {
                "enabled": resolution.enabled,
                "reason": resolution.reason,
                "gate_status": resolution.gate_status,
            }
            if resolution.enabled:
                started = time.perf_counter()
                result = await _maybe_await(self.hyde_generator.generate(query, intent=plan.intent))
                hyde_query = _hyde_text(result)
                trace.mark("hyde", started)
        if self.query_expander is not None:
            resolution = resolve_capability(
                "query_expansion",
                config=self.config,
                tenant_overrides=self.tenant_overrides,
                eval_gate_status=self.eval_gate_status,
            )
            trace.enhancement_status["query_expansion"] = {
                "enabled": resolution.enabled,
                "reason": resolution.reason,
                "gate_status": resolution.gate_status,
            }
            if resolution.enabled:
                started = time.perf_counter()
                result = await _maybe_await(self.query_expander.expand(query))
                expanded_queries = _expanded_query_texts(result, query)
                trace.mark("query_expansion", started)
        return hyde_query, expanded_queries

    async def _lexical_candidates(
        self,
        plan: QueryPlan,
        query: str,
        expanded_queries: list[str],
        tenant_id: str,
        collection: str | None,
    ) -> list[SearchResult]:
        queries = _unique_queries([" ".join(plan.keywords) or query, *expanded_queries])
        results: list[SearchResult] = []
        for search_query in queries:
            if self.lexical_search_fn is not None:
                raw = await _maybe_await(
                    self.lexical_search_fn(search_query, top_k=plan.lexical_top_k)
                )
                results.extend(_coerce_results(raw, SearchChannel.LEXICAL))
            elif self.pool is not None:
                results.extend(
                    await _lexical_search(
                        self.pool, tenant_id, search_query, plan.lexical_top_k, collection
                    )
                )
        if self.sparse_search_fn is not None:
            raw = await _maybe_await(self.sparse_search_fn(query, top_k=plan.lexical_top_k))
            sparse = _coerce_results(raw, SearchChannel.LEXICAL)
            for result in sparse:
                result.metadata["candidate_channel"] = "sparse"
            results.extend(sparse)
        return _dedupe_results(results)

    async def _semantic_candidates(
        self,
        query: str,
        expanded_queries: list[str],
        plan: QueryPlan,
        tenant_id: str,
        collection: str | None,
    ) -> list[SearchResult]:
        queries = _unique_queries([query, *expanded_queries])
        results: list[SearchResult] = []
        for search_query in queries:
            if self.semantic_search_fn is not None:
                raw = await _maybe_await(
                    self.semantic_search_fn(search_query, top_k=plan.semantic_top_k)
                )
                results.extend(_coerce_results(raw, SearchChannel.SEMANTIC))
            elif self.pool is not None:
                embedding = await _embed_query(await self._get_embedder(), search_query)
                results.extend(
                    await _semantic_search(
                        self.pool, tenant_id, embedding, plan.semantic_top_k, collection
                    )
                )
        if self.memory_search_fn is not None:
            raw = await _maybe_await(self.memory_search_fn(query, top_k=plan.semantic_top_k))
            memory = _coerce_results(raw, SearchChannel.SEMANTIC)
            for result in memory:
                result.metadata["candidate_channel"] = "memory"
            results.extend(memory)
        return _dedupe_results(results)

    async def _graph_candidates(
        self, plan: QueryPlan, query: str, tenant_id: str
    ) -> list[SearchResult]:
        if self.graph_search_fn is not None:
            raw = await _maybe_await(self.graph_search_fn(query, top_k=plan.graph_top_k))
            return _coerce_results(raw, SearchChannel.GRAPH)
        if self.pool is None:
            return []
        keywords = plan.keywords or query.split()[:5]
        if not keywords:
            return []
        graph_limit = max(plan.graph_top_k, self.config.rag_graph_top_k)
        temporal_decay_policy = TemporalDecayPolicy.from_config(self.config)
        return cast(
            list[SearchResult],
            await SQLGraphFallback(
                self.pool,
                temporal_decay_policy=temporal_decay_policy,
            ).find_related_chunks(
                keywords,
                tenant_id,
                limit=graph_limit,
                temporal_decay_reference_timestamp=self._temporal_decay_reference_timestamp(
                    temporal_decay_policy
                ),
            ),
        )

    def _temporal_decay_reference_timestamp(self, temporal_decay_policy: Any) -> datetime | None:
        if not bool(getattr(temporal_decay_policy, "enabled", False)):
            return None
        return datetime.now(UTC)

    async def _get_embedder(self) -> Any:
        if self.embedder is None:
            self.embedder = get_embedder(self.config)
            self._owned_components.append(self.embedder)
        return self.embedder

    async def _get_reranker(self) -> Reranker:
        if self.reranker is None:
            self.reranker = get_reranker(self.config)
            self._owned_components.append(self.reranker)
        return self.reranker


async def _embed_query(embedder: Any, query: str) -> list[float]:
    if hasattr(embedder, "embed_query"):
        return cast(list[float], await _maybe_await(cast(Any, embedder).embed_query(query)))
    return cast(list[float], await _maybe_await(embedder.embed_text(query)))


def _requests_by_coalesced_group(
    requests: Sequence[RetrievalServiceRequest],
    plan: Any,
) -> list[tuple[Any, list[tuple[int, RetrievalServiceRequest]]]]:
    remaining = list(enumerate(requests))
    grouped: list[tuple[Any, list[tuple[int, RetrievalServiceRequest]]]] = []
    for group in plan.groups:
        group_requests: list[tuple[int, RetrievalServiceRequest]] = []
        for query in group.queries:
            for remaining_index, (original_index, request) in enumerate(remaining):
                if request.query.strip() == query:
                    group_requests.append((original_index, request))
                    del remaining[remaining_index]
                    break
        if group_requests:
            grouped.append((group, group_requests))
    return grouped


def _representative_request(
    group_requests: list[tuple[int, RetrievalServiceRequest]],
) -> RetrievalServiceRequest:
    _, first_request = group_requests[0]
    top_k_values = [request.top_k for _, request in group_requests if request.top_k is not None]
    if not top_k_values:
        return first_request
    return replace(first_request, top_k=max(top_k_values))


def _clone_batch_retrieval_result(
    result: RetrievalResult,
    *,
    request: RetrievalServiceRequest,
    representative_query: str,
    planner: BatchRetrievalPlanner,
    coalesced_count: int,
) -> RetrievalResult:
    top_k = request.top_k or len(result.results)
    cloned_metadata = copy.deepcopy(result.metadata)
    cloned_metadata.setdefault("trace", {}).setdefault("enhancement_status", {})[
        "batch_retrieval"
    ] = {
        "enabled": True,
        "representative_query": representative_query,
        "served_query": request.query,
        "coalesced_count": coalesced_count,
    }
    cloned_metadata["batch_retrieval"] = {
        "enabled": True,
        "representative_query": representative_query,
        "served_query": request.query,
        "coalesced_count": coalesced_count,
    }
    return RetrievalResult(
        query=request.query,
        query_plan=copy.deepcopy(result.query_plan),
        results=planner.clone_results_for_query(result.results, request.query)[:top_k],
        lexical_results=planner.clone_results_for_query(result.lexical_results, request.query),
        semantic_results=planner.clone_results_for_query(result.semantic_results, request.query),
        graph_results=planner.clone_results_for_query(result.graph_results, request.query),
        total_duration_ms=result.total_duration_ms,
        lexical_duration_ms=result.lexical_duration_ms,
        semantic_duration_ms=result.semantic_duration_ms,
        graph_duration_ms=result.graph_duration_ms,
        fusion_duration_ms=result.fusion_duration_ms,
        rerank_duration_ms=result.rerank_duration_ms,
        metadata=cloned_metadata,
    )


def _apply_budget_to_query_plan(
    plan: QueryPlan,
    advanced_plan: Any,
    budget_decision: Any,
    budget: RuntimeBudget,
) -> None:
    routes = getattr(advanced_plan, "routes", {}) or {}
    dense = routes.get("dense")
    sparse = routes.get("sparse")
    graph = routes.get("graph")
    effective = getattr(budget_decision, "effective", {}) or {}
    total_cap = int(effective.get("total_candidates", budget.max_total_candidates))
    rerank_cap = int(effective.get("rerank_candidates", budget.max_rerank_candidates))
    per_route_cap = max(1, min(budget.max_candidates_per_route, total_cap))
    plan.semantic_top_k = min(plan.semantic_top_k, _route_candidate_cap(dense, per_route_cap))
    plan.lexical_top_k = min(plan.lexical_top_k, _route_candidate_cap(sparse, per_route_cap))
    plan.graph_top_k = min(plan.graph_top_k, _route_candidate_cap(graph, per_route_cap))
    if not getattr(graph, "enabled", False):
        plan.graph_top_k = 0
        plan.requires_graph = False
    cast(Any, plan).runtime_rerank_top_k = max(1, min(rerank_cap, budget.max_rerank_candidates))


def _record_enhancement_budget(
    enforcer: BudgetEnforcer,
    usage: BudgetUsage,
    *,
    query: str,
    hyde_query: str | None,
    expanded_queries: Sequence[str],
) -> None:
    _ = enforcer.record_embedding(usage, tokens=_token_estimate(query))
    if hyde_query:
        _ = enforcer.record_llm_call(usage, tokens=_token_estimate(hyde_query))
    if expanded_queries:
        _ = enforcer.record_llm_call(
            usage,
            tokens=sum(_token_estimate(item) for item in expanded_queries),
        )


def _apply_active_budget_to_channels(
    enforcer: BudgetEnforcer,
    usage: BudgetUsage,
    lexical: list[SearchResult],
    semantic: list[SearchResult],
    graph: list[SearchResult],
) -> tuple[list[SearchResult], list[SearchResult], list[SearchResult]]:
    return (
        enforcer.limit_candidates(usage, lexical),
        enforcer.limit_candidates(usage, semantic),
        enforcer.limit_candidates(usage, graph),
    )


def _compress_packed_context(
    results: list[SearchResult],
    *,
    query: str,
    compressor: ContextCompressor,
    config: RAGConfig,
) -> dict[str, Any]:
    enabled = bool(getattr(config, "rag_context_compression_enabled", False))
    method = str(getattr(config, "rag_context_compression_method", "extractive")).lower()
    max_tokens = int(getattr(config, "rag_context_compression_max_tokens", 2048))
    original_tokens = sum(compressor._estimate_tokens(result.text) for result in results)
    metadata: dict[str, Any] = {
        "enabled": enabled,
        "method": method,
        "max_tokens": max_tokens,
        "original_tokens": original_tokens,
        "compressed_tokens": original_tokens,
        "compressed_count": 0,
        "fallback_count": 0,
    }
    if not enabled:
        metadata["reason"] = "flag_disabled"
        return metadata
    if original_tokens <= max_tokens:
        metadata["reason"] = "within_budget"
        return metadata

    remaining_budget = max_tokens
    compressed_count = 0
    fallback_count = 0
    compressed_tokens = 0
    for index, result in enumerate(results):
        remaining_items = max(1, len(results) - index)
        item_budget = max(1, remaining_budget // remaining_items)
        original_text = result.text
        compression_result = compressor.compress(original_text, query, max_tokens=item_budget)
        if compression_result.strategy_used.value != method:
            fallback_count += 1
        if compression_result.compressed_context != original_text:
            compressed_count += 1
            result.metadata.setdefault("original_text", original_text)
            result.text = compression_result.compressed_context
        item_tokens = compressor._estimate_tokens(result.text)
        if item_tokens > item_budget:
            enforced = compressor.compress(result.text, query, max_tokens=item_budget)
            result.text = enforced.compressed_context
            item_tokens = enforced.compressed_tokens
        result.metadata["context_compression"] = {
            "method": method,
            "strategy_used": compression_result.strategy_used.value,
            "original_tokens": compression_result.original_tokens,
            "compressed_tokens": item_tokens,
            "max_tokens": item_budget,
            "fallback": compression_result.strategy_used.value != method,
        }
        compressed_tokens += item_tokens
        remaining_budget = max(0, max_tokens - compressed_tokens)

    metadata.update(
        {
            "reason": "compressed",
            "compressed_tokens": compressed_tokens,
            "compressed_count": compressed_count,
            "fallback_count": fallback_count,
            "budget_enforced": compressed_tokens <= max_tokens,
        }
    )
    return metadata


def _token_estimate(text: str) -> int:
    return max(1, len(text.split()))


def _route_candidate_cap(route: Any, fallback: int) -> int:
    if route is None or not getattr(route, "enabled", False):
        return 0
    return max(1, min(int(getattr(route, "candidate_cap", fallback) or fallback), fallback))


async def _lexical_search(
    pool: asyncpg.Pool, tenant_id: str, query: str, limit: int, collection: str | None
) -> list[SearchResult]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM rag_lexical_search($1, $2, $3, $4)", tenant_id, query, limit, collection
        )
    return [_row_to_result(row, SearchChannel.LEXICAL, "rank") for row in rows]


async def _semantic_search(
    pool: asyncpg.Pool, tenant_id: str, embedding: list[float], limit: int, collection: str | None
) -> list[SearchResult]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM rag_semantic_search($1, $2::vector, $3, $4)",
            tenant_id,
            _vector_literal(embedding),
            limit,
            collection,
        )
    return [_row_to_result(row, SearchChannel.SEMANTIC, "similarity") for row in rows]


def _row_to_result(row: asyncpg.Record, channel: SearchChannel, score_field: str) -> SearchResult:
    row_data = dict(row)
    modality_value = row_data.get("modality", "text")
    modality = (
        Modality(modality_value)
        if modality_value in [item.value for item in Modality]
        else Modality.TEXT
    )
    result = SearchResult(
        chunk_id=row_data["child_id"],
        parent_id=row_data["parent_id"],
        document_id=row_data["document_id"],
        text=row_data["text"],
        page=row_data.get("page"),
        modality=modality,
        source_channel=channel,
    )
    if channel == SearchChannel.LEXICAL:
        result.lexical_score = float(row_data.get(score_field, 0.0))
    elif channel == SearchChannel.SEMANTIC:
        result.semantic_score = float(row_data.get(score_field, 0.0))
    else:
        result.graph_score = float(row_data.get(score_field, 0.0))
    _apply_persisted_source_metadata(result, row_data)
    return result


def _apply_persisted_source_metadata(result: SearchResult, row_data: Mapping[str, Any]) -> None:
    metadata = result.metadata
    evidence_id = row_data.get("evidence_id")
    if evidence_id:
        metadata["evidence_id"] = str(evidence_id)
        metadata["generated_fallback"] = False
        metadata["persisted_evidence"] = True
        metadata["evidence_chunk_id"] = str(row_data.get("evidence_chunk_id") or result.chunk_id)
    for key in (
        "page_start",
        "page_end",
        "char_start",
        "char_end",
        "source_uri",
        "content_hash",
        "file_name",
    ):
        if row_data.get(key) is not None:
            metadata[key] = row_data[key]
    title = row_data.get("title") or row_data.get("file_name")
    if title:
        result.title = str(title)
        metadata.setdefault("title", str(title))
    if row_data.get("document_id") is not None:
        metadata["source_document"] = {
            "document_id": str(row_data["document_id"]),
            "title": metadata.get("title"),
            "file_name": metadata.get("file_name"),
            "source_uri": metadata.get("source_uri"),
        }


async def _expand_to_parents(
    pool: asyncpg.Pool | None, results: list[SearchResult], *, tenant_id: str
) -> list[SearchResult]:
    if not results or pool is None:
        return results
    parent_ids = list({result.parent_id for result in results if result.parent_id})
    if not parent_ids:
        return results
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, text, page_start, page_end, section_heading
            FROM rag_parent_chunks
            WHERE id = ANY($1::uuid[]) AND tenant_id = $2
            """,
            parent_ids,
            tenant_id,
        )
    lookup = {row["id"]: dict(row) for row in rows}
    merged: dict[UUID, SearchResult] = {}
    for result in results:
        row = lookup.get(result.parent_id)
        if row is None:
            continue
        existing = merged.get(result.parent_id)
        if existing is None:
            parent = SearchResult(
                chunk_id=result.parent_id,
                parent_id=result.parent_id,
                document_id=result.document_id,
                text=row["text"],
                page=row.get("page_start"),
                modality=result.modality,
                source_channel=result.source_channel,
            )
            parent.metadata.update(result.metadata)
            parent.metadata.update(
                {
                    "child_ids": [str(result.chunk_id)],
                    "child_texts": [result.text],
                    "section_heading": row.get("section_heading"),
                }
            )
            parent.rrf_score = result.rrf_score
            parent.lexical_score = result.lexical_score
            parent.semantic_score = result.semantic_score
            parent.graph_score = result.graph_score
            parent.rerank_score = result.rerank_score
            parent.final_score = result.final_score
            merged[result.parent_id] = parent
        else:
            existing.metadata.setdefault("child_ids", []).append(str(result.chunk_id))
            existing.metadata.setdefault("child_texts", []).append(result.text)
            existing.rrf_score = max(existing.rrf_score, result.rrf_score)
            existing.lexical_score = max(existing.lexical_score, result.lexical_score)
            existing.semantic_score = max(existing.semantic_score, result.semantic_score)
            existing.graph_score = max(existing.graph_score, result.graph_score)
            existing.rerank_score = _max_optional_score(existing.rerank_score, result.rerank_score)
            existing.final_score = max(existing.final_score, result.final_score)
    packed = list(merged.values())
    packed.sort(key=lambda result: result.rrf_score, reverse=True)
    return packed or results


async def _rerank_parents(
    reranker: Reranker, query: str, results: list[SearchResult]
) -> list[SearchResult]:
    scores = await reranker.rerank(query, [result.text for result in results])
    if results and len(scores) == len(results) and all(float(score) == 0.0 for score in scores):
        logger.warning("Reranker returned only zero scores; preserving fused result order")
        return results
    for result, score in zip(results, scores, strict=False):
        result.rerank_score = float(score)
        result.final_score = float(score)
    results.sort(key=lambda result: result.rerank_score or 0.0, reverse=True)
    return results


def _apply_post_rerank_safety(
    results: list[SearchResult],
    safety_threshold: float,
    denoise_alpha: float,
    denoise_enabled: bool,
    top_k: int,
) -> tuple[list[SearchResult], bool, str | None, float]:
    if not results:
        return [], True, "No candidates", 0.0
    max_score = max(_ranking_score(result) for result in results)
    calibrated_scores = [
        score for result in results if (score := _calibrated_relevance_score(result)) is not None
    ]
    if safety_threshold and calibrated_scores and max(calibrated_scores) < safety_threshold:
        return [], True, "Below safety threshold", max_score
    filtered = results
    if denoise_enabled and max_score > 0:
        threshold = denoise_alpha * max_score
        filtered = [result for result in results if _ranking_score(result) >= threshold]
    return filtered[:top_k], False, None, max_score


def _ranking_score(result: SearchResult) -> float:
    if result.rerank_score is not None:
        return float(result.rerank_score)
    if result.final_score is not None:
        return float(result.final_score)
    return float(result.rrf_score or 0.0)


def _max_optional_score(left: float | None, right: float | None) -> float | None:
    if left is None:
        return right
    if right is None:
        return left
    return max(left, right)


def _calibrated_relevance_score(result: SearchResult) -> float | None:
    if result.rerank_score is not None and 0.0 <= result.rerank_score <= 1.0:
        return float(result.rerank_score)
    return None


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{value:.6f}" for value in values) + "]"


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _hyde_text(result: Any) -> str | None:
    if result is None:
        return None
    for attr in ("primary_hypothetical", "hypothetical_document"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value:
            return value
    documents = getattr(result, "hypothetical_documents", None)
    if isinstance(documents, list) and documents:
        return str(documents[0])
    return result if isinstance(result, str) else None


def _expanded_query_texts(result: Any, original_query: str) -> list[str]:
    values: list[Any] = []
    for attr in ("all_queries", "expanded_queries", "sub_queries"):
        attr_value = getattr(result, attr, None)
        if isinstance(attr_value, list):
            values.extend(attr_value)
    if isinstance(result, list):
        values.extend(result)
    return [str(value) for value in values if str(value) and str(value) != original_query]


def _unique_queries(queries: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for query in queries:
        normalized = query.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


def _coerce_results(results: Sequence[Any], channel: SearchChannel) -> list[SearchResult]:
    return [_coerce_result(result, channel) for result in results]


def _coerce_result(result: Any, channel: SearchChannel) -> SearchResult:
    if isinstance(result, SearchResult):
        result.source_channel = channel
        _normalize_code_result_metadata(result)
        return result
    if isinstance(result, Mapping):
        key = str(result.get("chunk_id") or result.get("id") or result.get("doc_id") or id(result))
        text = str(result.get("text") or result.get("content") or "")
        raw_score = result.get("score", 0.0)
        score = float(raw_score) if isinstance(raw_score, int | float | str) else 0.0
        raw_metadata = result.get("metadata")
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        for source_key in (
            "language",
            "source_root_id",
            "repository_id",
            "relative_path",
            "path",
            "module_name",
            "module_path",
            "symbol_name",
            "symbol_kind",
            "symbol_type",
            "qualified_name",
            "symbol_path",
            "line_start",
            "line_end",
            "start_line",
            "end_line",
            "parse_status",
            "parser_status",
            "content_hash",
            "sha256",
            "source_checksum",
            "file_checksum",
            "evidence_ids",
            "provenance_evidence_ids",
            "source_span",
            "chunk_type",
        ):
            if source_key in result and source_key not in metadata:
                metadata[source_key] = result[source_key]
    else:
        key = str(
            getattr(result, "chunk_id", None) or getattr(result, "doc_id", None) or id(result)
        )
        text = str(getattr(result, "text", None) or getattr(result, "content", ""))
        score = float(getattr(result, "score", 0.0) or 0.0)
        raw_metadata = getattr(result, "metadata", None)
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    stable_id = _stable_uuid(key)
    coerced = SearchResult(
        chunk_id=stable_id,
        parent_id=stable_id,
        document_id=stable_id,
        text=text,
        source_channel=channel,
    )
    if channel == SearchChannel.LEXICAL:
        coerced.lexical_score = score
    elif channel == SearchChannel.SEMANTIC:
        coerced.semantic_score = score
    else:
        coerced.graph_score = score
    coerced.metadata["source_object_id"] = key
    coerced.metadata.update(metadata)
    _normalize_code_result_metadata(coerced)
    return coerced


def _stable_uuid(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError:
        return uuid5(NAMESPACE_URL, f"triple-hybrid-rag:{value}")


def _dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    seen: set[str] = set()
    deduped: list[SearchResult] = []
    for result in results:
        key = str(result.chunk_id)
        if key not in seen:
            seen.add(key)
            deduped.append(result)
    return deduped


def _resolve_code_retrieval_gate(
    config: RAGConfig,
    *,
    eval_gate_status: Mapping[str, GateStatus | str] | None,
    tenant_overrides: Mapping[str, bool] | None,
) -> dict[str, Any]:
    resolution = resolve_capability(
        "code_aware_ingestion",
        config=config,
        tenant_overrides=tenant_overrides,
        eval_gate_status=eval_gate_status,
    )
    explicit_mode = str(getattr(config, "rag_code_ingestion_mode", "disabled")).strip().lower()
    mode_enabled = explicit_mode == CODE_INGESTION_EXPLICIT_MODE
    requested = resolution.requested_enabled and mode_enabled
    gate_passing = resolution.gate_status == GateStatus.PASSING.value
    enabled = requested and gate_passing
    reason = "enabled" if enabled else resolution.reason
    if resolution.requested_enabled and not mode_enabled:
        reason = "mode_disabled"
    elif requested and not gate_passing:
        reason = "eval_gate_not_passing"
    return {
        "enabled": enabled,
        "reason": reason,
        "requested_enabled": resolution.requested_enabled,
        "mode": explicit_mode,
        "gate_id": resolution.gate_id,
        "gate_status": resolution.gate_status,
        "capability_status": "evaluated" if gate_passing else "not_evaluated",
    }


def _apply_code_retrieval_gate(
    lexical: list[SearchResult],
    semantic: list[SearchResult],
    graph: list[SearchResult],
    *,
    enabled: bool,
) -> tuple[list[SearchResult], list[SearchResult], list[SearchResult]]:
    if enabled:
        return (
            [_prepare_candidate(result) for result in lexical],
            [_prepare_candidate(result) for result in semantic],
            [_prepare_candidate(result) for result in graph],
        )
    return (
        [_prepare_candidate(result) for result in lexical if not _is_code_result(result)],
        [_prepare_candidate(result) for result in semantic if not _is_code_result(result)],
        [_prepare_candidate(result) for result in graph if not _is_code_result(result)],
    )


def _prepare_candidate(result: SearchResult) -> SearchResult:
    _normalize_code_result_metadata(result)
    return result


def _normalize_code_result_metadata(result: SearchResult) -> None:
    metadata = result.metadata
    if not _looks_like_code_metadata(metadata):
        return

    relative_path = _safe_relative_path(metadata.get("relative_path") or metadata.get("path"))
    if relative_path is None:
        metadata["code_chunk"] = False
        metadata.pop("relative_path", None)
        metadata.pop("source_uri", None)
        return

    source_span = metadata.get("source_span")
    line_start = _optional_int(metadata.get("line_start") or metadata.get("start_line"))
    line_end = _optional_int(metadata.get("line_end") or metadata.get("end_line"))
    if isinstance(source_span, Mapping):
        line_start = line_start or _optional_int(source_span.get("start_line"))
        line_end = line_end or _optional_int(source_span.get("end_line"))

    parse_status = str(
        metadata.get("parser_status") or metadata.get("parse_status") or "unsupported"
    )
    symbol_kind = _optional_metadata_string(
        metadata.get("symbol_kind") or metadata.get("symbol_type")
    )
    symbol_name = _optional_metadata_string(metadata.get("symbol_name"))
    qualified_name = _optional_metadata_string(
        metadata.get("qualified_name") or metadata.get("symbol_path")
    )
    module_name = _optional_metadata_string(
        metadata.get("module") or metadata.get("module_name") or metadata.get("module_path")
    )
    symbol_precise = parse_status == "parsed" and bool(
        symbol_kind and symbol_name and line_start and line_end
    )

    if not symbol_precise:
        symbol_name = None
        symbol_kind = None
        qualified_name = None

    evidence_ids = _string_list(
        metadata.get("evidence_ids") or metadata.get("provenance_evidence_ids")
    )
    source_checksum = _optional_metadata_string(
        metadata.get("source_checksum") or metadata.get("file_checksum") or metadata.get("sha256")
    )
    content_hash = _optional_metadata_string(metadata.get("content_hash")) or source_checksum

    metadata.update(
        {
            "code_chunk": True,
            "language": str(metadata.get("language") or "unknown"),
            "source_root_id": str(
                metadata.get("source_root_id") or metadata.get("repository_id") or ""
            ),
            "relative_path": relative_path,
            "module": module_name,
            "symbol_name": symbol_name,
            "symbol_kind": symbol_kind,
            "qualified_name": qualified_name,
            "line_start": line_start,
            "line_end": line_end,
            "parser_status": parse_status,
            "parse_status": parse_status,
            "content_hash": content_hash,
            "source_checksum": source_checksum,
            "evidence_ids": evidence_ids,
            "provenance_evidence_ids": evidence_ids,
            "symbol_precise": symbol_precise,
            "citation_precision": "symbol" if symbol_precise else "file",
            "degraded": parse_status != "parsed",
        }
    )
    if line_start and line_end:
        metadata["line_range"] = {"start": line_start, "end": line_end}
        metadata["code_citation"] = f"{relative_path}#L{line_start}-L{line_end}"
        metadata["source_uri"] = metadata["code_citation"]
    else:
        metadata["line_range"] = None
        metadata["code_citation"] = relative_path
        metadata["source_uri"] = relative_path
    metadata["title"] = qualified_name or module_name or relative_path


def _looks_like_code_metadata(metadata: Mapping[str, Any]) -> bool:
    if bool(metadata.get("code_chunk")):
        return True
    return any(
        key in metadata
        for key in (
            "source_root_id",
            "repository_id",
            "relative_path",
            "source_span",
            "parser_status",
            "parse_status",
            "symbol_name",
            "symbol_kind",
            "qualified_name",
        )
    ) and metadata.get("language") in {"python", "typescript", "javascript"}


def _is_code_result(result: SearchResult) -> bool:
    _normalize_code_result_metadata(result)
    return bool(result.metadata.get("code_chunk"))


def _safe_relative_path(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/"):
        return None
    parts = [part for part in normalized.split("/") if part]
    if any(part == ".." for part in parts):
        return None
    if any(part in {".env", ".env.local"} for part in parts):
        return None
    return "/".join(parts)


def _optional_metadata_string(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _string_list(value: object) -> list[str]:
    if isinstance(value, str) and value:
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [str(item) for item in value if item]
    return []


def _citation_explain_payload(
    results: list[SearchResult], *, tenant_id: str, refused: bool
) -> dict[str, Any]:
    evidence_links = [
        _evidence_link_from_result(result, index + 1, tenant_id)
        for index, result in enumerate(results)
    ]
    citations = format_citations(evidence_links, tenant_id=tenant_id)
    evidence_map = evidence_map_from_citations(citations)
    source_spans = source_spans_from_citations(citations)
    return {
        "citations": [citation.to_dict() for citation in citations],
        "evidence": {
            evidence_id: evidence.to_dict() for evidence_id, evidence in evidence_map.items()
        },
        "source_spans": {span_id: span.to_dict() for span_id, span in source_spans.items()},
        "verification_status": "abstain" if refused else "citations_ready",
        "_citation_objects": citations,
    }


def _trace_provider_payload(config: RAGConfig) -> dict[str, str]:
    return {
        "planning": "query-planner",
        "lexical": "postgres-fts",
        "semantic": config.rag_embed_provider,
        "graph": "sql-graph",
        "rerank": config.rag_rerank_provider,
    }


def _evidence_link_from_result(result: SearchResult, rank: int, tenant_id: str) -> EvidenceLink:
    _normalize_code_result_metadata(result)
    metadata = dict(result.metadata)
    generated_fallback = not metadata.get("evidence_id")
    evidence_id = str(metadata.get("evidence_id") or f"candidate-{rank}")
    claim_ids = _claim_ids_from_result_metadata(metadata)
    span = _span_offsets_from_result(result, metadata)
    source_text = _source_text_from_result(result, metadata)
    chunk_id = str(metadata.get("evidence_chunk_id") or result.chunk_id)
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=str(metadata.get("tenant_id") or tenant_id),
        owner_type=ArtifactKind.CHUNK,
        owner_id=chunk_id,
        document_id=str(result.document_id),
        chunk_id=chunk_id,
        span_offsets=span,
        weight=float(result.rerank_score or result.final_score or result.rrf_score or 0.0),
        extractor_id=str(metadata.get("extractor_id") or "canonical-retrieval-service"),
        model_id=str(metadata.get("model_id") or "retrieval-candidate"),
        provider=str(metadata.get("provider") or result.source_channel.value),
        provider_version=str(metadata.get("provider_version") or "1"),
        citation_label=f"c{rank}",
        metadata={
            **metadata,
            "title": result.title or metadata.get("title"),
            "source_uri": metadata.get("source_uri"),
            "span_text": source_text,
            "rank": rank,
            "generated_fallback": generated_fallback,
            "claim_ids": claim_ids,
        },
    )


def _claim_ids_from_result_metadata(metadata: Mapping[str, Any]) -> list[str]:
    for key in ("claim_ids", "rag_claim_links"):
        value = metadata.get(key)
        if isinstance(value, str):
            return [value]
        if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
            return [str(item) for item in value if item]
    return []


def _span_offsets_from_result(result: SearchResult, metadata: Mapping[str, Any]) -> SpanOffsets:
    page_start = _optional_int(metadata.get("page_start")) or result.page
    page_end = _optional_int(metadata.get("page_end")) or page_start
    return SpanOffsets(
        page_start=page_start,
        page_end=page_end,
        char_start=_optional_int(metadata.get("char_start") or metadata.get("start_char_offset")),
        char_end=_optional_int(metadata.get("char_end") or metadata.get("end_char_offset")),
    )


def _source_text_from_result(result: SearchResult, metadata: Mapping[str, Any]) -> str:
    for key in ("span_text", "quoted_text", "source_text"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return result.text.strip()


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if not isinstance(value, str):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _context_pack_payload(results: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {
            "rank": index + 1,
            "chunk_id": str(result.chunk_id),
            "text": result.text,
            "source_channels": result.metadata.get(
                "source_channels", [result.source_channel.value]
            ),
            "source_document": result.metadata.get("source_document"),
            "title": result.title or result.metadata.get("title"),
            "page_start": result.metadata.get("page_start") or result.page,
            "page_end": result.metadata.get("page_end") or result.page,
            "source_uri": result.metadata.get("source_uri"),
            "evidence_id": result.metadata.get("evidence_id"),
            "generated_fallback": not bool(result.metadata.get("evidence_id")),
        }
        for index, result in enumerate(results)
    ]


def _record_channel_warning(
    trace: RetrievalTrace, channel: str, stage: str, exc: Exception
) -> None:
    reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    logger.warning(f"{channel} {stage} degraded: {reason}")
    trace.warn(channel=channel, stage=stage, reason=reason)


__all__ = ["CanonicalRetrievalService", "RetrievalServiceRequest", "RetrievalTrace"]
