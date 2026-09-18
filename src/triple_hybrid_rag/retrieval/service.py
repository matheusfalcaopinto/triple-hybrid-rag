"""Canonical async retrieval service shared by RAG, dashboard, and pipelines."""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import asyncpg

from triple_hybrid_rag.capabilities import GateEvidenceValue, GateStatus, resolve_capability
from triple_hybrid_rag.citations import (
    evidence_map_from_citations,
    format_citations,
    source_spans_from_citations,
)
from triple_hybrid_rag.code_ingestion_contract import CODE_INGESTION_EXPLICIT_MODE
from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    Citation,
    EvidenceLink,
    ProviderKind,
    SpanOffsets,
)
from triple_hybrid_rag.core import QueryPlanner, Reranker, RRFFusion, get_embedder
from triple_hybrid_rag.core.reranker import get_reranker
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding, build_eval_gate_binding
from triple_hybrid_rag.graph.temporal_decay import TemporalDecayPolicy
from triple_hybrid_rag.policy import (
    BudgetEnforcer,
    BudgetUsage,
    RuntimeBudget,
    RuntimeBudgetEnforcer,
    SubjectContext,
    TenantPolicyService,
)
from triple_hybrid_rag.retrieval.batch import (
    BatchRetrievalConfig,
    BatchRetrievalGroup,
    BatchRetrievalPlanner,
)
from triple_hybrid_rag.retrieval.context_compression import CompressionConfig, ContextCompressor
from triple_hybrid_rag.retrieval.diversity import DiversityConfig, DiversityOptimizer
from triple_hybrid_rag.retrieval.observability import RetrievalObservabilityExporter
from triple_hybrid_rag.tenant import TenantScopedPool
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
    channel_status: dict[str, str] = field(default_factory=dict)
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
            "channel_status": dict(self.channel_status),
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


class EmbeddingIndexIncompatibleError(RuntimeError):
    """Raised when strict artifact-vector retrieval cannot prove compatible embeddings."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = "embedding_index_incompatible"
        self.details = dict(details or {})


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
        graph_store: Any | None = None,
        sparse_search_fn: SearchFn | None = None,
        memory_search_fn: SearchFn | None = None,
        eval_gate_status: Mapping[str, GateEvidenceValue] | None = None,
        tenant_overrides: Mapping[str, bool] | None = None,
        trace_service: Any | None = None,
        runtime_budget: RuntimeBudget | None = None,
        diversity_optimizer: DiversityOptimizer | None = None,
        context_compressor: ContextCompressor | None = None,
        observability_exporter: RetrievalObservabilityExporter | None = None,
        cache: Any | None = None,
        corpus_revision_reader: Callable[[Any | None, str], Awaitable[int | None] | int | None]
        | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.pool = pool
        self.policy_service = policy_service
        self.embedder = embedder
        self.query_planner = query_planner or QueryPlanner(self.config)
        self.fusion = fusion or RRFFusion(self.config)
        self.reranker = reranker
        self._owned_components: list[Any] = []
        self.hyde_generator = hyde_generator or _build_hyde_generator_if_enabled(self.config)
        self.query_expander = query_expander or _build_query_expander_if_enabled(self.config)
        for component in (self.hyde_generator, self.query_expander):
            if component is not None and component not in (hyde_generator, query_expander):
                self._owned_components.append(component)
        self.semantic_search_fn = semantic_search_fn
        self.lexical_search_fn = lexical_search_fn
        self.graph_search_fn = graph_search_fn
        self.graph_store = graph_store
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
        self.cache = cache
        self.corpus_revision_reader = corpus_revision_reader
        self.observability_exporter = (
            observability_exporter or RetrievalObservabilityExporter.from_rag_config(self.config)
        )
        self.batch_retrieval_planner = BatchRetrievalPlanner(
            BatchRetrievalConfig.from_rag_config(self.config)
        )
        self.budget_enforcer = RuntimeBudgetEnforcer(self.runtime_budget)
        self.active_budget_enforcer = BudgetEnforcer(self.runtime_budget)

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

        grouped_requests = _requests_by_coalesced_group(
            requests,
            plan,
            provider_namespace=_batch_provider_namespace(self.config),
        )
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
                    coalesced_count=max(0, len(group_requests) - 1),
                )
        return [responses_by_query_index[index] for index in range(len(requests))]

    async def retrieve(self, request: RetrievalServiceRequest) -> RetrievalResult:
        started_total = time.perf_counter()
        trace = RetrievalTrace(request.trace_id or f"retrieval-{uuid4()}")
        budget_usage = self.active_budget_enforcer.start_query(
            query_id=trace.trace_id,
            tenant_id=request.tenant_id,
            subject_id=(
                request.subject.subject_id if request.subject is not None else "retrieval-service"
            ),
            metadata={"collection": request.collection, "top_k": request.top_k},
        )
        tenant_id = request.tenant_id
        top_k = request.top_k or self.config.rag_final_top_k
        subject = request.subject or SubjectContext(
            subject_id="retrieval-service",
            allowed_tenant_ids=(tenant_id,),
        )
        policy_scope: Mapping[str, Any] = {}

        if self.policy_service is not None:
            started = time.perf_counter()
            context = await self.policy_service.resolve_context(
                requested_tenant_id=tenant_id,
                subject=subject,
                collection=request.collection,
            )
            tenant_id = context.tenant_id
            policy_scope = context.tenant_config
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

        corpus_revision = await self._read_corpus_revision(tenant_id)
        trace.route_policy["corpus_revision"] = corpus_revision
        cache_namespace = None
        cache_enabled = self.config.rag_query_cache_enabled
        if self.cache is not None and cache_enabled and corpus_revision is not None:
            cache_namespace = _retrieval_cache_namespace(
                self.config,
                request=request,
                tenant_id=tenant_id,
                top_k=top_k,
                subject=subject,
                corpus_revision=corpus_revision,
                policy_scope=policy_scope,
                eval_gate_status=self.eval_gate_status,
                tenant_overrides=self.tenant_overrides,
            )
            started = time.perf_counter()
            cached = _cache_get(self.cache, request.query, namespace=cache_namespace)
            trace.mark("cache_lookup", started)
            if cached is not None:
                return await _cache_hit_result(
                    cached,
                    trace=trace,
                    budget_usage=budget_usage,
                    budget_enforcer=self.active_budget_enforcer,
                    trace_service=self.trace_service,
                    observability_exporter=self.observability_exporter,
                    config=self.config,
                    request=request,
                    tenant_id=tenant_id,
                    cache_namespace=cache_namespace,
                    started_total=started_total,
                )
        elif self.cache is not None:
            trace.route_policy["cache_bypassed"] = (
                "corpus_revision_unavailable" if cache_enabled else "disabled"
            )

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
        advanced_payload = (
            advanced_plan.to_dict() if hasattr(advanced_plan, "to_dict") else asdict(advanced_plan)
        )
        trace.route_policy["advanced_plan"] = advanced_payload
        trace.route_policy["runtime_budget"] = budget_decision.to_dict()
        trace.mark("planning", started)
        eval_gate_binding = _retrieval_eval_gate_binding(
            self.config,
            tenant_id=tenant_id,
            corpus_revision=corpus_revision,
        )
        trace.route_policy["eval_gate_context"] = (
            "bound" if eval_gate_binding is not None else "missing_corpus_revision"
        )
        hyde_query, expanded_queries = await self._enhance_query(
            request.query,
            plan,
            trace,
            eval_gate_binding=eval_gate_binding,
        )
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
        lexical_enabled = (
            self.config.rag_lexical_enabled
            or getattr(self.config, "rag_bm25_enabled", False)
            or _configured_lexical_backend(self.config) == "bm25"
            or getattr(self.config, "rag_splade_enabled", False)
        )
        semantic_enabled = bool(self.config.rag_semantic_enabled)
        graph_enabled = bool(self.config.rag_graph_enabled)
        rerank_enabled = bool(self.config.rag_rerank_enabled)
        if lexical_enabled:
            started = time.perf_counter()
            try:
                lexical = await self._lexical_candidates(
                    plan,
                    request.query,
                    expanded_queries,
                    tenant_id,
                    request.collection,
                    eval_gate_binding=eval_gate_binding,
                )
            except Exception as exc:
                _record_channel_warning(trace, "lexical", "search", exc)
            trace.mark("lexical", started)
        if semantic_enabled:
            started = time.perf_counter()
            query_text = hyde_query or plan.semantic_query_text or request.query
            try:
                semantic = await self._semantic_candidates(
                    query_text, expanded_queries, plan, tenant_id, request.collection
                )
            except EmbeddingIndexIncompatibleError:
                raise
            except Exception as exc:
                if _artifact_embedding_index_enabled(self.config):
                    raise
                _record_channel_warning(trace, "semantic", "search", exc)
            trace.mark("semantic", started)
        if graph_enabled:
            started = time.perf_counter()
            try:
                graph = await self._graph_candidates(
                    plan, request.query, tenant_id, request.collection
                )
            except Exception as exc:
                if plan.requires_graph:
                    raise
                _record_channel_warning(trace, "graph", "search", exc)
            trace.mark("graph", started)

        code_gate = _resolve_code_retrieval_gate(
            self.config,
            eval_gate_status=self.eval_gate_status,
            tenant_overrides=self.tenant_overrides,
            eval_gate_binding=eval_gate_binding,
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
        packed = await _expand_to_parents(
            _tenant_scoped_pool(self.pool, tenant_id),
            fused,
            tenant_id=tenant_id,
        )
        trace.mark("context_packing", started)

        if rerank_enabled and packed:
            started = time.perf_counter()
            try:
                packed = await _rerank_parents(await self._get_reranker(), request.query, packed)
            except Exception as exc:
                _record_channel_warning(trace, "rerank", "rerank", exc)
                trace.mark("rerank", started)
                raise
            trace.mark("rerank", started)

        trace.channel_status = _channel_status_payload(
            trace,
            counts=trace.channel_counts,
            enabled={
                "lexical": lexical_enabled,
                "semantic": semantic_enabled,
                "graph": graph_enabled,
                "rerank": rerank_enabled,
            },
            rerank_candidate_count=len(packed),
        )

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
            "channel_status": dict(trace.channel_status),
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
        result = RetrievalResult(
            query=request.query,
            query_plan=plan,
            results=final,
            lexical_results=lexical,
            semantic_results=semantic,
            graph_results=graph,
            total_duration_ms=(time.perf_counter() - started_total) * 1000,
            metadata=metadata,
        )
        if self.cache is not None and cache_namespace is not None and final and not trace.warnings:
            _cache_set(
                self.cache,
                request.query,
                copy.deepcopy(result),
                namespace=cache_namespace,
                ttl_seconds=int(getattr(self.config, "rag_query_cache_ttl_seconds", 3600)),
                metadata={
                    "tenant_id": tenant_id,
                    "collection": request.collection,
                    "top_k": top_k,
                    "embed_provider": self.config.rag_embed_provider,
                    "embed_model": self.config.rag_embed_model,
                    "rerank_provider": self.config.rag_rerank_provider,
                    "rerank_model": self.config.rag_rerank_model,
                    "subject_scope": _subject_cache_scope(subject),
                    "corpus_revision": corpus_revision,
                },
            )
        return result

    async def _read_corpus_revision(self, tenant_id: str) -> int | None:
        if self.corpus_revision_reader is not None:
            value = await _maybe_await(self.corpus_revision_reader(self.pool, tenant_id))
            return int(value) if value is not None else None
        if self.pool is None:
            return None
        pool = _tenant_scoped_pool(self.pool, tenant_id)
        if pool is None:
            return None
        try:
            async with pool.acquire() as conn:
                value = await conn.fetchval(
                    "SELECT revision FROM rag_corpus_revisions WHERE tenant_id = $1",
                    tenant_id,
                )
            return int(value) if value is not None else None
        except Exception as exc:
            logger.warning("Bypassing retrieval cache; corpus revision unavailable: %s", exc)
            return None

    async def _enhance_query(
        self,
        query: str,
        plan: QueryPlan,
        trace: RetrievalTrace,
        *,
        eval_gate_binding: EvalGateBinding | None,
    ) -> tuple[str | None, list[str]]:
        hyde_query: str | None = None
        expanded_queries: list[str] = []
        if self.hyde_generator is not None:
            resolution = resolve_capability(
                "hyde",
                config=self.config,
                tenant_overrides=self.tenant_overrides,
                eval_gate_status=self.eval_gate_status,
                eval_gate_binding=eval_gate_binding,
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
                eval_gate_binding=eval_gate_binding,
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
        *,
        eval_gate_binding: EvalGateBinding | None = None,
    ) -> list[SearchResult]:
        queries = _unique_queries([" ".join(plan.keywords) or query, *expanded_queries])
        results: list[SearchResult] = []
        if self.config.rag_lexical_enabled:
            for search_query in queries:
                if self.lexical_search_fn is not None:
                    results.extend(
                        await self._injected_candidates(
                            self.lexical_search_fn,
                            search_query,
                            top_k=plan.lexical_top_k,
                            channel=SearchChannel.LEXICAL,
                            tenant_id=tenant_id,
                            collection=collection,
                        )
                    )
                elif self.pool is not None:
                    results.extend(
                        await _lexical_search(
                            _tenant_scoped_pool(self.pool, tenant_id),
                            tenant_id,
                            search_query,
                            plan.lexical_top_k,
                            collection,
                        )
                    )
        if self.pool is not None:
            bm25 = await _bm25_auto_candidates(
                self.config,
                _tenant_scoped_pool(self.pool, tenant_id),
                query,
                tenant_id=tenant_id,
                collection=collection,
                top_k=plan.lexical_top_k,
                eval_gate_status=self.eval_gate_status,
                tenant_overrides=self.tenant_overrides,
                eval_gate_binding=eval_gate_binding,
            )
            results.extend(bm25)
        if self.sparse_search_fn is not None:
            sparse = await self._injected_candidates(
                self.sparse_search_fn,
                query,
                top_k=plan.lexical_top_k,
                channel=SearchChannel.LEXICAL,
                tenant_id=tenant_id,
                collection=collection,
            )
            for result in sparse:
                result.metadata["candidate_channel"] = "sparse"
            results.extend(sparse)
        elif self.pool is not None:
            sparse = await _splade_auto_candidates(
                self.config,
                _tenant_scoped_pool(self.pool, tenant_id),
                query,
                tenant_id=tenant_id,
                collection=collection,
                top_k=plan.lexical_top_k,
                eval_gate_status=self.eval_gate_status,
                tenant_overrides=self.tenant_overrides,
                eval_gate_binding=eval_gate_binding,
            )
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
                results.extend(
                    await self._injected_candidates(
                        self.semantic_search_fn,
                        search_query,
                        top_k=plan.semantic_top_k,
                        channel=SearchChannel.SEMANTIC,
                        tenant_id=tenant_id,
                        collection=collection,
                    )
                )
            elif self.pool is not None:
                embedding = await _embed_query(await self._get_embedder(), search_query)
                scoped_pool = _tenant_scoped_pool(self.pool, tenant_id)
                if _artifact_embedding_index_enabled(self.config):
                    for modality in _artifact_query_modalities(self.config):
                        results.extend(
                            await _semantic_artifact_search(
                                scoped_pool,
                                self.config,
                                tenant_id,
                                embedding,
                                plan.semantic_top_k,
                                collection,
                                modality=modality,
                            )
                        )
                else:
                    if len(embedding) != 1024:
                        raise EmbeddingIndexIncompatibleError(
                            "Legacy vector index requires 1024 dimensions; apply V017 and select artifacts mode for this model"
                        )
                    results.extend(
                        await _semantic_search(
                            scoped_pool,
                            tenant_id,
                            embedding,
                            plan.semantic_top_k,
                            collection,
                        )
                    )
        if self.memory_search_fn is not None:
            memory = await self._injected_candidates(
                self.memory_search_fn,
                query,
                top_k=plan.semantic_top_k,
                channel=SearchChannel.SEMANTIC,
                tenant_id=tenant_id,
                collection=collection,
            )
            for result in memory:
                result.metadata["candidate_channel"] = "memory"
            results.extend(memory)
        return _dedupe_results(results)

    async def _graph_candidates(
        self, plan: QueryPlan, query: str, tenant_id: str, collection: str | None = None
    ) -> list[SearchResult]:
        if self.graph_search_fn is not None:
            return await self._injected_candidates(
                self.graph_search_fn,
                query,
                top_k=plan.graph_top_k,
                channel=SearchChannel.GRAPH,
                tenant_id=tenant_id,
                collection=collection,
            )
        else:
            keywords = plan.keywords or query.split()[:5]
            if not keywords:
                return []
            graph_limit = max(plan.graph_top_k, self.config.rag_graph_top_k)
            temporal_decay_policy = TemporalDecayPolicy.from_config(self.config)
            graph_store = self.graph_store or self._create_graph_store(
                tenant_id=tenant_id, temporal_decay_policy=temporal_decay_policy
            )
            raw_results = await graph_store.search_graph(
                query,
                tenant_id=tenant_id,
                top_k=graph_limit,
                filters={
                    "tenant_id": tenant_id,
                    "namespace": f"tenant:{tenant_id}",
                    "keywords": keywords,
                    "collection": collection,
                    "max_depth": self.config.rag_runtime_max_graph_depth,
                    "timeout_seconds": self.config.rag_runtime_provider_timeout_ms / 1000,
                    "temporal_decay_reference_timestamp": self._temporal_decay_reference_timestamp(
                        temporal_decay_policy
                    ),
                },
            )
        return await self._scope_persisted_candidates(
            _coerce_results(raw_results, SearchChannel.GRAPH),
            tenant_id=tenant_id,
            collection=collection,
        )

    async def _injected_candidates(
        self,
        search_fn: SearchFn,
        query: str,
        *,
        top_k: int,
        channel: SearchChannel,
        tenant_id: str,
        collection: str | None,
    ) -> list[SearchResult]:
        options: dict[str, Any] = {"top_k": top_k}
        parameters = inspect.signature(search_fn).parameters
        accepts_options = any(
            value.kind == inspect.Parameter.VAR_KEYWORD for value in parameters.values()
        )
        for name, value in (("tenant_id", tenant_id), ("collection", collection)):
            parameter = parameters.get(name)
            if accepts_options or (
                parameter is not None and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
            ):
                options[name] = value
        raw = await _maybe_await(search_fn(query, **options))
        return await self._scope_persisted_candidates(
            _coerce_results(raw, channel),
            tenant_id=tenant_id,
            collection=collection,
        )

    async def _scope_persisted_candidates(
        self,
        results: list[SearchResult],
        *,
        tenant_id: str,
        collection: str | None,
    ) -> list[SearchResult]:
        results = [
            result for result in results if result.metadata.get("tenant_id") in (None, tenant_id)
        ]
        pool = _tenant_scoped_pool(self.pool, tenant_id) if self.pool is not None else None
        if pool is not None and results:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT d.id AS document_id FROM rag_documents d
                    WHERE d.tenant_id = $1 AND d.id = ANY($3::uuid[])
                      AND COALESCE(d.metadata #>> '{obsidian,stale}', 'false') != 'true'
                      AND ($2::text IS NULL OR EXISTS (
                          SELECT 1 FROM rag_document_collections dc
                          WHERE dc.tenant_id = d.tenant_id AND dc.document_id = d.id
                            AND dc.collection = $2
                      ))
                    """,
                    tenant_id,
                    collection,
                    list({result.document_id for result in results}),
                )
                allowed_documents = {str(row["document_id"]) for row in rows}
                results = [
                    result for result in results if str(result.document_id) in allowed_documents
                ]
                await _hydrate_results_from_occurrence_view(
                    conn, results, tenant_id=tenant_id, collection=collection
                )
        return results

    def _create_graph_store(self, *, tenant_id: str, temporal_decay_policy: Any) -> Any:
        from triple_hybrid_rag.providers import create_graph_store

        if self.pool is None and self.graph_store is None:
            raise RuntimeError("configured graph retrieval requires a pool or injected graph_store")
        pool = _tenant_scoped_pool(self.pool, tenant_id) if self.pool is not None else None
        provider_name = _configured_graph_store_provider(self.config)
        return create_graph_store(
            provider_name=provider_name,
            config=self.config,
            tenant_id=tenant_id,
            metadata={
                "pool": pool,
                "temporal_decay_policy": temporal_decay_policy,
            },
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


def _configured_graph_store_provider(config: RAGConfig) -> str:
    configured = str(getattr(config, "rag_graph_store_provider", "") or "").strip().lower()
    if configured and configured != "postgres":
        return configured
    legacy_backend = str(getattr(config, "rag_graph_backend", "") or "").strip().lower()
    if legacy_backend in {"puppygraph", "neo4j"}:
        return legacy_backend
    return configured or "postgres"


def _configured_lexical_backend(config: RAGConfig) -> str:
    return (
        str(
            getattr(config, "rag_lexical_backend", "")
            or getattr(config, "rag_lexical_store_provider", "")
        )
        .strip()
        .lower()
    )


async def _bm25_auto_candidates(
    config: RAGConfig,
    pool: asyncpg.Pool,
    query: str,
    *,
    tenant_id: str,
    collection: str | None,
    top_k: int,
    eval_gate_status: Mapping[str, GateEvidenceValue] | None,
    tenant_overrides: Mapping[str, bool] | None,
    eval_gate_binding: EvalGateBinding | None,
) -> list[SearchResult]:
    backend = _configured_lexical_backend(config)
    if top_k <= 0 or not (bool(getattr(config, "rag_bm25_enabled", False)) or backend == "bm25"):
        return []
    resolution = resolve_capability(
        "bm25",
        config=config,
        tenant_overrides=tenant_overrides,
        eval_gate_status=eval_gate_status,
        eval_gate_binding=eval_gate_binding,
    )
    if not resolution.enabled:
        logger.info(
            "BM25 canonical retrieval disabled: %s (%s=%s)",
            resolution.reason,
            resolution.gate_id,
            resolution.gate_status,
        )
        return []
    corpus = await _load_retrieval_occurrence_corpus(
        pool, tenant_id=tenant_id, collection=collection
    )
    if not corpus:
        return []
    from triple_hybrid_rag.retrieval.stores import BM25LexicalStore

    store = BM25LexicalStore(
        documents=corpus,
        config=config,
        eval_gate_status=eval_gate_status,
        eval_gate_binding=eval_gate_binding,
    )
    ranked = await store.search_text(
        query,
        tenant_id=tenant_id,
        top_k=top_k,
        filters={"collection": collection, "namespace": f"tenant:{tenant_id}"},
    )
    return [
        _clone_sparse_result(source, result, provider="rank-bm25", channel_name="bm25")
        for source, result in _match_ranked_to_corpus(corpus, ranked)
    ]


async def _splade_auto_candidates(
    config: RAGConfig,
    pool: asyncpg.Pool,
    query: str,
    *,
    tenant_id: str,
    collection: str | None,
    top_k: int,
    eval_gate_status: Mapping[str, GateEvidenceValue] | None,
    tenant_overrides: Mapping[str, bool] | None,
    eval_gate_binding: EvalGateBinding | None,
) -> list[SearchResult]:
    if top_k <= 0 or not bool(getattr(config, "rag_splade_enabled", False)):
        return []
    resolution = resolve_capability(
        "splade",
        config=config,
        tenant_overrides=tenant_overrides,
        eval_gate_status=eval_gate_status,
        eval_gate_binding=eval_gate_binding,
    )
    if not resolution.enabled:
        logger.info(
            "SPLADE canonical retrieval disabled: %s (%s=%s)",
            resolution.reason,
            resolution.gate_id,
            resolution.gate_status,
        )
        return []
    corpus = await _load_retrieval_occurrence_corpus(
        pool, tenant_id=tenant_id, collection=collection
    )
    if not corpus:
        return []
    from triple_hybrid_rag.retrieval.splade import (
        SpladeBackendUnavailableError,
        SpladeConfig,
        SpladeSearchResult,
        create_splade_retriever,
    )

    splade_config = SpladeConfig.from_rag_config(config)
    try:
        retriever = create_splade_retriever(config=splade_config)
        source_by_id: dict[str, SearchResult] = {}
        documents: list[tuple[str, str]] = []
        for result in corpus:
            identity = _sparse_document_identity(result)
            source_by_id[identity] = result
            documents.append((identity, result.text))
        retriever.index_documents(documents)
        readiness = dict(getattr(retriever, "readiness", {}) or {})
        if readiness.get("using_fallback"):
            logger.warning("SPLADE canonical retrieval using deterministic sparse fallback")
        ranked: list[SpladeSearchResult] = retriever.search(query, top_k=top_k)
    except SpladeBackendUnavailableError:
        if not splade_config.allow_fallback:
            raise
        logger.warning(
            "SPLADE canonical retrieval unavailable; using empty sparse candidate fallback"
        )
        return []
    results: list[SearchResult] = []
    for ranked_result in ranked:
        source = source_by_id.get(str(ranked_result.doc_id))
        if source is None:
            continue
        cloned = copy.deepcopy(source)
        score = float(getattr(ranked_result, "score", 0.0) or 0.0)
        cloned.lexical_score = score
        cloned.rrf_score = score
        cloned.final_score = score
        cloned.source_channel = SearchChannel.LEXICAL
        cloned.metadata.update(
            {
                "candidate_channel": "sparse",
                "provider": "splade",
                "sparse_score": float(getattr(ranked_result, "sparse_score", score) or score),
                "tenant_id": tenant_id,
                "splade_backend": readiness.get("backend"),
                "splade_model_available": readiness.get("model_available"),
                "splade_using_fallback": readiness.get("using_fallback"),
            }
        )
        matched_terms = list(getattr(ranked_result, "matched_terms", []) or [])
        if matched_terms:
            cloned.metadata["matched_terms"] = matched_terms
        if collection is not None:
            cloned.collection = collection
            cloned.metadata.setdefault("collection", collection)
        results.append(cloned)
    return results


_RETRIEVAL_OCCURRENCE_BASE_SELECT = """
    SELECT
        child_id,
        parent_id,
        document_id,
        text,
        page,
        modality,
        0::double precision AS rank,
        occurrence_id
    FROM rag_retrieval_occurrences
    WHERE tenant_id = $1
      AND ($2::text IS NULL OR EXISTS (
            SELECT 1
            FROM rag_document_collections dc
            WHERE dc.tenant_id = $1
              AND dc.document_id = rag_retrieval_occurrences.document_id
              AND dc.collection = $2
      ))
    ORDER BY document_id, child_id, occurrence_id NULLS FIRST
"""

_RETRIEVAL_OCCURRENCE_ENRICHED_SELECT = """
    SELECT
        child_id,
        parent_id,
        document_id,
        text,
        page,
        modality,
        0::double precision AS rank,
        occurrence_id,
        source_uri,
        content_hash,
        file_name,
        title,
        page_start,
        page_end,
        char_start,
        char_end,
        source_uris
    FROM rag_retrieval_occurrences
    WHERE tenant_id = $1
      AND ($2::text IS NULL OR EXISTS (
            SELECT 1
            FROM rag_document_collections dc
            WHERE dc.tenant_id = $1
              AND dc.document_id = rag_retrieval_occurrences.document_id
              AND dc.collection = $2
      ))
    ORDER BY document_id, child_id, occurrence_id NULLS FIRST
"""

_RETRIEVAL_OCCURRENCE_HYDRATE_SELECT = """
    SELECT
        child_id,
        parent_id,
        document_id,
        text,
        page,
        modality,
        0::double precision AS rank,
        occurrence_id,
        source_uri,
        content_hash,
        file_name,
        title,
        page_start,
        page_end,
        char_start,
        char_end,
        source_uris
    FROM rag_retrieval_occurrences
    WHERE tenant_id = $1
      AND child_id = $2::uuid
      AND document_id = $3::uuid
      AND parent_id IS NOT DISTINCT FROM $6::uuid
      AND ($4::uuid IS NULL OR occurrence_id IS NOT DISTINCT FROM $4::uuid)
      AND ($5::text IS NULL OR EXISTS (
            SELECT 1
            FROM rag_document_collections dc
            WHERE dc.tenant_id = $1
              AND dc.document_id = rag_retrieval_occurrences.document_id
              AND dc.collection = $5
      ))
    ORDER BY document_id, child_id, occurrence_id NULLS FIRST
    LIMIT 2
"""

_RETRIEVAL_OCCURRENCE_PHYSICAL_HYDRATE_SELECT = """
    SELECT
        o.chunk_id AS child_id,
        o.parent_id,
        o.document_id,
        c.text AS text,
        COALESCE(o.page, c.page) AS page,
        c.modality,
        0::double precision AS rank,
        o.id AS occurrence_id,
        ds.source_uri,
        d.hash_sha256 AS content_hash,
        d.file_name,
        d.title,
        o.page AS page_start,
        o.page AS page_end,
        o.start_char_offset AS char_start,
        o.end_char_offset AS char_end,
        source_rollup.source_uris
    FROM rag_chunk_occurrences o
    JOIN rag_child_chunks c
      ON c.tenant_id = o.tenant_id
     AND c.id = o.chunk_id
    JOIN rag_documents d
      ON d.tenant_id = o.tenant_id
     AND d.id = o.document_id
    LEFT JOIN LATERAL (
        SELECT ds_inner.canonical_source AS source_uri
        FROM rag_document_sources ds_inner
        WHERE ds_inner.tenant_id = o.tenant_id
          AND ds_inner.document_id = o.document_id
          AND (o.metadata->>'source_id' IS NULL OR ds_inner.source_id = o.metadata->>'source_id')
        ORDER BY ds_inner.created_at ASC, ds_inner.source_id ASC
        LIMIT 1
    ) ds ON TRUE
    LEFT JOIN LATERAL (
        SELECT array_agg(ds_all.canonical_source ORDER BY ds_all.created_at ASC, ds_all.source_id ASC) AS source_uris
        FROM rag_document_sources ds_all
        WHERE ds_all.tenant_id = o.tenant_id
          AND ds_all.document_id = o.document_id
    ) source_rollup ON TRUE
    WHERE o.tenant_id = $1
      AND o.chunk_id = $2::uuid
      AND o.document_id = $3::uuid
      AND ($4::uuid IS NULL OR o.id IS NOT DISTINCT FROM $4::uuid)
      AND ($5::text IS NULL OR EXISTS (
            SELECT 1
            FROM rag_document_collections dc
            WHERE dc.tenant_id = o.tenant_id
              AND dc.document_id = o.document_id
              AND dc.collection = $5
      ))
      AND ($6::uuid IS NULL OR o.parent_id IS NOT DISTINCT FROM $6::uuid)
      AND COALESCE(d.metadata #>> '{obsidian,stale}', 'false') != 'true'
    ORDER BY o.document_id, o.chunk_id, o.id NULLS FIRST
    LIMIT 2
"""


async def _fetch_with_missing_reader_fallback(
    conn: Any,
    primary_sql: str,
    primary_args: Sequence[Any],
    fallback_sql: str,
    fallback_args: Sequence[Any],
) -> Sequence[Mapping[str, Any]]:
    transaction = getattr(conn, "transaction", None)
    if transaction is None:
        try:
            return cast(Sequence[Mapping[str, Any]], await conn.fetch(primary_sql, *primary_args))
        except Exception as exc:
            if not _is_missing_occurrence_reader(exc):
                raise
            return cast(Sequence[Mapping[str, Any]], await conn.fetch(fallback_sql, *fallback_args))
    try:
        async with transaction():
            return cast(Sequence[Mapping[str, Any]], await conn.fetch(primary_sql, *primary_args))
    except Exception as exc:
        if not _is_missing_occurrence_reader(exc):
            raise
        return cast(Sequence[Mapping[str, Any]], await conn.fetch(fallback_sql, *fallback_args))


def _search_result_parent_lookup_id(result: SearchResult) -> UUID | None:
    if result.occurrence_id is not None and not getattr(result, "_parent_id_explicit", True):
        generated_parent_id = getattr(result, "_parent_id_generated_default", None)
        if generated_parent_id is not None and result.parent_id == generated_parent_id:
            return None
    return result.parent_id


async def _fetch_optional_enriched_occurrence_row(
    conn: Any,
    *,
    tenant_id: str,
    result: SearchResult,
    collection: str | None,
) -> Mapping[str, Any] | None:
    transaction = getattr(conn, "transaction", None)
    if transaction is None:
        return None
    parent_lookup_id = _search_result_parent_lookup_id(result)
    args = (
        tenant_id,
        result.chunk_id,
        result.document_id,
        result.occurrence_id,
        collection,
        parent_lookup_id,
    )
    try:
        async with transaction():
            rows = await conn.fetch(_RETRIEVAL_OCCURRENCE_HYDRATE_SELECT, *args)
            # A legacy content ID cannot select between repeated positions.
            return cast(Mapping[str, Any], rows[0]) if len(rows) == 1 else None
    except Exception as exc:
        if not _is_missing_occurrence_reader(exc):
            raise
        try:
            async with transaction():
                fallback_rows = await conn.fetch(
                    _RETRIEVAL_OCCURRENCE_PHYSICAL_HYDRATE_SELECT, *args
                )
        except Exception as fallback_exc:
            if not _is_missing_occurrence_reader(fallback_exc):
                raise
            if result.occurrence_id is not None:
                raise RuntimeError(
                    "Cannot validate explicit occurrence_id because the retrieval occurrence "
                    "reader is unavailable and the physical occurrence table cannot be read"
                ) from fallback_exc
            return None
        return cast(Mapping[str, Any], fallback_rows[0]) if len(fallback_rows) == 1 else None


async def _hydrate_results_from_occurrence_view(
    conn: Any,
    results: list[SearchResult],
    *,
    tenant_id: str,
    collection: str | None,
) -> None:
    retained: list[SearchResult] = []
    for result in results:
        row = await _fetch_optional_enriched_occurrence_row(
            conn, tenant_id=tenant_id, result=result, collection=collection
        )
        if row is None and result.occurrence_id is not None:
            # A declared position must belong to this exact document/parent/content.
            # Legacy content-only references may remain ambiguous without inventing a position.
            if getattr(conn, "transaction", None) is not None:
                continue
        retained.append(result)
        if row is not None:
            if row.get("occurrence_id") is not None:
                result.occurrence_id = UUID(str(row["occurrence_id"]))
            if row.get("parent_id") is not None:
                result.parent_id = UUID(str(row["parent_id"]))
                object.__setattr__(result, "_parent_id_explicit", True)
            _apply_persisted_source_metadata(result, row)

    results[:] = retained


async def _load_retrieval_occurrence_corpus(
    pool: asyncpg.Pool,
    *,
    tenant_id: str,
    collection: str | None,
) -> list[SearchResult]:
    async with pool.acquire() as conn:
        rows = await _fetch_with_missing_reader_fallback(
            conn,
            _RETRIEVAL_OCCURRENCE_ENRICHED_SELECT,
            (tenant_id, collection),
            _RETRIEVAL_OCCURRENCE_BASE_SELECT,
            (tenant_id, collection),
        )
    results = [_row_to_result(row, SearchChannel.LEXICAL, "rank") for row in rows]
    for result in results:
        result.metadata["tenant_id"] = tenant_id
        if collection is not None:
            result.collection = collection
            result.metadata.setdefault("collection", collection)
    return results


def _match_ranked_to_corpus(
    corpus: Sequence[SearchResult], ranked: Sequence[SearchResult]
) -> list[tuple[SearchResult, SearchResult]]:
    by_occurrence = {
        str(result.occurrence_id): result for result in corpus if result.occurrence_id is not None
    }
    by_chunk: dict[str, list[SearchResult]] = {}
    for result in corpus:
        by_chunk.setdefault(str(result.chunk_id), []).append(result)
    matched: list[tuple[SearchResult, SearchResult]] = []
    for result in ranked:
        occurrence = result.occurrence_id or result.metadata.get("occurrence_id")
        source = by_occurrence.get(str(occurrence)) if occurrence is not None else None
        if source is None:
            candidates = by_chunk.get(str(result.chunk_id), [])
            source = candidates.pop(0) if candidates else None
        if source is not None:
            matched.append((source, result))
    return matched


def _clone_sparse_result(
    source: SearchResult,
    ranked: SearchResult,
    *,
    provider: str,
    channel_name: str,
) -> SearchResult:
    cloned = copy.deepcopy(source)
    score = float(ranked.lexical_score or ranked.final_score or ranked.rrf_score or 0.0)
    cloned.lexical_score = score
    cloned.rrf_score = score
    cloned.final_score = score
    cloned.source_channel = SearchChannel.LEXICAL
    cloned.metadata.update(ranked.metadata)
    cloned.metadata.update(
        {
            "candidate_channel": channel_name,
            "provider": provider,
            "tenant_id": ranked.metadata.get("tenant_id") or source.metadata.get("tenant_id"),
        }
    )
    if source.occurrence_id is not None:
        cloned.metadata["occurrence_id"] = str(source.occurrence_id)
    return cloned


def _sparse_document_identity(result: SearchResult) -> str:
    if result.occurrence_id is not None:
        return str(result.occurrence_id)
    return str(result.chunk_id)


def _build_hyde_generator_if_enabled(config: RAGConfig) -> Any | None:
    if not bool(getattr(config, "rag_hyde_enabled", False)):
        return None
    try:
        from triple_hybrid_rag.retrieval.hyde import HyDEConfig, HyDEGenerator
    except Exception as exc:  # pragma: no cover - exercised only when optional imports break
        raise RuntimeError("rag_hyde_enabled=True but HyDEGenerator could not be imported") from exc
    hyde_config = HyDEConfig(
        enabled=True,
        model=str(getattr(config, "rag_hyde_model", "gpt-4o-mini")),
        temperature=float(getattr(config, "rag_hyde_temperature", 0.7)),
        num_hypotheticals=int(getattr(config, "rag_hyde_num_hypotheticals", 1)),
        cache_enabled=bool(getattr(config, "rag_hyde_cache_enabled", True)),
        use_intent_prompts=bool(getattr(config, "rag_hyde_use_intent_prompts", True)),
        fallback_to_original=bool(getattr(config, "rag_hyde_fallback_to_original", True)),
    )
    return HyDEGenerator(config=config, hyde_config=hyde_config)


def _build_query_expander_if_enabled(config: RAGConfig) -> Any | None:
    if not bool(getattr(config, "rag_query_expansion_enabled", False)):
        return None
    try:
        from triple_hybrid_rag.retrieval.query_expansion import QueryExpander, QueryExpansionConfig
    except Exception as exc:  # pragma: no cover - exercised only when optional imports break
        raise RuntimeError(
            "rag_query_expansion_enabled=True but QueryExpander could not be imported"
        ) from exc
    expansion_config = QueryExpansionConfig(
        enabled=True,
        model=str(getattr(config, "rag_query_expansion_model", "gpt-4o-mini")),
        temperature=float(getattr(config, "rag_query_expansion_temperature", 0.7)),
        num_query_variants=int(getattr(config, "rag_query_expansion_num_variants", 3)),
        prf_enabled=bool(getattr(config, "rag_query_prf_enabled", True)),
        prf_top_k=int(getattr(config, "rag_query_prf_top_k", 3)),
        prf_max_terms=int(getattr(config, "rag_query_prf_num_terms", 10)),
        decomposition_enabled=bool(getattr(config, "rag_query_decomposition_enabled", True)),
        decomposition_threshold=int(getattr(config, "rag_query_decomposition_threshold", 5)),
    )
    return QueryExpander(config=config, expansion_config=expansion_config)


def _requests_by_coalesced_group(
    requests: Sequence[RetrievalServiceRequest],
    plan: Any,
    *,
    provider_namespace: tuple[Any, ...] = (),
) -> list[tuple[Any, list[tuple[int, RetrievalServiceRequest]]]]:
    remaining = list(enumerate(requests))
    grouped: list[tuple[Any, list[tuple[int, RetrievalServiceRequest]]]] = []
    for group in plan.groups:
        namespace_groups: dict[
            tuple[Any, ...],
            list[tuple[int, RetrievalServiceRequest]],
        ] = {}
        for query in group.queries:
            for remaining_index, (original_index, request) in enumerate(remaining):
                if request.query.strip() == query:
                    namespace = _batch_request_namespace(request, provider_namespace)
                    namespace_groups.setdefault(namespace, []).append((original_index, request))
                    del remaining[remaining_index]
                    break
        for group_requests in namespace_groups.values():
            representative_query = group_requests[0][1].query.strip()
            grouped.append(
                (
                    BatchRetrievalGroup(
                        representative=representative_query,
                        queries=tuple(request.query.strip() for _, request in group_requests),
                    ),
                    group_requests,
                )
            )
    return grouped


def _batch_request_namespace(
    request: RetrievalServiceRequest,
    provider_namespace: tuple[Any, ...],
) -> tuple[Any, ...]:
    subject = request.subject
    return (
        request.tenant_id,
        request.collection,
        request.explain,
        getattr(subject, "subject_id", None),
        tuple(getattr(subject, "allowed_tenant_ids", ()) or ()),
        provider_namespace,
    )


def _batch_provider_namespace(config: RAGConfig) -> tuple[Any, ...]:
    return (
        getattr(config, "rag_embed_provider", None),
        getattr(config, "rag_rerank_provider", None),
        getattr(config, "rag_graph_backend", None),
        bool(getattr(config, "rag_lexical_enabled", False)),
        bool(getattr(config, "rag_semantic_enabled", False)),
        bool(getattr(config, "rag_graph_enabled", False)),
    )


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


async def _cache_hit_result(
    cached: Any,
    *,
    trace: RetrievalTrace,
    budget_usage: BudgetUsage,
    budget_enforcer: BudgetEnforcer,
    trace_service: Any,
    observability_exporter: RetrievalObservabilityExporter,
    config: RAGConfig,
    request: RetrievalServiceRequest,
    tenant_id: str,
    cache_namespace: str,
    started_total: float,
) -> RetrievalResult:
    result = copy.deepcopy(cached)
    metadata = copy.deepcopy(getattr(result, "metadata", {}) or {})
    cached_metadata = copy.deepcopy(metadata)
    cached_trace_id = _metadata_trace_id(cached_metadata)
    trace_payload = trace.to_dict()
    trace_payload.setdefault("route_policy", {})["cache_hit"] = True
    trace_payload["cache"] = {
        "hit": True,
        "namespace": cache_namespace,
        "source_trace_id": cached_trace_id,
    }
    citation_objects = _citation_objects_from_metadata(cached_metadata)
    query_trace = trace_service.build_retrieval_query_trace(
        trace_id=trace.trace_id,
        tenant_id=tenant_id,
        query=request.query,
        trace_metadata={**trace_payload, "providers": _trace_provider_payload(config)},
        citations=citation_objects,
        metadata={
            "cache_hit": True,
            "cache_namespace": cache_namespace,
            "source_trace_id": cached_trace_id,
            "evidence_ids": _mapping_keys(cached_metadata.get("evidence")),
            "citation_ids": _citation_ids(cached_metadata.get("citations")),
            "source_span_ids": _mapping_keys(cached_metadata.get("source_spans")),
            "verification_status": cached_metadata.get("verification_status"),
        },
    )
    await trace_service.record_query_trace(query_trace)
    total_duration_ms = (time.perf_counter() - started_total) * 1000
    observability_export = await observability_exporter.export_retrieval_trace(
        trace_id=trace.trace_id,
        tenant_id=tenant_id,
        query=request.query,
        trace_metadata={**trace_payload, "providers": _trace_provider_payload(config)},
        result_count=len(getattr(result, "results", []) or []),
        refused=bool(cached_metadata.get("refused", False)),
        total_duration_ms=total_duration_ms,
    )
    metadata.update(
        {
            "trace_id": trace.trace_id,
            "trace": trace_payload,
            "query_trace": query_trace_to_dict(query_trace),
            "observability_export": observability_export,
            "cache_hit": True,
            "cache_namespace": cache_namespace,
            "cache_source_trace_id": cached_trace_id,
        }
    )
    budget_snapshot = budget_enforcer.finish_query(budget_usage)
    metadata["budget"] = {
        "budget_exhausted": budget_usage.budget_exhausted,
        "exhaustion_reasons": list(budget_usage.exhaustion_reasons),
        "usage": budget_usage.to_dict(),
        "snapshot": budget_snapshot,
    }
    if budget_usage.budget_exhausted:
        metadata["budget_exhausted"] = True
    else:
        metadata.pop("budget_exhausted", None)
    result.metadata = metadata
    result.query = request.query
    result.total_duration_ms = total_duration_ms
    return cast(RetrievalResult, result)


def _metadata_trace_id(metadata: Mapping[str, Any]) -> str | None:
    trace_id = metadata.get("trace_id")
    if trace_id:
        return str(trace_id)
    trace = metadata.get("trace")
    if isinstance(trace, Mapping) and trace.get("trace_id"):
        return str(trace["trace_id"])
    query_trace = metadata.get("query_trace")
    if isinstance(query_trace, Mapping) and query_trace.get("trace_id"):
        return str(query_trace["trace_id"])
    return None


def _mapping_keys(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        return [str(key) for key in value.keys()]
    return []


def _citation_ids(value: Any) -> list[str]:
    ids: list[str] = []
    if not isinstance(value, list):
        return ids
    for citation in value:
        if not isinstance(citation, Mapping):
            continue
        citation_id = citation.get("citation_id") or citation.get("label")
        if citation_id is not None:
            ids.append(str(citation_id))
    return ids


def _citation_objects_from_metadata(metadata: Mapping[str, Any]) -> list[Citation]:
    query_trace = metadata.get("query_trace")
    if not isinstance(query_trace, Mapping):
        return []
    citations = query_trace.get("citations")
    if not isinstance(citations, list):
        return []
    parsed: list[Citation] = []
    for citation in citations:
        if not isinstance(citation, Mapping):
            continue
        try:
            parsed.append(Citation.from_dict(citation))
        except (KeyError, TypeError, ValueError):
            continue
    return parsed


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


def _retrieval_cache_namespace(
    config: RAGConfig,
    *,
    request: RetrievalServiceRequest,
    tenant_id: str,
    top_k: int,
    subject: SubjectContext,
    corpus_revision: int,
    policy_scope: Mapping[str, Any] | None = None,
    eval_gate_status: Mapping[str, Any] | None = None,
    tenant_overrides: Mapping[str, bool] | None = None,
) -> str:
    payload = {
        "tenant_id": tenant_id,
        "collection": request.collection,
        "top_k": top_k,
        "corpus_revision": corpus_revision,
        "subject_scope": _subject_cache_scope(subject),
        "explain": request.explain,
        # Hash the entire effective configuration so new feature/model settings
        # cannot accidentally reuse results from an older candidate configuration.
        "effective_config": config.model_dump(mode="json"),
        "policy_scope": dict(policy_scope or {}),
        "eval_gate_status": dict(eval_gate_status or {}),
        "tenant_overrides": dict(tenant_overrides or {}),
        "embedding": {
            "provider": config.rag_embed_provider,
            "model": config.rag_embed_model,
            "revision": getattr(config, "rag_embed_model_revision", ""),
            "dimension": getattr(config, "rag_embed_dim_store", None)
            or getattr(config, "jina_embed_dimensions", None),
            "modality": "text",
        },
        "embedding_index": {
            "mode": getattr(config, "rag_embedding_index_mode", "legacy"),
            "revision": getattr(config, "rag_embed_model_revision", ""),
            "dimension": getattr(config, "rag_embed_dim_store", None)
            or getattr(config, "jina_embed_dimensions", None),
            "multimodal": getattr(config, "rag_multimodal_embedding_enabled", False),
        },
        "reranking": {
            "enabled": config.rag_rerank_enabled,
            "provider": config.rag_rerank_provider,
            "model": config.rag_rerank_model,
            "top_k": config.rag_rerank_top_k,
        },
        "channels": {
            "lexical": config.rag_lexical_enabled,
            "semantic": config.rag_semantic_enabled,
            "graph": config.rag_graph_enabled,
            "graph_backend": config.rag_graph_backend,
            "splade": getattr(config, "rag_splade_enabled", False),
        },
        "candidate_limits": {
            "lexical": config.rag_lexical_top_k,
            "semantic": config.rag_semantic_top_k,
            "graph": config.rag_graph_top_k,
        },
        "weights": {
            "lexical": config.rag_lexical_weight,
            "semantic": config.rag_semantic_weight,
            "graph": config.rag_graph_weight,
        },
        "compression": {
            "enabled": getattr(config, "rag_context_compression_enabled", False),
            "method": getattr(config, "rag_context_compression_method", None),
            "max_tokens": getattr(config, "rag_context_compression_max_tokens", None),
        },
        "diversity": {
            "enabled": getattr(config, "rag_diversity_enabled", False),
            "method": getattr(config, "rag_diversity_method", None),
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    safe_tenant = str(tenant_id).replace(":", "_")
    safe_collection = str(request.collection or "all").replace(":", "_")
    return f"canonical-retrieval:{safe_tenant}:{safe_collection}:rev{corpus_revision}:{digest}"


def _subject_cache_scope(subject: SubjectContext) -> str:
    payload = {
        "subject_id": subject.subject_id,
        "allowed_tenant_ids": sorted(subject.allowed_tenant_ids),
        "roles": sorted(subject.roles),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _cache_get(cache: Any, query: str, *, namespace: str) -> Any | None:
    get = cache.get
    try:
        inspect.signature(get).bind(query, namespace=namespace)
    except TypeError:
        return get(_legacy_cache_key(query, namespace))
    return get(query, namespace=namespace)


def _legacy_cache_key(query: str, namespace: str) -> str:
    return f"{namespace}:query:{hashlib.sha256(query.encode('utf-8')).hexdigest()}"


def _cache_set(
    cache: Any,
    query: str,
    result: RetrievalResult,
    *,
    namespace: str,
    ttl_seconds: int,
    metadata: Mapping[str, Any],
) -> None:
    set_ = cache.set
    options = {
        "namespace": namespace,
        "ttl_seconds": ttl_seconds,
        "metadata": dict(metadata),
    }
    try:
        inspect.signature(set_).bind(query, result, **options)
    except TypeError:
        set_(_legacy_cache_key(query, namespace), result)
        return
    set_(query, result, **options)


def _tenant_scoped_pool(pool: Any | None, tenant_id: str) -> Any | None:
    if pool is None:
        return None
    if isinstance(pool, TenantScopedPool):
        return pool.for_tenant(tenant_id)
    return TenantScopedPool(pool, tenant_id)


def _route_candidate_cap(route: Any, fallback: int) -> int:
    if route is None or not getattr(route, "enabled", False):
        return 0
    return max(1, min(int(getattr(route, "candidate_cap", fallback) or fallback), fallback))


async def _lexical_search(
    pool: asyncpg.Pool, tenant_id: str, query: str, limit: int, collection: str | None
) -> list[SearchResult]:
    async with pool.acquire() as conn:
        rows = await _fetch_with_missing_reader_fallback(
            conn,
            "SELECT * FROM rag_lexical_search_occurrences($1, $2, $3, $4)",
            (tenant_id, query, limit, collection),
            "SELECT * FROM rag_lexical_search($1, $2, $3, $4)",
            (tenant_id, query, limit, collection),
        )
        results = [_row_to_result(row, SearchChannel.LEXICAL, "rank") for row in rows]
        await _hydrate_results_from_occurrence_view(
            conn, results, tenant_id=tenant_id, collection=collection
        )
    return results


def _artifact_embedding_index_enabled(config: RAGConfig) -> bool:
    return str(getattr(config, "rag_embedding_index_mode", "legacy")).strip().lower() == "artifacts"


def _artifact_query_modalities(config: RAGConfig) -> tuple[str, ...]:
    if getattr(config, "rag_multimodal_embedding_enabled", False):
        return ("text", "table", "mixed", "image")
    return ("text", "table", "mixed")


def _artifact_embedding_identity(
    config: RAGConfig, embedding: Sequence[float], *, modality: str
) -> dict[str, Any]:
    revision = str(getattr(config, "rag_embed_model_revision", "") or "").strip()
    dimensions = getattr(config, "rag_embed_dim_store", None) or getattr(
        config, "jina_embed_dimensions", None
    )
    try:
        dimension_value = int(dimensions or 0)
    except (TypeError, ValueError):
        dimension_value = 0
    details = {
        "mode": "artifacts",
        "provider": str(config.rag_embed_provider),
        "model": str(config.rag_embed_model),
        "revision": revision,
        "dimensions": dimension_value,
        "modality": modality,
        "actual_dimensions": len(embedding),
    }
    if not revision:
        raise EmbeddingIndexIncompatibleError(
            "artifact embedding index requires rag_embed_model_revision; reindex the corpus with a pinned revision before retrieval",
            details=details | {"reason": "missing_revision"},
        )
    if dimension_value <= 0:
        raise EmbeddingIndexIncompatibleError(
            "artifact embedding index requires a positive configured embedding dimension; reindex with explicit dimensions before retrieval",
            details=details | {"reason": "missing_dimensions"},
        )
    if len(embedding) != dimension_value:
        raise EmbeddingIndexIncompatibleError(
            "query embedding dimension is incompatible with the configured artifact index; reindex the corpus with the active provider/model/revision/dimensions",
            details=details | {"reason": "query_dimension_mismatch"},
        )
    return details


def _is_missing_embedding_artifact_vector_schema(exc: Exception) -> bool:
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate in {"42703", "42P01", "42883"}:
        return True
    return exc.__class__.__name__ in {
        "UndefinedColumnError",
        "UndefinedTableError",
        "UndefinedFunctionError",
    }


async def _assert_artifact_embedding_coverage(
    conn: Any,
    *,
    tenant_id: str,
    collection: str | None,
    identity: Mapping[str, Any],
) -> None:
    provider = str(identity["provider"])
    model = str(identity["model"])
    revision = str(identity["revision"])
    dimensions = int(identity["dimensions"])
    modality = str(identity["modality"])
    rows = await conn.fetchrow(
        """
        WITH eligible_chunks AS (
            SELECT c.id AS child_id, c.content_hash
            FROM rag_child_chunks c
            JOIN rag_retrieval_occurrences o
              ON o.tenant_id = c.tenant_id AND o.child_id = c.id
            WHERE c.tenant_id = $1
              AND (
                (COALESCE(c.modality, 'text') = $6)
                OR ($6 = 'image' AND (
                    COALESCE(c.modality, '') = 'image'
                    OR c.image_data IS NOT NULL
                    OR c.image_embedding_1024 IS NOT NULL
                ))
              )
              AND ($7::text IS NULL OR EXISTS (
                SELECT 1
                FROM rag_document_collections dc
                WHERE dc.tenant_id = c.tenant_id
                  AND dc.document_id = o.document_id
                  AND dc.collection = $7
              ))
            GROUP BY c.id, c.content_hash
        ), compatible_artifacts AS (
            SELECT DISTINCT a.chunk_id, a.content_hash
            FROM rag_embedding_artifacts a
            WHERE a.tenant_id = $1
              AND a.provider = $2
              AND a.model_id = $3
              AND a.model_revision = $4
              AND a.dimensions = $5
              AND a.modality = $6
              AND a.embedding_vector IS NOT NULL
              AND vector_dims(a.embedding_vector) = $5
        )
        SELECT COUNT(*)::int AS eligible_count,
               COUNT(*) FILTER (WHERE ca.chunk_id IS NULL)::int AS missing_count
        FROM eligible_chunks ec
        LEFT JOIN compatible_artifacts ca
          ON ca.chunk_id = ec.child_id::text AND ca.content_hash = ec.content_hash
        """,
        tenant_id,
        provider,
        model,
        revision,
        dimensions,
        modality,
        collection,
    )
    row_data = dict(rows) if rows is not None else {}
    eligible_count = int(row_data.get("eligible_count") or 0)
    missing_count = int(row_data.get("missing_count") or 0)
    if missing_count:
        raise EmbeddingIndexIncompatibleError(
            "artifact embedding index is missing compatible vectors for the selected corpus; reindex with the active provider/model/revision/dimensions before retrieval",
            details=dict(identity)
            | {
                "reason": "corpus_requires_reindex",
                "eligible_count": eligible_count,
                "missing_count": missing_count,
                "collection": collection,
            },
        )


async def _semantic_artifact_search(
    pool: asyncpg.Pool,
    config: RAGConfig,
    tenant_id: str,
    embedding: list[float],
    limit: int,
    collection: str | None,
    *,
    modality: str,
) -> list[SearchResult]:
    identity = _artifact_embedding_identity(config, embedding, modality=modality)
    vector = _vector_literal(embedding)
    try:
        async with pool.acquire() as conn:
            await _assert_artifact_embedding_coverage(
                conn, tenant_id=tenant_id, collection=collection, identity=identity
            )
            rows = await conn.fetch(
                """
                WITH eligible AS (
                    SELECT
                        o.child_id,
                        o.parent_id,
                        o.document_id,
                        o.text,
                        o.page,
                        CASE WHEN a.modality = 'image' THEN 'image' ELSE o.modality END AS modality,
                        o.occurrence_id,
                        o.index_in_document,
                        c.image_data,
                        a.embedding_id,
                        a.modality AS embedding_modality,
                        a.embedding_vector
                    FROM rag_embedding_artifacts a
                    JOIN rag_child_chunks c
                      ON c.tenant_id = a.tenant_id
                     AND c.id::text = a.chunk_id
                     AND c.content_hash = a.content_hash
                    JOIN rag_retrieval_occurrences o
                      ON o.tenant_id = c.tenant_id AND o.child_id = c.id
                    WHERE a.tenant_id = $1
                      AND a.provider = $2
                      AND a.model_id = $3
                      AND a.model_revision = $4
                      AND a.dimensions = $5
                      AND a.modality = $6
                      AND a.embedding_vector IS NOT NULL
                      AND vector_dims(a.embedding_vector) = $5
                      AND ($7::text IS NULL OR EXISTS (
                        SELECT 1
                        FROM rag_document_collections dc
                        WHERE dc.tenant_id = a.tenant_id
                          AND dc.document_id = o.document_id
                          AND dc.collection = $7
                      ))
                )
                SELECT
                    child_id,
                    parent_id,
                    document_id,
                    text,
                    page,
                    modality,
                    occurrence_id,
                    image_data,
                    embedding_id,
                    embedding_modality,
                    (1 - (embedding_vector <=> $8::vector))::real AS similarity
                FROM eligible
                ORDER BY embedding_vector <=> $8::vector, document_id, index_in_document, child_id
                LIMIT $9
                """,
                tenant_id,
                str(identity["provider"]),
                str(identity["model"]),
                str(identity["revision"]),
                int(identity["dimensions"]),
                modality,
                collection,
                vector,
                limit,
            )
            results = [_row_to_result(row, SearchChannel.SEMANTIC, "similarity") for row in rows]
            await _hydrate_results_from_occurrence_view(
                conn, results, tenant_id=tenant_id, collection=collection
            )
            return results
    except Exception as exc:
        if _is_missing_embedding_artifact_vector_schema(exc):
            raise EmbeddingIndexIncompatibleError(
                "artifact embedding index schema is unavailable; apply V017 and reindex with the active embedding identity before retrieval",
                details=dict(identity) | {"reason": "schema_missing"},
            ) from exc
        raise


async def _semantic_search(
    pool: asyncpg.Pool, tenant_id: str, embedding: list[float], limit: int, collection: str | None
) -> list[SearchResult]:
    vector = _vector_literal(embedding)
    async with pool.acquire() as conn:
        rows = await _fetch_with_missing_reader_fallback(
            conn,
            "SELECT * FROM rag_semantic_search_occurrences($1, $2::vector, $3, $4)",
            (tenant_id, vector, limit, collection),
            "SELECT * FROM rag_semantic_search($1, $2::vector, $3, $4)",
            (tenant_id, vector, limit, collection),
        )
        results = [_row_to_result(row, SearchChannel.SEMANTIC, "similarity") for row in rows]
        await _hydrate_results_from_occurrence_view(
            conn, results, tenant_id=tenant_id, collection=collection
        )
    return results


def _is_missing_occurrence_reader(exc: Exception) -> bool:
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate in {"42883", "42P01", "42703"}:
        return True
    return exc.__class__.__name__ in {
        "UndefinedFunctionError",
        "UndefinedTableError",
        "UndefinedColumnError",
    }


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
        occurrence_id=row_data.get("occurrence_id"),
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
    if row_data.get("image_data") is not None:
        result.image_data = row_data.get("image_data")
    if row_data.get("embedding_id") is not None:
        result.metadata["embedding_id"] = str(row_data["embedding_id"])
    if row_data.get("embedding_modality") is not None:
        result.metadata["embedding_modality"] = str(row_data["embedding_modality"])
    _apply_persisted_source_metadata(result, row_data)
    return result


def _apply_persisted_source_metadata(result: SearchResult, row_data: Mapping[str, Any]) -> None:
    metadata = result.metadata
    evidence_id = row_data.get("evidence_id")
    occurrence_id = row_data.get("occurrence_id")
    if occurrence_id:
        metadata["occurrence_id"] = str(occurrence_id)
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
        "source_uris",
    ):
        if row_data.get(key) is not None:
            metadata[key] = row_data[key]
    source_uris = metadata.get("source_uris")
    if metadata.get("source_uri") and not source_uris:
        metadata["source_uris"] = [metadata["source_uri"]]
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
    merged: dict[str, SearchResult] = {}
    for result in results:
        row = lookup.get(result.parent_id)
        if row is None:
            continue
        merge_key = _result_identity_key(result)
        existing = merged.get(merge_key)
        if existing is None:
            parent = SearchResult(
                chunk_id=result.parent_id,
                occurrence_id=result.occurrence_id,
                parent_id=result.parent_id,
                document_id=result.document_id,
                text=row["text"],
                page=row.get("page_start"),
                modality=result.modality,
                image_data=result.image_data,
                alt_text=result.alt_text,
                source_channel=result.source_channel,
            )
            parent.title = result.title
            parent.metadata.update(result.metadata)
            parent.metadata.setdefault("evidence_chunk_id", str(result.chunk_id))
            parent.metadata.setdefault("source_text", result.text)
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
            merged[merge_key] = parent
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
    rerank = reranker.rerank
    documents: list[Any] = [result.text for result in results]
    if any(result.image_data for result in results):
        mixed_rerank = getattr(reranker, "rerank_mixed", None)
        if not callable(mixed_rerank):
            raise ValueError("Visual retrieval requires a multimodal reranker")
        rerank = mixed_rerank
        documents = [
            {"text": result.text, **({"image": result.image_data} if result.image_data else {})}
            for result in results
        ]
    options = (
        {"raise_on_error": True} if "raise_on_error" in inspect.signature(rerank).parameters else {}
    )
    scores = await _maybe_await(rerank(query, documents, **options))
    if len(scores) != len(results):
        raise ValueError("Reranker must return one score for every document")
    if any(
        isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
        for score in scores
    ):
        raise ValueError("Reranker scores must be finite numbers")
    all_zero = (
        results and len(scores) == len(results) and all(float(score) == 0.0 for score in scores)
    )
    for result, score in zip(results, scores, strict=True):
        result.rerank_score = float(score)
        result.final_score = float(score)
    if all_zero:
        logger.warning("Reranker returned only zero scores; preserving fused result order")
        return results
    results.sort(
        key=lambda result: result.rerank_score if result.rerank_score is not None else 0.0,
        reverse=True,
    )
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


def _first_present_score(*scores: float | None) -> float:
    for score in scores:
        if score is not None:
            return float(score)
    return 0.0


def _channel_status_payload(
    trace: RetrievalTrace,
    *,
    counts: Mapping[str, int],
    enabled: Mapping[str, bool],
    rerank_candidate_count: int,
) -> dict[str, str]:
    failed = {
        str(warning.get("channel"))
        for warning in trace.warnings
        if warning.get("channel") in {"lexical", "semantic", "graph", "rerank"}
    }
    status: dict[str, str] = {}
    for channel in ("lexical", "semantic", "graph"):
        if channel in failed:
            status[channel] = "failed"
        elif not enabled.get(channel, False):
            status[channel] = "disabled"
        elif counts.get(channel, 0) > 0:
            status[channel] = "ok"
        else:
            status[channel] = "empty"
    if "rerank" in failed:
        status["rerank"] = "failed"
    elif not enabled.get("rerank", False):
        status["rerank"] = "disabled"
    elif rerank_candidate_count > 0:
        status["rerank"] = "ok"
    else:
        status["rerank"] = "empty"
    return status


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
        key = str(
            result.get("occurrence_id")
            or result.get("chunk_id")
            or result.get("id")
            or result.get("doc_id")
            or id(result)
        )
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
    parent_value = (
        result.get("parent_id")
        if isinstance(result, Mapping)
        else getattr(result, "parent_id", None)
    )
    occurrence_value = (
        result.get("occurrence_id")
        if isinstance(result, Mapping)
        else getattr(result, "occurrence_id", None)
    )
    constructor_kwargs: dict[str, Any] = {
        "chunk_id": stable_id,
        "document_id": stable_id,
        "text": text,
        "source_channel": channel,
    }
    if parent_value is None and occurrence_value is None:
        constructor_kwargs["parent_id"] = stable_id
    coerced = SearchResult(**constructor_kwargs)
    for name in ("chunk_id", "parent_id", "document_id", "occurrence_id"):
        value = result.get(name) if isinstance(result, Mapping) else getattr(result, name, None)
        if value is not None:
            setattr(coerced, name, _stable_uuid(str(value)))
            if name == "parent_id":
                object.__setattr__(coerced, "_parent_id_explicit", True)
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
        key = _result_identity_key(result)
        if key not in seen:
            seen.add(key)
            deduped.append(result)
    return deduped


def _result_identity_key(result: SearchResult) -> str:
    if result.occurrence_id is not None:
        return str(result.occurrence_id)
    return str(result.chunk_id)


def _resolve_code_retrieval_gate(
    config: RAGConfig,
    *,
    eval_gate_status: Mapping[str, GateEvidenceValue] | None,
    tenant_overrides: Mapping[str, bool] | None,
    eval_gate_binding: EvalGateBinding | None = None,
) -> dict[str, Any]:
    resolution = resolve_capability(
        "code_aware_ingestion",
        config=config,
        tenant_overrides=tenant_overrides,
        eval_gate_status=eval_gate_status,
        eval_gate_binding=eval_gate_binding,
    )
    explicit_mode = str(getattr(config, "rag_code_ingestion_mode", "disabled")).strip().lower()
    mode_enabled = explicit_mode == CODE_INGESTION_EXPLICIT_MODE
    requested = resolution.requested_enabled and mode_enabled
    gate_passing = resolution.gate_status == GateStatus.PASSING.value
    enabled = requested and resolution.enabled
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
        "capability_status": "evaluated" if enabled else "not_evaluated",
    }


def _retrieval_eval_gate_binding(
    config: RAGConfig,
    *,
    tenant_id: str,
    corpus_revision: int | None,
) -> EvalGateBinding | None:
    if corpus_revision is None:
        return None
    return build_eval_gate_binding(
        config=config,
        tenant_id=tenant_id,
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=corpus_revision,
    )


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
        occurrence_id=(str(result.occurrence_id) if result.occurrence_id is not None else None),
        span_offsets=span,
        weight=_first_present_score(result.rerank_score, result.final_score, result.rrf_score),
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
        char_start=_optional_int(
            metadata.get("char_start")
            if metadata.get("char_start") is not None
            else metadata.get("start_char_offset")
        ),
        char_end=_optional_int(
            metadata.get("char_end")
            if metadata.get("char_end") is not None
            else metadata.get("end_char_offset")
        ),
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
