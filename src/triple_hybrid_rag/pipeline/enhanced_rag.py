"""
Enhanced RAG Pipeline

Compatibility surface for the legacy synchronous pipeline API. Execution is
routed through CanonicalRetrievalService so CLI/API/library paths share the same
retrieval contracts, policy/cache behavior, reranker protocol, and provenance
metadata.
"""

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, cast

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.query_planner import (
    AdvancedQueryIntent,
    AdvancedQueryPlan,
    AdvancedRoutePlan,
)
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest
from triple_hybrid_rag.types import QueryPlan, RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for enhanced RAG pipeline."""

    # Feature flags
    enable_hyde: bool = True
    enable_query_expansion: bool = True
    enable_splade: bool = True
    enable_reranking: bool = True
    enable_diversity: bool = True
    enable_compression: bool = True
    enable_caching: bool = True
    enable_routing: bool = True
    enable_observability: bool = True

    # Retrieval settings
    semantic_top_k: int = 50
    lexical_top_k: int = 50
    graph_top_k: int = 20
    final_top_k: int = 10

    # Fusion settings
    semantic_weight: float = 0.7
    lexical_weight: float = 0.7
    graph_weight: float = 0.5
    splade_weight: float = 0.3

    # Quality thresholds
    min_relevance_score: float = 0.3
    min_confidence: float = 0.5

    # Cache settings
    cache_ttl_seconds: int = 3600
    cache_namespace: str = "retrieval"

    # Context limits
    max_context_tokens: int = 4000


@dataclass
class RetrievalContext:
    """Context passed through the pipeline."""

    query: str
    trace_id: str | None = None

    # Query analysis results
    query_category: str | None = None
    query_intent: str | None = None
    routing_strategy: str | None = None

    # Enhancement outputs
    hyde_document: str | None = None
    expanded_queries: list[str] = field(default_factory=list)

    # Retrieval results per channel
    semantic_results: list[Any] = field(default_factory=list)
    lexical_results: list[Any] = field(default_factory=list)
    graph_results: list[Any] = field(default_factory=list)
    splade_results: list[Any] = field(default_factory=list)

    # Processing metadata
    timings: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False

    # Weights used
    weights_used: dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Result from the enhanced RAG pipeline."""

    query: str
    results: list[Any]
    context: RetrievalContext

    # Quality metrics
    total_candidates: int = 0
    final_count: int = 0
    avg_score: float = 0.0

    # Performance
    total_time_ms: float = 0.0
    cache_hit: bool = False

    # Debug info
    stages_completed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0 and len(self.results) > 0


class EnhancedRAGPipeline:
    """
    Legacy synchronous facade over CanonicalRetrievalService.

    The constructor keeps the previous dependency-injection shape, but retrieve()
    now delegates to the canonical async service instead of maintaining an
    independent retrieval path.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        # Core retrievers
        semantic_search_fn: Callable | None = None,
        lexical_search_fn: Callable | None = None,
        graph_search_fn: Callable | None = None,
        # Enhancement components
        hyde_generator: Any | None = None,
        query_expander: Any | None = None,
        query_router: Any | None = None,
        splade_retriever: Any | None = None,
        adaptive_fusion: Any | None = None,
        reranker: Any | None = None,
        diversity_optimizer: Any | None = None,
        context_compressor: Any | None = None,
        # Infrastructure
        cache: Any | None = None,
        observer: Any | None = None,
        embed_fn: Callable | None = None,
    ):
        self.config = config or PipelineConfig()

        # Core search functions
        self.semantic_search = semantic_search_fn
        self.lexical_search = lexical_search_fn
        self.graph_search = graph_search_fn
        self.embed_fn = embed_fn

        # Enhancement components
        self.hyde = hyde_generator
        self.expander = query_expander
        self.router = query_router
        self.splade = splade_retriever
        self.fusion = adaptive_fusion
        self.reranker = reranker
        self.diversity = diversity_optimizer
        self.compressor = context_compressor

        # Infrastructure
        self.cache = cache
        self.observer = observer

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> PipelineResult:
        """
        Execute retrieval through the canonical service while preserving the
        legacy synchronous PipelineResult contract.
        """
        started = time.time()
        trace_id: str | None = None
        if self.observer and self.config.enable_observability:
            trace_id = self.observer.observe_query(query)

        try:
            request = RetrievalServiceRequest(
                query=query,
                tenant_id=str(kwargs.get("tenant_id") or kwargs.get("tenant") or "default"),
                collection=kwargs.get("collection"),
                top_k=top_k or self.config.final_top_k,
                trace_id=trace_id,
                explain=bool(kwargs.get("explain", False)),
            )
            canonical = self._build_canonical_service()
            result = _run_sync(canonical.retrieve(request))
            return self._build_pipeline_result(result, started=started)
        except Exception as exc:
            logger.exception("Pipeline error")
            ctx = RetrievalContext(query=query, trace_id=trace_id)
            return PipelineResult(
                query=query,
                results=[],
                context=ctx,
                total_time_ms=(time.time() - started) * 1000,
                errors=[str(exc)],
            )
        finally:
            if self.observer and trace_id and self.config.enable_observability:
                self.observer.complete_query(trace_id)

    def _build_canonical_service(self) -> CanonicalRetrievalService:
        config = self._canonical_config()
        return CanonicalRetrievalService(
            config=config,
            query_planner=cast(Any, _CompatibilityQueryPlanner(config)),
            semantic_search_fn=self.semantic_search,
            lexical_search_fn=self.lexical_search,
            graph_search_fn=self.graph_search,
            sparse_search_fn=_splade_search_fn(self.splade) if self.config.enable_splade else None,
            hyde_generator=self.hyde,
            query_expander=self.expander,
            reranker=self.reranker if self.config.enable_reranking else None,
            diversity_optimizer=self.diversity,
            context_compressor=self.compressor,
            cache=self.cache if self.config.enable_caching else None,
            corpus_revision_reader=(
                _compatibility_revision_reader
                if self.cache and self.config.enable_caching
                else None
            ),
        )

    def _canonical_config(self) -> RAGConfig:
        config: RAGConfig = cast(Any, RAGConfig)(
            _env_file=None,
            rag_semantic_enabled=self.semantic_search is not None,
            rag_lexical_enabled=self.lexical_search is not None
            or (self.splade is not None and self.config.enable_splade),
            rag_graph_enabled=self.graph_search is not None,
            rag_splade_enabled=self.splade is not None and self.config.enable_splade,
            rag_hyde_enabled=bool(self.config.enable_hyde),
            rag_query_expansion_enabled=bool(self.config.enable_query_expansion),
            rag_rerank_enabled=self.reranker is not None and self.config.enable_reranking,
            rag_diversity_enabled=self.diversity is not None and self.config.enable_diversity,
            rag_context_compression_enabled=self.config.enable_compression,
            rag_context_compression_max_tokens=self.config.max_context_tokens,
            rag_lexical_top_k=self.config.lexical_top_k,
            rag_semantic_top_k=self.config.semantic_top_k,
            rag_graph_top_k=self.config.graph_top_k,
            rag_final_top_k=self.config.final_top_k,
            rag_rerank_top_k=max(self.config.final_top_k, self.config.semantic_top_k),
            rag_lexical_weight=self.config.lexical_weight,
            rag_semantic_weight=self.config.semantic_weight,
            rag_graph_weight=self.config.graph_weight,
            rag_query_cache_ttl_seconds=self.config.cache_ttl_seconds,
            rag_safety_threshold=0.0,
            rag_denoise_enabled=False,
        )
        return config

    def _build_pipeline_result(
        self,
        result: RetrievalResult,
        *,
        started: float,
    ) -> PipelineResult:
        trace = _metadata_mapping(result.metadata.get("trace"))
        route_policy = _metadata_mapping(trace.get("route_policy"))
        enhancement_status = _metadata_mapping(trace.get("enhancement_status"))
        ctx = RetrievalContext(
            query=result.query,
            trace_id=str(result.metadata.get("trace_id") or trace.get("trace_id") or "") or None,
            semantic_results=list(result.semantic_results),
            lexical_results=list(result.lexical_results),
            graph_results=list(result.graph_results),
            timings=dict(_metadata_mapping(trace.get("timings_ms"))),
            cache_hit=bool(result.metadata.get("cache_hit", False)),
            weights_used=dict(_metadata_mapping(route_policy.get("weights"))),
        )
        if "planning" in ctx.timings and "routing" not in ctx.timings:
            ctx.timings["routing"] = ctx.timings["planning"]
        ctx.splade_results = [
            item
            for item in ctx.lexical_results
            if getattr(item, "metadata", {}).get("candidate_channel") == "sparse"
        ]
        for item in [
            *ctx.semantic_results,
            *ctx.lexical_results,
            *ctx.graph_results,
            *ctx.splade_results,
        ]:
            _attach_legacy_result_attrs(item)
        advanced_plan = _metadata_mapping(route_policy.get("advanced_plan"))
        ctx.routing_strategy = (
            str(advanced_plan.get("strategy")) if advanced_plan.get("strategy") else None
        )
        hyde_status = _metadata_mapping(enhancement_status.get("hyde"))
        if hyde_status:
            ctx.hyde_document = str(hyde_status.get("reason") or "") or None
        stages = _legacy_stage_names([str(stage) for stage in trace.get("stages", [])])
        final_results = list(result.results)
        for item in final_results:
            _attach_legacy_result_attrs(item)
        warnings = result.metadata.get("warnings")
        errors = _warning_messages(warnings if isinstance(warnings, list) else [])
        if final_results:
            errors = []
        if self.config.enable_reranking and "reranking" not in stages:
            stages.append("reranking")
        return PipelineResult(
            query=result.query,
            results=final_results,
            context=ctx,
            total_candidates=len(result.semantic_results)
            + len(result.lexical_results)
            + len(result.graph_results),
            final_count=len(final_results),
            avg_score=_average_score(final_results),
            total_time_ms=result.total_duration_ms or (time.time() - started) * 1000,
            cache_hit=ctx.cache_hit,
            stages_completed=stages,
            errors=errors,
        )

    def _get_doc_id(self, result: Any) -> str:
        """Extract occurrence-aware result identity for callers that still use this helper."""
        if hasattr(result, "occurrence_id") and result.occurrence_id is not None:
            return str(result.occurrence_id)
        if isinstance(result, Mapping) and result.get("occurrence_id") is not None:
            return str(result["occurrence_id"])
        if hasattr(result, "doc_id"):
            return str(result.doc_id)
        if hasattr(result, "chunk_id"):
            return str(result.chunk_id)
        if isinstance(result, Mapping):
            return str(result.get("id", result.get("doc_id", id(result))))
        return str(id(result))

    def _get_text(self, result: Any) -> str:
        """Extract text from result."""
        if hasattr(result, "text"):
            return str(result.text)
        if hasattr(result, "content"):
            return str(result.content)
        if isinstance(result, Mapping):
            return str(result.get("text", result.get("content", "")))
        return str(result)

    def _get_score(self, result: Any) -> float:
        """Extract score from result."""
        for attr in ("final_score", "rerank_score", "score"):
            if hasattr(result, attr):
                value = getattr(result, attr)
                if value is not None:
                    return float(value)
        if isinstance(result, Mapping):
            return float(result.get("score", result.get("final_score", 0.0)))
        return 0.0


def _run_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(coro)).result()


def _splade_search_fn(splade: Any | None) -> Callable | None:
    if splade is None:
        return None

    def search(query: str, *, top_k: int) -> Any:
        return splade.search(query, top_k=top_k)

    return search


class _CompatibilityQueryPlanner:
    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    async def plan(self, query: str) -> QueryPlan:
        keywords = [part for part in query.split() if part]
        return QueryPlan(
            original_query=query,
            keywords=keywords,
            semantic_query_text=query,
            requires_graph=False,
            intent="general",
            weights={
                "lexical": self.config.rag_lexical_weight,
                "semantic": self.config.rag_semantic_weight,
                "graph": self.config.rag_graph_weight,
            },
            lexical_top_k=self.config.rag_lexical_top_k if self.config.rag_lexical_enabled else 0,
            semantic_top_k=self.config.rag_semantic_top_k
            if self.config.rag_semantic_enabled
            else 0,
            graph_top_k=self.config.rag_graph_top_k if self.config.rag_graph_enabled else 0,
        )

    def plan_advanced(self, _query: str) -> AdvancedQueryPlan:
        return AdvancedQueryPlan(
            intent=AdvancedQueryIntent.GENERAL,
            routes={
                "sparse": AdvancedRoutePlan(
                    enabled=self.config.rag_lexical_enabled,
                    candidate_cap=self.config.rag_lexical_top_k,
                    rerank_cap=self.config.rag_rerank_top_k,
                ),
                "dense": AdvancedRoutePlan(
                    enabled=self.config.rag_semantic_enabled,
                    candidate_cap=self.config.rag_semantic_top_k,
                    rerank_cap=self.config.rag_rerank_top_k,
                ),
                "graph": AdvancedRoutePlan(
                    enabled=self.config.rag_graph_enabled,
                    candidate_cap=self.config.rag_graph_top_k,
                    rerank_cap=self.config.rag_rerank_top_k,
                ),
            },
            max_total_candidates=(
                self.config.rag_lexical_top_k
                + self.config.rag_semantic_top_k
                + self.config.rag_graph_top_k
            ),
            max_total_rerank=self.config.rag_rerank_top_k,
        )


def _compatibility_revision_reader(_pool: Any | None, _tenant_id: str) -> int:
    return 0


def _metadata_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _legacy_stage_names(stages: list[str]) -> list[str]:
    mapped: list[str] = []
    if "cache_lookup" in stages:
        mapped.append("cache_hit")
    if "planning" in stages:
        mapped.append("routing")
    if any(stage in stages for stage in ("hyde", "query_expansion")):
        mapped.append("enhancement")
    if any(stage in stages for stage in ("semantic", "lexical", "graph", "sparse")):
        mapped.append("retrieval")
    if "fusion" in stages:
        mapped.append("fusion")
    if "rerank" in stages:
        mapped.append("reranking")
    if "diversity" in stages:
        mapped.append("diversity")
    if "context_compression" in stages:
        mapped.append("compression")
    for stage in stages:
        if stage not in mapped:
            mapped.append(stage)
    return mapped


def _warning_messages(warnings: list[Any]) -> list[str]:
    messages: list[str] = []
    for warning in warnings:
        if isinstance(warning, Mapping):
            channel = warning.get("channel", "unknown")
            reason = str(warning.get("reason", "unknown"))
            if ": " in reason:
                _exc_type, reason = reason.split(": ", 1)
            messages.append(f"{channel}: {reason}")
        else:
            messages.append(str(warning))
    return messages


def _average_score(results: list[Any]) -> float:
    if not results:
        return 0.0
    scores: list[float] = []
    for result in results:
        score = getattr(result, "final_score", None)
        if score is None:
            score = getattr(result, "rerank_score", None)
        if score is None and isinstance(result, Mapping):
            score = result.get("final_score", result.get("score"))
        scores.append(float(score or 0.0))
    return sum(scores) / len(scores)


def _attach_legacy_result_attrs(result: Any) -> None:
    if not hasattr(result, "score"):
        score = getattr(result, "final_score", None)
        if score is None:
            score = getattr(result, "rerank_score", None)
        if score is None:
            score = getattr(result, "rrf_score", 0.0)
        result.score = float(score or 0.0)
    if not hasattr(result, "doc_id"):
        metadata = getattr(result, "metadata", {})
        source_object_id = (
            metadata.get("source_object_id") if isinstance(metadata, Mapping) else None
        )
        result.doc_id = str(source_object_id or getattr(result, "chunk_id", id(result)))
