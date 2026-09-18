"""Runtime-backed retrieval evaluation helpers.

The helpers in this module evaluate an explicitly supplied retrieval service.
They do not build production providers, read global fixtures, or infer release
eligibility from smoke metrics.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding, mapping_fingerprint
from triple_hybrid_rag.evaluation.metrics import MetricsCalculator
from triple_hybrid_rag.retrieval.service import RetrievalServiceRequest

MetricValue = float | int | bool | str | dict[str, Any]
MetricsPayload = dict[str, MetricValue]
EXPLICIT_RUNTIME_CASES_CORPUS_ID = "explicit-runtime-cases"


@dataclass(frozen=True)
class RuntimeEvalCase:
    """One runtime retrieval query and its graded relevant document ids."""

    query: str
    relevance_judgments: Mapping[str, float | int]


@dataclass(frozen=True)
class RuntimeMetricThresholds:
    """Explicit pass thresholds for candidate runtime evaluation."""

    min_ndcg: float = 1.0
    min_mrr: float = 1.0
    min_recall: float = 1.0
    max_p95_latency_ms: float | None = None
    controlled_degradation_threshold: float = 0.02

    def to_dict(self) -> dict[str, float]:
        payload = {
            "min_ndcg": self.min_ndcg,
            "min_mrr": self.min_mrr,
            "min_recall": self.min_recall,
            "controlled_degradation_threshold": self.controlled_degradation_threshold,
        }
        if self.max_p95_latency_ms is not None:
            payload["max_p95_latency_ms"] = self.max_p95_latency_ms
        return payload


@dataclass(frozen=True)
class RuntimeServiceFactoryContext:
    """Context passed to a caller-owned retrieval service factory."""

    capability_id: str
    config: Any
    tenant_id: str
    collection: str | None
    cases: tuple[RuntimeEvalCase, ...]
    degraded: bool = False


class RuntimeServiceFactory(Protocol):
    """Build a retrieval service for one candidate runtime evaluation branch."""

    def __call__(self, context: RuntimeServiceFactoryContext) -> Any | Awaitable[Any]: ...


FeatureTraceValidator = Callable[[str, Sequence[Any]], bool]
ProviderCallCounter = Callable[
    [RuntimeServiceFactoryContext, RetrievalServiceRequest, Any],
    int | None | Awaitable[int | None],
]
"""Return observed provider calls for one evaluated request.

Units are the provider invocations made by that request after cache handling.
The runtime reports the maximum observed count across evaluated requests.
"""


@dataclass(frozen=True)
class RuntimeFeatureEvalContext:
    """Explicit runtime candidate evaluation configuration."""

    capability_id: str
    config: Any
    tenant_id: str
    collection: str | None
    cases: Sequence[RuntimeEvalCase]
    service_factory: RuntimeServiceFactory
    thresholds: RuntimeMetricThresholds = field(default_factory=RuntimeMetricThresholds)
    degraded_service_factory: RuntimeServiceFactory | None = None
    feature_trace_validator: FeatureTraceValidator | None = None
    provider_call_counter: ProviderCallCounter | None = None
    eval_gate_binding: EvalGateBinding | None = None
    real_provider_validation: bool = False
    promotion_eligible: bool = False
    corpus_id: str = EXPLICIT_RUNTIME_CASES_CORPUS_ID
    corpus_revision: str | int | None = None
    corpus_dir: Path | str | None = None
    applied_migrations: Sequence[str] | None = None

    def normalized_cases(self) -> tuple[RuntimeEvalCase, ...]:
        cases = tuple(self.cases)
        if not cases:
            raise ValueError("Runtime feature evaluation requires at least one case")
        for case in cases:
            if not case.query.strip():
                raise ValueError("Runtime feature evaluation cases must include a query")
            if not case.relevance_judgments:
                raise ValueError(
                    "Runtime feature evaluation cases must include relevance judgments"
                )
        self.validate_corpus_binding_source()
        return cases

    def validate_corpus_binding_source(self) -> None:
        if self.corpus_revision is not None:
            _validate_corpus_revision(self.corpus_revision)
            return
        if self.corpus_dir is not None:
            return
        if self.corpus_id != EXPLICIT_RUNTIME_CASES_CORPUS_ID:
            raise ValueError(
                "Runtime feature evaluation for a named corpus requires "
                "corpus_revision or corpus_dir"
            )

    def corpus_revision_for_binding(
        self, cases: Sequence[RuntimeEvalCase] | None = None
    ) -> str | int | None:
        self.validate_corpus_binding_source()
        if self.corpus_revision is not None:
            return self.corpus_revision
        if self.corpus_dir is not None:
            return None
        return runtime_cases_revision(cases or self.normalized_cases())


def _validate_corpus_revision(value: str | int) -> None:
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise ValueError("corpus_revision must be a non-empty string")
    text = str(value).strip()
    if text.lower() in {"", "none", "null", "undefined"}:
        raise ValueError("corpus_revision must be a non-empty string")


def runtime_cases_revision(cases: Sequence[RuntimeEvalCase]) -> str:
    payload = {
        "cases": [
            {
                "query": case.query.strip(),
                "relevance_judgments": {
                    str(key): float(value)
                    for key, value in sorted(
                        case.relevance_judgments.items(), key=lambda item: str(item[0])
                    )
                },
            }
            for case in cases
        ]
    }
    return "runtime-cases:" + mapping_fingerprint(payload)


async def run_runtime_feature_eval(context: RuntimeFeatureEvalContext) -> MetricsPayload:
    """Run candidate and degraded runtime branches and return gate-ready metrics."""

    cases = context.normalized_cases()
    if context.promotion_eligible and not context.real_provider_validation:
        raise ValueError("Promotion-eligible runtime eval requires real provider validation")
    require_provider_call_metrics = bool(
        context.real_provider_validation or context.promotion_eligible
    )
    candidate = await _evaluate_service(
        context.service_factory,
        RuntimeServiceFactoryContext(
            capability_id=context.capability_id,
            config=context.config,
            tenant_id=context.tenant_id,
            collection=context.collection,
            cases=cases,
            degraded=False,
        ),
        provider_call_counter=context.provider_call_counter,
        require_provider_call_metrics=require_provider_call_metrics,
    )
    degraded_factory = context.degraded_service_factory or context.service_factory
    degraded = await _evaluate_service(
        degraded_factory,
        RuntimeServiceFactoryContext(
            capability_id=context.capability_id,
            config=context.config,
            tenant_id=context.tenant_id,
            collection=context.collection,
            cases=cases,
            degraded=True,
        ),
        provider_call_counter=context.provider_call_counter,
        require_provider_call_metrics=require_provider_call_metrics,
    )
    corpus_revision = context.corpus_revision_for_binding(cases)
    thresholds = context.thresholds
    feature_exercised = (
        context.feature_trace_validator(context.capability_id, candidate["results"])
        if context.feature_trace_validator is not None
        else _default_feature_trace_validator(context.capability_id, candidate["results"])
    )
    controlled_degradation_detected = _degradation_detected(
        candidate["metrics"],
        degraded["metrics"],
        threshold=thresholds.controlled_degradation_threshold,
    )
    latency_ok = (
        True
        if thresholds.max_p95_latency_ms is None
        else float(candidate["metrics"]["p95_latency_ms"]) <= thresholds.max_p95_latency_ms
    )
    passed = (
        float(candidate["metrics"]["ndcg@5"]) >= thresholds.min_ndcg
        and float(candidate["metrics"]["mrr"]) >= thresholds.min_mrr
        and float(candidate["metrics"]["recall@10"]) >= thresholds.min_recall
        and latency_ok
        and feature_exercised
        and controlled_degradation_detected
    )
    validation_tier = (
        "candidate_runtime_real_provider"
        if context.real_provider_validation
        else "candidate_runtime_synthetic"
    )
    provider_calls_counted = candidate["metrics"].get("provider_calls_counted") is True
    degraded_provider_calls_counted = degraded["metrics"].get("provider_calls_counted") is True
    degraded_metrics: dict[str, Any] = {
        "ndcg@5": float(degraded["metrics"]["ndcg@5"]),
        "mrr": float(degraded["metrics"]["mrr"]),
        "recall@10": float(degraded["metrics"]["recall@10"]),
        "p95_latency_ms": float(degraded["metrics"]["p95_latency_ms"]),
        "provider_calls_counted": degraded_provider_calls_counted,
    }
    if degraded_provider_calls_counted:
        degraded_metrics["provider_calls"] = int(degraded["metrics"]["provider_calls"])
    metrics: MetricsPayload = {
        "ndcg@5": float(candidate["metrics"]["ndcg@5"]),
        "mrr": float(candidate["metrics"]["mrr"]),
        "recall@10": float(candidate["metrics"]["recall@10"]),
        "document_count": int(candidate["metrics"]["document_count"]),
        "query_count": int(candidate["metrics"]["query_count"]),
        "p95_latency_ms": float(candidate["metrics"]["p95_latency_ms"]),
        "provider_calls_counted": provider_calls_counted,
        "degraded_metrics": degraded_metrics,
        "pass": passed,
        "corpus_version": context.corpus_id,
        "corpus_revision": str(corpus_revision) if corpus_revision is not None else "",
        "retriever": "canonical_retrieval_service",
        "evaluation_mode": "candidate_runtime",
        "validation_tier": validation_tier,
        "real_provider_validation": bool(context.real_provider_validation),
        "promotion_eligible": bool(context.promotion_eligible and context.real_provider_validation),
        "controlled_degradation_detected": controlled_degradation_detected,
        "feature_exercised": feature_exercised,
        "metric_thresholds": thresholds.to_dict(),
    }
    if provider_calls_counted:
        metrics["provider_calls"] = int(candidate["metrics"]["provider_calls"])
    return metrics


async def _evaluate_service(
    service_factory: RuntimeServiceFactory,
    context: RuntimeServiceFactoryContext,
    *,
    provider_call_counter: ProviderCallCounter | None = None,
    require_provider_call_metrics: bool = False,
) -> dict[str, Any]:
    service = await _maybe_await(service_factory(context))
    calculator = MetricsCalculator()
    results: list[Any] = []
    provider_call_counts: list[int] = []
    missing_provider_call_metrics = 0
    try:
        for case in context.cases:
            request = RetrievalServiceRequest(
                query=case.query,
                tenant_id=context.tenant_id,
                collection=context.collection,
                top_k=10,
            )
            response = await service.retrieve(request)
            results.append(response)
            provider_calls = await _observed_provider_calls(
                provider_call_counter, context, request, response
            )
            if provider_calls is None:
                missing_provider_call_metrics += 1
            else:
                provider_call_counts.append(provider_calls)
            retrieved_ids = [
                str(result.metadata.get("fixture_doc_id") or result.document_id)
                for result in response.results
            ]
            calculator.add_query(
                retrieved_ids,
                set(case.relevance_judgments),
                relevance_scores={
                    str(key): float(value) for key, value in case.relevance_judgments.items()
                },
                latency_ms=float(response.total_duration_ms),
            )
    finally:
        close = getattr(service, "close", None)
        if close is not None:
            await _maybe_await(close())
    if require_provider_call_metrics and missing_provider_call_metrics:
        raise ValueError(
            "Runtime feature evaluation requires provider-call metrics for every request"
        )
    computed = calculator.compute()
    metrics: dict[str, Any] = {
        "ndcg@5": computed.ndcg_at_5,
        "mrr": computed.mrr,
        "recall@10": computed.recall_at_10,
        "document_count": len(
            {doc_id for case in context.cases for doc_id in case.relevance_judgments}
        ),
        "query_count": computed.num_queries,
        "p95_latency_ms": _percentile(
            [float(result.total_duration_ms) for result in results],
            95,
        ),
        "provider_calls_counted": missing_provider_call_metrics == 0,
    }
    if missing_provider_call_metrics == 0:
        metrics["provider_calls"] = max(provider_call_counts, default=0)
    return {
        "metrics": metrics,
        "results": tuple(results),
    }


async def _observed_provider_calls(
    provider_call_counter: ProviderCallCounter | None,
    context: RuntimeServiceFactoryContext,
    request: RetrievalServiceRequest,
    response: Any,
) -> int | None:
    if provider_call_counter is not None:
        value = await _maybe_await(provider_call_counter(context, request, response))
        if value is not None:
            return _non_negative_int_metric(value, "provider_call_counter")
    return _explicit_response_provider_calls(response)


def _explicit_response_provider_calls(response: Any) -> int | None:
    metadata = getattr(response, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        return None
    if metadata.get("cache_hit") is True:
        return None
    explicit = _metadata_path(metadata, ("runtime_metrics", "provider_calls"))
    if explicit is not None:
        return _non_negative_int_metric(explicit, "runtime_metrics.provider_calls")
    return None


def _metadata_path(metadata: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = metadata
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _non_negative_int_metric(value: Any, metric_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Runtime provider-call metric must be numeric: {metric_name}")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"Runtime provider-call metric must be a non-negative integer: {metric_name}"
        ) from exc
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise ValueError(
            f"Runtime provider-call metric must be a non-negative integer: {metric_name}"
        )
    return int(numeric)


def _default_feature_trace_validator(capability_id: str, results: Sequence[Any]) -> bool:
    if not results:
        return False
    for result in results:
        metadata = getattr(result, "metadata", {}) or {}
        trace = metadata.get("trace", {})
        stages = set(trace.get("stages", ()))
        enhancement_status = trace.get("enhancement_status", {})
        if capability_id == "hyde":
            status = enhancement_status.get("hyde", {})
            if status.get("enabled") is not True or "hyde" not in stages:
                return False
        elif capability_id == "query_expansion":
            status = enhancement_status.get("query_expansion", {})
            if status.get("enabled") is not True or "query_expansion" not in stages:
                return False
        elif capability_id == "diversity_optimization":
            status = enhancement_status.get("diversity_optimization", {})
            if status.get("enabled") is not True or "diversity" not in stages:
                return False
        elif capability_id == "context_compression":
            status = enhancement_status.get("context_compression", {})
            if status.get("enabled") is not True or "context_compression" not in stages:
                return False
        elif capability_id == "batch_retrieval":
            if metadata.get("batch_retrieval", {}).get("enabled") is not True:
                return False
        else:
            return False
    return True


def _degradation_detected(
    baseline: Mapping[str, Any],
    degraded: Mapping[str, Any],
    *,
    threshold: float,
) -> bool:
    for key in ("ndcg@5", "mrr", "recall@10"):
        baseline_value = float(baseline[key])
        degraded_value = float(degraded[key])
        if degraded_value < baseline_value * (1.0 - threshold):
            return True
    return False


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await cast(Awaitable[Any], value)
    return value


def _percentile(values: list[float], percentile: int) -> float:
    sorted_values = sorted(values)
    if not sorted_values:
        return 0.0
    rank = (len(sorted_values) - 1) * percentile / 100
    lower = int(rank)
    upper = lower + 1
    if upper >= len(sorted_values):
        return sorted_values[-1]
    return sorted_values[lower] + (rank - lower) * (sorted_values[upper] - sorted_values[lower])


__all__ = [
    "RuntimeEvalCase",
    "RuntimeFeatureEvalContext",
    "EXPLICIT_RUNTIME_CASES_CORPUS_ID",
    "RuntimeMetricThresholds",
    "RuntimeServiceFactoryContext",
    "run_runtime_feature_eval",
    "runtime_cases_revision",
]
