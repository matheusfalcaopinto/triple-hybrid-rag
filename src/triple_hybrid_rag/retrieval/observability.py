"""
Observability Module

Comprehensive logging, metrics, and tracing for RAG pipeline.

Features:
- Structured logging with context
- Performance metrics collection
- Distributed tracing support
- Error tracking and alerting
"""

import functools
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast

logger = logging.getLogger(__name__)

_SECRET_RE = re.compile(r"(?i)(sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]{8,})")


def _hash_value(value: Any) -> str:
    return "sha256:" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _redact_scalar(value: Any) -> Any:
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = str(value)
    if _SECRET_RE.search(text):
        return "[redacted]"
    if "://" in text or "/" in text or len(text.split()) > 3:
        return _hash_value(text)
    return text


def _redact_payload(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text in {
                "raw_prompt",
                "document_text",
                "api_key",
                "source_uri",
                "absolute_path",
            }:
                redacted[key_text] = _hash_value(item)
            else:
                redacted[key_text] = _redact_payload(item)
        return redacted
    if isinstance(value, list):
        return [_redact_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_payload(item) for item in value)
    return _redact_scalar(value)


class MetricType(Enum):
    """Types of metrics."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    TIMER = "timer"


class ComponentType(Enum):
    """RAG pipeline components."""

    QUERY_ANALYSIS = "query_analysis"
    HYDE = "hyde"
    QUERY_EXPANSION = "query_expansion"
    EMBEDDING = "embedding"
    LEXICAL_SEARCH = "lexical_search"
    SEMANTIC_SEARCH = "semantic_search"
    GRAPH_SEARCH = "graph_search"
    SPLADE_SEARCH = "splade_search"
    FUSION = "fusion"
    RERANKING = "reranking"
    DIVERSITY = "diversity"
    COMPRESSION = "compression"
    TOTAL = "total"


@dataclass
class SpanContext:
    """Context for distributed tracing."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    start_time: float = 0.0
    end_time: float = 0.0
    component: ComponentType | None = None
    operation: str = ""
    tags: dict[str, Any] = field(default_factory=dict)
    logs: list[dict[str, Any]] = field(default_factory=list)
    error: Exception | None = None

    @property
    def duration_ms(self) -> float:
        if self.end_time and self.start_time:
            return (self.end_time - self.start_time) * 1000
        return 0.0


@dataclass
class MetricValue:
    """A metric data point."""

    name: str
    value: float
    metric_type: MetricType
    timestamp: float
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class PipelineMetrics:
    """Aggregated metrics for pipeline performance."""

    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0

    # Latency percentiles
    p50_latency_ms: float = 0.0
    p90_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0

    # Component breakdown
    component_latencies: dict[str, float] = field(default_factory=dict)

    # Quality metrics
    avg_results_count: float = 0.0
    cache_hit_rate: float = 0.0

    # Error rates
    error_rate: float = 0.0
    errors_by_type: dict[str, int] = field(default_factory=dict)


class MetricsCollector:
    """
    Collect and aggregate metrics from RAG pipeline.

    Thread-safe metrics collection with aggregation support.
    """

    def __init__(self, max_samples: int = 10000):
        self.max_samples = max_samples
        self._lock = threading.RLock()

        # Metric storage
        self._counters: dict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = defaultdict(list)
        self._timers: dict[str, list[float]] = defaultdict(list)

    def increment(
        self,
        name: str,
        value: int = 1,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Increment a counter."""
        key = self._make_key(name, tags)
        with self._lock:
            self._counters[key] += value

    def gauge(
        self,
        name: str,
        value: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Set a gauge value."""
        key = self._make_key(name, tags)
        with self._lock:
            self._gauges[key] = value

    def histogram(
        self,
        name: str,
        value: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a histogram value."""
        key = self._make_key(name, tags)
        with self._lock:
            samples = self._histograms[key]
            samples.append(value)
            if len(samples) > self.max_samples:
                self._histograms[key] = samples[-self.max_samples :]

    def timer(
        self,
        name: str,
        duration_ms: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a timer value."""
        key = self._make_key(name, tags)
        with self._lock:
            samples = self._timers[key]
            samples.append(duration_ms)
            if len(samples) > self.max_samples:
                self._timers[key] = samples[-self.max_samples :]

    @contextmanager
    def time_operation(
        self,
        name: str,
        tags: dict[str, str] | None = None,
    ):
        """Context manager to time an operation."""
        start = time.time()
        try:
            yield
        finally:
            duration_ms = (time.time() - start) * 1000
            self.timer(name, duration_ms, tags)

    def get_counter(self, name: str, tags: dict[str, str] | None = None) -> int:
        """Get counter value."""
        key = self._make_key(name, tags)
        with self._lock:
            return self._counters.get(key, 0)

    def get_gauge(self, name: str, tags: dict[str, str] | None = None) -> float:
        """Get gauge value."""
        key = self._make_key(name, tags)
        with self._lock:
            return self._gauges.get(key, 0.0)

    def get_percentile(
        self,
        name: str,
        percentile: float,
        tags: dict[str, str] | None = None,
    ) -> float:
        """Get histogram/timer percentile."""
        key = self._make_key(name, tags)
        with self._lock:
            samples = self._histograms.get(key) or self._timers.get(key) or []
            if not samples:
                return 0.0
            sorted_samples = sorted(samples)
            idx = int(len(sorted_samples) * percentile / 100)
            return sorted_samples[min(idx, len(sorted_samples) - 1)]

    def get_average(
        self,
        name: str,
        tags: dict[str, str] | None = None,
    ) -> float:
        """Get histogram/timer average."""
        key = self._make_key(name, tags)
        with self._lock:
            samples = self._histograms.get(key) or self._timers.get(key) or []
            return sum(samples) / len(samples) if samples else 0.0

    def get_all_metrics(self) -> dict[str, Any]:
        """Export all metrics."""
        with self._lock:
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histogram_counts": {k: len(v) for k, v in self._histograms.items()},
                "timer_counts": {k: len(v) for k, v in self._timers.items()},
            }

    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._timers.clear()

    def _make_key(self, name: str, tags: dict[str, str] | None) -> str:
        """Create metric key with tags."""
        if not tags:
            return name
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}[{tag_str}]"


class Tracer:
    """
    Distributed tracing for RAG pipeline.

    Creates spans for each component to track request flow.
    """

    _local = threading.local()

    def __init__(self, service_name: str = "triple-hybrid-rag"):
        self.service_name = service_name
        self._spans: dict[str, list[SpanContext]] = {}
        self._lock = threading.RLock()

    @contextmanager
    def trace(
        self,
        operation: str,
        component: ComponentType | None = None,
        tags: dict[str, Any] | None = None,
    ):
        """
        Context manager to create a trace span.

        Example:
            with tracer.trace("search", ComponentType.SEMANTIC_SEARCH) as span:
                results = search(query)
                span.tags["result_count"] = len(results)
        """
        span = self._start_span(operation, component, tags)
        try:
            yield span
        except Exception as e:
            span.error = e
            span.logs.append(
                {
                    "event": "error",
                    "message": str(e),
                    "timestamp": time.time(),
                }
            )
            raise
        finally:
            self._end_span(span)

    def start_trace(self) -> str:
        """Start a new trace and return trace_id."""
        trace_id = str(uuid.uuid4())[:16]
        self._local.trace_id = trace_id
        self._local.span_stack = []

        with self._lock:
            self._spans[trace_id] = []

        return trace_id

    def end_trace(self, trace_id: str | None = None) -> list[SpanContext]:
        """End trace and return all spans."""
        trace_id = trace_id or getattr(self._local, "trace_id", None)
        if not trace_id:
            return []

        with self._lock:
            spans = self._spans.pop(trace_id, [])

        # Clear local context
        self._local.trace_id = None
        self._local.span_stack = []

        return spans

    def get_current_trace_id(self) -> str | None:
        """Get current trace ID."""
        return getattr(self._local, "trace_id", None)

    def _start_span(
        self,
        operation: str,
        component: ComponentType | None,
        tags: dict[str, Any] | None,
    ) -> SpanContext:
        """Start a new span."""
        trace_id = getattr(self._local, "trace_id", None) or self.start_trace()
        span_stack = getattr(self._local, "span_stack", [])

        parent_span_id = span_stack[-1] if span_stack else None
        span_id = str(uuid.uuid4())[:8]

        span = SpanContext(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_time=time.time(),
            component=component,
            operation=operation,
            tags=tags or {},
        )

        # Push to stack
        self._local.span_stack = span_stack + [span_id]

        return span

    def _end_span(self, span: SpanContext) -> None:
        """End a span."""
        span.end_time = time.time()

        # Pop from stack
        span_stack = getattr(self._local, "span_stack", [])
        if span_stack and span_stack[-1] == span.span_id:
            self._local.span_stack = span_stack[:-1]

        # Store span
        with self._lock:
            if span.trace_id in self._spans:
                self._spans[span.trace_id].append(span)

        # Log span
        logger.debug(
            f"Span completed: {span.operation} "
            f"[{span.component.value if span.component else 'unknown'}] "
            f"duration={span.duration_ms:.2f}ms"
        )


class RAGObserver:
    """
    Unified observability for RAG pipeline.

    Combines metrics, tracing, and logging into a single interface.
    """

    def __init__(
        self,
        metrics: MetricsCollector | None = None,
        tracer: Tracer | None = None,
    ):
        self.metrics = metrics or MetricsCollector()
        self.tracer = tracer or Tracer()

    @contextmanager
    def observe(
        self,
        operation: str,
        component: ComponentType,
        tags: dict[str, Any] | None = None,
    ):
        """
        Observe an operation with metrics and tracing.

        Example:
            with observer.observe("search", ComponentType.SEMANTIC_SEARCH) as ctx:
                results = search(query)
                ctx['result_count'] = len(results)
        """
        context: dict[str, Any] = tags.copy() if tags else {}

        with self.tracer.trace(operation, component, context) as span:
            start = time.time()
            try:
                yield context

                # Record success
                self.metrics.increment(
                    f"rag.{component.value}.success",
                    tags={"operation": operation},
                )

            except Exception as e:
                # Record error
                self.metrics.increment(
                    f"rag.{component.value}.error",
                    tags={"operation": operation, "error_type": type(e).__name__},
                )
                raise

            finally:
                # Record latency
                duration_ms = (time.time() - start) * 1000
                self.metrics.timer(
                    f"rag.{component.value}.latency_ms",
                    duration_ms,
                    tags={"operation": operation},
                )

                # Update span with context
                span.tags.update(context)

    def observe_query(self, query: str) -> str:
        """Start observing a query, returns trace_id."""
        trace_id = self.tracer.start_trace()
        self.metrics.increment("rag.queries.total")

        logger.info(f"Query started [trace_id={trace_id}]: {query[:100]}...")
        return trace_id

    def complete_query(
        self,
        trace_id: str,
        success: bool = True,
        result_count: int = 0,
    ) -> list[SpanContext]:
        """Complete query observation."""
        spans = self.tracer.end_trace(trace_id)

        if success:
            self.metrics.increment("rag.queries.success")
        else:
            self.metrics.increment("rag.queries.failed")

        self.metrics.histogram("rag.queries.result_count", result_count)

        # Log summary
        total_duration = sum(s.duration_ms for s in spans)
        logger.info(
            f"Query completed [trace_id={trace_id}]: "
            f"success={success}, results={result_count}, "
            f"duration={total_duration:.2f}ms"
        )

        return spans

    def get_pipeline_metrics(self) -> PipelineMetrics:
        """Get aggregated pipeline metrics."""
        total = self.metrics.get_counter("rag.queries.total")
        success = self.metrics.get_counter("rag.queries.success")
        failed = self.metrics.get_counter("rag.queries.failed")

        return PipelineMetrics(
            total_queries=total,
            successful_queries=success,
            failed_queries=failed,
            p50_latency_ms=self.metrics.get_percentile("rag.total.latency_ms", 50),
            p90_latency_ms=self.metrics.get_percentile("rag.total.latency_ms", 90),
            p99_latency_ms=self.metrics.get_percentile("rag.total.latency_ms", 99),
            avg_latency_ms=self.metrics.get_average("rag.total.latency_ms"),
            avg_results_count=self.metrics.get_average("rag.queries.result_count"),
            error_rate=failed / total if total > 0 else 0.0,
        )


def traced(component: ComponentType, operation: str | None = None):
    """
    Decorator to trace a function.

    Example:
        @traced(ComponentType.SEMANTIC_SEARCH)
        def search(query: str) -> List[Result]:
            ...
    """

    def decorator(func: Callable) -> Callable:
        op_name = operation or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            observer = get_global_observer()
            with observer.observe(op_name, component):
                return func(*args, **kwargs)

        return wrapper

    return decorator


# Global observer instance
_global_observer: RAGObserver | None = None


def get_global_observer() -> RAGObserver:
    """Get or create global observer."""
    global _global_observer
    if _global_observer is None:
        _global_observer = RAGObserver()
    return _global_observer


def set_global_observer(observer: RAGObserver) -> None:
    """Set global observer."""
    global _global_observer
    _global_observer = observer


@dataclass(frozen=True)
class RetrievalObservabilityConfig:
    """Redacted retrieval trace export configuration."""

    enabled: bool = False
    sinks: tuple[str, ...] = ()
    service_name: str = "triple-hybrid-rag"
    environment: str = "local"
    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_timeout: float = 5.0
    langfuse_batch_size: int = 50
    langfuse_flush_at: int = 10
    langfuse_flush_interval: float = 1.0

    @property
    def active_sinks(self) -> tuple[str, ...]:
        return self.sinks if self.enabled else ()

    @classmethod
    def from_rag_config(cls, config: Any) -> "RetrievalObservabilityConfig":
        enabled = bool(getattr(config, "rag_retrieval_observability_export_enabled", False))
        raw_sinks = str(getattr(config, "rag_retrieval_observability_export_sinks", "") or "")
        sinks = tuple(
            sink.strip()
            for sink in raw_sinks.split(",")
            if sink.strip() in {"local", "otel", "langfuse", "prometheus"}
        )
        return cls(
            enabled=enabled,
            sinks=sinks,
            service_name=str(
                getattr(
                    config,
                    "rag_retrieval_observability_export_service_name",
                    "triple-hybrid-rag",
                )
            ),
            environment=str(
                getattr(config, "rag_retrieval_observability_export_environment", "local")
            ),
            langfuse_host=str(getattr(config, "langfuse_host", "") or ""),
            langfuse_public_key=str(getattr(config, "langfuse_public_key", "") or ""),
            langfuse_secret_key=str(getattr(config, "langfuse_secret_key", "") or ""),
            langfuse_timeout=float(getattr(config, "langfuse_timeout", 5.0)),
            langfuse_batch_size=int(getattr(config, "langfuse_batch_size", 50)),
            langfuse_flush_at=int(getattr(config, "langfuse_flush_at", 10)),
            langfuse_flush_interval=float(getattr(config, "langfuse_flush_interval", 1.0)),
        )


class LocalRetrievalObservabilitySink:
    name = "local"

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    async def export(self, payload: dict[str, Any]) -> None:
        self.payloads.append(_copy_payload(payload))


class OTelRetrievalObservabilitySink(LocalRetrievalObservabilitySink):
    name = "otel"

    def __init__(self, *, span_exporter: Any | None = None) -> None:
        super().__init__()
        self._span_exporter = span_exporter
        self._exported_spans: list[Any] = []

    async def export(self, payload: dict[str, Any]) -> None:
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
            from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        except ImportError as exc:
            raise RuntimeError(
                "OpenTelemetry SDK is not installed; install opentelemetry-sdk "
                "or inject an OTel retrieval sink with a span_exporter"
            ) from exc

        exporter = self._span_exporter or InMemorySpanExporter()
        provider = TracerProvider(resource=Resource.create(payload["resource"]))
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("triple_hybrid_rag.retrieval")
        root_attrs = _otel_attributes(
            {
                "trace_id": payload["trace_id"],
                "tenant_hash": payload["tenant_hash"],
                "query_hash": payload["query_hash"],
                "result_count": payload["result_count"],
                "refused": payload["refused"],
                "total_duration_ms": payload["total_duration_ms"],
            }
        )
        with tracer.start_as_current_span("retrieval.query", attributes=root_attrs):
            for span in payload["spans"]:
                with tracer.start_as_current_span(
                    str(span.get("name") or "retrieval.stage"),
                    attributes=_otel_attributes(span),
                ):
                    pass
        provider.force_flush()
        if hasattr(exporter, "get_finished_spans"):
            self._exported_spans = list(exporter.get_finished_spans())
        self.payloads.append(
            {
                "resourceSpans": [
                    {
                        "resource": payload["resource"],
                        "span_count": len(self._exported_spans) or len(payload["spans"]) + 1,
                    }
                ]
            }
        )


class LangfuseRetrievalObservabilitySink(LocalRetrievalObservabilitySink):
    name = "langfuse"

    def __init__(self, provider: Any) -> None:
        super().__init__()
        self.provider = provider

    @classmethod
    def from_config(
        cls, config: RetrievalObservabilityConfig
    ) -> "LangfuseRetrievalObservabilitySink":
        from triple_hybrid_rag.providers import (
            LangfuseObservabilityProvider,
            ProviderKind,
            _capabilities,
        )

        provider = LangfuseObservabilityProvider(
            host=config.langfuse_host,
            public_key=config.langfuse_public_key,
            secret_key=config.langfuse_secret_key,
            capabilities=_capabilities(
                "langfuse",
                ProviderKind.STORE,
                input_modalities=["query_trace", "span", "score", "feedback"],
                output_modalities=["redacted_trace", "langfuse_signal"],
                requires_network=True,
                requires_configuration=True,
                metadata={"backend": "langfuse", "network_scope": "external_or_local"},
            ),
            timeout=config.langfuse_timeout,
            batch_size=config.langfuse_batch_size,
            flush_at=config.langfuse_flush_at,
            flush_interval=config.langfuse_flush_interval,
            require_delivery_confirmation=True,
        )
        return cls(provider)

    async def export(self, payload: dict[str, Any]) -> None:
        langfuse_payload = {
            "trace_id": payload["trace_id"],
            "tenant_id": payload["tenant_hash"],
            "query": payload["query_hash"],
            "steps": [
                {
                    "step_id": f"retrieval-{index}",
                    "name": span.get("name"),
                    "status": "completed",
                    "duration_ms": span.get("duration_ms"),
                    "inputs": {"query_hash": payload["query_hash"]},
                    "outputs": {"result_count": payload["result_count"]},
                }
                for index, span in enumerate(payload["spans"])
            ],
            "metadata": {
                "retrieval_observability": True,
                "resource": payload["resource"],
                "trace_metadata": payload["metadata"],
                "refused": payload["refused"],
                "total_duration_ms": payload["total_duration_ms"],
            },
        }
        exported = await self.provider.record_trace_payload(langfuse_payload)
        if not exported:
            raise RuntimeError("Langfuse retrieval trace export failed")
        self.payloads.append(
            {
                "id": payload["trace_id"],
                "name": "retrieval",
                "metadata": payload["metadata"],
                "spans": payload["spans"],
            }
        )


class PrometheusRetrievalObservabilitySink(LocalRetrievalObservabilitySink):
    name = "prometheus"

    async def export(self, payload: dict[str, Any]) -> None:
        self.payloads.append(
            {
                "retrieval_queries_total": 1.0,
                "retrieval_results_total": float(payload["result_count"]),
                "retrieval_duration_ms": float(payload["total_duration_ms"]),
            }
        )


class RetrievalObservabilityExporter:
    """Exports redacted retrieval traces to local/fake sinks."""

    def __init__(
        self,
        config: RetrievalObservabilityConfig | None = None,
        *,
        sinks: list[Any] | None = None,
    ) -> None:
        self.config = config or RetrievalObservabilityConfig()
        self.sinks = (
            sinks
            if sinks is not None
            else [_make_retrieval_sink(name, self.config) for name in self.config.active_sinks]
        )
        self.exported_payloads: list[dict[str, Any]] = []
        self.export_errors: list[dict[str, str]] = []

    @classmethod
    def from_rag_config(cls, config: Any) -> "RetrievalObservabilityExporter":
        return cls(RetrievalObservabilityConfig.from_rag_config(config))

    async def export_retrieval_trace(
        self,
        *,
        trace_id: str,
        tenant_id: str,
        query: str,
        trace_metadata: dict[str, Any],
        result_count: int,
        refused: bool,
        total_duration_ms: float,
    ) -> dict[str, Any]:
        if not self.config.enabled or not self.sinks:
            return {"enabled": False, "reason": "disabled", "sinks": [], "exported": False}

        payload = _retrieval_payload(
            config=self.config,
            trace_id=trace_id,
            tenant_id=tenant_id,
            query=query,
            trace_metadata=trace_metadata,
            result_count=result_count,
            refused=refused,
            total_duration_ms=total_duration_ms,
        )
        exported_sinks: list[str] = []
        failed_sinks: list[str] = []
        for sink in self.sinks:
            sink_name = str(getattr(sink, "name", sink.__class__.__name__))
            try:
                await sink.export(payload)
                exported_sinks.append(sink_name)
            except Exception as exc:
                failed_sinks.append(sink_name)
                self.export_errors.append(
                    {
                        "sink": sink_name,
                        "error": _hash_sensitive(str(exc)),
                    }
                )
        local_exported = "local" in exported_sinks
        if exported_sinks:
            self.exported_payloads.append(payload)
        status = "exported"
        if failed_sinks and exported_sinks:
            status = "partial_export"
        elif failed_sinks:
            status = "export_failed"
        return {
            "enabled": True,
            "exported": bool(exported_sinks) and not failed_sinks,
            "status": status,
            "exported_sinks": exported_sinks,
            "failed_sinks": failed_sinks,
            "local_exported": local_exported,
            "error_count": len(self.export_errors),
        }


def _make_retrieval_sink(name: str, config: RetrievalObservabilityConfig | None = None) -> Any:
    if name == "local":
        return LocalRetrievalObservabilitySink()
    if name == "otel":
        return OTelRetrievalObservabilitySink()
    if name == "langfuse":
        if config is None:
            raise RuntimeError("Langfuse retrieval sink requires retrieval observability config")
        return LangfuseRetrievalObservabilitySink.from_config(config)
    if name == "prometheus":
        return PrometheusRetrievalObservabilitySink()
    raise KeyError(name)


def _otel_attributes(payload: Mapping[str, Any]) -> dict[str, str | bool | int | float]:
    attrs: dict[str, str | bool | int | float] = {}
    for key, value in payload.items():
        if isinstance(value, (str, bool, int, float)):
            attrs[str(key)] = value
        elif value is not None:
            attrs[str(key)] = json.dumps(value, sort_keys=True, default=str)
    return attrs


def _retrieval_payload(
    *,
    config: RetrievalObservabilityConfig,
    trace_id: str,
    tenant_id: str,
    query: str,
    trace_metadata: dict[str, Any],
    result_count: int,
    refused: bool,
    total_duration_ms: float,
) -> dict[str, Any]:
    stages = tuple(trace_metadata.get("stages") or ("planning",))
    timings = trace_metadata.get("timings_ms")
    return {
        "schema_version": "retrieval-observability/v1",
        "trace_id": trace_id,
        "resource": {
            "service.name": config.service_name,
            "deployment.environment": config.environment,
        },
        "tenant_hash": _hash_sensitive(tenant_id),
        "query_hash": _hash_sensitive(query),
        "result_count": int(result_count),
        "refused": bool(refused),
        "total_duration_ms": float(total_duration_ms),
        "spans": [
            {
                "name": str(stage),
                "duration_ms": float(timings.get(stage, 0.0)) if isinstance(timings, dict) else 0.0,
            }
            for stage in stages
        ],
        "metadata": _sanitize(trace_metadata),
    }


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if re.search(
                r"(prompt|document_text|api_key|token|secret|uri|url|path|tenant|collection|namespace|subject)",
                key_text,
                re.I,
            ):
                clean[key_text] = _hash_sensitive(json.dumps(item, sort_keys=True, default=str))
            else:
                clean[key_text] = _sanitize(item)
        return clean
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize(item) for item in value)
    if isinstance(value, str) and re.search(r"(bearer|sk-|https?://|/home/)", value, re.I):
        return _hash_sensitive(value)
    return value


def _hash_sensitive(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _copy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(json.dumps(payload, sort_keys=True, default=str)))
