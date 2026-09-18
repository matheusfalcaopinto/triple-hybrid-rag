"""
Dependency-free in-memory Prometheus metrics.

Exposes a thread-safe global registry with Counter, Gauge, and Histogram
metric types plus a Prometheus text-format renderer.

Usage:
    from triple_hybrid_rag.prometheus_metrics import (
        REGISTRY, counter, gauge, histogram, generate_latest,
    )

    counter("my_total", "Counts operations").inc()
    gauge("my_state", "Current state").set(1.0)
    histogram("my_latency", "Latency histogram").observe(0.123)

    print(generate_latest())
"""

from __future__ import annotations

import threading
import time
from typing import Any, cast

# ── Metric types ───────────────────────────────────────────────────────────────


class Counter:
    """Monotonically increasing counter."""

    def __init__(self, name: str, help_text: str) -> None:
        self.name = name
        self.help = help_text
        self._value: float = 0.0
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0) -> None:
        """Increment the counter by *amount*."""
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Gauge:
    """Gauge that can go up and down."""

    def __init__(self, name: str, help_text: str) -> None:
        self.name = name
        self.help = help_text
        self._value: float = 0.0
        self._lock = threading.Lock()

    def set(self, value: float) -> None:
        """Set the gauge to a specific value."""
        with self._lock:
            self._value = float(value)

    def inc(self, amount: float = 1.0) -> None:
        """Increment the gauge."""
        with self._lock:
            self._value += amount

    def dec(self, amount: float = 1.0) -> None:
        """Decrement the gauge."""
        with self._lock:
            self._value -= amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Histogram:
    """Histogram with configurable buckets."""

    _DEFAULT_BUCKETS = (
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
    )

    def __init__(
        self,
        name: str,
        help_text: str,
        buckets: tuple[float, ...] | None = None,
    ) -> None:
        self.name = name
        self.help = help_text
        self._buckets_tuple = tuple(sorted(buckets or self._DEFAULT_BUCKETS))
        self._bucket_counts: dict[float, int] = dict.fromkeys(self._buckets_tuple, 0)
        self._sum: float = 0.0
        self._count: int = 0
        self._lock = threading.Lock()

    def observe(self, value: float) -> None:
        """Record an observation."""
        with self._lock:
            self._sum += value
            self._count += 1
            for boundary in self._buckets_tuple:
                if value <= boundary:
                    self._bucket_counts[boundary] += 1

    @property
    def buckets(self) -> tuple[float, ...]:
        return self._buckets_tuple

    @property
    def bucket_values(self) -> dict[float, int]:
        with self._lock:
            return dict(self._bucket_counts)

    @property
    def sum_value(self) -> float:
        with self._lock:
            return self._sum

    @property
    def count(self) -> int:
        with self._lock:
            return self._count


# ── Global registry ────────────────────────────────────────────────────────────


class _Registry:
    """Thread-safe global metric registry."""

    def __init__(self) -> None:
        self._metrics: dict[str, Counter | Gauge | Histogram] = {}
        self._lock = threading.Lock()
        self._created_at: float = time.time()

    def register(self, metric: Counter | Gauge | Histogram) -> None:
        with self._lock:
            self._metrics[metric.name] = metric

    def get(self, name: str) -> Counter | Gauge | Histogram | None:
        with self._lock:
            return self._metrics.get(name)

    def counter(self, name: str, help_text: str) -> Counter:
        existing = self.get(name)
        if existing is not None and isinstance(existing, Counter):
            return existing
        metric = Counter(name, help_text)
        self.register(metric)
        return metric

    def gauge(self, name: str, help_text: str) -> Gauge:
        existing = self.get(name)
        if existing is not None and isinstance(existing, Gauge):
            return existing
        metric = Gauge(name, help_text)
        self.register(metric)
        return metric

    def histogram(
        self,
        name: str,
        help_text: str,
        buckets: tuple[float, ...] | None = None,
    ) -> Histogram:
        existing = self.get(name)
        if existing is not None and isinstance(existing, Histogram):
            return existing
        metric = Histogram(name, help_text, buckets)
        self.register(metric)
        return metric

    def render_prometheus(self) -> str:
        """Render all registered metrics in Prometheus text exposition format."""
        lines: list[str] = []
        with self._lock:
            metrics_sorted = sorted(self._metrics.items(), key=lambda kv: kv[0])
            for name, metric in metrics_sorted:
                lines.append(f"# HELP {name} {metric.help}")
                if isinstance(metric, Histogram):
                    lines.append(f"# TYPE {name} histogram")
                    bv = metric.bucket_values
                    for boundary in sorted(bv):
                        lines.append(f'{name}_bucket{{le="{boundary}"}} {bv[boundary]}')
                    lines.append(f'{name}_bucket{{le="+Inf"}} {metric.count}')
                    lines.append(f"{name}_sum {metric.sum_value}")
                    lines.append(f"{name}_count {metric.count}")
                elif isinstance(metric, Gauge):
                    lines.append(f"# TYPE {name} gauge")
                    lines.append(f"{name} {metric.value}")
                else:
                    # Counter
                    lines.append(f"# TYPE {name} counter")
                    lines.append(f"{name} {metric.value}")
        lines.append("")  # trailing newline
        return "\n".join(lines)

    def list_metrics(self) -> list[dict[str, Any]]:
        """List all registered metrics (for introspection)."""
        with self._lock:
            return [
                {
                    "name": m.name,
                    "type": type(m).__name__.lower(),
                    "help": m.help,
                }
                for m in self._metrics.values()
            ]

    def reset(self) -> None:
        """Clear all registered metrics (primarily for tests)."""
        with self._lock:
            self._metrics.clear()


# ── Module-level convenience API ────────────────────────────────────────────────


REGISTRY = _Registry()


def counter(name: str, help_text: str) -> Counter:
    """Get or create a Counter in the global registry."""
    return REGISTRY.counter(name, help_text)


def gauge(name: str, help_text: str) -> Gauge:
    """Get or create a Gauge in the global registry."""
    return REGISTRY.gauge(name, help_text)


def histogram(
    name: str,
    help_text: str,
    buckets: tuple[float, ...] | None = None,
) -> Histogram:
    """Get or create a Histogram in the global registry."""
    return REGISTRY.histogram(name, help_text, buckets)


def generate_latest() -> str:
    """Render all registered metrics to Prometheus text format."""
    return REGISTRY.render_prometheus()


# ── Pre-defined metrics for triple-hybrid-rag ──────────────────────────────────

# HTTP request count
TRIPLE_HYBRID_RAG_REQUESTS_TOTAL = counter(
    "triple_hybrid_rag_requests_total",
    "Total number of HTTP requests received by the dashboard backend.",
)

# Retrieval latency histogram (seconds)
TRIPLE_HYBRID_RAG_RETRIEVAL_LATENCY = histogram(
    "triple_hybrid_rag_retrieval_latency_seconds",
    "Retrieval operation latency in seconds.",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

# Cache hits counter
TRIPLE_HYBRID_RAG_CACHE_HITS_TOTAL = counter(
    "triple_hybrid_rag_cache_hits_total",
    "Total number of retrieval cache hits.",
)

# Cache misses counter
TRIPLE_HYBRID_RAG_CACHE_MISSES_TOTAL = counter(
    "triple_hybrid_rag_cache_misses_total",
    "Total number of retrieval cache misses.",
)

# Circuit breaker state gauge (0=closed, 1=half_open, 2=open)
TRIPLE_HYBRID_RAG_CIRCUIT_BREAKER_STATE = gauge(
    "triple_hybrid_rag_circuit_breaker_state",
    "Current circuit breaker state: 0=closed, 1=half_open, 2=open.",
)


# ── FastAPI integration ────────────────────────────────────────────────────────


def register_metrics(app: Any, *, enabled: bool = True) -> None:
    """Register /metrics endpoint and request-counting middleware on a FastAPI app.

    Adds when *enabled* is true:
    - A ``/metrics`` GET route returning Prometheus text exposition format.
    - A middleware that increments ``triple_hybrid_rag_requests_total`` on every
      request and observes completed request latency on ``/api/retrieve`` and
      ``/v1/query``. Streaming responses are excluded because receiving response
      headers does not mean generation has finished.
    """
    if not enabled:
        return

    import time

    from fastapi import Request, Response

    @app.middleware("http")
    async def _count_requests(request: Request, call_next: Any) -> Response:
        start = time.perf_counter()
        response = cast(Response, await call_next(request))
        TRIPLE_HYBRID_RAG_REQUESTS_TOTAL.inc()
        if request.url.path in {"/api/retrieve", "/v1/query"}:
            TRIPLE_HYBRID_RAG_RETRIEVAL_LATENCY.observe(time.perf_counter() - start)
        return response

    @app.get("/metrics", response_class=Response)
    async def _metrics():
        return Response(
            content=generate_latest(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
