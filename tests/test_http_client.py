"""Focused tests for hardened inference HTTP client primitives."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import httpx
import pytest


def _load_http_client_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[1] / "src" / "triple_hybrid_rag" / "core" / "http_client.py"
    )
    spec = importlib.util.spec_from_file_location("test_http_client_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_http_client_module = _load_http_client_module()
CircuitBreaker = vars(_http_client_module)["CircuitBreaker"]
CircuitOpenError = vars(_http_client_module)["CircuitOpenError"]
CircuitState = vars(_http_client_module)["CircuitState"]
ErrorClass = vars(_http_client_module)["ErrorClass"]
ErrorTaxonomy = vars(_http_client_module)["ErrorTaxonomy"]
InferenceClient = vars(_http_client_module)["InferenceClient"]
UnsafeTargetError = vars(_http_client_module)["UnsafeTargetError"]


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        self.now += 0.01
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_retryable_429_retries_with_backoff_before_success() -> None:
    calls = 0
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(429, request=request, headers={"Retry-After": "0.5"})
        return httpx.Response(200, request=request, json={"ok": True})

    client = InferenceClient(
        "https://provider.example/v1",
        transport=httpx.MockTransport(handler),
        sleep=sleep,
        jitter=lambda _delay: 0.0,
    )

    response = await client.post("/embeddings", json={"input": ["hello"]})

    assert response.status_code == 200
    assert calls == 3
    assert delays == [0.5, 0.5]
    metrics = client.metrics_snapshot()
    assert metrics.request_count == 3
    assert metrics.failure_count == 2
    assert metrics.circuit_state == "closed"
    await client.aclose()


@pytest.mark.asyncio
async def test_fatal_401_does_not_retry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, request=request, json={"error": "unauthorized"})

    client = InferenceClient("https://provider.example/v1", transport=httpx.MockTransport(handler))

    with pytest.raises(httpx.HTTPStatusError):
        await client.post("/rerank", json={"query": "q"})

    assert calls == 1
    assert client.metrics_snapshot().failure_count == 1
    await client.aclose()


def test_error_taxonomy_classifies_fatal_retryable_and_degraded() -> None:
    taxonomy = ErrorTaxonomy()
    request = httpx.Request("POST", "https://provider.example/v1/embeddings")

    assert (
        taxonomy.classify_response(httpx.Response(429, request=request)).error_class
        == ErrorClass.RETRYABLE
    )
    assert (
        taxonomy.classify_response(httpx.Response(503, request=request)).error_class
        == ErrorClass.RETRYABLE
    )
    assert (
        taxonomy.classify_exception(httpx.TimeoutException("slow")).error_class
        == ErrorClass.RETRYABLE
    )
    assert (
        taxonomy.classify_response(httpx.Response(401, request=request)).error_class
        == ErrorClass.FATAL
    )
    assert (
        taxonomy.classify_response(httpx.Response(403, request=request)).error_class
        == ErrorClass.FATAL
    )
    assert (
        taxonomy.classify_response(httpx.Response(404, request=request)).error_class
        == ErrorClass.FATAL
    )
    degraded = taxonomy.classify_response(
        httpx.Response(200, request=request),
        expected_items=3,
        actual_items=2,
    )
    assert degraded.error_class == ErrorClass.DEGRADED
    assert degraded.degraded


def test_circuit_breaker_opens_after_five_failures_and_half_opens_after_timeout() -> None:
    clock_value = 0.0

    def clock() -> float:
        return clock_value

    breaker = CircuitBreaker(clock=clock)

    for _ in range(4):
        breaker.record_failure()
        assert breaker.state == CircuitState.CLOSED
        assert breaker.allow_request()

    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    assert not breaker.allow_request()

    clock_value = 29.99
    assert not breaker.allow_request()
    clock_value = 30.0
    assert breaker.allow_request()
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED
    assert breaker.consecutive_failures == 0


@pytest.mark.asyncio
async def test_inference_client_blocks_when_circuit_is_open() -> None:
    breaker = CircuitBreaker()
    for _ in range(5):
        breaker.record_failure()
    client = InferenceClient(
        "https://provider.example/v1",
        circuit_breaker=breaker,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, request=request)),
    )

    with pytest.raises(CircuitOpenError):
        await client.post("/embeddings", json={"input": ["hello"]})

    assert client.metrics_snapshot().circuit_state == "open"
    await client.aclose()


@pytest.mark.asyncio
async def test_loopback_guard_allows_localhost_but_rejects_metadata_targets() -> None:
    local_client = InferenceClient(
        "http://localhost:11434",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, request=request)),
    )
    response = await local_client.post("/api/embeddings", json={"prompt": "hello"})
    assert response.status_code == 200
    await local_client.aclose()

    metadata_client = InferenceClient(
        "http://169.254.169.254",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, request=request)),
    )
    with pytest.raises(UnsafeTargetError):
        await metadata_client.post("/latest/meta-data")
    await metadata_client.aclose()


@pytest.mark.asyncio
async def test_operation_specific_timeout_is_applied() -> None:
    observed_timeout: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed_timeout.update(request.extensions.get("timeout", {}))
        return httpx.Response(200, request=request)

    client = InferenceClient(
        "https://provider.example/v1",
        timeout=10.0,
        operation_timeouts={"rerank": 2.5},
        transport=httpx.MockTransport(handler),
    )

    await client.post("/rerank", operation="rerank", json={"query": "q"})

    assert observed_timeout["connect"] == 2.5
    assert observed_timeout["read"] == 2.5
    await client.aclose()


@pytest.mark.asyncio
async def test_sse_streaming_yields_data_events_and_records_metrics() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = "event: token\ndata: first\n\ndata: second\n\ndata: [DONE]\n\n"
        return httpx.Response(200, request=request, text=content)

    client = InferenceClient("https://provider.example/v1", transport=httpx.MockTransport(handler))

    chunks = [chunk async for chunk in client.stream_sse("/chat/completions")]

    assert chunks == ["first", "second"]
    metrics = client.metrics_snapshot()
    assert metrics.request_count == 1
    assert metrics.failure_count == 0
    assert metrics.latency_p50 >= 0.0
    assert metrics.latency_p99 >= metrics.latency_p50
    await client.aclose()
