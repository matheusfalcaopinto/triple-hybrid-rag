"""Hardened HTTP primitives for inference providers.

Supports:
- Circuit breaker protection for repeated provider failures
- Error taxonomy for retryable, fatal, and degraded responses
- Loopback and private-target guards for provider URLs
- Retry/backoff with jitter and SSE streaming helpers
"""

from __future__ import annotations

import asyncio
import ipaddress
import random
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast
from urllib.parse import urljoin, urlparse

import httpx

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]
Jitter = Callable[[float], float]


class CircuitState(str, Enum):
    """State of a provider circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class ErrorClass(str, Enum):
    """Provider error classification used by retry and fallback decisions."""

    SUCCESS = "success"
    RETRYABLE = "retryable"
    FATAL = "fatal"
    DEGRADED = "degraded"


class CircuitOpenError(httpx.HTTPError):
    """Raised when a request is blocked by an open circuit breaker."""


class UnsafeTargetError(httpx.HTTPError):
    """Raised when a provider URL resolves to a disallowed private target."""


@dataclass(frozen=True)
class ErrorClassification:
    """Classification result for a provider response or exception."""

    error_class: ErrorClass
    reason: str

    @property
    def retryable(self) -> bool:
        """Return whether the error is safe to retry."""

        return self.error_class == ErrorClass.RETRYABLE

    @property
    def fatal(self) -> bool:
        """Return whether the error should fail without retry."""

        return self.error_class == ErrorClass.FATAL

    @property
    def degraded(self) -> bool:
        """Return whether the response is usable but incomplete."""

        return self.error_class == ErrorClass.DEGRADED


class ErrorTaxonomy:
    """Classify inference HTTP responses and exceptions.

    Args:
        retryable_statuses: HTTP status codes that should be retried.
        fatal_statuses: HTTP status codes that should fail immediately.
    """

    def __init__(
        self,
        retryable_statuses: set[int] | None = None,
        fatal_statuses: set[int] | None = None,
    ) -> None:
        self.retryable_statuses: set[int] = retryable_statuses or {408, 429, 500, 502, 503, 504}
        self.fatal_statuses: set[int] = fatal_statuses or {400, 401, 403, 404}

    def classify_response(
        self,
        response: httpx.Response,
        *,
        expected_items: int | None = None,
        actual_items: int | None = None,
    ) -> ErrorClassification:
        """Classify a completed HTTP response.

        Args:
            response: HTTP response returned by the provider.
            expected_items: Optional expected response item count.
            actual_items: Optional actual response item count.

        Returns:
            Error classification for retry, fatal, or degraded handling.
        """

        if (
            expected_items is not None
            and actual_items is not None
            and actual_items < expected_items
        ):
            return ErrorClassification(ErrorClass.DEGRADED, "partial_response")
        if response.status_code in self.retryable_statuses:
            return ErrorClassification(ErrorClass.RETRYABLE, f"status_{response.status_code}")
        if response.status_code in self.fatal_statuses:
            return ErrorClassification(ErrorClass.FATAL, f"status_{response.status_code}")
        if response.status_code >= 500:
            return ErrorClassification(ErrorClass.RETRYABLE, f"status_{response.status_code}")
        if response.status_code >= 400:
            return ErrorClassification(ErrorClass.FATAL, f"status_{response.status_code}")
        return ErrorClassification(ErrorClass.SUCCESS, "ok")

    def classify_exception(self, exc: BaseException) -> ErrorClassification:
        """Classify an exception raised while calling a provider.

        Args:
            exc: Exception raised by httpx or client guards.

        Returns:
            Error classification for retry and circuit tracking.
        """

        if isinstance(exc, httpx.TimeoutException):
            return ErrorClassification(ErrorClass.RETRYABLE, "timeout")
        if isinstance(exc, httpx.HTTPStatusError):
            return self.classify_response(exc.response)
        if isinstance(exc, UnsafeTargetError):
            return ErrorClassification(ErrorClass.FATAL, "unsafe_target")
        if isinstance(exc, CircuitOpenError):
            return ErrorClassification(ErrorClass.RETRYABLE, "circuit_open")
        if isinstance(exc, httpx.TransportError):
            return ErrorClassification(ErrorClass.RETRYABLE, "transport_error")
        return ErrorClassification(ErrorClass.FATAL, "unexpected_error")


@dataclass
class CircuitBreaker:
    """Track provider failures and block requests while a circuit is open.

    Args:
        failure_threshold: Consecutive failures required to open the circuit.
        recovery_timeout: Seconds before an open circuit permits one half-open probe.
        clock: Injectable monotonic clock for deterministic tests.
    """

    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    clock: Clock = time.monotonic
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float | None = None

    def allow_request(self) -> bool:
        """Return whether a request may proceed through the circuit."""

        if self.state != CircuitState.OPEN:
            return True
        if self.opened_at is not None and self.clock() - self.opened_at >= self.recovery_timeout:
            self.state = CircuitState.HALF_OPEN
            return True
        return False

    def record_success(self) -> None:
        """Close the circuit and reset failure counters after a successful request."""

        self.state = CircuitState.CLOSED
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        """Increment failures and open the circuit at the configured threshold."""

        self.consecutive_failures += 1
        if (
            self.state == CircuitState.HALF_OPEN
            or self.consecutive_failures >= self.failure_threshold
        ):
            self.state = CircuitState.OPEN
            self.opened_at = self.clock()


@dataclass(frozen=True)
class InferenceClientMetrics:
    """Snapshot of inference client counters and latency percentiles."""

    request_count: int
    failure_count: int
    latency_p50: float
    latency_p99: float
    circuit_state: str


@dataclass
class _MetricsRecorder:
    request_count: int = 0
    failure_count: int = 0
    latencies: list[float] = field(default_factory=list)

    def record(self, latency: float, *, failed: bool) -> None:
        self.request_count += 1
        self.latencies.append(latency)
        if failed:
            self.failure_count += 1

    def snapshot(self, circuit_state: CircuitState) -> InferenceClientMetrics:
        if not self.latencies:
            return InferenceClientMetrics(
                request_count=self.request_count,
                failure_count=self.failure_count,
                latency_p50=0.0,
                latency_p99=0.0,
                circuit_state=circuit_state.value,
            )
        sorted_latencies = sorted(self.latencies)
        return InferenceClientMetrics(
            request_count=self.request_count,
            failure_count=self.failure_count,
            latency_p50=_percentile(sorted_latencies, 50),
            latency_p99=_percentile(sorted_latencies, 99),
            circuit_state=circuit_state.value,
        )


class InferenceClient:
    """HTTP client wrapper for inference endpoints.

    Args:
        base_url: Provider base URL.
        timeout: Default request timeout in seconds.
        verify: Whether TLS certificates should be verified.
        max_attempts: Total request attempts including the first try.
        circuit_breaker: Optional circuit breaker instance.
        taxonomy: Optional error taxonomy instance.
        operation_timeouts: Per-operation timeout overrides.
        allow_loopback: Whether localhost/loopback targets are allowed.
        allow_private: Whether non-loopback private/link-local targets are allowed.
        transport: Optional httpx transport for tests.
        clock: Injectable monotonic clock for metrics and circuit behavior.
        sleep: Injectable async sleep callable for deterministic tests.
        jitter: Injectable jitter function receiving the base delay.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        verify: bool = True,
        max_attempts: int = 3,
        circuit_breaker: CircuitBreaker | None = None,
        taxonomy: ErrorTaxonomy | None = None,
        operation_timeouts: Mapping[str, float] | None = None,
        allow_loopback: bool = True,
        allow_private: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        jitter: Jitter | None = None,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.timeout: float = timeout
        self.verify: bool = verify
        self.max_attempts: int = max(1, max_attempts)
        self.taxonomy: ErrorTaxonomy = taxonomy or ErrorTaxonomy()
        self.circuit_breaker: CircuitBreaker = circuit_breaker or CircuitBreaker(clock=clock)
        self.operation_timeouts: dict[str, float] = dict(operation_timeouts or {})
        self.allow_loopback: bool = allow_loopback
        self.allow_private: bool = allow_private
        self.clock: Clock = clock
        self.sleep: Sleep = sleep
        self.jitter: Jitter = jitter or _default_jitter
        self._has_injected_transport = transport is not None
        self._metrics: _MetricsRecorder = _MetricsRecorder()
        self._client: httpx.AsyncClient = httpx.AsyncClient(
            timeout=timeout,
            verify=verify,
            transport=transport,
        )

    @property
    def is_closed(self) -> bool:
        """Return whether the underlying HTTP client is closed."""

        return cast(bool, self._client.is_closed)

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""

        await self._client.aclose()

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        """Send a POST request through hardened inference handling."""

        return await self.request("POST", url, **kwargs)

    async def request(
        self,
        method: str,
        url: str,
        *,
        operation: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Send one inference request with guards, retries, and circuit tracking.

        Args:
            method: HTTP method.
            url: Absolute or base-relative URL.
            operation: Optional operation key for timeout overrides.
            **kwargs: Additional httpx request options.

        Returns:
            Successful HTTP response.

        Raises:
            httpx.HTTPError: For exhausted retryable failures, fatal responses, unsafe targets,
                or open circuits.
        """

        target_url = self._resolve_url(url)
        self._validate_target(target_url)
        last_exc: httpx.HTTPError | None = None

        for attempt in range(self.max_attempts):
            start = self.clock()
            if not self.circuit_breaker.allow_request():
                exc = CircuitOpenError("Inference circuit is open")
                self._metrics.record(0.0, failed=True)
                raise exc

            try:
                request_kwargs = dict(kwargs)
                if operation and "timeout" not in request_kwargs:
                    request_kwargs["timeout"] = self.operation_timeouts.get(operation, self.timeout)
                response = await self._client.request(method, target_url, **request_kwargs)
                classification = self.taxonomy.classify_response(response)
                if classification.retryable:
                    _ = response.raise_for_status()
                if classification.fatal:
                    _ = response.raise_for_status()
                self.circuit_breaker.record_success()
                self._metrics.record(self.clock() - start, failed=False)
                return response
            except httpx.HTTPError as exc:
                last_exc = exc
                classification = self.taxonomy.classify_exception(exc)
                self.circuit_breaker.record_failure()
                self._metrics.record(self.clock() - start, failed=True)
                if classification.fatal or attempt >= self.max_attempts - 1:
                    raise
                await self.sleep(self._retry_delay(attempt, exc))

        if last_exc is not None:
            raise last_exc
        raise httpx.HTTPError("Inference request failed without a captured exception")

    async def stream_sse(
        self,
        url: str,
        *,
        method: str = "GET",
        operation: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Yield data payloads from a server-sent events response.

        Args:
            url: Absolute or base-relative URL.
            method: HTTP method for the streaming request.
            operation: Optional operation key for timeout overrides.
            **kwargs: Additional httpx stream options.

        Yields:
            SSE ``data:`` payload strings, excluding ``[DONE]``.
        """

        target_url = self._resolve_url(url)
        self._validate_target(target_url)
        start = self.clock()
        if not self.circuit_breaker.allow_request():
            self._metrics.record(0.0, failed=True)
            raise CircuitOpenError("Inference circuit is open")
        request_kwargs = dict(kwargs)
        if operation and "timeout" not in request_kwargs:
            request_kwargs["timeout"] = self.operation_timeouts.get(operation, self.timeout)
        try:
            async with self._client.stream(method, target_url, **request_kwargs) as response:
                _ = response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line.removeprefix("data:").strip()
                    if payload == "[DONE]":
                        break
                    yield payload
            self.circuit_breaker.record_success()
            self._metrics.record(self.clock() - start, failed=False)
        except httpx.HTTPError:
            self.circuit_breaker.record_failure()
            self._metrics.record(self.clock() - start, failed=True)
            raise

    def metrics_snapshot(self) -> InferenceClientMetrics:
        """Return current request counters, latency percentiles, and circuit state."""

        return self._metrics.snapshot(self.circuit_breaker.state)

    def _resolve_url(self, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme and parsed.netloc:
            return url
        return urljoin(f"{self.base_url}/", url.lstrip("/"))

    def _validate_target(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise UnsafeTargetError(f"Unsafe inference URL: {url}")
        host = parsed.hostname.rstrip(".").lower()
        literal_addresses = _literal_host_addresses(host)
        if self._has_injected_transport and not literal_addresses and not _is_localhost_name(host):
            return
        for address in literal_addresses or _resolve_host_addresses(host):
            if address.is_loopback:
                if not self.allow_loopback:
                    raise UnsafeTargetError(f"Loopback inference target is not allowed: {host}")
                continue
            if _is_blocked_private_address(address) and not self.allow_private:
                raise UnsafeTargetError(f"Private inference target is not allowed: {host}")

    def _retry_delay(self, attempt: int, exc: httpx.HTTPError) -> float:
        if isinstance(exc, httpx.HTTPStatusError):
            retry_after = exc.response.headers.get("Retry-After")
            if retry_after:
                try:
                    return max(float(retry_after), 0.0)
                except ValueError:
                    pass
        base_delay: float = min(0.25 * float(2**attempt), 2.0)
        return float(base_delay + self.jitter(base_delay))


def _percentile(sorted_values: list[float], percentile: int) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    index = (len(sorted_values) - 1) * (percentile / 100)
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    if lower == upper:
        return sorted_values[lower]
    fraction = index - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def _default_jitter(delay: float) -> float:
    return random.uniform(0.0, delay / 4)


def _resolve_host_addresses(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    literal_addresses = _literal_host_addresses(host)
    if literal_addresses:
        return literal_addresses

    if _is_localhost_name(host):
        return [ipaddress.ip_address("127.0.0.1")]

    try:
        addr_info = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return []
    addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for info in addr_info:
        sockaddr = info[4]
        if not sockaddr:
            continue
        try:
            addresses.append(ipaddress.ip_address(str(sockaddr[0])))
        except ValueError:
            continue
    return addresses


def _literal_host_addresses(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        return []


def _is_localhost_name(host: str) -> bool:
    return host == "localhost" or host.endswith(".localhost")


def _is_blocked_private_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        address.is_private
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )
