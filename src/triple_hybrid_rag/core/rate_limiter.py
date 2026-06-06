"""
Rate limiter for provider and API requests.

Features:
- Backward-compatible blocking ``acquire()`` API for provider clients.
- Non-blocking decisions with deterministic 429-style metadata.
- Per-tenant, per-session, per-endpoint, per-provider, and per-IP buckets.
- Provider policies that model RPM and TPM limits without provider imports.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TypedDict

logger = logging.getLogger(__name__)

DEFAULT_TENANT_ID = "default"
DEFAULT_SUBJECT_ID = "anonymous"
DEFAULT_ACTION = "request"
DEFAULT_WINDOW_SECONDS = 60


@dataclass(frozen=True)
class RateLimitPolicy:
    """Rate limit policy for one provider or endpoint."""

    name: str = "default"
    rpm_limit: int = 100
    tpm_limit: int = 100_000
    window_seconds: int = DEFAULT_WINDOW_SECONDS

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero")
        if self.rpm_limit < 0 or self.tpm_limit < 0:
            raise ValueError("rate limit values must be non-negative")


@dataclass(frozen=True)
class RateLimitScope:
    """Dimensions that make a rate-limit bucket unique."""

    tenant_id: str = DEFAULT_TENANT_ID
    subject_id: str = DEFAULT_SUBJECT_ID
    session_id: str | None = None
    endpoint: str | None = None
    action: str | None = None
    provider: str | None = None
    ip_address: str | None = None


@dataclass(frozen=True)
class RateLimitDecision:
    """Deterministic result returned by non-blocking rate-limit checks."""

    is_allowed: bool
    status_code: int
    bucket_key: str
    limit: int
    remaining: int
    used: int
    reset_at: int
    retry_after: int
    headers: dict[str, str]
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def is_exceeded(self) -> bool:
        """Return whether this decision represents a rejected request."""
        return not self.is_allowed

    def to_response_metadata(self) -> dict[str, object]:
        """Return 429-style metadata suitable for HTTP responses or logs."""
        return {
            "status_code": self.status_code,
            "error": None if self.is_allowed else "rate_limit_exceeded",
            "bucket_key": self.bucket_key,
            "limit": self.limit,
            "remaining": self.remaining,
            "used": self.used,
            "reset_at": self.reset_at,
            "retry_after": self.retry_after,
            "headers": dict(self.headers),
            "metadata": dict(self.metadata),
        }


@dataclass
class _BucketState:
    used: int
    limit: int
    window_start: int
    window_seconds: int
    metadata: dict[str, object]

    @property
    def reset_at(self) -> int:
        return self.window_start + self.window_seconds


class _BucketCheck(TypedDict):
    bucket_key: str
    metric: str
    cost: int
    used: int
    projected: int
    limit: int
    window_start: int
    window_seconds: int
    reset_at: int
    is_allowed: bool


class RateLimiter:
    """
    Async rate limiter with scoped fixed-window buckets.

    Existing provider code can continue to call ``await acquire(tokens=...)``. New API or
    middleware callers can use ``check_rate_limit()`` to receive headers and deterministic
    metadata instead of sleeping or raising on limit exceedance.
    """

    PROVIDER_POLICIES: dict[str, RateLimitPolicy] = {
        "default": RateLimitPolicy(),
        "jina": RateLimitPolicy(name="jina", rpm_limit=60, tpm_limit=1_000_000),
        "jina_embeddings": RateLimitPolicy(
            name="jina_embeddings", rpm_limit=60, tpm_limit=1_000_000
        ),
        "jina_rerank": RateLimitPolicy(name="jina_rerank", rpm_limit=60, tpm_limit=500_000),
        "openai": RateLimitPolicy(name="openai", rpm_limit=500, tpm_limit=150_000),
    }

    def __init__(
        self,
        rpm_limit: int = 100,
        tpm_limit: int = 100_000,
        window_size: float = 60.0,
        *,
        default_policy: RateLimitPolicy | None = None,
        provider_policies: Mapping[str, RateLimitPolicy] | None = None,
    ) -> None:
        """
        Initialize rate limiter.

        Args:
            rpm_limit: Max requests per window for the backward-compatible default policy.
            tpm_limit: Max tokens per window for the backward-compatible default policy.
            window_size: Window size in seconds.
            default_policy: Optional full policy overriding legacy constructor values.
            provider_policies: Optional provider-specific policy overrides.
        """
        self.rpm_limit: int = rpm_limit
        self.tpm_limit: int = tpm_limit
        self.window_size: float = window_size
        self.default_policy: RateLimitPolicy = default_policy or RateLimitPolicy(
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            window_seconds=max(1, int(window_size)),
        )
        self.provider_policies: dict[str, RateLimitPolicy] = dict(self.PROVIDER_POLICIES)
        if provider_policies:
            self.provider_policies.update(
                {_normalize_dimension(provider): policy for provider, policy in provider_policies.items()}
            )

        self._buckets: dict[str, _BucketState] = {}
        self._last_request_time_by_bucket: dict[str, float] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    @classmethod
    def policy_for_provider(cls, provider: str | None) -> RateLimitPolicy:
        """Return a safe provider policy without importing provider SDKs."""
        if not provider:
            return cls.PROVIDER_POLICIES["default"]
        return cls.PROVIDER_POLICIES.get(_normalize_dimension(provider), cls.PROVIDER_POLICIES["default"])

    @classmethod
    def provider_policy(cls, provider: str | None) -> RateLimitPolicy:
        """Backward-compatible alias for retrieving provider policies."""
        return cls.policy_for_provider(provider)

    def bucket_key(
        self,
        scope: RateLimitScope | None = None,
        *,
        metric: str = "requests",
        window_start: int | None = None,
        window_seconds: int | None = None,
    ) -> str:
        """Build a deterministic bucket key matching the durable table dimensions."""
        resolved_scope = scope or RateLimitScope()
        resolved_window_seconds = window_seconds or self.default_policy.window_seconds
        resolved_window_start = (
            window_start
            if window_start is not None
            else _window_start(int(time.time()), resolved_window_seconds)
        )
        action = _action_id(resolved_scope, metric)
        subject = _subject_id(resolved_scope)
        return ":".join(
            [
                _normalize_dimension(resolved_scope.tenant_id or DEFAULT_TENANT_ID),
                subject,
                action,
                str(resolved_window_start),
                str(resolved_window_seconds),
            ]
        )

    async def check_rate_limit(
        self,
        *,
        tokens: int = 0,
        scope: RateLimitScope | None = None,
        policy: RateLimitPolicy | None = None,
        provider: str | None = None,
    ) -> RateLimitDecision:
        """
        Return a non-blocking rate-limit decision for a scoped request.

        Args:
            tokens: Estimated token cost for TPM checks.
            scope: Tenant/session/endpoint/provider/IP dimensions.
            policy: Explicit policy. Defaults to provider policy or constructor policy.
            provider: Optional provider shortcut when scope.provider is not set.

        Returns:
            Decision with HTTP-compatible headers and 429-style metadata.
        """
        if tokens < 0:
            raise ValueError("tokens must be non-negative")

        resolved_scope = scope or RateLimitScope(provider=provider)
        if provider and not resolved_scope.provider:
            resolved_scope = RateLimitScope(
                tenant_id=resolved_scope.tenant_id,
                subject_id=resolved_scope.subject_id,
                session_id=resolved_scope.session_id,
                endpoint=resolved_scope.endpoint,
                action=resolved_scope.action,
                provider=provider,
                ip_address=resolved_scope.ip_address,
            )
        resolved_policy = policy or self._policy_for_scope(resolved_scope)

        async with self._lock:
            now = int(time.time())
            window_start = _window_start(now, resolved_policy.window_seconds)
            request_check = self._peek_bucket(
                scope=resolved_scope,
                policy=resolved_policy,
                metric="requests",
                cost=1,
                now=now,
                window_start=window_start,
            )
            token_check = self._peek_bucket(
                scope=resolved_scope,
                policy=resolved_policy,
                metric="tokens",
                cost=tokens,
                now=now,
                window_start=window_start,
            )

            exceeded = [check for check in (request_check, token_check) if not check["is_allowed"]]
            if exceeded:
                return self._decision_from_check(exceeded[0], resolved_scope, resolved_policy)

            self._consume_bucket(request_check)
            if tokens > 0 and resolved_policy.tpm_limit > 0:
                self._consume_bucket(token_check)
            return self._decision_from_check(request_check, resolved_scope, resolved_policy)

    async def apply_rate_limit_headers(
        self,
        response: MutableMapping[str, str],
        decision: RateLimitDecision,
    ) -> None:
        """Apply rate-limit headers to a mutable response-header mapping."""
        target_headers = response
        for name, value in decision.headers.items():
            target_headers[name] = value

    async def acquire(
        self,
        tokens: int = 0,
        *,
        scope: RateLimitScope | None = None,
        policy: RateLimitPolicy | None = None,
        provider: str | None = None,
    ) -> None:
        """
        Block until permission is available for backward-compatible provider calls.

        Args:
            tokens: Estimated token cost of this request.
            scope: Optional scoped bucket dimensions.
            policy: Optional policy override.
            provider: Optional provider policy shortcut.
        """
        while True:
            decision = await self.check_rate_limit(
                tokens=tokens,
                scope=scope,
                policy=policy,
                provider=provider,
            )
            if decision.is_allowed:
                await self._smooth_bursts(decision.bucket_key)
                return

            logger.warning(
                "Rate limit reached (bucket=%s limit=%s used=%s). Sleeping %ss.",
                decision.bucket_key,
                decision.limit,
                decision.used,
                decision.retry_after,
            )
            await asyncio.sleep(max(float(decision.retry_after), 0.01))

    @property
    def usage(self) -> dict[str, int]:
        """Get aggregate usage stats for the default request and token buckets."""
        now = int(time.time())
        request_total = 0
        token_total = 0
        for key, bucket in list(self._buckets.items()):
            if bucket.reset_at <= now:
                del self._buckets[key]
                continue
            if "metric=requests" in key:
                request_total += bucket.used
            if "metric=tokens" in key:
                token_total += bucket.used
        return {
            "rpm": request_total,
            "tpm": token_total,
            "rpm_limit": self.rpm_limit,
            "tpm_limit": self.tpm_limit,
        }

    def _policy_for_scope(self, scope: RateLimitScope) -> RateLimitPolicy:
        if scope.provider:
            return self.provider_policies.get(_normalize_dimension(scope.provider), self.default_policy)
        return self.default_policy

    def _peek_bucket(
        self,
        *,
        scope: RateLimitScope,
        policy: RateLimitPolicy,
        metric: str,
        cost: int,
        now: int,
        window_start: int,
    ) -> _BucketCheck:
        limit = policy.rpm_limit if metric == "requests" else policy.tpm_limit
        key = self.bucket_key(
            scope,
            metric=metric,
            window_start=window_start,
            window_seconds=policy.window_seconds,
        )
        existing = self._buckets.get(key)
        used = 0 if existing is None or existing.reset_at <= now else existing.used
        projected = used + cost
        is_allowed = limit <= 0 or projected <= limit
        return {
            "bucket_key": key,
            "metric": metric,
            "cost": cost,
            "used": used,
            "projected": projected,
            "limit": limit,
            "window_start": window_start,
            "window_seconds": policy.window_seconds,
            "reset_at": window_start + policy.window_seconds,
            "is_allowed": is_allowed,
        }

    def _consume_bucket(self, check: _BucketCheck) -> None:
        key = check["bucket_key"]
        self._buckets[key] = _BucketState(
            used=check["projected"],
            limit=check["limit"],
            window_start=check["window_start"],
            window_seconds=check["window_seconds"],
            metadata={"metric": check["metric"]},
        )

    def _decision_from_check(
        self,
        check: _BucketCheck,
        scope: RateLimitScope,
        policy: RateLimitPolicy,
    ) -> RateLimitDecision:
        limit = check["limit"]
        used = check["projected"] if check["is_allowed"] else check["used"]
        remaining = max(limit - used, 0) if limit > 0 else 0
        reset_at = check["reset_at"]
        now = int(time.time())
        is_allowed = check["is_allowed"]
        retry_after = 0 if is_allowed else max(reset_at - now, 1)
        headers = {
            "X-RateLimit-Limit": str(limit),
            "X-RateLimit-Remaining": str(remaining),
            "X-RateLimit-Reset": str(reset_at),
            "X-RateLimit-Bucket": str(check["bucket_key"]),
        }
        if not is_allowed:
            headers["Retry-After"] = str(retry_after)
        return RateLimitDecision(
            is_allowed=is_allowed,
            status_code=200 if is_allowed else 429,
            bucket_key=str(check["bucket_key"]),
            limit=limit,
            remaining=remaining,
            used=used,
            reset_at=reset_at,
            retry_after=retry_after,
            headers=headers,
            metadata={
                "tenant_id": scope.tenant_id or DEFAULT_TENANT_ID,
                "subject_id": scope.subject_id or DEFAULT_SUBJECT_ID,
                "session_id": scope.session_id,
                "endpoint": scope.endpoint,
                "action": scope.action or DEFAULT_ACTION,
                "provider": scope.provider,
                "ip_address": scope.ip_address,
                "metric": check["metric"],
                "policy": policy.name,
                "window_seconds": policy.window_seconds,
            },
        )

    async def _smooth_bursts(self, bucket_key: str) -> None:
        min_gap = 1.0
        if self.rpm_limit > 0:
            min_gap = min(1.0, max(0.0, self.default_policy.window_seconds / max(self.rpm_limit, 1) / 2))
        if min_gap <= 0:
            return

        now = time.time()
        last_request_time = self._last_request_time_by_bucket.get(bucket_key, 0.0)
        sleep_time = min_gap - (now - last_request_time)
        if sleep_time > 0:
            await asyncio.sleep(sleep_time)
            now = time.time()
        self._last_request_time_by_bucket[bucket_key] = now


def _window_start(now: int, window_seconds: int) -> int:
    return now - (now % window_seconds)


def _subject_id(scope: RateLimitScope) -> str:
    parts = [f"subject={scope.subject_id or DEFAULT_SUBJECT_ID}"]
    if scope.session_id:
        parts.append(f"session={scope.session_id}")
    if scope.ip_address:
        parts.append(f"ip={scope.ip_address}")
    return "|".join(_normalize_dimension(part) for part in parts)


def _action_id(scope: RateLimitScope, metric: str) -> str:
    endpoint_or_action = scope.endpoint or scope.action or DEFAULT_ACTION
    parts = [f"action={endpoint_or_action}"]
    if scope.provider:
        parts.append(f"provider={scope.provider}")
    parts.append(f"metric={metric}")
    return "|".join(_normalize_dimension(part) for part in parts)


def _normalize_dimension(value: str) -> str:
    normalized = value.strip().lower().replace(" ", "_")
    for char in (":", "|", "/", "\\"):
        normalized = normalized.replace(char, "_")
    return normalized or "unknown"


def bucket_window_start_datetime(reset_at: int, window_seconds: int) -> datetime:
    """Return the durable table window_start datetime from a reset timestamp."""
    return datetime.fromtimestamp(reset_at - window_seconds, tz=UTC)
