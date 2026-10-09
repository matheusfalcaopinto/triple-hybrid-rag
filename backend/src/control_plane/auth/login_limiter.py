"""Login attempt limiter."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import time
from datetime import UTC, datetime

from redis.asyncio import Redis

from control_plane.config import settings

_RATE_LIMIT_WINDOW_SECONDS = 60
_RATE_LIMIT_WINDOW_TTL_SECONDS = 70
_RATE_LIMIT_SCRIPT = """
local exceeded = 0
for index, key in ipairs(KEYS) do
    local count = redis.call("INCR", key)
    if redis.call("TTL", key) < 0 then
        redis.call("EXPIRE", key, ARGV[1])
    end
    if count > tonumber(ARGV[index + 1]) then
        exceeded = 1
    end
end
return exceeded
"""


class LoginRateLimitError(RuntimeError):
    """Expected login limiter error."""

    def __init__(self, code: str, message: str, *, retry_after_seconds: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after_seconds = retry_after_seconds


class LoginRateLimiter:
    """Per-account and per-source login limiter.

    Redis is used whenever configured so horizontally scaled deployments share
    limits. Development may fall back to process memory; non-development fails
    closed when Redis is unavailable or not configured.
    """

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url if redis_url is not None else settings.redis_url
        self._redis: Redis | None = None
        self._memory: dict[str, tuple[int, float]] = {}

    async def check(
        self,
        *,
        email: str,
        source_ip: str,
        now: datetime | None = None,
    ) -> None:
        checked_at = now or datetime.now(UTC)
        keys_and_limits = _login_keys_and_limits(
            email=email,
            source_ip=source_ip,
            now=checked_at,
        )
        if self._redis_url:
            await self._check_redis(keys_and_limits)
            return
        if not settings.is_development:
            raise LoginRateLimitError(
                "login_rate_limit_unavailable",
                "Redis is required for login rate limiting outside development",
            )
        self._check_memory(keys_and_limits)

    async def _check_redis(self, keys_and_limits: list[tuple[str, int]]) -> None:
        if self._redis is None:
            self._redis = Redis.from_url(
                self._redis_url or "",
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
                health_check_interval=30,
                retry_on_timeout=False,
            )
        keys = [key for key, _limit in keys_and_limits]
        args = [_RATE_LIMIT_WINDOW_TTL_SECONDS, *(limit for _key, limit in keys_and_limits)]
        try:
            result = self._redis.eval(_RATE_LIMIT_SCRIPT, len(keys), *keys, *args)
            if inspect.isawaitable(result):
                result = await result
            exceeded = int(result) > 0
        except Exception as exc:
            if settings.is_development:
                self._check_memory(keys_and_limits)
                return
            raise LoginRateLimitError(
                "login_rate_limit_unavailable",
                "Login rate limiter unavailable",
            ) from exc
        if exceeded:
            raise LoginRateLimitError(
                "login_rate_limit_exceeded",
                "Too many login attempts",
                retry_after_seconds=_RATE_LIMIT_WINDOW_SECONDS,
            )

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    def _check_memory(self, keys_and_limits: list[tuple[str, int]]) -> None:
        now = time.monotonic()
        self._prune_memory(now)
        new_key_count = sum(1 for key, _limit in keys_and_limits if key not in self._memory)
        if len(self._memory) + new_key_count > settings.login_memory_rate_limit_max_keys:
            raise LoginRateLimitError(
                "login_rate_limit_unavailable",
                "Login rate limiter memory capacity exceeded",
            )
        exceeded = False
        for key, limit in keys_and_limits:
            count, reset_at = self._memory.get(key, (0, now + _RATE_LIMIT_WINDOW_TTL_SECONDS))
            if reset_at <= now:
                count, reset_at = 0, now + _RATE_LIMIT_WINDOW_TTL_SECONDS
            count += 1
            self._memory[key] = (count, reset_at)
            exceeded = exceeded or count > limit
        if exceeded:
            raise LoginRateLimitError(
                "login_rate_limit_exceeded",
                "Too many login attempts",
                retry_after_seconds=_RATE_LIMIT_WINDOW_SECONDS,
            )

    def _prune_memory(self, now: float) -> None:
        expired_keys = [key for key, (_count, reset_at) in self._memory.items() if reset_at <= now]
        for key in expired_keys:
            del self._memory[key]

    def reset_memory(self) -> None:
        self._memory.clear()


def _login_keys_and_limits(*, email: str, source_ip: str, now: datetime) -> list[tuple[str, int]]:
    bucket = int(now.timestamp() // _RATE_LIMIT_WINDOW_SECONDS)
    normalized_email = email.strip().casefold()
    normalized_ip = source_ip.strip() or "unknown"
    return [
        (
            f"login-rate:account:{_digest('account', normalized_email)}:{bucket}",
            settings.login_attempts_per_minute_by_account,
        ),
        (
            f"login-rate:source:{_digest('source', normalized_ip)}:{bucket}",
            settings.login_attempts_per_minute_by_ip,
        ),
    ]


def _digest(scope: str, value: str) -> str:
    key = settings.jwt_secret_key.get_secret_value().encode()
    payload = f"{scope}:{value}".encode()
    return hmac.new(key, payload, hashlib.sha256).hexdigest()[:32]


login_rate_limiter = LoginRateLimiter()
