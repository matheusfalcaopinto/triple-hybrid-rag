"""Tenant-scoped product API key service."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.user import ApiKey, User
from control_plane.schemas.api_key import ApiKeyCreateRequest, ApiKeyResponse

ALLOWED_API_KEY_SCOPES = frozenset(
    {
        "calls",
        "calls:read",
        "calls:write",
        "agents",
        "agents:read",
        "leads",
        "leads:read",
        "leads:write",
        "campaigns",
        "campaigns:read",
        "campaigns:write",
        "reports",
        "reports:read",
        "handoffs:read",
        "handoffs:write",
        "tools:execute",
        "admin",
    }
)

_RATE_LIMIT_WINDOW_TTL_SECONDS = 70
_RATE_LIMIT_SCRIPT = """
local count = redis.call("INCR", KEYS[1])
if redis.call("TTL", KEYS[1]) < 0 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
end
return count
"""


class ApiKeyError(RuntimeError):
    """Expected API key service error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AuthenticatedApiKey:
    """Validated tenant-scoped API key principal."""

    id: str
    establishment_id: str
    scopes: frozenset[str]
    rate_limit_per_minute: int


class ApiKeyRateLimiter:
    """Per-key fixed-window limiter with Redis for shared deployments."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url if redis_url is not None else settings.redis_url
        self._redis: Redis | None = None
        self._memory: dict[str, tuple[int, float]] = {}

    async def check(self, api_key: ApiKey, *, now: datetime) -> None:
        limit = api_key.rate_limit_per_minute
        if limit <= 0:
            raise ApiKeyError("rate_limit_exceeded", "API key rate limit exceeded")
        bucket = int(now.timestamp() // 60)
        key = f"api-key-rate:{api_key.id}:{bucket}"
        if self._redis_url:
            await self._check_redis(key, limit)
            return
        if not settings.is_development:
            raise ApiKeyError(
                "rate_limit_unavailable",
                "Redis is required for API key rate limiting outside development",
            )
        self._check_memory(key, limit)

    async def _check_redis(self, key: str, limit: int) -> None:
        if self._redis is None:
            self._redis = Redis.from_url(
                self._redis_url or "",
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
                health_check_interval=30,
                retry_on_timeout=False,
            )
        try:
            result = self._redis.eval(_RATE_LIMIT_SCRIPT, 1, key, _RATE_LIMIT_WINDOW_TTL_SECONDS)
            if inspect.isawaitable(result):
                result = await result
            count = int(result)
        except Exception as exc:
            if settings.is_development:
                self._check_memory(key, limit)
                return
            raise ApiKeyError("rate_limit_unavailable", "API key rate limiter unavailable") from exc
        if count > limit:
            raise ApiKeyError("rate_limit_exceeded", "API key rate limit exceeded")

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    def _check_memory(self, key: str, limit: int) -> None:
        now = time.monotonic()
        count, reset_at = self._memory.get(key, (0, now + 70))
        if reset_at <= now:
            count, reset_at = 0, now + 70
        count += 1
        self._memory[key] = (count, reset_at)
        if count > limit:
            raise ApiKeyError("rate_limit_exceeded", "API key rate limit exceeded")

    def reset_memory(self) -> None:
        self._memory.clear()


class ApiKeyService:
    """Create and manage hashed API keys."""

    async def list_keys(self, session: AsyncSession, *, establishment_id: str) -> list[ApiKeyResponse]:
        rows = (
            await session.execute(
                select(ApiKey)
                .where(ApiKey.establishment_id == establishment_id)
                .order_by(ApiKey.created_at.desc())
            )
        ).scalars().all()
        return [_api_key_response(row) for row in rows]

    async def get_key(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        api_key_id: str,
    ) -> ApiKeyResponse:
        api_key = await self._get_model(session, establishment_id=establishment_id, api_key_id=api_key_id)
        return _api_key_response(api_key)

    async def create_key(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        user: User,
        request: ApiKeyCreateRequest,
    ) -> tuple[ApiKeyResponse, str]:
        scopes = _normalize_scopes(request.scopes)
        secret = _generate_secret()
        api_key = ApiKey(
            id=f"ak_{uuid4().hex[:12]}",
            establishment_id=establishment_id,
            created_by_user_id=user.id,
            name=request.name,
            key_prefix=_prefix(secret),
            key_hash=_hash_secret(secret),
            status="active",
            rate_limit_per_minute=_rate_limit(request),
            scopes=scopes,
            expires_at=_expires_at(request),
        )
        session.add(api_key)
        await session.flush()
        return _api_key_response(api_key), secret

    async def toggle_key(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        api_key_id: str,
        enabled: bool,
    ) -> ApiKeyResponse:
        api_key = await self._get_model(session, establishment_id=establishment_id, api_key_id=api_key_id)
        if api_key.status == "revoked":
            raise ApiKeyError("api_key_revoked", "revoked API keys cannot be re-enabled")
        api_key.status = "active" if enabled else "disabled"
        await session.flush()
        return _api_key_response(api_key)

    async def revoke_key(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        api_key_id: str,
    ) -> None:
        api_key = await self._get_model(session, establishment_id=establishment_id, api_key_id=api_key_id)
        api_key.status = "revoked"
        api_key.revoked_at = datetime.now(UTC)
        await session.flush()

    async def rotate_key(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        api_key_id: str,
    ) -> tuple[ApiKeyResponse, str]:
        api_key = await self._get_model(session, establishment_id=establishment_id, api_key_id=api_key_id)
        if api_key.status == "revoked":
            raise ApiKeyError("api_key_revoked", "revoked API keys cannot be rotated")
        secret = _generate_secret()
        api_key.key_prefix = _prefix(secret)
        api_key.key_hash = _hash_secret(secret)
        api_key.status = "active"
        await session.flush()
        return _api_key_response(api_key), secret

    async def authenticate(
        self,
        session: AsyncSession,
        *,
        secret: str,
        required_scope: str,
    ) -> AuthenticatedApiKey:
        if not secret.startswith("ocp_"):
            raise ApiKeyError("api_key_invalid", "Invalid API key")

        expected_hash = _hash_secret(secret)
        rows = (
            await session.execute(select(ApiKey).where(ApiKey.key_prefix == _prefix(secret)))
        ).scalars().all()
        api_key = next(
            (row for row in rows if hmac.compare_digest(row.key_hash, expected_hash)),
            None,
        )
        if api_key is None:
            raise ApiKeyError("api_key_invalid", "Invalid API key")

        now = datetime.now(UTC)
        self._assert_usable(api_key, now=now)
        scopes = frozenset(_scopes(api_key.scopes))
        if not _scope_allows(scopes, required_scope):
            raise ApiKeyError("api_key_scope_forbidden", "API key scope is not allowed")

        await api_key_rate_limiter.check(api_key, now=now)
        api_key.last_used_at = now
        await session.flush()
        return AuthenticatedApiKey(
            id=api_key.id,
            establishment_id=api_key.establishment_id,
            scopes=scopes,
            rate_limit_per_minute=api_key.rate_limit_per_minute,
        )

    async def _get_model(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        api_key_id: str,
    ) -> ApiKey:
        api_key = await session.scalar(
            select(ApiKey).where(
                ApiKey.id == api_key_id,
                ApiKey.establishment_id == establishment_id,
            )
        )
        if api_key is None:
            raise ApiKeyError("api_key_not_found", "API key not found")
        return api_key

    def _assert_usable(self, api_key: ApiKey, *, now: datetime) -> None:
        if api_key.status in {"revoked", "disabled"}:
            raise ApiKeyError("api_key_inactive", "API key is not active")
        if api_key.status != "active":
            raise ApiKeyError("api_key_inactive", "API key is not active")
        if api_key.expires_at is not None and _aware_utc(api_key.expires_at) <= now:
            raise ApiKeyError("api_key_expired", "API key expired")


def _generate_secret() -> str:
    return f"ocp_{secrets.token_urlsafe(32)}"


def _prefix(secret: str) -> str:
    return secret[:12]


def _hash_secret(secret: str) -> str:
    pepper = settings.secret_key.get_secret_value().encode()
    digest = hmac.new(pepper, secret.encode(), hashlib.sha256).hexdigest()
    return f"hmac-sha256:{digest}"


def _normalize_scopes(scopes: list[str]) -> list[str]:
    selected = sorted({scope.strip() for scope in scopes if scope.strip()})
    invalid = [scope for scope in selected if scope not in ALLOWED_API_KEY_SCOPES]
    if invalid:
        raise ApiKeyError("invalid_scope", f"Invalid API key scopes: {', '.join(invalid)}")
    return selected


def _rate_limit(request: ApiKeyCreateRequest) -> int:
    return request.rate_limit_per_minute or request.rate_limit or 60


def _expires_at(request: ApiKeyCreateRequest) -> datetime | None:
    if request.expires_at is not None:
        return request.expires_at
    if request.expires_in_days is None:
        return None
    return datetime.now(UTC) + timedelta(days=request.expires_in_days)


def _scopes(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def _api_key_response(api_key: ApiKey) -> ApiKeyResponse:
    active = api_key.status == "active"
    return ApiKeyResponse(
        id=api_key.id,
        establishment_id=api_key.establishment_id,
        name=api_key.name,
        key_prefix=api_key.key_prefix,
        prefix=api_key.key_prefix,
        status=api_key.status,
        rate_limit_per_minute=api_key.rate_limit_per_minute,
        rate_limit=api_key.rate_limit_per_minute,
        scopes=_scopes(api_key.scopes),
        created_by_user_id=api_key.created_by_user_id,
        created_at=api_key.created_at,
        last_used_at=api_key.last_used_at,
        expires_at=api_key.expires_at,
        revoked_at=api_key.revoked_at,
        is_active=active,
    )


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _scope_allows(scopes: frozenset[str], required_scope: str) -> bool:
    if "admin" in scopes or required_scope in scopes:
        return True
    namespace = required_scope.split(":", 1)[0]
    return namespace in scopes


api_key_service: ApiKeyService = ApiKeyService()
api_key_rate_limiter = ApiKeyRateLimiter()
