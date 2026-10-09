"""Login abuse-control and password verification regressions."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from control_plane import app as app_module
from control_plane.api.routers import auth as auth_router
from control_plane.auth import jwt as jwt_module
from control_plane.auth.jwt import (
    DUMMY_PASSWORD_HASH,
    PasswordVerificationUnavailableError,
    get_password_hash,
    verify_password_async,
)
from control_plane.auth.login_limiter import (
    LoginRateLimiter,
    LoginRateLimitError,
    _login_keys_and_limits,
    login_rate_limiter,
)
from control_plane.auth.login_limiter import (
    time as login_limiter_time,
)
from control_plane.config import settings
from control_plane.db.models.user import User
from tests.redis_integration import RUN_REDIS_INTEGRATION, redis_container


@pytest.fixture(autouse=True)
def reset_login_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "redis_url", None)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 20)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 20)
    monkeypatch.setattr(settings, "login_memory_rate_limit_max_keys", 4096)
    login_rate_limiter.reset_memory()


@pytest.mark.asyncio
async def test_missing_user_still_runs_dummy_password_verification(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_verify(password: str, hashed_password: str) -> bool:
        calls.append((password, hashed_password))
        return False

    monkeypatch.setattr(auth_router, "verify_password_async", fake_verify)

    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "missing@example.com", "password": "wrong-password"},
    )

    assert response.status_code == 401
    assert calls == [("wrong-password", DUMMY_PASSWORD_HASH)]


@pytest.mark.asyncio
async def test_login_route_yields_while_password_verification_is_pending(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = User(
        id="user-login-yield",
        email="yield@example.com",
        hashed_password="unused",
        display_name="Yield User",
        is_active=True,
        is_superuser=False,
    )
    db_session.add(user)
    await db_session.flush()

    started = asyncio.Event()
    release = asyncio.Event()

    async def pending_verify(password: str, hashed_password: str) -> bool:
        started.set()
        await release.wait()
        return False

    monkeypatch.setattr(auth_router, "verify_password_async", pending_verify)

    login_task = asyncio.create_task(
        client.post(
            "/api/v1/auth/login",
            json={"email": "yield@example.com", "password": "wrong-password"},
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)

    progressed = False

    async def marker() -> None:
        nonlocal progressed
        await asyncio.sleep(0)
        progressed = True

    await asyncio.wait_for(marker(), timeout=1)
    assert progressed
    assert not login_task.done()

    release.set()
    response = await login_task
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_verify_password_async_runs_passlib_in_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread_id = threading.get_ident()
    verify_thread_ids: list[int] = []

    def fake_verify(password: str, hashed_password: str) -> bool:
        verify_thread_ids.append(threading.get_ident())
        return password == "secret" and hashed_password == "hash"

    monkeypatch.setattr(jwt_module.pwd_context, "verify", fake_verify)

    assert await verify_password_async("secret", "hash")
    assert verify_thread_ids
    assert verify_thread_ids[0] != loop_thread_id


@pytest.mark.asyncio
async def test_cancelled_password_verify_keeps_concurrency_permit_until_worker_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_password_verify_concurrency", 1)
    monkeypatch.setattr(settings, "login_password_verify_timeout_seconds", 0.05)
    started = threading.Event()
    release = threading.Event()

    def blocking_verify(password: str, hashed_password: str) -> bool:
        started.set()
        release.wait(timeout=1)
        return False

    monkeypatch.setattr(jwt_module.pwd_context, "verify", blocking_verify)
    first = asyncio.create_task(verify_password_async("first", "hash"))

    try:
        assert await asyncio.to_thread(started.wait, 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        with pytest.raises(PasswordVerificationUnavailableError):
            await verify_password_async("second", "hash")
    finally:
        release.set()

    assert await verify_password_async("third", "hash") is False


@pytest.mark.asyncio
async def test_login_source_ip_limit_does_not_trust_forwarded_for(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 2)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 20)
    monkeypatch.setattr(auth_router, "verify_password_async", _always_false)

    first = await client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": "198.51.100.10"},
        json={"email": "first@example.com", "password": "wrong-password"},
    )
    second = await client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": "198.51.100.11"},
        json={"email": "second@example.com", "password": "wrong-password"},
    )
    third = await client.post(
        "/api/v1/auth/login",
        headers={"X-Forwarded-For": "198.51.100.12"},
        json={"email": "third@example.com", "password": "wrong-password"},
    )

    assert first.status_code == 401
    assert second.status_code == 401
    assert third.status_code == 429
    assert third.json()["detail"]["code"] == "login_rate_limit_exceeded"
    assert third.headers["retry-after"] == "60"


@pytest.mark.asyncio
async def test_login_source_ip_limit_uses_forwarded_for_from_trusted_proxy(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 2)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 20)
    monkeypatch.setattr(auth_router, "verify_password_async", _always_false)

    proxy_ip = "192.0.2.10"
    transport = ASGITransport(
        app=ProxyHeadersMiddleware(test_app, trusted_hosts=[proxy_ip]),
        client=(proxy_ip, 54321),
    )

    async with AsyncClient(transport=transport, base_url="http://test") as proxied_client:
        first = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.10"},
            json={"email": "first-trusted-proxy@example.com", "password": "wrong-password"},
        )
        second = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.11"},
            json={"email": "second-trusted-proxy@example.com", "password": "wrong-password"},
        )
        third = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.12"},
            json={"email": "third-trusted-proxy@example.com", "password": "wrong-password"},
        )
        repeated_source = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.10"},
            json={"email": "repeat-trusted-proxy@example.com", "password": "wrong-password"},
        )

    assert first.status_code == 401
    assert second.status_code == 401
    assert third.status_code == 401
    assert repeated_source.status_code == 401


@pytest.mark.asyncio
async def test_login_source_ip_limit_ignores_forwarded_for_from_untrusted_peer(
    test_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 2)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 20)
    monkeypatch.setattr(auth_router, "verify_password_async", _always_false)

    transport = ASGITransport(
        app=ProxyHeadersMiddleware(test_app, trusted_hosts=["192.0.2.10"]),
        client=("192.0.2.99", 54321),
    )

    async with AsyncClient(transport=transport, base_url="http://test") as proxied_client:
        first = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.20"},
            json={"email": "first-untrusted-peer@example.com", "password": "wrong-password"},
        )
        second = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.21"},
            json={"email": "second-untrusted-peer@example.com", "password": "wrong-password"},
        )
        third = await proxied_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.22"},
            json={"email": "third-untrusted-peer@example.com", "password": "wrong-password"},
        )

    assert first.status_code == 401
    assert second.status_code == 401
    assert third.status_code == 429
    assert third.json()["detail"]["code"] == "login_rate_limit_exceeded"


@pytest.mark.asyncio
async def test_login_account_limit_normalizes_email(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 20)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 2)
    monkeypatch.setattr(auth_router, "verify_password_async", _always_false)

    first = await client.post(
        "/api/v1/auth/login",
        json={"email": "Limit@Example.com", "password": "wrong-password"},
    )
    second = await client.post(
        "/api/v1/auth/login",
        json={"email": " limit@example.com ", "password": "wrong-password"},
    )
    third = await client.post(
        "/api/v1/auth/login",
        json={"email": "LIMIT@example.com", "password": "wrong-password"},
    )

    assert first.status_code == 401
    assert second.status_code == 401
    assert third.status_code == 429
    assert third.json()["detail"]["code"] == "login_rate_limit_exceeded"


@pytest.mark.asyncio
async def test_login_rate_limiter_fails_closed_without_redis_outside_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "app_env", "production")
    limiter = login_rate_limiter
    limiter.reset_memory()

    with pytest.raises(LoginRateLimitError) as exc_info:
        await limiter.check(email="safe@example.com", source_ip="127.0.0.1")

    assert exc_info.value.code == "login_rate_limit_unavailable"


@pytest.mark.asyncio
async def test_login_rate_limiter_fails_closed_on_redis_outage_outside_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "app_env", "production")
    limiter = LoginRateLimiter(redis_url="redis://127.0.0.1:1/0")

    try:
        with pytest.raises(LoginRateLimitError) as exc_info:
            await limiter.check(email="safe@example.com", source_ip="127.0.0.1")
    finally:
        await limiter.close()

    assert exc_info.value.code == "login_rate_limit_unavailable"


def test_login_rate_limiter_keys_do_not_embed_account_or_ip() -> None:
    keys = _login_keys_and_limits(
        email="sensitive@example.com",
        source_ip="203.0.113.25",
        now=datetime(2026, 9, 7, 12, 0, tzinfo=UTC),
    )

    joined = " ".join(key for key, _limit in keys)
    assert "sensitive@example.com" not in joined
    assert "203.0.113.25" not in joined


@pytest.mark.asyncio
async def test_memory_login_limiter_prunes_expired_keys_before_capacity_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = LoginRateLimiter(redis_url=None)
    monkeypatch.setattr(settings, "login_memory_rate_limit_max_keys", 4)
    monkeypatch.setattr(login_limiter_time, "monotonic", lambda: 1_000.0)
    await limiter.check(email="first@example.com", source_ip="127.0.0.1")
    await limiter.check(email="second@example.com", source_ip="127.0.0.2")

    with pytest.raises(LoginRateLimitError) as exc_info:
        await limiter.check(email="third@example.com", source_ip="127.0.0.3")
    assert exc_info.value.code == "login_rate_limit_unavailable"

    monkeypatch.setattr(login_limiter_time, "monotonic", lambda: 2_000.0)
    await limiter.check(email="third@example.com", source_ip="127.0.0.3")


@pytest.mark.asyncio
async def test_memory_login_limiter_capacity_does_not_block_existing_live_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = LoginRateLimiter(redis_url=None)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 3)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 3)
    monkeypatch.setattr(settings, "login_memory_rate_limit_max_keys", 2)

    await limiter.check(email="existing@example.com", source_ip="127.0.0.1")
    await limiter.check(email="existing@example.com", source_ip="127.0.0.1")

    with pytest.raises(LoginRateLimitError) as exc_info:
        await limiter.check(email="new@example.com", source_ip="127.0.0.2")

    assert exc_info.value.code == "login_rate_limit_unavailable"


@pytest.mark.asyncio
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests",
)
async def test_redis_login_limiter_shares_account_quota_across_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 2)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 20)
    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)

    with redis_container(name_prefix="voice-agent-v5-redis-login-rate") as redis_url:
        limiter_a = LoginRateLimiter(redis_url=redis_url)
        limiter_b = LoginRateLimiter(redis_url=redis_url)
        try:
            await limiter_a.check(
                email="SharedQuota@example.com",
                source_ip="127.0.0.1",
                now=now,
            )
            await limiter_b.check(
                email=" sharedquota@example.com ",
                source_ip="127.0.0.2",
                now=now,
            )
            with pytest.raises(LoginRateLimitError) as exc_info:
                await limiter_a.check(
                    email="SHAREDQUOTA@example.com",
                    source_ip="127.0.0.3",
                    now=now,
                )
        finally:
            await limiter_a.close()
            await limiter_b.close()

    assert exc_info.value.code == "login_rate_limit_exceeded"


@pytest.mark.asyncio
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests",
)
async def test_redis_login_limiter_repairs_seeded_no_ttl_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_account", 5)
    monkeypatch.setattr(settings, "login_attempts_per_minute_by_ip", 20)
    now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)

    with redis_container(name_prefix="voice-agent-v5-redis-login-ttl") as redis_url:
        redis = Redis.from_url(redis_url, decode_responses=True)
        limiter = LoginRateLimiter(redis_url=redis_url)
        try:
            account_key = _login_keys_and_limits(
                email="ttl@example.com",
                source_ip="127.0.0.1",
                now=now,
            )[0][0]
            await redis.set(account_key, 1)
            assert await redis.ttl(account_key) == -1

            await limiter.check(email="ttl@example.com", source_ip="127.0.0.1", now=now)

            assert await redis.get(account_key) == "2"
            assert await redis.ttl(account_key) > 0
        finally:
            await limiter.close()
            await redis.aclose()


@pytest.mark.asyncio
async def test_valid_login_contract_remains_unchanged(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = User(
        id="user-valid-login",
        email="valid-login@example.com",
        hashed_password=get_password_hash("correct-password"),
        display_name="Valid User",
        is_active=True,
        is_superuser=False,
    )
    db_session.add(user)
    await db_session.flush()

    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "valid-login@example.com", "password": "correct-password"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["token_type"] == "bearer"
    assert payload["expires_in"] == settings.jwt_access_token_expire_minutes * 60
    assert payload["user"]["id"] == user.id


@pytest.mark.asyncio
async def test_lifespan_login_limiter_failure_still_runs_other_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def init_db() -> None:
        calls.append("init_db")

    async def close_db() -> None:
        calls.append("close_db")

    class Broker:
        async def start(self) -> None:
            calls.append("broker_start")

        async def stop(self) -> None:
            calls.append("broker_stop")

    class LoginLimiter:
        async def close(self) -> None:
            calls.append("login_limiter_close")
            raise RuntimeError("login limiter close failed")

    class ApiKeyLimiter:
        async def close(self) -> None:
            calls.append("api_key_limiter_close")

    monkeypatch.setattr(app_module, "_configuration_readiness_issues", lambda: [])
    monkeypatch.setattr(app_module, "init_db", init_db)
    monkeypatch.setattr(app_module, "close_db", close_db)
    monkeypatch.setattr(app_module, "event_broker", Broker())
    monkeypatch.setattr(app_module, "login_rate_limiter", LoginLimiter())
    monkeypatch.setattr(app_module, "api_key_rate_limiter", ApiKeyLimiter())

    with pytest.raises(RuntimeError, match="login limiter close failed"):
        async with app_module.lifespan(FastAPI()):
            calls.append("body")

    assert calls == [
        "init_db",
        "broker_start",
        "body",
        "login_limiter_close",
        "api_key_limiter_close",
        "broker_stop",
        "close_db",
    ]


async def _always_false(password: str, hashed_password: str) -> bool:
    return False
