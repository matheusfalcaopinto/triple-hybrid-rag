"""Product API key endpoint tests."""

from __future__ import annotations

import asyncio
import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import control_plane.app as app_module
from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import ApiKey, EstablishmentUser, User
from control_plane.services.api_key_service import (
    ApiKeyError,
    ApiKeyRateLimiter,
    api_key_rate_limiter,
)
from tests import redis_integration
from tests.redis_integration import RUN_REDIS_INTEGRATION, redis_container


async def _seed_user(
    session: AsyncSession,
    *,
    user_id: str,
    establishment_id: str = "est-api-keys",
    role: str = "admin",
) -> None:
    establishment = Establishment(id=establishment_id, name="API Keys Clinic")
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="hash",
        display_name="Admin",
        default_establishment_id=establishment_id,
    )
    membership = EstablishmentUser(
        id=f"eu-{user_id}",
        establishment_id=establishment_id,
        user_id=user_id,
        role=role,
    )
    session.add_all([establishment, user, membership])
    await session.flush()


async def test_admin_creates_api_key_secret_once_and_hashes_storage(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    user_id: str,
) -> None:
    await _seed_user(db_session, user_id=user_id)

    response = await client.post(
        "/api/v1/api-keys",
        headers=auth_headers,
        json={
            "establishment_id": "est-api-keys",
            "name": "Dealer pipeline",
            "scopes": ["calls:read", "reports:read"],
            "rate_limit_per_minute": 120,
            "expires_in_days": 30,
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["secret"].startswith("ocp_")
    assert payload["key"] == payload["secret"]
    assert payload["prefix"] == payload["key_prefix"] == payload["secret"][:12]
    assert payload["rate_limit"] == 120
    assert payload["is_active"] is True
    assert "key_hash" not in payload

    stored = await db_session.scalar(select(ApiKey).where(ApiKey.id == payload["id"]))
    assert stored is not None
    assert stored.key_hash.startswith("hmac-sha256:")
    assert stored.key_hash != payload["secret"]
    assert stored.key_prefix == payload["secret"][:12]

    listed = await client.get(
        "/api/v1/api-keys",
        headers=auth_headers,
        params={"establishment_id": "est-api-keys"},
    )
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == payload["id"]
    assert "secret" not in listed.json()[0]
    assert "key_hash" not in listed.json()[0]


async def test_api_key_scope_validation_and_admin_only(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    user_id: str,
) -> None:
    await _seed_user(db_session, user_id=user_id, role="operator")

    forbidden = await client.post(
        "/api/v1/api-keys",
        headers=auth_headers,
        json={"establishment_id": "est-api-keys", "name": "Nope", "scopes": ["calls:read"]},
    )
    assert forbidden.status_code == 403

    await db_session.rollback()
    await _seed_user(db_session, user_id=user_id, role="admin")
    invalid = await client.post(
        "/api/v1/api-keys",
        headers=auth_headers,
        json={"establishment_id": "est-api-keys", "name": "Nope", "scopes": ["provider_secret"]},
    )
    assert invalid.status_code == 422
    assert invalid.json()["detail"]["code"] == "invalid_scope"


async def test_api_key_toggle_revoke_rotate_and_tenant_scope(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    user_id: str,
) -> None:
    await _seed_user(db_session, user_id=user_id, establishment_id="est-a")
    db_session.add(Establishment(id="est-b", name="Other Tenant"))
    await db_session.flush()

    created = await client.post(
        "/api/v1/api-keys",
        headers=auth_headers,
        json={
            "establishment_id": "est-a",
            "name": "Ops",
            "scopes": ["tools:execute"],
            "expires_at": (datetime.now(UTC) + timedelta(days=10)).isoformat(),
        },
    )
    assert created.status_code == 201
    key_id = created.json()["id"]
    original_secret = created.json()["secret"]

    wrong_tenant = await client.get(
        f"/api/v1/api-keys/{key_id}",
        headers=auth_headers,
        params={"establishment_id": "est-b"},
    )
    assert wrong_tenant.status_code == 403

    disabled = await client.patch(
        f"/api/v1/api-keys/{key_id}",
        headers=auth_headers,
        params={"establishment_id": "est-a"},
        json={"enabled": False},
    )
    assert disabled.status_code == 200
    assert disabled.json()["status"] == "disabled"
    assert disabled.json()["is_active"] is False

    rotated = await client.post(
        f"/api/v1/api-keys/{key_id}/rotate",
        headers=auth_headers,
        params={"establishment_id": "est-a"},
    )
    assert rotated.status_code == 200
    assert rotated.json()["secret"] != original_secret
    assert rotated.json()["status"] == "active"

    revoked = await client.post(
        f"/api/v1/api-keys/{key_id}/revoke",
        headers=auth_headers,
        params={"establishment_id": "est-a"},
    )
    assert revoked.status_code == 200

    rotate_revoked = await client.post(
        f"/api/v1/api-keys/{key_id}/rotate",
        headers=auth_headers,
        params={"establishment_id": "est-a"},
    )
    assert rotate_revoked.status_code == 409


async def _create_api_key(
    client: AsyncClient,
    *,
    auth_headers: dict[str, str],
    establishment_id: str,
    scopes: list[str],
    rate_limit_per_minute: int = 60,
) -> dict:
    response = await client.post(
        "/api/v1/api-keys",
        headers=auth_headers,
        json={
            "establishment_id": establishment_id,
            "name": "External product API",
            "scopes": scopes,
            "rate_limit_per_minute": rate_limit_per_minute,
        },
    )
    assert response.status_code == 201
    return response.json()


def _call(call_id: str, establishment_id: str) -> Call:
    return Call(
        id=call_id,
        establishment_id=establishment_id,
        product_call_id=f"pc_{call_id}",
        engine_call_id=f"eng_{call_id}",
        provider="fake",
        channel="pstn",
        direction="inbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        status="completed",
        started_at=datetime.now(UTC),
        duration_seconds=42,
    )


async def test_external_api_key_accepts_both_headers_scopes_tenant_and_last_used(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    user_id: str,
) -> None:
    api_key_rate_limiter.reset_memory()
    await _seed_user(db_session, user_id=user_id, establishment_id="est-external")
    db_session.add_all(
        [
            Establishment(id="est-other", name="Other Tenant"),
            _call("call-visible", "est-external"),
            _call("call-hidden", "est-other"),
        ]
    )
    await db_session.flush()
    created = await _create_api_key(
        client,
        auth_headers=auth_headers,
        establishment_id="est-external",
        scopes=["calls:read", "reports:read"],
    )

    calls = await client.get(
        "/api/v1/external/calls",
        headers={"X-API-Key": created["secret"]},
    )
    assert calls.status_code == 200
    payload = calls.json()
    assert payload["total"] == 1
    assert [item["call_id"] for item in payload["items"]] == ["call-visible"]
    assert payload["items"][0]["establishment_id"] == "est-external"

    report = await client.get(
        "/api/v1/external/reports/operational",
        headers={"Authorization": f"Bearer {created['secret']}"},
    )
    assert report.status_code == 200
    assert report.json()["by_provider"] == {"fake": 1}

    stored = await db_session.scalar(select(ApiKey).where(ApiKey.id == created["id"]))
    assert stored is not None
    assert stored.last_used_at is not None


async def test_external_api_key_rejects_invalid_revoked_expired_and_missing_scope(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    user_id: str,
) -> None:
    api_key_rate_limiter.reset_memory()
    await _seed_user(db_session, user_id=user_id, establishment_id="est-external-deny")
    created = await _create_api_key(
        client,
        auth_headers=auth_headers,
        establishment_id="est-external-deny",
        scopes=["calls:read"],
    )

    invalid = await client.get(
        "/api/v1/external/calls",
        headers={"X-API-Key": f"{created['secret']}wrong"},
    )
    assert invalid.status_code == 401
    assert invalid.json()["detail"]["code"] == "api_key_invalid"

    missing_scope = await client.get(
        "/api/v1/external/reports/operational",
        headers={"X-API-Key": created["secret"]},
    )
    assert missing_scope.status_code == 403
    assert missing_scope.json()["detail"]["code"] == "api_key_scope_forbidden"

    expired_created = await _create_api_key(
        client,
        auth_headers=auth_headers,
        establishment_id="est-external-deny",
        scopes=["calls:read"],
    )
    expired = await db_session.scalar(select(ApiKey).where(ApiKey.id == expired_created["id"]))
    assert expired is not None
    expired.expires_at = datetime.now(UTC) - timedelta(minutes=1)
    await db_session.flush()

    expired_response = await client.get(
        "/api/v1/external/calls",
        headers={"X-API-Key": expired_created["secret"]},
    )
    assert expired_response.status_code == 401
    assert expired_response.json()["detail"]["code"] == "api_key_expired"

    revoked = await client.post(
        f"/api/v1/api-keys/{created['id']}/revoke",
        headers=auth_headers,
        params={"establishment_id": "est-external-deny"},
    )
    assert revoked.status_code == 200

    revoked_response = await client.get(
        "/api/v1/external/calls",
        headers={"X-API-Key": created["secret"]},
    )
    assert revoked_response.status_code == 401
    assert revoked_response.json()["detail"]["code"] == "api_key_inactive"


async def test_external_api_key_enforces_rate_limit(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    user_id: str,
) -> None:
    api_key_rate_limiter.reset_memory()
    await _seed_user(db_session, user_id=user_id, establishment_id="est-rate-limit")
    created = await _create_api_key(
        client,
        auth_headers=auth_headers,
        establishment_id="est-rate-limit",
        scopes=["calls:read"],
        rate_limit_per_minute=1,
    )

    first = await client.get(
        "/api/v1/external/calls",
        headers={"X-API-Key": created["secret"]},
    )
    assert first.status_code == 200

    second = await client.get(
        "/api/v1/external/calls",
        headers={"X-API-Key": created["secret"]},
    )
    assert second.status_code == 429
    assert second.json()["detail"]["code"] == "rate_limit_exceeded"


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests",
)
async def test_redis_api_key_rate_limiter_shares_quota_across_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("control_plane.services.api_key_service.settings.app_env", "staging")
    first_key = ApiKey(id="ak_rate_shared", rate_limit_per_minute=2)
    second_key = ApiKey(id="ak_rate_isolated", rate_limit_per_minute=2)
    now = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)

    with redis_container(name_prefix="voice-agent-v5-redis-api-key") as redis_url:
        limiter_a = ApiKeyRateLimiter(redis_url=redis_url)
        limiter_b = ApiKeyRateLimiter(redis_url=redis_url)
        try:
            await limiter_a.check(first_key, now=now)
            await limiter_b.check(first_key, now=now)
            with pytest.raises(ApiKeyError) as exc_info:
                await limiter_a.check(first_key, now=now)

            await limiter_b.check(second_key, now=now)
        finally:
            await limiter_a.close()
            await limiter_b.close()

    assert exc_info.value.code == "rate_limit_exceeded"


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests",
)
async def test_redis_api_key_rate_limiter_repairs_seeded_no_ttl_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("control_plane.services.api_key_service.settings.app_env", "staging")
    api_key = ApiKey(id="ak_rate_seeded_no_ttl", rate_limit_per_minute=3)
    now = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)
    key = f"api-key-rate:{api_key.id}:{int(now.timestamp() // 60)}"

    with redis_container(name_prefix="voice-agent-v5-redis-api-key") as redis_url:
        redis = Redis.from_url(redis_url, decode_responses=True)
        limiter = ApiKeyRateLimiter(redis_url=redis_url)
        try:
            await redis.set(key, 1)
            assert await redis.ttl(key) == -1

            await limiter.check(api_key, now=now)

            assert await redis.get(key) == "2"
            ttl = await redis.ttl(key)
            assert 0 < ttl <= 70
        finally:
            await limiter.close()
            await redis.aclose()


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests",
)
async def test_redis_api_key_rate_limiter_concurrent_shared_quota_is_atomic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("control_plane.services.api_key_service.settings.app_env", "staging")
    api_key = ApiKey(id="ak_rate_concurrent", rate_limit_per_minute=5)
    now = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)

    with redis_container(name_prefix="voice-agent-v5-redis-api-key") as redis_url:
        limiters = [ApiKeyRateLimiter(redis_url=redis_url) for _ in range(8)]
        try:
            results = await asyncio.gather(
                *(limiter.check(api_key, now=now) for limiter in limiters),
                return_exceptions=True,
            )
        finally:
            for limiter in limiters:
                await limiter.close()

    successes = sum(result is None for result in results)
    exceeded = [
        result
        for result in results
        if isinstance(result, ApiKeyError) and result.code == "rate_limit_exceeded"
    ]
    assert successes == 5
    assert len(exceeded) == 3


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REDIS_INTEGRATION,
    reason="set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests",
)
async def test_redis_api_key_rate_limiter_outage_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("control_plane.services.api_key_service.settings.app_env", "staging")
    limiter = ApiKeyRateLimiter(redis_url="redis://127.0.0.1:1/0")
    api_key = ApiKey(id="ak_rate_outage", rate_limit_per_minute=10)

    try:
        with pytest.raises(ApiKeyError) as exc_info:
            await limiter.check(api_key, now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC))
    finally:
        await limiter.close()

    assert exc_info.value.code == "rate_limit_unavailable"


def test_redis_container_cleans_exact_name_when_run_reports_failure_after_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name_prefix = "voice-agent-v5-redis-cleanup-test"
    generated_name = f"{name_prefix}-1234-abcdef12"
    removed_names: list[str] = []

    monkeypatch.setattr(redis_integration, "RUN_REDIS_INTEGRATION", True)
    monkeypatch.setattr(redis_integration.os, "getpid", lambda: 1234)
    monkeypatch.setattr(redis_integration, "uuid4", lambda: SimpleNamespace(hex="abcdef12"))

    def fake_run(
        command: list[str],
        *,
        check: bool,
        text: bool,
        capture_output: bool,
        timeout: int,
    ) -> SimpleNamespace:
        _ = (text, capture_output, timeout)
        if command[:3] == ["docker", "run", "-d"]:
            assert check is True
            assert generated_name in command
            raise subprocess.CalledProcessError(125, command, stderr="created then failed")
        if command == ["docker", "container", "inspect", generated_name]:
            assert check is False
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command == ["docker", "rm", "-f", generated_name]:
            assert check is False
            removed_names.append(command[-1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected docker command: {command}")

    monkeypatch.setattr(redis_integration.subprocess, "run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        with redis_container(name_prefix=name_prefix):
            pass

    assert removed_names == [generated_name]


def test_redis_container_cleanup_timeout_is_explicit_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name_prefix = "voice-agent-v5-redis-cleanup-timeout"
    generated_name = f"{name_prefix}-1234-abcdef12"

    monkeypatch.setattr(redis_integration, "RUN_REDIS_INTEGRATION", True)
    monkeypatch.setattr(redis_integration.os, "getpid", lambda: 1234)
    monkeypatch.setattr(redis_integration, "uuid4", lambda: SimpleNamespace(hex="abcdef12"))

    def fake_run(
        command: list[str],
        *,
        check: bool,
        text: bool,
        capture_output: bool,
        timeout: int,
    ) -> SimpleNamespace:
        _ = (check, text, capture_output)
        if command[:3] == ["docker", "run", "-d"]:
            return SimpleNamespace(returncode=0, stdout="container-id", stderr="")
        if command == ["docker", "exec", generated_name, "redis-cli", "ping"]:
            return SimpleNamespace(returncode=0, stdout="PONG\n", stderr="")
        if command == ["docker", "port", generated_name, "6379/tcp"]:
            return SimpleNamespace(returncode=0, stdout="127.0.0.1:49153\n", stderr="")
        if command == ["docker", "rm", "-f", generated_name]:
            raise subprocess.TimeoutExpired(command, timeout)
        raise AssertionError(f"unexpected docker command: {command}")

    monkeypatch.setattr(redis_integration.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match=f"failed to clean up Redis test container {generated_name}"):
        with redis_container(name_prefix=name_prefix):
            pass


def test_redis_container_cleanup_timeout_preserves_body_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name_prefix = "voice-agent-v5-redis-cleanup-body-failure"
    generated_name = f"{name_prefix}-1234-abcdef12"

    monkeypatch.setattr(redis_integration, "RUN_REDIS_INTEGRATION", True)
    monkeypatch.setattr(redis_integration.os, "getpid", lambda: 1234)
    monkeypatch.setattr(redis_integration, "uuid4", lambda: SimpleNamespace(hex="abcdef12"))

    def fake_run(
        command: list[str],
        *,
        check: bool,
        text: bool,
        capture_output: bool,
        timeout: int,
    ) -> SimpleNamespace:
        _ = (check, text, capture_output)
        if command[:3] == ["docker", "run", "-d"]:
            return SimpleNamespace(returncode=0, stdout="container-id", stderr="")
        if command == ["docker", "exec", generated_name, "redis-cli", "ping"]:
            return SimpleNamespace(returncode=0, stdout="PONG\n", stderr="")
        if command == ["docker", "port", generated_name, "6379/tcp"]:
            return SimpleNamespace(returncode=0, stdout="127.0.0.1:49153\n", stderr="")
        if command == ["docker", "rm", "-f", generated_name]:
            raise subprocess.TimeoutExpired(command, timeout)
        raise AssertionError(f"unexpected docker command: {command}")

    monkeypatch.setattr(redis_integration.subprocess, "run", fake_run)

    with pytest.warns(RuntimeWarning, match=f"failed to clean up Redis test container {generated_name}"):
        with pytest.raises(ValueError, match="body failed"):
            with redis_container(name_prefix=name_prefix):
                raise ValueError("body failed")


@pytest.mark.asyncio
async def test_app_lifespan_closes_api_key_rate_limiter(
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

    class Limiter:
        async def close(self) -> None:
            calls.append("limiter_close")

    monkeypatch.setattr(app_module, "_configuration_readiness_issues", lambda: [])
    monkeypatch.setattr(app_module, "init_db", init_db)
    monkeypatch.setattr(app_module, "close_db", close_db)
    monkeypatch.setattr(app_module, "event_broker", Broker())
    monkeypatch.setattr(app_module, "api_key_rate_limiter", Limiter())

    async with app_module.lifespan(FastAPI()):
        calls.append("body")

    assert calls == [
        "init_db",
        "broker_start",
        "body",
        "limiter_close",
        "broker_stop",
        "close_db",
    ]


@pytest.mark.asyncio
async def test_app_lifespan_limiter_close_failure_still_stops_broker_and_db(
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

    class Limiter:
        async def close(self) -> None:
            calls.append("limiter_close")
            raise RuntimeError("limiter close failed")

    monkeypatch.setattr(app_module, "_configuration_readiness_issues", lambda: [])
    monkeypatch.setattr(app_module, "init_db", init_db)
    monkeypatch.setattr(app_module, "close_db", close_db)
    monkeypatch.setattr(app_module, "event_broker", Broker())
    monkeypatch.setattr(app_module, "api_key_rate_limiter", Limiter())

    with pytest.raises(RuntimeError, match="limiter close failed"):
        async with app_module.lifespan(FastAPI()):
            calls.append("body")

    assert calls == [
        "init_db",
        "broker_start",
        "body",
        "limiter_close",
        "broker_stop",
        "close_db",
    ]
