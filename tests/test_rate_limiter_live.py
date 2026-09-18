"""Live PostgreSQL proof for durable rate-limit buckets on the synthetic 55439 service."""

from __future__ import annotations

import asyncio
import os
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.core.rate_limiter import PostgresRateLimiter, RateLimitPolicy, RateLimitScope
from triple_hybrid_rag.migrations import apply_migrations, discover_migrations

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


@pytest.mark.asyncio
async def test_postgres_rate_limiter_persists_restart_ab_concurrent_and_rolls_back_tokens() -> None:
    admin_dsn = os.environ.get("THR_RATE_LIMIT_TEST_DSN")
    if not admin_dsn:
        pytest.skip("THR_RATE_LIMIT_TEST_DSN must identify synthetic PostgreSQL 55439")
    if ":55439/" not in admin_dsn:
        pytest.skip("rate-limit live test only runs against synthetic PostgreSQL 55439")
    admin = await asyncpg.connect(admin_dsn, timeout=5)
    db_name = "thr_rate_limit_" + uuid4().hex
    runtime_role = "thr_rate_limit_runtime_" + uuid4().hex
    runtime_password = "synthetic-only-" + uuid4().hex
    uri = urlsplit(admin_dsn)
    test_dsn = urlunsplit(uri._replace(path="/" + db_name))
    runtime_dsn = _dsn_for_role(test_dsn, runtime_role, runtime_password)
    pool = None
    restarted_pool = None
    try:
        await admin.execute(f'CREATE DATABASE "{db_name}"')
        setup = await asyncpg.connect(test_dsn, timeout=5)
        try:
            await apply_migrations(setup, discover_migrations())
            await setup.execute(
                """
                INSERT INTO rag_tenants(id, display_name) VALUES
                ('tenant-a', 'Tenant A'), ('tenant-b', 'Tenant B'), ('tenant-c', 'Tenant C')
                ON CONFLICT (id) DO NOTHING
                """
            )
            await setup.execute(
                f"CREATE ROLE {runtime_role} LOGIN PASSWORD '{runtime_password}' "
                "NOSUPERUSER NOBYPASSRLS"
            )
            await setup.execute(f"GRANT thr_runtime TO {runtime_role}")
        finally:
            await setup.close()

        runtime_conn = await asyncpg.connect(runtime_dsn, timeout=5)
        try:
            assert await runtime_conn.fetchval("SELECT COUNT(*) FROM rag_rate_limit_buckets") == 0
            async with runtime_conn.transaction():
                await runtime_conn.execute("SELECT set_config('app.tenant_id', 'tenant-a', true)")
                await runtime_conn.execute(
                    """
                    INSERT INTO rag_rate_limit_buckets(
                        tenant_id, bucket_id, subject_id, metric, window_start,
                        window_seconds, limit_value, used
                    ) VALUES ('tenant-a', 'manual-a', 'alice', 'requests', now(), 60, 10, 1)
                    """
                )
                assert (
                    await runtime_conn.fetchval("SELECT COUNT(*) FROM rag_rate_limit_buckets") == 1
                )
            with pytest.raises(asyncpg.PostgresError):
                async with runtime_conn.transaction():
                    await runtime_conn.execute(
                        "SELECT set_config('app.tenant_id', 'tenant-a', true)"
                    )
                    await runtime_conn.execute(
                        """
                        INSERT INTO rag_rate_limit_buckets(
                            tenant_id, bucket_id, subject_id, metric, window_start,
                            window_seconds, limit_value, used
                        ) VALUES ('tenant-b', 'manual-bad', 'alice', 'requests', now(), 60, 10, 1)
                        """
                    )
            assert await runtime_conn.fetchval("SELECT COUNT(*) FROM rag_rate_limit_buckets") == 0
        finally:
            await runtime_conn.close()

        pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=4)
        limiter = PostgresRateLimiter(
            pool,
            default_policy=RateLimitPolicy(rpm_limit=2, tpm_limit=100, window_seconds=60),
        )
        scope_a = RateLimitScope(
            tenant_id="tenant-a", subject_id="alice", session_id="s1", endpoint="/v1/query"
        )
        scope_b = RateLimitScope(
            tenant_id="tenant-b", subject_id="alice", session_id="s1", endpoint="/v1/query"
        )

        first = await limiter.check_rate_limit(scope=scope_a, tokens=3)
        second = await limiter.check_rate_limit(scope=scope_a, tokens=4)
        exceeded = await limiter.check_rate_limit(scope=scope_a, tokens=1)
        isolated = await limiter.check_rate_limit(scope=scope_b, tokens=1)

        assert first.is_allowed is True
        assert second.is_allowed is True
        assert exceeded.is_allowed is False
        assert isolated.is_allowed is True
        assert await limiter.usage_for_scope_async(scope_a) == {
            "rpm": 2,
            "tpm": 7,
            "rpm_limit": 2,
            "tpm_limit": 100,
        }
        assert (await limiter.usage_for_scope_async(scope_b))["rpm"] == 1

        await pool.close()
        pool = None
        restarted_pool = await asyncpg.create_pool(runtime_dsn, min_size=1, max_size=2)
        restarted = PostgresRateLimiter(
            restarted_pool,
            default_policy=RateLimitPolicy(rpm_limit=2, tpm_limit=100, window_seconds=60),
        )
        assert (await restarted.usage_for_scope_async(scope_a))["rpm"] == 2
        assert (await restarted.check_rate_limit(scope=scope_a)).is_allowed is False

        async with restarted_pool.acquire() as recycled:
            async with recycled.transaction():
                await recycled.execute("SELECT set_config('app.tenant_id', 'tenant-a', true)")
                assert await recycled.fetchval("SELECT COUNT(*) FROM rag_rate_limit_buckets") == 3
        assert (await restarted.usage_for_scope_async(scope_b))["rpm"] == 1
        async with restarted_pool.acquire() as recycled:
            assert await recycled.fetchval("SELECT COUNT(*) FROM rag_rate_limit_buckets") == 0

        sensitive_scope = RateLimitScope(
            tenant_id="tenant-b",
            subject_id="bearer subject-token",
            session_id="thr_session_id=secret-cookie",
            endpoint="/v1/secret",
            ip_address="203.0.113.7",
        )
        sensitive_decision = await restarted.check_rate_limit(scope=sensitive_scope, tokens=1)
        assert sensitive_decision.is_allowed is True
        rendered_decision = str(sensitive_decision.to_response_metadata()) + str(
            sensitive_decision.headers
        )
        for raw in ("bearer subject-token", "secret-cookie", "203.0.113.7"):
            assert raw not in rendered_decision
        async with restarted_pool.acquire() as recycled:
            async with recycled.transaction():
                await recycled.execute("SELECT set_config('app.tenant_id', 'tenant-b', true)")
                rows = await recycled.fetch(
                    """
                    SELECT subject_id, session_id, ip_hash, metadata
                    FROM rag_rate_limit_buckets
                    WHERE tenant_id = 'tenant-b' AND endpoint = '/v1/secret'
                    """
                )
        assert rows
        rendered_rows = str([dict(row) for row in rows])
        for raw in ("bearer subject-token", "secret-cookie", "203.0.113.7"):
            assert raw not in rendered_rows

        concurrent = PostgresRateLimiter(
            restarted_pool,
            default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=100, window_seconds=60),
        )
        scope_c = RateLimitScope(tenant_id="tenant-c", subject_id="alice", endpoint="/v1/query")
        decisions = await asyncio.gather(
            *(concurrent.check_rate_limit(scope=scope_c) for _ in range(5))
        )
        assert sum(decision.is_allowed for decision in decisions) == 1
        assert (await concurrent.usage_for_scope_async(scope_c))["rpm"] == 1

        token_limiter = PostgresRateLimiter(
            restarted_pool,
            default_policy=RateLimitPolicy(rpm_limit=10, tpm_limit=1, window_seconds=60),
        )
        token_scope = RateLimitScope(tenant_id="tenant-a", subject_id="token-user")
        token_denied = await token_limiter.check_rate_limit(scope=token_scope, tokens=2)
        assert token_denied.is_allowed is False
        assert (await token_limiter.usage_for_scope_async(token_scope))["rpm"] == 0
    finally:
        if pool is not None:
            await pool.close()
        if restarted_pool is not None:
            await restarted_pool.close()
        await admin.execute(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
        await admin.execute(f"DROP ROLE IF EXISTS {runtime_role}")
        await admin.close()


def _dsn_for_role(dsn: str, role: str, password: str) -> str:
    uri = urlsplit(dsn)
    host = uri.hostname or "127.0.0.1"
    port = f":{uri.port}" if uri.port else ""
    return urlunsplit(uri._replace(netloc=f"{role}:{password}@{host}{port}"))
