from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

# pyright: reportAny=false


def _load_rate_limiter_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "core"
        / "rate_limiter.py"
    )
    spec = importlib.util.spec_from_file_location("rate_limiter_under_test", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rate_limiter_module = _load_rate_limiter_module()
RateLimiter = rate_limiter_module.RateLimiter
RateLimitPolicy = rate_limiter_module.RateLimitPolicy
RateLimitScope = rate_limiter_module.RateLimitScope


@pytest.mark.asyncio
async def test_per_tenant_limits_are_isolated() -> None:
    limiter = RateLimiter(default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=0, window_seconds=60))

    first = await limiter.check_rate_limit(scope=RateLimitScope(tenant_id="tenant-a"))
    exceeded = await limiter.check_rate_limit(scope=RateLimitScope(tenant_id="tenant-a"))
    isolated = await limiter.check_rate_limit(scope=RateLimitScope(tenant_id="tenant-b"))

    assert first.is_allowed is True
    assert exceeded.is_allowed is False
    assert exceeded.status_code == 429
    assert isolated.is_allowed is True
    assert "tenant-a" in exceeded.bucket_key
    assert "tenant-b" in isolated.bucket_key


@pytest.mark.asyncio
async def test_per_session_limits_are_isolated() -> None:
    limiter = RateLimiter(default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=0, window_seconds=60))
    tenant_id = "tenant-a"

    first = await limiter.check_rate_limit(
        scope=RateLimitScope(tenant_id=tenant_id, subject_id="user-1", session_id="session-a")
    )
    exceeded = await limiter.check_rate_limit(
        scope=RateLimitScope(tenant_id=tenant_id, subject_id="user-1", session_id="session-a")
    )
    isolated = await limiter.check_rate_limit(
        scope=RateLimitScope(tenant_id=tenant_id, subject_id="user-1", session_id="session-b")
    )

    assert first.is_allowed is True
    assert exceeded.is_allowed is False
    assert isolated.is_allowed is True
    assert "session=session-a" in exceeded.bucket_key
    assert "session=session-b" in isolated.bucket_key


@pytest.mark.asyncio
async def test_endpoint_limits_can_differ() -> None:
    limiter = RateLimiter(default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=0, window_seconds=60))
    scope = RateLimitScope(tenant_id="tenant-a", subject_id="user-1")
    strict_policy = RateLimitPolicy(name="strict", rpm_limit=1, tpm_limit=0, window_seconds=60)
    relaxed_policy = RateLimitPolicy(name="relaxed", rpm_limit=2, tpm_limit=0, window_seconds=60)

    first_ingest = await limiter.check_rate_limit(
        scope=RateLimitScope(**{**scope.__dict__, "endpoint": "/v1/ingest"}),
        policy=strict_policy,
    )
    exceeded_ingest = await limiter.check_rate_limit(
        scope=RateLimitScope(**{**scope.__dict__, "endpoint": "/v1/ingest"}),
        policy=strict_policy,
    )
    first_query = await limiter.check_rate_limit(
        scope=RateLimitScope(**{**scope.__dict__, "endpoint": "/v1/query"}),
        policy=relaxed_policy,
    )
    second_query = await limiter.check_rate_limit(
        scope=RateLimitScope(**{**scope.__dict__, "endpoint": "/v1/query"}),
        policy=relaxed_policy,
    )

    assert first_ingest.is_allowed is True
    assert exceeded_ingest.is_allowed is False
    assert first_query.is_allowed is True
    assert second_query.is_allowed is True
    assert "action=_v1_ingest" in exceeded_ingest.bucket_key
    assert "action=_v1_query" in second_query.bucket_key


@pytest.mark.asyncio
async def test_rate_limit_headers_are_stable_for_allowed_and_exceeded_decisions() -> None:
    limiter = RateLimiter(default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=0, window_seconds=60))
    scope = RateLimitScope(
        tenant_id="tenant-a",
        subject_id="user-1",
        session_id="session-a",
        endpoint="/v1/query",
        provider="jina",
        ip_address="203.0.113.7",
    )

    policy = RateLimitPolicy(name="strict", rpm_limit=1, tpm_limit=0, window_seconds=60)

    allowed = await limiter.check_rate_limit(scope=scope, policy=policy)
    exceeded = await limiter.check_rate_limit(scope=scope, policy=policy)

    assert allowed.headers == {
        "X-RateLimit-Limit": "1",
        "X-RateLimit-Remaining": "0",
        "X-RateLimit-Reset": allowed.headers["X-RateLimit-Reset"],
        "X-RateLimit-Bucket": allowed.bucket_key,
    }
    assert exceeded.headers["X-RateLimit-Limit"] == "1"
    assert exceeded.headers["X-RateLimit-Remaining"] == "0"
    assert exceeded.headers["X-RateLimit-Reset"] == allowed.headers["X-RateLimit-Reset"]
    assert exceeded.headers["X-RateLimit-Bucket"] == allowed.bucket_key
    assert int(exceeded.headers["Retry-After"]) >= 1

    response_headers: dict[str, str] = {}
    await limiter.apply_rate_limit_headers(response_headers, exceeded)
    assert response_headers == exceeded.headers


@pytest.mark.asyncio
async def test_exceeded_limit_returns_429_style_metadata_without_crashing() -> None:
    limiter = RateLimiter(default_policy=RateLimitPolicy(rpm_limit=1, tpm_limit=0, window_seconds=60))
    scope = RateLimitScope(tenant_id="tenant-a", subject_id="user-1", action="retrieve")

    _ = await limiter.check_rate_limit(scope=scope)
    exceeded = await limiter.check_rate_limit(scope=scope)
    metadata = exceeded.to_response_metadata()

    assert exceeded.is_allowed is False
    assert exceeded.is_exceeded is True
    assert metadata["status_code"] == 429
    assert metadata["error"] == "rate_limit_exceeded"
    assert metadata["bucket_key"] == exceeded.bucket_key
    assert metadata["headers"] == exceeded.headers


@pytest.mark.asyncio
async def test_provider_policies_express_jina_rpm_and_openai_tpm_limits() -> None:
    jina_policy = RateLimitPolicy(name="jina-test", rpm_limit=1, tpm_limit=1_000, window_seconds=60)
    openai_policy = RateLimitPolicy(name="openai-test", rpm_limit=100, tpm_limit=5, window_seconds=60)
    limiter = RateLimiter(provider_policies={"jina": jina_policy, "openai": openai_policy})

    first_jina = await limiter.check_rate_limit(scope=RateLimitScope(provider="jina"), tokens=1)
    exceeded_jina = await limiter.check_rate_limit(scope=RateLimitScope(provider="jina"), tokens=1)
    first_openai = await limiter.check_rate_limit(scope=RateLimitScope(provider="openai"), tokens=3)
    exceeded_openai = await limiter.check_rate_limit(scope=RateLimitScope(provider="openai"), tokens=3)

    assert first_jina.is_allowed is True
    assert exceeded_jina.is_allowed is False
    assert exceeded_jina.metadata["metric"] == "requests"
    assert first_openai.is_allowed is True
    assert exceeded_openai.is_allowed is False
    assert exceeded_openai.metadata["metric"] == "tokens"
    assert RateLimiter.provider_policy("jina").rpm_limit > 0
    assert RateLimiter.provider_policy("openai").tpm_limit > 0


@pytest.mark.asyncio
async def test_backward_compatible_acquire_and_usage() -> None:
    limiter = RateLimiter(rpm_limit=2, tpm_limit=10, window_size=60.0)

    await limiter.acquire(tokens=4)

    assert limiter.usage["rpm"] == 1
    assert limiter.usage["tpm"] == 4
    assert limiter.usage["rpm_limit"] == 2
    assert limiter.usage["tpm_limit"] == 10


def test_bucket_key_contains_all_applicable_dimensions() -> None:
    limiter = RateLimiter(default_policy=RateLimitPolicy(rpm_limit=10, tpm_limit=10, window_seconds=60))
    scope = RateLimitScope(
        tenant_id="tenant-a",
        subject_id="user-1",
        session_id="session-a",
        endpoint="/v1/query",
        provider="jina",
        ip_address="203.0.113.7",
    )

    bucket_key = limiter.bucket_key(scope, metric="requests", window_start=1_700_000_000)

    assert bucket_key == (
        "tenant-a:subject=user-1|session=session-a|ip=203.0.113.7:"
        "action=_v1_query|provider=jina|metric=requests:1700000000:60"
    )
