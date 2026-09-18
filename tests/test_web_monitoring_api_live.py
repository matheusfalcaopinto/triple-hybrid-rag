from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from fastapi import FastAPI

from triple_hybrid_rag.api.web_monitoring import (  # noqa: E402
    AuthorizedWebMonitoringContext,
    ChangedetectionProfile,
    build_web_monitoring_router,
)
from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.tenant import TenantScopedPool  # noqa: E402
from triple_hybrid_rag.web.institutional_monitor import InstitutionalMonitor  # noqa: E402


class FakeChangedetectionClient:
    def __init__(self, *, label: str) -> None:
        self.label = label
        self.calls: list[dict[str, Any]] = []

    async def get(self, url: str, **kwargs: Any) -> Any:
        import httpx

        self.calls.append({"url": url, **kwargs})
        return httpx.Response(
            200,
            json={
                "watch": {
                    "watch-live": {
                        "url": "https://example.com/live",
                        "title": f"Live {self.label}",
                        "last_changed": "2026-09-08T12:00:00Z",
                        "content_hash": "hash-live",
                    }
                }
            },
            request=httpx.Request("GET", url),
        )

    async def aclose(self) -> None:
        return None


def _dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_WEB_MONITORING_API") != "1":
        pytest.skip("set THR_RUN_LIVE_WEB_MONITORING_API=1 for synthetic loopback PostgreSQL check")
    dsn = os.environ.get("THR_WEB_MONITORING_LIVE_DSN")
    expected_database = os.environ.get("THR_WEB_PERSISTENCE_EXPECTED_DATABASE")
    if not dsn or not expected_database:
        pytest.fail(
            "THR_WEB_MONITORING_LIVE_DSN and THR_WEB_PERSISTENCE_EXPECTED_DATABASE are required"
        )
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        pytest.fail("THR_WEB_MONITORING_LIVE_DSN must be a PostgreSQL DSN")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("THR_WEB_MONITORING_LIVE_DSN must target loopback PostgreSQL")
    if parsed.path.lstrip("/") != expected_database:
        pytest.fail(
            "THR_WEB_MONITORING_LIVE_DSN database must match THR_WEB_PERSISTENCE_EXPECTED_DATABASE"
        )
    return dsn


def _asyncpg() -> Any:
    try:
        import asyncpg
    except ImportError:
        pytest.fail("asyncpg is required when THR_RUN_LIVE_WEB_MONITORING_API=1")
    return asyncpg


def _httpx() -> Any:
    try:
        import httpx
    except ImportError:
        pytest.fail("httpx is required when THR_RUN_LIVE_WEB_MONITORING_API=1")
    return httpx


def _config() -> RAGConfig:
    return RAGConfig(
        _env_file=None,  # type: ignore[call-arg]
        rag_config_toml_path="",
        rag_institutional_monitor_enabled=True,
    )


def _app(
    pool: Any,
    *,
    tenant_id: str,
    subject_id: str,
    client: FakeChangedetectionClient,
) -> FastAPI:
    def monitor_factory(**kwargs: Any) -> InstitutionalMonitor:
        return InstitutionalMonitor(
            config=kwargs["config"],
            http_client=client,
            state_repository=kwargs["state_repository"],
            tenant_id=kwargs["tenant_id"],
            allowed_netlocs=kwargs["allowed_netlocs"],
        )

    async def authorize(_request: object) -> AuthorizedWebMonitoringContext:
        return AuthorizedWebMonitoringContext(
            config=_config(),
            tenant_id=tenant_id,
            subject_id=subject_id,
            pool=TenantScopedPool(pool, tenant_id),
            monitor_factory=monitor_factory,
            changedetection_profiles={
                "local-cd": ChangedetectionProfile(
                    profile_id="local-cd",
                    base_url="https://changedetection.live.synthetic",
                    api_key="live-secret-token",
                )
            },
        )

    app = FastAPI()
    app.include_router(build_web_monitoring_router(authorize))
    return app


async def _cleanup(pool: Any, tenant_ids: tuple[str, ...]) -> None:
    for tenant_id in tenant_ids:
        tenant_pool = TenantScopedPool(pool, tenant_id)
        await tenant_pool.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        await tenant_pool.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)


@pytest.mark.asyncio
async def test_live_pg_changedetection_runs_are_durable_cursored_and_tenant_scoped() -> None:
    dsn = _dsn()
    asyncpg = _asyncpg()
    httpx = _httpx()

    suffix = uuid4().hex[:12]
    tenant_a = f"webmon_live_a_{suffix}"
    tenant_b = f"webmon_live_b_{suffix}"
    subject_id = f"subject_{suffix}"
    first_run = str(uuid4())
    second_run = str(uuid4())

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        await _cleanup(pool, (tenant_a, tenant_b))
        first_client = FakeChangedetectionClient(label="first")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(pool, tenant_id=tenant_a, subject_id=subject_id, client=first_client)
            ),
            base_url="http://test",
        ) as http_client:
            created = await http_client.post(
                "/v1/web/monitoring/changedetection",
                json={"profile_id": "local-cd", "run_id": first_run},
            )
        assert created.status_code == 201, created.text
        assert created.json()["result"]["accepted"] == 1
        assert "live-secret-token" not in created.text
    finally:
        await pool.close()

    restarted_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        tenant_b_client = FakeChangedetectionClient(label="tenant-b")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(
                    restarted_pool,
                    tenant_id=tenant_b,
                    subject_id=subject_id,
                    client=tenant_b_client,
                )
            ),
            base_url="http://test",
        ) as other_tenant:
            missing = await other_tenant.get(f"/v1/web/monitoring/changedetection/{first_run}")
        assert missing.status_code == 404

        second_client = FakeChangedetectionClient(label="second")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(
                    restarted_pool,
                    tenant_id=tenant_a,
                    subject_id=subject_id,
                    client=second_client,
                )
            ),
            base_url="http://test",
        ) as tenant_a_client:
            lookup = await tenant_a_client.get(f"/v1/web/monitoring/changedetection/{first_run}")
            second = await tenant_a_client.post(
                "/v1/web/monitoring/changedetection",
                json={"profile_id": "local-cd", "run_id": second_run},
            )
            listed = await tenant_a_client.get("/v1/web/monitoring/changedetection")
        assert lookup.status_code == 200
        assert second.status_code == 201, second.text
        assert second.json()["result"]["accepted"] == 0
        assert second.json()["result"]["duplicate"] == 1
        assert second_client.calls[0]["params"]["since"] == "2026-09-08T12:00:00Z"
        assert {run["run_id"] for run in listed.json()["runs"]} >= {first_run, second_run}
        assert "live-secret-token" not in lookup.text + second.text + listed.text
    finally:
        await _cleanup(restarted_pool, (tenant_a, tenant_b))
        await restarted_pool.close()
