"""Opt-in synthetic PostgreSQL and browser proof, without external requests."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, cast
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from triple_hybrid_rag.api.web import AuthorizedWebContext, build_web_router
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.web.fetcher import WebPageFetcher, WebPageResult


def _guarded_dsn(*, opt_in_env: str, dsn_env: str, skip_message: str) -> str:
    if os.environ.get(opt_in_env) != "1":
        pytest.skip(skip_message)
    dsn = os.environ.get(dsn_env)
    expected_database = os.environ.get("THR_WEB_PERSISTENCE_EXPECTED_DATABASE")
    if not dsn or not expected_database:
        pytest.fail(f"{dsn_env} and THR_WEB_PERSISTENCE_EXPECTED_DATABASE are required")
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        pytest.fail(f"{dsn_env} must be a PostgreSQL DSN")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail(f"{dsn_env} must target loopback PostgreSQL")
    if parsed.path.lstrip("/") != expected_database:
        pytest.fail(f"{dsn_env} database must match THR_WEB_PERSISTENCE_EXPECTED_DATABASE")
    return dsn


def _browser_dsn() -> str:
    return _guarded_dsn(
        opt_in_env="THR_RUN_WEB_API_LIVE",
        dsn_env="THR_WEB_API_LIVE_DSN",
        skip_message="set THR_RUN_WEB_API_LIVE=1 for isolated PostgreSQL/browser validation",
    )


def _fake_persistence_dsn() -> str:
    return _guarded_dsn(
        opt_in_env="THR_RUN_WEB_API_FAKE_PERSISTENCE",
        dsn_env="THR_WEB_API_FAKE_PERSISTENCE_DSN",
        skip_message="set THR_RUN_WEB_API_FAKE_PERSISTENCE=1 for fake local persistence validation",
    )


def _asyncpg(opt_in_env: str) -> Any:
    try:
        import asyncpg
    except ImportError:
        pytest.fail(f"asyncpg is required when {opt_in_env}=1")
    return asyncpg


def _aiohttp_web() -> Any:
    try:
        from aiohttp import web
    except ImportError:
        pytest.fail("aiohttp is required for the browser-backed web API live test")
    return web


@pytest.mark.asyncio
async def test_web_fake_fetch_result_survives_connection_recreation_without_refetching() -> None:
    dsn = _fake_persistence_dsn()
    asyncpg = _asyncpg("THR_RUN_WEB_API_FAKE_PERSISTENCE")
    hits: list[str] = []
    url = "https://example.test/source"
    result_text = "The synthetic fake source records that Atlas is blue. " * 35

    class FakeFetcher:
        async def fetch(self, fetch_url: str) -> WebPageResult:
            hits.append(fetch_url)
            return WebPageResult(
                url=fetch_url,
                title="Synthetic provenance",
                text_content=result_text,
                html_content="<article>redacted intermediate</article>",
                extraction_method="fake",
            )

    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_web_fetch_enabled=True,
        rag_web_fetch_timeout_ms=30000,
    )
    tenant = f"web-api-fake-{uuid4().hex}"
    run_id = str(uuid4())
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)

    def context() -> AuthorizedWebContext:
        return AuthorizedWebContext(
            config=config,
            tenant_id=tenant,
            subject_id="user-a",
            pool=TenantScopedPool(pool, tenant),
            fetcher_factory=lambda **kwargs: FakeFetcher(),
        )

    def transport(ctx: AuthorizedWebContext) -> ASGITransport:
        app = FastAPI()
        app.include_router(build_web_router(lambda request: ctx))
        return ASGITransport(app=app)

    try:
        async with AsyncClient(transport=transport(context()), base_url="http://test") as client:
            response = await client.post("/v1/web/fetch", json={"url": url, "run_id": run_id})
            assert response.status_code == 201, response.text
            result = response.json()["result"]
            assert result["url"] == url
            assert "Atlas is blue" in result["text_content"]
            assert "html_content" not in result
            assert hits == [url]
        await pool.close()
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        ctx = context()
        async with AsyncClient(transport=transport(ctx), base_url="http://test") as client:
            reopened = await client.get(f"/v1/web/runs/{run_id}")
            assert reopened.status_code == 200
            assert reopened.json()["result"] == result
            replayed = await client.post("/v1/web/fetch", json={"url": url, "run_id": run_id})
            assert replayed.status_code == 201, replayed.text
            assert replayed.json()["result"] == result
        for other in (
            replace(ctx, subject_id="user-b"),
            replace(ctx, tenant_id=f"{tenant}-b", pool=TenantScopedPool(pool, f"{tenant}-b")),
        ):
            async with AsyncClient(transport=transport(other), base_url="http://test") as client:
                assert (await client.get(f"/v1/web/runs/{run_id}")).status_code == 404
        assert hits == [url]
        assert (
            await pool.fetchval("SELECT count(*) FROM rag_workflow_jobs WHERE job_id=$1", run_id)
            == 0
        )
    finally:
        if not pool._closed:
            await TenantScopedPool(pool, tenant).execute(
                "DELETE FROM rag_workflow_jobs WHERE job_id=$1 AND tenant_id=$2", run_id, tenant
            )
            await pool.close()


@pytest.mark.asyncio
async def test_web_browser_result_survives_connection_recreation_without_refetching() -> None:
    dsn = _browser_dsn()
    asyncpg = _asyncpg("THR_RUN_WEB_API_LIVE")
    web = _aiohttp_web()
    hits: list[str] = []

    async def document(request: Any) -> Any:
        hits.append(request.path)
        return web.Response(
            text="<html><head><title>Synthetic provenance</title></head><body><article>"
            + ("The synthetic source records that Atlas is blue. " * 35)
            + "</article></body></html>",
            content_type="text/html",
        )

    site_app = web.Application()
    site_app.router.add_get("/source", document)
    site_runner = web.AppRunner(site_app)
    await site_runner.setup()
    site = web.TCPSite(site_runner, "127.0.0.1", 0)
    await site.start()
    port = site_runner.addresses[0][1]
    netloc = f"127.0.0.1:{port}"
    url = f"http://{netloc}/source"
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_config_toml_path="",
        rag_web_fetch_enabled=True,
        rag_web_fetch_timeout_ms=30000,
    )
    tenant = f"web-api-{uuid4().hex}"
    run_id = str(uuid4())
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)

    def context() -> AuthorizedWebContext:
        return AuthorizedWebContext(
            config=config,
            tenant_id=tenant,
            subject_id="user-a",
            pool=TenantScopedPool(pool, tenant),
            fetcher_factory=lambda **kwargs: WebPageFetcher(**kwargs, allowed_netlocs=(netloc,)),
        )

    def transport(ctx: AuthorizedWebContext) -> ASGITransport:
        app = FastAPI()
        app.include_router(build_web_router(lambda request: ctx))
        return ASGITransport(app=app)

    try:
        async with AsyncClient(transport=transport(context()), base_url="http://test") as client:
            response = await client.post("/v1/web/fetch", json={"url": url, "run_id": run_id})
            assert response.status_code == 201, response.text
            result = response.json()["result"]
            assert result["url"] == url
            assert "Atlas is blue" in result["text_content"]
            assert hits == ["/source"]
        await pool.close()
        await site_runner.cleanup()
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        ctx = context()
        async with AsyncClient(transport=transport(ctx), base_url="http://test") as client:
            reopened = await client.get(f"/v1/web/runs/{run_id}")
            assert reopened.status_code == 200
            assert reopened.json()["result"] == result
            replayed = await client.post("/v1/web/fetch", json={"url": url, "run_id": run_id})
            assert replayed.status_code == 201, replayed.text
            assert replayed.json()["result"] == result
        for other in (
            replace(ctx, subject_id="user-b"),
            replace(ctx, tenant_id=f"{tenant}-b", pool=TenantScopedPool(pool, f"{tenant}-b")),
        ):
            async with AsyncClient(transport=transport(other), base_url="http://test") as client:
                assert (await client.get(f"/v1/web/runs/{run_id}")).status_code == 404
        assert hits == ["/source"]
        assert (
            await pool.fetchval("SELECT count(*) FROM rag_workflow_jobs WHERE job_id=$1", run_id)
            == 0
        )
    finally:
        await site_runner.cleanup()
        if not pool._closed:
            await TenantScopedPool(pool, tenant).execute(
                "DELETE FROM rag_workflow_jobs WHERE job_id=$1 AND tenant_id=$2", run_id, tenant
            )
            await pool.close()
