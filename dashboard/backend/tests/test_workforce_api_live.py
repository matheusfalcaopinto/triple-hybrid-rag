from __future__ import annotations

import inspect
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import cast
from uuid import uuid4

import pytest
from fastapi import FastAPI

pytest.importorskip("asyncpg")
pytest.importorskip("httpx")

import asyncpg  # noqa: E402
import httpx  # noqa: E402

from triple_hybrid_rag.agents.workforce import (  # noqa: E402
    WorkforceAgentResult,
    WorkforceRunResult,
    WorkforceTask,
)
from triple_hybrid_rag.api.workforce import (  # noqa: E402
    AuthorizedWorkforceContext,
    build_workforce_router,
)
from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.tenant import TenantScopedPool  # noqa: E402


class RestartableExecutor:
    def __init__(self, *, fail_task_once: str | None = None) -> None:
        self.fail_task_once = fail_task_once
        self.failed = False
        self.seen: list[tuple[str, tuple[str, ...]]] = []

    async def run(
        self,
        tasks: Sequence[WorkforceTask],
        *,
        run_id: str,
        completed_results: Mapping[str, Mapping[str, object]] | None = None,
        on_task_result: Callable[[WorkforceAgentResult], None | Awaitable[None]] | None = None,
        budget_state: Mapping[str, int] | None = None,
        on_budget_update: Callable[[Mapping[str, int]], None | Awaitable[None]] | None = None,
    ) -> WorkforceRunResult:
        del budget_state
        completed_results = completed_results or {}
        self.seen.append((run_id, tuple(task.normalized_task_id for task in tasks)))
        if on_budget_update is not None:
            callback_result = on_budget_update({"llm_calls": len(self.seen), "tool_calls": 0})
            if inspect.isawaitable(callback_result):
                await cast(Awaitable[None], callback_result)
        results: list[WorkforceAgentResult] = []
        for task in tasks:
            task_id = task.normalized_task_id
            if completed_results.get(task_id, {}).get("success") is True:
                previous = completed_results[task_id]
                results.append(
                    WorkforceAgentResult(
                        task_id=str(previous.get("task_id") or task_id),
                        task_type=str(previous.get("task_type") or task.normalized_type.value),
                        agent_id=str(previous.get("agent_id") or "search"),
                        output=str(previous.get("output") or ""),
                        tool_names=tuple(
                            str(item)
                            for item in cast(Sequence[object], previous.get("tool_names", ()))
                        ),
                        metadata=dict(cast(Mapping[str, object], previous.get("metadata") or {})),
                    )
                )
                continue
            if self.fail_task_once == task_id and not self.failed:
                self.failed = True
                result = WorkforceAgentResult(
                    task_id=task_id,
                    task_type=task.normalized_type,
                    agent_id="search",
                    output="",
                    tool_names=("hybrid_search",),
                    success=False,
                    error="synthetic task failure",
                )
            else:
                result = WorkforceAgentResult(
                    task_id=task_id,
                    task_type=task.normalized_type,
                    agent_id="search",
                    output=f"handled:{task.objective}",
                    tool_names=("hybrid_search",),
                )
            if on_task_result is not None:
                callback_result = on_task_result(result)
                if callback_result is not None:
                    await cast(Awaitable[None], callback_result)
            results.append(result)
        return WorkforceRunResult(results=tuple(results), metadata={"phase": "completed"})


def _config() -> RAGConfig:
    return RAGConfig.model_validate({}).model_copy(update={"rag_agentic_rag_enabled": True})


def _app(pool: asyncpg.Pool, *, tenant_id: str, executor: RestartableExecutor) -> FastAPI:
    async def authorize(_request: object) -> AuthorizedWorkforceContext:
        return AuthorizedWorkforceContext(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="synthetic-user",
            pool=TenantScopedPool(pool, tenant_id),
            executor=executor,
        )

    app = FastAPI()
    app.include_router(build_workforce_router(authorize))
    return app


@pytest.mark.asyncio
async def test_live_pg_workforce_resume_is_durable_and_tenant_scoped() -> None:
    if os.environ.get("THR_RUN_LIVE_WORKFORCE") != "1":
        pytest.skip("set THR_RUN_LIVE_WORKFORCE=1 with THR_WORKFORCE_LIVE_DSN for live PG check")
    dsn = os.environ.get("THR_WORKFORCE_LIVE_DSN")
    if not dsn:
        pytest.skip("THR_WORKFORCE_LIVE_DSN is required for live PG check")

    suffix = uuid4().hex[:12]
    tenant_a = f"wf_live_a_{suffix}"
    tenant_b = f"wf_live_b_{suffix}"
    job_id = f"wf-live-{suffix}"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        for tenant_id in (tenant_a, tenant_b):
            await TenantScopedPool(pool, tenant_id).execute(
                "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id
            )
        executor_a = RestartableExecutor(fail_task_once="s2")
        app_a = _app(pool, tenant_id=tenant_a, executor=executor_a)
        transport = httpx.ASGITransport(app=app_a)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.post(
                "/v1/agents/workforce",
                json={
                    "collection": "docs",
                    "job_id": job_id,
                    "tasks": [
                        {"task_id": "s1", "task_type": "search", "objective": "persist one"},
                        {"task_id": "s2", "task_type": "search", "objective": "resume two"},
                    ],
                },
            )
        assert first.status_code == 503
        assert executor_a.seen == [(job_id, ("s1", "s2"))]
    finally:
        await pool.close()

    restarted_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        executor_b = RestartableExecutor()
        app_b = _app(restarted_pool, tenant_id=tenant_b, executor=executor_b)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_b), base_url="http://test"
        ) as client_b:
            missing = await client_b.get(f"/v1/agents/workforce/{job_id}")
        assert missing.status_code == 404

        app_a_resumed = _app(restarted_pool, tenant_id=tenant_a, executor=executor_b)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_a_resumed), base_url="http://test"
        ) as client_a:
            lookup = await client_a.get(f"/v1/agents/workforce/{job_id}")
            resumed = await client_a.post(f"/v1/agents/workforce/{job_id}/resume")
            final_lookup = await client_a.get(f"/v1/agents/workforce/{job_id}")
        assert lookup.status_code == 200
        assert lookup.json()["job"]["status"] == "failed"
        assert resumed.status_code == 200
        assert resumed.json()["job"]["status"] == "completed"
        assert executor_b.seen == [(job_id, ("s1", "s2"))]
        assert final_lookup.json()["result"]["metadata"]["completed_task_ids"] == ["s1", "s2"]
    finally:
        await TenantScopedPool(restarted_pool, tenant_a).execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_a
        )
        await TenantScopedPool(restarted_pool, tenant_b).execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_b
        )
        await restarted_pool.close()
