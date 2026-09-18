from __future__ import annotations

import os
from collections.abc import Sequence
from uuid import uuid4

import pytest
from fastapi import FastAPI

pytest.importorskip("asyncpg")
pytest.importorskip("httpx")

import asyncpg  # noqa: E402
import httpx  # noqa: E402

from triple_hybrid_rag.agents.adversarial import (  # noqa: E402
    AdversarialPhase,
    AdversarialPhaseOutput,
)
from triple_hybrid_rag.agents.adversarial_runtime import (  # noqa: E402
    AdversarialPhaseCheckpoint,
    AdversarialRuntimeRequest,
)
from triple_hybrid_rag.api.adversarial import (  # noqa: E402
    AuthorizedAdversarialContext,
    build_adversarial_router,
)
from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.tenant import TenantScopedPool  # noqa: E402

_DEFAULT_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)


class RestartableAdversarialExecutor:
    def __init__(self, *, fail_phase_once: AdversarialPhase | None = None) -> None:
        self.fail_phase_once = fail_phase_once
        self.failed = False
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    async def run_phase(
        self,
        phase: AdversarialPhase,
        request: AdversarialRuntimeRequest,
        *,
        previous_checkpoints: Sequence[AdversarialPhaseCheckpoint] = (),
        run_id: str,
    ) -> AdversarialPhaseOutput:
        del run_id
        self.calls.append(
            (
                request.tenant_id,
                phase.value,
                tuple(item.phase.value for item in previous_checkpoints),
            )
        )
        if self.fail_phase_once is phase and not self.failed:
            self.failed = True
            raise RuntimeError("synthetic interruption after phase1")
        return AdversarialPhaseOutput(
            phase=phase,
            role=phase.value,
            input=previous_checkpoints[-1].content if previous_checkpoints else request.query,
            content=f"{phase.value}:{request.query}",
            metadata={
                "tenant_id": request.tenant_id,
                "evidence": [{"evidence_id": f"{request.tenant_id}:ev"}]
                if phase is AdversarialPhase.PRESENT
                else [],
                "counterarguments": ["counter"] if phase is AdversarialPhase.CHALLENGE else [],
            },
        )


def _dsn() -> str:
    return os.environ.get("THR_ADVERSARIAL_LIVE_DSN") or _DEFAULT_DSN


def _config() -> RAGConfig:
    return RAGConfig(
        _env_file=None, rag_adversarial_synthesis_enabled=True, rag_runtime_max_llm_calls=8
    )


def _app(
    pool: asyncpg.Pool, *, tenant_id: str, executor: RestartableAdversarialExecutor
) -> FastAPI:
    async def authorize(_request: object) -> AuthorizedAdversarialContext:
        return AuthorizedAdversarialContext(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="synthetic-user",
            pool=TenantScopedPool(pool, tenant_id),
            executor=executor,
        )

    app = FastAPI()
    app.include_router(build_adversarial_router(authorize))
    return app


@pytest.mark.asyncio
async def test_live_pg_adversarial_resume_is_durable_and_tenant_scoped() -> None:
    if os.environ.get("THR_RUN_LIVE_ADVERSARIAL") != "1":
        pytest.skip("set THR_RUN_LIVE_ADVERSARIAL=1 for synthetic 55439 adversarial API check")
    dsn = _dsn()
    if ":55439/" not in dsn:
        pytest.skip("adversarial live test only runs against synthetic 55439 database")

    suffix = uuid4().hex[:12]
    tenant_a = f"adv_live_a_{suffix}"
    tenant_b = f"adv_live_b_{suffix}"
    job_id = f"adv-live-{suffix}"
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        for tenant_id in (tenant_a, tenant_b):
            await TenantScopedPool(pool, tenant_id).execute(
                "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id
            )
        executor_a = RestartableAdversarialExecutor(fail_phase_once=AdversarialPhase.CHALLENGE)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app(pool, tenant_id=tenant_a, executor=executor_a)),
            base_url="http://test",
        ) as client:
            first = await client.post(
                "/v1/agents/adversarial",
                json={"query": "persist alpha", "collection": "docs", "job_id": job_id},
            )
        assert first.status_code == 503
        assert first.json()["detail"]["metadata"]["checkpoint_count"] == 1
        assert executor_a.calls == [
            (tenant_a, "present", ()),
            (tenant_a, "challenge", ("present",)),
        ]
    finally:
        await pool.close()

    restarted_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        executor_b = RestartableAdversarialExecutor()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(restarted_pool, tenant_id=tenant_b, executor=executor_b)
            ),
            base_url="http://test",
        ) as client_b:
            missing = await client_b.get(f"/v1/agents/adversarial/{job_id}")
        assert missing.status_code == 404

        executor_resumed = RestartableAdversarialExecutor()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(restarted_pool, tenant_id=tenant_a, executor=executor_resumed)
            ),
            base_url="http://test",
        ) as client_a:
            lookup = await client_a.get(f"/v1/agents/adversarial/{job_id}")
            resumed = await client_a.post(f"/v1/agents/adversarial/{job_id}/resume")
            final_lookup = await client_a.get(f"/v1/agents/adversarial/{job_id}")
        assert lookup.status_code == 200
        assert lookup.json()["job"]["status"] == "failed"
        assert resumed.status_code == 200
        assert resumed.json()["job"]["status"] == "completed"
        assert executor_resumed.calls == [
            (tenant_a, "challenge", ("present",)),
            (tenant_a, "bridge", ("present", "challenge")),
            (tenant_a, "synthesize", ("present", "challenge", "bridge")),
        ]
        assert final_lookup.json()["metadata"]["checkpoint_count"] == 4
    finally:
        await TenantScopedPool(restarted_pool, tenant_a).execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_a
        )
        await TenantScopedPool(restarted_pool, tenant_b).execute(
            "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_b
        )
        await restarted_pool.close()
