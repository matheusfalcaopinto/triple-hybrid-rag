"""Live PostgreSQL proof for durable human-in-the-loop review checkpoints."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID, uuid4

import asyncpg
import httpx
import pytest
from fastapi import FastAPI

from triple_hybrid_rag.agents.human_review import (
    HUMAN_REVIEW_STATUS_APPROVED,
    HUMAN_REVIEW_STATUS_REJECTED,
    HumanReviewDecision,
    HumanReviewError,
    HumanReviewStore,
    ReviewRequired,
    approved_human_review_action,
    require_human_review,
)
from triple_hybrid_rag.agents.orchestration_runtime import DurableOrchestrationRuntime
from triple_hybrid_rag.api.human_review import (
    AuthorizedHumanReviewContext,
    build_human_review_router,
)
from triple_hybrid_rag.api.orchestration import (
    AuthorizedOrchestrationContext,
    build_orchestration_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import RetrievalResult, SearchResult
from triple_hybrid_rag.workflows import AsyncDBWorkflowJobStore, WorkflowJobState

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

RUNTIME_DSN = os.getenv(
    "THR_HUMAN_REVIEW_RUNTIME_DSN",
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
)
WORKFLOW_RUNTIME_DSN = os.getenv(
    "THR_HUMAN_REVIEW_WORKFLOW_RUNTIME_DSN",
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion_agent_id152",
)


async def _connect_runtime_pool(dsn: str = RUNTIME_DSN) -> asyncpg.Pool:
    try:
        return await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    except (OSError, asyncpg.PostgresError) as exc:
        pytest.skip(f"isolated runtime PostgreSQL unavailable: {exc}")


async def _cleanup(pool: asyncpg.Pool, tenant_id: str) -> None:
    scoped = TenantScopedPool(pool, tenant_id)
    await scoped.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)


@pytest.mark.asyncio
async def test_live_human_review_runtime_checkpoint_decision_resume_and_scope() -> None:
    pool = await _connect_runtime_pool()
    tenant_a = "human_review_a_" + uuid4().hex
    tenant_b = "human_review_b_" + uuid4().hex
    try:
        await _cleanup(pool, tenant_a)
        await _cleanup(pool, tenant_b)
        job_store = AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_a))
        review_store = HumanReviewStore(pool)
        state = WorkflowJobState(
            job_id="job-" + uuid4().hex,
            tenant_id=tenant_a,
            workflow_name="agent_human_review_live",
            payload={"objective": "publish reviewed effect"},
            metadata={"subject_id": "owner-a", "collection": "general"},
        )
        await job_store.save(state)
        action: dict[str, object] = {"tool": "emit", "args": {"value": "payload-v1"}}
        evidence: dict[str, object] = {
            "retrieval": [{"document_id": "doc-a", "occurrence_id": "occ-a"}]
        }
        config: dict[str, object] = {"policy": "human-review", "variant": "local"}

        effect_calls: list[dict[str, object]] = []
        with pytest.raises(ReviewRequired) as required:
            await require_human_review(
                state=state,
                step="publish",
                subject_id="owner-a",
                action=action,
                evidence=evidence,
                config=config,
                review_store=review_store,
                job_store=job_store,
                idempotency_key="proposal-key",
            )
            effect_calls.append(action)
        proposal = required.value.proposal
        assert effect_calls == []
        with pytest.raises(HumanReviewError, match="proposal changed"):
            await review_store.propose(
                state,
                step="publish",
                subject_id="owner-a",
                action={"tool": "emit", "args": {"value": "payload-v2"}},
                evidence=evidence,
                config=config,
                idempotency_key="proposal-key",
            )
        persisted_before_decision = await job_store.get(state.job_id, tenant_id=tenant_a)
        assert persisted_before_decision is not None
        assert persisted_before_decision.status == "failed"
        assert (
            persisted_before_decision.metadata["human_reviews"][proposal.review_id]["status"]
            == "pending"
        )
        assert (
            await HumanReviewStore(pool).get(tenant_id=tenant_b, review_id=proposal.review_id)
            is None
        )

        async def decide(decision_id: str, decision_value: str):
            return await HumanReviewStore(pool).decide(
                tenant_id=tenant_a,
                decision=HumanReviewDecision(
                    review_id=proposal.review_id,
                    decision=decision_value,
                    reason=f"{decision_value} by reviewer",
                    reviewer_subject_id="reviewer-a",
                    idempotency_key=decision_id,
                ),
            )

        results = await asyncio.gather(
            decide("decision-approve", HUMAN_REVIEW_STATUS_APPROVED),
            decide("decision-reject", HUMAN_REVIEW_STATUS_REJECTED),
            return_exceptions=True,
        )
        approved = [result for result in results if not isinstance(result, BaseException)]
        rejected = [result for result in results if isinstance(result, BaseException)]
        assert len(approved) == 1
        approved_proposal = approved[0]
        assert approved_proposal.status == HUMAN_REVIEW_STATUS_APPROVED
        assert len(rejected) == 1
        assert "expected pending" in str(rejected[0]) or "status is approved" in str(rejected[0])

        restarted_state = await AsyncDBWorkflowJobStore(TenantScopedPool(pool, tenant_a)).get(
            state.job_id,
            tenant_id=tenant_a,
        )
        assert restarted_state is not None
        approved_action = await approved_human_review_action(
            state=restarted_state,
            step="publish",
            action=action,
            evidence=evidence,
            config=config,
            review_store=HumanReviewStore(pool),
        )
        effect_calls.append(approved_action)
        assert effect_calls == [action]

        with pytest.raises(HumanReviewError, match="proposal changed"):
            await approved_human_review_action(
                state=restarted_state,
                step="publish",
                action={"tool": "emit", "args": {"value": "payload-v2"}},
                evidence=evidence,
                config=config,
                review_store=HumanReviewStore(pool),
            )

        audit_count = await TenantScopedPool(pool, tenant_a).fetchval(
            """
            SELECT COUNT(*)
            FROM rag_audit_events
            WHERE tenant_id = $1
              AND resource_id = $2
              AND action IN ('human_review.proposed', 'human_review.decided')
            """,
            tenant_a,
            state.job_id,
        )
        assert audit_count == 2

        with pytest.raises(PermissionError):
            await TenantScopedPool(pool).fetch("SELECT * FROM rag_workflow_jobs")
    finally:
        try:
            await _cleanup(pool, tenant_a)
            await _cleanup(pool, tenant_b)
        finally:
            await pool.close()


ADMIN_DSN = os.getenv(
    "THR_HUMAN_REVIEW_ADMIN_DSN",
    "postgresql://postgres:thr_synthetic_validation_only@127.0.0.1:55439/thr_completion",
)
WORKFLOW_ADMIN_DSN = os.getenv(
    "THR_HUMAN_REVIEW_WORKFLOW_ADMIN_DSN",
    "postgresql://postgres:thr_synthetic_validation_only@127.0.0.1:55439/thr_completion_agent_id152",
)


class ReviewLoopLLMProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()) -> str:
        self.prompts.append(f"{tenant_id}:{':'.join(context)}")
        if "Create a compact JSON plan" in prompt:
            return '{"objective":"Verify Alpha","steps":["retrieve","extract"]}'
        return (
            '{"answer":"Alpha is verified","claims":[{"subject":"Alpha",'
            '"predicate":"status","object_value":"verified","confidence":0.8,'
            '"evidence_ids":["55555555-5555-5555-5555-555555555555"]}],'
            '"follow_ups":[]}'
        )


class ReviewLoopRetrievalService:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def retrieve(self, request: Any) -> RetrievalResult:
        return RetrievalResult(
            query=request.query,
            results=[
                SearchResult(
                    chunk_id=UUID("44444444-4444-4444-4444-444444444444"),
                    occurrence_id=UUID("55555555-5555-5555-5555-555555555555"),
                    document_id=UUID("66666666-6666-6666-6666-666666666666"),
                    text="Alpha is verified in the canonical occurrence.",
                    title="Canonical Doc",
                    final_score=0.92,
                    metadata={"source_kind": "document", "citation_id": "alpha-citation"},
                )
            ],
            metadata={"trace_id": "human-review-loop-trace"},
        )

    async def close(self) -> None:
        return None


def _loop_review_config(*, salt: str = "") -> RAGConfig:
    config = RAGConfig.model_validate({}).model_copy(update={"rag_loop_enabled": True})
    if salt:
        return config.model_copy(update={"local_vrag_llm_model": f"changed-{salt}"})
    return config


def _human_review_loop_app(
    pool: asyncpg.Pool,
    *,
    tenant_id: str,
    llm: ReviewLoopLLMProvider,
    reviewer: bool = True,
    config_salt: str = "",
    workflow_pool: asyncpg.Pool | None = None,
) -> FastAPI:
    async def authorize_loop(_request: Any) -> AuthorizedOrchestrationContext:
        return AuthorizedOrchestrationContext(
            config=_loop_review_config(salt=config_salt),
            tenant_id=tenant_id,
            subject_id="user-a",
            pool=pool,
            workflow_pool=workflow_pool,
            runtime_factory=lambda **kwargs: DurableOrchestrationRuntime(
                **kwargs,
                llm_provider=llm,
                retrieval_service_factory=ReviewLoopRetrievalService,
            ),
        )

    async def authorize_review(_request: Any) -> AuthorizedHumanReviewContext:
        return AuthorizedHumanReviewContext(
            tenant_id=tenant_id,
            subject_id="reviewer-a" if reviewer else "user-a",
            pool=workflow_pool or pool,
            roles=("reviewer",) if reviewer else (),
        )

    app = FastAPI()
    app.include_router(build_orchestration_router(authorize_loop))
    app.include_router(build_human_review_router(authorize_review))
    return app


async def _connect_admin_pool(dsn: str = ADMIN_DSN) -> asyncpg.Pool:
    try:
        return await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    except (OSError, asyncpg.PostgresError) as exc:
        pytest.skip(f"isolated admin PostgreSQL unavailable: {exc}")


async def _seed_review_loop_fixture(conn: Any, *, tenant_id: str) -> None:
    document_id = UUID("66666666-6666-6666-6666-666666666666")
    parent_id = UUID("77777777-7777-7777-7777-777777777777")
    chunk_id = UUID("44444444-4444-4444-4444-444444444444")
    occurrence_id = UUID("55555555-5555-5555-5555-555555555555")
    await _cleanup_review_loop_fixture(conn, tenant_id=tenant_id)
    await conn.execute(
        """
        INSERT INTO rag_documents (
            id, tenant_id, hash_sha256, file_name, collection, ingestion_status, metadata
        ) VALUES ($1, $2, $3, 'canonical.txt', 'docs', 'completed', '{}'::jsonb)
        """,
        document_id,
        tenant_id,
        "hash-" + tenant_id,
    )
    await conn.execute(
        """
        INSERT INTO rag_parent_chunks (
            id, tenant_id, document_id, index_in_document, text, token_count, metadata
        ) VALUES ($1, $2, $3, 0, 'Alpha parent', 2, '{}'::jsonb)
        """,
        parent_id,
        tenant_id,
        document_id,
    )
    await conn.execute(
        """
        INSERT INTO rag_child_chunks (
            id, tenant_id, parent_id, document_id, index_in_parent, text,
            token_count, content_hash, metadata
        ) VALUES ($1, $2, $3, $4, 0, 'Alpha is verified in the canonical occurrence.',
                  7, $5, '{}'::jsonb)
        """,
        chunk_id,
        tenant_id,
        parent_id,
        document_id,
        "chunk-" + tenant_id,
    )
    await conn.execute(
        """
        INSERT INTO rag_chunk_occurrences (
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, metadata
        ) VALUES ($1, $2, $3, $4, $5, $6, 0, 0, 'test/v1', '{}'::jsonb)
        """,
        occurrence_id,
        tenant_id,
        "occurrence-" + tenant_id,
        document_id,
        parent_id,
        chunk_id,
    )


async def _cleanup_review_loop_fixture(conn: Any, *, tenant_id: str) -> None:
    await conn.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)


async def _review_id_for_job(pool: asyncpg.Pool, *, tenant_id: str, job_id: str) -> str:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
            tenant_id,
            job_id,
        )
    assert row is not None
    metadata = row["metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    reviews = cast(dict[str, Any], metadata["human_reviews"])
    return next(iter(reviews))


async def _job_metadata(pool: asyncpg.Pool, *, tenant_id: str, job_id: str) -> dict[str, Any]:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
            tenant_id,
            job_id,
        )
    assert row is not None
    metadata = row["metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return cast(dict[str, Any], metadata)


@pytest.mark.asyncio
async def test_live_loop_human_review_uses_separate_workflow_database() -> None:
    admin_pool = await _connect_admin_pool()
    workflow_admin_pool = await _connect_admin_pool(WORKFLOW_ADMIN_DSN)
    runtime_pool = await _connect_runtime_pool()
    workflow_runtime_pool = await _connect_runtime_pool(WORKFLOW_RUNTIME_DSN)
    tenant_a = "human_review_separate_a_" + uuid4().hex
    tenant_b = "human_review_separate_b_" + uuid4().hex
    job_id = "loop-human-review-separate-" + uuid4().hex
    try:
        async with admin_pool.acquire() as conn:
            await _seed_review_loop_fixture(conn, tenant_id=tenant_a)
            await _cleanup_review_loop_fixture(conn, tenant_id=tenant_b)
        await _cleanup(workflow_runtime_pool, tenant_a)
        await _cleanup(workflow_runtime_pool, tenant_b)
        llm = ReviewLoopLLMProvider()
        app = _human_review_loop_app(
            runtime_pool, tenant_id=tenant_a, llm=llm, workflow_pool=workflow_runtime_pool
        )
        other_tenant_app = _human_review_loop_app(
            runtime_pool, tenant_id=tenant_b, llm=llm, workflow_pool=workflow_runtime_pool
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = await client.post(
                "/v1/agents/loop",
                json={
                    "job_id": job_id,
                    "collection": "docs",
                    "max_iterations": 1,
                    "objectives": ["Verify Alpha"],
                    "metadata": {"require_human_review": True},
                },
            )
            assert first.status_code == 503
            review_id = await _review_id_for_job(
                workflow_admin_pool, tenant_id=tenant_a, job_id=job_id
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=other_tenant_app), base_url="http://test"
            ) as other_client:
                denied = await other_client.get(f"/v1/agents/human-reviews/{review_id}")
                assert denied.status_code == 404
            decision = await client.post(
                f"/v1/agents/human-reviews/{review_id}/decision",
                json={"decision": "approved", "reason": "separate workflow db reviewed"},
            )
            assert decision.status_code == 200
            resumed = await client.post(f"/v1/agents/loop/{job_id}/resume")
            assert resumed.status_code == 200
        async with admin_pool.acquire() as conn:
            content_facts = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_a
            )
            content_jobs = await conn.fetchval(
                "SELECT count(*) FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_a,
                job_id,
            )
            content_review_events = await conn.fetchval(
                "SELECT count(*) FROM rag_audit_events WHERE tenant_id = $1 AND action LIKE 'human_review.%'",
                tenant_a,
            )
        async with workflow_admin_pool.acquire() as conn:
            workflow_job = await conn.fetchrow(
                "SELECT status, metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_a,
                job_id,
            )
            workflow_events = await conn.fetchval(
                "SELECT count(*) FROM rag_audit_events WHERE tenant_id = $1 AND action LIKE 'human_review.%'",
                tenant_a,
            )
        assert content_facts == 1
        assert content_jobs == 0
        assert content_review_events == 0
        assert workflow_events == 3
        assert workflow_job is not None
        metadata = workflow_job["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert workflow_job["status"] == "completed"
        assert metadata["human_reviews"][review_id]["status"] == "applied"
        assert len(llm.prompts) == 2
    finally:
        async with admin_pool.acquire() as conn:
            await _cleanup_review_loop_fixture(conn, tenant_id=tenant_a)
            await _cleanup_review_loop_fixture(conn, tenant_id=tenant_b)
        await _cleanup(workflow_runtime_pool, tenant_a)
        await _cleanup(workflow_runtime_pool, tenant_b)
        await workflow_runtime_pool.close()
        await runtime_pool.close()
        await workflow_admin_pool.close()
        await admin_pool.close()


@pytest.mark.asyncio
async def test_live_loop_human_review_api_resume_is_atomic_and_idempotent() -> None:
    admin_pool = await _connect_admin_pool()
    runtime_pool = await _connect_runtime_pool()
    tenant_id = "human_review_loop_" + uuid4().hex
    job_id = "loop-human-review-" + uuid4().hex
    trigger_name = "tmp_human_review_abort_" + uuid4().hex
    function_name = "tmp_human_review_abort_fn_" + uuid4().hex
    try:
        async with admin_pool.acquire() as conn:
            await _seed_review_loop_fixture(conn, tenant_id=tenant_id)
        llm = ReviewLoopLLMProvider()
        app = _human_review_loop_app(runtime_pool, tenant_id=tenant_id, llm=llm)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = await client.post(
                "/v1/agents/loop",
                json={
                    "job_id": job_id,
                    "collection": "docs",
                    "max_iterations": 1,
                    "objectives": ["Verify Alpha"],
                    "metadata": {"require_human_review": True},
                },
            )
            assert first.status_code == 503
            async with admin_pool.acquire() as conn:
                fact_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
                )
                evidence_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
                )
            assert fact_count == 0
            assert evidence_count == 0
            assert len(llm.prompts) == 2
            first_metadata = await _job_metadata(admin_pool, tenant_id=tenant_id, job_id=job_id)
            assert "orchestration_pending_human_review" in first_metadata
            review_id = await _review_id_for_job(admin_pool, tenant_id=tenant_id, job_id=job_id)
            assert review_id in first_metadata["human_reviews"]
            pending_step = first_metadata["orchestration_pending_human_review"]["step"]
            assert first_metadata["human_review_pending"][pending_step] == review_id
            decision = await client.post(
                f"/v1/agents/human-reviews/{review_id}/decision",
                json={"decision": "approved", "reason": "candidate write reviewed"},
            )
            assert decision.status_code == 200
            async with admin_pool.acquire() as conn:
                await conn.execute(
                    f"""
                    CREATE OR REPLACE FUNCTION {function_name}() RETURNS trigger AS $$
                    BEGIN
                        IF NEW.tenant_id = '{tenant_id}' THEN
                            RAISE EXCEPTION 'forced human review candidate crash';
                        END IF;
                        RETURN NEW;
                    END;
                    $$ LANGUAGE plpgsql;
                    """
                )
                await conn.execute(
                    f"""
                    CREATE TRIGGER {trigger_name}
                    AFTER INSERT ON rag_candidate_facts
                    FOR EACH ROW EXECUTE FUNCTION {function_name}();
                    """
                )
            crashed = await client.post(f"/v1/agents/loop/{job_id}/resume")
            assert crashed.status_code == 503
            async with admin_pool.acquire() as conn:
                fact_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
                )
                evidence_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
                )
                job_after_crash = await conn.fetchrow(
                    "SELECT metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                    tenant_id,
                    job_id,
                )
                await conn.execute(f"DROP TRIGGER IF EXISTS {trigger_name} ON rag_candidate_facts")
                await conn.execute(f"DROP FUNCTION IF EXISTS {function_name}()")
            assert fact_count == 0
            assert evidence_count == 0
            assert job_after_crash is not None
            crash_metadata = job_after_crash["metadata"]
            if isinstance(crash_metadata, str):
                crash_metadata = json.loads(crash_metadata)
            assert crash_metadata["human_reviews"][review_id]["status"] == "approved"
            resumes = await asyncio.gather(
                client.post(f"/v1/agents/loop/{job_id}/resume"),
                client.post(f"/v1/agents/loop/{job_id}/resume"),
            )
        assert any(response.status_code == 200 for response in resumes)
        assert len(llm.prompts) == 2
        async with admin_pool.acquire() as conn:
            fact_count = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
            )
            evidence_count = await conn.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
            job = await conn.fetchrow(
                "SELECT status, metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_id,
                job_id,
            )
            applied_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'human_review.applied'
                """,
                tenant_id,
            )
        assert fact_count == 1
        assert evidence_count == 1
        assert applied_count == 1
        assert job is not None
        metadata = job["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert job["status"] == "completed"
        assert len(metadata["orchestration_results"]) == 1
        assert metadata["human_reviews"][review_id]["status"] == "applied"
    finally:
        async with admin_pool.acquire() as conn:
            if "trigger_name" in locals() and "function_name" in locals():
                await conn.execute(f"DROP TRIGGER IF EXISTS {trigger_name} ON rag_candidate_facts")
                await conn.execute(f"DROP FUNCTION IF EXISTS {function_name}()")
            await _cleanup_review_loop_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()


@pytest.mark.asyncio
async def test_live_loop_recovers_pending_checkpoint_without_review_record() -> None:
    admin_pool = await _connect_admin_pool()
    runtime_pool = await _connect_runtime_pool()
    tenant_id = "human_review_legacy_pending_" + uuid4().hex
    job_id = "loop-human-review-" + uuid4().hex
    try:
        async with admin_pool.acquire() as conn:
            await _seed_review_loop_fixture(conn, tenant_id=tenant_id)
        llm = ReviewLoopLLMProvider()
        app = _human_review_loop_app(runtime_pool, tenant_id=tenant_id, llm=llm)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = await client.post(
                "/v1/agents/loop",
                json={
                    "job_id": job_id,
                    "collection": "docs",
                    "max_iterations": 1,
                    "objectives": ["Verify Alpha"],
                    "metadata": {"require_human_review": True},
                },
            )
            assert first.status_code == 503
            legacy_metadata = await _job_metadata(admin_pool, tenant_id=tenant_id, job_id=job_id)
            legacy_metadata.pop("human_reviews", None)
            legacy_metadata.pop("human_review_pending", None)
            legacy_metadata.pop("step_effects", None)
            async with admin_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE rag_workflow_jobs
                    SET metadata = $3::jsonb, status = 'failed', active_step = 'loop_iteration',
                        error = 'legacy pending checkpoint without proposal'
                    WHERE tenant_id = $1 AND job_id = $2
                    """,
                    tenant_id,
                    job_id,
                    json.dumps(legacy_metadata),
                )
            recovered = await client.post(f"/v1/agents/loop/{job_id}/resume")
            assert recovered.status_code == 503
            assert len(llm.prompts) == 2
            recovered_metadata = await _job_metadata(admin_pool, tenant_id=tenant_id, job_id=job_id)
            review_id = await _review_id_for_job(admin_pool, tenant_id=tenant_id, job_id=job_id)
            assert recovered_metadata["human_reviews"][review_id]["status"] == "pending"
            async with admin_pool.acquire() as conn:
                fact_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
                )
                evidence_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
                )
            assert fact_count == 0
            assert evidence_count == 0
            decision = await client.post(
                f"/v1/agents/human-reviews/{review_id}/decision",
                json={"decision": "approved", "reason": "legacy pending recovered"},
            )
            assert decision.status_code == 200
            resumed = await client.post(f"/v1/agents/loop/{job_id}/resume")
            assert resumed.status_code == 200
        async with admin_pool.acquire() as conn:
            fact_count = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
            )
            evidence_count = await conn.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
        assert fact_count == 1
        assert evidence_count == 1
    finally:
        async with admin_pool.acquire() as conn:
            await _cleanup_review_loop_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()


@pytest.mark.asyncio
async def test_live_loop_human_review_rejects_config_change_and_rejection_before_effect() -> None:
    admin_pool = await _connect_admin_pool()
    runtime_pool = await _connect_runtime_pool()
    scenarios = (
        ("human_review_config_" + uuid4().hex, "approved", "changed"),
        ("human_review_reject_" + uuid4().hex, "rejected", ""),
    )
    try:
        for tenant_id, decision_value, resume_salt in scenarios:
            async with admin_pool.acquire() as conn:
                await _seed_review_loop_fixture(conn, tenant_id=tenant_id)
            job_id = "loop-human-review-" + uuid4().hex
            llm = ReviewLoopLLMProvider()
            app = _human_review_loop_app(runtime_pool, tenant_id=tenant_id, llm=llm)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                first = await client.post(
                    "/v1/agents/loop",
                    json={
                        "job_id": job_id,
                        "collection": "docs",
                        "objectives": ["Verify Alpha"],
                        "metadata": {"require_human_review": True},
                    },
                )
                assert first.status_code == 503
                review_id = await _review_id_for_job(admin_pool, tenant_id=tenant_id, job_id=job_id)
                decision = await client.post(
                    f"/v1/agents/human-reviews/{review_id}/decision",
                    json={"decision": decision_value, "reason": "review outcome"},
                )
                assert decision.status_code == 200
            resume_llm = ReviewLoopLLMProvider()
            changed_app = _human_review_loop_app(
                runtime_pool, tenant_id=tenant_id, llm=resume_llm, config_salt=resume_salt
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=changed_app), base_url="http://test"
            ) as client:
                resumed = await client.post(f"/v1/agents/loop/{job_id}/resume")
            assert resumed.status_code == 503
            async with admin_pool.acquire() as conn:
                fact_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
                )
                evidence_count = await conn.fetchval(
                    "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
                )
            assert fact_count == 0
            assert evidence_count == 0
            assert resume_llm.prompts == []
            async with admin_pool.acquire() as conn:
                await _cleanup_review_loop_fixture(conn, tenant_id=tenant_id)
    finally:
        async with admin_pool.acquire() as conn:
            for tenant_id, _decision_value, _resume_salt in scenarios:
                await _cleanup_review_loop_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()
