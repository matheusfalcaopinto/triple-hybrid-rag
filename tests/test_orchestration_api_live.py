from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import httpx
import pytest
from fastapi import FastAPI

from triple_hybrid_rag.agents.orchestration_runtime import DurableOrchestrationRuntime
from triple_hybrid_rag.api.orchestration import (
    ORCHESTRATION_WORKFLOW_NAME,
    AuthorizedOrchestrationContext,
    _execution_binding_for_context,
    build_orchestration_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.types import RetrievalResult, SearchResult
from triple_hybrid_rag.workflows import AsyncDBWorkflowJobStore, WorkflowJobState

pytestmark = pytest.mark.integration


class FakeLoopRuntime:
    def __init__(self, *, fail_iteration_once: int | None = None) -> None:
        self.fail_iteration_once = fail_iteration_once
        self.failed: set[int] = set()
        self.calls: list[int] = []

    async def run_iteration(
        self, state: WorkflowJobState, *, iteration_index: int
    ) -> Mapping[str, Any]:
        self.calls.append(iteration_index)
        if iteration_index == self.fail_iteration_once and iteration_index not in self.failed:
            self.failed.add(iteration_index)
            raise RuntimeError(f"forced iteration failure {iteration_index}")
        results = list(state.metadata.get("orchestration_results") or [])
        if len(results) < iteration_index:
            results.append(
                {
                    "item": {
                        "item_id": f"item-{iteration_index}",
                        "objective": state.payload["objectives"][iteration_index - 1],
                        "tenant_id": state.tenant_id,
                    },
                    "success": True,
                }
            )
            state.metadata["orchestration_results"] = results
            state.metadata["orchestration_queue"] = []
        return {"iteration": iteration_index, "result": results[iteration_index - 1]}


def _database_url() -> str:
    value = os.environ.get("THR_ORCHESTRATION_LIVE_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not value:
        pytest.skip("live orchestration API test requires a synthetic PostgreSQL DATABASE_URL")
    if "54332" in value or "11434" in value or "8000" in value:
        pytest.skip("refusing to use protected local service ports for orchestration live test")
    return value


def _config() -> RAGConfig:
    return RAGConfig.model_validate({}).model_copy(update={"rag_loop_enabled": True})


def _app(pool: Any, *, tenant_id: str, runtime: FakeLoopRuntime) -> FastAPI:
    async def authorize(_request: Any) -> AuthorizedOrchestrationContext:
        return AuthorizedOrchestrationContext(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="user-a",
            pool=pool,
            runtime_factory=lambda **_kwargs: runtime,  # type: ignore[arg-type]
        )

    app = FastAPI()
    app.include_router(build_orchestration_router(authorize))
    return app


@pytest.mark.asyncio
async def test_live_pg_orchestration_resume_is_durable_and_tenant_scoped() -> None:
    database_url = _database_url()
    tenant_a = "loop_live_a_" + uuid4().hex
    tenant_b = "loop_live_b_" + uuid4().hex
    job_id = "loop-live-" + uuid4().hex
    runtime_a = FakeLoopRuntime(fail_iteration_once=2)

    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=2)
    assert pool is not None
    try:
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_a)
            await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_b)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app(pool, tenant_id=tenant_a, runtime=runtime_a)),
            base_url="http://test",
        ) as client:
            first = await client.post(
                "/v1/agents/loop",
                json={
                    "job_id": job_id,
                    "collection": "docs",
                    "max_iterations": 2,
                    "objectives": ["Verify Alpha", "Verify Beta"],
                },
            )
        assert first.status_code == 503
        assert runtime_a.calls == [1, 2]
    finally:
        await pool.close()

    runtime_b = FakeLoopRuntime()
    restarted_pool = await asyncpg.create_pool(database_url, min_size=1, max_size=2)
    assert restarted_pool is not None
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(restarted_pool, tenant_id=tenant_b, runtime=runtime_b)
            ),
            base_url="http://test",
        ) as client_b:
            missing = await client_b.get(f"/v1/agents/loop/{job_id}")
        assert missing.status_code == 404
        assert runtime_b.calls == []

        resumed_runtime = FakeLoopRuntime()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(restarted_pool, tenant_id=tenant_a, runtime=resumed_runtime)
            ),
            base_url="http://test",
        ) as client_a:
            resumed = await client_a.post(f"/v1/agents/loop/{job_id}/resume")
        assert resumed.status_code == 200
        payload = resumed.json()
        assert payload["job"]["status"] == "completed"
        assert payload["metadata"]["checkpoint_count"] == 2
        assert resumed_runtime.calls == [2]
        async with restarted_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT status, completed_steps, metadata
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = $3
                """,
                tenant_a,
                job_id,
                ORCHESTRATION_WORKFLOW_NAME,
            )
        assert row is not None
        assert row["status"] == "completed"
        completed_steps = row["completed_steps"]
        if isinstance(completed_steps, str):
            completed_steps = json.loads(completed_steps)
        assert completed_steps == ["loop_iteration_1", "loop_iteration_2"]
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert len(metadata["orchestration_results"]) == 2
    finally:
        async with restarted_pool.acquire() as conn:
            await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_a)
            await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_b)
        await restarted_pool.close()


class LiveFakeLLMProvider:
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


class LiveFakeRetrievalService:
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
            metadata={"trace_id": "live-runtime-trace"},
        )

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_live_pg_durable_runtime_persists_candidate_with_bound_provenance() -> None:
    database_url = _database_url()
    tenant_id = "loop_runtime_live_" + uuid4().hex
    job_id = "loop-runtime-live-" + uuid4().hex
    document_id = UUID("66666666-6666-6666-6666-666666666666")
    parent_id = UUID("77777777-7777-7777-7777-777777777777")
    chunk_id = UUID("44444444-4444-4444-4444-444444444444")
    occurrence_id = UUID("55555555-5555-5555-5555-555555555555")

    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=2)
    assert pool is not None
    try:
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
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
        state = WorkflowJobState(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name=ORCHESTRATION_WORKFLOW_NAME,
            payload={
                "tenant_id": tenant_id,
                "subject_id": "user-a",
                "collection": "docs",
                "objectives": ["Verify Alpha"],
                "initial_queue": [
                    {
                        "item_id": "item-live",
                        "objective": "Verify Alpha",
                        "tenant_id": tenant_id,
                        "source": "test",
                        "metadata": {"collection": "docs"},
                    }
                ],
            },
            metadata={"subject_id": "user-a", "collection": "docs"},
        )
        await AsyncDBWorkflowJobStore(pool).save(state)
        llm = LiveFakeLLMProvider()
        runtime = DurableOrchestrationRuntime(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="user-a",
            collection="docs",
            pool=pool,
            llm_provider=llm,
            retrieval_service_factory=LiveFakeRetrievalService,
        )

        result = await runtime.run_iteration(state, iteration_index=1)

        assert result["iteration"] == 1
        async with pool.acquire() as conn:
            fact = await conn.fetchrow(
                """
                SELECT tenant_id, document_id, chunk_id, occurrence_id, subject, predicate,
                       object_value, status, review_required, owner_id, evidence_ids, metadata
                FROM rag_candidate_facts
                WHERE tenant_id = $1
                """,
                tenant_id,
            )
            job = await conn.fetchrow(
                """
                SELECT metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2
                """,
                tenant_id,
                job_id,
            )
        assert fact is not None
        assert fact["tenant_id"] == tenant_id
        assert fact["document_id"] == document_id
        assert fact["chunk_id"] == chunk_id
        assert fact["occurrence_id"] == occurrence_id
        assert fact["subject"] == "Alpha"
        assert fact["predicate"] == "status"
        assert fact["object_value"] == "verified"
        assert fact["status"] == "candidate_pending"
        assert fact["review_required"] is True
        assert fact["owner_id"] == "user-a"
        assert list(fact["evidence_ids"]) == [str(occurrence_id)]
        metadata = fact["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert metadata["autopromoted"] is False
        assert metadata["evidence"][0]["occurrence_id"] == str(occurrence_id)
        assert metadata["evidence_links"][0]["evidence_id"] == str(occurrence_id)
        async with pool.acquire() as conn:
            evidence = await conn.fetchrow(
                "SELECT * FROM rag_evidence_links WHERE tenant_id = $1 AND evidence_id = $2",
                tenant_id,
                str(occurrence_id),
            )
        assert evidence is not None
        assert evidence["document_id"] == document_id
        assert evidence["chunk_id"] == chunk_id
        assert evidence["occurrence_id"] == occurrence_id
        assert evidence["owner_type"] == "chunk"
        assert evidence["owner_public_id"] == str(occurrence_id)
        assert job is not None
        job_metadata = job["metadata"]
        if isinstance(job_metadata, str):
            job_metadata = json.loads(job_metadata)
        assert len(job_metadata["orchestration_results"]) == 1
        assert job_metadata["orchestration_budget"]["llm_calls"] == 2
        assert len(llm.prompts) == 2
    finally:
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        await pool.close()


def _runtime_database_url() -> str:
    admin_url = _database_url()
    configured = os.environ.get("THR_ORCHESTRATION_LIVE_RUNTIME_DATABASE_URL")
    runtime_url = configured or admin_url.replace(
        "postgres:thr_synthetic_validation_only@",
        "thr_completion_login:thr_synthetic_runtime_only@",
    )
    if runtime_url == admin_url:
        pytest.skip("set THR_ORCHESTRATION_LIVE_RUNTIME_DATABASE_URL to a non-bypass runtime role")
    if "54332" in runtime_url or "11434" in runtime_url or "8000" in runtime_url:
        pytest.skip("refusing protected local service ports for orchestration runtime test")
    return runtime_url


async def _seed_live_runtime_fixture(conn: Any, *, tenant_id: str) -> dict[str, UUID]:
    ids = {
        "document_id": UUID("66666666-6666-6666-6666-666666666666"),
        "parent_id": UUID("77777777-7777-7777-7777-777777777777"),
        "chunk_id": UUID("44444444-4444-4444-4444-444444444444"),
        "occurrence_id": UUID("55555555-5555-5555-5555-555555555555"),
    }
    await conn.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
    await conn.execute(
        """
        INSERT INTO rag_documents (
            id, tenant_id, hash_sha256, file_name, collection, ingestion_status, metadata
        ) VALUES ($1, $2, $3, 'canonical.txt', 'docs', 'completed', '{}'::jsonb)
        """,
        ids["document_id"],
        tenant_id,
        "hash-" + tenant_id,
    )
    await conn.execute(
        """
        INSERT INTO rag_parent_chunks (
            id, tenant_id, document_id, index_in_document, text, token_count, metadata
        ) VALUES ($1, $2, $3, 0, 'Alpha parent', 2, '{}'::jsonb)
        """,
        ids["parent_id"],
        tenant_id,
        ids["document_id"],
    )
    await conn.execute(
        """
        INSERT INTO rag_child_chunks (
            id, tenant_id, parent_id, document_id, index_in_parent, text,
            token_count, content_hash, metadata
        ) VALUES ($1, $2, $3, $4, 0, 'Alpha is verified in the canonical occurrence.',
                  7, $5, '{}'::jsonb)
        """,
        ids["chunk_id"],
        tenant_id,
        ids["parent_id"],
        ids["document_id"],
        "chunk-" + tenant_id,
    )
    await conn.execute(
        """
        INSERT INTO rag_chunk_occurrences (
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, metadata
        ) VALUES ($1, $2, $3, $4, $5, $6, 0, 0, 'test/v1', '{}'::jsonb)
        """,
        ids["occurrence_id"],
        tenant_id,
        "occurrence-" + tenant_id,
        ids["document_id"],
        ids["parent_id"],
        ids["chunk_id"],
    )
    return ids


async def _cleanup_live_runtime_fixture(conn: Any, *, tenant_id: str) -> None:
    await conn.execute("DELETE FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)
    await conn.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)


def _actual_runtime_app(pool: Any, *, tenant_id: str, llm: LiveFakeLLMProvider) -> FastAPI:
    async def authorize(_request: Any) -> AuthorizedOrchestrationContext:
        return AuthorizedOrchestrationContext(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="user-a",
            pool=pool,
            runtime_factory=lambda **kwargs: DurableOrchestrationRuntime(
                **kwargs,
                llm_provider=llm,
                retrieval_service_factory=LiveFakeRetrievalService,
            ),
        )

    app = FastAPI()
    app.include_router(build_orchestration_router(authorize))
    return app


@pytest.mark.asyncio
async def test_live_pg_runtime_login_executes_under_rls_and_persists_candidate() -> None:
    admin_url = _database_url()
    runtime_url = _runtime_database_url()
    tenant_id = "loop_runtime_rls_" + uuid4().hex
    job_id = "loop-runtime-rls-" + uuid4().hex

    admin_pool = await asyncpg.create_pool(admin_url, min_size=1, max_size=2)
    runtime_pool = await asyncpg.create_pool(runtime_url, min_size=1, max_size=2)
    assert admin_pool is not None and runtime_pool is not None
    try:
        async with admin_pool.acquire() as conn:
            await _seed_live_runtime_fixture(conn, tenant_id=tenant_id)
            state = WorkflowJobState(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name=ORCHESTRATION_WORKFLOW_NAME,
                payload={
                    "tenant_id": tenant_id,
                    "subject_id": "user-a",
                    "collection": "docs",
                    "objectives": ["Verify Alpha"],
                    "initial_queue": [
                        {
                            "item_id": "item-live",
                            "objective": "Verify Alpha",
                            "tenant_id": tenant_id,
                            "source": "test",
                            "metadata": {"collection": "docs"},
                        }
                    ],
                },
                metadata={"subject_id": "user-a", "collection": "docs"},
            )
            await AsyncDBWorkflowJobStore(admin_pool).save(state)
        async with runtime_pool.acquire() as conn:
            role = await conn.fetchrow(
                "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
            )
            assert role is not None and not role["rolsuper"] and not role["rolbypassrls"]
            visible_without_context = await conn.fetchval(
                "SELECT count(*) FROM rag_documents WHERE tenant_id = $1", tenant_id
            )
        assert visible_without_context == 0

        llm = LiveFakeLLMProvider()
        runtime = DurableOrchestrationRuntime(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="user-a",
            collection="docs",
            pool=runtime_pool,
            llm_provider=llm,
            retrieval_service_factory=LiveFakeRetrievalService,
        )
        result = await runtime.run_iteration(state, iteration_index=1)

        assert result["iteration"] == 1
        async with admin_pool.acquire() as conn:
            fact_count = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
            )
            evidence_count = await conn.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
            fact = await conn.fetchrow(
                """
                SELECT status, occurrence_id, evidence_ids, metadata
                FROM rag_candidate_facts WHERE tenant_id = $1
                """,
                tenant_id,
            )
        assert fact_count == 1
        assert evidence_count == 1
        assert fact is not None
        assert fact["status"] == "candidate_pending"
        assert str(fact["occurrence_id"]) == "55555555-5555-5555-5555-555555555555"
        assert list(fact["evidence_ids"]) == ["55555555-5555-5555-5555-555555555555"]
        metadata = fact["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert metadata["autopromoted"] is False
        assert (
            metadata["evidence"][0]["content"] == "Alpha is verified in the canonical occurrence."
        )
        assert metadata["evidence_links"][0]["evidence_id"] == fact["evidence_ids"][0]
        async with admin_pool.acquire() as conn:
            evidence_count = await conn.fetchval(
                """SELECT count(*) FROM rag_candidate_facts f
                   JOIN rag_evidence_links e ON e.tenant_id = f.tenant_id
                       AND e.evidence_id = ANY(f.evidence_ids)
                       AND e.document_id = f.document_id
                       AND e.chunk_id = f.chunk_id AND e.occurrence_id = f.occurrence_id
                   WHERE f.tenant_id = $1""",
                tenant_id,
            )
        assert evidence_count == 1
        async with runtime_pool.acquire() as conn:
            assert (
                await conn.fetchval(
                    "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
                )
                == 0
            )
    finally:
        async with admin_pool.acquire() as conn:
            await _cleanup_live_runtime_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()


@pytest.mark.asyncio
async def test_live_pg_runtime_runner_recovers_expired_lease_with_runtime_login() -> None:
    admin_url = _database_url()
    runtime_url = _runtime_database_url()
    tenant_id = "loop_runtime_expired_" + uuid4().hex
    job_id = "loop-runtime-expired-" + uuid4().hex

    admin_pool = await asyncpg.create_pool(admin_url, min_size=1, max_size=2)
    runtime_pool = await asyncpg.create_pool(runtime_url, min_size=1, max_size=2)
    assert admin_pool is not None and runtime_pool is not None
    binding = _execution_binding_for_context(
        AuthorizedOrchestrationContext(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="user-a",
            collection="docs",
            pool=runtime_pool,
        )
    )
    try:
        async with admin_pool.acquire() as conn:
            await _seed_live_runtime_fixture(conn, tenant_id=tenant_id)
            await conn.execute(
                """
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step, completed_steps,
                    payload, metadata, attempts, max_attempts, lease_owner, lease_expires_at,
                    updated_at
                ) VALUES (
                    $1, $2, $3, 'running', 'loop_iteration_1', '[]'::jsonb,
                    $4::jsonb, $5::jsonb, '{}'::jsonb, 3, 'stale-worker',
                    TIMEZONE('utc', NOW()) - INTERVAL '5 minutes', TIMEZONE('utc', NOW())
                )
                """,
                job_id,
                tenant_id,
                ORCHESTRATION_WORKFLOW_NAME,
                json.dumps(
                    {
                        "tenant_id": tenant_id,
                        "subject_id": "user-a",
                        "collection": "docs",
                        "objectives": ["Verify Alpha"],
                        "max_iterations": 1,
                        "initial_queue": [
                            {
                                "item_id": "item-live",
                                "objective": "Verify Alpha",
                                "tenant_id": tenant_id,
                                "source": "test",
                                "metadata": {"collection": "docs"},
                            }
                        ],
                    }
                ),
                json.dumps(
                    {"subject_id": "user-a", "collection": "docs", "execution_binding": binding}
                ),
            )
        llm = LiveFakeLLMProvider()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_actual_runtime_app(runtime_pool, tenant_id=tenant_id, llm=llm)
            ),
            base_url="http://test",
        ) as client:
            response = await client.post(f"/v1/agents/loop/{job_id}/resume")

        assert response.status_code == 200, response.json()
        assert response.json()["job"]["status"] == "completed"
        async with admin_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT status, lease_owner, completed_steps
                FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2
                """,
                tenant_id,
                job_id,
            )
            fact_count = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
            )
            evidence_count = await conn.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
        assert row is not None
        assert row["status"] == "completed"
        assert row["lease_owner"] is None
        completed_steps = row["completed_steps"]
        if isinstance(completed_steps, str):
            completed_steps = json.loads(completed_steps)
        assert completed_steps == ["loop_iteration_1"]
        assert fact_count == 1
        assert evidence_count == 1
        assert len(llm.prompts) == 2
    finally:
        async with admin_pool.acquire() as conn:
            await _cleanup_live_runtime_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()


@pytest.mark.asyncio
async def test_live_pg_runtime_cancelled_checkpoint_rolls_back_candidate() -> None:
    admin_url = _database_url()
    runtime_url = _runtime_database_url()
    tenant_id = "loop_runtime_cancel_" + uuid4().hex
    job_id = "loop-runtime-cancel-" + uuid4().hex
    trigger_name = "tmp_cancel_candidate_" + uuid4().hex
    function_name = "tmp_cancel_candidate_fn_" + uuid4().hex

    admin_pool = await asyncpg.create_pool(admin_url, min_size=1, max_size=2)
    runtime_pool = await asyncpg.create_pool(runtime_url, min_size=1, max_size=2)
    assert admin_pool is not None and runtime_pool is not None
    try:
        async with admin_pool.acquire() as conn:
            await _seed_live_runtime_fixture(conn, tenant_id=tenant_id)
            state = WorkflowJobState(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name=ORCHESTRATION_WORKFLOW_NAME,
                payload={
                    "tenant_id": tenant_id,
                    "subject_id": "user-a",
                    "collection": "docs",
                    "objectives": ["Verify Alpha"],
                    "initial_queue": [
                        {
                            "item_id": "item-live",
                            "objective": "Verify Alpha",
                            "tenant_id": tenant_id,
                            "source": "test",
                            "metadata": {"collection": "docs"},
                        }
                    ],
                },
                metadata={"subject_id": "user-a", "collection": "docs"},
            )
            await AsyncDBWorkflowJobStore(admin_pool).save(state)
            await conn.execute(
                f"""
                CREATE OR REPLACE FUNCTION {function_name}() RETURNS trigger AS $$
                BEGIN
                    IF NEW.tenant_id = TG_ARGV[0] THEN
                        UPDATE rag_workflow_jobs
                        SET status = 'cancelled', error = 'cancelled_during_candidate_write'
                        WHERE tenant_id = NEW.tenant_id AND job_id = TG_ARGV[1];
                    END IF;
                    RETURN NEW;
                END;
                $$ LANGUAGE plpgsql
                """
            )
            tenant_literal = tenant_id.replace("'", "''")
            job_literal = job_id.replace("'", "''")
            await conn.execute(
                f"""
                CREATE TRIGGER {trigger_name}
                AFTER INSERT ON rag_candidate_facts
                FOR EACH ROW EXECUTE FUNCTION {function_name}('{tenant_literal}', '{job_literal}')
                """
            )
        llm = LiveFakeLLMProvider()
        runtime = DurableOrchestrationRuntime(
            config=_config(),
            tenant_id=tenant_id,
            subject_id="user-a",
            collection="docs",
            pool=runtime_pool,
            llm_provider=llm,
            retrieval_service_factory=LiveFakeRetrievalService,
        )

        with pytest.raises(RuntimeError, match="checkpoint failed"):
            await runtime.run_iteration(state, iteration_index=1)

        async with admin_pool.acquire() as conn:
            fact_count = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
            )
            evidence_count = await conn.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
            row = await conn.fetchrow(
                "SELECT status, metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_id,
                job_id,
            )
        assert fact_count == 0
        assert evidence_count == 0
        assert row is not None
        assert row["status"] != "cancelled"
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert metadata["orchestration_budget"]["llm_calls"] == 2
        assert "orchestration_results" not in metadata
    finally:
        async with admin_pool.acquire() as conn:
            await conn.execute(f"DROP TRIGGER IF EXISTS {trigger_name} ON rag_candidate_facts")
            await conn.execute(f"DROP FUNCTION IF EXISTS {function_name}()")
            await _cleanup_live_runtime_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()


@pytest.mark.asyncio
async def test_live_pg_two_runtime_runners_do_not_duplicate_candidate_for_same_job() -> None:
    admin_url = _database_url()
    runtime_url = _runtime_database_url()
    tenant_id = "loop_runtime_race_" + uuid4().hex
    job_id = "loop-runtime-race-" + uuid4().hex
    idem = "loop-runtime-race-key-" + uuid4().hex

    admin_pool = await asyncpg.create_pool(admin_url, min_size=1, max_size=2)
    runtime_pool = await asyncpg.create_pool(runtime_url, min_size=1, max_size=4)
    assert admin_pool is not None and runtime_pool is not None
    try:
        async with admin_pool.acquire() as conn:
            await _seed_live_runtime_fixture(conn, tenant_id=tenant_id)
        llm = LiveFakeLLMProvider()
        app = _actual_runtime_app(runtime_pool, tenant_id=tenant_id, llm=llm)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            responses = await asyncio.gather(
                client.post(
                    "/v1/agents/loop",
                    json={
                        "job_id": job_id,
                        "idempotency_key": idem,
                        "collection": "docs",
                        "max_iterations": 1,
                        "objectives": ["Verify Alpha"],
                    },
                ),
                client.post(
                    "/v1/agents/loop",
                    json={
                        "job_id": job_id,
                        "idempotency_key": idem,
                        "collection": "docs",
                        "max_iterations": 1,
                        "objectives": ["Verify Alpha"],
                    },
                ),
            )
        status_codes = sorted(response.status_code for response in responses)
        assert status_codes[0] in {201, 503}
        assert status_codes[1] in {201, 503}
        assert 201 in status_codes
        async with admin_pool.acquire() as conn:
            fact_count = await conn.fetchval(
                "SELECT count(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
            )
            evidence_count = await conn.fetchval(
                "SELECT count(*) FROM rag_evidence_links WHERE tenant_id = $1", tenant_id
            )
            job_count = await conn.fetchval(
                "SELECT count(*) FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_id,
                job_id,
            )
            row = await conn.fetchrow(
                "SELECT metadata FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_id,
                job_id,
            )
        assert fact_count == 1
        assert evidence_count == 1
        assert job_count == 1
        assert len(llm.prompts) == 2
        assert row is not None
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        assert len(metadata["orchestration_results"]) == 1
    finally:
        async with admin_pool.acquire() as conn:
            await _cleanup_live_runtime_fixture(conn, tenant_id=tenant_id)
        await runtime_pool.close()
        await admin_pool.close()
