from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.answer_filing import (
    AuthorizedAnswerFilingContext,
    build_answer_filing_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.answer_to_corpus import AnswerToCorpus


def _client(
    *,
    tenant_id: str = "tenant-a",
    subject_id: str = "subject-a",
    corpus: Any | None = None,
    config: RAGConfig | None = None,
    pool: Any | None = None,
    filing_allowed: bool = True,
) -> TestClient:
    cfg = config or RAGConfig(_env_file=None, rag_answer_corpus_enabled=True)
    local_corpus = corpus or AnswerToCorpus(config=cfg)

    async def authorize(_: Any) -> AuthorizedAnswerFilingContext:
        return AuthorizedAnswerFilingContext(
            config=cfg,
            tenant_id=tenant_id,
            subject_id=subject_id,
            corpus=local_corpus if pool is None else None,
            pool=pool,
            filing_allowed=filing_allowed,
        )

    app = FastAPI()
    app.include_router(build_answer_filing_router(authorize))
    return TestClient(app)


def test_answer_filing_api_ingest_search_export_delete_without_body_scope_spoofing() -> None:
    corpus = AnswerToCorpus(config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True))
    client_a = _client(tenant_id="tenant-a", subject_id="subject-a", corpus=corpus)
    client_b = _client(tenant_id="tenant-b", subject_id="subject-a", corpus=corpus)
    client_subject_b = _client(tenant_id="tenant-a", subject_id="subject-b", corpus=corpus)

    spoofed = client_a.post(
        "/v1/answer-corpus",
        json={
            "answer_text": "tenant alpha answer",
            "confidence": 0.91,
            "tenant_id": "tenant-b",
            "subject_id": "subject-b",
        },
    )
    assert spoofed.status_code == 422

    created = client_a.post(
        "/v1/answer-corpus",
        json={
            "answer_text": "Tenant alpha answer cites source one.",
            "confidence": 0.91,
            "sources": ["doc-1", "chunk-1"],
            "metadata": {"source_trace_id": "trace-1", "subject_id": "spoofed"},
            "idempotency_key": "answer-api-key",
        },
    )
    assert created.status_code == 201, created.text
    entry = created.json()["entry"]
    assert entry["tenant_id"] == "tenant-a"
    assert entry["subject_id"] == "subject-a"
    assert entry["metadata"] == {"source_trace_id": "trace-1"}

    replay = client_a.post(
        "/v1/answer-corpus",
        json={
            "answer_text": "Tenant alpha answer cites source one.",
            "confidence": 0.91,
            "sources": ["doc-1", "chunk-1"],
            "metadata": {"source_trace_id": "trace-1"},
            "idempotency_key": "answer-api-key",
        },
    )
    assert replay.status_code == 201
    assert replay.json()["entry_id"] == created.json()["entry_id"]

    found = client_a.post("/v1/answer-corpus/search", json={"query": "alpha source", "top_k": 5})
    assert found.status_code == 200
    assert [item["entry_id"] for item in found.json()["entries"]] == [created.json()["entry_id"]]
    assert (
        client_b.post("/v1/answer-corpus/search", json={"query": "alpha", "top_k": 5}).json()[
            "entries"
        ]
        == []
    )
    assert (
        client_subject_b.post(
            "/v1/answer-corpus/search", json={"query": "alpha", "top_k": 5}
        ).json()["entries"]
        == []
    )

    exported = client_a.get("/v1/answer-corpus/export")
    assert [item["entry_id"] for item in exported.json()["entries"]] == [created.json()["entry_id"]]

    deleted = client_a.delete(f"/v1/answer-corpus/{created.json()['entry_id']}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert (
        client_a.post("/v1/answer-corpus/search", json={"query": "alpha", "top_k": 5}).json()[
            "entries"
        ]
        == []
    )


def test_answer_filing_api_enforces_context_flag_policy_and_dependencies() -> None:
    disabled = _client(config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=False))
    assert (
        disabled.post("/v1/answer-corpus", json={"answer_text": "x", "confidence": 1.0}).status_code
        == 403
    )

    denied = _client(filing_allowed=False)
    assert (
        denied.post("/v1/answer-corpus", json={"answer_text": "x", "confidence": 1.0}).status_code
        == 403
    )

    app = FastAPI()
    app.include_router(build_answer_filing_router())
    missing_auth = TestClient(app).post(
        "/v1/answer-corpus", json={"answer_text": "x", "confidence": 1.0}
    )
    assert missing_auth.status_code == 503

    async def authorize_without_store(_: Any) -> AuthorizedAnswerFilingContext:
        return AuthorizedAnswerFilingContext(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            tenant_id="tenant-a",
            subject_id="subject-a",
        )

    app_without_pool = FastAPI()
    app_without_pool.include_router(build_answer_filing_router(authorize_without_store))
    missing_dependency = TestClient(app_without_pool).post(
        "/v1/answer-corpus", json={"answer_text": "x", "confidence": 1.0}
    )
    assert missing_dependency.status_code == 503


@pytest.fixture
def live_answer_filing_dsn() -> Iterator[str]:
    if os.getenv("THR_RUN_LIVE_ANSWER_CORPUS") != "1":
        pytest.skip("set THR_RUN_LIVE_ANSWER_CORPUS=1 to run live answer filing API checks")
    dsn = os.getenv(
        "THR_ANSWER_CORPUS_LIVE_DSN",
        "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
    )
    if ":55439/" not in dsn:
        pytest.skip("answer filing live test only runs against the synthetic 55439 database")
    yield dsn


@pytest.mark.asyncio
async def test_answer_filing_api_live_postgres_restart_idempotent_tenant_scoped(
    live_answer_filing_dsn: str,
) -> None:
    import asyncpg
    from httpx import ASGITransport, AsyncClient

    from triple_hybrid_rag.tenant import TenantScopedPool

    raw_pool = await asyncpg.create_pool(live_answer_filing_dsn, min_size=1, max_size=2)
    tenant_id = f"answer-filing-api-{uuid.uuid4().hex[:10]}"
    other_tenant_id = f"{tenant_id}-other"
    subject_id = "subject-live"
    scoped_pool = TenantScopedPool(raw_pool, tenant_id)
    other_scoped_pool = TenantScopedPool(raw_pool, other_tenant_id)

    async def authorize(_: Any) -> AuthorizedAnswerFilingContext:
        return AuthorizedAnswerFilingContext(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            tenant_id=tenant_id,
            subject_id=subject_id,
            pool=scoped_pool,
        )

    async def authorize_other(_: Any) -> AuthorizedAnswerFilingContext:
        return AuthorizedAnswerFilingContext(
            config=RAGConfig(_env_file=None, rag_answer_corpus_enabled=True),
            tenant_id=other_tenant_id,
            subject_id=subject_id,
            pool=other_scoped_pool,
        )

    app = FastAPI()
    app.include_router(build_answer_filing_router(authorize))
    other_app = FastAPI()
    other_app.include_router(build_answer_filing_router(authorize_other))
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            created = await client.post(
                "/v1/answer-corpus",
                json={
                    "answer_text": "Live filed answers survive API restart.",
                    "confidence": 0.97,
                    "sources": ["doc-live", "chunk-live"],
                    "metadata": {"source_trace_id": "trace-live"},
                    "idempotency_key": "answer-filing-api-live-key",
                },
            )
            assert created.status_code == 201, created.text
            entry_id = created.json()["entry_id"]
            replay = await client.post(
                "/v1/answer-corpus",
                json={
                    "answer_text": "Live filed answers survive API restart.",
                    "confidence": 0.97,
                    "sources": ["doc-live", "chunk-live"],
                    "metadata": {"source_trace_id": "trace-live"},
                    "idempotency_key": "answer-filing-api-live-key",
                },
            )
            assert replay.status_code == 201, replay.text
            assert replay.json()["entry_id"] == entry_id

            async with scoped_pool.acquire() as connection:
                count = await connection.fetchval(
                    """
                    SELECT count(*)
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1
                      AND workflow_name = 'answer_to_corpus'
                      AND idempotency_key = 'answer-filing-api-live-key'
                    """,
                    tenant_id,
                )
            assert count == 1

        # New ASGI client/app simulates process restart while using the same durable pool.
        restart_app = FastAPI()
        restart_app.include_router(build_answer_filing_router(authorize))
        async with AsyncClient(
            transport=ASGITransport(app=restart_app), base_url="http://test"
        ) as restarted:
            found = await restarted.post(
                "/v1/answer-corpus/search", json={"query": "restart filed", "top_k": 5}
            )
            assert found.status_code == 200, found.text
            assert [item["entry_id"] for item in found.json()["entries"]] == [entry_id]

        async with AsyncClient(
            transport=ASGITransport(app=other_app), base_url="http://test"
        ) as other_client:
            missing = await other_client.post(
                "/v1/answer-corpus/search", json={"query": "restart filed", "top_k": 5}
            )
            assert missing.status_code == 200, missing.text
            assert missing.json()["entries"] == []

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            deleted = await client.delete(f"/v1/answer-corpus/{entry_id}")
            assert deleted.status_code == 200, deleted.text
            assert deleted.json()["deleted"] is True
    finally:
        async with scoped_pool.acquire() as connection:
            await connection.execute(
                "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id
            )
        async with other_scoped_pool.acquire() as connection:
            await connection.execute(
                "DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", other_tenant_id
            )
        await raw_pool.close()
