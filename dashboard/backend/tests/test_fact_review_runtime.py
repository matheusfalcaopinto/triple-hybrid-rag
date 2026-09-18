from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import asyncpg
import pytest
from fastapi import HTTPException

from dashboard.backend.fact_review_runtime import (
    FactReviewRuntime,
    _candidate_fact_payload,
    _candidate_from_payload,
    _evidence_from_row,
    _review_failed_gates,
    build_fact_review_runtime,
    enrich_candidate_fact_review_payloads,
    review_candidate_fact_transition,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    candidate_evidence_fingerprint,
    stable_candidate_fact_id,
)
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantScopedPool


def _live_dsn() -> str:
    if os.getenv("THR_RUN_LIVE_REVIEW_QUEUE") != "1":
        pytest.skip("set THR_RUN_LIVE_REVIEW_QUEUE=1 to run live review queue tests")
    dsn = os.getenv("THR_COMPLETION_DATABASE_URL")
    if not dsn:
        pytest.skip("set THR_COMPLETION_DATABASE_URL to the synthetic 55439 database")
    assert dsn is not None
    if ":55439/" not in dsn:
        pytest.skip("fact review runtime live test only runs against synthetic 55439 database")
    return dsn


def _evidence(tenant_id: str, evidence_id: str, source: str) -> EvidenceLink:
    quote = f"Acme relation evidence {source}."
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=f"owner:{evidence_id}",
        document_id=f"doc:{source}",
        chunk_id=f"chunk:{source}",
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=len(quote)),
        weight=0.9,
        extractor_id="entity-relation-extractor",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=datetime(2026, 4, 29, 12, 0, 0),
        metadata={"quote": quote, "source_uri": f"fixture://{tenant_id}/{source}"},
    )


def _candidate(
    tenant_id: str,
    source: str,
    evidence_links: list[EvidenceLink],
    *,
    status: CandidateFactStatus = CandidateFactStatus.REVIEW_REQUIRED,
    occurrence_id: str | None = None,
) -> CandidateFactRecord:
    fact_id = stable_candidate_fact_id(
        tenant_id=tenant_id,
        subject="Acme Corp",
        predicate="RELATED_TO",
        object_value="Project Atlas",
        chunk_id=source,
    )
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=f"doc:{source}",
        chunk_id=f"chunk:{source}",
        subject="Acme Corp",
        predicate="RELATED_TO",
        object_value="Project Atlas",
        confidence=0.91,
        evidence_links=evidence_links,
        extractor_id="entity-relation-extractor",
        extractor_version="candidate-fact-v1",
        model_id="local-test-model",
        provider="local-test",
        provider_version="v1",
        occurrence_id=occurrence_id,
        status=status,
        review_required=status == CandidateFactStatus.REVIEW_REQUIRED,
        metadata={"source_span_id": f"span:{source}"},
    )


def test_candidate_fact_payload_includes_occurrence_id() -> None:
    candidate = _candidate(
        "tenant-a",
        "payload-source",
        [],
        occurrence_id="occurrence-payload-1",
    )

    payload = _candidate_fact_payload(candidate)

    assert payload["occurrence_id"] == "occurrence-payload-1"


def test_candidate_fact_payload_routes_evidence_fingerprint_and_source_count_metadata() -> None:
    candidate = _candidate(
        "tenant-a",
        "payload-source-count",
        [
            _evidence("tenant-a", "ev-payload-a", "payload-a"),
            _evidence("tenant-a", "ev-payload-b", "payload-b"),
        ],
    )

    payload = _candidate_fact_payload(candidate)

    assert payload["evidence_fingerprint"]
    assert payload["source_count"] == 2
    assert payload["independent_evidence_count"] == 2
    assert payload["metadata"]["evidence_fingerprint"] == payload["evidence_fingerprint"]
    assert payload["metadata"]["source_count"] == 2
    assert payload["metadata"]["independent_evidence_count"] == 2


class _FakeReviewStore:
    def __init__(self, candidate: CandidateFactRecord) -> None:
        self.candidate = candidate
        self.events: list[str] = []

    @asynccontextmanager
    async def transaction(self, tenant_id: str):
        assert tenant_id == self.candidate.tenant_id
        yield self

    async def acquire_candidate_lock(self, tenant_id: str, fact_id: str) -> None:
        assert tenant_id == self.candidate.tenant_id
        assert fact_id == self.candidate.fact_id
        self.events.append("lock")

    async def get_candidate(self, fact_id: str) -> CandidateFactRecord | None:
        self.events.append("get")
        return self.candidate if fact_id == self.candidate.fact_id else None

    async def save_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        self.candidate = candidate
        return candidate


async def test_build_fact_review_runtime_uses_backend_auth_subject_and_effective_config() -> None:
    calls: list[tuple[str, Any]] = []
    request = SimpleNamespace(headers={"X-Tenant-ID": "tenant-a"})
    pool = object()
    config = cast(
        RAGConfig,
        cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="", default_tenant_id="tenant-a"),
    )

    async def authorize(req: Any, *, pool: Any) -> str:
        calls.append(("authorize", req))
        assert pool is not None
        return "tenant-a"

    def subject(req: Any) -> str:
        calls.append(("subject", req))
        return "alice"

    async def effective(pool_arg: Any, tenant_id: str) -> RAGConfig:
        calls.append(("effective", tenant_id))
        assert pool_arg is pool
        return config

    def content(pool_arg: Any, tenant_id: str) -> object:
        calls.append(("content", tenant_id))
        assert pool_arg is pool
        return "tenant-scoped-pool"

    runtime = await build_fact_review_runtime(
        request,
        db_pool=pool,
        authorize_tenant=authorize,
        review_subject_from_request=subject,
        effective_config_for_tenant=effective,
        content_pool_for_tenant=content,
    )

    assert runtime == FactReviewRuntime(
        pool="tenant-scoped-pool", tenant_id="tenant-a", reviewed_by="alice", config=config
    )
    assert [name for name, _ in calls] == ["authorize", "subject", "effective", "content"]


class _LegacyEvidenceConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    async def fetch(self, *_args: Any) -> list[dict[str, Any]]:
        return self.rows


@pytest.mark.asyncio
async def test_review_read_hydration_uses_transition_evidence_fallbacks_for_legacy_rows() -> None:
    candidate = _candidate("tenant-a", "legacy-read", [])
    candidate.model_id = "candidate-model"
    candidate.provider = "candidate-provider"
    candidate.provider_version = "candidate-revision"
    candidate.metadata["evidence_ids"] = ["legacy-ev-1"]
    legacy_row = {
        "evidence_id": "legacy-ev-1",
        "tenant_id": candidate.tenant_id,
        "owner_type": "candidate_fact",
        "owner_public_id": candidate.fact_id,
        "owner_id": None,
        "document_id": candidate.document_id,
        "chunk_id": candidate.chunk_id,
        "occurrence_id": None,
        "page_no": 7,
        "span_start": 12,
        "span_end": 34,
        "confidence": 0.77,
        "extractor_id": candidate.extractor_id,
        "model_id": None,
        "provider": None,
        "provider_version": None,
        "citation_label": None,
        "metadata": {},
        "created_at": candidate.created_at,
    }
    payload = _candidate_fact_payload(candidate)

    await enrich_candidate_fact_review_payloads(
        _LegacyEvidenceConnection([legacy_row]),
        tenant_id=candidate.tenant_id,
        config=cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="")),
        candidate_facts=[payload],
    )

    transition_candidate = _candidate_from_payload(payload, [])
    transition_candidate.evidence_links = [_evidence_from_row(transition_candidate, legacy_row)]
    assert payload["evidence_fingerprint"] == candidate_evidence_fingerprint(transition_candidate)
    [hydrated] = payload["metadata"]["evidence_links"]
    assert hydrated["owner_type"] == "relation"
    assert hydrated["model_id"] == "candidate-model"
    assert hydrated["provider"] == "candidate-provider"
    assert hydrated["provider_version"] == "candidate-revision"
    assert hydrated["span_offsets"] == {
        "page_start": 7,
        "page_end": 7,
        "char_start": 12,
        "char_end": 34,
    }


@pytest.mark.asyncio
async def test_fact_review_runtime_same_document_chunks_do_not_satisfy_corroboration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _evidence("tenant-a", "ev-same-doc-a", "same-doc")
    second = replace(
        _evidence("tenant-a", "ev-same-doc-b", "same-doc"),
        chunk_id="chunk:same-doc-other",
    )
    candidate = _candidate("tenant-a", "same-doc-review", [first, second])

    failed_gates = await _review_failed_gates(
        _FakeReviewStore(candidate),
        candidate,
        "tenant-a",
        new_status="approved",
        config=cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="")),
    )

    assert failed_gates == ["needs_corroboration"]


@pytest.mark.asyncio
async def test_fact_review_runtime_locks_candidate_before_loading_for_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _candidate(
        "tenant-a",
        "lock-before-load",
        [],
        status=CandidateFactStatus.PROMOTED,
    )
    candidate.promoted_relation_id = "relation-existing"
    fake_store = _FakeReviewStore(candidate)
    monkeypatch.setattr(
        "dashboard.backend.fact_review_runtime.AsyncPostgresGraphFactStore",
        lambda _pool: fake_store,
    )
    runtime = FactReviewRuntime(
        pool=object(),
        tenant_id="tenant-a",
        reviewed_by="alice",
        config=cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="")),
    )

    await review_candidate_fact_transition(
        candidate.fact_id,
        runtime=runtime,
        new_status="promoted",
        reason="retry",
        expected_status="approved",
    )

    assert fake_store.events[:2] == ["lock", "get"]


@pytest.mark.asyncio
async def test_fact_review_runtime_manual_single_source_approval_requires_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _candidate("tenant-a", "manual-fingerprint", [])
    fake_store = _FakeReviewStore(candidate)
    monkeypatch.setattr(
        "dashboard.backend.fact_review_runtime.AsyncPostgresGraphFactStore",
        lambda _pool: fake_store,
    )
    runtime = FactReviewRuntime(
        pool=object(),
        tenant_id="tenant-a",
        reviewed_by="alice",
        config=cast(
            RAGConfig,
            cast(Any, RAGConfig)(
                _env_file=None,
                rag_config_toml_path="",
                rag_graph_promotion_policy="manual_single_source_v1",
            ),
        ),
    )

    with pytest.raises(HTTPException) as blocked:
        await review_candidate_fact_transition(
            candidate.fact_id,
            runtime=runtime,
            new_status="approved",
            reason="reviewed",
        )

    assert blocked.value.status_code == 409
    assert blocked.value.detail == {
        "reason": "expected_fingerprint_required",
        "promotion_policy": "manual_single_source_v1",
    }


@pytest.mark.asyncio
async def test_fact_review_runtime_promote_retry_is_idempotent_before_expected_status_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _candidate(
        "tenant-a",
        "already-promoted",
        [],
        status=CandidateFactStatus.PROMOTED,
    )
    candidate.promoted_relation_id = "relation-existing"
    fake_store = _FakeReviewStore(candidate)
    monkeypatch.setattr(
        "dashboard.backend.fact_review_runtime.AsyncPostgresGraphFactStore",
        lambda _pool: fake_store,
    )
    runtime = FactReviewRuntime(
        pool=object(),
        tenant_id="tenant-a",
        reviewed_by="alice",
        config=cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="")),
    )

    result = await review_candidate_fact_transition(
        candidate.fact_id,
        runtime=runtime,
        new_status="promoted",
        reason="retry",
        expected_status="approved",
    )

    body = result["candidate_fact"]
    assert body["status"] == "promoted"
    assert body["promoted_relation_id"] == "relation-existing"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fact_review_runtime_approve_preserves_metadata_and_guardrails() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant = f"fact-review-approve-{uuid4().hex}"
    try:
        store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        candidate = _candidate(tenant, "no-evidence", [])
        await store.save_candidate(candidate)
        runtime = FactReviewRuntime(
            pool=TenantScopedPool(raw_pool, tenant),
            tenant_id=tenant,
            reviewed_by="alice",
            config=cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="")),
        )

        with pytest.raises(HTTPException) as blocked:
            await review_candidate_fact_transition(
                candidate.fact_id,
                runtime=runtime,
                new_status="approved",
                reason="reviewed",
            )
        assert blocked.value.status_code == 409
        assert blocked.value.detail == {
            "reason": "override_required",
            "failed_gates": ["missing_evidence", "needs_corroboration"],
        }

        approved = await review_candidate_fact_transition(
            candidate.fact_id,
            runtime=runtime,
            new_status="approved",
            reason="reviewed",
            override_reason="manual source accepted",
        )

        body = approved["candidate_fact"]
        assert body["status"] == "approved"
        assert body["metadata"]["source_span_id"] == "span:no-evidence"
        assert body["metadata"]["review_reason"] == "reviewed"
        assert body["metadata"]["override"] == {
            "reason": "manual source accepted",
            "failed_gates": ["missing_evidence", "needs_corroboration"],
        }
    finally:
        await raw_pool.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fact_review_runtime_promote_uses_graph_service_and_is_idempotent() -> None:
    raw_pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant = f"fact-review-promote-{uuid4().hex}"
    try:
        store = AsyncPostgresGraphFactStore(TenantScopedPool(raw_pool, tenant))
        candidate = _candidate(
            tenant,
            "approved-source",
            [
                _evidence(tenant, "ev-runtime-a", "runtime-a"),
                _evidence(tenant, "ev-runtime-b", "runtime-b"),
            ],
            status=CandidateFactStatus.APPROVED,
        )
        await store.save_candidate(candidate)
        runtime = FactReviewRuntime(
            pool=TenantScopedPool(raw_pool, tenant),
            tenant_id=tenant,
            reviewed_by="alice",
            config=cast(RAGConfig, cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path="")),
        )

        promoted = await review_candidate_fact_transition(
            candidate.fact_id,
            runtime=runtime,
            new_status="promoted",
            reason="approved by reviewer",
            expected_status="approved",
        )
        repeated = await review_candidate_fact_transition(
            candidate.fact_id,
            runtime=runtime,
            new_status="promoted",
            reason="retry",
            expected_status="promoted",
        )

        first_body = promoted["candidate_fact"]
        second_body = repeated["candidate_fact"]
        assert first_body["status"] == "promoted"
        assert second_body["promoted_relation_id"] == first_body["promoted_relation_id"]
        async with TenantScopedPool(raw_pool, tenant).acquire() as conn:
            relation_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_relations
                WHERE tenant_id = $1 AND metadata->>'graph_fact_promotion' = 'true'
                """,
                tenant,
            )
            review_audit_count = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1 AND resource_id = $2
                  AND metadata->>'contract' = 'graph_fact_promotion.review_audit.v1'
                """,
                tenant,
                candidate.fact_id,
            )
        assert relation_count == 1
        assert review_audit_count >= 1
    finally:
        await raw_pool.close()
