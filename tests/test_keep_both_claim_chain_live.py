"""Native PostgreSQL proof for keep-both promotion conflict claim chains.

The test is explicitly opt-in and must run only against the isolated synthetic
PostgreSQL database selected by the environment guard below. It creates and
cleans only generated tenants.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from importlib.util import find_spec
from urllib.parse import urlparse
from uuid import uuid4

import pytest

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    Claim,
    ClaimReviewStatus,
    EvidenceLink,
    SpanOffsets,
)
from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord, GraphFactPromotionService
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository
from triple_hybrid_rag.tenant import TenantScopedPool

RUN_ENV = "THR_KEEP_BOTH_CLAIM_CHAIN_LIVE"
RUNTIME_DSN_ENV = "THR_KEEP_BOTH_CLAIM_CHAIN_RUNTIME_DSN"
PROVISION_DSN_ENV = "THR_KEEP_BOTH_CLAIM_CHAIN_PROVISION_DSN"
EXPECTED_DB_ENV = "THR_KEEP_BOTH_CLAIM_CHAIN_EXPECTED_DB"
CREATED_AT = datetime(2026, 9, 12, 12, 0, tzinfo=UTC)
CONNECT_TIMEOUT_SECONDS = 5.0
COMMAND_TIMEOUT_SECONDS = 10.0
POOL_CLOSE_TIMEOUT_SECONDS = 5.0


def _require_asyncpg() -> object:
    if os.getenv(RUN_ENV) != "1":
        pytest.skip(f"set {RUN_ENV}=1 to run native keep-both claim-chain proof")
    if find_spec("asyncpg") is None:
        pytest.fail("asyncpg is required when native keep-both claim-chain proof is enabled")
    import asyncpg  # type: ignore[import-not-found]

    return asyncpg


def _dsn_location(dsn: str, *, env_name: str) -> tuple[str, int | None, str]:
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgres", "postgresql"}:
        pytest.fail(f"{env_name} must use a postgresql/postgres DSN scheme")
    if parsed.params or parsed.query or parsed.fragment:
        pytest.fail(f"{env_name} must not include params, query, or fragment routing overrides")
    return (parsed.hostname or "", parsed.port, parsed.path.lstrip("/"))


def _guarded_dsns() -> tuple[str, str]:
    if os.getenv(RUN_ENV) != "1":
        pytest.skip(f"set {RUN_ENV}=1 to run native keep-both claim-chain proof")
    runtime_dsn = os.getenv(RUNTIME_DSN_ENV, "").strip()
    provision_dsn = os.getenv(PROVISION_DSN_ENV, "").strip()
    expected_db = os.getenv(EXPECTED_DB_ENV, "").strip()
    missing = [
        name
        for name, value in (
            (RUNTIME_DSN_ENV, runtime_dsn),
            (PROVISION_DSN_ENV, provision_dsn),
            (EXPECTED_DB_ENV, expected_db),
        )
        if not value
    ]
    if missing:
        pytest.fail(f"native keep-both claim-chain proof enabled without {', '.join(missing)}")
    runtime_location = _dsn_location(runtime_dsn, env_name=RUNTIME_DSN_ENV)
    provision_location = _dsn_location(provision_dsn, env_name=PROVISION_DSN_ENV)
    expected_location = ("127.0.0.1", 55439, expected_db)
    if runtime_location != expected_location or provision_location != expected_location:
        pytest.fail(
            "native keep-both claim-chain proof requires runtime/provision DSNs "
            "for 127.0.0.1:55439 and the explicitly expected database"
        )
    return runtime_dsn, provision_dsn


def test_guarded_dsns_fail_when_live_opt_in_has_missing_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RUN_ENV, "1")
    monkeypatch.delenv(RUNTIME_DSN_ENV, raising=False)
    monkeypatch.delenv(PROVISION_DSN_ENV, raising=False)
    monkeypatch.delenv(EXPECTED_DB_ENV, raising=False)

    with pytest.raises(pytest.fail.Exception, match="enabled without"):
        _guarded_dsns()


def test_guarded_dsns_reject_non_postgres_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RUN_ENV, "1")
    monkeypatch.setenv(RUNTIME_DSN_ENV, "http://127.0.0.1:55439/thr_completion")
    monkeypatch.setenv(PROVISION_DSN_ENV, "postgresql://127.0.0.1:55439/thr_completion")
    monkeypatch.setenv(EXPECTED_DB_ENV, "thr_completion")

    with pytest.raises(pytest.fail.Exception, match="scheme"):
        _guarded_dsns()


def test_guarded_dsns_reject_query_routing_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RUN_ENV, "1")
    monkeypatch.setenv(
        RUNTIME_DSN_ENV,
        "postgresql://127.0.0.1:55439/thr_completion?host=/tmp/postgresql",
    )
    monkeypatch.setenv(PROVISION_DSN_ENV, "postgresql://127.0.0.1:55439/thr_completion")
    monkeypatch.setenv(EXPECTED_DB_ENV, "thr_completion")

    with pytest.raises(pytest.fail.Exception, match="routing overrides"):
        _guarded_dsns()


async def _close_pool(pool: object) -> None:
    await asyncio.wait_for(pool.close(), timeout=POOL_CLOSE_TIMEOUT_SECONDS)


@asynccontextmanager
async def _live_pools() -> AsyncIterator[tuple[object, object]]:
    asyncpg = _require_asyncpg()
    runtime_dsn, provision_dsn = _guarded_dsns()
    runtime_pool = await asyncpg.create_pool(
        runtime_dsn,
        min_size=1,
        max_size=4,
        timeout=CONNECT_TIMEOUT_SECONDS,
        command_timeout=COMMAND_TIMEOUT_SECONDS,
    )
    provision_pool = None
    try:
        provision_pool = await asyncpg.create_pool(
            provision_dsn,
            min_size=1,
            max_size=2,
            timeout=CONNECT_TIMEOUT_SECONDS,
            command_timeout=COMMAND_TIMEOUT_SECONDS,
        )
        yield runtime_pool, provision_pool
    finally:
        close_errors: list[str] = []
        for name, pool in (("runtime", runtime_pool), ("provision", provision_pool)):
            if pool is None:
                continue
            try:
                await _close_pool(pool)
            except Exception as exc:  # pragma: no cover - close failure should surface.
                close_errors.append(f"{name}: {type(exc).__name__}: {exc}")
        if close_errors:
            pytest.fail("native keep-both pool close failed: " + "; ".join(close_errors))


async def _provision_tenant(provision_pool: object, tenant_id: str) -> None:
    await provision_pool.execute(
        """
        INSERT INTO rag_tenants(id, display_name, config, is_active)
        VALUES ($1, $2, '{}'::jsonb, true)
        """,
        tenant_id,
        f"Synthetic keep-both {tenant_id}",
    )


async def _cleanup_exact_tenant(
    runtime_pool: object, provision_pool: object, tenant_id: str
) -> None:
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    for table in (
        "rag_claim_links",
        "rag_claim_chains",
        "rag_claims",
        "rag_evidence_links",
        "rag_candidate_facts",
        "rag_relations",
        "rag_entities",
        "rag_audit_events",
        "rag_chunk_occurrences",
        "rag_child_chunks",
        "rag_parent_chunks",
        "rag_document_collections",
        "rag_documents",
        "rag_corpus_revisions",
    ):
        await scoped.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    await provision_pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)


async def _seed_source(
    runtime_pool: object,
    tenant_id: str,
    *,
    suffix: str,
    text: str,
) -> tuple[str, str, str]:
    document_id = str(uuid4())
    parent_id = str(uuid4())
    chunk_id = str(uuid4())
    occurrence_id = str(uuid4())
    scoped = TenantScopedPool(runtime_pool, tenant_id)
    await scoped.execute(
        """
        INSERT INTO rag_documents(
            id, tenant_id, hash_sha256, file_name, file_path, mime_type, collection,
            ingestion_status, metadata
        ) VALUES ($1::uuid, $2, $3, $4, $5, 'text/plain', 'keep-both-live', 'completed', $6::jsonb)
        """,
        document_id,
        tenant_id,
        uuid4().hex,
        f"{suffix}.md",
        f"/synthetic/{tenant_id}/{suffix}.md",
        json.dumps({"synthetic": True, "suffix": suffix}, sort_keys=True),
    )
    await scoped.execute(
        """
        INSERT INTO rag_document_collections(tenant_id, document_id, collection)
        VALUES ($1, $2::uuid, $3)
        """,
        tenant_id,
        document_id,
        "keep-both-live",
    )
    await scoped.execute(
        """
        INSERT INTO rag_parent_chunks(id, document_id, tenant_id, index_in_document, text, token_count)
        VALUES ($1::uuid, $2::uuid, $3, 0, $4, 8)
        """,
        parent_id,
        document_id,
        tenant_id,
        text,
    )
    await scoped.execute(
        """
        INSERT INTO rag_child_chunks(
            id, parent_id, document_id, tenant_id, index_in_parent, text, token_count,
            start_char_offset, end_char_offset, content_hash
        ) VALUES ($1::uuid, $2::uuid, $3::uuid, $4, 0, $5, 8, 0, $6, $7)
        """,
        chunk_id,
        parent_id,
        document_id,
        tenant_id,
        text,
        len(text),
        uuid4().hex,
    )
    await scoped.execute(
        """
        INSERT INTO rag_chunk_occurrences(
            id, tenant_id, occurrence_key, document_id, parent_id, chunk_id,
            index_in_document, index_in_parent, chunker_version, start_char_offset,
            end_char_offset, metadata
        ) VALUES ($1::uuid, $2, $3, $4::uuid, $5::uuid, $6::uuid, 0, 0, 'keep-both-live',
                  0, $7, $8::jsonb)
        """,
        occurrence_id,
        tenant_id,
        f"keep-both-live:{occurrence_id}",
        document_id,
        parent_id,
        chunk_id,
        len(text),
        json.dumps({"synthetic": True, "suffix": suffix}, sort_keys=True),
    )
    return document_id, chunk_id, occurrence_id


def _claim(claim_id: str, *, tenant_id: str, document_id: str, chunk_id: str) -> Claim:
    return Claim(
        claim_id=claim_id,
        tenant_id=tenant_id,
        claim_text=f"Claim text for {claim_id}.",
        normalized_claim_text=f"claim text for {claim_id}",
        source_document_id=document_id,
        source_chunk_id=chunk_id,
        source_span_id=f"span:{claim_id}",
        evidence_ids=[f"evidence:{claim_id}"],
        source_checksum=f"checksum:{claim_id}",
        extractor_id="keep-both-claim-extractor",
        extractor_version="2026.09",
        compiler_model="claim-compiler-v1",
        model_id="claim-model",
        provider="local",
        provider_version="v1",
        extraction_strategy="sentence-boundary-v1",
        confidence=0.9,
        review_status=ClaimReviewStatus.APPROVED,
        metadata={"source": "keep-both-live", "document_id": document_id, "chunk_id": chunk_id},
        created_at=CREATED_AT,
        updated_at=CREATED_AT,
    )


def _evidence(
    *,
    tenant_id: str,
    evidence_id: str,
    owner_id: str,
    document_id: str,
    chunk_id: str,
    occurrence_id: str,
    quote: str,
) -> EvidenceLink:
    return EvidenceLink(
        evidence_id=evidence_id,
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=owner_id,
        document_id=document_id,
        chunk_id=chunk_id,
        occurrence_id=occurrence_id,
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=len(quote)),
        weight=0.9,
        extractor_id="keep-both-live-extractor",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        citation_label=f"[{evidence_id}]",
        created_at=CREATED_AT,
        metadata={"quote": quote, "source_uri": f"fixture://{tenant_id}/{evidence_id}"},
    )


def _candidate(
    *,
    tenant_id: str,
    fact_id: str,
    evidence_links: list[EvidenceLink],
    object_value: str,
    claim_id: str,
) -> CandidateFactRecord:
    first_evidence = evidence_links[0]
    return CandidateFactRecord(
        fact_id=fact_id,
        tenant_id=tenant_id,
        document_id=first_evidence.document_id,
        chunk_id=first_evidence.chunk_id,
        subject="Acme Corp",
        predicate="LOCATED_IN",
        object_value=object_value,
        confidence=0.95,
        evidence_links=evidence_links,
        extractor_id="keep-both-live-extractor",
        extractor_version="v1",
        model_id="synthetic-model",
        provider="synthetic-provider",
        provider_version="v1",
        occurrence_id=first_evidence.occurrence_id,
        created_at=CREATED_AT,
        metadata={"claim_id": claim_id, "owner_id": f"candidate-owner:{fact_id}"},
    )


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_live_keep_both_promotion_conflict_claim_chain_survives_fresh_pool_and_isolates_tenants() -> (
    None
):
    async with _live_pools() as (runtime_pool, provision_pool):
        tenant_a = "keep_both_chain_a_" + uuid4().hex
        tenant_b = "keep_both_chain_b_" + uuid4().hex
        created_tenants: list[str] = []
        try:
            await _provision_tenant(provision_pool, tenant_a)
            created_tenants.append(tenant_a)
            await _provision_tenant(provision_pool, tenant_b)
            created_tenants.append(tenant_b)
            paris_doc, paris_chunk, paris_occurrence = await _seed_source(
                runtime_pool,
                tenant_a,
                suffix="paris",
                text="Acme Corp is located in Paris.",
            )
            paris_doc_2, paris_chunk_2, paris_occurrence_2 = await _seed_source(
                runtime_pool,
                tenant_a,
                suffix="paris-corroboration",
                text="A second source places Acme Corp in Paris.",
            )
            berlin_doc, berlin_chunk, berlin_occurrence = await _seed_source(
                runtime_pool,
                tenant_a,
                suffix="berlin",
                text="Acme Corp is located in Berlin.",
            )
            berlin_doc_2, berlin_chunk_2, berlin_occurrence_2 = await _seed_source(
                runtime_pool,
                tenant_a,
                suffix="berlin-corroboration",
                text="A second source places Acme Corp in Berlin.",
            )
            tenant_b_doc, tenant_b_chunk, _ = await _seed_source(
                runtime_pool,
                tenant_b,
                suffix="berlin",
                text="Tenant B has its own Berlin claim.",
            )
            tenant_a_repo = AsyncDBProvenanceRepository(TenantScopedPool(runtime_pool, tenant_a))
            tenant_b_repo = AsyncDBProvenanceRepository(TenantScopedPool(runtime_pool, tenant_b))
            await tenant_a_repo.put_claim(
                _claim(
                    "claim-target",
                    tenant_id=tenant_a,
                    document_id=paris_doc,
                    chunk_id=paris_chunk,
                )
            )
            await tenant_a_repo.put_claim(
                _claim(
                    "claim-source",
                    tenant_id=tenant_a,
                    document_id=berlin_doc,
                    chunk_id=berlin_chunk,
                )
            )
            await tenant_b_repo.put_claim(
                _claim(
                    "claim-source",
                    tenant_id=tenant_b,
                    document_id=tenant_b_doc,
                    chunk_id=tenant_b_chunk,
                )
            )
            tenant_a_store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant_a))
            tenant_a_service = GraphFactPromotionService(
                store=tenant_a_store,
                provenance_repository=tenant_a_repo,
            )
            first_fact_id = str(uuid4())
            conflict_fact_id = str(uuid4())
            first = await tenant_a_service.submit_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    fact_id=first_fact_id,
                    evidence_links=[
                        _evidence(
                            tenant_id=tenant_a,
                            evidence_id="evidence-target-a",
                            owner_id="owner-target-a",
                            document_id=paris_doc,
                            chunk_id=paris_chunk,
                            occurrence_id=paris_occurrence,
                            quote="Acme Corp is located in Paris.",
                        ),
                        _evidence(
                            tenant_id=tenant_a,
                            evidence_id="evidence-target-b",
                            owner_id="owner-target-b",
                            document_id=paris_doc_2,
                            chunk_id=paris_chunk_2,
                            occurrence_id=paris_occurrence_2,
                            quote="A second source places Acme Corp in Paris.",
                        ),
                    ],
                    object_value="Paris",
                    claim_id="claim-target",
                )
            )
            await tenant_a_service.submit_candidate(
                _candidate(
                    tenant_id=tenant_a,
                    fact_id=conflict_fact_id,
                    evidence_links=[
                        _evidence(
                            tenant_id=tenant_a,
                            evidence_id="evidence-source-a",
                            owner_id="owner-source-a",
                            document_id=berlin_doc,
                            chunk_id=berlin_chunk,
                            occurrence_id=berlin_occurrence,
                            quote="Acme Corp is located in Berlin.",
                        ),
                        _evidence(
                            tenant_id=tenant_a,
                            evidence_id="evidence-source-b",
                            owner_id="owner-source-b",
                            document_id=berlin_doc_2,
                            chunk_id=berlin_chunk_2,
                            occurrence_id=berlin_occurrence_2,
                            quote="A second source places Acme Corp in Berlin.",
                        ),
                    ],
                    object_value="Berlin",
                    claim_id="claim-source",
                )
            )
            promoted = await tenant_a_service.promote_candidate(first.fact_id)
            assert promoted.promoted_fact is not None
            conflict = await tenant_a_service.promote_candidate(
                conflict_fact_id,
                manual_review_approved=True,
            )

            assert conflict.promoted_fact is None
            assert conflict.reason == "conflict_detected"
            assert conflict.candidate.metadata["keep_both"] is True
            relation_id = promoted.promoted_fact.relation_id

            asyncpg = _require_asyncpg()
            runtime_dsn, _ = _guarded_dsns()
            restarted_pool = await asyncpg.create_pool(
                runtime_dsn,
                min_size=1,
                max_size=2,
                timeout=CONNECT_TIMEOUT_SECONDS,
                command_timeout=COMMAND_TIMEOUT_SECONDS,
            )
            try:
                reloaded_repo = AsyncDBProvenanceRepository(
                    TenantScopedPool(restarted_pool, tenant_a)
                )
                chains = await reloaded_repo.list_claim_chains(tenant_a, link_type="contradicts")
                assert len(chains) == 1
                assert {chains[0].source_claim_id, chains[0].target_claim_id} == {
                    "claim-source",
                    "claim-target",
                }
                assert chains[0].metadata["keep_both"] is True
                assert chains[0].metadata["resolution"] == "both_preserved"
                assert chains[0].metadata["candidate_fact_id"] == conflict_fact_id
                assert chains[0].metadata["conflicting_relation_id"] == relation_id

                isolated_repo = AsyncDBProvenanceRepository(
                    TenantScopedPool(restarted_pool, tenant_b)
                )
                assert (
                    await isolated_repo.list_claim_chains(tenant_b, link_type="contradicts") == []
                )
                isolated_store = AsyncPostgresGraphFactStore(
                    TenantScopedPool(restarted_pool, tenant_b)
                )
                assert await isolated_store.get_candidate(conflict_fact_id) is None
                assert await isolated_store.get_canonical_fact(relation_id) is None
            finally:
                await _close_pool(restarted_pool)
        finally:
            cleanup_errors: list[str] = []
            for tenant_id in reversed(created_tenants):
                try:
                    await _cleanup_exact_tenant(runtime_pool, provision_pool, tenant_id)
                except Exception as exc:  # pragma: no cover - cleanup failure should surface.
                    cleanup_errors.append(f"{tenant_id}: {type(exc).__name__}: {exc}")
            if cleanup_errors:
                pytest.fail(
                    "native keep-both cleanup failed for generated tenants: "
                    + "; ".join(cleanup_errors)
                )
