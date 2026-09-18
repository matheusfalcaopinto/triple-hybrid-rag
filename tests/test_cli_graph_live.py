from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.cli_graph import (
    graph_claim_dispute_payload,
    graph_evidence_localize_payload,
    graph_fact_promote_payload,
    graph_investigation_enqueue_payload,
    graph_investigation_next_payload,
    graph_investigation_status_payload,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.tenant import TenantScopedPool

ADMIN_DSN = "postgresql://postgres:thr_synthetic_validation_only@127.0.0.1:55439/thr_completion"
RUNTIME_DSN = (
    "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion"
)

pytestmark = pytest.mark.integration


def test_live_cli_graph_persists_fact_promotion_localization_claims_and_investigation() -> None:
    asyncio.run(_run_live_cli_graph_flow())


async def _connect_or_skip(dsn: str) -> Any:
    asyncpg = pytest.importorskip("asyncpg")
    try:
        return await asyncpg.create_pool(dsn, min_size=1, max_size=2, timeout=5)
    except OSError as exc:
        pytest.skip(f"synthetic PostgreSQL 55439 unavailable: {exc}")


async def _run_live_cli_graph_flow() -> None:
    tenant = f"cli-graph-live-{uuid4().hex[:12]}"
    admin_pool = await _connect_or_skip(ADMIN_DSN)
    runtime_pool = await _connect_or_skip(RUNTIME_DSN)
    ids: dict[str, Any] = {
        "doc1": uuid4(),
        "doc2": uuid4(),
        "chunk1": uuid4(),
        "chunk2": uuid4(),
        "occ1": uuid4(),
        "occ2": uuid4(),
        "claim1": uuid4(),
        "claim2": uuid4(),
    }
    try:
        await _seed_graph_documents_and_claims(admin_pool, tenant, ids)
        candidate = json.dumps(
            {
                "tenant_id": tenant,
                "subject": "Alpha HQ",
                "predicate": "MENTIONS",
                "object_value": "Beta Site",
                "confidence": 0.93,
                "provider": "local-live-test",
                "model_id": "cli-graph-live-model",
                "evidence": [
                    {
                        "evidence_id": f"{tenant}:ev:1",
                        "tenant_id": tenant,
                        "document_id": str(ids["doc1"]),
                        "chunk_id": str(ids["chunk1"]),
                        "occurrence_id": str(ids["occ1"]),
                        "span_offsets": {
                            "page_start": 1,
                            "page_end": 1,
                            "char_start": 0,
                            "char_end": 12,
                        },
                    },
                    {
                        "evidence_id": f"{tenant}:ev:2",
                        "tenant_id": tenant,
                        "document_id": str(ids["doc2"]),
                        "chunk_id": str(ids["chunk2"]),
                        "occurrence_id": str(ids["occ2"]),
                        "span_offsets": {
                            "page_start": 1,
                            "page_end": 1,
                            "char_start": 0,
                            "char_end": 12,
                        },
                    },
                ],
            }
        )

        promoted = await graph_fact_promote_payload(
            argparse.Namespace(
                tenant=tenant,
                candidate_json=candidate,
                manual_review_approved=True,
            ),
            pool=runtime_pool,
            config=RAGConfig.model_validate({"database_url": RUNTIME_DSN}),
        )
        assert promoted["status"] == "pass", promoted
        assert promoted["promoted"] is True
        fact_id = promoted["candidate"]["fact_id"]
        relation_id = promoted["candidate"]["promoted_relation_id"]

        restarted_store = AsyncPostgresGraphFactStore(TenantScopedPool(runtime_pool, tenant))
        persisted_candidate = await restarted_store.get_candidate(fact_id)
        assert persisted_candidate is not None
        assert persisted_candidate.tenant_id == tenant
        assert persisted_candidate.promoted_relation_id == relation_id

        await _strip_candidate_metadata_evidence_links(admin_pool, tenant, fact_id)
        localized = await graph_evidence_localize_payload(
            argparse.Namespace(tenant=tenant, fact_id=fact_id), pool=runtime_pool
        )
        assert localized["status"] == "pass", localized
        assert localized["evidence_count"] == 2
        assert str(ids["occ1"]) in localized["occurrence_ids"]
        assert str(ids["doc1"]) in localized["document_ids"]

        disputed = await graph_claim_dispute_payload(
            argparse.Namespace(
                tenant=tenant,
                left_claim_id="claim-left",
                right_claim_id="claim-right",
                reason="conflicting localized graph evidence",
                source_event_id="cli-graph-live-dispute",
            ),
            pool=runtime_pool,
        )
        assert disputed["status"] == "pass", disputed
        assert disputed["keep_both"] is True
        assert await _claim_chain_count(runtime_pool, tenant) >= 1

        enqueued = await graph_investigation_enqueue_payload(
            argparse.Namespace(
                tenant=tenant,
                topic="Alpha HQ conflicting location",
                contradiction_count=2,
                source_credibility_gap=0.4,
                metadata_json=json.dumps({"fact_id": fact_id, "relation_id": relation_id}),
                now="2026-09-08T00:00:00+00:00",
            ),
            pool=runtime_pool,
        )
        leased = await graph_investigation_next_payload(
            argparse.Namespace(
                tenant=tenant,
                lease_owner="cli-graph-live-test",
                now="2026-09-08T00:01:00+00:00",
            ),
            pool=runtime_pool,
        )
        status = await graph_investigation_status_payload(
            argparse.Namespace(tenant=tenant), pool=runtime_pool
        )
        assert enqueued["status"] == "accepted", enqueued
        assert leased["status"] == "leased", leased
        assert leased["dispatch"]["metadata"]["lease_owner"] == "cli-graph-live-test"
        assert status["queue"]["leased_count"] == 1
    finally:
        await _cleanup(admin_pool, tenant)
        await runtime_pool.close()
        await admin_pool.close()


async def _seed_graph_documents_and_claims(
    pool: object, tenant: str, ids: dict[str, object]
) -> None:
    async with pool.acquire() as conn:  # type: ignore[attr-defined]
        async with conn.transaction():
            await conn.execute(
                "INSERT INTO rag_tenants(id, display_name) VALUES($1, $2) ON CONFLICT (id) DO NOTHING",
                tenant,
                tenant,
            )
            for index, key in enumerate(("doc1", "doc2"), start=1):
                digest = hashlib.sha256(f"{tenant}:{key}".encode()).hexdigest()
                await conn.execute(
                    """
                    INSERT INTO rag_documents(id, tenant_id, hash_sha256, file_name, collection,
                                              ingestion_status, metadata)
                    VALUES($1, $2, $3, $4, 'cli-graph-live', 'completed', '{}'::jsonb)
                    """,
                    ids[key],
                    tenant,
                    digest,
                    f"{key}.txt",
                )
                await conn.execute(
                    """
                    INSERT INTO rag_parent_chunks(id, tenant_id, document_id, index_in_document,
                                                  text, token_count, page_start, page_end,
                                                  metadata)
                    VALUES($1, $2, $3, 0, $4, 4, 1, 1, '{}'::jsonb)
                    """,
                    ids[f"chunk{index}"],
                    tenant,
                    ids[key],
                    f"parent text {index}",
                )
                await conn.execute(
                    """
                    INSERT INTO rag_child_chunks(id, parent_id, tenant_id, document_id,
                                                 index_in_parent, text, token_count,
                                                 start_char_offset, end_char_offset, page,
                                                 modality, content_hash, metadata)
                    VALUES($1, $1, $2, $3, 0, $4, 4, 0, 12, 1, 'text', $5, '{}'::jsonb)
                    """,
                    ids[f"chunk{index}"],
                    tenant,
                    ids[key],
                    f"child text {index}",
                    hashlib.sha256(f"child:{tenant}:{index}".encode()).hexdigest(),
                )
                await conn.execute(
                    """
                    INSERT INTO rag_chunk_occurrences(id, tenant_id, occurrence_key, document_id,
                                                      parent_id, chunk_id, index_in_document,
                                                      index_in_parent, chunker_version,
                                                      start_char_offset, end_char_offset, page,
                                                      metadata)
                    VALUES($1, $2, $3, $4, $5, $5, 0, 0, 'cli-live-v1', 0, 12, 1, '{}'::jsonb)
                    """,
                    ids[f"occ{index}"],
                    tenant,
                    f"{tenant}:occ:{index}",
                    ids[key],
                    ids[f"chunk{index}"],
                )
            await conn.execute(
                """
                INSERT INTO rag_claims(id, tenant_id, claim_id, claim_text, status,
                                       confidence, review_status, metadata)
                VALUES($1, $2, 'claim-left', 'Alpha HQ is in Beta Site', 'pending', 0.8,
                       'pending_review', '{}'::jsonb),
                      ($3, $2, 'claim-right', 'Alpha HQ is not in Beta Site', 'pending', 0.8,
                       'pending_review', '{}'::jsonb)
                """,
                ids["claim1"],
                tenant,
                ids["claim2"],
            )


async def _strip_candidate_metadata_evidence_links(pool: Any, tenant: str, fact_id: str) -> None:
    async with pool.acquire() as conn:  # type: ignore[attr-defined]
        await conn.execute(
            """
            UPDATE rag_candidate_facts
            SET metadata = metadata - 'evidence_links'
            WHERE tenant_id = $1 AND fact_id = $2::uuid
            """,
            tenant,
            fact_id,
        )


async def _claim_chain_count(pool: Any, tenant: str) -> int:
    async with TenantScopedPool(pool, tenant).acquire() as conn:  # type: ignore[arg-type]
        return int(
            await conn.fetchval(
                "SELECT count(*) FROM rag_claim_chains WHERE tenant_id = $1", tenant
            )
        )


async def _cleanup(pool: Any, tenant: str) -> None:
    async with pool.acquire() as conn:  # type: ignore[attr-defined]
        for table in (
            "rag_audit_events",
            "rag_claim_chains",
            "rag_claims",
            "rag_candidate_facts",
            "rag_evidence_links",
            "rag_relations",
            "rag_entities",
            "rag_chunk_occurrences",
            "rag_child_chunks",
            "rag_parent_chunks",
            "rag_documents",
        ):
            await conn.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant)
        await conn.execute("DELETE FROM rag_tenants WHERE id = $1", tenant)
