"""Live PostgreSQL proof for feed coordinator canonical persistence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.dedup import DedupConfig, DedupOrchestrator
from triple_hybrid_rag.ingestion.feed_coordinator import FeedCoordinator, PostgresFeedCanonicalSink
from triple_hybrid_rag.ingestion.feed_ingestion import FeedItem
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService, RetrievalServiceRequest
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def _live_dsn() -> str:
    if os.environ.get("THR_RUN_LIVE_FEED_COORDINATOR") != "1":
        pytest.skip("set THR_RUN_LIVE_FEED_COORDINATOR=1 to run live feed coordinator checks")
    dsn = os.environ.get("THR_FEED_COORDINATOR_DATABASE_URL")
    expected_database = os.environ.get("THR_WEB_PERSISTENCE_EXPECTED_DATABASE")
    if not dsn or not expected_database:
        pytest.fail(
            "THR_FEED_COORDINATOR_DATABASE_URL and THR_WEB_PERSISTENCE_EXPECTED_DATABASE are required"
        )
    parsed = urlparse(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        pytest.fail("THR_FEED_COORDINATOR_DATABASE_URL must be a PostgreSQL DSN")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        pytest.fail("THR_FEED_COORDINATOR_DATABASE_URL must target loopback PostgreSQL")
    if parsed.path.lstrip("/") != expected_database:
        pytest.fail(
            "THR_FEED_COORDINATOR_DATABASE_URL database must match THR_WEB_PERSISTENCE_EXPECTED_DATABASE"
        )
    return dsn


def _metadata(value: object) -> dict[str, object]:
    if isinstance(value, str):
        return dict(json.loads(value))
    return dict(value or {})


async def _cleanup(pool: asyncpg.Pool, tenant_id: str) -> None:
    scoped = TenantScopedPool(pool, tenant_id)
    await scoped.execute("DELETE FROM rag_evidence_links WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_document_receipts WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_chunk_occurrences WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_child_chunks WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_document_collections WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_document_sources WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
    await scoped.execute("DELETE FROM rag_documents WHERE tenant_id = $1", tenant_id)


class FakeEmbedder:
    provider = "fake"
    model = "fake-1024"
    model_revision = "test"
    dimensions = 1024

    async def embed_texts(
        self, texts: list[str], raise_on_error: bool = False
    ) -> list[list[float]]:
        _ = raise_on_error
        return [[0.0] * self.dimensions for _ in texts]


@pytest.mark.asyncio
async def test_live_feed_coordinator_persists_canonical_document_before_ack_and_connection_recreation(
    tmp_path: Path,
) -> None:
    pool = await asyncpg.create_pool(_live_dsn(), min_size=1, max_size=2)
    tenant_id = "feed_live_" + uuid4().hex
    feed_url = "https://feeds.example.test/rss"
    item = FeedItem(
        external_id="entry-1",
        title="Canonical feed live proof",
        link="https://feeds.example.test/posts/entry-1",
        description="Synthetic feed coordinator canonical persistence proof.",
        checksum=hashlib.sha256(b"canonical-feed-live-proof").hexdigest(),
        source_url=feed_url,
    )

    class FakeFeedIngestor:
        async def parse_feed(self, url: str) -> list[FeedItem]:
            assert url == feed_url
            return [item]

    try:
        await _cleanup(pool, tenant_id)
        config = RAGConfig(
            _env_file=None,
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
            rag_semantic_enabled=False,
            rag_entity_extraction_enabled=False,
            rag_query_planner_enabled=False,
            rag_graph_enabled=False,
            rag_rerank_enabled=False,
            rag_embed_provider="fake",
            rag_embed_model="fake-1024",
            rag_embed_dim_store=1024,
            rag_object_storage_root=str(tmp_path / "objects"),
        )
        sink = PostgresFeedCanonicalSink(pool, config=config, embedder=FakeEmbedder())
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=[feed_url],
            tenant_id=tenant_id,
            pool=pool,
            canonical_sink=sink,
            collection="feed-live",
        )
        coordinator._feed_ingestor = FakeFeedIngestor()
        coordinator._dedup = DedupOrchestrator(
            config=DedupConfig(
                enabled=True, tier1_enabled=True, tier2_enabled=False, tier3_enabled=False
            )
        )

        first = (await coordinator.ingest_all())[0]
        restarted = FeedCoordinator(
            config=config,
            feed_urls=[feed_url],
            tenant_id=tenant_id,
            pool=pool,
            canonical_sink=sink,
            collection="feed-live",
        )
        restarted._feed_ingestor = FakeFeedIngestor()
        restarted._dedup = DedupOrchestrator(
            config=DedupConfig(
                enabled=True, tier1_enabled=True, tier2_enabled=False, tier3_enabled=False
            )
        )
        second = (await restarted.ingest_all())[0]

        async with TenantScopedPool(pool, tenant_id).acquire() as conn:
            doc = await conn.fetchrow(
                """
                SELECT d.id, d.source_kind, d.canonical_source, d.ingestion_status, d.metadata
                FROM rag_documents d
                JOIN rag_document_sources s
                  ON s.tenant_id = d.tenant_id AND s.document_id = d.id
                WHERE d.tenant_id = $1
                  AND s.metadata->>'feed_item_key' = $2
                """,
                tenant_id,
                item.compute_checksum(),
            )
            source = await conn.fetchrow(
                """
                SELECT source_kind, canonical_source, metadata
                FROM rag_document_sources
                WHERE tenant_id = $1 AND document_id = $2
                """,
                tenant_id,
                doc["id"] if doc else None,
            )
            cursor = await conn.fetchval(
                """
                SELECT metadata->>'cursor'
                FROM rag_audit_events
                WHERE tenant_id = $1 AND action = 'feed.cursor'
                """,
                tenant_id,
            )
            receipt = await conn.fetchrow(
                """
                SELECT source_uri, status, object_ref, metadata
                FROM rag_document_receipts
                WHERE tenant_id = $1 AND document_id = $2
                """,
                tenant_id,
                doc["id"] if doc else None,
            )
            job = await conn.fetchrow(
                """
                SELECT workflow_name, status, payload, metadata, completed_steps
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = 'canonical_ingestion'
                  AND payload->>'source_uri' = $2
                """,
                tenant_id,
                item.link,
            )
            evidence_count = await conn.fetchval(
                """
                SELECT count(*)
                FROM rag_evidence_links
                WHERE tenant_id = $1 AND document_id = $2
                """,
                tenant_id,
                doc["id"] if doc else None,
            )

        retrieval = CanonicalRetrievalService(config=config, pool=pool)
        retrieval_result = await retrieval.retrieve(
            RetrievalServiceRequest(
                query="canonical persistence proof",
                tenant_id=tenant_id,
                collection="feed-live",
                top_k=5,
            )
        )

        assert first.items_accepted == 1
        assert second.items_duplicate == 1
        assert retrieval_result.lexical_results
        lexical_hit = retrieval_result.lexical_results[0]
        assert lexical_hit.occurrence_id is not None
        assert lexical_hit.document_id is not None
        assert "Synthetic feed coordinator canonical persistence proof" in lexical_hit.text
        assert doc is not None
        assert doc["source_kind"] == "feed"
        assert doc["ingestion_status"] == "completed"
        doc_metadata = _metadata(doc["metadata"])
        assert doc_metadata["source_uri"] == item.link
        assert receipt is not None
        receipt_metadata = _metadata(receipt["metadata"])
        assert receipt["source_uri"] == item.link
        assert receipt["status"] == "completed"
        from triple_hybrid_rag.object_storage import LocalFileObjectStorage

        source_bytes = await LocalFileObjectStorage(config.rag_object_storage_root).get_object(
            str(receipt["object_ref"])
        )
        assert item.description.encode() in source_bytes
        assert receipt_metadata["source_kind"] == "feed"
        assert receipt_metadata["feed_item_key"] == item.compute_checksum()
        assert job is not None
        assert job["workflow_name"] == "canonical_ingestion"
        assert job["status"] == "completed"
        assert _metadata(job["payload"])["source_uri"] == item.link
        assert evidence_count and evidence_count > 0
        assert source is not None
        source_metadata = _metadata(source["metadata"])
        assert source["source_kind"] == "feed"
        assert source_metadata["feed_item_key"] == item.compute_checksum()
        occurrence_metadata = await TenantScopedPool(pool, tenant_id).fetchval(
            """
            SELECT metadata
            FROM rag_chunk_occurrences
            WHERE tenant_id = $1 AND id = $2
            """,
            tenant_id,
            lexical_hit.occurrence_id,
        )
        assert _metadata(occurrence_metadata)["source_uri"] == item.link
        assert cursor == item.external_id
    finally:
        await sink.close() if "sink" in locals() else None
        await _cleanup(pool, tenant_id)
        await pool.close()
