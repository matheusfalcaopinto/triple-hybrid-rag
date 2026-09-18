from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.dedup import (
    DedupDecision,
    DedupMatch,
    DedupOrchestrator,
    DedupTier,
)
from triple_hybrid_rag.ingestion.feed_coordinator import (
    FeedCanonicalDocument,
    FeedCanonicalIngestionReceipt,
    FeedCoordinator,
)


class RecordingCanonicalSink:
    def __init__(
        self,
        *,
        fail_first: bool = False,
        fail_on_call: int | None = None,
        failure_message: str = "canonical sink unavailable",
    ) -> None:
        self.documents: list[FeedCanonicalDocument] = []
        self.calls = 0
        self.fail_on_call = 1 if fail_first else fail_on_call
        self.failure_message = failure_message

    async def ingest_feed_document(
        self, *, tenant_id: str, document: FeedCanonicalDocument
    ) -> FeedCanonicalIngestionReceipt:
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError(self.failure_message)
        self.documents.append(document)
        return FeedCanonicalIngestionReceipt(
            document_id=f"doc-{tenant_id}-{len(self.documents)}",
            source_uri=document.source_uri,
        )


def _make_rss_feed_item(**kwargs: Any) -> Any:
    from triple_hybrid_rag.ingestion.feed_ingestion import FeedItem

    defaults: dict[str, Any] = {
        "external_id": "rss-001",
        "title": "Test RSS Item",
        "description": "RSS feed item description text",
        "checksum": hashlib.sha256(b"Test RSS Item::rss-001").hexdigest(),
    }
    defaults.update(kwargs)
    return FeedItem(**defaults)


def _make_gdelt_event(**kwargs: Any) -> Any:
    from triple_hybrid_rag.ingestion.gdelt import GDELTEvent

    defaults: dict[str, Any] = {
        "global_event_id": "12345",
        "event_date": "20250101",
        "actor1_name": "Country A",
        "actor1_country": "USA",
        "actor2_name": "Country B",
        "actor2_country": "RUS",
        "cameo_code": "025",
        "cameo_description": "Appeal",
        "goldstein_scale": 5.0,
        "avg_tone": 2.5,
        "source_url": "https://example.com/article1",
        "article_text": "An important event occurred.",
    }
    defaults.update(kwargs)
    return GDELTEvent(**defaults)


def _make_gdelt_poll_result(**kwargs: Any) -> Any:
    from triple_hybrid_rag.ingestion.gdelt import GDELTPollResult

    defaults: dict[str, Any] = {
        "events": [_make_gdelt_event()],
        "count": 1,
        "message": "Polled 1 events",
    }
    defaults.update(kwargs)
    return GDELTPollResult(**defaults)


def _make_bluesky_post(**kwargs: Any) -> Any:
    from triple_hybrid_rag.web.bluesky_jetstream import BlueskyPost

    defaults: dict[str, Any] = {
        "external_id": "abc123",
        "did": "did:plc:user1",
        "text": "Testing the Bluesky Jetstream feed",
    }
    defaults.update(kwargs)
    return BlueskyPost(**defaults)


def _make_market_odds(**kwargs: Any) -> Any:
    from datetime import UTC, datetime

    from triple_hybrid_rag.web.prediction_markets import MarketOdds, MarketSource, OutcomeOdds

    defaults: dict[str, Any] = {
        "market_id": "market-1",
        "title": "Will AI surpass human intelligence by 2030?",
        "outcomes": (
            OutcomeOdds(label="Yes", probability=0.65),
            OutcomeOdds(label="No", probability=0.35),
        ),
        "source": MarketSource.POLYMARKET,
        "timestamp": datetime.now(UTC),
        "metadata": {},
    }
    defaults.update(kwargs)
    return MarketOdds(**defaults)


class TestFeedCoordinatorInit:
    def test_init_with_defaults(self) -> None:
        config = RAGConfig()
        coordinator = FeedCoordinator(config=config)
        assert coordinator._config is config
        assert coordinator._feed_urls == []
        assert coordinator._gdelt_query == ""
        assert coordinator._bluesky_topics == ()
        assert coordinator._markets_query == ""
        assert coordinator._markets_source == "all"
        assert coordinator._markets_limit == 20

    def test_init_with_custom_params(self) -> None:
        config = RAGConfig()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            gdelt_query="test",
            bluesky_topics=("ai", "ml"),
            markets_query="who wins",
            markets_source="polymarket",
            markets_limit=10,
        )
        assert coordinator._feed_urls == ["https://example.com/rss"]
        assert coordinator._gdelt_query == "test"
        assert coordinator._bluesky_topics == ("ai", "ml")
        assert coordinator._markets_query == "who wins"
        assert coordinator._markets_source == "polymarket"
        assert coordinator._markets_limit == 10

    def test_init_accepts_explicit_tenant(self) -> None:
        config = RAGConfig(default_tenant_id="tenant-from-config")
        coordinator = FeedCoordinator(config=config, tenant_id="tenant-a")
        assert coordinator._tenant_id == "tenant-a"

    def test_lazy_components_not_initialized_until_used(self) -> None:
        config = RAGConfig()
        coordinator = FeedCoordinator(config=config)
        assert coordinator._dedup is None
        assert coordinator._feed_ingestor is None
        assert coordinator._gdelt_ingestor is None
        assert coordinator._bluesky_consumer is None
        assert coordinator._markets_client is None


class TestSourceDisableFlags:
    async def test_rss_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        rss_result = [r for r in results if r.source == "rss"][0]
        assert rss_result.status == "disabled"

    async def test_gdelt_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        gdelt_result = [r for r in results if r.source == "gdelt"][0]
        assert gdelt_result.status == "disabled"

    async def test_bluesky_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        bluesky_result = [r for r in results if r.source == "bluesky"][0]
        assert bluesky_result.status == "disabled"

    async def test_markets_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        markets_result = [r for r in results if r.source == "markets"][0]
        assert markets_result.status == "disabled"

    async def test_enabled_flags_allow_ingestion(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=True,
            rag_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=[])
        results = await coordinator.ingest_all()
        rss_result = [r for r in results if r.source == "rss"][0]
        gdelt_result = [r for r in results if r.source == "gdelt"][0]
        assert rss_result.status == "skipped"
        assert gdelt_result.status != "disabled"


class TestRssIngestion:
    async def test_rss_no_urls_skipped(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=[])
        results = await coordinator.ingest_all()
        rss = [r for r in results if r.source == "rss"][0]
        assert rss.status == "skipped"
        assert rss.error == "no feed URLs configured"

    async def test_rss_parse_feed_and_dedup(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config, feed_urls=["https://example.com/rss"], canonical_sink=sink
        )

        fake_item = _make_rss_feed_item()

        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id=fake_item.compute_checksum(),
                tenant_id="default",
                content_hash=fake_item.checksum or "",
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        results = await coordinator.ingest_all()
        rss = [r for r in results if r.source == "rss"][0]
        assert rss.status == "success"
        assert rss.items_total == 1
        assert rss.items_accepted == 1
        assert rss.items_duplicate == 0

    async def test_rss_dedup_uses_explicit_tenant(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            tenant_id="tenant-feed",
            canonical_sink=sink,
        )
        fake_item = _make_rss_feed_item()
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id=fake_item.compute_checksum(),
                tenant_id="tenant-feed",
                content_hash=fake_item.checksum or "",
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        await coordinator.ingest_all()

        dedup_document = mock_dedup.check_and_record.call_args.args[0]
        assert dedup_document.tenant_id == "tenant-feed"

    async def test_rss_duplicate_detected(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config, feed_urls=["https://example.com/rss"], canonical_sink=sink
        )

        fake_item = _make_rss_feed_item()

        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=False,
                tier=DedupTier.TIER_1_EXACT_HASH,
                document_id=fake_item.compute_checksum(),
                tenant_id="default",
                content_hash=fake_item.checksum or "",
                match=DedupMatch(
                    document_id="existing-1",
                    tenant_id="default",
                    tier=DedupTier.TIER_1_EXACT_HASH,
                    score=1.0,
                    reason="exact sha256 content hash match",
                ),
                reason="exact sha256 content hash match",
            )
        )
        coordinator._dedup = mock_dedup

        results = await coordinator.ingest_all()
        rss = [r for r in results if r.source == "rss"][0]
        assert rss.status == "success"
        assert rss.items_accepted == 0
        assert rss.items_duplicate == 1


class TestGdeltIngestion:
    async def test_gdelt_poll_success(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(config=config, canonical_sink=sink)

        poll_result = _make_gdelt_poll_result()
        mock_ingestor = MagicMock()
        mock_ingestor.poll = AsyncMock(return_value=poll_result)
        coordinator._gdelt_ingestor = mock_ingestor

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-1",
                tenant_id="default",
                content_hash="a" * 64,
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        results = await coordinator.ingest_all()
        gdelt = [r for r in results if r.source == "gdelt"][0]
        assert gdelt.status == "success"
        assert gdelt.items_total == 1
        assert gdelt.items_accepted == 1

    async def test_gdelt_poll_error_handled(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config)

        mock_ingestor = MagicMock()
        mock_ingestor.poll = AsyncMock(side_effect=RuntimeError("GDELT API down"))
        coordinator._gdelt_ingestor = mock_ingestor

        results = await coordinator.ingest_all()
        gdelt = [r for r in results if r.source == "gdelt"][0]
        assert gdelt.status == "error"
        assert "GDELT API down" in (gdelt.error or "")


class TestBlueskyIngestion:
    async def test_bluesky_consumer_not_enabled_when_config_disabled(self) -> None:
        from triple_hybrid_rag.web.bluesky_jetstream import (
            BlueskyJetstreamConsumer,
        )

        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        consumer = BlueskyJetstreamConsumer(config=config)
        assert consumer.is_enabled is False

    async def test_bluesky_disabled_flag_skips(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        bluesky = [r for r in results if r.source == "bluesky"][0]
        assert bluesky.status == "disabled"

    async def test_bluesky_runs_with_fake_websocket(self) -> None:
        import json

        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=True,
            feed_markets_enabled=False,
            rag_bluesky_jetstream_enabled=True,
        )

        post_payload = {
            "kind": "commit",
            "commit": {
                "did": "did:plc:testuser1",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "record": {
                    "text": "Hello feed coordinator test!",
                    "createdAt": "2025-01-01T00:00:00Z",
                },
            },
        }
        messages = [
            json.dumps(post_payload),
        ]

        from triple_hybrid_rag.web.bluesky_jetstream import FakeWebSocket

        fake_ws = FakeWebSocket(messages)

        async def fake_ws_factory(endpoint: str) -> FakeWebSocket:
            return fake_ws

        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(config=config, bluesky_topics=("hello",), canonical_sink=sink)

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-abc",
                tenant_id="default",
                content_hash="b" * 64,
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        from triple_hybrid_rag.web.bluesky_jetstream import BlueskyJetstreamConsumer

        consumer = BlueskyJetstreamConsumer(
            topics=("hello",),
            config=config,
            ws_factory=fake_ws_factory,
        )
        coordinator._bluesky_consumer = consumer

        with patch(
            "triple_hybrid_rag.web.bluesky_jetstream._ensure_websockets",
            return_value=None,
        ):
            results = await coordinator.ingest_all()

        bluesky = [r for r in results if r.source == "bluesky"][0]
        assert bluesky.status == "success"
        assert bluesky.items_total == 1
        assert bluesky.items_accepted == 1


class TestMarketsIngestion:
    async def test_markets_fetch_success(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=True,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(config=config, canonical_sink=sink)

        market_odds = _make_market_odds()
        mock_client = MagicMock()
        mock_client.fetch_markets = AsyncMock(return_value=[market_odds])
        coordinator._markets_client = mock_client

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-m1",
                tenant_id="default",
                content_hash="c" * 64,
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        results = await coordinator.ingest_all()
        markets = [r for r in results if r.source == "markets"][0]
        assert markets.status == "success"
        assert markets.items_total == 1
        assert markets.items_accepted == 1

    async def test_markets_fetch_error_handled(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=True,
        )
        coordinator = FeedCoordinator(config=config)

        mock_client = MagicMock()
        mock_client.fetch_markets = AsyncMock(side_effect=ValueError("API key missing"))
        coordinator._markets_client = mock_client

        results = await coordinator.ingest_all()
        markets = [r for r in results if r.source == "markets"][0]
        assert markets.status == "error"
        assert "API key missing" in (markets.error or "")


class TestCrossSourceDedup:
    async def test_shared_dedup_orchestrator(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=["https://example.com/rss"])

        d1 = coordinator._get_dedup()
        d2 = coordinator._get_dedup()
        assert d1 is d2

    async def test_dedup_across_rss_and_gdelt(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=["https://example.com/rss"])

        rss_item = _make_rss_feed_item()
        mock_rss = MagicMock()
        mock_rss.parse_feed = AsyncMock(return_value=[rss_item])
        coordinator._feed_ingestor = mock_rss

        gdelt_poll = _make_gdelt_poll_result()
        mock_gdelt = MagicMock()
        mock_gdelt.poll = AsyncMock(return_value=gdelt_poll)
        coordinator._gdelt_ingestor = mock_gdelt

        real_dedup = DedupOrchestrator(
            config=__import__(
                "triple_hybrid_rag.ingestion.dedup", fromlist=["DedupConfig"]
            ).DedupConfig(
                enabled=True,
                tier1_enabled=True,
                tier2_enabled=False,
                tier3_enabled=False,
            )
        )
        coordinator._dedup = real_dedup

        results = await coordinator.ingest_all()

        rss = [r for r in results if r.source == "rss"][0]
        gdelt = [r for r in results if r.source == "gdelt"][0]
        assert rss.status == "success"
        assert gdelt.status == "success"
        assert rss.items_accepted >= 0
        assert gdelt.items_accepted >= 0


class TestOneSourceFailureDoesNotBlockOthers:
    async def test_rss_failure_does_not_block_gdelt(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=["https://example.com/rss"])

        mock_rss = MagicMock()
        mock_rss.parse_feed = AsyncMock(side_effect=RuntimeError("RSS parse exploded"))
        coordinator._feed_ingestor = mock_rss

        gdelt_poll = _make_gdelt_poll_result()
        mock_gdelt = MagicMock()
        mock_gdelt.poll = AsyncMock(return_value=gdelt_poll)
        coordinator._gdelt_ingestor = mock_gdelt

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-x",
                tenant_id="default",
                content_hash="d" * 64,
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        results = await coordinator.ingest_all()

        rss = [r for r in results if r.source == "rss"][0]
        gdelt = [r for r in results if r.source == "gdelt"][0]

        assert rss.items_failed > 0
        assert gdelt.status == "success"

    async def test_gdelt_failure_does_not_block_rss(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=["https://example.com/rss"])

        rss_item = _make_rss_feed_item()
        mock_rss = MagicMock()
        mock_rss.parse_feed = AsyncMock(return_value=[rss_item])
        coordinator._feed_ingestor = mock_rss

        mock_gdelt = MagicMock()
        mock_gdelt.poll = AsyncMock(side_effect=RuntimeError("GDELT exploded"))
        coordinator._gdelt_ingestor = mock_gdelt

        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-y",
                tenant_id="default",
                content_hash="e" * 64,
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        results = await coordinator.ingest_all()

        rss = [r for r in results if r.source == "rss"][0]
        gdelt = [r for r in results if r.source == "gdelt"][0]

        assert rss.status == "success"
        assert gdelt.status == "error"
        assert "GDELT exploded" in (gdelt.error or "")


class TestFeedCoordinatorDurableState:
    async def test_shared_feed_state_marks_second_rss_run_duplicate_before_dedup(self) -> None:
        from triple_hybrid_rag.ingestion.feed_coordinator import InMemoryFeedStateRepository

        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        state = InMemoryFeedStateRepository()
        fake_item = _make_rss_feed_item()
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id=fake_item.compute_checksum(),
                tenant_id="tenant-feed",
                content_hash=fake_item.checksum or "",
                match=None,
                reason="no duplicate found",
            )
        )

        sink = RecordingCanonicalSink()
        first = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            tenant_id="tenant-feed",
            state_repository=state,
            canonical_sink=sink,
        )
        first._feed_ingestor = mock_ingestor
        first._dedup = mock_dedup
        second = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            tenant_id="tenant-feed",
            state_repository=state,
            canonical_sink=sink,
        )
        second._feed_ingestor = mock_ingestor
        second._dedup = mock_dedup

        first_result = (await first.ingest_all())[0]
        second_result = (await second.ingest_all())[0]
        cursor = await state.get_cursor(
            tenant_id="tenant-feed",
            source="rss",
            source_key=hashlib.sha256(b"https://example.com/rss").hexdigest(),
        )

        assert first_result.items_accepted == 1
        assert second_result.items_accepted == 0
        assert second_result.items_duplicate == 1
        assert mock_dedup.check_and_record.await_count == 1
        assert cursor == fake_item.external_id

    async def test_rss_blocks_unsafe_source_url_before_parser(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        coordinator = FeedCoordinator(config=config, feed_urls=["http://127.0.0.1/rss"])
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[])
        coordinator._feed_ingestor = mock_ingestor

        rss = (await coordinator.ingest_all())[0]

        assert rss.status == "error"
        assert rss.items_failed == 1
        assert rss.error is not None
        assert "rss ingestion failed for 1 item" in rss.error
        assert "127.0.0.1" not in rss.error
        mock_ingestor.parse_feed.assert_not_awaited()


class TestFeedCanonicalSinkContract:
    async def test_unique_item_without_sink_is_explicit_not_ingested_and_not_seen(self) -> None:
        from triple_hybrid_rag.ingestion.feed_coordinator import InMemoryFeedStateRepository

        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        state = InMemoryFeedStateRepository()
        fake_item = _make_rss_feed_item()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            state_repository=state,
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock()
        coordinator._dedup = mock_dedup

        first_result = (await coordinator.ingest_all())[0]
        second_result = (await coordinator.ingest_all())[0]

        assert first_result.items_accepted == 0
        assert first_result.items_not_ingested == 1
        assert second_result.items_not_ingested == 1
        mock_dedup.check_and_record.assert_not_awaited()

    async def test_failed_sink_can_retry_without_dedup_recording_or_seen_ack(self) -> None:
        from triple_hybrid_rag.ingestion.feed_coordinator import InMemoryFeedStateRepository

        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        state = InMemoryFeedStateRepository()
        sink = RecordingCanonicalSink(fail_first=True)
        fake_item = _make_rss_feed_item()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            state_repository=state,
            canonical_sink=sink,
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id=fake_item.compute_checksum(),
                tenant_id="default",
                content_hash=fake_item.checksum or "",
                match=None,
                reason="no duplicate found",
            )
        )
        coordinator._dedup = mock_dedup

        failed = (await coordinator.ingest_all())[0]
        retried = (await coordinator.ingest_all())[0]

        assert failed.status == "error"
        assert failed.items_failed == 1
        assert mock_dedup.check_and_record.await_count == 1
        assert retried.items_accepted == 1
        assert sink.calls == 2

    async def test_same_rss_content_from_different_origin_persists_each_source_before_dedup(
        self,
    ) -> None:
        config = RAGConfig(
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        item_a = _make_rss_feed_item(external_id="a", link="https://origin-a.example/post")
        item_b = _make_rss_feed_item(external_id="b", link="https://origin-b.example/post")
        item_b = _make_rss_feed_item(
            external_id="b",
            link="https://origin-b.example/post",
            title=item_a.title,
            description=item_a.description,
            checksum=item_a.checksum,
        )
        coordinator = FeedCoordinator(
            config=config, feed_urls=["https://example.com/rss"], canonical_sink=sink
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[item_a, item_b])
        coordinator._feed_ingestor = mock_ingestor
        decisions = [
            DedupDecision(
                True, DedupTier.UNIQUE, "doc-a", "default", item_a.checksum or "", None, "unique"
            ),
            DedupDecision(
                False,
                DedupTier.TIER_1_EXACT_HASH,
                "doc-b",
                "default",
                item_b.checksum or "",
                None,
                "duplicate",
            ),
        ]
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(side_effect=decisions)
        coordinator._dedup = mock_dedup

        result = (await coordinator.ingest_all())[0]

        assert result.items_accepted == 1
        assert result.items_duplicate == 1
        assert [doc.source_uri for doc in sink.documents] == [
            "https://origin-a.example/post",
            "https://origin-b.example/post",
        ]

    async def test_market_price_update_uses_quote_content_hash_in_seen_key(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=True,
        )
        sink = RecordingCanonicalSink()
        first_odds = _make_market_odds()
        updated_odds = _make_market_odds(
            outcomes=tuple(
                type(outcome)(
                    label=outcome.label, probability=0.7 if outcome.label == "Yes" else 0.3
                )
                for outcome in first_odds.outcomes
            )
        )
        coordinator = FeedCoordinator(config=config, canonical_sink=sink)
        mock_client = MagicMock()
        mock_client.fetch_markets = AsyncMock(side_effect=[[first_odds], [updated_odds]])
        coordinator._markets_client = mock_client
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-market",
                tenant_id="default",
                content_hash="f" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        first = (await coordinator.ingest_all())[3]
        second = (await coordinator.ingest_all())[3]

        assert first.items_accepted == 1
        assert second.items_accepted == 1
        assert len(sink.documents) == 2
        assert sink.documents[0].content_hash != sink.documents[1].content_hash


class TestFeedCoordinatorFeature39Regressions:
    pytestmark = pytest.mark.asyncio

    async def test_gdelt_query_override_reaches_polling_config(self) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_feed_ingestion_enabled=True,
            feed_rss_enabled=False,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
            rag_gdelt_enabled=True,
            rag_gdelt_query="CONFIG_QUERY",
        )
        seen_queries: list[str] = []

        class FakeGdeltIngestor:
            def __init__(self, *, config: RAGConfig) -> None:
                seen_queries.append(config.rag_gdelt_query)

            async def poll(self) -> Any:
                return _make_gdelt_poll_result(events=[], count=0, message="Polled 0 events")

        coordinator = FeedCoordinator(
            config=config,
            gdelt_query="REQUEST_QUERY",
            tenant_id="tenant-feed",
            canonical_sink=RecordingCanonicalSink(),
        )

        with patch("triple_hybrid_rag.ingestion.gdelt.GdeltIngestor", FakeGdeltIngestor):
            result = await coordinator._ingest_gdelt()

        assert result.status == "success"
        assert seen_queries == ["REQUEST_QUERY"]
        assert config.rag_gdelt_query == "CONFIG_QUERY"

    async def test_rss_canonical_document_and_dedup_use_extracted_text(self) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            tenant_id="tenant-feed",
            canonical_sink=sink,
        )
        fake_item = _make_rss_feed_item(
            title="Feed title",
            description="Short summary for readers",
            extracted_text="Full extracted article body with unique-token-xyz",
            checksum="f" * 64,
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-rss",
                tenant_id="tenant-feed",
                content_hash="f" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = (await coordinator.ingest_all())[0]

        assert result.status == "success"
        assert result.items_accepted == 1
        assert sink.documents[0].title == "Feed title"
        assert "unique-token-xyz" in sink.documents[0].text
        assert sink.documents[0].metadata["summary"] == "Short summary for readers"
        assert sink.documents[0].metadata["content_source"] == "extracted_text"
        dedup_document = mock_dedup.check_and_record.call_args.args[0]
        assert "unique-token-xyz" in dedup_document.text

    async def test_rss_content_html_extraction_reaches_canonical_document(self) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            canonical_sink=sink,
        )
        fake_item = _make_rss_feed_item(
            title="HTML feed title",
            description="Short fallback summary",
            content_html="<article>Full HTML article body with token-from-html</article>",
            extracted_text=None,
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        mock_ingestor.extract_content = AsyncMock(
            return_value="Full HTML article body with token-from-html"
        )
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-html",
                tenant_id="default",
                content_hash="a" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = (await coordinator.ingest_all())[0]

        assert result.status == "success"
        assert result.items_accepted == 1
        assert "token-from-html" in sink.documents[0].text
        assert sink.documents[0].metadata["summary"] == "Short fallback summary"
        assert sink.documents[0].metadata["content_source"] == "content_html"
        mock_ingestor.extract_content.assert_awaited_once_with(fake_item.content_html)


class TestFeedCoordinatorFeature39R2Regressions:
    pytestmark = pytest.mark.asyncio

    async def test_rss_full_body_update_with_same_legacy_item_key_is_not_seen_duplicate(
        self,
    ) -> None:
        from triple_hybrid_rag.ingestion.feed_coordinator import InMemoryFeedStateRepository

        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        state = InMemoryFeedStateRepository()
        first_item = _make_rss_feed_item(
            external_id="stable-guid",
            title="Stable title",
            description="Unchanged summary",
            extracted_text="Full body revision one",
            checksum="c" * 64,
        )
        second_item = _make_rss_feed_item(
            external_id="stable-guid",
            title="Stable title",
            description="Unchanged summary",
            extracted_text="Full body revision two with update-token",
            checksum="c" * 64,
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(side_effect=[[first_item], [second_item]])
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-rss",
                tenant_id="tenant-feed",
                content_hash="f" * 64,
                match=None,
                reason="unique",
            )
        )

        first = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            tenant_id="tenant-feed",
            canonical_sink=sink,
            state_repository=state,
        )
        first._feed_ingestor = mock_ingestor
        first._dedup = mock_dedup
        second = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            tenant_id="tenant-feed",
            canonical_sink=sink,
            state_repository=state,
        )
        second._feed_ingestor = mock_ingestor
        second._dedup = mock_dedup

        first_result = (await first.ingest_all())[0]
        second_result = (await second.ingest_all())[0]

        assert first_result.items_accepted == 1
        assert second_result.items_accepted == 1
        assert len(sink.documents) == 2
        assert sink.documents[0].item_key == first_item.compute_checksum()
        assert sink.documents[1].item_key == second_item.compute_checksum()
        assert sink.documents[0].content_hash != sink.documents[1].content_hash
        assert "update-token" in sink.documents[1].text

    async def test_rss_html_extraction_failure_falls_back_to_summary(self) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            canonical_sink=sink,
        )
        fake_item = _make_rss_feed_item(
            title="Fallback title",
            description="Fallback summary survives",
            content_html="<article>html body</article>",
            extracted_text=None,
        )
        mock_ingestor = MagicMock()
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        mock_ingestor.extract_content = AsyncMock(side_effect=RuntimeError("extractor unavailable"))
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-fallback",
                tenant_id="default",
                content_hash="d" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = (await coordinator.ingest_all())[0]

        assert result.items_accepted == 1
        assert sink.documents[0].text == "Fallback title\n\nFallback summary survives"
        assert sink.documents[0].metadata["content_source"] == "description"
        assert sink.documents[0].metadata["content_extraction_error"] == "RuntimeError"

    async def test_rss_html_without_extractor_falls_back_to_summary(self) -> None:
        config = RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            feed_rss_enabled=True,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config,
            feed_urls=["https://example.com/rss"],
            canonical_sink=sink,
        )
        fake_item = _make_rss_feed_item(
            title="No extractor title",
            description="No extractor summary",
            content_html="<article>ignored html body</article>",
            extracted_text=None,
        )
        mock_ingestor = MagicMock(spec=["parse_feed"])
        mock_ingestor.parse_feed = AsyncMock(return_value=[fake_item])
        coordinator._feed_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-no-extractor",
                tenant_id="default",
                content_hash="e" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = (await coordinator.ingest_all())[0]

        assert result.items_accepted == 1
        assert sink.documents[0].text == "No extractor title\n\nNo extractor summary"
        assert sink.documents[0].metadata["content_source"] == "description"
        assert "content_extraction_error" not in sink.documents[0].metadata


class TestFeedSourceStatusFailures:
    async def test_gdelt_partial_item_failure_returns_error_with_preserved_counters(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=True,
            feed_bluesky_enabled=False,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink(
            fail_on_call=2,
            failure_message="gdelt failed token=secret-value https://private.example/item",
        )
        coordinator = FeedCoordinator(config=config, canonical_sink=sink)
        mock_ingestor = MagicMock()
        mock_ingestor.poll = AsyncMock(
            return_value=_make_gdelt_poll_result(
                events=(
                    _make_gdelt_event(global_event_id="gdelt-good"),
                    _make_gdelt_event(global_event_id="gdelt-bad"),
                ),
                count=2,
            )
        )
        coordinator._gdelt_ingestor = mock_ingestor
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-gdelt-good",
                tenant_id="default",
                content_hash="1" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = [r for r in await coordinator.ingest_all() if r.source == "gdelt"][0]

        assert result.status == "error"
        assert result.items_total == 2
        assert result.items_accepted == 1
        assert result.items_failed == 1
        assert len(sink.documents) == 1
        assert result.error is not None
        assert "gdelt ingestion failed for 1 item" in result.error
        assert "secret-value" not in result.error
        assert "private.example" not in result.error

    async def test_bluesky_consume_failure_after_item_returns_error_and_keeps_effects(self) -> None:
        class FailingAfterFirstPostConsumer:
            is_enabled = True

            def __init__(self) -> None:
                self.connected = False
                self.disconnected = False

            async def connect(self) -> None:
                self.connected = True

            async def disconnect(self) -> None:
                self.disconnected = True

            async def consume(self):
                yield _make_bluesky_post(external_id="post-good")
                raise RuntimeError(
                    "stream failed access_token=secret-value https://private.example/stream"
                )

        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=True,
            feed_markets_enabled=False,
        )
        sink = RecordingCanonicalSink()
        coordinator = FeedCoordinator(
            config=config,
            bluesky_topics=("ai",),
            canonical_sink=sink,
        )
        consumer = FailingAfterFirstPostConsumer()
        coordinator._bluesky_consumer = consumer
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-bluesky-good",
                tenant_id="default",
                content_hash="2" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = [r for r in await coordinator.ingest_all() if r.source == "bluesky"][0]

        assert result.status == "error"
        assert result.items_total == 1
        assert result.items_accepted == 1
        assert result.items_failed == 1
        assert len(sink.documents) == 1
        assert consumer.connected is True
        assert consumer.disconnected is True
        assert result.error is not None
        assert "bluesky ingestion failed for 1 item" in result.error
        assert "secret-value" not in result.error
        assert "private.example" not in result.error

    async def test_markets_partial_item_failure_returns_error_with_preserved_counters(self) -> None:
        config = RAGConfig(
            feed_rss_enabled=False,
            feed_gdelt_enabled=False,
            feed_bluesky_enabled=False,
            feed_markets_enabled=True,
        )
        sink = RecordingCanonicalSink(
            fail_on_call=2,
            failure_message="markets failed api_key=secret-value https://private.example/market",
        )
        coordinator = FeedCoordinator(config=config, canonical_sink=sink)
        mock_client = MagicMock()
        mock_client.is_enabled = True
        mock_client.fetch_markets = AsyncMock(
            return_value=(
                _make_market_odds(market_id="market-good"),
                _make_market_odds(market_id="market-bad"),
            )
        )
        coordinator._markets_client = mock_client
        mock_dedup = MagicMock(spec=DedupOrchestrator)
        mock_dedup.check_and_record = AsyncMock(
            return_value=DedupDecision(
                should_ingest=True,
                tier=DedupTier.UNIQUE,
                document_id="doc-market-good",
                tenant_id="default",
                content_hash="3" * 64,
                match=None,
                reason="unique",
            )
        )
        coordinator._dedup = mock_dedup

        result = [r for r in await coordinator.ingest_all() if r.source == "markets"][0]

        assert result.status == "error"
        assert result.items_total == 2
        assert result.items_accepted == 1
        assert result.items_failed == 1
        assert len(sink.documents) == 1
        assert result.error is not None
        assert "markets ingestion failed for 1 item" in result.error
        assert "secret-value" not in result.error
        assert "private.example" not in result.error
