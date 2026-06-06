from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.dedup import (
    DedupDecision,
    DedupMatch,
    DedupOrchestrator,
    DedupTier,
)
from triple_hybrid_rag.ingestion.feed_coordinator import FeedCoordinator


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
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        rss_result = [r for r in results if r.source == "rss"][0]
        assert rss_result.status == "disabled"

    async def test_gdelt_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        gdelt_result = [r for r in results if r.source == "gdelt"][0]
        assert gdelt_result.status == "disabled"

    async def test_bluesky_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config)
        results = await coordinator.ingest_all()
        bluesky_result = [r for r in results if r.source == "bluesky"][0]
        assert bluesky_result.status == "disabled"

    async def test_markets_disabled_returns_disabled_status(self) -> None:
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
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
        config = RAGConfig(feed_rss_enabled=True, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config, feed_urls=[])
        results = await coordinator.ingest_all()
        rss = [r for r in results if r.source == "rss"][0]
        assert rss.status == "skipped"
        assert rss.error == "no feed URLs configured"

    async def test_rss_parse_feed_and_dedup(self) -> None:
        config = RAGConfig(feed_rss_enabled=True, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config, feed_urls=["https://example.com/rss"])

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

    async def test_rss_duplicate_detected(self) -> None:
        config = RAGConfig(feed_rss_enabled=True, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config, feed_urls=["https://example.com/rss"])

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
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=True, feed_bluesky_enabled=False, feed_markets_enabled=False)
        coordinator = FeedCoordinator(config=config)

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
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=True, feed_bluesky_enabled=False, feed_markets_enabled=False)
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

        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
        consumer = BlueskyJetstreamConsumer(config=config)
        assert consumer.is_enabled is False

    async def test_bluesky_disabled_flag_skips(self) -> None:
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=False)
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

        coordinator = FeedCoordinator(config=config, bluesky_topics=("hello",))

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
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=True)
        coordinator = FeedCoordinator(config=config)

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
        config = RAGConfig(feed_rss_enabled=False, feed_gdelt_enabled=False, feed_bluesky_enabled=False, feed_markets_enabled=True)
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
            config=__import__("triple_hybrid_rag.ingestion.dedup", fromlist=["DedupConfig"]).DedupConfig(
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
