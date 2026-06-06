from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.ingestion.dedup import DedupDocument, DedupOrchestrator

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    source: str
    status: str
    items_total: int = 0
    items_accepted: int = 0
    items_duplicate: int = 0
    items_failed: int = 0
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class FeedCoordinator:
    """Orchestrate RSS, GDELT, Bluesky Jetstream, and Prediction Markets
    into a unified feed pipeline with shared cross-source deduplication.

    Each source is gated by a dedicated ``RAGConfig`` boolean flag:
    ``feed_rss_enabled``, ``feed_gdelt_enabled``, ``feed_bluesky_enabled``,
    ``feed_markets_enabled``.  When a source is disabled its step is skipped
    and a ``status="disabled"`` result is recorded.

    A single ``DedupOrchestrator`` is shared across every source so that
    a near-duplicate of an RSS item already ingested from GDELT is caught.

    Args:
        config: RAGConfig instance; uses ``get_settings()`` when None.
        feed_urls: Optional RSS feed URLs for the RSS source step.
        gdelt_query: Optional GDELT search query.
        bluesky_topics: Optional tuple of topic keywords for Bluesky filtering.
        markets_query: Optional free-text query for prediction markets.
        markets_source: Market source filter (``"all"``, ``"polymarket"``, ``"kalshi"``).
        markets_limit: Max results per market source.
    """

    _config: RAGConfig
    _feed_urls: list[str]
    _gdelt_query: str
    _bluesky_topics: tuple[str, ...]
    _markets_query: str
    _markets_source: str
    _markets_limit: int
    _dedup: DedupOrchestrator | None
    _feed_ingestor: Any | None
    _gdelt_ingestor: Any | None
    _bluesky_consumer: Any | None
    _markets_client: Any | None

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        feed_urls: list[str] | None = None,
        gdelt_query: str = "",
        bluesky_topics: tuple[str, ...] = (),
        markets_query: str = "",
        markets_source: str = "all",
        markets_limit: int = 20,
    ) -> None:
        self._config = config or get_settings()
        self._feed_urls = list(feed_urls) if feed_urls else []
        self._gdelt_query = gdelt_query
        self._bluesky_topics = bluesky_topics
        self._markets_query = markets_query
        self._markets_source = markets_source
        self._markets_limit = markets_limit
        self._dedup = None
        self._feed_ingestor = None
        self._gdelt_ingestor = None
        self._bluesky_consumer = None
        self._markets_client = None

    # ── lazy component factories ──────────────────────────────────────────

    def _get_dedup(self) -> DedupOrchestrator:
        if self._dedup is None:
            self._dedup = DedupOrchestrator(config=self._config)
        return self._dedup

    def _get_feed_ingestor(self) -> Any:
        if self._feed_ingestor is None:
            from triple_hybrid_rag.ingestion.feed_ingestion import FeedIngestor

            self._feed_ingestor = FeedIngestor(config=self._config)
        return self._feed_ingestor

    def _get_gdelt_ingestor(self) -> Any:
        if self._gdelt_ingestor is None:
            from triple_hybrid_rag.ingestion.gdelt import GdeltIngestor

            self._gdelt_ingestor = GdeltIngestor(config=self._config)
        return self._gdelt_ingestor

    def _get_bluesky_consumer(self) -> Any:
        if self._bluesky_consumer is None:
            from triple_hybrid_rag.web.bluesky_jetstream import (
                BlueskyJetstreamConsumer,
            )

            self._bluesky_consumer = BlueskyJetstreamConsumer(
                topics=self._bluesky_topics,
                config=self._config,
            )
        return self._bluesky_consumer

    def _get_markets_client(self) -> Any:
        if self._markets_client is None:
            from triple_hybrid_rag.web.prediction_markets import PredictionMarketClient

            self._markets_client = PredictionMarketClient(config=self._config)
        return self._markets_client

    # ── public entry point ────────────────────────────────────────────────

    async def ingest_all(self) -> list[IngestionResult]:
        """Run all configured feed sources and collect unified results.

        Each source is wrapped in its own try/except so one failure
        does not block the others.  All items pass through a shared
        ``DedupOrchestrator`` for cross-source deduplication.

        Returns:
            List of ``IngestionResult`` objects, one per source step.
        """
        results: list[IngestionResult] = []

        results.append(await self._ingest_rss())
        results.append(await self._ingest_gdelt())
        results.append(await self._ingest_bluesky())
        results.append(await self._ingest_markets())

        return results

    # ── per-source ingestion steps ────────────────────────────────────────

    async def _ingest_rss(self) -> IngestionResult:
        if not self._config.feed_rss_enabled:
            return IngestionResult(source="rss", status="disabled")

        if not self._feed_urls:
            return IngestionResult(
                source="rss", status="skipped", error="no feed URLs configured"
            )

        try:
            ingestor = self._get_feed_ingestor()
        except Exception as exc:
            logger.exception("Failed to initialize RSS feed ingestor")
            return IngestionResult(source="rss", status="error", error=str(exc))

        dedup = self._get_dedup()
        total = 0
        accepted = 0
        duplicate = 0
        failed = 0

        for url in self._feed_urls:
            try:
                items = await ingestor.parse_feed(url)
            except Exception as exc:
                logger.warning("RSS feed parse failed for %s: %s", url, exc)
                failed += 1
                continue

            total += len(items)
            for item in items:
                try:
                    decision = await dedup.check_and_record(
                        DedupDocument(
                            document_id=item.compute_checksum(),
                            tenant_id="default",
                            text=f"{item.title or ''} {item.description or ''}",
                            content_hash=item.checksum,
                        )
                    )
                    if decision.should_ingest:
                        accepted += 1
                    else:
                        duplicate += 1
                except Exception as exc:
                    logger.warning("Dedup check failed for RSS item %s: %s", item.external_id, exc)
                    failed += 1

        return IngestionResult(
            source="rss",
            status="success",
            items_total=total,
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            details={"urls": len(self._feed_urls)},
        )

    async def _ingest_gdelt(self) -> IngestionResult:
        if not self._config.feed_gdelt_enabled:
            return IngestionResult(source="gdelt", status="disabled")

        try:
            ingestor = self._get_gdelt_ingestor()
        except Exception as exc:
            logger.exception("Failed to initialize GDELT ingestor")
            return IngestionResult(source="gdelt", status="error", error=str(exc))

        try:
            result = await ingestor.poll()
        except Exception as exc:
            logger.exception("GDELT poll raised")
            return IngestionResult(source="gdelt", status="error", error=str(exc))

        if result.message and "disabled" in result.message.lower():
            return IngestionResult(source="gdelt", status="disabled", details={"message": result.message})
        if result.message and "error" in result.message.lower():
            return IngestionResult(
                source="gdelt", status="error", error=result.message, details={"message": result.message}
            )

        dedup = self._get_dedup()
        accepted = 0
        duplicate = 0
        failed = 0

        for event in result.events:
            try:
                decision = await dedup.check_and_record(
                    DedupDocument(
                        document_id=event.entity_cache_key,
                        tenant_id="default",
                        text=f"{event.actor1_name} {event.cameo_description} {event.actor2_name} {event.article_text}",
                        content_hash=hashlib.sha256(
                            event.entity_cache_key.encode()
                        ).hexdigest(),
                    )
                )
                if decision.should_ingest:
                    accepted += 1
                else:
                    duplicate += 1
            except Exception as exc:
                logger.warning("Dedup check failed for GDELT event %s: %s", event.global_event_id, exc)
                failed += 1

        return IngestionResult(
            source="gdelt",
            status="success",
            items_total=result.count,
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            details={"message": result.message},
        )

    async def _ingest_bluesky(self) -> IngestionResult:
        if not self._config.feed_bluesky_enabled:
            return IngestionResult(source="bluesky", status="disabled")

        try:
            consumer = self._get_bluesky_consumer()
        except Exception as exc:
            logger.exception("Failed to initialize Bluesky consumer")
            return IngestionResult(source="bluesky", status="error", error=str(exc))

        if not consumer.is_enabled:
            return IngestionResult(source="bluesky", status="disabled")

        dedup = self._get_dedup()
        accepted = 0
        duplicate = 0
        failed = 0
        total = 0

        try:
            await consumer.connect()
        except Exception as exc:
            logger.warning("Bluesky Jetstream connect failed: %s", exc)
            return IngestionResult(source="bluesky", status="error", error=str(exc))

        try:
            async for post in consumer.consume():
                total += 1
                try:
                    decision = await dedup.check_and_record(
                        DedupDocument(
                            document_id=post.compute_checksum(),
                            tenant_id="default",
                            text=post.text,
                            content_hash=post.compute_checksum(),
                        )
                    )
                    if decision.should_ingest:
                        accepted += 1
                    else:
                        duplicate += 1
                except Exception as exc:
                    logger.warning("Dedup check failed for Bluesky post %s: %s", post.external_id, exc)
                    failed += 1

                if total >= 50:
                    break
        except Exception as exc:
            logger.warning("Bluesky Jetstream consume error: %s", exc)
            if total == 0:
                return IngestionResult(source="bluesky", status="error", error=str(exc))
        finally:
            try:
                await consumer.disconnect()
            except Exception:
                pass

        return IngestionResult(
            source="bluesky",
            status="success",
            items_total=total,
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
        )

    async def _ingest_markets(self) -> IngestionResult:
        if not self._config.feed_markets_enabled:
            return IngestionResult(source="markets", status="disabled")

        try:
            client = self._get_markets_client()
        except Exception as exc:
            logger.exception("Failed to initialize prediction markets client")
            return IngestionResult(source="markets", status="error", error=str(exc))

        try:
            odds_list = await client.fetch_markets(
                query=self._markets_query,
                source=self._markets_source,
                limit=self._markets_limit,
            )
        except Exception as exc:
            logger.warning("Prediction market fetch failed: %s", exc)
            return IngestionResult(source="markets", status="error", error=str(exc))

        dedup = self._get_dedup()
        accepted = 0
        duplicate = 0
        failed = 0

        for odds in odds_list:
            try:
                outcome_texts = " ".join(
                    f"{o.label}:{o.probability:.3f}" for o in odds.outcomes
                )
                text = f"{odds.title} {outcome_texts}"
                doc_id = hashlib.sha256(
                    f"{odds.source.value}:{odds.market_id}".encode()
                ).hexdigest()

                decision = await dedup.check_and_record(
                    DedupDocument(
                        document_id=doc_id,
                        tenant_id="default",
                        text=text,
                        content_hash=hashlib.sha256(text.encode()).hexdigest(),
                    )
                )
                if decision.should_ingest:
                    accepted += 1
                else:
                    duplicate += 1
            except Exception as exc:
                logger.warning("Dedup check failed for market %s: %s", odds.market_id, exc)
                failed += 1

        return IngestionResult(
            source="markets",
            status="success",
            items_total=len(odds_list),
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            details={"source_filter": self._markets_source},
        )
