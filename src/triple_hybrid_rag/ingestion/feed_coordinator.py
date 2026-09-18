from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Awaitable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, cast

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.ingestion.dedup import DedupDocument, DedupOrchestrator
from triple_hybrid_rag.ingestion.service import CanonicalIngestionService, LegacyIngestorStrategy
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.types import SourceKind
from triple_hybrid_rag.web.safe_http import normalize_fetch_url

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeedCanonicalDocument:
    source: str
    source_key: str
    item_key: str
    source_uri: str
    title: str
    text: str
    content_hash: str
    collection: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FeedCanonicalIngestionReceipt:
    document_id: str
    source_uri: str
    status: str = "ingested"
    metadata: dict[str, Any] = field(default_factory=dict)


class FeedCanonicalSink(Protocol):
    async def ingest_feed_document(
        self, *, tenant_id: str, document: FeedCanonicalDocument
    ) -> FeedCanonicalIngestionReceipt: ...


class PostgresFeedCanonicalSink:
    """Persist feed documents through the canonical text ingestion path."""

    def __init__(
        self,
        pool: Any,
        *,
        config: RAGConfig | None = None,
        embedder: Any | None = None,
    ) -> None:
        self.pool = pool
        self.config = config
        self.embedder = embedder
        self._services: dict[str, CanonicalIngestionService] = {}

    def _pool_for(self, tenant_id: str) -> TenantScopedPool:
        if isinstance(self.pool, TenantScopedPool):
            return self.pool.for_tenant(tenant_id)
        return TenantScopedPool(self.pool, tenant_id)

    def _service_for(self, tenant_id: str, collection: str) -> CanonicalIngestionService:
        key = f"{tenant_id}\0{collection}"
        service = self._services.get(key)
        if service is None:
            pool = self._pool_for(tenant_id)
            service = CanonicalIngestionService(
                tenant_id=tenant_id,
                collection=collection,
                config=self.config,
                pool=pool,
                strategy=LegacyIngestorStrategy(
                    tenant_id=tenant_id,
                    collection=collection,
                    config=self.config,
                    pool=pool,
                    embedder=self.embedder,
                ),
            )
            self._services[key] = service
        return service

    async def ingest_feed_document(
        self, *, tenant_id: str, document: FeedCanonicalDocument
    ) -> FeedCanonicalIngestionReceipt:
        if not tenant_id.strip():
            raise ValueError("tenant_id must not be empty")
        if not document.text.strip():
            raise ValueError("feed document text must not be empty")
        source_metadata = {
            **document.metadata,
            "feed_source": document.source,
            "feed_source_key": document.source_key,
            "feed_item_key": document.item_key,
            "source_uri": document.source_uri,
            "content_hash": document.content_hash,
            "ingestion_mode": "feed_canonical_ingest_text",
        }
        result = await self._service_for(tenant_id, document.collection).ingest_text(
            document.text,
            tenant_id=tenant_id,
            collection=document.collection,
            title=document.title or document.item_key,
            source_uri=document.source_uri,
            source_kind=SourceKind.FEED,
            source_metadata=source_metadata,
            feed_guid=document.item_key,
            feed_url=document.source_uri,
            feed_title=document.title,
        )
        if not result.success:
            raise RuntimeError(result.error or "canonical feed ingestion failed")
        return FeedCanonicalIngestionReceipt(
            document_id=str(result.metadata.get("document_id") or ""),
            source_uri=document.source_uri,
            metadata=dict(result.metadata),
        )

    async def close(self) -> None:
        for service in self._services.values():
            await service.close()
        self._services.clear()


class FeedStateRepository(Protocol):
    async def has_seen_item(
        self, *, tenant_id: str, source: str, source_key: str, item_key: str
    ) -> bool: ...

    async def record_seen_item(
        self,
        *,
        tenant_id: str,
        source: str,
        source_key: str,
        item_key: str,
        metadata: dict[str, Any],
    ) -> None: ...

    async def set_cursor(
        self, *, tenant_id: str, source: str, source_key: str, cursor: str, metadata: dict[str, Any]
    ) -> None: ...

    async def get_cursor(self, *, tenant_id: str, source: str, source_key: str) -> str | None: ...

    async def record_failure(
        self, *, tenant_id: str, source: str, source_key: str, error: str, metadata: dict[str, Any]
    ) -> None: ...


class InMemoryFeedStateRepository:
    def __init__(self) -> None:
        self._seen: set[tuple[str, str, str, str]] = set()
        self._cursors: dict[tuple[str, str, str], str] = {}
        self.failures: list[dict[str, Any]] = []

    async def has_seen_item(
        self, *, tenant_id: str, source: str, source_key: str, item_key: str
    ) -> bool:
        return (tenant_id, source, source_key, item_key) in self._seen

    async def record_seen_item(
        self,
        *,
        tenant_id: str,
        source: str,
        source_key: str,
        item_key: str,
        metadata: dict[str, Any],
    ) -> None:
        del metadata
        self._seen.add((tenant_id, source, source_key, item_key))

    async def set_cursor(
        self, *, tenant_id: str, source: str, source_key: str, cursor: str, metadata: dict[str, Any]
    ) -> None:
        del metadata
        self._cursors[(tenant_id, source, source_key)] = cursor

    async def get_cursor(self, *, tenant_id: str, source: str, source_key: str) -> str | None:
        return self._cursors.get((tenant_id, source, source_key))

    async def record_failure(
        self, *, tenant_id: str, source: str, source_key: str, error: str, metadata: dict[str, Any]
    ) -> None:
        self.failures.append(
            {
                "tenant_id": tenant_id,
                "source": source,
                "source_key": source_key,
                "error": error,
                **metadata,
            }
        )


class AuditFeedStateRepository:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    def _pool_for(self, tenant_id: str) -> TenantScopedPool:
        if isinstance(self.pool, TenantScopedPool):
            return self.pool.for_tenant(tenant_id)
        return TenantScopedPool(self.pool, tenant_id)

    async def has_seen_item(
        self, *, tenant_id: str, source: str, source_key: str, item_key: str
    ) -> bool:
        event_id = _state_event_id(tenant_id, source, source_key, "item", item_key)
        async with self._pool_for(tenant_id).acquire() as conn:
            found = await conn.fetchval(
                "SELECT 1 FROM rag_audit_events WHERE tenant_id = $1 AND event_id = $2",
                tenant_id,
                event_id,
            )
        return found is not None

    async def record_seen_item(
        self,
        *,
        tenant_id: str,
        source: str,
        source_key: str,
        item_key: str,
        metadata: dict[str, Any],
    ) -> None:
        await self._upsert_event(
            tenant_id, source, source_key, "feed.item_seen", "ok", item_key, metadata
        )

    async def set_cursor(
        self, *, tenant_id: str, source: str, source_key: str, cursor: str, metadata: dict[str, Any]
    ) -> None:
        await self._upsert_event(
            tenant_id,
            source,
            source_key,
            "feed.cursor",
            "ok",
            "cursor",
            {"cursor": cursor, **metadata},
        )

    async def get_cursor(self, *, tenant_id: str, source: str, source_key: str) -> str | None:
        event_id = _state_event_id(tenant_id, source, source_key, "cursor", "cursor")
        async with self._pool_for(tenant_id).acquire() as conn:
            row = await conn.fetchrow(
                "SELECT metadata FROM rag_audit_events WHERE tenant_id = $1 AND event_id = $2",
                tenant_id,
                event_id,
            )
        metadata = _metadata_dict(row["metadata"] if row else None)
        return str(metadata.get("cursor")) if metadata.get("cursor") else None

    async def record_failure(
        self, *, tenant_id: str, source: str, source_key: str, error: str, metadata: dict[str, Any]
    ) -> None:
        await self._upsert_event(
            tenant_id,
            source,
            source_key,
            "feed.error",
            "error",
            _stable_key(error),
            {"error": error, **metadata},
        )

    async def _upsert_event(
        self,
        tenant_id: str,
        source: str,
        source_key: str,
        action: str,
        outcome: str,
        key: str,
        metadata: dict[str, Any],
    ) -> None:
        kind = (
            "cursor"
            if action == "feed.cursor"
            else "item"
            if action == "feed.item_seen"
            else "error"
        )
        event_id = _state_event_id(tenant_id, source, source_key, kind, key)
        async with self._pool_for(tenant_id).acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_audit_events (
                    event_id, tenant_id, actor, action, resource_type, resource_id, outcome, metadata, created_at
                ) VALUES ($1, $2, 'system:feed-coordinator', $3, 'feed', $4, $5, $6::jsonb, $7)
                ON CONFLICT (tenant_id, event_id) DO UPDATE SET
                    action = EXCLUDED.action, outcome = EXCLUDED.outcome, metadata = EXCLUDED.metadata
                """,
                event_id,
                tenant_id,
                action,
                f"{source}:{source_key}",
                outcome,
                json.dumps({"source": source, "source_key": source_key, **metadata}),
                datetime.now(UTC),
            )


def _stable_key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _state_event_id(tenant_id: str, source: str, source_key: str, kind: str, key: str) -> str:
    return f"feed-{kind}-{_stable_key(f'{tenant_id}:{source}:{source_key}:{key}')[:32]}"


def _metadata_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return dict(value or {})


def _validate_source_url(url: str) -> str:
    try:
        return cast(str, normalize_fetch_url(url))
    except ValueError as exc:
        message = str(exc)
        if "requires http or https" in message:
            raise ValueError("feed source URL must use http or https") from exc
        if "include a hostname" in message:
            raise ValueError("feed source URL must include a host") from exc
        raise ValueError(message.replace("Web fetch", "feed source URL")) from exc


@dataclass
class IngestionResult:
    source: str
    status: str
    items_total: int = 0
    items_accepted: int = 0
    items_duplicate: int = 0
    items_failed: int = 0
    items_not_ingested: int = 0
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
    _tenant_id: str
    _dedup: DedupOrchestrator | None
    _feed_ingestor: Any | None
    _gdelt_ingestor: Any | None
    _bluesky_consumer: Any | None
    _markets_client: Any | None
    _state: FeedStateRepository
    _canonical_sink: FeedCanonicalSink | None
    _collection: str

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
        tenant_id: str | None = None,
        state_repository: FeedStateRepository | None = None,
        pool: Any | None = None,
        canonical_sink: FeedCanonicalSink | None = None,
        collection: str = "feeds",
    ) -> None:
        self._config = config or get_settings()
        self._feed_urls = list(feed_urls) if feed_urls else []
        self._gdelt_query = gdelt_query
        self._bluesky_topics = bluesky_topics
        self._markets_query = markets_query
        self._markets_source = markets_source
        self._markets_limit = markets_limit
        self._tenant_id = tenant_id or self._config.default_tenant_id
        self._dedup = None
        self._feed_ingestor = None
        self._gdelt_ingestor = None
        self._bluesky_consumer = None
        self._markets_client = None
        self._state = state_repository or (
            AuditFeedStateRepository(pool) if pool is not None else InMemoryFeedStateRepository()
        )
        self._canonical_sink = canonical_sink or (
            PostgresFeedCanonicalSink(pool, config=self._config) if pool is not None else None
        )
        self._owns_canonical_sink = canonical_sink is None
        self._collection = collection

    async def close(self) -> None:
        """Close owned runtime clients while preserving injected sinks and database pools."""
        if self._owns_canonical_sink and isinstance(
            self._canonical_sink, PostgresFeedCanonicalSink
        ):
            await self._canonical_sink.close()
        if self._bluesky_consumer is not None:
            await self._bluesky_consumer.close()
            self._bluesky_consumer = None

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

            config = self._config
            if self._gdelt_query:
                config = self._config.model_copy(update={"rag_gdelt_query": self._gdelt_query})
            self._gdelt_ingestor = GdeltIngestor(config=config)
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

    async def _already_seen(self, source: str, source_key: str, item_key: str) -> bool:
        return await self._state.has_seen_item(
            tenant_id=self._tenant_id, source=source, source_key=source_key, item_key=item_key
        )

    async def _record_seen(
        self, source: str, source_key: str, item_key: str, metadata: dict[str, Any]
    ) -> None:
        await self._state.record_seen_item(
            tenant_id=self._tenant_id,
            source=source,
            source_key=source_key,
            item_key=item_key,
            metadata=metadata,
        )

    async def _set_cursor(
        self, source: str, source_key: str, cursor: str, metadata: dict[str, Any]
    ) -> None:
        await self._state.set_cursor(
            tenant_id=self._tenant_id,
            source=source,
            source_key=source_key,
            cursor=cursor,
            metadata=metadata,
        )

    async def _record_failure(
        self, source: str, source_key: str, error: str, metadata: dict[str, Any]
    ) -> None:
        await self._state.record_failure(
            tenant_id=self._tenant_id,
            source=source,
            source_key=source_key,
            error=error,
            metadata=metadata,
        )

    async def _ingest_canonical_document(
        self, document: FeedCanonicalDocument
    ) -> FeedCanonicalIngestionReceipt | None:
        if self._canonical_sink is None:
            return None
        return await self._canonical_sink.ingest_feed_document(
            tenant_id=self._tenant_id, document=document
        )

    async def _process_canonical_candidate(
        self,
        *,
        source: str,
        source_key: str,
        item_key: str,
        canonical_document: FeedCanonicalDocument,
        dedup_document: DedupDocument,
        seen_metadata: dict[str, Any],
        cursor: str,
        cursor_metadata: dict[str, Any] | None = None,
        state_item_key: str | None = None,
    ) -> str:
        seen_item_key = state_item_key or item_key
        if await self._already_seen(source, source_key, seen_item_key):
            return "duplicate"
        receipt = await self._ingest_canonical_document(canonical_document)
        if receipt is None:
            await self._record_failure(
                source, source_key, "dry_run_no_canonical_sink", {"item_key": item_key}
            )
            return "not_ingested"
        decision = await self._get_dedup().check_and_record(dedup_document)
        await self._record_seen(
            source,
            source_key,
            seen_item_key,
            {
                **seen_metadata,
                "item_key": item_key,
                "state_item_key": seen_item_key,
                "canonical_document_id": receipt.document_id,
                "canonical_source_uri": receipt.source_uri,
            },
        )
        await self._set_cursor(source, source_key, cursor, cursor_metadata or {})
        return "accepted" if decision.should_ingest else "duplicate"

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

    async def _rss_text_and_metadata(
        self, item: Any, ingestor: Any
    ) -> tuple[str, str, dict[str, Any]]:
        title = str(item.title or "").strip()
        summary = str(item.description or "").strip()
        extracted_text = str(item.extracted_text or "").strip()
        content_source = "extracted_text" if extracted_text else "description"
        extraction_error: str | None = None

        if not extracted_text and item.content_html:
            extractor = getattr(ingestor, "extract_content", None)
            if callable(extractor):
                try:
                    extracted = extractor(item.content_html)
                    if isinstance(extracted, Awaitable):
                        extracted = await extracted
                    extracted_text = str(extracted or "").strip()
                    if extracted_text:
                        content_source = "content_html"
                except Exception as exc:  # preserve summary fallback when optional extraction fails
                    extraction_error = type(exc).__name__

        body = extracted_text or summary
        text = "\n\n".join(part for part in (title, body) if part).strip()
        dedup_text = " ".join(part for part in (title, body) if part).strip()
        metadata: dict[str, Any] = {"content_source": content_source}
        if summary:
            metadata["summary"] = summary
        if extraction_error:
            metadata["content_extraction_error"] = extraction_error
        return text, dedup_text, metadata

    async def _ingest_rss(self) -> IngestionResult:
        if not self._config.feed_rss_enabled:
            return IngestionResult(source="rss", status="disabled")

        if not self._feed_urls:
            return IngestionResult(source="rss", status="skipped", error="no feed URLs configured")

        try:
            ingestor = self._get_feed_ingestor()
        except Exception as exc:
            logger.exception("Failed to initialize RSS feed ingestor")
            return IngestionResult(source="rss", status="error", error=str(exc))

        total = 0
        accepted = 0
        duplicate = 0
        failed = 0
        not_ingested = 0

        for raw_url in self._feed_urls:
            try:
                url = _validate_source_url(raw_url)
                items = await ingestor.parse_feed(url)
            except Exception as exc:
                logger.warning("RSS feed parse failed for %s: %s", raw_url, exc)
                await self._record_failure("rss", _stable_key(raw_url), str(exc), {"url": raw_url})
                failed += 1
                continue

            total += len(items)
            source_key = _stable_key(url)
            for item in items:
                item_key = item.compute_checksum()
                try:
                    text, dedup_text, rss_metadata = await self._rss_text_and_metadata(
                        item, ingestor
                    )
                    content_hash = hashlib.sha256(text.encode()).hexdigest()
                    state_item_key = _stable_key(f"{item_key}:{content_hash}")
                    outcome = await self._process_canonical_candidate(
                        source="rss",
                        source_key=source_key,
                        item_key=item_key,
                        canonical_document=FeedCanonicalDocument(
                            source="rss",
                            source_key=source_key,
                            item_key=item_key,
                            source_uri=item.link or item.source_url or url,
                            title=item.title or item.external_id,
                            text=text,
                            content_hash=content_hash,
                            collection=self._collection,
                            metadata={
                                "external_id": item.external_id,
                                "source_url": url,
                                "published_at": item.published_at.isoformat()
                                if item.published_at
                                else None,
                                **rss_metadata,
                            },
                        ),
                        dedup_document=DedupDocument(
                            document_id=item.compute_checksum(),
                            tenant_id=self._tenant_id,
                            text=dedup_text,
                            content_hash=content_hash,
                        ),
                        seen_metadata={
                            "external_id": item.external_id,
                            "source_url": url,
                            "content_hash": content_hash,
                        },
                        cursor=item.external_id,
                        cursor_metadata={"source_url": url},
                        state_item_key=state_item_key,
                    )
                    if outcome == "accepted":
                        accepted += 1
                    elif outcome == "duplicate":
                        duplicate += 1
                    else:
                        not_ingested += 1
                except Exception as exc:
                    logger.warning("Dedup check failed for RSS item %s: %s", item.external_id, exc)
                    failed += 1

        return IngestionResult(
            source="rss",
            status="error" if failed else "success",
            error=f"rss ingestion failed for {failed} item(s)" if failed else None,
            items_total=total,
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            items_not_ingested=not_ingested,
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
            return IngestionResult(
                source="gdelt", status="disabled", details={"message": result.message}
            )
        if result.message and "error" in result.message.lower():
            return IngestionResult(
                source="gdelt",
                status="error",
                error=result.message,
                details={"message": result.message},
            )

        accepted = 0
        duplicate = 0
        failed = 0
        not_ingested = 0

        source_key = _stable_key(self._gdelt_query or "default")
        for event in result.events:
            item_key = event.entity_cache_key
            try:
                text = f"{event.actor1_name} {event.cameo_description} {event.actor2_name}\n\n{event.article_text}".strip()
                content_hash = hashlib.sha256(text.encode()).hexdigest()
                outcome = await self._process_canonical_candidate(
                    source="gdelt",
                    source_key=source_key,
                    item_key=item_key,
                    canonical_document=FeedCanonicalDocument(
                        source="gdelt",
                        source_key=source_key,
                        item_key=item_key,
                        source_uri=event.source_url or f"gdelt://event/{event.global_event_id}",
                        title=f"GDELT {event.global_event_id}",
                        text=text,
                        content_hash=content_hash,
                        collection=self._collection,
                        metadata={
                            "global_event_id": event.global_event_id,
                            "event_date": event.event_date,
                            "cameo_code": event.cameo_code,
                            "goldstein_scale": event.goldstein_scale,
                            "avg_tone": event.avg_tone,
                        },
                    ),
                    dedup_document=DedupDocument(
                        document_id=event.entity_cache_key,
                        tenant_id=self._tenant_id,
                        text=f"{event.actor1_name} {event.cameo_description} {event.actor2_name} {event.article_text}",
                        content_hash=hashlib.sha256(event.entity_cache_key.encode()).hexdigest(),
                    ),
                    seen_metadata={
                        "global_event_id": event.global_event_id,
                        "source_url": event.source_url,
                    },
                    cursor=event.global_event_id,
                )
                if outcome == "accepted":
                    accepted += 1
                elif outcome == "duplicate":
                    duplicate += 1
                else:
                    not_ingested += 1
            except Exception as exc:
                logger.warning(
                    "Dedup check failed for GDELT event %s: %s", event.global_event_id, exc
                )
                failed += 1

        return IngestionResult(
            source="gdelt",
            status="error" if failed else "success",
            error=f"gdelt ingestion failed for {failed} item(s)" if failed else None,
            items_total=result.count,
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            items_not_ingested=not_ingested,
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

        accepted = 0
        duplicate = 0
        failed = 0
        not_ingested = 0
        total = 0

        try:
            await consumer.connect()
        except Exception as exc:
            logger.warning("Bluesky Jetstream connect failed: %s", exc)
            return IngestionResult(source="bluesky", status="error", error=str(exc))

        try:
            source_key = _stable_key("|".join(self._bluesky_topics) or "all")
            async for post in consumer.consume():
                total += 1
                item_key = post.compute_checksum()
                try:
                    cursor = getattr(post, "cursor", None) or post.external_id
                    outcome = await self._process_canonical_candidate(
                        source="bluesky",
                        source_key=source_key,
                        item_key=item_key,
                        canonical_document=FeedCanonicalDocument(
                            source="bluesky",
                            source_key=source_key,
                            item_key=item_key,
                            source_uri=getattr(post, "source_uri", None) or post.external_id,
                            title=f"Bluesky post {post.external_id}",
                            text=post.text,
                            content_hash=post.compute_checksum(),
                            collection=self._collection,
                            metadata={
                                "external_id": post.external_id,
                                "did": post.did,
                                "created_at": post.created_at,
                                "langs": list(post.langs),
                                "matched_topics": list(post.matched_topics),
                                "content_revision": getattr(post, "content_revision", None),
                                "cursor": cursor,
                            },
                        ),
                        dedup_document=DedupDocument(
                            document_id=post.compute_checksum(),
                            tenant_id=self._tenant_id,
                            text=post.text,
                            content_hash=post.compute_checksum(),
                        ),
                        seen_metadata={"external_id": post.external_id, "did": post.did},
                        cursor=str(cursor),
                    )
                    if outcome == "accepted":
                        accepted += 1
                    elif outcome == "duplicate":
                        duplicate += 1
                    else:
                        not_ingested += 1
                except Exception as exc:
                    logger.warning(
                        "Dedup check failed for Bluesky post %s: %s", post.external_id, exc
                    )
                    failed += 1

                if total >= 50:
                    break
        except Exception as exc:
            logger.warning("Bluesky Jetstream consume error: %s", exc)
            failed += 1
        finally:
            try:
                await consumer.disconnect()
            except Exception:
                pass

        return IngestionResult(
            source="bluesky",
            status="error" if failed else "success",
            error=f"bluesky ingestion failed for {failed} item(s)" if failed else None,
            items_total=total,
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            items_not_ingested=not_ingested,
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

        accepted = 0
        duplicate = 0
        failed = 0
        not_ingested = 0

        for odds in odds_list:
            try:
                outcome_texts = " ".join(f"{o.label}:{o.probability:.3f}" for o in odds.outcomes)
                text = f"{odds.title} {outcome_texts}"
                source_key = _stable_key(f"{self._markets_source}:{self._markets_query}")
                content_hash = hashlib.sha256(text.encode()).hexdigest()
                doc_id = hashlib.sha256(
                    f"{odds.source.value}:{odds.market_id}:{content_hash}".encode()
                ).hexdigest()
                outcome = await self._process_canonical_candidate(
                    source="markets",
                    source_key=source_key,
                    item_key=doc_id,
                    canonical_document=FeedCanonicalDocument(
                        source="markets",
                        source_key=source_key,
                        item_key=doc_id,
                        source_uri=f"market://{odds.source.value}/{odds.market_id}",
                        title=odds.title,
                        text=text,
                        content_hash=content_hash,
                        collection=self._collection,
                        metadata={
                            "market_id": odds.market_id,
                            "market_source": odds.source.value,
                            "timestamp": odds.timestamp.isoformat(),
                        },
                    ),
                    dedup_document=DedupDocument(
                        document_id=doc_id,
                        tenant_id=self._tenant_id,
                        text=text,
                        content_hash=content_hash,
                    ),
                    seen_metadata={"market_id": odds.market_id, "market_source": odds.source.value},
                    cursor=odds.market_id,
                )
                if outcome == "accepted":
                    accepted += 1
                elif outcome == "duplicate":
                    duplicate += 1
                else:
                    not_ingested += 1
            except Exception as exc:
                logger.warning("Dedup check failed for market %s: %s", odds.market_id, exc)
                failed += 1

        return IngestionResult(
            source="markets",
            status="error" if failed else "success",
            error=f"markets ingestion failed for {failed} item(s)" if failed else None,
            items_total=len(odds_list),
            items_accepted=accepted,
            items_duplicate=duplicate,
            items_failed=failed,
            items_not_ingested=not_ingested,
            details={"source_filter": self._markets_source},
        )
