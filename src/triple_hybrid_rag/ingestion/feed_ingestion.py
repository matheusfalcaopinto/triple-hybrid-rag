# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false, reportUnknownVariableType=false
"""RSS/Atom feed ingestion with content extraction via trafilatura.

This module consumes optional feedparser and trafilatura packages for
parsing RSS 2.0/Atom feeds and extracting clean text from linked HTML content.
All external dependencies are imported lazily so the module remains import-safe
when the optional packages are not installed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.web.safe_http import DEFAULT_MAX_RESPONSE_BYTES, fetch_url

logger = logging.getLogger(__name__)

FEED_INGESTION_SCHEMA_VERSION = "feed-ingestion/v1"

# ── Optional dependency detection ────────────────────────────────────────────


def _check_package_available(package_name: str) -> bool:
    try:
        spec = importlib.util.find_spec(package_name)
        return spec is not None
    except (ModuleNotFoundError, ValueError):
        # Module may be installed as a synthetic test fake without __spec__
        return package_name in sys.modules


_FEEDPARSER_AVAILABLE = _check_package_available("feedparser")
_TRAFILATURA_AVAILABLE = _check_package_available("trafilatura")


def _ensure_feedparser() -> None:
    if not _FEEDPARSER_AVAILABLE:
        raise RuntimeError(
            "feedparser is required for RSS/Atom feed parsing. "
            + "Install with: uv sync --extra feed"
        )


def _ensure_trafilatura() -> None:
    if not _TRAFILATURA_AVAILABLE:
        raise RuntimeError(
            "trafilatura is required for HTML content extraction. "
            + "Install with: uv sync --extra feed"
        )


# ── Data types ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FeedItem:
    """Parsed feed item ready for ingestion into the document pipeline."""

    external_id: str
    title: str
    link: str | None = None
    description: str | None = None
    content_html: str | None = None
    extracted_text: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    source_url: str | None = None
    checksum: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def compute_checksum(self) -> str:
        material = f"{self.title or ''}::{self.external_id}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FeedSource:
    """Persisted feed source configuration."""

    source_id: str
    tenant_id: str
    source_kind: str
    display_name: str
    canonical_source: str
    poll_interval_seconds: int | None = None
    is_enabled: bool = True
    last_polled_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True)
class IngestedFeedItem:
    """Result of ingesting a single feed item."""

    item_id: str
    external_id: str
    title: str | None
    status: str
    document_id: str | None = None
    error: str | None = None
    text: str = ""
    summary: str | None = None
    content_source: str | None = None
    content_hash: str | None = None
    extraction_error: str | None = None


@dataclass(frozen=True)
class FeedIngestionResult:
    """Summary of a feed ingestion run."""

    source_id: str
    items_total: int
    items_new: int = 0
    items_skipped: int = 0
    items_failed: int = 0
    errors: list[str] = field(default_factory=list)
    ingested: list[IngestedFeedItem] = field(default_factory=list)


# ── FeedIngestor ─────────────────────────────────────────────────────────────


class FeedIngestor:
    """Parse RSS/Atom feeds and extract clean content for ingestion.

    All external API calls (feedparser, trafilatura, HTTP fetches) are
    optional and only executed when the corresponding packages are installed
    and the feature flag is enabled.
    """

    def __init__(self, *, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()

    @property
    def enabled(self) -> bool:
        return bool(self.config.rag_feed_ingestion_enabled)

    async def parse_feed(self, url: str) -> list[FeedItem]:
        """Parse an RSS or Atom feed at *url* into a list of FeedItem objects.

        Args:
            url: Public URL of the feed.

        Returns:
            Parsed feed items with normalized metadata.

        Raises:
            RuntimeError: If feedparser is not installed.
        """
        _ensure_feedparser()
        import feedparser  # type: ignore[import-not-found]  # noqa: I001

        logger.info("Parsing feed: %s", url)
        try:
            response = await fetch_url(
                url,
                timeout_ms=int(getattr(self.config, "rag_web_fetch_timeout_ms", 30000)),
                max_bytes=DEFAULT_MAX_RESPONSE_BYTES,
            )
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status}")
            parsed = feedparser.parse(response.body)
        except Exception as exc:
            logger.error("Failed to parse feed %s: %s", url, exc)
            raise RuntimeError(f"Feed parse error for {url}: {exc}") from exc

        if parsed.bozo and not parsed.entries:
            bozo_msg = (
                getattr(parsed.bozo_exception, "message", str(parsed.bozo_exception))
                if hasattr(parsed, "bozo_exception")
                else "unknown parse error"
            )
            logger.warning("Feed %s reported parse issues: %s", url, bozo_msg)

        items: list[FeedItem] = []
        for entry in parsed.entries:
            item = self._entry_to_feed_item(entry, source_url=url)
            items.append(item)

        logger.info("Parsed %d items from %s", len(items), url)
        return self._deduplicate_items(items)

    async def extract_content(self, html: str) -> str:
        """Extract clean text from HTML using trafilatura.

        Args:
            html: Raw HTML content string.

        Returns:
            Extracted plain text content. Returns empty string on failure.

        Raises:
            RuntimeError: If trafilatura is not installed.
        """
        _ensure_trafilatura()
        import trafilatura  # type: ignore[import-not-found]  # noqa: I001

        try:
            result = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                include_images=False,
                output_format="txt",
            )
            return (result or "").strip()
        except Exception as exc:
            logger.error("trafilatura extraction failed: %s", exc)
            return ""

    async def _effective_item_text(
        self, item: FeedItem
    ) -> tuple[str, str | None, str | None, str | None]:
        title = str(item.title or "").strip()
        summary = str(item.description or "").strip() or None
        extracted_text = str(item.extracted_text or "").strip()
        extraction_error: str | None = None

        content_source: str | None
        if extracted_text:
            body = extracted_text
            content_source = "extracted_text"
        else:
            body = summary or ""
            content_source = "description" if summary else "title" if title else None
            if item.content_html and _TRAFILATURA_AVAILABLE:
                try:
                    extracted = (await self.extract_content(item.content_html)).strip()
                except Exception as exc:
                    extraction_error = type(exc).__name__
                else:
                    if extracted:
                        body = extracted
                        content_source = "content_html"

        text = "\n\n".join(part for part in (title, body) if part).strip()
        return text, summary, content_source, extraction_error

    async def ingest_items(
        self,
        items: list[FeedItem],
        *,
        source_id: str,
        tenant_id: str = "default",
    ) -> FeedIngestionResult:
        """Process parsed feed items and produce an ingestion result.

        Deduplication is performed by external_id within the batch.
        Items missing both title and description are skipped.

        Args:
            items: Parsed FeedItem objects.
            source_id: Feed source identifier.
            tenant_id: Tenant scope.

        Returns:
            Summary result with per-item status.
        """
        deduped = self._deduplicate_items(items)
        result_items: list[IngestedFeedItem] = []
        errors: list[str] = []
        new_count = 0
        skip_count = 0
        fail_count = 0

        for item in deduped:
            try:
                checksum = item.checksum or item.compute_checksum()
                text, summary, content_source, extraction_error = await self._effective_item_text(
                    item
                )
                content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None

                if not text:
                    skip_count += 1
                    result_items.append(
                        IngestedFeedItem(
                            item_id=checksum,
                            external_id=item.external_id,
                            title=item.title or item.description,
                            status="skipped",
                            summary=summary,
                            content_source=content_source,
                            extraction_error=extraction_error,
                        )
                    )
                    continue

                new_count += 1
                result_items.append(
                    IngestedFeedItem(
                        item_id=checksum,
                        external_id=item.external_id,
                        title=item.title or item.description,
                        status="pending",
                        text=text,
                        summary=summary,
                        content_source=content_source,
                        content_hash=content_hash,
                        extraction_error=extraction_error,
                    )
                )
            except Exception as exc:
                fail_count += 1
                error_msg = f"{item.external_id}: {exc}"
                errors.append(error_msg)
                logger.exception("Failed to ingest feed item %s", item.external_id)
                result_items.append(
                    IngestedFeedItem(
                        item_id=item.compute_checksum(),
                        external_id=item.external_id,
                        title=item.title,
                        status="failed",
                        error=error_msg,
                    )
                )

        return FeedIngestionResult(
            source_id=source_id,
            items_total=len(deduped),
            items_new=new_count,
            items_skipped=skip_count,
            items_failed=fail_count,
            errors=errors,
            ingested=result_items,
        )

    def _entry_to_feed_item(self, entry: Any, *, source_url: str | None = None) -> FeedItem:
        """Convert a feedparser entry dict into a FeedItem dataclass."""
        guid = str(getattr(entry, "id", "") or entry.get("id", ""))
        title = str(getattr(entry, "title", "") or entry.get("title", ""))
        link = str(getattr(entry, "link", "") or entry.get("link", "")) or None
        description = str(getattr(entry, "summary", "") or entry.get("summary", "")) or None

        author = None
        author_detail = getattr(entry, "author_detail", None)
        if author_detail and isinstance(author_detail, dict):
            author = str(author_detail.get("name", "")) or None
        if not author:
            raw_author = getattr(entry, "author", None) or entry.get("author", "")
            if raw_author:
                author = str(raw_author)

        published_at = None
        published_parsed = getattr(entry, "published_parsed", None)
        if published_parsed:
            try:
                import time

                published_at = datetime.fromtimestamp(time.mktime(published_parsed), tz=UTC)
            except (OverflowError, OSError):
                pass

        content_html = None
        content_list = getattr(entry, "content", None) or entry.get("content", [])
        if isinstance(content_list, list) and content_list:
            first_content = content_list[0]
            if isinstance(first_content, dict):
                content_html = str(first_content.get("value", "")) or None

        if not guid:
            guid_parts = [link or "", title]
            guid = hashlib.sha256("::".join(guid_parts).encode("utf-8")).hexdigest()

        metadata: dict[str, Any] = {
            "source_url": source_url,
            "schema_version": FEED_INGESTION_SCHEMA_VERSION,
        }
        tags = getattr(entry, "tags", None) or entry.get("tags", [])
        if isinstance(tags, list):
            tag_terms = [
                str(tag.get("term", "")) if isinstance(tag, dict) else str(tag) for tag in tags
            ]
            metadata["tags"] = [t for t in tag_terms if t]

        checksum = hashlib.sha256(f"{title}::{guid}".encode()).hexdigest()

        return FeedItem(
            external_id=guid,
            title=title,
            link=link,
            description=description,
            content_html=content_html,
            author=author,
            published_at=published_at,
            source_url=source_url,
            checksum=checksum,
            metadata=metadata,
        )

    @staticmethod
    def _deduplicate_items(items: list[FeedItem]) -> list[FeedItem]:
        seen: set[str] = set()
        result: list[FeedItem] = []
        for item in items:
            key = item.external_id
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            result.append(item)
        return result


# ── FeedSourceStore (in-memory CRUD) ─────────────────────────────────────────


class FeedSourceStore:
    """In-memory CRUD store for feed source configurations.

    Production deployments may swap this with a database-backed
    implementation reading from the ``rag_feed_sources`` table.
    """

    def __init__(self) -> None:
        self._sources: dict[str, FeedSource] = {}

    def add_source(
        self,
        *,
        tenant_id: str,
        url: str,
        display_name: str,
        source_kind: str = "rss",
        poll_interval_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FeedSource:
        """Register a new feed source.

        Args:
            tenant_id: Tenant scope.
            url: Feed URL (used as canonical_source).
            display_name: Human-readable label.
            source_kind: ``rss`` or ``atom``.
            poll_interval_seconds: Optional override for polling frequency.
            metadata: Arbitrary metadata.

        Returns:
            The created FeedSource.

        Raises:
            ValueError: If a source with the same tenant/kind/url already exists.
        """
        canonical = _normalize_source_url(url)
        for existing in self._sources.values():
            if (
                existing.tenant_id == tenant_id
                and existing.source_kind == source_kind
                and existing.canonical_source == canonical
            ):
                raise ValueError(
                    f"Feed source already exists: tenant={tenant_id} kind={source_kind} url={canonical}"
                )

        source_id = _make_source_id(tenant_id, source_kind, canonical)
        now = datetime.now(tz=UTC)
        source = FeedSource(
            source_id=source_id,
            tenant_id=tenant_id,
            source_kind=source_kind,
            display_name=display_name,
            canonical_source=canonical,
            poll_interval_seconds=poll_interval_seconds,
            is_enabled=True,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self._sources[source_id] = source
        logger.info("Added feed source %s (%s -> %s)", source_id, display_name, canonical)
        return source

    def list_sources(self, tenant_id: str | None = None) -> list[FeedSource]:
        """List all registered feed sources, optionally filtered by tenant."""
        sources = list(self._sources.values())
        if tenant_id:
            sources = [s for s in sources if s.tenant_id == tenant_id]
        return sorted(sources, key=lambda s: s.created_at or datetime.min)

    def get_source(self, source_id: str) -> FeedSource | None:
        """Look up a single feed source by id."""
        return self._sources.get(source_id)

    def remove_source(self, source_id: str) -> bool:
        """Remove a feed source by id. Returns True if removed."""
        if source_id in self._sources:
            del self._sources[source_id]
            logger.info("Removed feed source %s", source_id)
            return True
        return False

    def update_source(
        self,
        source_id: str,
        *,
        display_name: str | None = None,
        poll_interval_seconds: int | None = None,
        is_enabled: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FeedSource | None:
        """Update mutable fields of an existing feed source.

        Returns the updated FeedSource, or None if not found.
        """
        existing = self._sources.get(source_id)
        if existing is None:
            return None

        updates: dict[str, Any] = {}
        if display_name is not None:
            updates["display_name"] = display_name
        if poll_interval_seconds is not None:
            updates["poll_interval_seconds"] = poll_interval_seconds
        if is_enabled is not None:
            updates["is_enabled"] = is_enabled
        if metadata is not None:
            updates["metadata"] = dict(metadata)
        updates["updated_at"] = datetime.now(tz=UTC)

        updated = FeedSource(
            source_id=existing.source_id,
            tenant_id=existing.tenant_id,
            source_kind=existing.source_kind,
            display_name=updates.get("display_name", existing.display_name),
            canonical_source=existing.canonical_source,
            poll_interval_seconds=updates.get(
                "poll_interval_seconds", existing.poll_interval_seconds
            ),
            is_enabled=updates.get("is_enabled", existing.is_enabled),
            last_polled_at=existing.last_polled_at,
            metadata=updates.get("metadata", existing.metadata),
            created_at=existing.created_at,
            updated_at=updates["updated_at"],
        )
        self._sources[source_id] = updated
        logger.info("Updated feed source %s", source_id)
        return updated


def _normalize_source_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def _make_source_id(tenant_id: str, kind: str, canonical: str) -> str:
    material = f"{tenant_id}:{kind}:{canonical}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]
