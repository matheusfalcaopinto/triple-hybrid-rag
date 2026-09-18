# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false, reportMissingImports=false
"""Docker+Playwright-based institutional page change monitoring.

Monitors institutional web pages for DOM changes at configurable intervals
and sends webhook notifications when changes are detected. All external
dependencies (playwright, docker) are optional and detected lazily so the
module remains import-safe when they are not installed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import ipaddress
import json
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode, urljoin, urlparse, urlunparse

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.ingestion.feed_coordinator import (
    AuditFeedStateRepository,
    FeedStateRepository,
)
from triple_hybrid_rag.web.safe_http import (
    DEFAULT_MAX_RESPONSE_BYTES,
)
from triple_hybrid_rag.web.safe_http import (
    fetch_url as _safe_fetch_url,
)
from triple_hybrid_rag.web.safe_http import (
    normalize_fetch_url as _normalize_fetch_url,
)

logger = logging.getLogger(__name__)

# ── SSRF-safe URL validation ─────────────────────────────────────────────────

_UNSAFE_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "metadata",
        "metadata.google.internal",
        "169.254.169.254",
        "instance-data",
    }
)


def _is_unsafe_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _validate_monitor_url(url: str, *, allowed_netlocs: tuple[str, ...] = ()) -> str:
    """Validate and normalize a URL for safe institutional monitoring.

    Args:
        url: The URL to validate.

    Returns:
        Normalized URL string.

    Raises:
        ValueError: If the URL fails SSRF safety checks.
    """
    try:
        safe_url = _normalize_fetch_url(url, allowed_netlocs=allowed_netlocs)
    except ValueError as exc:
        message = str(exc)
        message = message.replace("Web fetch requires", "Monitor URL requires")
        message = message.replace("Web fetch URL", "Monitor URL")
        message = message.replace("Web fetch host", "Monitor URL host")
        raise ValueError(message) from exc

    parsed = urlparse(safe_url)
    host = (parsed.hostname or "").rstrip(".").lower()
    netloc = host
    if parsed.port is not None:
        netloc = f"{host}:{parsed.port}"
    return urlunparse((parsed.scheme, netloc, parsed.path or "/", "", parsed.query, ""))


def _cached_chromium_executable(default_path: object) -> Path | None:
    candidates: list[Path] = []
    raw_default = str(default_path or "")
    if raw_default:
        candidates.append(Path(raw_default))
    browsers_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if browsers_path:
        root = Path(browsers_path)
        candidates.extend(
            sorted(
                root.glob(
                    "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"
                )
            )
        )
        candidates.extend(sorted(root.glob("chromium-*/chrome-linux64/chrome")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


# ── Optional dependency detection ────────────────────────────────────────────


def _check_package_available(package_name: str) -> bool:
    try:
        spec = importlib.util.find_spec(package_name)
        return spec is not None
    except (ModuleNotFoundError, ValueError):
        return package_name in sys.modules


_PLAYWRIGHT_AVAILABLE = _check_package_available("playwright")
_DOCKER_AVAILABLE = _check_package_available("docker")


# ── Data types ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PageSnapshot:
    """A captured snapshot of monitored page content.

    Args:
        url: The monitored URL.
        selector: CSS selector used to identify the monitored element.
        content_hash: SHA-256 hash of the captured content.
        content_length: Length of the captured content in characters.
        captured_at: UTC timestamp when the snapshot was taken.
    """

    url: str
    selector: str
    content_hash: str
    content_length: int
    captured_at: datetime

    @classmethod
    def from_content(
        cls,
        url: str,
        selector: str,
        content: str,
        captured_at: datetime | None = None,
    ) -> PageSnapshot:
        return cls(
            url=url,
            selector=selector,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            content_length=len(content),
            captured_at=captured_at or datetime.now(UTC),
        )


@dataclass(frozen=True)
class PageChange:
    """Detected change between two page snapshots.

    Args:
        url: The monitored URL.
        selector: CSS selector used for the monitored element.
        previous_hash: SHA-256 hash of the previous snapshot.
        previous_length: Content length of the previous snapshot.
        new_hash: SHA-256 hash of the current snapshot.
        new_length: Content length of the current snapshot.
        detected_at: UTC timestamp when the change was detected.
    """

    url: str
    selector: str
    previous_hash: str
    previous_length: int
    new_hash: str
    new_length: int
    detected_at: datetime

    @property
    def size_delta(self) -> int:
        return self.new_length - self.previous_length


@dataclass(frozen=True)
class MonitorResult:
    """Result of a single page check operation.

    Args:
        url: The monitored URL.
        selector: CSS selector used for the monitored element.
        snapshot: The current page snapshot, if the check succeeded.
        change: Detected change information, or None if no change.
        error: Error message, if the check failed.
    """

    url: str
    selector: str
    snapshot: PageSnapshot | None = None
    change: PageChange | None = None
    error: str = ""

    @property
    def success(self) -> bool:
        return self.error == ""

    @property
    def changed(self) -> bool:
        return self.change is not None


class ChangedetectionHTTPClient(Protocol):
    async def get(self, url: str, **kwargs: Any) -> httpx.Response: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class ChangedetectionWatch:
    watch_id: str
    url: str
    title: str = ""
    last_changed: str = ""
    last_checked: str = ""
    content_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChangedetectionPollResult:
    status: str
    watches: tuple[ChangedetectionWatch, ...] = ()
    accepted: int = 0
    duplicate: int = 0
    failed: int = 0
    cursor: str | None = None
    error: str = ""

    @property
    def success(self) -> bool:
        return self.error == ""


# ── InstitutionalMonitor ─────────────────────────────────────────────────────

WebhookCallback = Callable[[PageChange], Any]


class InstitutionalMonitor:
    """Docker+Playwright-based institutional page change monitor.

    Checks institutional web pages at configurable intervals, detects DOM
    changes via content hashing, and sends webhook notifications to registered
    callbacks when changes are detected.

    All external dependencies (playwright, docker) are optional and detected
    lazily. When packages are missing, ``check_page()`` returns a
    ``MonitorResult`` with an appropriate error message.

    Args:
        config: Optional RAGConfig instance for feature flags and intervals.
            Defaults to ``get_settings()``.
        page_fetcher: Optional async callable that returns HTML content for a
            given URL. When supplied, uses this instead of launching Playwright.
            Useful for testing without real browser infrastructure.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        page_fetcher: Callable[[str], str] | None = None,
        http_client: ChangedetectionHTTPClient | None = None,
        state_repository: FeedStateRepository | None = None,
        pool: Any | None = None,
        tenant_id: str | None = None,
        allowed_netlocs: tuple[str, ...] = (),
    ) -> None:
        if config is not None:
            self._config = config
            self._enabled = config.rag_institutional_monitor_enabled
            self._check_interval = config.rag_institutional_monitor_check_interval_seconds
            self._webhook_url = config.rag_institutional_monitor_webhook_url
        else:
            self._config = get_settings()
            self._enabled = getattr(self._config, "rag_institutional_monitor_enabled", False)
            self._check_interval = getattr(
                self._config,
                "rag_institutional_monitor_check_interval_seconds",
                3600,
            )
            self._webhook_url = getattr(
                self._config,
                "rag_institutional_monitor_webhook_url",
                "",
            )

        self._page_fetcher = page_fetcher
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._state = state_repository or (
            AuditFeedStateRepository(pool) if pool is not None else None
        )
        self._tenant_id = tenant_id or getattr(self._config, "default_tenant_id", "default")
        self._allowed_netlocs = tuple(allowed_netlocs)
        self._snapshots: dict[str, PageSnapshot] = {}
        self._webhooks: list[WebhookCallback] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def check_interval_seconds(self) -> int:
        return self._check_interval

    @property
    def webhook_url(self) -> str:
        return self._webhook_url

    @property
    def snapshot_count(self) -> int:
        return len(self._snapshots)

    def register_webhook(self, callback: WebhookCallback) -> None:
        """Register a webhook callback for change notifications.

        Args:
            callback: Callable that receives a ``PageChange`` when a monitored
                page changes. The return value is ignored.
        """
        self._webhooks.append(callback)

    def clear_webhooks(self) -> None:
        """Remove all registered webhook callbacks."""
        self._webhooks.clear()

    async def check_page(self, url: str, selector: str) -> MonitorResult:
        """Check a monitored page for changes.

        Validates the URL against SSRF policy, fetches the page content,
        extracts the element matching ``selector``, computes a content hash,
        and compares against the previous snapshot.

        Args:
            url: The page URL to monitor. Must pass SSRF validation.
            selector: CSS selector for the element to monitor.

        Returns:
            MonitorResult with snapshot, optional change, or error.
        """
        if not self._enabled:
            return MonitorResult(
                url=url,
                selector=selector,
                error="Institutional monitor is disabled (rag_institutional_monitor_enabled=False)",
            )

        try:
            safe_url = _validate_monitor_url(url, allowed_netlocs=self._allowed_netlocs)
        except ValueError as exc:
            return MonitorResult(url=url, selector=selector, error=str(exc))

        snapshot_key = f"{safe_url}::{selector}"

        try:
            content = await self._fetch_page_content(safe_url, selector)
        except Exception as exc:
            logger.warning(
                "Institutional monitor fetch failed for %s: %s",
                safe_url,
                exc.__class__.__name__,
            )
            return MonitorResult(
                url=safe_url,
                selector=selector,
                error=f"Failed to fetch page: {exc}",
            )

        if content is None:
            return MonitorResult(
                url=safe_url,
                selector=selector,
                error="Failed to fetch page content (playwright or docker unavailable)",
            )

        current_snapshot = PageSnapshot.from_content(safe_url, selector, content)
        previous_snapshot = self._snapshots.get(snapshot_key)

        change: PageChange | None = None

        if previous_snapshot is not None:
            if current_snapshot.content_hash != previous_snapshot.content_hash:
                change = PageChange(
                    url=safe_url,
                    selector=selector,
                    previous_hash=previous_snapshot.content_hash,
                    previous_length=previous_snapshot.content_length,
                    new_hash=current_snapshot.content_hash,
                    new_length=current_snapshot.content_length,
                    detected_at=current_snapshot.captured_at,
                )
                logger.info(
                    "Institutional monitor detected change for %s (selector=%s)",
                    safe_url,
                    selector,
                )

        self._snapshots[snapshot_key] = current_snapshot

        if change is not None:
            await self._notify_webhooks(change)

        return MonitorResult(
            url=safe_url,
            selector=selector,
            snapshot=current_snapshot,
            change=change,
        )

    def get_snapshot(self, url: str, selector: str) -> PageSnapshot | None:
        """Retrieve the last known snapshot for a monitored page.

        Args:
            url: The monitored URL.
            selector: CSS selector for the monitored element.

        Returns:
            The last PageSnapshot, or None if no snapshot exists.
        """
        try:
            safe_url = _validate_monitor_url(url, allowed_netlocs=self._allowed_netlocs)
        except ValueError:
            return None
        return self._snapshots.get(f"{safe_url}::{selector}")

    def clear_snapshots(self) -> None:
        """Remove all stored snapshots."""
        self._snapshots.clear()

    async def poll_changedetection(
        self,
        *,
        base_url: str,
        api_key: str = "",
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> ChangedetectionPollResult:
        """Poll changedetection.io watches with validated HTTP and durable state.

        ``rag_audit_events`` stores the last cursor and seen watch revisions via
        ``FeedStateRepository`` so a new monitor instance does not re-emit the
        same changedetection.io event after retry or restart.
        """

        if not self._enabled:
            return ChangedetectionPollResult(
                status="disabled",
                error="Institutional monitor is disabled (rag_institutional_monitor_enabled=False)",
            )
        try:
            safe_base_url = _validate_monitor_url(base_url, allowed_netlocs=self._allowed_netlocs)
        except ValueError as exc:
            return ChangedetectionPollResult(status="error", error=str(exc))

        active_tenant = str(tenant_id or self._tenant_id)
        source_key = _state_key(safe_base_url)
        state = self._state
        cursor = (
            await state.get_cursor(
                tenant_id=active_tenant, source="changedetection", source_key=source_key
            )
            if state is not None
            else None
        )
        params: dict[str, Any] = {"limit": max(1, min(int(limit), 500))}
        if cursor:
            params["since"] = cursor
        headers = {"Accept": "application/json"}
        if api_key:
            headers["x-api-key"] = api_key

        client = self._http_client
        try:
            request_url = urljoin(f"{safe_base_url.rstrip('/')}/", "api/v1/watch")
            if self._owns_http_client:
                fetched = await _safe_fetch_url(
                    _url_with_query(request_url, params),
                    allowed_netlocs=self._allowed_netlocs,
                    timeout_ms=10000,
                    max_bytes=DEFAULT_MAX_RESPONSE_BYTES,
                    headers=headers,
                )
                if fetched.status >= 400:
                    raise httpx.HTTPStatusError(
                        f"HTTP status {fetched.status}",
                        request=httpx.Request("GET", request_url),
                        response=httpx.Response(fetched.status),
                    )
                watches = _parse_changedetection_watches(json.loads(fetched.body.decode("utf-8")))
            else:
                if client is None:
                    raise RuntimeError("changedetection HTTP client unavailable")
                response = await client.get(
                    request_url,
                    params=params,
                    headers=headers,
                )
                response.raise_for_status()
                watches = _parse_changedetection_watches(response.json())
        except Exception as exc:
            if state is not None:
                await state.record_failure(
                    tenant_id=active_tenant,
                    source="changedetection",
                    source_key=source_key,
                    error=str(exc),
                    metadata={"base_url": safe_base_url},
                )
            return ChangedetectionPollResult(status="error", error=str(exc))

        accepted: list[ChangedetectionWatch] = []
        duplicate = 0
        failed = 0
        latest_cursor = cursor
        for watch in watches:
            try:
                safe_watch_url = _validate_monitor_url(
                    watch.url, allowed_netlocs=self._allowed_netlocs
                )
                item_key = _changedetection_item_key(watch)
                if state is not None and await state.has_seen_item(
                    tenant_id=active_tenant,
                    source="changedetection",
                    source_key=source_key,
                    item_key=item_key,
                ):
                    duplicate += 1
                    continue
                accepted_watch = ChangedetectionWatch(
                    watch_id=watch.watch_id,
                    url=safe_watch_url,
                    title=watch.title,
                    last_changed=watch.last_changed,
                    last_checked=watch.last_checked,
                    content_hash=watch.content_hash,
                    metadata=watch.metadata,
                )
                accepted.append(accepted_watch)
                if state is not None:
                    await state.record_seen_item(
                        tenant_id=active_tenant,
                        source="changedetection",
                        source_key=source_key,
                        item_key=item_key,
                        metadata=_changedetection_seen_metadata(safe_base_url, accepted_watch),
                    )
                latest_cursor = _max_cursor(latest_cursor, watch.last_changed or watch.last_checked)
            except Exception as exc:
                failed += 1
                if state is not None:
                    await state.record_failure(
                        tenant_id=active_tenant,
                        source="changedetection",
                        source_key=source_key,
                        error=str(exc),
                        metadata={"base_url": safe_base_url, "watch_id": watch.watch_id},
                    )

        if state is not None and latest_cursor and failed == 0:
            await state.set_cursor(
                tenant_id=active_tenant,
                source="changedetection",
                source_key=source_key,
                cursor=latest_cursor,
                metadata={"base_url": safe_base_url},
            )

        return ChangedetectionPollResult(
            status="success",
            watches=tuple(accepted),
            accepted=len(accepted),
            duplicate=duplicate,
            failed=failed,
            cursor=latest_cursor,
        )

    async def close(self) -> None:
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()

    async def _fetch_page_content(self, url: str, selector: str) -> str | None:
        """Fetch page content for a monitored URL.

        If a ``page_fetcher`` callable was injected, uses that. Otherwise
        attempts to launch Playwright in Docker.

        Args:
            url: The validated URL to fetch.
            selector: CSS selector (passed to injected fetcher for context).

        Returns:
            Extracted text content of the matched element, or None on failure.
        """
        if self._page_fetcher is not None:
            result = self._page_fetcher(url)
            if result is not None and hasattr(result, "__await__"):
                result = await result
            return result

        if not _PLAYWRIGHT_AVAILABLE:
            logger.warning(
                "Institutional monitor skipped: playwright is not installed",
            )
            return None

        try:
            from playwright.async_api import async_playwright  # type: ignore[import-untyped]
        except ImportError:
            logger.warning("Institutional monitor skipped: playwright import failed")
            return None

        try:
            async with async_playwright() as p:
                try:
                    browser = await p.chromium.launch()
                except Exception:
                    executable_path = _cached_chromium_executable(
                        getattr(p.chromium, "executable_path", "")
                    )
                    if executable_path is None:
                        raise
                    browser = await p.chromium.launch(executable_path=str(executable_path))
                try:
                    new_context = getattr(browser, "new_context", None)
                    context: Any | None = None
                    if callable(new_context):
                        context = await new_context(service_workers="block")
                        page = await context.new_page()
                    else:
                        page = await browser.new_page()
                    blocked_error: ValueError | None = None

                    async def block_unsafe_request(route: Any) -> None:
                        nonlocal blocked_error
                        request = route.request
                        request_url = str(request.url)
                        request_kind = str(getattr(request, "resource_type", "") or "")
                        if not request_kind and request_url == url:
                            request_kind = "document"
                        if request_url.startswith(("ws://", "wss://")) or request_kind in {
                            "websocket",
                            "eventsource",
                        }:
                            blocked_error = ValueError(
                                "Institutional monitor blocked streaming browser request"
                            )
                            await route.abort()
                            return
                        if request_kind and request_kind != "document":
                            await route.abort()
                            return
                        route_fulfill = getattr(route, "fulfill", None)
                        if not callable(route_fulfill):
                            blocked_error = ValueError(
                                "Institutional monitor requires route.fulfill for bounded safe HTTP delivery"
                            )
                            await route.abort()
                            return
                        try:
                            fetched = await _safe_fetch_url(
                                request_url,
                                allowed_netlocs=self._allowed_netlocs,
                                timeout_ms=30000,
                                max_bytes=DEFAULT_MAX_RESPONSE_BYTES,
                            )
                        except ValueError as exc:
                            blocked_error = exc
                            await route.abort()
                            return
                        await route_fulfill(
                            status=fetched.status,
                            headers=_browser_response_headers(fetched.headers),
                            body=fetched.body,
                        )

                    await page.route("**/*", block_unsafe_request)
                    try:
                        await page.goto(url, timeout=30000)
                    except Exception:
                        if blocked_error is not None:
                            raise blocked_error from None
                        raise
                    if blocked_error is not None:
                        raise blocked_error
                    element = await page.query_selector(selector)
                    if element is None:
                        logger.warning(
                            "Institutional monitor: selector %r not found on %s",
                            selector,
                            url,
                        )
                        text = await page.content()
                    else:
                        text = await element.inner_text()
                    return str(text)
                finally:
                    context_to_close = locals().get("context")
                    if context_to_close is not None:
                        await context_to_close.close()
                    await browser.close()
        except ValueError:
            raise
        except Exception as exc:
            logger.warning(
                "Institutional monitor playwright error for %s: %s",
                url,
                exc.__class__.__name__,
            )
            return None

    async def _notify_webhooks(self, change: PageChange) -> None:
        """Notify all registered webhook callbacks about a detected change.

        Args:
            change: The detected page change.
        """
        for callback in self._webhooks:
            try:
                result = callback(change)
                # Support both sync and async callbacks
                if result is not None and hasattr(result, "__await__"):
                    await result
            except Exception as exc:
                logger.warning(
                    "Institutional monitor webhook callback failed: %s",
                    exc.__class__.__name__,
                )


def _url_with_query(url: str, params: Mapping[str, Any]) -> str:
    if not params:
        return url
    parsed = urlparse(url)
    query = urlencode({key: str(value) for key, value in params.items()})
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", query, ""))


def _browser_response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    blocked = {"connection", "content-encoding", "content-length", "transfer-encoding"}
    return {
        str(key): str(value) for key, value in headers.items() if str(key).lower() not in blocked
    }


def _changedetection_seen_metadata(base_url: str, watch: ChangedetectionWatch) -> dict[str, Any]:
    return {
        "base_url": base_url,
        "watch": {
            "watch_id": watch.watch_id,
            "url": watch.url,
            "title": watch.title,
            "last_changed": watch.last_changed,
            "last_checked": watch.last_checked,
            "content_hash": watch.content_hash,
            "metadata": dict(watch.metadata),
        },
    }


def _state_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _changedetection_item_key(watch: ChangedetectionWatch) -> str:
    revision = watch.content_hash or watch.last_changed or watch.last_checked
    return _state_key(f"{watch.watch_id}:{revision}")


def _max_cursor(current: str | None, candidate: str | None) -> str | None:
    if not candidate:
        return current
    if not current or candidate > current:
        return candidate
    return current


def _parse_changedetection_watches(payload: object) -> tuple[ChangedetectionWatch, ...]:
    raw_watches: object
    if isinstance(payload, Mapping):
        raw_watches = payload.get("watch") or payload.get("watches") or payload.get("data") or []
    else:
        raw_watches = payload
    if isinstance(raw_watches, Mapping):
        iterator: Sequence[object] = [
            {"uuid": key, **dict(value)} if isinstance(value, Mapping) else {"uuid": key}
            for key, value in raw_watches.items()
        ]
    elif isinstance(raw_watches, Sequence) and not isinstance(raw_watches, (str, bytes, bytearray)):
        iterator = raw_watches
    else:
        iterator = []

    watches: list[ChangedetectionWatch] = []
    for item in iterator:
        if not isinstance(item, Mapping):
            continue
        watch_id = str(item.get("uuid") or item.get("id") or item.get("watch_id") or "").strip()
        watch_url = str(item.get("url") or item.get("last_viewed_url") or "").strip()
        if not watch_id or not watch_url:
            continue
        content_hash = str(
            item.get("last_change_hash")
            or item.get("content_hash")
            or item.get("previous_md5")
            or ""
        )
        watches.append(
            ChangedetectionWatch(
                watch_id=watch_id,
                url=watch_url,
                title=str(item.get("title") or item.get("tag") or ""),
                last_changed=str(
                    item.get("last_changed") or item.get("last_change_detected") or ""
                ),
                last_checked=str(
                    item.get("last_checked") or item.get("last_checked_timestamp") or ""
                ),
                content_hash=content_hash,
                metadata=dict(item),
            )
        )
    return tuple(watches)


# ── Public factory ───────────────────────────────────────────────────────────


def build_institutional_monitor(
    *,
    config: RAGConfig | None = None,
    page_fetcher: Callable[[str], str] | None = None,
    http_client: ChangedetectionHTTPClient | None = None,
    state_repository: FeedStateRepository | None = None,
    pool: Any | None = None,
    tenant_id: str | None = None,
    allowed_netlocs: tuple[str, ...] = (),
) -> InstitutionalMonitor:
    """Create an InstitutionalMonitor from configuration.

    Args:
        config: Optional RAGConfig instance. Defaults to ``get_settings()``.
        page_fetcher: Optional injected page content fetcher for testing.

    Returns:
        Configured InstitutionalMonitor instance.
    """
    return InstitutionalMonitor(
        config=config,
        page_fetcher=page_fetcher,
        http_client=http_client,
        state_repository=state_repository,
        pool=pool,
        tenant_id=tenant_id,
        allowed_netlocs=allowed_netlocs,
    )


__all__ = [
    "InstitutionalMonitor",
    "ChangedetectionPollResult",
    "ChangedetectionWatch",
    "MonitorResult",
    "PageChange",
    "PageSnapshot",
    "WebhookCallback",
    "build_institutional_monitor",
    "_check_package_available",
    "_parse_changedetection_watches",
    "_validate_monitor_url",
]
