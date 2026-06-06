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
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse, urlunparse

from triple_hybrid_rag.config import RAGConfig, get_settings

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


def _validate_monitor_url(url: str) -> str:
    """Validate and normalize a URL for safe institutional monitoring.

    Args:
        url: The URL to validate.

    Returns:
        Normalized URL string.

    Raises:
        ValueError: If the URL fails SSRF safety checks.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Monitor URL requires http or https, got: {parsed.scheme!r}")

    host = parsed.hostname
    if not host:
        raise ValueError("Monitor URL must include a hostname")

    host = host.rstrip(".").lower()

    if host in _UNSAFE_HOSTNAMES or host.endswith(".localhost"):
        raise ValueError(f"Monitor URL host is blocked by SSRF policy: {host!r}")

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if _is_unsafe_ip(address):
            raise ValueError(f"Monitor URL host resolves to a blocked address range: {host!r}")

    # Use the normalized hostname in netloc so trailing dots are stripped
    netloc = host
    if parsed.port is not None:
        netloc = f"{host}:{parsed.port}"

    return urlunparse((parsed.scheme, netloc, parsed.path or "/", "", parsed.query, ""))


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
            safe_url = _validate_monitor_url(url)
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
            safe_url = _validate_monitor_url(url)
        except ValueError:
            return None
        return self._snapshots.get(f"{safe_url}::{selector}")

    def clear_snapshots(self) -> None:
        """Remove all stored snapshots."""
        self._snapshots.clear()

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
                browser = await p.chromium.launch()
                try:
                    page = await browser.new_page()
                    await page.goto(url, timeout=30000)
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
                    return text
                finally:
                    await browser.close()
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


# ── Public factory ───────────────────────────────────────────────────────────


def build_institutional_monitor(
    *,
    config: RAGConfig | None = None,
    page_fetcher: Callable[[str], str] | None = None,
) -> InstitutionalMonitor:
    """Create an InstitutionalMonitor from configuration.

    Args:
        config: Optional RAGConfig instance. Defaults to ``get_settings()``.
        page_fetcher: Optional injected page content fetcher for testing.

    Returns:
        Configured InstitutionalMonitor instance.
    """
    return InstitutionalMonitor(config=config, page_fetcher=page_fetcher)


__all__ = [
    "InstitutionalMonitor",
    "MonitorResult",
    "PageChange",
    "PageSnapshot",
    "WebhookCallback",
    "build_institutional_monitor",
    "_check_package_available",
    "_validate_monitor_url",
]
