# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false
"""Async Playwright-based web page fetcher with readability extraction.

This module consumes optional playwright, readability-lxml, and trafilatura
packages for fetching JS-rendered pages and extracting clean content. All
external dependencies are imported lazily so the module remains import-safe
when the optional packages are not installed.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse, urlunparse

if TYPE_CHECKING:
    from triple_hybrid_rag.config import RAGConfig

logger = logging.getLogger(__name__)

# ── SSRF-safe URL validation ─────────────────────────────────────────────────

UNSAFE_HOSTNAMES: frozenset[str] = frozenset(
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


def _validate_fetch_url(url: str) -> str:
    """Validate and normalize a URL for safe fetching.

    Args:
        url: The URL to validate.

    Returns:
        Normalized URL string.

    Raises:
        ValueError: If the URL fails SSRF safety checks.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Web fetch requires http or https, got: {parsed.scheme!r}")

    host = parsed.hostname
    if not host:
        raise ValueError("Web fetch URL must include a hostname")

    host = host.rstrip(".").lower()

    if host in UNSAFE_HOSTNAMES or host.endswith(".localhost"):
        raise ValueError(f"Web fetch host is blocked by SSRF policy: {host!r}")

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if _is_unsafe_ip(address):
            raise ValueError(f"Web fetch host resolves to a blocked address range: {host!r}")

    return urlunparse(
        (parsed.scheme, parsed.netloc, parsed.path or "/", "", parsed.query, "")
    )


# ── Optional dependency detection ────────────────────────────────────────────


def _check_package_available(package_name: str) -> bool:
    try:
        spec = importlib.util.find_spec(package_name)
        return spec is not None
    except (ModuleNotFoundError, ValueError):
        return package_name in sys.modules


_PLAYWRIGHT_AVAILABLE = _check_package_available("playwright")
_READABILITY_AVAILABLE = _check_package_available("readability_lxml")
_TRAFILATURA_AVAILABLE = _check_package_available("trafilatura")


# ── Result dataclass ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class WebPageResult:
    """Result of fetching and extracting content from a web page.

    Args:
        url: The fetched URL.
        title: Page title extracted by readability or fallback.
        text_content: Extracted clean text content.
        html_content: Original HTML (redacted of scripts/style if applicable).
        extraction_method: Which method produced the content
            (``readability`` or ``trafilatura``).
        fetch_error: Error message if fetching failed.
    """

    url: str
    title: str = ""
    text_content: str = ""
    html_content: str = ""
    extraction_method: str = "none"
    fetch_error: str = ""

    @property
    def success(self) -> bool:
        return self.fetch_error == ""

    @property
    def content_length(self) -> int:
        return len(self.text_content)


# ── WebPageFetcher ───────────────────────────────────────────────────────────


class WebPageFetcher:
    """Async Playwright-based web page fetcher with content extraction.

    Fetches JS-rendered pages via Playwright, extracts clean content
    using readability-lxml with trafilatura fallback, and validates
    URLs against SSRF policies before any network access.

    All external dependencies (playwright, readability-lxml, trafilatura)
    are optional and detected lazily. When packages are missing, ``fetch()``
    returns a ``WebPageResult`` with an appropriate error message.

    Args:
        config: Optional RAGConfig instance for feature flags and timeout.
            Defaults to ``get_settings()``.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        enabled: bool | None = None,
        timeout_ms: int | None = None,
    ) -> None:
        if config is not None:
            self.enabled = config.rag_web_fetch_enabled
            self._timeout_ms = config.rag_web_fetch_timeout_ms
        else:
            self.enabled = enabled if enabled is not None else False
            self._timeout_ms = timeout_ms if timeout_ms is not None else 30000

    async def fetch(self, url: str) -> WebPageResult:
        """Fetch and extract content from a web page.

        Args:
            url: The URL to fetch. Must pass SSRF validation.

        Returns:
            WebPageResult with extracted content or error information.
        """
        if not self.enabled:
            return WebPageResult(
                url=url,
                fetch_error="Web fetch is disabled (rag_web_fetch_enabled=False)",
            )

        try:
            safe_url = _validate_fetch_url(url)
        except ValueError as exc:
            return WebPageResult(url=url, fetch_error=str(exc))

        html = await self._fetch_html(safe_url)
        if html is None:
            return WebPageResult(
                url=safe_url,
                fetch_error="Failed to fetch page HTML",
            )

        return await self._extract_content(safe_url, html)

    async def _fetch_html(self, url: str) -> str | None:
        """Fetch raw HTML from a URL via Playwright.

        Returns None if playwright is unavailable or fetching fails.
        """
        if not _PLAYWRIGHT_AVAILABLE:
            logger.warning("Web fetch skipped: playwright is not installed")
            return None

        try:
            from playwright.async_api import async_playwright
        except ImportError:
            logger.warning("Web fetch skipped: playwright import failed")
            return None

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch()
                try:
                    page = await browser.new_page()
                    await page.goto(url, timeout=self._timeout_ms)
                    html = await page.content()
                    return html
                finally:
                    await browser.close()
        except Exception as exc:
            logger.warning("Web fetch playwright error for %s: %s", url, exc.__class__.__name__)
            return None

    async def _extract_content(self, url: str, html: str) -> WebPageResult:
        """Extract clean content from HTML using readability-lxml with trafilatura fallback.

        Args:
            url: The original URL (for context).
            html: Raw HTML content.

        Returns:
            WebPageResult with extracted title and text.
        """
        if _READABILITY_AVAILABLE:
            try:
                return self._extract_with_readability(url, html)
            except Exception as exc:
                logger.warning(
                    "Web fetch readability extraction failed for %s: %s",
                    url,
                    exc.__class__.__name__,
                )

        if _TRAFILATURA_AVAILABLE:
            try:
                return self._extract_with_trafilatura(url, html)
            except Exception as exc:
                logger.warning(
                    "Web fetch trafilatura extraction failed for %s: %s",
                    url,
                    exc.__class__.__name__,
                )

        return WebPageResult(
            url=url,
            html_content=_redact_html(html),
            extraction_method="none",
            fetch_error="No content extraction library available (install readability-lxml or trafilatura)",
        )

    def _extract_with_readability(self, url: str, html: str) -> WebPageResult:
        from readability_lxml import Document as ReadabilityDoc  # type: ignore[import-untyped]

        doc = ReadabilityDoc(html)
        title = doc.title() or ""
        content_html = doc.summary() or ""

        text = ""
        if _TRAFILATURA_AVAILABLE and content_html:
            try:
                from trafilatura import extract as trafilatura_extract

                text = trafilatura_extract(
                    content_html,
                    include_comments=False,
                    include_tables=True,
                    include_images=False,
                    output_format="txt",
                )
            except Exception:
                pass

        if not text and content_html:
            text = _simple_html_strip(content_html)

        title = title.strip()
        text = (text or "").strip()

        return WebPageResult(
            url=url,
            title=title,
            text_content=text,
            html_content=_redact_html(content_html),
            extraction_method="readability",
        )

    def _extract_with_trafilatura(self, url: str, html: str) -> WebPageResult:
        from trafilatura import extract as trafilatura_extract  # type: ignore[import-untyped]
        from trafilatura.metadata import extract_metadata as trafilatura_metadata  # type: ignore[import-untyped]

        text = trafilatura_extract(
            html,
            include_comments=False,
            include_tables=True,
            include_images=False,
            output_format="txt",
        )
        if not isinstance(text, str):
            text = ""

        title = ""
        try:
            metadata = trafilatura_metadata(html)
            if metadata and isinstance(metadata, dict):
                title = str(metadata.get("title", ""))
        except Exception:
            pass

        title = title.strip()
        text = (text or "").strip()

        return WebPageResult(
            url=url,
            title=title,
            text_content=text,
            html_content=_redact_html(html),
            extraction_method="trafilatura",
        )


# ── HTML redaction helper ────────────────────────────────────────────────────


def _simple_html_strip(html: str) -> str:
    """Minimal HTML tag stripping for fallback text extraction."""
    result: list[str] = []
    in_tag = False
    for ch in html:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            result.append(ch)
    return " ".join("".join(result).split())


def _redact_html(html: str, max_length: int = 100_000) -> str:
    """Redact HTML content to a safe length for storage."""
    return html[:max_length] if len(html) > max_length else html
