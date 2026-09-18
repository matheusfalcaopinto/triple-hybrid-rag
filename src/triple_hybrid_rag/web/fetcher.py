# pyright: reportMissingTypeStubs=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false
"""Async Playwright-based web page fetcher with readability extraction.

This module consumes optional playwright, readability-lxml, and trafilatura
packages for fetching JS-rendered pages and extracting clean content. All
external dependencies are imported lazily so the module remains import-safe
when the optional packages are not installed.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from triple_hybrid_rag.config import RAGConfig

from triple_hybrid_rag.web.safe_http import (
    DEFAULT_MAX_RESPONSE_BYTES,
    SafeHttpResponse,
)
from triple_hybrid_rag.web.safe_http import (
    fetch_url as _safe_fetch_url,
)
from triple_hybrid_rag.web.safe_http import (
    normalize_fetch_url as _normalize_fetch_url,
)
from triple_hybrid_rag.web.safe_http import (
    validate_fetch_dns as _validate_safe_fetch_dns,
)

logger = logging.getLogger(__name__)

# ── SSRF-safe URL validation ─────────────────────────────────────────────────


def _validate_fetch_url(url: str, *, allowed_netlocs: tuple[str, ...] = ()) -> str:
    """Validate and normalize a URL for safe fetching."""

    return _normalize_fetch_url(url, allowed_netlocs=allowed_netlocs)


async def _validate_fetch_dns(url: str, *, allowed_netlocs: tuple[str, ...] = ()) -> None:
    """Resolve and validate the target host before a browser route observes it."""

    await _validate_safe_fetch_dns(url, allowed_netlocs=allowed_netlocs)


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
_READABILITY_AVAILABLE = _check_package_available("readability")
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
        allowed_netlocs: tuple[str, ...] = (),
    ) -> None:
        if config is not None:
            self.enabled = config.rag_web_fetch_enabled
            self._timeout_ms = config.rag_web_fetch_timeout_ms
        else:
            self.enabled = enabled if enabled is not None else False
            self._timeout_ms = timeout_ms if timeout_ms is not None else 30000
        self._allowed_netlocs = tuple(allowed_netlocs)
        self._max_response_bytes = DEFAULT_MAX_RESPONSE_BYTES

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
            safe_url = _validate_fetch_url(url, allowed_netlocs=self._allowed_netlocs)
        except ValueError as exc:
            return WebPageResult(url=url, fetch_error=str(exc))

        try:
            fetched = await self._fetch_html(safe_url)
        except ValueError as exc:
            return WebPageResult(url=safe_url, fetch_error=str(exc))
        if fetched is None:
            return WebPageResult(
                url=safe_url,
                fetch_error="Failed to fetch page HTML",
            )

        final_url, html = fetched
        return await self._extract_content(final_url, html)

    async def _fetch_html(self, url: str) -> tuple[str, str] | None:
        """Fetch raw HTML from a URL via Playwright with a pinned safe HTTP route.

        The browser never performs unrestricted network access: document
        requests are fetched by ``web.safe_http`` with DNS validation, IP pinning,
        manual redirect validation, and a decoded byte budget; non-document
        resources are aborted.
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
                try:
                    browser = await p.chromium.launch()
                except Exception:
                    executable_path = _cached_chromium_executable(
                        getattr(p.chromium, "executable_path", "")
                    )
                    if executable_path is None:
                        raise
                    browser = await p.chromium.launch(executable_path=str(executable_path))
                context: Any | None = None
                try:
                    new_context = getattr(browser, "new_context", None)
                    if callable(new_context):
                        context = await new_context(service_workers="block")
                        page = await context.new_page()
                    else:
                        page = await browser.new_page()
                    blocked_error: ValueError | None = None
                    final_document_url: str | None = None

                    async def block_unsafe_request(route: Any) -> None:
                        nonlocal blocked_error, final_document_url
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
                                "Web fetch blocked streaming browser request"
                            )
                            await route.abort()
                            return
                        if request_kind and request_kind != "document":
                            await route.abort()
                            return
                        route_fulfill = getattr(route, "fulfill", None)
                        if not callable(route_fulfill):
                            blocked_error = ValueError(
                                "Web fetch requires route.fulfill for bounded safe HTTP delivery"
                            )
                            await route.abort()
                            return
                        try:
                            fetched_response = await self._fetch_document(request_url)
                        except ValueError as exc:
                            blocked_error = exc
                            await route.abort()
                            return
                        final_document_url = fetched_response.url
                        headers = _browser_response_headers(fetched_response.headers)
                        await route_fulfill(
                            status=fetched_response.status,
                            headers=headers,
                            body=fetched_response.body,
                        )

                    await page.route("**/*", block_unsafe_request)
                    try:
                        await page.goto(
                            url, timeout=self._timeout_ms, wait_until="domcontentloaded"
                        )
                    except TypeError:
                        await page.goto(url, timeout=self._timeout_ms)
                    except Exception:
                        if blocked_error is not None:
                            raise blocked_error from None
                        raise
                    if blocked_error is not None:
                        raise blocked_error
                    final_url = _validate_fetch_url(
                        final_document_url or str(getattr(page, "url", url)),
                        allowed_netlocs=self._allowed_netlocs,
                    )
                    await _validate_fetch_dns(final_url, allowed_netlocs=self._allowed_netlocs)
                    html = str(await page.content())
                    if len(html.encode("utf-8")) > self._max_response_bytes:
                        raise ValueError("Web fetch rendered HTML exceeds byte limit")
                    return final_url, html
                finally:
                    if context is not None:
                        await context.close()
                    await browser.close()
        except ValueError:
            raise
        except Exception as exc:
            logger.warning("Web fetch playwright error for %s: %s", url, exc.__class__.__name__)
            return None

    async def _fetch_document(self, url: str) -> SafeHttpResponse:
        return await _safe_fetch_url(
            url,
            allowed_netlocs=self._allowed_netlocs,
            timeout_ms=self._timeout_ms,
            max_bytes=self._max_response_bytes,
        )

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
        from readability import Document as ReadabilityDoc  # type: ignore[import-untyped]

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
        from trafilatura.metadata import (
            extract_metadata as trafilatura_metadata,  # type: ignore[import-untyped]
        )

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


def _browser_response_headers(headers: dict[str, str]) -> dict[str, str]:
    blocked = {
        "content-encoding",
        "content-length",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
    response_headers = {key: value for key, value in headers.items() if key.lower() not in blocked}
    response_headers.setdefault("content-type", "text/html; charset=utf-8")
    response_headers["x-triple-hybrid-rag-safe-fetch"] = "pinned"
    return response_headers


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
