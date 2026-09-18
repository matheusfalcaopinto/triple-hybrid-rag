# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false, reportUnusedParameter=false, reportPrivateUsage=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false, reportUnannotatedClassAttribute=false, reportUnknownLambdaType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Tests for Playwright-based web page fetcher with content extraction.

Uses fake HTML data and injected fake modules so no network calls,
Playwright browsers, or installed optional dependencies are required.
"""

from __future__ import annotations

import gzip
import importlib.util
import sys
import threading
import types
from dataclasses import FrozenInstanceError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest


class _TargetRequestHandler(BaseHTTPRequestHandler):
    request_count = 0

    def do_GET(self) -> None:
        type(self).request_count += 1
        self.send_response(200)
        self.end_headers()

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def _start_target_server() -> tuple[ThreadingHTTPServer, str]:
    _TargetRequestHandler.request_count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TargetRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{str(host)}:{port}/admin"


class _RedirectEntryRequestHandler(BaseHTTPRequestHandler):
    request_count = 0
    target_url = ""

    def do_GET(self) -> None:
        type(self).request_count += 1
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", type(self).target_url)
            self.end_headers()
            return
        if self.path == "/ok":
            body = SIMPLE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/big":
            body = b"x" * 128
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/gzip-big":
            body = gzip.compress(b"x" * 128)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def _start_redirect_entry_server(target_url: str) -> tuple[ThreadingHTTPServer, str]:
    _RedirectEntryRequestHandler.request_count = 0
    _RedirectEntryRequestHandler.target_url = target_url
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectEntryRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{str(host)}:{port}"


# ── Fixture HTML data ─────────────────────────────────────────────────────────

SIMPLE_HTML = """<!DOCTYPE html>
<html>
<head><title>Test Page</title></head>
<body>
  <article>
    <h1>Hello World</h1>
    <p>This is the main content of the test page.</p>
    <p>It has multiple paragraphs with useful information.</p>
  </article>
  <nav><a href="/">Home</a></nav>
  <footer>Copyright 2026</footer>
</body>
</html>
"""

HTML_WITH_SCRIPTS = """<!DOCTYPE html>
<html>
<head><title>Dynamic Page</title></head>
<body>
  <div id="app">
    <h1>JS-Rendered Content</h1>
    <p>Content loaded after JavaScript execution.</p>
  </div>
  <script>console.log('dynamic');</script>
  <noscript>Please enable JavaScript.</noscript>
</body>
</html>
"""

MINIMAL_HTML = """<!DOCTYPE html>
<html><head><title>Minimal</title></head><body><p>Bare minimum.</p></body></html>
"""

EMPTY_HTML = """<!DOCTYPE html><html><head></head><body></body></html>"""

# ── Fake modules ──────────────────────────────────────────────────────────────


class _FakeAsyncPlaywright:
    """Fake playwright.async_api.async_playwright context manager."""

    async def __aenter__(self) -> _FakeAsyncPlaywright:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    @property
    def chromium(self) -> _FakeChromium:
        return _FakeChromium()


class _FakeChromium:
    async def launch(self) -> _FakeBrowser:
        return _FakeBrowser()


class _FakeBrowser:
    async def new_context(self, **kwargs: Any) -> _FakeBrowserContext:
        self.context_options = kwargs
        return _FakeBrowserContext()

    async def new_page(self) -> _FakePage:
        return _FakePage()

    async def close(self) -> None:
        pass


class _FakeBrowserContext:
    async def new_page(self) -> _FakePage:
        return _FakePage()

    async def close(self) -> None:
        pass


class _FakeRequest:
    def __init__(self, url: str, resource_type: str = "document") -> None:
        self.url = url
        self.resource_type = resource_type


class _FakeRoute:
    continued: list[str] = []
    aborted: list[str] = []
    fulfilled: list[tuple[str, int, bytes]] = []

    def __init__(self, url: str, resource_type: str = "document") -> None:
        self.request = _FakeRequest(url, resource_type=resource_type)

    async def continue_(self) -> None:
        self.continued.append(self.request.url)

    async def abort(self) -> None:
        self.aborted.append(self.request.url)

    async def fulfill(self, *, status: int, headers: dict[str, str], body: bytes) -> None:
        self.fulfilled.append((self.request.url, status, body))


class _FakePage:
    final_url: str | None = None

    async def route(self, pattern: str, handler: Any) -> None:
        self._route_handler = handler

    async def goto(self, url: str, timeout: int = 30000, wait_until: str | None = None) -> None:
        self.url = url
        handler = getattr(self, "_route_handler", None)
        if handler is not None:
            await handler(_FakeRoute(url))
            if self.final_url is not None:
                await handler(_FakeRoute(self.final_url))
                self.url = self.final_url

    async def content(self) -> str:
        return SIMPLE_HTML

    async def close(self) -> None:
        pass


def _install_fake_playwright() -> None:
    """Install a minimal fake playwright in sys.modules for testing."""
    fake_async_api = types.ModuleType("playwright.async_api")
    fake_async_api.async_playwright = _FakeAsyncPlaywright  # type: ignore[attr-defined]
    sys.modules["playwright.async_api"] = fake_async_api

    fake_playwright = types.ModuleType("playwright")
    fake_playwright.async_api = fake_async_api  # type: ignore[attr-defined]
    fake_playwright._thr_fake_playwright = True  # type: ignore[attr-defined]
    sys.modules["playwright"] = fake_playwright


def _uninstall_fake_playwright() -> None:
    for module_name in tuple(sys.modules):
        if module_name == "playwright" or module_name.startswith("playwright."):
            sys.modules.pop(module_name, None)


def _install_fake_readability() -> None:
    """Install a minimal fake readability module exported by readability-lxml."""
    fake = types.ModuleType("readability")

    class _FakeReadabilityDoc:
        def __init__(self, html: str) -> None:
            self._html = html

        def title(self) -> str:
            return "Extracted Title"

        def summary(self) -> str:
            return "<article><p>Clean extracted text.</p></article>"

    fake.Document = _FakeReadabilityDoc  # type: ignore[attr-defined]
    sys.modules["readability"] = fake


def _uninstall_fake_readability() -> None:
    sys.modules.pop("readability", None)


def _install_fake_trafilatura() -> None:
    """Install a minimal fake trafilatura in sys.modules for testing."""
    fake = types.ModuleType("trafilatura")
    fake_metadata = types.ModuleType("trafilatura.metadata")

    def _fake_extract(
        html: str,
        include_comments: bool = False,
        include_tables: bool = True,
        include_images: bool = False,
        output_format: str = "txt",
    ) -> str:
        return "Trafilatura extracted text content."

    def _fake_metadata(html: str) -> dict[str, str]:
        return {"title": "Trafilatura Title"}

    fake.extract = _fake_extract  # type: ignore[attr-defined]
    fake_metadata.extract_metadata = _fake_metadata  # type: ignore[attr-defined]
    fake.metadata = fake_metadata  # type: ignore[attr-defined]
    sys.modules["trafilatura.metadata"] = fake_metadata
    sys.modules["trafilatura"] = fake


def _uninstall_fake_trafilatura() -> None:
    sys.modules.pop("trafilatura.metadata", None)
    sys.modules.pop("trafilatura", None)


# ── Load module under test ───────────────────────────────────────────────────


def _load_module():
    """Load web fetcher module by path.

    Registers the module in sys.modules so that ``from __future__ import
    annotations`` string-based dataclass field resolution works across
    file-path loading. Fake deps must be installed in sys.modules before
    calling this function.
    """
    project_root = Path(__file__).resolve().parent.parent
    module_path = project_root / "src" / "triple_hybrid_rag" / "web" / "fetcher.py"
    spec = importlib.util.spec_from_file_location("web_fetcher_under_test", module_path)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["web_fetcher_under_test"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    if getattr(sys.modules.get("playwright"), "_thr_fake_playwright", False):

        async def _fake_safe_fetch_url(
            url: str,
            *,
            allowed_netlocs: tuple[str, ...] = (),
            timeout_ms: int = 30000,
            max_bytes: int = 2 * 1024 * 1024,
        ) -> Any:
            safe_url = mod._validate_fetch_url(url, allowed_netlocs=allowed_netlocs)
            body = SIMPLE_HTML.encode("utf-8")
            if len(body) > max_bytes:
                raise ValueError("Web fetch response exceeds byte limit")
            return mod.SafeHttpResponse(
                url=safe_url,
                status=200,
                headers={"content-type": "text/html; charset=utf-8"},
                body=body,
            )

        async def _fake_validate_fetch_dns(
            url: str, *, allowed_netlocs: tuple[str, ...] = ()
        ) -> None:
            mod._validate_fetch_url(url, allowed_netlocs=allowed_netlocs)

        mod._safe_fetch_url = _fake_safe_fetch_url
        mod._validate_safe_fetch_dns = _fake_validate_fetch_dns
    return mod


# ── Test fixtures ────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _manage_fake_deps() -> Any:
    """Ensure fake deps are installed and torn down between tests."""
    _install_fake_playwright()
    _install_fake_readability()
    _install_fake_trafilatura()
    yield
    _uninstall_fake_playwright()
    _uninstall_fake_readability()
    _uninstall_fake_trafilatura()


# ── SSRF validation tests ─────────────────────────────────────────────────────


class TestSSRFValidation:
    """Tests for URL validation against SSRF policies."""

    def test_accepts_https_url(self) -> None:
        mod = _load_module()
        result = mod._validate_fetch_url("https://example.com/page")
        assert result == "https://example.com/page"

    def test_accepts_http_url(self) -> None:
        mod = _load_module()
        result = mod._validate_fetch_url("http://example.com/page")
        assert result == "http://example.com/page"

    def test_rejects_non_http_scheme(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="http or https"):
            mod._validate_fetch_url("ftp://example.com/file")

    def test_rejects_localhost(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="SSRF policy"):
            mod._validate_fetch_url("http://localhost:8080/page")

    def test_rejects_localhost_subdomain(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="SSRF policy"):
            mod._validate_fetch_url("https://app.localhost/page")

    def test_rejects_metadata_endpoint(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="SSRF policy"):
            mod._validate_fetch_url("http://metadata.google.internal/")

    def test_rejects_aws_metadata(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="SSRF policy"):
            mod._validate_fetch_url("http://169.254.169.254/latest/meta-data/")

    def test_rejects_instance_data(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="SSRF policy"):
            mod._validate_fetch_url("http://instance-data/page")

    def test_rejects_private_ip_range(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="blocked address range"):
            mod._validate_fetch_url("http://10.0.0.1/admin")

    def test_rejects_loopback_ip(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="blocked address range"):
            mod._validate_fetch_url("http://127.0.0.1/config")

    def test_rejects_link_local_ip(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="blocked address range"):
            mod._validate_fetch_url("http://169.254.0.1/v1")

    def test_rejects_no_hostname(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="hostname"):
            mod._validate_fetch_url("https:///path")

    def test_normalizes_path(self) -> None:
        mod = _load_module()
        result = mod._validate_fetch_url("https://example.com")
        assert result == "https://example.com/"

    def test_strips_query_and_fragment(self) -> None:
        mod = _load_module()
        result = mod._validate_fetch_url("https://example.com/page?a=1#section")
        assert result == "https://example.com/page?a=1"

    def test_rejects_url_credentials(self) -> None:
        mod = _load_module()
        with pytest.raises(ValueError, match="credentials"):
            mod._validate_fetch_url("https://user:pass@example.com/page")

    async def test_pinned_resolver_uses_validated_ip_without_new_dns(self) -> None:
        from triple_hybrid_rag.web.safe_http import _PinnedResolver

        resolver = _PinnedResolver(host="example.com", addresses=[("93.184.216.34", 2)])

        records = await resolver.resolve("example.com", 443)

        assert records == [
            {
                "hostname": "example.com",
                "host": "93.184.216.34",
                "port": 443,
                "family": 2,
                "proto": 0,
                "flags": 4,
            }
        ]
        with pytest.raises(OSError, match="unexpected host"):
            await resolver.resolve("metadata.google.internal", 80)


class TestSafeHttpFetch:
    """Tests for pinned, bounded HTTP fetching before browser fulfillment."""

    async def test_safe_http_fetches_allowed_local_document(
        self, request: pytest.FixtureRequest
    ) -> None:
        if request.config.getoption("block_network"):
            pytest.skip("loopback socket validation is blocked by --block-network")
        _uninstall_fake_playwright()
        mod = _load_module()
        server, entry_base_url = _start_redirect_entry_server("")
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            response = await mod._safe_fetch_url(
                f"{entry_base_url}/ok", allowed_netlocs=(entry_netloc,), timeout_ms=5000
            )
        finally:
            server.shutdown()
            server.server_close()

        assert response.status == 200
        assert response.url == f"{entry_base_url}/ok"
        assert b"Hello World" in response.body

    async def test_safe_http_blocks_unsafe_redirect_before_target_request(
        self, request: pytest.FixtureRequest
    ) -> None:
        if request.config.getoption("block_network"):
            pytest.skip("loopback socket validation is blocked by --block-network")
        _uninstall_fake_playwright()
        mod = _load_module()
        target_server, target_url = _start_target_server()
        entry_server, entry_base_url = _start_redirect_entry_server(target_url)
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            with pytest.raises(ValueError, match="blocked address range"):
                await mod._safe_fetch_url(
                    f"{entry_base_url}/redirect",
                    allowed_netlocs=(entry_netloc,),
                    timeout_ms=5000,
                )
        finally:
            entry_server.shutdown()
            entry_server.server_close()
            target_server.shutdown()
            target_server.server_close()

        assert _RedirectEntryRequestHandler.request_count == 1
        assert _TargetRequestHandler.request_count == 0

    async def test_safe_http_enforces_decoded_byte_limit(
        self, request: pytest.FixtureRequest
    ) -> None:
        if request.config.getoption("block_network"):
            pytest.skip("loopback socket validation is blocked by --block-network")
        _uninstall_fake_playwright()
        mod = _load_module()
        server, entry_base_url = _start_redirect_entry_server("")
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            with pytest.raises(ValueError, match="byte limit"):
                await mod._safe_fetch_url(
                    f"{entry_base_url}/big",
                    allowed_netlocs=(entry_netloc,),
                    timeout_ms=5000,
                    max_bytes=16,
                )
        finally:
            server.shutdown()
            server.server_close()

    async def test_safe_http_enforces_decompressed_byte_limit(
        self, request: pytest.FixtureRequest
    ) -> None:
        if request.config.getoption("block_network"):
            pytest.skip("loopback socket validation is blocked by --block-network")
        _uninstall_fake_playwright()
        mod = _load_module()
        server, entry_base_url = _start_redirect_entry_server("")
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            with pytest.raises(ValueError, match="byte limit"):
                await mod._safe_fetch_url(
                    f"{entry_base_url}/gzip-big",
                    allowed_netlocs=(entry_netloc,),
                    timeout_ms=5000,
                    max_bytes=16,
                )
        finally:
            server.shutdown()
            server.server_close()


# ── WebPageResult dataclass tests ─────────────────────────────────────────────


class TestWebPageResult:
    """Tests for WebPageResult dataclass behavior."""

    def test_default_values(self) -> None:
        mod = _load_module()
        result = mod.WebPageResult(url="https://example.com")
        assert result.url == "https://example.com"
        assert result.title == ""
        assert result.text_content == ""
        assert result.html_content == ""
        assert result.extraction_method == "none"
        assert result.fetch_error == ""

    def test_success_property_when_no_error(self) -> None:
        mod = _load_module()
        result = mod.WebPageResult(url="https://example.com", title="T", text_content="Hello")
        assert result.success is True

    def test_success_property_when_error(self) -> None:
        mod = _load_module()
        result = mod.WebPageResult(url="https://example.com", fetch_error="timeout")
        assert result.success is False

    def test_content_length(self) -> None:
        mod = _load_module()
        result = mod.WebPageResult(url="https://example.com", text_content="ABCDEFGHIJ")
        assert result.content_length == 10

    def test_is_frozen(self) -> None:
        mod = _load_module()
        result = mod.WebPageResult(url="https://example.com")
        with pytest.raises(FrozenInstanceError):
            result.url = "changed"  # type: ignore[misc]

    def test_full_result_construction(self) -> None:
        mod = _load_module()
        result = mod.WebPageResult(
            url="https://example.com/article",
            title="My Article",
            text_content="Full article text.",
            html_content="<div>full text</div>",
            extraction_method="readability",
        )
        assert result.success is True
        assert result.content_length == 18
        assert result.extraction_method == "readability"


# ── WebPageFetcher disabled state tests ──────────────────────────────────────


class TestWebPageFetcherDisabled:
    """Tests for WebPageFetcher when web fetch is disabled."""

    def test_disabled_by_default(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({})
        fetcher = mod.WebPageFetcher(config=cfg)
        assert fetcher.enabled is False

    async def test_fetch_returns_error_when_disabled(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": False})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("https://example.com/page")
        assert result.success is False
        assert "disabled" in result.fetch_error.lower()

    async def test_fetch_skips_ssrf_check_when_disabled(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": False})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("http://localhost:8080/admin")
        assert result.success is False
        assert "disabled" in result.fetch_error.lower()


# ── WebPageFetcher fetch tests ────────────────────────────────────────────────


class TestWebPageFetcherFetch:
    """Tests for WebPageFetcher fetch behavior with fake deps."""

    async def test_fetch_with_ssrf_invalid_url(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("http://10.0.0.1/internal")
        assert result.success is False
        assert "blocked" in result.fetch_error.lower()

    async def test_fetch_returns_result_with_fake_playwright(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg, allowed_netlocs=("example.com",))
        result = await fetcher.fetch("https://example.com/article")
        assert result.success is True
        assert result.url == "https://example.com/article"
        assert result.extraction_method == "readability"

    async def test_fetch_rejects_blocked_redirect_target(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _FakeRoute.continued = []
        _FakeRoute.aborted = []
        _FakePage.final_url = "http://127.0.0.1/admin"
        try:
            mod = _load_module()
            cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
            fetcher = mod.WebPageFetcher(config=cfg, allowed_netlocs=("example.com",))
            result = await fetcher.fetch("https://example.com/article")
        finally:
            _FakePage.final_url = None

        assert result.success is False
        assert "blocked address range" in result.fetch_error
        assert _FakeRoute.aborted == ["http://127.0.0.1/admin"]

    async def test_fetch_blocks_redirect_before_target_server_receives_request(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        server, target_url = _start_target_server()
        _FakeRoute.continued = []
        _FakeRoute.aborted = []
        _FakePage.final_url = target_url
        try:
            mod = _load_module()
            cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
            fetcher = mod.WebPageFetcher(config=cfg, allowed_netlocs=("example.com",))
            result = await fetcher.fetch("https://example.com/article")
        finally:
            _FakePage.final_url = None
            server.shutdown()
            server.server_close()

        assert result.success is False
        assert _FakeRoute.aborted == [target_url]
        assert _TargetRequestHandler.request_count == 0

    async def test_fetch_reports_safe_redirect_final_url(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _FakeRoute.continued = []
        _FakeRoute.aborted = []
        _FakePage.final_url = "https://news.example.org/final"
        try:
            mod = _load_module()
            cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
            fetcher = mod.WebPageFetcher(
                config=cfg, allowed_netlocs=("example.com", "news.example.org")
            )
            result = await fetcher.fetch("https://example.com/article")
        finally:
            _FakePage.final_url = None

        assert result.success is True
        assert result.url == "https://news.example.org/final"
        assert _FakeRoute.aborted == []
        assert result.extraction_method == "readability"


class TestWebPageFetcherRealChromium:
    """Browser-backed SSRF tests using the optional Playwright extra."""

    async def test_real_chromium_blocks_redirect_before_target_request(self) -> None:
        _uninstall_fake_playwright()
        mod = _load_module()
        if not mod._PLAYWRIGHT_AVAILABLE:
            pytest.skip("playwright is not installed")

        target_server, target_url = _start_target_server()
        entry_server, entry_base_url = _start_redirect_entry_server(target_url)
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            fetcher = mod.WebPageFetcher(
                enabled=True, timeout_ms=5000, allowed_netlocs=(entry_netloc,)
            )
            with pytest.raises(ValueError, match="blocked address range"):
                await fetcher._fetch_html(f"{entry_base_url}/redirect")
        finally:
            entry_server.shutdown()
            entry_server.server_close()
            target_server.shutdown()
            target_server.server_close()

        assert _RedirectEntryRequestHandler.request_count >= 1
        assert _TargetRequestHandler.request_count == 0

    async def test_real_chromium_fetches_allowed_url(self) -> None:
        _uninstall_fake_playwright()
        mod = _load_module()
        if not mod._PLAYWRIGHT_AVAILABLE:
            pytest.skip("playwright is not installed")

        entry_server, entry_base_url = _start_redirect_entry_server("")
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            fetcher = mod.WebPageFetcher(
                enabled=True, timeout_ms=5000, allowed_netlocs=(entry_netloc,)
            )
            fetched = await fetcher._fetch_html(f"{entry_base_url}/ok")
        finally:
            entry_server.shutdown()
            entry_server.server_close()

        assert fetched is not None
        final_url, html = fetched
        assert final_url == f"{entry_base_url}/ok"
        assert "Hello World" in html
        assert _RedirectEntryRequestHandler.request_count >= 1


# ── Content extraction tests ─────────────────────────────────────────────────


class TestContentExtraction:
    """Tests for readability and trafilatura content extraction."""

    async def test_extract_with_readability_produces_result(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._extract_content("https://example.com", SIMPLE_HTML)
        assert result.success is True
        assert result.extraction_method == "readability"
        assert result.title != ""

    async def test_extract_falls_back_to_trafilatura_without_readability(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_readability()
        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._extract_content("https://example.com", MINIMAL_HTML)
        assert result.success is True
        assert result.extraction_method == "trafilatura"
        assert result.title == "Trafilatura Title"
        assert "Trafilatura extracted" in result.text_content

    async def test_extract_with_real_readability_lxml_distribution_imports_readability(
        self,
    ) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_readability()
        _uninstall_fake_trafilatura()
        readability = pytest.importorskip("readability")
        pytest.importorskip("trafilatura")
        assert hasattr(readability, "Document")
        assert importlib.util.find_spec("readability_lxml") is None

        mod = _load_module()
        assert mod._READABILITY_AVAILABLE is True
        assert mod._TRAFILATURA_AVAILABLE is True

        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg)
        html = """
        <html>
          <head><title>SDK Contract Title</title></head>
          <body>
            <article>
              <h1>SDK Contract Heading</h1>
              <p>The readability package exposes Document from the readability module.</p>
              <p>Trafilatura converts the readability summary HTML to text.</p>
            </article>
          </body>
        </html>
        """

        result = await fetcher._extract_content("https://example.com/sdk", html)

        assert result.success is True
        assert result.extraction_method == "readability"
        assert result.title == "SDK Contract Title"
        assert "readability package exposes Document" in result.text_content
        assert "readabilityBody" in result.html_content

    async def test_extract_errors_when_no_library_available(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_readability()
        _uninstall_fake_trafilatura()
        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._extract_content("https://example.com", MINIMAL_HTML)
        assert result.success is False
        assert result.extraction_method == "none"
        assert "No content extraction library" in result.fetch_error


# ── HTML redaction tests ──────────────────────────────────────────────────────


class TestHtmlRedaction:
    """Tests for HTML redaction helpers."""

    def test_simple_html_strip_removes_tags(self) -> None:
        mod = _load_module()
        result = mod._simple_html_strip("<p>Hello <b>World</b></p>")
        assert "Hello" in result
        assert "World" in result
        assert "<p>" not in result
        assert "<b>" not in result

    def test_simple_html_strip_empty(self) -> None:
        mod = _load_module()
        result = mod._simple_html_strip("")
        assert result == ""

    def test_redact_html_truncates_long_content(self) -> None:
        mod = _load_module()
        long_html = "<html>" + "x" * 200_000 + "</html>"
        result = mod._redact_html(long_html)
        assert len(result) == 100_000

    def test_redact_html_passes_short_content(self) -> None:
        mod = _load_module()
        result = mod._redact_html("<p>short</p>", max_length=500)
        assert result == "<p>short</p>"


# ── Fetch HTML tests ─────────────────────────────────────────────────────────


class TestFetchHtml:
    """Tests for the _fetch_html private method."""

    async def test_fetch_html_returns_none_without_playwright(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_playwright()
        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg, allowed_netlocs=("example.com",))
        result = await fetcher._fetch_html("https://example.com")
        assert result is None

    async def test_fetch_html_returns_content_with_playwright(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg, allowed_netlocs=("example.com",))
        result = await fetcher._fetch_html("https://example.com")
        assert result == ("https://example.com/", SIMPLE_HTML)


# ── Config integration tests ─────────────────────────────────────────────────


class TestWebFetchConfig:
    """Tests for web-fetch related RAGConfig fields."""

    def test_web_fetch_disabled_by_default(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig.model_validate({})
        assert cfg.rag_web_fetch_enabled is False

    def test_web_fetch_timeout_default_is_30000(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig.model_validate({})
        assert cfg.rag_web_fetch_timeout_ms == 30000

    def test_web_fetch_config_overridable(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig.model_validate(
            {"rag_web_fetch_enabled": True, "rag_web_fetch_timeout_ms": 60000}
        )
        assert cfg.rag_web_fetch_enabled is True
        assert cfg.rag_web_fetch_timeout_ms == 60000


# ── Optional dependency graceful fallback ────────────────────────────────────


class TestOptionalDependencyFallback:
    """Tests for graceful behavior when optional packages are missing."""

    def test_playwright_availability_detected(self) -> None:
        mod = _load_module()
        assert mod._PLAYWRIGHT_AVAILABLE is True

    def test_readability_availability_detected(self) -> None:
        mod = _load_module()
        assert mod._READABILITY_AVAILABLE is True

    def test_trafilatura_availability_detected(self) -> None:
        mod = _load_module()
        assert mod._TRAFILATURA_AVAILABLE is True

    def test_playwright_detected_as_unavailable_when_absent(self) -> None:
        _uninstall_fake_playwright()
        mod = _load_module()
        assert mod._PLAYWRIGHT_AVAILABLE is False

    def test_readability_detected_as_unavailable_when_absent(self) -> None:
        _uninstall_fake_readability()
        mod = _load_module()
        assert mod._READABILITY_AVAILABLE is False

    def test_trafilatura_detected_as_unavailable_when_absent(self) -> None:
        _uninstall_fake_trafilatura()
        mod = _load_module()
        assert mod._TRAFILATURA_AVAILABLE is False

    async def test_fetcher_graceful_without_all_deps(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_playwright()
        _uninstall_fake_readability()
        _uninstall_fake_trafilatura()
        mod = _load_module()
        assert mod._PLAYWRIGHT_AVAILABLE is False
        assert mod._READABILITY_AVAILABLE is False
        assert mod._TRAFILATURA_AVAILABLE is False

        cfg = RAGConfig.model_validate({"rag_web_fetch_enabled": True})
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("https://example.com/page")
        assert result.success is False
        assert "Failed to fetch page HTML" in result.fetch_error


# ── Capability registry integration test ─────────────────────────────────────


class TestWebFetchCapability:
    """Tests for web_fetch capability registration."""

    def test_web_fetch_in_registry(self) -> None:
        from triple_hybrid_rag.capabilities import (
            CAPABILITY_REGISTRY,
            CapabilityLifecycle,
        )

        entry = CAPABILITY_REGISTRY.get("web_fetch")
        assert entry is not None
        assert entry.capability_id == "web_fetch"
        assert entry.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
        assert entry.config_flag == "rag_web_fetch_enabled"
        assert entry.default_enabled is False


# ── Package import test ──────────────────────────────────────────────────────


class TestWebPackageImport:
    """Tests for safe package-level import."""

    def test_package_imports_fetcher_classes(self) -> None:
        from triple_hybrid_rag.web import WebPageFetcher, WebPageResult

        assert WebPageFetcher is not None
        assert WebPageResult is not None


# ── WebPageFetcher constructor tests ─────────────────────────────────────────


class TestWebPageFetcherConstructor:
    """Tests for WebPageFetcher initialization."""

    def test_constructor_without_config(self) -> None:
        mod = _load_module()
        fetcher = mod.WebPageFetcher()
        assert fetcher.enabled is False
        assert fetcher._timeout_ms == 30000

    def test_constructor_with_custom_config(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig.model_validate(
            {"rag_web_fetch_enabled": True, "rag_web_fetch_timeout_ms": 45000}
        )
        fetcher = mod.WebPageFetcher(config=cfg)
        assert fetcher.enabled is True
        assert fetcher._timeout_ms == 45000
