# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false, reportUnusedParameter=false, reportPrivateUsage=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false, reportUnannotatedClassAttribute=false, reportUnknownLambdaType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Tests for Playwright-based web page fetcher with content extraction.

Uses fake HTML data and injected fake modules so no network calls,
Playwright browsers, or installed optional dependencies are required.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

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
    async def new_page(self) -> _FakePage:
        return _FakePage()

    async def close(self) -> None:
        pass


class _FakePage:
    async def goto(self, url: str, timeout: int = 30000) -> None:
        pass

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
    sys.modules["playwright"] = fake_playwright


def _uninstall_fake_playwright() -> None:
    sys.modules.pop("playwright.async_api", None)
    sys.modules.pop("playwright", None)


def _install_fake_readability() -> None:
    """Install a minimal fake readability_lxml in sys.modules for testing."""
    fake = types.ModuleType("readability_lxml")

    class _FakeReadabilityDoc:
        def __init__(self, html: str) -> None:
            self._html = html

        def title(self) -> str:
            return "Extracted Title"

        def summary(self) -> str:
            return '<article><p>Clean extracted text.</p></article>'

    fake.Document = _FakeReadabilityDoc  # type: ignore[attr-defined]
    sys.modules["readability_lxml"] = fake


def _uninstall_fake_readability() -> None:
    sys.modules.pop("readability_lxml", None)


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
        with pytest.raises(Exception):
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
        cfg = RAGConfig(_env_file=None)
        fetcher = mod.WebPageFetcher(config=cfg)
        assert fetcher.enabled is False

    async def test_fetch_returns_error_when_disabled(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=False)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("https://example.com/page")
        assert result.success is False
        assert "disabled" in result.fetch_error.lower()

    async def test_fetch_skips_ssrf_check_when_disabled(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=False)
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
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("http://10.0.0.1/internal")
        assert result.success is False
        assert "blocked" in result.fetch_error.lower()

    async def test_fetch_returns_result_with_fake_playwright(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher.fetch("https://example.com/article")
        assert result.success is True
        assert result.url == "https://example.com/article"
        assert result.extraction_method == "readability"


# ── Content extraction tests ─────────────────────────────────────────────────


class TestContentExtraction:
    """Tests for readability and trafilatura content extraction."""

    async def test_extract_with_readability_produces_result(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._extract_content("https://example.com", SIMPLE_HTML)
        assert result.success is True
        assert result.extraction_method == "readability"
        assert result.title != ""

    async def test_extract_falls_back_to_trafilatura_without_readability(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_readability()
        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._extract_content("https://example.com", MINIMAL_HTML)
        assert result.success is True
        assert result.extraction_method == "trafilatura"
        assert result.title == "Trafilatura Title"
        assert "Trafilatura extracted" in result.text_content

    async def test_extract_errors_when_no_library_available(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        _uninstall_fake_readability()
        _uninstall_fake_trafilatura()
        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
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
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._fetch_html("https://example.com")
        assert result is None

    async def test_fetch_html_returns_content_with_playwright(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        mod = _load_module()
        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
        fetcher = mod.WebPageFetcher(config=cfg)
        result = await fetcher._fetch_html("https://example.com")
        assert result == SIMPLE_HTML


# ── Config integration tests ─────────────────────────────────────────────────


class TestWebFetchConfig:
    """Tests for web-fetch related RAGConfig fields."""

    def test_web_fetch_disabled_by_default(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None)
        assert cfg.rag_web_fetch_enabled is False

    def test_web_fetch_timeout_default_is_30000(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None)
        assert cfg.rag_web_fetch_timeout_ms == 30000

    def test_web_fetch_config_overridable(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(
            _env_file=None,
            rag_web_fetch_enabled=True,
            rag_web_fetch_timeout_ms=60000,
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

        cfg = RAGConfig(_env_file=None, rag_web_fetch_enabled=True)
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
        cfg = RAGConfig(
            _env_file=None,
            rag_web_fetch_enabled=True,
            rag_web_fetch_timeout_ms=45000,
        )
        fetcher = mod.WebPageFetcher(config=cfg)
        assert fetcher.enabled is True
        assert fetcher._timeout_ms == 45000
