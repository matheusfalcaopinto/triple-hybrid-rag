"""Deterministic institutional monitor contract tests.

No Docker, no Playwright, no network — uses fake page content and
mocked check functions.  The source module is loaded by file path so
package-level imports that may require optional providers are avoided.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from dataclasses import is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.feed_coordinator import InMemoryFeedStateRepository

# ── Module loading ───────────────────────────────────────────────────────────


def _load_module() -> ModuleType:
    module_path = (
        Path(__file__).parent.parent
        / "src"
        / "triple_hybrid_rag"
        / "web"
        / "institutional_monitor.py"
    )
    spec = importlib.util.spec_from_file_location("test_institutional_monitor_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_MODULE = _load_module()
InstitutionalMonitor = _MODULE.InstitutionalMonitor
MonitorResult = _MODULE.MonitorResult
PageChange = _MODULE.PageChange
PageSnapshot = _MODULE.PageSnapshot
build_institutional_monitor = _MODULE.build_institutional_monitor
_validate_monitor_url = _MODULE._validate_monitor_url
_check_package_available = _MODULE._check_package_available
_state_key = _MODULE._state_key


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_fetcher(content: str) -> Any:
    async def _fetch(_url: str) -> str:
        return content

    return _fetch


def _make_failing_fetcher() -> Any:
    async def _fetch(_url: str) -> str:
        raise RuntimeError("simulated fetch failure")

    return _fetch


def _make_config(**overrides: Any) -> RAGConfig:
    payload = {"rag_institutional_monitor_enabled": True, **overrides}
    return RAGConfig.model_validate(payload)


class _RecordingFeedStateRepository(InMemoryFeedStateRepository):
    def __init__(self) -> None:
        super().__init__()
        self.seen_records: list[dict[str, Any]] = []

    async def record_seen_item(
        self,
        *,
        tenant_id: str,
        source: str,
        source_key: str,
        item_key: str,
        metadata: dict[str, Any],
    ) -> None:
        self.seen_records.append(
            {
                "tenant_id": tenant_id,
                "source": source,
                "source_key": source_key,
                "item_key": item_key,
                "metadata": metadata,
            }
        )
        await super().record_seen_item(
            tenant_id=tenant_id,
            source=source,
            source_key=source_key,
            item_key=item_key,
            metadata=metadata,
        )


class _ChangedetectionFixtureHandler(BaseHTTPRequestHandler):
    request_count = 0
    headers_by_path: dict[str, list[dict[str, str]]] = {}
    response_payload: dict[str, Any] = {}
    redirect_location = ""

    def do_GET(self) -> None:
        type(self).request_count += 1
        path = self.path.split("?", 1)[0]
        type(self).headers_by_path.setdefault(path, []).append(
            {str(key).lower(): value for key, value in self.headers.items()}
        )
        if path == "/api/v1/watch" and type(self).redirect_location:
            self.send_response(302)
            self.send_header("Location", type(self).redirect_location)
            self.end_headers()
            return
        if path not in {"/api/v1/watch", "/api/v1/watch-redirected"}:
            self.send_response(404)
            self.end_headers()
            return
        payload = type(self).response_payload or {
            "watch": {
                "watch-1": {
                    "url": "https://example.com/page",
                    "title": "Example Watch",
                    "last_changed": "2026-09-07T10:00:00Z",
                    "last_checked": "2026-09-07T10:01:00Z",
                    "last_change_hash": "hash-1",
                }
            }
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _MonitorTargetHandler(BaseHTTPRequestHandler):
    request_count = 0

    def do_GET(self) -> None:
        type(self).request_count += 1
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"<html><body><main>blocked target</main></body></html>")

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _MonitorEntryHandler(BaseHTTPRequestHandler):
    request_count = 0
    redirect_target = ""

    def do_GET(self) -> None:
        type(self).request_count += 1
        if self.path == "/redirect" and type(self).redirect_target:
            self.send_response(302)
            self.send_header("Location", type(self).redirect_target)
            self.end_headers()
            return
        body = b"<html><body><main><h1>Hello Monitor</h1></main></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def _start_monitor_target_server() -> tuple[ThreadingHTTPServer, str]:
    _MonitorTargetHandler.request_count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MonitorTargetHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{str(host)}:{port}/target"


def _start_monitor_entry_server(target_url: str = "") -> tuple[ThreadingHTTPServer, str]:
    _MonitorEntryHandler.request_count = 0
    _MonitorEntryHandler.redirect_target = target_url
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MonitorEntryHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{str(host)}:{port}"


def _start_changedetection_fixture() -> tuple[ThreadingHTTPServer, str]:
    _ChangedetectionFixtureHandler.request_count = 0
    _ChangedetectionFixtureHandler.headers_by_path = {}
    _ChangedetectionFixtureHandler.response_payload = {}
    _ChangedetectionFixtureHandler.redirect_location = ""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChangedetectionFixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{str(host)}:{port}"


# ── SSRF URL validation ──────────────────────────────────────────────────────


class TestSSRFValidation:
    def test_valid_https_url_passes(self) -> None:
        result = _validate_monitor_url("https://example.com/page")
        assert result == "https://example.com/page"

    def test_valid_http_url_passes(self) -> None:
        result = _validate_monitor_url("http://example.org/docs")
        assert result == "http://example.org/docs"

    def test_url_with_path_and_query(self) -> None:
        result = _validate_monitor_url("https://example.com/path?q=1&lang=en")
        assert result == "https://example.com/path?q=1&lang=en"

    def test_rejects_non_http_scheme(self) -> None:
        with pytest.raises(ValueError, match="requires http or https"):
            _validate_monitor_url("ftp://example.com")

    def test_rejects_localhost(self) -> None:
        with pytest.raises(ValueError, match="blocked by SSRF policy"):
            _validate_monitor_url("http://localhost:8080/test")

    def test_rejects_metadata_endpoint(self) -> None:
        with pytest.raises(ValueError, match="blocked by SSRF policy"):
            _validate_monitor_url("http://metadata.google.internal/")

    def test_rejects_aws_metadata_ip(self) -> None:
        with pytest.raises(ValueError, match="blocked by SSRF policy"):
            _validate_monitor_url("http://169.254.169.254/latest/meta-data/")

    def test_rejects_loopback_ip(self) -> None:
        with pytest.raises(ValueError, match="blocked address range"):
            _validate_monitor_url("http://127.0.0.1/admin")

    def test_rejects_private_ip(self) -> None:
        with pytest.raises(ValueError, match="blocked address range"):
            _validate_monitor_url("http://10.0.0.1/internal")

    def test_rejects_dot_localhost_suffix(self) -> None:
        with pytest.raises(ValueError, match="blocked by SSRF policy"):
            _validate_monitor_url("http://app.localhost:3000/")

    def test_rejects_url_without_hostname(self) -> None:
        with pytest.raises(ValueError, match="must include a hostname"):
            _validate_monitor_url("http:///path")

    def test_normalizes_trailing_dot(self) -> None:
        result = _validate_monitor_url("https://example.com./page")
        assert result == "https://example.com/page"

    def test_strips_fragment(self) -> None:
        result = _validate_monitor_url("https://example.com/page#section")
        assert result == "https://example.com/page"


# ── Config defaults ──────────────────────────────────────────────────────────


class TestConfigDefaults:
    def test_monitor_disabled_by_default(self) -> None:
        cfg = RAGConfig.model_validate({})
        assert cfg.rag_institutional_monitor_enabled is False

    def test_default_check_interval(self) -> None:
        cfg = RAGConfig.model_validate({})
        assert cfg.rag_institutional_monitor_check_interval_seconds == 3600

    def test_default_webhook_url_empty(self) -> None:
        cfg = RAGConfig.model_validate({})
        assert cfg.rag_institutional_monitor_webhook_url == ""

    def test_config_override_works(self) -> None:
        cfg = RAGConfig.model_validate(
            {
                "rag_institutional_monitor_enabled": True,
                "rag_institutional_monitor_check_interval_seconds": 600,
                "rag_institutional_monitor_webhook_url": "https://hooks.example.com/alert",
            }
        )
        assert cfg.rag_institutional_monitor_enabled is True
        assert cfg.rag_institutional_monitor_check_interval_seconds == 600
        assert cfg.rag_institutional_monitor_webhook_url == "https://hooks.example.com/alert"


# ── Disabled monitor ─────────────────────────────────────────────────────────


class TestDisabledMonitor:
    @pytest.mark.asyncio
    async def test_check_page_returns_error_when_disabled(self) -> None:
        cfg = RAGConfig.model_validate({"rag_institutional_monitor_enabled": False})
        monitor = InstitutionalMonitor(config=cfg)
        result = await monitor.check_page("https://example.com", "div.content")
        assert not result.success
        assert "disabled" in result.error.lower()

    @pytest.mark.asyncio
    async def test_get_snapshot_returns_none_when_disabled(self) -> None:
        cfg = RAGConfig.model_validate({"rag_institutional_monitor_enabled": False})
        monitor = InstitutionalMonitor(config=cfg)
        snap = monitor.get_snapshot("https://example.com", "div.content")
        assert snap is None


# ── PageSnapshot ─────────────────────────────────────────────────────────────


class TestPageSnapshot:
    def test_from_content_creates_hash(self) -> None:
        snap = PageSnapshot.from_content("https://x.com", "h1", "Hello World")
        assert isinstance(snap.content_hash, str)
        assert len(snap.content_hash) == 64  # SHA-256 hex
        assert snap.content_length == 11
        assert snap.url == "https://x.com"
        assert snap.selector == "h1"

    def test_same_content_gives_same_hash(self) -> None:
        a = PageSnapshot.from_content("https://x.com", "p", "abc")
        b = PageSnapshot.from_content("https://x.com", "p", "abc")
        assert a.content_hash == b.content_hash

    def test_different_content_gives_different_hash(self) -> None:
        a = PageSnapshot.from_content("https://x.com", "p", "abc")
        b = PageSnapshot.from_content("https://x.com", "p", "xyz")
        assert a.content_hash != b.content_hash

    def test_different_selector_ignored_for_hash(self) -> None:
        a = PageSnapshot.from_content("https://x.com", "p", "abc")
        b = PageSnapshot.from_content("https://x.com", "div", "abc")
        assert a.content_hash == b.content_hash

    def test_is_frozen_dataclass(self) -> None:
        assert is_dataclass(PageSnapshot)
        snap = PageSnapshot.from_content("https://x.com", "h1", "text")
        with pytest.raises(AttributeError):
            snap.content_hash = "modified"  # type: ignore[misc]


# ── PageChange ───────────────────────────────────────────────────────────────


class TestPageChange:
    def test_size_delta_positive(self) -> None:
        change = PageChange(
            url="https://x.com",
            selector="div",
            previous_hash="a" * 64,
            previous_length=10,
            new_hash="b" * 64,
            new_length=25,
            detected_at=PageSnapshot.from_content(
                "https://x.com",
                "div",
                "x" * 25,
            ).captured_at,
        )
        assert change.size_delta == 15

    def test_size_delta_negative(self) -> None:
        change = PageChange(
            url="https://x.com",
            selector="div",
            previous_hash="a" * 64,
            previous_length=100,
            new_hash="b" * 64,
            new_length=30,
            detected_at=PageSnapshot.from_content(
                "https://x.com",
                "div",
                "x" * 30,
            ).captured_at,
        )
        assert change.size_delta == -70

    def test_is_frozen_dataclass(self) -> None:
        assert is_dataclass(PageChange)
        snap = PageSnapshot.from_content("https://x.com", "div", "abc")
        change = PageChange(
            url="https://x.com",
            selector="div",
            previous_hash="a" * 64,
            previous_length=3,
            new_hash=snap.content_hash,
            new_length=3,
            detected_at=snap.captured_at,
        )
        with pytest.raises(AttributeError):
            change.size_delta = 99  # type: ignore[misc]


# ── MonitorResult ────────────────────────────────────────────────────────────


class TestMonitorResult:
    def test_success_true_when_no_error(self) -> None:
        snap = PageSnapshot.from_content("https://x.com", "div", "content")
        result = MonitorResult(url="https://x.com", selector="div", snapshot=snap)
        assert result.success is True

    def test_success_false_with_error(self) -> None:
        result = MonitorResult(
            url="https://x.com",
            selector="div",
            error="fetch failed",
        )
        assert result.success is False

    def test_changed_false_without_change(self) -> None:
        snap = PageSnapshot.from_content("https://x.com", "div", "content")
        result = MonitorResult(url="https://x.com", selector="div", snapshot=snap)
        assert result.changed is False

    def test_changed_true_with_change(self) -> None:
        snap = PageSnapshot.from_content("https://x.com", "div", "new")
        change = PageChange(
            url="https://x.com",
            selector="div",
            previous_hash="a" * 64,
            previous_length=3,
            new_hash=snap.content_hash,
            new_length=3,
            detected_at=snap.captured_at,
        )
        result = MonitorResult(
            url="https://x.com",
            selector="div",
            snapshot=snap,
            change=change,
        )
        assert result.changed is True

    def test_is_frozen_dataclass(self) -> None:
        assert is_dataclass(MonitorResult)
        result = MonitorResult(url="https://x.com", selector="div", error="err")
        with pytest.raises(AttributeError):
            result.error = "new"  # type: ignore[misc]


# ── InstitutionalMonitor with fake fetcher ───────────────────────────────────


class TestInstitutionalMonitorFake:
    @pytest.mark.asyncio
    async def test_first_check_no_change(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("<div>Hello</div>"),
        )
        result = await monitor.check_page("https://example.com", "div")
        assert result.success is True
        assert result.changed is False
        assert result.snapshot is not None

    @pytest.mark.asyncio
    async def test_second_check_same_content_no_change(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("static content"),
        )
        await monitor.check_page("https://example.com", "h1")
        result = await monitor.check_page("https://example.com", "h1")
        assert result.success is True
        assert result.changed is False

    @pytest.mark.asyncio
    async def test_second_check_different_content_detects_change(self) -> None:
        cfg = _make_config()
        contents = ["old content", "new content"]

        def rotating_fetcher(_url: str) -> str:
            return contents.pop(0)

        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=rotating_fetcher,
        )
        await monitor.check_page("https://example.com", "p")
        result = await monitor.check_page("https://example.com", "p")
        assert result.success is True
        assert result.changed is True
        assert result.change is not None
        assert result.change.size_delta == (len("new content") - len("old content"))

    @pytest.mark.asyncio
    async def test_different_selectors_tracked_separately(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("same text"),
        )
        await monitor.check_page("https://example.com", "h1")
        await monitor.check_page("https://example.com", "p")
        assert monitor.snapshot_count == 2

    @pytest.mark.asyncio
    async def test_same_url_different_selectors_independent(self) -> None:
        cfg = _make_config()

        def make_fetcher(first_content: str, second_content: str) -> Any:
            contents = [first_content, second_content]

            def _fetch(_url: str) -> str:
                return contents.pop(0)

            return _fetch

        monitor_h1 = InstitutionalMonitor(
            config=cfg,
            page_fetcher=make_fetcher("h1: first", "h1: second"),
        )
        monitor_p = InstitutionalMonitor(
            config=cfg,
            page_fetcher=make_fetcher("p: first", "p: second"),
        )
        r1 = await monitor_h1.check_page("https://example.com", "h1")
        r2 = await monitor_h1.check_page("https://example.com", "h1")
        assert r1.changed is False
        assert r2.changed is True

        r3 = await monitor_p.check_page("https://example.com", "p")
        r4 = await monitor_p.check_page("https://example.com", "p")
        assert r3.changed is False
        assert r4.changed is True


# ── URL validation in check_page ─────────────────────────────────────────────


class TestMonitorURLValidation:
    @pytest.mark.asyncio
    async def test_invalid_url_returns_error_result(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(config=cfg)
        result = await monitor.check_page("http://localhost/secret", "div")
        assert not result.success
        assert "ssrf" in result.error.lower()

    @pytest.mark.asyncio
    async def test_valid_url_works(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("safe content"),
        )
        result = await monitor.check_page("https://safe.example.com/page", "div")
        assert result.success is True


class TestInstitutionalMonitorRealChromium:
    """Browser-backed SSRF checks using the optional Playwright extra."""

    @pytest.mark.asyncio
    async def test_real_chromium_blocks_redirect_before_target_request(self) -> None:
        mod = _load_module()
        if not mod._PLAYWRIGHT_AVAILABLE:
            pytest.skip("playwright is not installed")

        target_server, target_url = _start_monitor_target_server()
        entry_server, entry_base_url = _start_monitor_entry_server(target_url)
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            monitor = mod.InstitutionalMonitor(
                config=_make_config(), allowed_netlocs=(entry_netloc,)
            )
            result = await monitor.check_page(f"{entry_base_url}/redirect", "main")
        finally:
            entry_server.shutdown()
            entry_server.server_close()
            target_server.shutdown()
            target_server.server_close()

        assert result.success is False
        assert "blocked address range" in result.error
        assert _MonitorEntryHandler.request_count >= 1
        assert _MonitorTargetHandler.request_count == 0

    @pytest.mark.asyncio
    async def test_real_chromium_fetches_allowed_url(self) -> None:
        mod = _load_module()
        if not mod._PLAYWRIGHT_AVAILABLE:
            pytest.skip("playwright is not installed")

        entry_server, entry_base_url = _start_monitor_entry_server()
        try:
            entry_netloc = entry_base_url.removeprefix("http://")
            monitor = mod.InstitutionalMonitor(
                config=_make_config(), allowed_netlocs=(entry_netloc,)
            )
            result = await monitor.check_page(f"{entry_base_url}/ok", "main")
        finally:
            entry_server.shutdown()
            entry_server.server_close()

        assert result.success is True
        assert result.snapshot is not None
        assert result.snapshot.content_length > 0
        assert _MonitorEntryHandler.request_count >= 1


# ── changedetection.io integration ───────────────────────────────────────────


class TestChangedetectionIntegration:
    @pytest.mark.asyncio
    async def test_local_http_poll_persists_cursor_and_dedups_across_instances(
        self, pytestconfig: pytest.Config
    ) -> None:
        if pytestconfig.getoption("--block-network"):
            pytest.skip("local HTTP fixture uses loopback sockets")
        server, base_url = _start_changedetection_fixture()
        try:
            netloc = base_url.removeprefix("http://")
            state = InMemoryFeedStateRepository()
            first = InstitutionalMonitor(
                config=_make_config(),
                state_repository=state,
                tenant_id="tenant-monitor",
                allowed_netlocs=(netloc,),
            )

            first_result = await first.poll_changedetection(
                base_url=base_url, tenant_id="tenant-monitor", api_key="secret-key"
            )
            second = InstitutionalMonitor(
                config=_make_config(),
                state_repository=state,
                tenant_id="tenant-monitor",
                allowed_netlocs=(netloc,),
            )
            second_result = await second.poll_changedetection(
                base_url=base_url, tenant_id="tenant-monitor"
            )
        finally:
            server.shutdown()
            server.server_close()

        assert first_result.status == "success"
        assert (
            _ChangedetectionFixtureHandler.headers_by_path["/api/v1/watch"][0]["x-api-key"]
            == "secret-key"
        )
        assert first_result.accepted == 1
        assert first_result.cursor == "2026-09-07T10:00:00Z"
        assert first_result.watches[0].url == "https://example.com/page"
        assert second_result.status == "success"
        assert second_result.accepted == 0
        assert second_result.duplicate == 1
        assert second_result.cursor == "2026-09-07T10:00:00Z"
        assert _ChangedetectionFixtureHandler.request_count == 2

    @pytest.mark.asyncio
    async def test_injected_http_poll_persists_cursor_under_block_network(self) -> None:
        class FakeChangedetectionClient:
            def __init__(self) -> None:
                self.calls = 0

            async def get(self, *_args: Any, **_kwargs: Any) -> Any:
                self.calls += 1
                return httpx.Response(
                    200,
                    json={
                        "watch": {
                            "watch-1": {
                                "url": "https://example.com/page",
                                "title": "Example",
                                "last_changed": "2026-09-07T10:00:00Z",
                                "content_hash": "hash-1",
                            }
                        }
                    },
                    request=httpx.Request("GET", "https://changedetection.example/api/v1/watch"),
                )

            async def aclose(self) -> None:
                return None

        state = InMemoryFeedStateRepository()
        client = FakeChangedetectionClient()
        first = InstitutionalMonitor(
            config=_make_config(),
            state_repository=state,
            http_client=client,
            tenant_id="tenant-monitor",
        )
        first_result = await first.poll_changedetection(
            base_url="https://changedetection.example", tenant_id="tenant-monitor"
        )
        second = InstitutionalMonitor(
            config=_make_config(),
            state_repository=state,
            http_client=client,
            tenant_id="tenant-monitor",
        )
        second_result = await second.poll_changedetection(
            base_url="https://changedetection.example", tenant_id="tenant-monitor"
        )

        assert first_result.status == "success"
        assert first_result.accepted == 1
        assert first_result.cursor == "2026-09-07T10:00:00Z"
        assert second_result.status == "success"
        assert second_result.accepted == 0
        assert second_result.duplicate == 1
        assert second_result.cursor == "2026-09-07T10:00:00Z"
        assert client.calls == 2

    @pytest.mark.asyncio
    async def test_changedetection_blocks_unsafe_watch_url_and_records_failure(self) -> None:
        class UnsafeWatchClient:
            async def get(self, *_args: Any, **_kwargs: Any) -> Any:
                return httpx.Response(
                    200,
                    json={
                        "watch": {
                            "watch-bad": {
                                "url": "http://127.0.0.1/admin",
                                "last_changed": "2026-09-07T10:00:00Z",
                            }
                        }
                    },
                    request=httpx.Request("GET", "https://changedetection.example/api/v1/watch"),
                )

            async def aclose(self) -> None:
                return None

        state = InMemoryFeedStateRepository()
        monitor = InstitutionalMonitor(
            config=_make_config(),
            http_client=UnsafeWatchClient(),
            state_repository=state,
            tenant_id="tenant-monitor",
        )

        result = await monitor.poll_changedetection(
            base_url="https://changedetection.example", tenant_id="tenant-monitor"
        )

        assert result.status == "success"
        assert result.accepted == 0
        assert result.failed == 1
        assert state.failures
        assert "blocked address range" in state.failures[0]["error"]

    @pytest.mark.asyncio
    async def test_changedetection_redirect_does_not_forward_api_key(
        self, pytestconfig: pytest.Config
    ) -> None:
        if pytestconfig.getoption("--block-network"):
            pytest.skip("local HTTP fixture uses loopback sockets")
        server, base_url = _start_changedetection_fixture()
        try:
            _ChangedetectionFixtureHandler.redirect_location = "/api/v1/watch-redirected"
            netloc = base_url.removeprefix("http://")
            monitor = InstitutionalMonitor(
                config=_make_config(),
                tenant_id="tenant-monitor",
                allowed_netlocs=(netloc,),
            )
            result = await monitor.poll_changedetection(
                base_url=base_url, tenant_id="tenant-monitor", api_key="secret-key"
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result.status == "success"
        assert _ChangedetectionFixtureHandler.request_count == 2
        assert (
            _ChangedetectionFixtureHandler.headers_by_path["/api/v1/watch"][0]["x-api-key"]
            == "secret-key"
        )
        assert (
            "x-api-key"
            not in _ChangedetectionFixtureHandler.headers_by_path["/api/v1/watch-redirected"][0]
        )

    @pytest.mark.asyncio
    async def test_changedetection_owned_client_enforces_response_byte_limit(
        self, pytestconfig: pytest.Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if pytestconfig.getoption("--block-network"):
            pytest.skip("local HTTP fixture uses loopback sockets")
        server, base_url = _start_changedetection_fixture()
        try:
            _ChangedetectionFixtureHandler.response_payload = {
                "watch": {
                    "watch-large": {
                        "url": "https://example.com/" + ("a" * 256),
                        "last_changed": "2026-09-07T10:00:00Z",
                    }
                }
            }
            monkeypatch.setattr(_MODULE, "DEFAULT_MAX_RESPONSE_BYTES", 64)
            netloc = base_url.removeprefix("http://")
            monitor = InstitutionalMonitor(
                config=_make_config(),
                tenant_id="tenant-monitor",
                allowed_netlocs=(netloc,),
            )
            result = await monitor.poll_changedetection(
                base_url=base_url, tenant_id="tenant-monitor"
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result.status == "error"
        assert "byte limit" in result.error

    @pytest.mark.asyncio
    async def test_changedetection_seen_event_preserves_full_watch_payload(self) -> None:
        class FakeChangedetectionClient:
            async def get(self, *_args: Any, **_kwargs: Any) -> Any:
                return httpx.Response(
                    200,
                    json={
                        "watch": {
                            "watch-1": {
                                "url": "https://example.com/page",
                                "title": "Example",
                                "last_changed": "2026-09-07T10:00:00Z",
                                "last_checked": "2026-09-07T10:01:00Z",
                                "content_hash": "hash-1",
                            }
                        }
                    },
                    request=httpx.Request("GET", "https://changedetection.example/api/v1/watch"),
                )

            async def aclose(self) -> None:
                return None

        state = _RecordingFeedStateRepository()
        monitor = InstitutionalMonitor(
            config=_make_config(),
            http_client=FakeChangedetectionClient(),
            state_repository=state,
            tenant_id="tenant-monitor",
        )

        result = await monitor.poll_changedetection(
            base_url="https://changedetection.example", tenant_id="tenant-monitor"
        )

        assert result.status == "success"
        assert len(state.seen_records) == 1
        metadata = state.seen_records[0]["metadata"]
        assert metadata["base_url"] == "https://changedetection.example/"
        assert metadata["watch"] == {
            "watch_id": "watch-1",
            "url": "https://example.com/page",
            "title": "Example",
            "last_changed": "2026-09-07T10:00:00Z",
            "last_checked": "2026-09-07T10:01:00Z",
            "content_hash": "hash-1",
            "metadata": {
                "uuid": "watch-1",
                "url": "https://example.com/page",
                "title": "Example",
                "last_changed": "2026-09-07T10:00:00Z",
                "last_checked": "2026-09-07T10:01:00Z",
                "content_hash": "hash-1",
            },
        }

    @pytest.mark.asyncio
    async def test_changedetection_partial_failure_does_not_persist_advanced_cursor(self) -> None:
        class MixedChangedetectionClient:
            async def get(self, *_args: Any, **_kwargs: Any) -> Any:
                return httpx.Response(
                    200,
                    json={
                        "watch": {
                            "watch-good": {
                                "url": "https://example.com/page",
                                "last_changed": "2026-09-07T10:00:00Z",
                                "content_hash": "hash-good",
                            },
                            "watch-bad": {
                                "url": "http://127.0.0.1/admin",
                                "last_changed": "2026-09-07T11:00:00Z",
                                "content_hash": "hash-bad",
                            },
                        }
                    },
                    request=httpx.Request("GET", "https://changedetection.example/api/v1/watch"),
                )

            async def aclose(self) -> None:
                return None

        state = InMemoryFeedStateRepository()
        monitor = InstitutionalMonitor(
            config=_make_config(),
            http_client=MixedChangedetectionClient(),
            state_repository=state,
            tenant_id="tenant-monitor",
        )

        result = await monitor.poll_changedetection(
            base_url="https://changedetection.example", tenant_id="tenant-monitor"
        )
        cursor = await state.get_cursor(
            tenant_id="tenant-monitor",
            source="changedetection",
            source_key=_state_key("https://changedetection.example/"),
        )

        assert result.status == "success"
        assert result.accepted == 1
        assert result.failed == 1
        assert cursor is None


# ── Webhook registration and notification ────────────────────────────────────


class TestWebhooks:
    @pytest.mark.asyncio
    async def test_webhook_called_on_change(self) -> None:
        cfg = _make_config()
        called: list[PageChange] = []

        def callback(change: PageChange) -> None:
            called.append(change)

        contents = ["before", "after"]
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=lambda _url: contents.pop(0),
        )
        monitor.register_webhook(callback)
        await monitor.check_page("https://example.com", "div")
        await monitor.check_page("https://example.com", "div")
        assert len(called) == 1
        assert called[0].url == "https://example.com/"

    @pytest.mark.asyncio
    async def test_webhook_not_called_on_no_change(self) -> None:
        cfg = _make_config()
        called: list[PageChange] = []

        def callback(change: PageChange) -> None:
            called.append(change)

        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("unchanged"),
        )
        monitor.register_webhook(callback)
        await monitor.check_page("https://example.com", "div")
        await monitor.check_page("https://example.com", "div")
        assert len(called) == 0

    @pytest.mark.asyncio
    async def test_multiple_webhooks_all_called(self) -> None:
        cfg = _make_config()
        called: list[str] = []

        def cb_a(change: PageChange) -> None:
            called.append("a")

        def cb_b(change: PageChange) -> None:
            called.append("b")

        contents = ["v1", "v2"]
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=lambda _url: contents.pop(0),
        )
        monitor.register_webhook(cb_a)
        monitor.register_webhook(cb_b)
        await monitor.check_page("https://example.com", "div")
        await monitor.check_page("https://example.com", "div")
        assert called == ["a", "b"]

    @pytest.mark.asyncio
    async def test_webhook_error_does_not_block_others(self) -> None:
        cfg = _make_config()
        called: list[str] = []

        def cb_bad(change: PageChange) -> None:
            raise RuntimeError("webhook failure")

        def cb_good(change: PageChange) -> None:
            called.append("good")

        contents = ["v1", "v2"]
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=lambda _url: contents.pop(0),
        )
        monitor.register_webhook(cb_bad)
        monitor.register_webhook(cb_good)
        await monitor.check_page("https://example.com", "div")
        await monitor.check_page("https://example.com", "div")
        assert called == ["good"]

    @pytest.mark.asyncio
    async def test_clear_webhooks_removes_all(self) -> None:
        cfg = _make_config()
        called: list[PageChange] = []

        def callback(change: PageChange) -> None:
            called.append(change)

        contents = ["v1", "v2"]
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=lambda _url: contents.pop(0),
        )
        monitor.register_webhook(callback)
        monitor.clear_webhooks()
        await monitor.check_page("https://example.com", "div")
        await monitor.check_page("https://example.com", "div")
        assert len(called) == 0


# ── Error handling ───────────────────────────────────────────────────────────


class TestErrorHandling:
    @pytest.mark.asyncio
    async def test_fetch_failure_returns_error(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_failing_fetcher(),
        )
        result = await monitor.check_page("https://example.com", "div")
        assert not result.success
        assert "fetch" in result.error.lower()

    @pytest.mark.asyncio
    async def test_get_snapshot_invalid_url_returns_none(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(config=cfg)
        snap = monitor.get_snapshot("http://localhost/secret", "div")
        assert snap is None

    @pytest.mark.asyncio
    async def test_get_snapshot_missing_returns_none(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("content"),
        )
        snap = monitor.get_snapshot("https://example.com", "never.checked")
        assert snap is None

    @pytest.mark.asyncio
    async def test_get_snapshot_after_check_returns_snapshot(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("tracked content"),
        )
        await monitor.check_page("https://example.com", "div.tracked")
        snap = monitor.get_snapshot("https://example.com", "div.tracked")
        assert snap is not None
        assert snap.url == "https://example.com/"


# ── Snapshot management ──────────────────────────────────────────────────────


class TestSnapshotManagement:
    @pytest.mark.asyncio
    async def test_clear_snapshots(self) -> None:
        cfg = _make_config()
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=_make_fetcher("content"),
        )
        await monitor.check_page("https://example.com", "h1")
        assert monitor.snapshot_count == 1
        monitor.clear_snapshots()
        assert monitor.snapshot_count == 0

    @pytest.mark.asyncio
    async def test_clear_snapshots_preserves_webhooks(self) -> None:
        cfg = _make_config()
        called: list[PageChange] = []

        def callback(change: PageChange) -> None:
            called.append(change)

        contents = ["v1", "v2"]
        monitor = InstitutionalMonitor(
            config=cfg,
            page_fetcher=lambda _url: contents.pop(0),
        )
        monitor.register_webhook(callback)
        await monitor.check_page("https://example.com", "div")
        monitor.clear_snapshots()
        # After clearing, first check again = no previous snapshot = no change
        await monitor.check_page("https://example.com", "div")
        assert len(called) == 0  # no change detected after clear


# ── Optional dependency detection ────────────────────────────────────────────


class TestOptionalDepDetection:
    def test_check_package_available_for_nonexistent(self) -> None:
        result = _check_package_available("nonexistent_pkg_xyz_12345")
        assert result is False

    def test_check_package_available_for_existing(self) -> None:
        result = _check_package_available("sys")
        assert result is True

    def test_check_package_available_for_pytest(self) -> None:
        # pytest is installed in test environment
        result = _check_package_available("pytest")
        assert result is True


# ── Factory function ─────────────────────────────────────────────────────────


class TestBuildFactory:
    def test_build_returns_monitor(self) -> None:
        cfg = _make_config()
        monitor = build_institutional_monitor(config=cfg)
        assert isinstance(monitor, InstitutionalMonitor)
        assert monitor.enabled is True

    def test_build_with_fetcher(self) -> None:
        monitor = build_institutional_monitor(
            config=_make_config(),
            page_fetcher=_make_fetcher("test"),
        )
        assert monitor.enabled is True
        assert monitor._page_fetcher is not None  # type: ignore[attr-defined]
