from __future__ import annotations

import json
import sys
import types
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.web.safe_http import SafeHttpResponse


def _reload_product_module(name: str) -> Any:
    import importlib

    module_name = f"triple_hybrid_rag.ingestion.{name}"
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


class _FeedEntry(dict):
    def __init__(self) -> None:
        super().__init__(
            {
                "id": "https://public.example/item-1",
                "title": "Public feed item",
                "link": "https://public.example/item-1",
                "summary": "Summary",
            }
        )
        self.id = self["id"]
        self.title = self["title"]
        self.link = self["link"]
        self.summary = self["summary"]
        self.published_parsed = None
        self.author_detail = None
        self.content = []
        self.tags = []


class _ParsedFeed:
    bozo = False
    bozo_exception = None

    def __init__(self) -> None:
        self.entries = [_FeedEntry()]


@pytest.mark.asyncio
async def test_disabled_rss_source_does_not_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator_module = _reload_product_module("feed_coordinator")
    feed_module = _reload_product_module("feed_ingestion")

    async def unexpected_fetch(*args: Any, **kwargs: Any) -> SafeHttpResponse:
        raise AssertionError("disabled RSS source should not fetch")

    monkeypatch.setattr(feed_module, "fetch_url", unexpected_fetch)
    coordinator = coordinator_module.FeedCoordinator(
        config=RAGConfig(_env_file=None, rag_feed_ingestion_enabled=True, feed_rss_enabled=False),
        feed_urls=["https://public.example/rss.xml"],
    )
    coordinator._feed_ingestor = feed_module.FeedIngestor(config=coordinator._config)

    result = await coordinator._ingest_rss()

    assert result.status == "disabled"


@pytest.mark.asyncio
async def test_parse_feed_requires_feedparser_before_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    feed_module = _reload_product_module("feed_ingestion")
    monkeypatch.setattr(feed_module, "_FEEDPARSER_AVAILABLE", False)

    async def unexpected_fetch(*args: Any, **kwargs: Any) -> SafeHttpResponse:
        raise AssertionError("missing feedparser should fail before fetch")

    monkeypatch.setattr(feed_module, "fetch_url", unexpected_fetch)

    with pytest.raises(RuntimeError, match="feedparser is required"):
        await feed_module.FeedIngestor(config=RAGConfig(_env_file=None)).parse_feed(
            "https://public.example/rss.xml"
        )


@pytest.mark.asyncio
async def test_parse_feed_fetches_bytes_then_parses_without_feedparser_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feed_module = _reload_product_module("feed_ingestion")
    fetched: list[dict[str, Any]] = []
    parsed_inputs: list[bytes] = []
    fake_feedparser = types.ModuleType("feedparser")

    def parse(payload: bytes) -> _ParsedFeed:
        parsed_inputs.append(payload)
        return _ParsedFeed()

    fake_feedparser.parse = parse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "feedparser", fake_feedparser)
    monkeypatch.setattr(feed_module, "_FEEDPARSER_AVAILABLE", True)

    async def fake_fetch(url: str, **kwargs: Any) -> SafeHttpResponse:
        fetched.append({"url": url, **kwargs})
        return SafeHttpResponse(url=url, status=200, headers={}, body=b"<rss>ok</rss>")

    monkeypatch.setattr(feed_module, "fetch_url", fake_fetch)

    items = await feed_module.FeedIngestor(config=RAGConfig(_env_file=None)).parse_feed(
        "https://public.example/rss.xml"
    )

    assert [item.title for item in items] == ["Public feed item"]
    assert parsed_inputs == [b"<rss>ok</rss>"]
    assert fetched[0]["url"] == "https://public.example/rss.xml"
    assert fetched[0]["max_bytes"] == feed_module.DEFAULT_MAX_RESPONSE_BYTES
    assert fetched[0]["timeout_ms"] == 30000


@pytest.mark.parametrize(
    "url",
    [
        "http://127.1/rss.xml",
        "http://[::1]/rss.xml",
        "http://10.0.0.5/rss.xml",
        "http://169.254.169.254/latest/meta-data",
        "http://user:pass@public.example/rss.xml",
    ],
)
def test_feed_source_url_rejects_unsafe_literals_and_credentials(url: str) -> None:
    coordinator_module = _reload_product_module("feed_coordinator")
    with pytest.raises(ValueError):
        coordinator_module._validate_source_url(url)


@pytest.mark.asyncio
async def test_parse_feed_propagates_safe_fetch_redirect_block_before_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feed_module = _reload_product_module("feed_ingestion")
    fake_feedparser = types.ModuleType("feedparser")
    fake_feedparser.parse = lambda payload: (_ for _ in ()).throw(  # type: ignore[attr-defined]
        AssertionError("blocked redirect should not be parsed")
    )
    monkeypatch.setitem(sys.modules, "feedparser", fake_feedparser)
    monkeypatch.setattr(feed_module, "_FEEDPARSER_AVAILABLE", True)

    async def fake_fetch(*args: Any, **kwargs: Any) -> SafeHttpResponse:
        raise ValueError("Web fetch host resolves to a blocked address range: 'metadata'")

    monkeypatch.setattr(feed_module, "fetch_url", fake_fetch)

    with pytest.raises(RuntimeError, match="blocked address range"):
        await feed_module.FeedIngestor(config=RAGConfig(_env_file=None)).parse_feed(
            "https://public.example/rss.xml"
        )


@pytest.mark.asyncio
async def test_gdelt_disabled_does_not_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    gdelt_module = _reload_product_module("gdelt")

    async def unexpected_fetch(*args: Any, **kwargs: Any) -> SafeHttpResponse:
        raise AssertionError("disabled GDELT should not fetch")

    monkeypatch.setattr(gdelt_module, "fetch_url", unexpected_fetch)

    result = await gdelt_module.GdeltIngestor(
        config=RAGConfig(_env_file=None, rag_gdelt_enabled=False)
    ).poll()

    assert result.count == 0
    assert result.events == []


@pytest.mark.asyncio
async def test_gdelt_uses_safe_fetch_for_public_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    gdelt_module = _reload_product_module("gdelt")
    calls: list[dict[str, Any]] = []

    async def fake_fetch(url: str, **kwargs: Any) -> SafeHttpResponse:
        calls.append({"url": url, **kwargs})
        return SafeHttpResponse(
            url=url,
            status=200,
            headers={},
            body=json.dumps(
                {"articles": [{"url": "https://news.example/a", "title": "Alpha"}]}
            ).encode("utf-8"),
        )

    monkeypatch.setattr(gdelt_module, "fetch_url", fake_fetch)

    result = await gdelt_module.GdeltIngestor(
        config=RAGConfig(_env_file=None, rag_gdelt_enabled=True, rag_gdelt_query="climate")
    ).poll()

    assert result.count == 1
    assert calls
    assert calls[0]["url"].startswith("https://api.gdeltproject.org/api/v2/doc/doc?")
    assert "query=climate" in calls[0]["url"]
    assert calls[0]["max_bytes"] == gdelt_module.DEFAULT_MAX_RESPONSE_BYTES
    assert calls[0]["timeout_ms"] == 30000


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://127.0.0.1:9/private",
        "http://127.1/private",
        "http://[::1]/private",
        "http://10.0.0.5/private",
        "file:///tmp/gdelt.json",
        "https://user:pass@api.gdeltproject.org/api/v2/doc/doc",
    ],
)
@pytest.mark.asyncio
async def test_gdelt_rejects_unsafe_endpoint_before_client(endpoint: str) -> None:
    gdelt_module = _reload_product_module("gdelt")

    class Client:
        def __init__(self) -> None:
            self.calls = 0

        async def get(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            raise AssertionError("unsafe endpoint should not reach client")

    client = Client()
    result = await gdelt_module.GdeltIngestor(
        config=RAGConfig(
            _env_file=None,
            rag_gdelt_enabled=True,
            rag_gdelt_api_endpoint=endpoint,
        ),
        http_client=client,
    ).poll()

    assert result.count == 0
    assert client.calls == 0
    assert "error" in result.message.lower()


@pytest.mark.asyncio
async def test_gdelt_injected_client_disables_auto_redirects_and_limits_body() -> None:
    gdelt_module = _reload_product_module("gdelt")

    class OversizeResponse:
        def raise_for_status(self) -> None:
            return None

        async def aread(self) -> bytes:
            return b"x" * 65

    class Client:
        def __init__(self) -> None:
            self.follow_redirects: list[bool | None] = []

        async def get(self, url: str, *, follow_redirects: bool | None = None) -> OversizeResponse:
            self.follow_redirects.append(follow_redirects)
            return OversizeResponse()

    original_limit = gdelt_module.DEFAULT_MAX_RESPONSE_BYTES
    gdelt_module.DEFAULT_MAX_RESPONSE_BYTES = 64
    client = Client()
    try:
        result = await gdelt_module.GdeltIngestor(
            config=RAGConfig(_env_file=None, rag_gdelt_enabled=True),
            http_client=client,
        ).poll()
    finally:
        gdelt_module.DEFAULT_MAX_RESPONSE_BYTES = original_limit

    assert client.follow_redirects == [False]
    assert result.count == 0
    assert "exceeds byte limit" in result.message
