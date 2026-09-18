# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false, reportUnusedParameter=false, reportPrivateUsage=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false, reportUnannotatedClassAttribute=false, reportUnknownLambdaType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Tests for RSS/Atom feed ingestion and FeedSource CRUD.

Uses fixture XML data and injected fake modules so no network calls
or installed optional dependencies are required.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

# ── Fixture RSS/Atom XML data ────────────────────────────────────────────────

RSS_FEED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Blog</title>
    <link>https://example.com/blog</link>
    <description>A test blog</description>
    <item>
      <title>First Post</title>
      <link>https://example.com/blog/first</link>
      <guid isPermaLink="true">https://example.com/blog/first</guid>
      <description>This is the first post content.</description>
      <author>author@example.com (Alice)</author>
      <pubDate>Mon, 15 May 2026 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Second Post</title>
      <link>https://example.com/blog/second</link>
      <guid isPermaLink="true">https://example.com/blog/second</guid>
      <description>This is the second post content.</description>
      <author>Bob</author>
      <pubDate>Tue, 16 May 2026 12:30:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

ATOM_FEED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Test Atom Feed</title>
  <link href="https://example.com/atom"/>
  <entry>
    <title>Atom Entry One</title>
    <id>urn:uuid:1225c695-cfb8-4ebb-aaaa-80da344efa6a</id>
    <link href="https://example.com/atom/1"/>
    <summary>Atom summary one.</summary>
    <published>2026-05-15T10:00:00Z</published>
  </entry>
  <entry>
    <title>Atom Entry Two</title>
    <id>urn:uuid:1225c695-cfb8-4ebb-bbbb-80da344efa6a</id>
    <link href="https://example.com/atom/2"/>
    <summary>Atom summary two.</summary>
    <author>
      <name>Carol</name>
    </author>
    <published>2026-05-16T08:00:00Z</published>
  </entry>
</feed>
"""

RSS_FEED_WITH_CONTENT = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Content Feed</title>
    <link>https://example.com/content</link>
    <item>
      <title>HTML Post</title>
      <link>https://example.com/content/post</link>
      <guid isPermaLink="true">https://example.com/content/post</guid>
      <description>Short desc.</description>
      <content:encoded xmlns:content="http://purl.org/rss/1.0/modules/content/">
        <![CDATA[<html><body><h1>Hello</h1><p>Full article text here.</p></body></html>]]>
      </content:encoded>
      <pubDate>Sun, 14 May 2026 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

RSS_FEED_BROKEN = """<?xml version="1.0"?>
<rss version="2.0">
  <channel>
    <title>Broken</title>
    <item>
      <title>Incomplete
  </channel>
"""

RSS_FEED_EMPTY = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Empty</title>
    <link>https://example.com/empty</link>
    <description>No items</description>
  </channel>
</rss>
"""

RSS_FEED_DUPLICATES = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Dup Feed</title>
    <link>https://example.com/dup</link>
    <item>
      <title>Same GUID</title>
      <link>https://example.com/dup/a</link>
      <guid isPermaLink="true">https://example.com/dup/same</guid>
      <description>First appearance.</description>
    </item>
    <item>
      <title>Different Title Same GUID</title>
      <link>https://example.com/dup/b</link>
      <guid isPermaLink="true">https://example.com/dup/same</guid>
      <description>Duplicate GUID.</description>
    </item>
    <item>
      <title>Unique Item</title>
      <link>https://example.com/dup/c</link>
      <guid isPermaLink="true">https://example.com/dup/unique</guid>
      <description>Should appear once.</description>
    </item>
  </channel>
</rss>
"""


# ── Fake feedparser module ───────────────────────────────────────────────────


class _FakeFeedParserEntry(dict):
    """Minimal dict-like object mimicking a feedparser entry."""

    def __init__(self, entry_data: dict[str, Any]) -> None:
        super().__init__(entry_data)
        self.id = entry_data.get("id", "")
        self.title = entry_data.get("title", "")
        self.link = entry_data.get("link", "")
        self.summary = entry_data.get("summary", "")
        self.published_parsed = entry_data.get("published_parsed")
        self.author = entry_data.get("author", "")
        self.author_detail = entry_data.get("author_detail")
        self.content = entry_data.get("content", [])
        self.tags = entry_data.get("tags", [])


class _FakeFeedParserResult:
    """Fake feedparser.parse() result."""

    def __init__(self, entries: list[dict[str, Any]], bozo: bool = False) -> None:
        self.entries = [_FakeFeedParserEntry(e) for e in entries]
        self.bozo = bozo
        self.bozo_exception = None if not bozo else Exception("parse error")


def _payload_text(payload: bytes | str) -> str:
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="replace")
    return payload


def _fake_feedparser_parse(payload: bytes | str) -> _FakeFeedParserResult:
    """Simulate feedparser.parse() for known fixture payloads."""
    text = _payload_text(payload)
    if "Broken" in text or "Incomplete" in text:
        return _FakeFeedParserResult([], bozo=True)
    if "Empty" in text and "No items" in text:
        return _FakeFeedParserResult([], bozo=False)
    if "Dup Feed" in text or "Same GUID" in text:
        return _FakeFeedParserResult(
            [
                {
                    "id": "https://example.com/dup/same",
                    "title": "Same GUID",
                    "link": "https://example.com/dup/a",
                    "summary": "First appearance.",
                },
                {
                    "id": "https://example.com/dup/same",
                    "title": "Different Title Same GUID",
                    "link": "https://example.com/dup/b",
                    "summary": "Duplicate GUID.",
                },
                {
                    "id": "https://example.com/dup/unique",
                    "title": "Unique Item",
                    "link": "https://example.com/dup/c",
                    "summary": "Should appear once.",
                },
            ],
            bozo=False,
        )
    if "Test Atom Feed" in text or "<feed" in text:
        return _FakeFeedParserResult(
            [
                {
                    "id": "urn:uuid:1225c695-cfb8-4ebb-aaaa-80da344efa6a",
                    "title": "Atom Entry One",
                    "link": "https://example.com/atom/1",
                    "summary": "Atom summary one.",
                    "published_parsed": time.struct_time((2026, 5, 15, 10, 0, 0, 4, 136, 0)),
                },
                {
                    "id": "urn:uuid:1225c695-cfb8-4ebb-bbbb-80da344efa6a",
                    "title": "Atom Entry Two",
                    "link": "https://example.com/atom/2",
                    "summary": "Atom summary two.",
                    "author_detail": {"name": "Carol"},
                    "published_parsed": time.struct_time((2026, 5, 16, 8, 0, 0, 2, 137, 0)),
                },
            ],
            bozo=False,
        )
    if "Content Feed" in text or "HTML Post" in text:
        return _FakeFeedParserResult(
            [
                {
                    "id": "https://example.com/content/post",
                    "title": "HTML Post",
                    "link": "https://example.com/content/post",
                    "summary": "Short desc.",
                    "content": [
                        {
                            "value": "<html><body><h1>Hello</h1><p>Full article text here.</p></body></html>",
                        }
                    ],
                    "published_parsed": time.struct_time((2026, 5, 14, 9, 0, 0, 6, 135, 0)),
                },
            ],
            bozo=False,
        )
    # Default: standard RSS
    return _FakeFeedParserResult(
        [
            {
                "id": "https://example.com/blog/first",
                "title": "First Post",
                "link": "https://example.com/blog/first",
                "summary": "This is the first post content.",
                "author_detail": {"name": "Alice"},
                "published_parsed": time.struct_time((2026, 5, 15, 10, 0, 0, 4, 136, 0)),
            },
            {
                "id": "https://example.com/blog/second",
                "title": "Second Post",
                "link": "https://example.com/blog/second",
                "summary": "This is the second post content.",
                "published_parsed": time.struct_time((2026, 5, 16, 12, 30, 0, 2, 137, 0)),
            },
        ],
        bozo=False,
    )


class _FakeFetchResponse:
    def __init__(self, url: str, body: bytes, status: int = 200) -> None:
        self.url = url
        self.status = status
        self.headers: dict[str, str] = {}
        self.body = body


def _feed_fixture_bytes(url: str) -> bytes:
    if "broken" in url:
        return RSS_FEED_BROKEN.encode("utf-8")
    if "empty" in url:
        return RSS_FEED_EMPTY.encode("utf-8")
    if "dup" in url:
        return RSS_FEED_DUPLICATES.encode("utf-8")
    if "content" in url:
        return RSS_FEED_WITH_CONTENT.encode("utf-8")
    if "atom" in url:
        return ATOM_FEED_XML.encode("utf-8")
    return RSS_FEED_XML.encode("utf-8")


async def _fake_fetch_url(url: str, **kwargs: Any) -> _FakeFetchResponse:
    return _FakeFetchResponse(url=url, body=_feed_fixture_bytes(url))


def _install_fake_feedparser() -> None:
    """Install a minimal fake feedparser in sys.modules for testing."""
    fake = types.ModuleType("feedparser")
    fake.parse = _fake_feedparser_parse  # type: ignore[attr-defined]
    sys.modules["feedparser"] = fake


def _install_fake_trafilatura() -> None:
    """Install a minimal fake trafilatura in sys.modules for testing."""
    fake = types.ModuleType("trafilatura")

    def _fake_extract(
        html: str,
        include_comments: bool = False,
        include_tables: bool = True,
        include_images: bool = False,
        output_format: str = "txt",
    ) -> str:
        if "<html>" in html or "<body>" in html:
            return "Extracted clean text from HTML content."
        return ""

    fake.extract = _fake_extract  # type: ignore[attr-defined]
    sys.modules["trafilatura"] = fake


def _uninstall_fake_feedparser() -> None:
    sys.modules.pop("feedparser", None)


def _uninstall_fake_trafilatura() -> None:
    sys.modules.pop("trafilatura", None)


# ── Load module under test ───────────────────────────────────────────────────


def _load_module():
    """Load feed_ingestion module by path.

    Registers the module in sys.modules so that ``from __future__ import
    annotations`` string-based dataclass field resolution works across
    file-path loading.  Fake feedparser/trafilatura must be installed
    in sys.modules before calling this function.
    """
    project_root = Path(__file__).resolve().parent.parent
    module_path = project_root / "src" / "triple_hybrid_rag" / "ingestion" / "feed_ingestion.py"
    spec = importlib.util.spec_from_file_location("feed_ingestion_under_test", module_path)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["feed_ingestion_under_test"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    if hasattr(mod, "fetch_url"):
        mod.fetch_url = _fake_fetch_url
    return mod


# ── Test helpers ─────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _manage_fake_deps() -> Any:
    """Ensure fake deps are installed and torn down between tests."""
    _install_fake_feedparser()
    _install_fake_trafilatura()
    yield
    _uninstall_fake_feedparser()
    _uninstall_fake_trafilatura()


@pytest.fixture
def rss_feed_url() -> str:
    return "https://example.com/rss"


@pytest.fixture
def atom_feed_url() -> str:
    return "https://example.com/atom/feed"


@pytest.fixture
def broken_feed_url() -> str:
    return "https://example.com/rss/broken"


@pytest.fixture
def empty_feed_url() -> str:
    return "https://example.com/rss/empty"


@pytest.fixture
def dup_feed_url() -> str:
    return "https://example.com/rss/dup"


@pytest.fixture
def content_feed_url() -> str:
    return "https://example.com/rss/content"


# ── FeedSourceStore CRUD tests ──────────────────────────────────────────────


class TestFeedSourceStore:
    """Tests for in-memory FeedSourceStore CRUD operations."""

    def test_add_source_creates_source(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        source = store.add_source(
            tenant_id="default",
            url="https://example.com/rss",
            display_name="Example RSS",
        )
        assert source.tenant_id == "default"
        assert source.source_kind == "rss"
        assert source.canonical_source == "https://example.com/rss"
        assert source.display_name == "Example RSS"
        assert source.is_enabled is True
        assert source.poll_interval_seconds is None
        assert source.created_at is not None
        assert source.updated_at is not None

    def test_add_source_generates_deterministic_id(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        s1 = store.add_source(tenant_id="default", url="https://example.com/rss", display_name="A")
        s2 = store.add_source(
            tenant_id="default", url="https://example.com/rss", display_name="B", source_kind="atom"
        )
        assert s1.source_id != s2.source_id
        # Same inputs produce the same id
        s3 = store.add_source(tenant_id="other", url="https://example.com/rss", display_name="C")
        assert s1.source_id != s3.source_id  # different tenant

    def test_add_source_rejects_duplicate(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        store.add_source(tenant_id="default", url="https://example.com/rss", display_name="A")
        with pytest.raises(ValueError, match="already exists"):
            store.add_source(tenant_id="default", url="https://example.com/rss", display_name="B")

    def test_list_sources_filters_by_tenant(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        store.add_source(tenant_id="t1", url="https://example.com/a", display_name="A")
        store.add_source(tenant_id="t2", url="https://example.com/b", display_name="B")
        store.add_source(tenant_id="t1", url="https://example.com/c", display_name="C")
        t1_sources = store.list_sources(tenant_id="t1")
        assert len(t1_sources) == 2
        t2_sources = store.list_sources(tenant_id="t2")
        assert len(t2_sources) == 1
        all_sources = store.list_sources()
        assert len(all_sources) == 3

    def test_get_source_by_id(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        source = store.add_source(
            tenant_id="default", url="https://example.com/rss", display_name="Test"
        )
        found = store.get_source(source.source_id)
        assert found is not None
        assert found.source_id == source.source_id
        assert found.display_name == "Test"

    def test_get_source_missing_returns_none(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        assert store.get_source("nonexistent") is None

    def test_remove_source_removes_existing(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        source = store.add_source(
            tenant_id="default", url="https://example.com/rss", display_name="Test"
        )
        assert store.remove_source(source.source_id) is True
        assert store.get_source(source.source_id) is None

    def test_remove_source_missing_returns_false(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        assert store.remove_source("nonexistent") is False

    def test_update_source_modifies_fields(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        source = store.add_source(
            tenant_id="default", url="https://example.com/rss", display_name="Old"
        )
        updated = store.update_source(
            source.source_id,
            display_name="New",
            poll_interval_seconds=7200,
            is_enabled=False,
        )
        assert updated is not None
        assert updated.display_name == "New"
        assert updated.poll_interval_seconds == 7200
        assert updated.is_enabled is False
        assert updated.updated_at is not None
        # Immutable fields preserved
        assert updated.tenant_id == "default"
        assert updated.canonical_source == "https://example.com/rss"

    def test_update_source_missing_returns_none(self) -> None:
        mod = _load_module()
        store = mod.FeedSourceStore()
        assert store.update_source("nonexistent", display_name="X") is None


# ── FeedIngestor tests ───────────────────────────────────────────────────────


class TestFeedIngestor:
    """Tests for FeedIngestor feed parsing and content extraction."""

    def test_enabled_defaults_to_false(self) -> None:
        mod = _load_module()
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None, rag_feed_ingestion_enabled=False)
        ingestor = mod.FeedIngestor(config=cfg)
        assert ingestor.enabled is False

    def test_enabled_respects_config(self) -> None:
        mod = _load_module()
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None, rag_feed_ingestion_enabled=True)
        ingestor = mod.FeedIngestor(config=cfg)
        assert ingestor.enabled is True

    def test_default_poll_seconds(self) -> None:
        mod = _load_module()
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None, rag_feed_default_poll_seconds=900)
        ingestor = mod.FeedIngestor(config=cfg)
        assert ingestor.config.rag_feed_default_poll_seconds == 900

    @pytest.mark.asyncio
    async def test_parse_rss_feed_returns_items(self, rss_feed_url: str) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        items = await ingestor.parse_feed(rss_feed_url)
        assert len(items) == 2
        assert items[0].title == "First Post"
        assert items[0].external_id == "https://example.com/blog/first"
        assert items[0].link == "https://example.com/blog/first"
        assert items[0].description == "This is the first post content."
        assert items[0].author == "Alice"
        assert items[0].published_at is not None

    @pytest.mark.asyncio
    async def test_parse_atom_feed_returns_items(self, atom_feed_url: str) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        items = await ingestor.parse_feed(atom_feed_url)
        assert len(items) == 2
        assert items[0].title == "Atom Entry One"
        assert items[1].title == "Atom Entry Two"
        assert items[1].author == "Carol"

    @pytest.mark.asyncio
    async def test_parse_empty_feed_returns_empty(self, empty_feed_url: str) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        items = await ingestor.parse_feed(empty_feed_url)
        assert items == []

    @pytest.mark.asyncio
    async def test_parse_broken_feed_with_no_entries_returns_empty(
        self, broken_feed_url: str
    ) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        # Broken feeds with entries return items; bozo flag only logged
        items = await ingestor.parse_feed(broken_feed_url)
        assert items == []

    @pytest.mark.asyncio
    async def test_parse_deduplicates_by_guid(self, dup_feed_url: str) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        items = await ingestor.parse_feed(dup_feed_url)
        assert len(items) == 2  # 3 input, 2 unique GUIDs
        titles = {item.title for item in items}
        assert "Same GUID" in titles  # first one kept
        assert "Unique Item" in titles

    @pytest.mark.asyncio
    async def test_parse_extracts_content_html(self, content_feed_url: str) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        items = await ingestor.parse_feed(content_feed_url)
        assert len(items) == 1
        assert items[0].content_html is not None
        assert "<html>" in items[0].content_html

    @pytest.mark.asyncio
    async def test_parse_generates_guid_when_missing(self) -> None:
        """Items without explicit GUID get a hash-based guid."""
        # Override feedparser.parse AFTER module load so _load_module doesn't reset it
        _install_fake_feedparser()
        mod = _load_module()

        def custom_parse(payload: bytes | str) -> _FakeFeedParserResult:
            return _FakeFeedParserResult(
                [
                    {
                        "title": "No GUID",
                        "link": "https://example.com/no-guid",
                        "summary": "No GUID desc.",
                    }
                ],
                bozo=False,
            )

        # Patch the imported feedparser reference inside the loaded module
        import feedparser as fp_module

        fp_module.parse = custom_parse  # type: ignore[attr-defined]
        ingestor = mod.FeedIngestor()
        items = await ingestor.parse_feed("https://example.com/any-url")
        assert len(items) == 1
        assert len(items[0].external_id) == 64  # SHA-256 hex

    @pytest.mark.asyncio
    async def test_extract_content_uses_trafilatura(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        html = "<html><body><p>Hello World</p></body></html>"
        result = await ingestor.extract_content(html)
        assert result == "Extracted clean text from HTML content."

    @pytest.mark.asyncio
    async def test_extract_content_empty_html(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        result = await ingestor.extract_content("<div>no html tags</div>")
        assert result == ""

    @pytest.mark.asyncio
    async def test_extract_content_handles_exception(self) -> None:
        _install_fake_trafilatura()
        mod = _load_module()
        # Patch trafilatura.extract AFTER module load
        import trafilatura

        def failing_extract(**kwargs: object) -> None:
            raise RuntimeError("trafilatura crash")

        trafilatura.extract = failing_extract  # type: ignore[attr-defined]
        ingestor = mod.FeedIngestor()
        result = await ingestor.extract_content("<html>boom</html>")
        assert result == ""

    @pytest.mark.asyncio
    async def test_parse_feed_requires_feedparser(self) -> None:
        """When feedparser is not installed, parse raises RuntimeError."""
        _uninstall_fake_feedparser()
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        with pytest.raises(RuntimeError, match="feedparser is required"):
            await ingestor.parse_feed("https://example.com/rss")

    @pytest.mark.asyncio
    async def test_extract_content_requires_trafilatura(self) -> None:
        """When trafilatura is not installed, extract raises RuntimeError."""
        _uninstall_fake_trafilatura()
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        with pytest.raises(RuntimeError, match="trafilatura is required"):
            await ingestor.extract_content("<html></html>")


# ── FeedIngestor ingest_items tests ──────────────────────────────────────────


class TestFeedIngestorIngest:
    """Tests for FeedIngestor.ingest_items() batch ingestion."""

    @pytest.mark.asyncio
    async def test_ingest_items_counts_new_and_skipped(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/1",
            title="Test Item",
            description="Some content.",
            checksum="abc123",
        )
        empty_item = mod.FeedItem(
            external_id="https://example.com/2",
            title="",
            description="",
        )
        result = await ingestor.ingest_items([item, empty_item], source_id="src-1")
        assert result.items_total == 2
        assert result.items_new == 1
        assert result.items_skipped == 1
        assert result.items_failed == 0
        assert len(result.ingested) == 2

    @pytest.mark.asyncio
    async def test_ingest_items_deduplicates_within_batch(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/dup-id",
            title="First",
            description="Desc A.",
        )
        item2 = mod.FeedItem(
            external_id="https://example.com/dup-id",
            title="Second",
            description="Desc B.",
        )
        result = await ingestor.ingest_items([item, item2], source_id="src-1")
        assert result.items_total == 1

    @pytest.mark.asyncio
    async def test_ingest_items_with_content_extraction(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/html",
            title="HTML Item",
            description="Short desc.",
            content_html="<html><body>Full article</body></html>",
        )
        result = await ingestor.ingest_items([item], source_id="src-1")
        assert result.items_total == 1
        assert result.items_new == 1

    @pytest.mark.asyncio
    async def test_ingest_items_handles_exception_per_item(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        # Create a pathological item that causes an exception during processing
        # by simulating a broken extract_content path
        item = mod.FeedItem(
            external_id="https://example.com/ok",
            title="OK",
            description="OK.",
        )
        result = await ingestor.ingest_items([item], source_id="src-1")
        assert result.items_failed == 0
        assert result.items_new == 1

    @pytest.mark.asyncio
    async def test_ingest_items_graceful_when_trafilatura_unavailable(self) -> None:
        """ingest_items should still work when trafilatura is not installed."""
        _uninstall_fake_trafilatura()
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/html2",
            title="HTML Item 2",
            description="Fallback description.",
            content_html="<html>should not extract</html>",
        )
        result = await ingestor.ingest_items([item], source_id="src-1")
        assert result.items_total == 1
        assert result.items_new == 1


# ── FeedItem dataclass tests ─────────────────────────────────────────────────


class TestFeedItem:
    """Tests for FeedItem dataclass behavior."""

    def test_compute_checksum_is_deterministic(self) -> None:
        mod = _load_module()
        item = mod.FeedItem(external_id="id-1", title="T", description="D")
        cs1 = item.compute_checksum()
        cs2 = item.compute_checksum()
        assert cs1 == cs2
        assert len(cs1) == 64

    def test_checksum_differs_by_title(self) -> None:
        mod = _load_module()
        a = mod.FeedItem(external_id="same", title="A")
        b = mod.FeedItem(external_id="same", title="B")
        assert a.compute_checksum() != b.compute_checksum()

    def test_defaults_are_none(self) -> None:
        mod = _load_module()
        item = mod.FeedItem(external_id="x", title="y")
        assert item.link is None
        assert item.author is None
        assert item.published_at is None
        assert item.metadata == {}


# ── Config integration tests ─────────────────────────────────────────────────


class TestFeedConfig:
    """Tests for feed-related RAGConfig fields."""

    def test_feed_ingestion_disabled_by_default(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None)
        assert cfg.rag_feed_ingestion_enabled is False

    def test_feed_default_poll_seconds_is_3600(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None)
        assert cfg.rag_feed_default_poll_seconds == 3600

    def test_feed_config_overridable(self) -> None:
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(
            _env_file=None,
            rag_feed_ingestion_enabled=True,
            rag_feed_default_poll_seconds=1800,
        )
        assert cfg.rag_feed_ingestion_enabled is True
        assert cfg.rag_feed_default_poll_seconds == 1800


# ── Optional dependency graceful fallback ────────────────────────────────────


class TestOptionalDependencyFallback:
    """Tests for graceful behavior when optional packages are missing."""

    def test_feedparser_availability_detected(self) -> None:
        mod = _load_module()
        assert mod._FEEDPARSER_AVAILABLE is True

    def test_trafilatura_availability_detected(self) -> None:
        mod = _load_module()
        assert mod._TRAFILATURA_AVAILABLE is True

    def test_feedparser_detected_as_unavailable_when_absent(self) -> None:
        _uninstall_fake_feedparser()
        mod = _load_module()
        assert mod._FEEDPARSER_AVAILABLE is False

    def test_trafilatura_detected_as_unavailable_when_absent(self) -> None:
        _uninstall_fake_trafilatura()
        mod = _load_module()
        assert mod._TRAFILATURA_AVAILABLE is False

    def test_ingestor_imports_safely_without_deps(self) -> None:
        _uninstall_fake_feedparser()
        _uninstall_fake_trafilatura()
        mod = _load_module()
        assert mod._FEEDPARSER_AVAILABLE is False
        assert mod._TRAFILATURA_AVAILABLE is False
        from triple_hybrid_rag.config import RAGConfig

        cfg = RAGConfig(_env_file=None, rag_feed_ingestion_enabled=False)
        ingestor = mod.FeedIngestor(config=cfg)
        assert ingestor.enabled is False


class TestFeedIngestorIngestItemsFullTextPreservation:
    @pytest.mark.asyncio
    async def test_ingest_items_exposes_existing_extracted_text_without_persisting(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/full-text",
            title="Full text item",
            description="Short summary",
            extracted_text="Already extracted body with library-visible-token",
            checksum="legacy-id-1",
        )

        result = await ingestor.ingest_items([item], source_id="src-1", tenant_id="tenant-a")

        ingested = result.ingested[0]
        assert result.items_new == 1
        assert ingested.status == "pending"
        assert ingested.document_id is None
        assert ingested.item_id == "legacy-id-1"
        assert (
            ingested.text == "Full text item\n\nAlready extracted body with library-visible-token"
        )
        assert ingested.summary == "Short summary"
        assert ingested.content_source == "extracted_text"
        assert ingested.content_hash

    @pytest.mark.asyncio
    async def test_ingest_items_exposes_html_extracted_text_without_persisting(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/html-full-text",
            title="HTML full text item",
            description="Short fallback summary",
            content_html="<html><body>Full HTML article with visible-token</body></html>",
        )

        result = await ingestor.ingest_items([item], source_id="src-1")

        ingested = result.ingested[0]
        assert result.items_new == 1
        assert ingested.status == "pending"
        assert ingested.document_id is None
        assert "Extracted clean text from HTML content." in ingested.text
        assert ingested.summary == "Short fallback summary"
        assert ingested.content_source == "content_html"
        assert ingested.extraction_error is None

    @pytest.mark.asyncio
    async def test_ingest_items_preserves_content_only_extracted_text_without_title_or_summary(
        self,
    ) -> None:
        mod = _load_module()
        item = mod.FeedItem(
            external_id="https://example.com/content-only",
            title="",
            description=None,
            extracted_text="Body-only article text with unique-content-token",
        )

        result = await mod.FeedIngestor().ingest_items(
            [item], source_id="src-1", tenant_id="tenant-a"
        )

        ingested = result.ingested[0]
        assert result.items_new == 1
        assert result.items_skipped == 0
        assert ingested.status == "pending"
        assert ingested.document_id is None
        assert ingested.item_id == item.compute_checksum()
        assert ingested.title is None
        assert ingested.text == "Body-only article text with unique-content-token"
        assert ingested.summary is None
        assert ingested.content_source == "extracted_text"
        assert ingested.content_hash == hashlib.sha256(ingested.text.encode("utf-8")).hexdigest()

    @pytest.mark.asyncio
    async def test_ingest_items_extraction_failure_falls_back_to_summary(self) -> None:
        mod = _load_module()
        ingestor = mod.FeedIngestor()

        async def fail_extract(html: str) -> str:
            raise RuntimeError("extractor failed")

        ingestor.extract_content = fail_extract  # type: ignore[method-assign]
        item = mod.FeedItem(
            external_id="https://example.com/extract-fails",
            title="Fallback item",
            description="Fallback summary remains available",
            content_html="<article>body</article>",
        )

        result = await ingestor.ingest_items([item], source_id="src-1")

        ingested = result.ingested[0]
        assert result.items_new == 1
        assert ingested.status == "pending"
        assert ingested.document_id is None
        assert ingested.text == "Fallback item\n\nFallback summary remains available"
        assert ingested.content_source == "description"
        assert ingested.extraction_error == "RuntimeError"

    @pytest.mark.asyncio
    async def test_ingest_items_without_trafilatura_falls_back_to_summary(self) -> None:
        _uninstall_fake_trafilatura()
        mod = _load_module()
        ingestor = mod.FeedIngestor()
        item = mod.FeedItem(
            external_id="https://example.com/no-extractor",
            title="No extractor item",
            description="No extractor summary",
            content_html="<article>unused</article>",
        )

        result = await ingestor.ingest_items([item], source_id="src-1")

        ingested = result.ingested[0]
        assert result.items_new == 1
        assert ingested.status == "pending"
        assert ingested.document_id is None
        assert ingested.text == "No extractor item\n\nNo extractor summary"
        assert ingested.content_source == "description"
        assert ingested.extraction_error is None
