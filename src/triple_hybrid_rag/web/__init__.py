"""Web data adapters for external APIs and real-time data sources.

This package provides optional web page fetching for JS-rendered pages using
Playwright, with content extraction via readability-lxml and trafilatura fallback,
plus Bluesky Jetstream real-time social media firehose ingestion.
All external dependencies are detected lazily and optional.
"""

from triple_hybrid_rag.web.bluesky_jetstream import (
    BlueskyJetstreamConsumer,
    BlueskyPost,
)
from triple_hybrid_rag.web.fetcher import WebPageFetcher, WebPageResult

__all__ = [
    "BlueskyJetstreamConsumer",
    "BlueskyPost",
    "WebPageFetcher",
    "WebPageResult",
]
