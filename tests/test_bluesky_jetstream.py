# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false, reportUnusedParameter=false, reportPrivateUsage=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false, reportUnannotatedClassAttribute=false, reportUnknownLambdaType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Tests for Bluesky Jetstream WebSocket consumer.

Uses fake WebSocket messages and injected fake modules so no network
calls or installed optional dependencies are required.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

# ── Fixture Jetstream JSON messages ──────────────────────────────────────────

JETSTREAM_COMMIT_CREATE_POST = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:abc123",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "Just deployed a new RAG system with vector embeddings!",
                "createdAt": "2026-05-15T10:00:00Z",
                "langs": ["en"],
            },
        },
    }
)

JETSTREAM_COMMIT_CREATE_POST_TOPIC_MATCH = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:def456",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "Looking for the best embeddings model for my RAG pipeline",
                "createdAt": "2026-05-15T11:00:00Z",
                "langs": ["en"],
            },
        },
    }
)

JETSTREAM_COMMIT_CREATE_POST_NO_MATCH = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:ghi789",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "Beautiful sunset at the beach today",
                "createdAt": "2026-05-15T12:00:00Z",
                "langs": ["en"],
            },
        },
    }
)

JETSTREAM_COMMIT_UPDATE_POST = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:jkl012",
            "operation": "update",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "Updated: my RAG pipeline now uses HyDE too",
                "createdAt": "2026-05-15T13:00:00Z",
                "langs": ["en"],
            },
        },
    }
)

JETSTREAM_COMMIT_DELETE_POST = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:mno345",
            "operation": "delete",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "This will be deleted",
                "createdAt": "2026-05-15T14:00:00Z",
            },
        },
    }
)

JETSTREAM_COMMIT_NON_POST = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:pqr678",
            "operation": "create",
            "collection": "app.bsky.feed.like",
            "record": {
                "subject": {"uri": "at://did:plc:abc123/..."},
                "createdAt": "2026-05-15T15:00:00Z",
            },
        },
    }
)

JETSTREAM_COMMIT_EMPTY_TEXT = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:stu901",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "   ",
                "createdAt": "2026-05-15T16:00:00Z",
            },
        },
    }
)

JETSTREAM_COMMIT_NO_RECORD = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:vwx234",
            "operation": "create",
            "collection": "app.bsky.feed.post",
        },
    }
)

JETSTREAM_IDENTITY_EVENT = json.dumps(
    {
        "kind": "identity",
        "did": "did:plc:abc123",
        "handle": "user.bsky.social",
    }
)

JETSTREAM_ACCOUNT_EVENT = json.dumps(
    {
        "kind": "account",
        "did": "did:plc:abc123",
        "active": True,
    }
)

JETSTREAM_MALFORMED_JSON = "this is not valid json {{{"

JETSTREAM_COMMIT_NO_COMMIT_FIELD = json.dumps(
    {
        "kind": "commit",
        "time_us": 1700000000000,
    }
)

JETSTREAM_POST_WITH_HASHTAGS = json.dumps(
    {
        "kind": "commit",
        "commit": {
            "did": "did:plc:tag001",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "record": {
                "text": "#RAG #vector #embeddings check out my new pipeline with @someuser",
                "createdAt": "2026-05-15T17:00:00Z",
                "langs": ["en"],
            },
        },
    }
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_module() -> Any:
    module_path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "triple_hybrid_rag"
        / "web"
        / "bluesky_jetstream.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.web.bluesky_jetstream",
        str(module_path),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod.__name__] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _install_bluesky_module(monkeypatch: Any) -> Any:
    mod = _load_module()
    monkeypatch.setitem(sys.modules, "triple_hybrid_rag.web.bluesky_jetstream", mod)
    monkeypatch.setattr(mod, "_WEBSOCKETS_AVAILABLE", True, raising=False)
    return mod


# ── SSRF-safe endpoint validation tests ──────────────────────────────────────


def test_validate_ws_endpoint_accepts_wss(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._validate_ws_endpoint("wss://jetstream1.us-east.bsky.network/subscribe")
    assert result.startswith("wss://")


def test_validate_ws_endpoint_rejects_http(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    with pytest.raises(ValueError, match="wss or ws"):
        mod._validate_ws_endpoint("http://evil.com/ws")


def test_validate_ws_endpoint_rejects_localhost(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    with pytest.raises(ValueError, match="blocked by SSRF"):
        mod._validate_ws_endpoint("ws://localhost:8080")


def test_validate_ws_endpoint_rejects_metadata_ip(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    with pytest.raises(ValueError, match="blocked by SSRF"):
        mod._validate_ws_endpoint("ws://169.254.169.254/ws")


def test_validate_ws_endpoint_rejects_loopback_ip(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    with pytest.raises(ValueError, match="blocked"):
        mod._validate_ws_endpoint("ws://127.0.0.1/ws")


def test_validate_ws_endpoint_normalizes_path(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._validate_ws_endpoint("wss://example.com")
    assert result == "wss://example.com/"
    result2 = mod._validate_ws_endpoint("wss://example.com/subscribe")
    assert result2 == "wss://example.com/subscribe"


# ── Topic matching tests ─────────────────────────────────────────────────────


def test_matches_topics_with_match(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._matches_topics("I love RAG and vector embeddings", ("rag", "vector"))
    assert result == ("rag", "vector")


def test_matches_topics_partial_match(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._matches_topics("I love RAG systems", ("rag", "vector"))
    assert result == ("rag",)


def test_matches_topics_no_match(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._matches_topics("Beautiful day outside", ("rag", "vector"))
    assert result == ()


def test_matches_topics_empty_topics(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._matches_topics("Some text here", ())
    assert result == ()


def test_matches_topics_empty_text(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._matches_topics("", ("rag",))
    assert result == ()


def test_matches_topics_case_insensitive(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._matches_topics("RAG is great", ("rag",))
    assert result == ("rag",)


# ── Entity extraction tests ──────────────────────────────────────────────────


def test_extract_entities_hashtags(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._extract_entities("Check out #RAG #AI and #vector")
    assert "hashtag" in result
    assert "#rag" in result["hashtag"]
    assert "#ai" in result["hashtag"]


def test_extract_entities_mentions(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._extract_entities("Thanks @alice and @bob for the help")
    assert "mention" in result
    assert "@alice" in result["mention"]
    assert "@bob" in result["mention"]


def test_extract_entities_urls(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._extract_entities("Check this https://example.com/article")
    assert "url" in result


def test_extract_entities_product_keywords(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._extract_entities("Our new AI platform uses an advanced LLM model")
    assert "product" in result
    assert "ai" in result["product"]
    assert "platform" in result["product"]


def test_extract_entities_empty_text(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._extract_entities("")
    assert result == {}


# ── JetstreamRecord parsing tests ────────────────────────────────────────────


def test_jetstream_record_from_payload(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    record = mod.JetstreamRecord.from_payload(
        {
            "text": "Hello world",
            "createdAt": "2026-05-15T10:00:00Z",
            "langs": ["en"],
        }
    )
    assert record.text == "Hello world"
    assert record.created_at == "2026-05-15T10:00:00Z"
    assert record.langs == ("en",)


def test_jetstream_record_from_payload_minimal(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    record = mod.JetstreamRecord.from_payload({"text": "Minimal"})
    assert record.text == "Minimal"
    assert record.created_at is None
    assert record.langs == ()


def test_jetstream_record_from_payload_no_langs(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    record = mod.JetstreamRecord.from_payload({"text": "No langs", "langs": "not-a-list"})
    assert record.langs == ()


# ── JetstreamCommit parsing tests ────────────────────────────────────────────


def test_jetstream_commit_from_payload(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    commit = mod.JetstreamCommit.from_payload(
        {
            "did": "did:plc:abc123",
            "operation": "create",
            "collection": "app.bsky.feed.post",
            "record": {"text": "Hello world"},
        }
    )
    assert commit is not None
    assert commit.operation == "create"
    assert commit.collection == "app.bsky.feed.post"
    assert commit.record is not None
    assert commit.record.text == "Hello world"


def test_jetstream_commit_from_payload_none_on_non_dict(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    commit = mod.JetstreamCommit.from_payload("not-a-dict")
    assert commit is None


def test_jetstream_commit_from_payload_no_record(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    commit = mod.JetstreamCommit.from_payload(
        {
            "did": "did:plc:abc123",
            "operation": "create",
            "collection": "app.bsky.feed.post",
        }
    )
    assert commit is not None
    assert commit.record is None


# ── BlueskyPost checksum tests ───────────────────────────────────────────────


def test_bluesky_post_compute_checksum(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    post = mod.BlueskyPost(
        external_id="ex-1",
        did="did:plc:abc123",
        text="Hello world",
    )
    checksum = post.compute_checksum()
    assert isinstance(checksum, str)
    assert len(checksum) == 64
    post2 = mod.BlueskyPost(
        external_id="ex-1",
        did="did:plc:abc123",
        text="Hello world",
    )
    assert post.compute_checksum() == post2.compute_checksum()


def test_bluesky_post_checksum_different_text(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    post1 = mod.BlueskyPost(external_id="ex-1", did="did:plc:abc", text="Hello world")
    post2 = mod.BlueskyPost(external_id="ex-1", did="did:plc:abc", text="Different")
    assert post1.compute_checksum() != post2.compute_checksum()


# ── FakeWebSocket tests ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_fake_websocket_iteration(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    ws = mod.FakeWebSocket([JETSTREAM_COMMIT_CREATE_POST, JETSTREAM_IDENTITY_EVENT])
    messages: list[str] = []
    async for msg in ws:
        messages.append(msg)
    assert len(messages) == 2
    assert json.loads(messages[0])["kind"] == "commit"


@pytest.mark.asyncio
async def test_fake_websocket_empty(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    ws = mod.FakeWebSocket([])
    messages: list[str] = []
    async for msg in ws:
        messages.append(msg)
    assert len(messages) == 0


@pytest.mark.asyncio
async def test_fake_websocket_close(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    ws = mod.FakeWebSocket([])
    assert not ws.closed
    await ws.close()
    assert ws.closed


# ── Consumer connect/disconnect tests ────────────────────────────────────────


@pytest.mark.asyncio
async def test_consumer_connect_with_fake_ws(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([])

    consumer = mod.BlueskyJetstreamConsumer(
        endpoint="wss://jetstream1.us-east.bsky.network/subscribe",
        ws_factory=_fake_ws_factory,
    )
    await consumer.connect()
    assert consumer._running is True
    assert consumer._audit.connected_at is not None
    await consumer.disconnect()
    assert consumer._running is False
    assert consumer._audit.disconnected_at is not None


@pytest.mark.asyncio
async def test_consumer_connect_rejects_unsafe_endpoint(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.BlueskyJetstreamConsumer(
        endpoint="ws://localhost:8080/",
    )
    with pytest.raises(ValueError, match="blocked by SSRF"):
        await consumer.connect()


@pytest.mark.asyncio
async def test_consumer_disconnect_without_connect(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.BlueskyJetstreamConsumer()
    await consumer.disconnect()
    assert consumer._running is False


# ── Consumer consume tests ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_consumer_consume_yields_matching_posts(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket(
            [
                JETSTREAM_COMMIT_CREATE_POST,
                JETSTREAM_COMMIT_CREATE_POST_TOPIC_MATCH,
                JETSTREAM_COMMIT_CREATE_POST_NO_MATCH,
                JETSTREAM_IDENTITY_EVENT,
            ]
        )

    consumer = mod.BlueskyJetstreamConsumer(
        topics=("rag", "embeddings"),
        ws_factory=_fake_ws_factory,
    )
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 2
    assert posts[0].text == "Just deployed a new RAG system with vector embeddings!"
    assert "rag" in posts[0].matched_topics or "embeddings" in posts[0].matched_topics
    assert posts[1].text == "Looking for the best embeddings model for my RAG pipeline"
    assert posts[1].matched_topics


@pytest.mark.asyncio
async def test_consumer_consume_no_topics_yields_all_posts(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket(
            [
                JETSTREAM_COMMIT_CREATE_POST,
                JETSTREAM_COMMIT_CREATE_POST_TOPIC_MATCH,
                JETSTREAM_COMMIT_CREATE_POST_NO_MATCH,
            ]
        )

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 3


@pytest.mark.asyncio
async def test_consumer_skips_delete_operations(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_COMMIT_DELETE_POST])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_skips_non_post_collections(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_COMMIT_NON_POST])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_skips_empty_text_posts(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_COMMIT_EMPTY_TEXT])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_skips_no_record_commits(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_COMMIT_NO_RECORD])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_handles_identity_events(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_IDENTITY_EVENT])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_handles_account_events(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_ACCOUNT_EVENT])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_handles_malformed_json(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_MALFORMED_JSON])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0
    assert consumer._audit.errors == 1


@pytest.mark.asyncio
async def test_consumer_handles_missing_commit_field(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_COMMIT_NO_COMMIT_FIELD])

    consumer = mod.BlueskyJetstreamConsumer(ws_factory=_fake_ws_factory)
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 0


@pytest.mark.asyncio
async def test_consumer_processes_update_operations(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket([JETSTREAM_COMMIT_UPDATE_POST])

    consumer = mod.BlueskyJetstreamConsumer(
        topics=("rag",),
        ws_factory=_fake_ws_factory,
    )
    await consumer.connect()
    posts: list[Any] = []
    async for post in consumer.consume():
        posts.append(post)
    assert len(posts) == 1
    assert "HyDE" in posts[0].text


# ── Consumer audit tests ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_consumer_audit_counts_posts(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module

    async def _fake_ws_factory(endpoint: str) -> Any:
        return mod.FakeWebSocket(
            [
                JETSTREAM_COMMIT_CREATE_POST,
                JETSTREAM_COMMIT_CREATE_POST_TOPIC_MATCH,
                JETSTREAM_COMMIT_CREATE_POST_NO_MATCH,
                JETSTREAM_IDENTITY_EVENT,
                JETSTREAM_MALFORMED_JSON,
            ]
        )

    consumer = mod.BlueskyJetstreamConsumer(
        topics=("rag", "embeddings"),
        ws_factory=_fake_ws_factory,
    )
    await consumer.connect()
    async for _ in consumer.consume():
        pass
    audit = consumer.audit
    assert audit["posts_received"] == 3
    assert audit["posts_matched"] == 2
    assert audit["errors"] == 1


@pytest.mark.asyncio
async def test_consumer_audit_to_dict_timestamps(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    audit = mod.BlueskyJetstreamAudit()
    d = audit.to_dict()
    assert d["posts_received"] == 0
    assert d["posts_matched"] == 0
    assert d["errors"] == 0
    assert d["connected_at"] is None
    assert d["disconnected_at"] is None
    assert d["last_error"] is None


# ── Config flag tests ────────────────────────────────────────────────────────


def test_consumer_is_enabled_with_config(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(_env_file=None, rag_bluesky_jetstream_enabled=True)
    consumer = mod.BlueskyJetstreamConsumer(config=config)
    assert consumer.is_enabled is True


def test_consumer_is_enabled_no_config(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.BlueskyJetstreamConsumer()
    assert consumer.is_enabled is False


def test_consumer_is_disabled_by_default_config(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(_env_file=None)
    consumer = mod.BlueskyJetstreamConsumer(config=config)
    assert consumer.is_enabled is False


# ── build_jetstream_consumer factory tests ───────────────────────────────────


def test_build_jetstream_consumer_defaults(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.build_jetstream_consumer()
    assert consumer.endpoint == mod.JETSTREAM_DEFAULT_ENDPOINT
    assert consumer.topics == ()


def test_build_jetstream_consumer_with_topics(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.build_jetstream_consumer(topics=["rag", "  vector  ", "", "embeddings"])
    assert consumer.topics == ("rag", "vector", "embeddings")


def test_build_jetstream_consumer_with_config(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(_env_file=None, rag_bluesky_jetstream_enabled=True)
    consumer = mod.build_jetstream_consumer(config=config)
    assert consumer.is_enabled is True


# ── Optional dependency detection tests ──────────────────────────────────────


def test_check_package_available_true(monkeypatch: Any, _install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    monkeypatch.setitem(sys.modules, "websockets", types.ModuleType("websockets"))
    result = mod._check_package_available("websockets")
    assert result is True


def test_check_package_available_false(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    result = mod._check_package_available("nonexistent_package_xyz_123")
    assert result is False


def test_ensure_websockets_raises(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    original = mod._WEBSOCKETS_AVAILABLE
    try:
        mod._WEBSOCKETS_AVAILABLE = False
        with pytest.raises(RuntimeError, match="websockets"):
            mod._ensure_websockets()
    finally:
        mod._WEBSOCKETS_AVAILABLE = original


# ── validate_endpoint property test ──────────────────────────────────────────


def test_consumer_validated_endpoint_property(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.BlueskyJetstreamConsumer(
        endpoint="wss://jetstream1.us-east.bsky.network/subscribe",
    )
    assert "wss://" in consumer.validated_endpoint


def test_consumer_validated_endpoint_rejects_bad_url(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    consumer = mod.BlueskyJetstreamConsumer(endpoint="http://localhost:8080/")
    with pytest.raises(ValueError, match="wss or ws"):
        _ = consumer.validated_endpoint


# ── BlueskyPost dataclass tests ──────────────────────────────────────────────


def test_bluesky_post_all_fields(_install_bluesky_module: Any) -> None:
    mod = _install_bluesky_module
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    post = mod.BlueskyPost(
        external_id="ext-abc",
        did="did:plc:test",
        text="Test post about RAG",
        created_at="2026-05-15T10:00:00Z",
        langs=("en", "ja"),
        matched_topics=("rag",),
        ingested_at=now,
    )
    assert post.external_id == "ext-abc"
    assert post.did == "did:plc:test"
    assert post.text == "Test post about RAG"
    assert post.created_at == "2026-05-15T10:00:00Z"
    assert post.langs == ("en", "ja")
    assert post.matched_topics == ("rag",)
    assert post.ingested_at == now


# ── RAGConfig defaults tests ─────────────────────────────────────────────────


def test_config_rag_bluesky_jetstream_enabled_default() -> None:
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(_env_file=None)
    assert config.rag_bluesky_jetstream_enabled is False


def test_config_rag_bluesky_topics_default() -> None:
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(_env_file=None)
    assert config.rag_bluesky_topics == []


def test_config_rag_bluesky_jetstream_endpoint_default() -> None:
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(_env_file=None)
    assert "jetstream" in config.rag_bluesky_jetstream_endpoint


def test_config_rag_bluesky_jetstream_enabled_override() -> None:
    from triple_hybrid_rag.config import RAGConfig

    config = RAGConfig(
        _env_file=None,
        rag_bluesky_jetstream_enabled=True,
        rag_bluesky_topics=["rag", "vector"],
        rag_bluesky_jetstream_endpoint="wss://custom.example.com/sub",
    )
    assert config.rag_bluesky_jetstream_enabled is True
    assert config.rag_bluesky_topics == ["rag", "vector"]
    assert config.rag_bluesky_jetstream_endpoint == "wss://custom.example.com/sub"


def test_subscription_endpoint_adds_official_filters_and_cursor(
    _install_bluesky_module: Any,
) -> None:
    mod = _install_bluesky_module
    endpoint = mod._subscription_endpoint(
        "wss://jetstream.us-east.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents",
        collections=("app.bsky.feed.post",),
        kinds=("commit",),
        cursor="12345",
    )
    assert "collections=app.bsky.feed.post" in endpoint
    assert "kinds=commit" in endpoint
    assert "cursor=12345" in endpoint


@pytest.mark.asyncio
async def test_consumer_connect_blocks_disabled_config_before_ws_factory(
    _install_bluesky_module: Any,
) -> None:
    mod = _install_bluesky_module
    from triple_hybrid_rag.config import RAGConfig

    ws_factory = AsyncMock(return_value=mod.FakeWebSocket([]))
    consumer = mod.BlueskyJetstreamConsumer(
        config=RAGConfig(_env_file=None, rag_bluesky_jetstream_enabled=False),
        ws_factory=ws_factory,
    )

    with pytest.raises(RuntimeError, match="disabled by configuration"):
        await consumer.connect()
    ws_factory.assert_not_awaited()


@pytest.mark.asyncio
async def test_consumer_parses_official_v2_payload_uri_revision_and_cursor(
    _install_bluesky_module: Any,
) -> None:
    mod = _install_bluesky_module
    from triple_hybrid_rag.config import RAGConfig

    message = json.dumps(
        {
            "$type": "message",
            "cursor": "24664288881",
            "payload": {
                "$type": "network.bsky.jetstream.subscribeEvents#commit",
                "did": "did:plc:7e6kocyzb77xkncplrkoojej",
                "seq": 24664288881,
                "time": "2026-08-13T06:47:43.959305Z",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "3msx2efqdxs27",
                "rev": "3msx2efqjtc27",
                "cid": "bafyreigwnxqttkhzha2ig4io6wwht3qiugtor4ruglceyfdbnyq53a55fe",
                "record": {
                    "$type": "app.bsky.feed.post",
                    "text": "RAG embeddings over Jetstream",
                    "createdAt": "2026-08-13T06:47:44.859Z",
                    "langs": ["en"],
                },
            },
        }
    )

    async def _fake_ws_factory(endpoint: str) -> Any:
        assert "collections=app.bsky.feed.post" in endpoint
        assert "kinds=commit" in endpoint
        assert "cursor=24664288880" in endpoint
        return mod.FakeWebSocket([message])

    consumer = mod.BlueskyJetstreamConsumer(
        topics=("rag",),
        config=RAGConfig(_env_file=None, rag_bluesky_jetstream_enabled=True),
        ws_factory=_fake_ws_factory,
        cursor="24664288880",
    )
    await consumer.connect()
    posts = [post async for post in consumer.consume()]

    assert len(posts) == 1
    assert posts[0].external_id == (
        "at://did:plc:7e6kocyzb77xkncplrkoojej/app.bsky.feed.post/3msx2efqdxs27"
    )
    assert posts[0].source_uri == posts[0].external_id
    assert posts[0].content_revision == "3msx2efqjtc27"
    assert posts[0].cursor == "24664288881"
