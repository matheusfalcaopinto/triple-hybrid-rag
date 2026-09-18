# pyright: reportMissingTypeStubs=false, reportMissingImports=false, reportPrivateUsage=false, reportExplicitAny=false, reportAny=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false, reportUnknownVariableType=false
"""Bluesky Jetstream real-time social media firehose consumer.

This module consumes the Bluesky Jetstream WebSocket firehose at
``wss://jetstream1.us-east.bsky.network/subscribe``, parses commit/create
messages with text records, applies topic/keyword filtering, performs
lightweight entity extraction, and yields ingestible documents.

The ``websockets`` package is optional and detected lazily, keeping the
module import-safe when the dependency is not installed.  The WebSocket
endpoint URL is validated with SSRF-safe checks before any connection.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import ipaddress
import json
import logging
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from triple_hybrid_rag.config import RAGConfig

logger = logging.getLogger(__name__)

JETSTREAM_DEFAULT_ENDPOINT = (
    "wss://jetstream.us-east.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents"
)
JETSTREAM_BLOCKED_HOSTS = {
    "localhost",
    "metadata",
    "metadata.google.internal",
    "169.254.169.254",
    "instance-data",
}


def _check_package_available(package_name: str) -> bool:
    try:
        spec = importlib.util.find_spec(package_name)
        return spec is not None
    except (ModuleNotFoundError, ValueError):
        return package_name in sys.modules


_WEBSOCKETS_AVAILABLE = _check_package_available("websockets")


def _ensure_websockets() -> None:
    if not _WEBSOCKETS_AVAILABLE:
        raise RuntimeError(
            "websockets is required for Bluesky Jetstream. Install with: pip install websockets"
        )


# ── Data types ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class JetstreamRecord:
    text: str
    created_at: str | None = None
    langs: tuple[str, ...] = ()

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> JetstreamRecord:
        langs_value = payload.get("langs")
        if isinstance(langs_value, list) and all(isinstance(li, str) for li in langs_value):
            langs = tuple(langs_value)
        else:
            langs = ()
        return cls(
            text=str(payload.get("text", "")),
            created_at=str(payload.get("createdAt", "")) if payload.get("createdAt") else None,
            langs=langs,
        )


@dataclass(frozen=True)
class JetstreamCommit:
    did: str
    operation: str
    collection: str
    record: JetstreamRecord | None
    rkey: str = ""
    rev: str = ""
    cid: str = ""
    seq: int | None = None
    cursor: str | None = None
    event_time: str | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> JetstreamCommit | None:
        if not isinstance(payload, dict):
            return None
        record_payload = payload.get("record")
        if isinstance(record_payload, dict):
            record = JetstreamRecord.from_payload(record_payload)
        else:
            record = None
        seq_value = payload.get("seq")
        try:
            seq = int(seq_value) if seq_value is not None else None
        except (TypeError, ValueError):
            seq = None
        cursor_value = payload.get("cursor") or payload.get("time_us") or seq_value
        return cls(
            did=str(payload.get("did", "")),
            operation=str(payload.get("operation", "")),
            collection=str(payload.get("collection", "")),
            record=record,
            rkey=str(payload.get("rkey", "")),
            rev=str(payload.get("rev", "")),
            cid=str(payload.get("cid", "")),
            seq=seq,
            cursor=str(cursor_value) if cursor_value is not None else None,
            event_time=str(payload.get("time", "")) if payload.get("time") else None,
        )


@dataclass(frozen=True)
class BlueskyPost:
    external_id: str
    did: str
    text: str
    created_at: str | None = None
    langs: tuple[str, ...] = ()
    matched_topics: tuple[str, ...] = ()
    ingested_at: datetime | None = None
    checksum: str | None = None
    source_uri: str | None = None
    content_revision: str | None = None
    cursor: str | None = None

    def compute_checksum(self) -> str:
        material = f"{self.did}::{self.external_id}::{self.content_revision or ''}::{self.text}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BlueskyTopicMatch:
    source: str
    topic: str
    match_kind: str
    matched_text: str


@dataclass
class BlueskyJetstreamAudit:
    posts_received: int = 0
    posts_matched: int = 0
    errors: int = 0
    connected_at: datetime | None = None
    disconnected_at: datetime | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "posts_received": self.posts_received,
            "posts_matched": self.posts_matched,
            "errors": self.errors,
            "connected_at": self.connected_at.isoformat() if self.connected_at else None,
            "disconnected_at": self.disconnected_at.isoformat() if self.disconnected_at else None,
            "last_error": self.last_error,
        }


# ── SSRF-safe endpoint validation ────────────────────────────────────────────


def _validate_ws_endpoint(endpoint: str) -> str:
    parsed = urlparse(endpoint.strip())
    if parsed.scheme not in {"wss", "ws"}:
        raise ValueError(
            f"Bluesky Jetstream endpoint must use wss or ws scheme, got {parsed.scheme}",
        )
    if not parsed.hostname:
        raise ValueError("Bluesky Jetstream endpoint must include a hostname")
    host = parsed.hostname.rstrip(".").lower()
    if host in JETSTREAM_BLOCKED_HOSTS or host.endswith(".localhost"):
        raise ValueError("Bluesky Jetstream endpoint host is blocked by SSRF policy")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if (
            address.is_loopback
            or address.is_private
            or address.is_link_local
            or address.is_multicast
            or address.is_reserved
            or address.is_unspecified
        ):
            raise ValueError(
                "Bluesky Jetstream endpoint resolves to a blocked address range",
            )
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", "", ""))


# ── Topic matching ────────────────────────────────────────────────────────────


def _matches_topics(text: str, topics: tuple[str, ...]) -> tuple[str, ...]:
    if not topics or not text:
        return ()
    text_lower = text.lower()
    matched: list[str] = []
    for topic in topics:
        topic_lower = topic.lower()
        if topic_lower in text_lower:
            matched.append(topic)
    return tuple(matched)


# ── Lightweight entity extraction ─────────────────────────────────────────────


_SIMPLE_ENTITIES = {
    "hashtag": "#",
    "mention": "@",
    "url_prefix": "http",
}

_ENTITY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "organization": ("inc", "corp", "ltd", "llc", "company", "foundation", "lab", "university"),
    "product": ("ai", "model", "llm", "api", "sdk", "app", "platform", "dataset"),
    "person": ("ceo", "cto", "founder", "president", "director", "professor", "author"),
}


def _extract_entities(text: str) -> dict[str, list[str]]:
    if not text:
        return {}
    entities: dict[str, list[str]] = {}
    words = text.lower().split()
    for word in words:
        clean = word.strip(".,!?;:()[]{}\"'")
        if not clean:
            continue
        if clean.startswith("@"):
            entities.setdefault("mention", []).append(clean)
        elif clean.startswith("#"):
            entities.setdefault("hashtag", []).append(clean)
        elif clean.startswith("http"):
            entities.setdefault("url", []).append(clean)
    word_set = {w.strip(".,!?;:()[]{}\"'").lower() for w in words}
    for category, keywords in _ENTITY_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in word_set]
        if hits:
            entities[category] = hits
    return entities


# ── Consumer ──────────────────────────────────────────────────────────────────


class FakeWebSocket:
    """Deterministic fake WebSocket for tests — yields preloaded messages."""

    def __init__(self, messages: list[str]) -> None:
        self._messages = list(messages)
        self._index = 0
        self.closed = False

    def __aiter__(self) -> FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        if self._index >= len(self._messages):
            raise StopAsyncIteration
        msg = self._messages[self._index]
        self._index += 1
        return msg

    async def close(self) -> None:
        self.closed = True

    async def send(self, _message: str) -> None:
        return None

    async def recv(self) -> str:
        if self._index >= len(self._messages):
            raise StopAsyncIteration
        msg = self._messages[self._index]
        self._index += 1
        return msg


@dataclass
class BlueskyJetstreamConsumer:
    """Async Bluesky Jetstream WebSocket consumer.

    Connects to the Bluesky Jetstream WebSocket firehose, parses JSON
    commit/create messages with text records, applies topic/keyword
    filtering, performs lightweight entity extraction, and yields
    ingestible ``BlueskyPost`` instances.

    Args:
        endpoint: Jetstream WebSocket endpoint URL (validated with SSRF-safe checks).
        topics: Optional tuple of topic/keyword strings for filtering posts.
        config: Optional RAGConfig instance for feature-gate checks.
        ws_factory: Injected async callable that returns a WebSocket-like object.
            When supplied, ``connect()`` uses it instead of opening a real connection.

    Example::

        consumer = BlueskyJetstreamConsumer(topics=("rag", "vector", "embeddings"))
        await consumer.connect()
        async for post in consumer.consume():
            print(post.text)
        await consumer.disconnect()
    """

    endpoint: str = JETSTREAM_DEFAULT_ENDPOINT
    topics: tuple[str, ...] = ()
    config: RAGConfig | None = None
    ws_factory: Any | None = None

    _websocket: Any = field(default=None, init=False, repr=False)
    _audit: BlueskyJetstreamAudit = field(
        default_factory=BlueskyJetstreamAudit, init=False, repr=False
    )
    _running: bool = field(default=False, init=False, repr=False)
    _sequence: int = field(default=0, init=False, repr=False)
    cursor: str | None = None
    max_items: int | None = None
    read_timeout_seconds: float | None = 30.0

    @property
    def is_enabled(self) -> bool:
        if self.config is not None:
            return bool(getattr(self.config, "rag_bluesky_jetstream_enabled", False))
        return False

    @property
    def validated_endpoint(self) -> str:
        return _validate_ws_endpoint(self.endpoint)

    @property
    def audit(self) -> dict[str, Any]:
        return self._audit.to_dict()

    async def connect(self) -> None:
        if self.config is not None and not self.is_enabled:
            raise RuntimeError("Bluesky Jetstream is disabled by configuration")
        endpoint = self.subscription_endpoint
        _ensure_websockets()
        if self.ws_factory is not None:
            self._websocket = await self.ws_factory(endpoint)
        else:
            import websockets
            from websockets.typing import Subprotocol

            self._websocket = await websockets.connect(
                endpoint, subprotocols=[Subprotocol("xrpc.v1.json")]
            )
        self._running = True
        self._audit.connected_at = datetime.now(UTC)
        logger.info(
            "bluesky_jetstream_connected endpoint=%s topics=%s",
            endpoint,
            len(self.topics),
        )

    @property
    def subscription_endpoint(self) -> str:
        return _subscription_endpoint(
            self.validated_endpoint,
            collections=("app.bsky.feed.post",),
            kinds=("commit",),
            cursor=self.cursor,
        )

    async def consume(
        self, *, max_items: int | None = None, read_timeout_seconds: float | None = None
    ) -> AsyncIterator[BlueskyPost]:
        if self._websocket is None:
            raise RuntimeError("connect() must be called before consume()")
        yielded = 0
        limit = max_items if max_items is not None else self.max_items
        timeout = (
            read_timeout_seconds if read_timeout_seconds is not None else self.read_timeout_seconds
        )
        while self._running:
            if limit is not None and yielded >= limit:
                break
            try:
                raw_message = await _recv_ws_message(self._websocket, timeout)
            except StopAsyncIteration:
                break
            except TimeoutError:
                break
            self._sequence += 1
            try:
                payload = json.loads(raw_message)
            except (json.JSONDecodeError, TypeError):
                self._audit.errors += 1
                continue
            post = self._parse_message(payload)
            if post is not None:
                self._audit.posts_matched += 1
                yielded += 1
                yield post
        self._running = False

    async def disconnect(self) -> None:
        self._running = False
        if self._websocket is not None:
            try:
                await self._websocket.close()
            except Exception:
                pass
        self._audit.disconnected_at = datetime.now(UTC)
        logger.info(
            "bluesky_jetstream_disconnected posts_received=%s posts_matched=%s errors=%s",
            self._audit.posts_received,
            self._audit.posts_matched,
            self._audit.errors,
        )

    def _parse_message(self, payload: dict[str, Any]) -> BlueskyPost | None:
        event = _event_payload(payload)
        kind = event.get("kind") or _event_type_kind(event.get("$type"))
        commit_candidate = event.get("commit")
        commit_data: dict[str, Any]
        if isinstance(commit_candidate, dict):
            commit_data = commit_candidate
        else:
            commit_data = event
        if kind != "commit" and "operation" not in commit_data:
            return None
        merged_commit = {**commit_data}
        for key in ("did", "seq", "cursor", "time_us", "time"):
            if key in event and key not in merged_commit:
                merged_commit[key] = event[key]
        if "cursor" not in merged_commit and "cursor" in payload:
            merged_commit["cursor"] = payload["cursor"]
        commit = JetstreamCommit.from_payload(merged_commit)
        if commit is None:
            return None
        if commit.operation not in {"create", "update"}:
            return None
        if commit.collection != "app.bsky.feed.post":
            return None
        if commit.record is None:
            return None
        text = commit.record.text.strip()
        if not text:
            return None
        self._audit.posts_received += 1
        matched_topics = _matches_topics(text, self.topics)
        if self.topics and not matched_topics:
            return None
        source_uri = _at_uri(commit.did, commit.collection, commit.rkey)
        external_id = source_uri or _sequence_hash(
            commit.did,
            commit.operation,
            commit.record.created_at or "",
            self._sequence,
        )
        content_revision = (
            commit.rev or commit.cid or hashlib.sha256(text.encode("utf-8")).hexdigest()
        )
        post = BlueskyPost(
            external_id=external_id,
            did=commit.did,
            text=text,
            created_at=commit.record.created_at,
            langs=commit.record.langs,
            matched_topics=matched_topics,
            ingested_at=datetime.now(UTC),
            source_uri=source_uri or external_id,
            content_revision=content_revision,
            cursor=commit.cursor,
        )
        return post


# ── Helpers ───────────────────────────────────────────────────────────────────


def _sequence_hash(*parts: object) -> str:
    material = "::".join(str(p) for p in parts)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _event_payload(payload: dict[str, Any]) -> dict[str, Any]:
    nested = payload.get("payload")
    if isinstance(nested, dict):
        return nested
    return payload


def _event_type_kind(value: Any) -> str | None:
    text = str(value or "")
    if text.endswith("#commit"):
        return "commit"
    if text.endswith("#identity"):
        return "identity"
    if text.endswith("#account"):
        return "account"
    if text.endswith("#sync"):
        return "sync"
    return None


def _at_uri(did: str, collection: str, rkey: str) -> str | None:
    if did and collection and rkey:
        return f"at://{did}/{collection}/{rkey}"
    return None


def _subscription_endpoint(
    endpoint: str, *, collections: Sequence[str], kinds: Sequence[str], cursor: str | None
) -> str:
    parsed = urlparse(endpoint)
    query = parse_qsl(parsed.query, keep_blank_values=True)
    query.extend(("collections", value) for value in collections if value)
    query.extend(("kinds", value) for value in kinds if value)
    if cursor:
        query.append(("cursor", str(cursor)))
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", urlencode(query), ""))


async def _recv_ws_message(websocket: Any, timeout: float | None) -> str:
    recv = getattr(websocket, "recv", None)
    if recv is not None:
        if timeout is None:
            return str(await recv())
        return str(await asyncio.wait_for(recv(), timeout=timeout))
    iterator = websocket.__aiter__()
    if timeout is None:
        return str(await iterator.__anext__())
    return str(await asyncio.wait_for(iterator.__anext__(), timeout=timeout))


# ── Public factory ────────────────────────────────────────────────────────────


def build_jetstream_consumer(
    *,
    endpoint: str = JETSTREAM_DEFAULT_ENDPOINT,
    topics: Sequence[str] = (),
    config: RAGConfig | None = None,
    cursor: str | None = None,
    max_items: int | None = None,
    read_timeout_seconds: float | None = 30.0,
) -> BlueskyJetstreamConsumer:
    """Create a validated BlueskyJetstreamConsumer from configuration.

    Returns a consumer with SSRF-validated endpoint and normalized topics.
    """
    return BlueskyJetstreamConsumer(
        endpoint=endpoint,
        topics=tuple(str(t).strip() for t in topics if t),
        config=config,
        cursor=cursor,
        max_items=max_items,
        read_timeout_seconds=read_timeout_seconds,
    )


__all__ = [
    "BlueskyJetstreamAudit",
    "BlueskyJetstreamConsumer",
    "BlueskyPost",
    "BlueskyTopicMatch",
    "FakeWebSocket",
    "JetstreamCommit",
    "JetstreamRecord",
    "JETSTREAM_DEFAULT_ENDPOINT",
    "build_jetstream_consumer",
    "_check_package_available",
    "_ensure_websockets",
    "_extract_entities",
    "_at_uri",
    "_matches_topics",
    "_subscription_endpoint",
    "_validate_ws_endpoint",
]
