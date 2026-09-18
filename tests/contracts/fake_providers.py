from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import socket
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    DocumentReceipt,
    EmbeddingArtifact,
    EvidenceLink,
    MemoryRecord,
    PageArtifact,
    PolicyCheck,
    ProviderCapabilities,
    ProviderKind,
    QueryTrace,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
)
from triple_hybrid_rag.memory import InMemoryTemporalMemoryStore
from triple_hybrid_rag.types import SearchChannel, SearchResult

FIXED_CREATED_AT = datetime(2026, 4, 28, 12, 0, 0)
FAKE_PROVIDER_VERSION = "fake-contract-v1"


class NetworkCallBlockedError(RuntimeError):
    """Raised when a no-network contract test attempts a real socket call."""


@dataclass
class LifecycleCounters:
    """Counters for lifecycle endpoints that normal fake operations must not call."""

    load: int = 0
    unload: int = 0
    start: int = 0
    stop: int = 0

    @property
    def total(self) -> int:
        return self.load + self.unload + self.start + self.stop


class LifecycleTrackedFake:
    """Base class with explicit lifecycle hooks and a no-op close method."""

    lifecycle: LifecycleCounters

    def __init__(self) -> None:
        self.lifecycle = LifecycleCounters()
        self.closed = False
        self._call_log: list[dict[str, Any]] = []
        self._injected_failure: Exception | None = None

    def inject_failure(self, exception: Exception) -> None:
        self._injected_failure = exception

    def get_call_log(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._call_log)

    def _record_call(self, operation: str, **details: Any) -> None:
        self._call_log.append({"operation": operation, **details})

    def _raise_injected_failure(self) -> None:
        if self._injected_failure is None:
            return
        exception = self._injected_failure
        self._injected_failure = None
        raise exception

    async def load(self, checkpoint_id: str | None = None) -> Any:
        del checkpoint_id
        self.lifecycle.load += 1
        return None

    async def unload(self) -> None:
        self.lifecycle.unload += 1

    async def start(self) -> None:
        self.lifecycle.start += 1

    async def stop(self) -> None:
        self.lifecycle.stop += 1

    async def close(self) -> None:
        self.closed = True


def install_no_network_guard(monkeypatch: Any) -> None:
    """Install a socket-level guard that fails fast on outbound network attempts."""

    def blocked_connect(_socket: socket.socket, address: object) -> None:
        raise NetworkCallBlockedError(
            f"Network calls are disabled for fake-provider tests: {address!r}"
        )

    def blocked_connect_ex(_socket: socket.socket, address: object) -> int:
        raise NetworkCallBlockedError(
            f"Network calls are disabled for fake-provider tests: {address!r}"
        )

    def blocked_create_connection(
        address: object, *args: object, **kwargs: object
    ) -> socket.socket:
        raise NetworkCallBlockedError(
            f"Network calls are disabled for fake-provider tests: {address!r}"
        )

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked_connect_ex)
    monkeypatch.setattr(socket, "create_connection", blocked_create_connection)


def lifecycle_totals(providers: Sequence[LifecycleTrackedFake]) -> dict[str, int]:
    """Return lifecycle totals keyed by provider class name for concise assertions."""

    return {provider.__class__.__name__: provider.lifecycle.total for provider in providers}


def _hash_text(*parts: object) -> str:
    joined = "|".join(str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _stable_uuid(*parts: object) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, ":".join(str(part) for part in parts))


def _unit_interval(seed: str) -> float:
    return round(int(seed[:8], 16) / 0xFFFFFFFF, 6)


def _deterministic_vector(text: str, dimensions: int) -> list[float]:
    seed = _hash_text("embedding", text)
    values = []
    for index in range(dimensions):
        chunk = _hash_text(seed, index)[:8]
        values.append(_unit_interval(chunk))
    total = sum(value * value for value in values) ** 0.5
    if total == 0:
        return [0.0 for _ in values]
    return [round(value / total, 6) for value in values]


def _matches_filters(metadata: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    return all(metadata.get(key) == value for key, value in filters.items())


def _assert_graph_tenant(tenant_id: str, filters: Mapping[str, Any] | None) -> None:
    requested_tenant = (
        str(filters.get("tenant_id")) if filters and filters.get("tenant_id") else None
    )
    if requested_tenant is not None and requested_tenant != tenant_id:
        raise ValueError(
            f"tenant namespace mismatch: request tenant {tenant_id}, filter tenant {requested_tenant}"
        )


def _search_result(
    *,
    text: str,
    tenant_id: str,
    channel: SearchChannel,
    score: float,
    metadata: Mapping[str, Any] | None = None,
) -> SearchResult:
    metadata_dict = dict(metadata or {})
    metadata_dict.setdefault("tenant_id", tenant_id)
    result = SearchResult(
        chunk_id=_stable_uuid("chunk", tenant_id, channel.value, text),
        parent_id=_stable_uuid("parent", tenant_id, channel.value, text),
        document_id=_stable_uuid("document", tenant_id, channel.value, text),
        text=text,
        final_score=round(score, 6),
        rrf_score=round(score, 6),
        source_channel=channel,
        metadata=metadata_dict,
    )
    if channel == SearchChannel.LEXICAL:
        result.lexical_score = round(score, 6)
    elif channel == SearchChannel.GRAPH:
        result.graph_score = round(score, 6)
    else:
        result.semantic_score = round(score, 6)
    return result


def _evidence_link(tenant_id: str = "tenant-a", owner_id: str = "relation-refunds") -> EvidenceLink:
    return EvidenceLink(
        evidence_id=f"evidence-{_hash_text(tenant_id, owner_id)[:12]}",
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id=owner_id,
        document_id="doc-refunds",
        chunk_id="chunk-refunds",
        span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=24),
        weight=0.9,
        extractor_id="fake-extractor",
        model_id="fake-fact-model",
        provider="fake-graph",
        provider_version=FAKE_PROVIDER_VERSION,
        citation_label="[F1]",
        created_at=FIXED_CREATED_AT,
        metadata={"deterministic": True},
    )


class FakeEmbedder(LifecycleTrackedFake):
    """Deterministic SDK-free embedder with controllable fixture vectors."""

    def __init__(self, dimensions: int = 6) -> None:
        super().__init__()
        self.dimensions = dimensions
        self._responses: dict[str, list[float]] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-embedding",
            provider_kind=ProviderKind.EMBEDDING,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["text"],
            output_modalities=["embedding"],
            supported_dimensions=[dimensions],
            max_batch_size=128,
            supports_batch=True,
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, text: str, vector: Sequence[float]) -> None:
        vector_list = [float(value) for value in vector]
        if len(vector_list) != self.dimensions:
            raise ValueError(
                f"fake embedder response dimension mismatch: expected {self.dimensions}, "
                f"got {len(vector_list)}"
            )
        self._responses[text] = vector_list

    async def embed(self, texts: Sequence[str], *, tenant_id: str) -> list[EmbeddingArtifact]:
        self._record_call("embed", texts=list(texts), tenant_id=tenant_id)
        self._raise_injected_failure()
        artifacts = []
        for index, text in enumerate(texts):
            content_hash = _hash_text(tenant_id, index, text)
            owner_id = f"chunk-{content_hash[:12]}"
            artifacts.append(
                EmbeddingArtifact(
                    embedding_id=f"embedding-{content_hash[:12]}",
                    owner_type=ArtifactKind.CHUNK,
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    model_id="fake-embedding-model",
                    dimensions=self.dimensions,
                    normalized=True,
                    provider=self.capabilities.provider_name,
                    version=self.capabilities.version,
                    created_at=FIXED_CREATED_AT,
                    document_id=f"doc-{content_hash[12:24]}",
                    chunk_id=owner_id,
                    vector=list(
                        self._responses.get(text, _deterministic_vector(text, self.dimensions))
                    ),
                    metadata={"text": text, "index": index, "content_hash": content_hash},
                )
            )
        return artifacts


class FakeEmbeddingProvider(FakeEmbedder):
    """Backward-compatible name for existing embedding provider contracts."""


class FakeReranker(LifecycleTrackedFake):
    """Deterministic reranker with stable document-aligned scores."""

    def __init__(self) -> None:
        super().__init__()
        self._responses: dict[tuple[str, tuple[str, ...]], list[float]] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-reranker",
            provider_kind=ProviderKind.RERANKER,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["text"],
            output_modalities=["score"],
            supports_batch=True,
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, query: str, documents: Sequence[str], scores: Sequence[float]) -> None:
        score_list = [float(score) for score in scores]
        if len(score_list) != len(documents):
            raise ValueError("fake reranker scores must match document count")
        self._responses[(query, tuple(documents))] = score_list

    async def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        document_list = list(documents)
        self._record_call("rerank", query=query, documents=document_list)
        self._raise_injected_failure()
        controlled = self._responses.get((query, tuple(document_list)))
        if controlled is not None:
            return list(controlled)
        return [
            _unit_interval(_hash_text("rerank", query, index, document))
            for index, document in enumerate(document_list)
        ]


class FakeRerankProvider(FakeReranker):
    """Backward-compatible name for existing rerank provider contracts."""


class FakeOCRProvider(LifecycleTrackedFake):
    """OCR fake that returns page artifacts with deterministic extracted text."""

    def __init__(self) -> None:
        super().__init__()
        self._responses: dict[str, str] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-ocr",
            provider_kind=ProviderKind.OCR,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["image"],
            output_modalities=["text", "page_artifact"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, image: bytes | str, text: str) -> None:
        key = image if isinstance(image, str) else image.hex()
        self._responses[key] = text

    async def ocr_image(
        self, image: bytes, *, tenant_id: str, document_id: str = "doc-fake"
    ) -> PageArtifact:
        self._record_call("ocr_image", image_hash=_hash_text(image.hex())[:12], tenant_id=tenant_id)
        self._raise_injected_failure()
        image_hash = _hash_text(image.hex())[:12]
        text = self._responses.get(image.hex(), f"Fake OCR text {image_hash}")
        return PageArtifact(
            artifact_id=f"page-{image_hash}",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser="fake-parser",
            ocr_engine=self.capabilities.provider_name,
            layout_json={"blocks": [{"id": "block-1", "text": text}]},
            ocr_confidence=0.99,
            bbox_map={"block-1": [0, 0, 10, 10]},
            text_ref=f"memory://ocr/{image_hash}",
            created_at=FIXED_CREATED_AT,
            metadata={"text": text, "image_hash": image_hash},
        )


class FakeParserProvider(LifecycleTrackedFake):
    """Parser fake that emits a document receipt and page artifact without SDKs."""

    def __init__(self) -> None:
        super().__init__()
        self.capabilities = ProviderCapabilities(
            provider_name="fake-parser",
            provider_kind=ProviderKind.PARSER,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["bytes", "text"],
            output_modalities=["document_receipt", "page_artifact"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    async def parse_document(
        self,
        content: bytes,
        *,
        tenant_id: str,
        source_uri: str = "memory://fake-document",
    ) -> tuple[DocumentReceipt, list[PageArtifact]]:
        content_hash = _hash_text(content.hex())[:12]
        document_id = f"doc-{content_hash}"
        receipt = DocumentReceipt(
            document_id=document_id,
            tenant_id=tenant_id,
            source_uri=source_uri,
            checksum=f"sha256:{content_hash}",
            mime_type="text/plain",
            language="en",
            version="1",
            status="parsed",
            access_policy_id="policy-fake",
            created_at=FIXED_CREATED_AT,
            metadata={"provider": self.capabilities.provider_name},
        )
        page = PageArtifact(
            artifact_id=f"page-{content_hash}",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser=self.capabilities.provider_name,
            ocr_engine="not-required",
            layout_json={"blocks": 1},
            ocr_confidence=None,
            text_ref=f"memory://parsed/{content_hash}",
            created_at=FIXED_CREATED_AT,
            metadata={"text": content.decode("utf-8", errors="replace")},
        )
        return receipt, [page]


class FakeLLMProvider(LifecycleTrackedFake):
    """Deterministic LLM fake for answer generation contracts."""

    def __init__(self) -> None:
        super().__init__()
        self._responses: dict[tuple[str, str], str] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-llm",
            provider_kind=ProviderKind.LLM,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["text"],
            output_modalities=["text"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, prompt: str, response: str, *, model: str = "default") -> None:
        self._responses[(model, prompt)] = response

    async def generate(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        model: str = "default",
    ) -> str:
        self._record_call("generate", prompt=prompt, tenant_id=tenant_id, model=model)
        self._raise_injected_failure()
        controlled = self._responses.get((model, prompt))
        if controlled is not None:
            return controlled
        digest = _hash_text(tenant_id, model, prompt, *context)[:12]
        return f"fake-answer:{model}:{digest}:{prompt}"


def _loop_time() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


class FakeRedisCache(LifecycleTrackedFake):
    """In-memory async Redis-like cache with deterministic TTL expiration."""

    def __init__(self) -> None:
        super().__init__()
        self._items: dict[str, tuple[Any, float | None]] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-redis-cache",
            provider_kind=ProviderKind.STORE,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["key", "value"],
            output_modalities=["value"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        expires_at = None if ttl_seconds is None else _loop_time() + ttl_seconds
        self._items[key] = (copy.deepcopy(value), expires_at)

    async def set(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        self._record_call("set", key=key, ttl_seconds=ttl_seconds)
        self._raise_injected_failure()
        self.set_response(key, value, ttl_seconds=ttl_seconds)

    async def get(self, key: str) -> Any | None:
        self._record_call("get", key=key)
        self._raise_injected_failure()
        item = self._items.get(key)
        if item is None:
            return None
        value, expires_at = item
        if expires_at is not None and expires_at <= _loop_time():
            self._items.pop(key, None)
            return None
        return copy.deepcopy(value)

    async def delete(self, key: str) -> bool:
        self._record_call("delete", key=key)
        self._raise_injected_failure()
        return self._items.pop(key, None) is not None

    async def exists(self, key: str) -> bool:
        self._record_call("exists", key=key)
        self._raise_injected_failure()
        return await self.get(key) is not None


class FakeWebFetcher(LifecycleTrackedFake):
    """Fixture-backed HTML fetcher that never opens sockets."""

    def __init__(self) -> None:
        super().__init__()
        self._responses: dict[str, str] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-web-fetcher",
            provider_kind=ProviderKind.WEB_SEARCH,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["url"],
            output_modalities=["html"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, url: str, html: str) -> None:
        self._responses[url] = html

    async def fetch(self, url: str) -> str:
        self._record_call("fetch", url=url)
        self._raise_injected_failure()
        return self._responses.get(url, f"<html><body>Fake HTML for {url}</body></html>")


class FakeCheckpointStore(LifecycleTrackedFake):
    """Serializable in-memory checkpoint state store."""

    def __init__(self) -> None:
        super().__init__()
        self._checkpoints: dict[str, dict[str, Any]] = {}
        self.capabilities = ProviderCapabilities(
            provider_name="fake-checkpoint-store",
            provider_kind=ProviderKind.STORE,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["checkpoint"],
            output_modalities=["checkpoint"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(self, checkpoint_id: str, state: Mapping[str, Any]) -> None:
        json.dumps(state, sort_keys=True)
        self._checkpoints[checkpoint_id] = copy.deepcopy(dict(state))

    async def save(self, checkpoint_id: str, state: Mapping[str, Any]) -> str:
        self._record_call("save", checkpoint_id=checkpoint_id)
        self._raise_injected_failure()
        self.set_response(checkpoint_id, state)
        return checkpoint_id

    async def load(self, checkpoint_id: str | None = None) -> dict[str, Any] | None:
        if checkpoint_id is None:
            self.lifecycle.load += 1
            return None
        self._record_call("load", checkpoint_id=checkpoint_id)
        self._raise_injected_failure()
        state = self._checkpoints.get(checkpoint_id)
        return None if state is None else copy.deepcopy(state)

    async def delete(self, checkpoint_id: str) -> bool:
        self._record_call("delete", checkpoint_id=checkpoint_id)
        self._raise_injected_failure()
        return self._checkpoints.pop(checkpoint_id, None) is not None


class FakeSearchProvider(LifecycleTrackedFake):
    """Controlled SearXNG/Brave/Exa-style search provider."""

    def __init__(self, provider_name: str = "searxng") -> None:
        super().__init__()
        self.provider_name = provider_name
        self._responses: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.capabilities = ProviderCapabilities(
            provider_name=f"fake-search-{provider_name}",
            provider_kind=ProviderKind.WEB_SEARCH,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["text"],
            output_modalities=["search_result"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    def set_response(
        self,
        query: str,
        results: Sequence[Mapping[str, Any]],
        *,
        provider_name: str | None = None,
    ) -> None:
        key = (provider_name or self.provider_name, query)
        self._responses[key] = [dict(result) for result in results]

    async def search(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 3,
        provider_name: str | None = None,
    ) -> list[dict[str, Any]]:
        selected_provider = provider_name or self.provider_name
        self._record_call(
            "search", query=query, tenant_id=tenant_id, top_k=top_k, provider_name=selected_provider
        )
        self._raise_injected_failure()
        controlled = self._responses.get((selected_provider, query))
        if controlled is not None:
            return [copy.deepcopy(result) for result in controlled[:top_k]]
        return [
            {
                "provider": selected_provider,
                "result_id": f"{selected_provider}-{_hash_text(tenant_id, query, index)[:8]}",
                "title": f"Fake {selected_provider} result {index + 1} for {query}",
                "url": f"https://fake.local/{selected_provider}/{tenant_id}/{index}",
                "snippet": f"Deterministic {selected_provider} snippet {index + 1}: {query}",
                "score": _unit_interval(_hash_text(selected_provider, query, index)),
            }
            for index in range(top_k)
        ]


class FakeVectorStore(LifecycleTrackedFake):
    """In-memory vector store implementing the Task-2 vector store protocol."""

    def __init__(self) -> None:
        super().__init__()
        self.embeddings: list[EmbeddingArtifact] = []

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        self.embeddings.extend(embeddings)

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        scored = []
        for embedding in self.embeddings:
            if embedding.tenant_id != tenant_id or not _matches_filters(
                embedding.metadata, filters
            ):
                continue
            vector = embedding.vector or []
            score = sum(left * right for left, right in zip(vector, query_vector, strict=False))
            scored.append(
                _search_result(
                    text=f"vector:{embedding.owner_id}",
                    tenant_id=tenant_id,
                    channel=SearchChannel.SEMANTIC,
                    score=score,
                    metadata={"embedding_id": embedding.embedding_id, **embedding.metadata},
                )
            )
        return sorted(scored, key=lambda result: (-result.final_score, result.text))[:top_k]


class FakeLexicalStore(LifecycleTrackedFake):
    """In-memory lexical store with deterministic token-overlap scoring."""

    def __init__(
        self, documents: Sequence[str] = ("refund policy receipt", "shipping timeline")
    ) -> None:
        super().__init__()
        self.documents = list(documents)

    async def search_text(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        query_terms = set(query.lower().split())
        results = []
        for index, document in enumerate(self.documents):
            metadata = {"index": index}
            if not _matches_filters(metadata, filters):
                continue
            document_terms = set(document.lower().split())
            overlap = len(query_terms & document_terms)
            score = overlap + _unit_interval(_hash_text(query, document)) / 100
            results.append(
                _search_result(
                    text=f"lexical:{document}",
                    tenant_id=tenant_id,
                    channel=SearchChannel.LEXICAL,
                    score=score,
                    metadata=metadata,
                )
            )
        return sorted(results, key=lambda result: (-result.final_score, result.text))[:top_k]


class FakeGraphStore(LifecycleTrackedFake):
    """Graph store fake implementing graph search and evidence retrieval contracts."""

    def __init__(self) -> None:
        super().__init__()
        self.edges = [
            ("receipt", "required_for", "refund"),
            ("policy", "mentions", "refund"),
        ]

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        _assert_graph_tenant(tenant_id, filters)
        query_terms = set(query.lower().split())
        results = []
        for subject, predicate, object_name in self.edges:
            text = f"graph:{subject}-{predicate}-{object_name}"
            score = len(query_terms & {subject, predicate, object_name}) + 0.5
            results.append(
                _search_result(
                    text=text,
                    tenant_id=tenant_id,
                    channel=SearchChannel.GRAPH,
                    score=score,
                    metadata={"subject": subject, "predicate": predicate, "object": object_name},
                )
            )
        return sorted(results, key=lambda result: (-result.final_score, result.text))[:top_k]

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _assert_graph_tenant(tenant_id, filters)
        del radius
        return [
            {
                "edge_id": f"edge-{tenant_id}-{index}",
                "tenant_id": tenant_id,
                "source_id": center_entity_id if index == 0 else subject,
                "target_id": object_name,
                "relation_type": predicate,
                "evidence": f"evidence-{tenant_id}-{index}",
            }
            for index, (subject, predicate, object_name) in enumerate(self.edges[:limit])
        ]

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _assert_graph_tenant(tenant_id, filters)
        del max_depth
        return [
            {
                "tenant_id": tenant_id,
                "nodes": [source_entity_id, target_entity_id],
                "edges": [f"edge-{tenant_id}-path"],
                "confidence": 1.0,
            }
        ][:limit]

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _assert_graph_tenant(tenant_id, filters)
        return [
            {
                "edge_id": f"edge-{tenant_id}-temporal",
                "tenant_id": tenant_id,
                "source_id": "receipt",
                "target_id": "refund",
                "relation_type": "required_for",
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "evidence": f"evidence-{tenant_id}-temporal",
            }
        ][:limit]

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        if owner_type != ArtifactKind.RELATION:
            return []
        return [_evidence_link(tenant_id=tenant_id, owner_id=owner_id)]


class FakeMemoryStore(LifecycleTrackedFake):
    """Tenant-scoped memory store implementing the Task-2 memory protocol."""

    def __init__(self) -> None:
        super().__init__()
        self._store = InMemoryTemporalMemoryStore()

    @property
    def records(self) -> list[MemoryRecord]:
        return self._store.records

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        return await self._store.put_memory(memory)

    async def search_memory(
        self, query: str, *, tenant_id: str, top_k: int, **kwargs: Any
    ) -> list[MemoryRecord]:
        return await self._store.search_memory(query, tenant_id=tenant_id, top_k=top_k, **kwargs)

    async def export_memory(
        self, *, tenant_id: str, subject_id: str, include_deleted: bool = False
    ) -> list[MemoryRecord]:
        return await self._store.export_memory(
            tenant_id=tenant_id, subject_id=subject_id, include_deleted=include_deleted
        )

    async def delete_memory(self, *, tenant_id: str, subject_id: str, **kwargs: Any) -> int:
        return await self._store.delete_memory(tenant_id=tenant_id, subject_id=subject_id, **kwargs)

    async def apply_retention(
        self, *, tenant_id: str, subject_id: str, now: datetime | None = None
    ) -> int:
        return await self._store.apply_retention(
            tenant_id=tenant_id, subject_id=subject_id, now=now
        )


class FakeWebSearchProvider(LifecycleTrackedFake):
    """Stable web-search fake that never leaves the process."""

    def __init__(self) -> None:
        super().__init__()
        self.capabilities = ProviderCapabilities(
            provider_name="fake-web-search",
            provider_kind=ProviderKind.WEB_SEARCH,
            version=FAKE_PROVIDER_VERSION,
            input_modalities=["text"],
            output_modalities=["search_result"],
            requires_network=False,
            test_only=True,
            production_ready=False,
        )

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[dict[str, Any]]:
        return [
            {
                "result_id": f"web-{_hash_text(tenant_id, query, index)[:8]}",
                "title": f"Fake result {index + 1} for {query}",
                "url": f"https://fake.local/{tenant_id}/{index}",
                "snippet": f"Deterministic snippet {index + 1}: {query}",
            }
            for index in range(top_k)
        ]


class FakeObjectStorageProvider(LifecycleTrackedFake):
    """Byte object-store fake with stable refs and no service dependency."""

    def __init__(self) -> None:
        super().__init__()
        self.objects: dict[str, bytes] = {}

    async def put_object(self, content: bytes, *, tenant_id: str, name: str) -> str:
        ref = f"object://fake/{tenant_id}/{_hash_text(name, content.hex())[:12]}"
        self.objects[ref] = content
        return ref

    async def get_object(self, ref: str) -> bytes:
        return self.objects[ref]


class FakeWorkflowProvider(LifecycleTrackedFake):
    """Workflow fake that records deterministic in-process workflow runs."""

    def __init__(self) -> None:
        super().__init__()
        self.runs: list[dict[str, Any]] = []

    async def run_workflow(
        self, name: str, payload: Mapping[str, Any], *, tenant_id: str
    ) -> dict[str, Any]:
        run = {
            "run_id": f"workflow-{_hash_text(tenant_id, name, sorted(payload.items()))[:12]}",
            "tenant_id": tenant_id,
            "name": name,
            "status": "completed",
            "payload": dict(payload),
        }
        self.runs.append(run)
        return run


class FakePolicyChecker(LifecycleTrackedFake):
    """Policy checker fake that returns the supplied check unchanged."""

    async def evaluate(self, check: PolicyCheck) -> PolicyCheck:
        return check


class FakeObservabilityProvider(LifecycleTrackedFake):
    """Trace sink and observability fake with stable trace storage."""

    def __init__(self) -> None:
        super().__init__()
        self.traces: list[QueryTrace] = []
        self.metrics: list[tuple[str, float, dict[str, str]]] = []

    async def record_query_trace(self, trace: QueryTrace) -> None:
        self.traces.append(trace)

    async def record_metric(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self.metrics.append((name, value, dict(labels or {})))

    def span(self, name: str, *, provider: str = "fake-observability") -> QueryTraceStep:
        return QueryTraceStep(
            step_id=f"span-{_hash_text(name, provider)[:8]}",
            name=name,
            status=TraceStepStatus.COMPLETED,
            provider=provider,
            duration_ms=1.0,
        )


@dataclass
class FakeProviderBundle:
    """Convenience bundle used by contract tests and future no-network harnesses."""

    embedder: FakeEmbedder = field(default_factory=FakeEmbedder)
    reranker: FakeReranker = field(default_factory=FakeReranker)
    embedding: FakeEmbeddingProvider = field(default_factory=FakeEmbeddingProvider)
    rerank: FakeRerankProvider = field(default_factory=FakeRerankProvider)
    ocr: FakeOCRProvider = field(default_factory=FakeOCRProvider)
    parser: FakeParserProvider = field(default_factory=FakeParserProvider)
    llm: FakeLLMProvider = field(default_factory=FakeLLMProvider)
    redis_cache: FakeRedisCache = field(default_factory=FakeRedisCache)
    web_fetcher: FakeWebFetcher = field(default_factory=FakeWebFetcher)
    checkpoint_store: FakeCheckpointStore = field(default_factory=FakeCheckpointStore)
    search: FakeSearchProvider = field(default_factory=FakeSearchProvider)
    vector: FakeVectorStore = field(default_factory=FakeVectorStore)
    lexical: FakeLexicalStore = field(default_factory=FakeLexicalStore)
    graph: FakeGraphStore = field(default_factory=FakeGraphStore)
    memory: FakeMemoryStore = field(default_factory=FakeMemoryStore)
    web_search: FakeWebSearchProvider = field(default_factory=FakeWebSearchProvider)
    object_storage: FakeObjectStorageProvider = field(default_factory=FakeObjectStorageProvider)
    workflow: FakeWorkflowProvider = field(default_factory=FakeWorkflowProvider)
    policy: FakePolicyChecker = field(default_factory=FakePolicyChecker)
    observability: FakeObservabilityProvider = field(default_factory=FakeObservabilityProvider)

    @property
    def lifecycle_providers(self) -> list[LifecycleTrackedFake]:
        return [
            self.embedder,
            self.reranker,
            self.embedding,
            self.rerank,
            self.ocr,
            self.parser,
            self.llm,
            self.redis_cache,
            self.web_fetcher,
            self.checkpoint_store,
            self.search,
            self.vector,
            self.lexical,
            self.graph,
            self.memory,
            self.web_search,
            self.object_storage,
            self.workflow,
            self.policy,
            self.observability,
        ]
