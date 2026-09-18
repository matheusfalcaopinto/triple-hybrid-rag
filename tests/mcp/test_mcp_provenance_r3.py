from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.types import Modality, RetrievalResult, SearchChannel, SearchResult


@pytest.mark.asyncio
async def test_default_query_service_persists_redacted_trace_in_tenant_pool(monkeypatch) -> None:
    from triple_hybrid_rag.observability import RedactedObservabilityService
    from triple_hybrid_rag.provenance import AsyncDBProvenanceRepository

    pool = FakePool(fetch_results={})
    scoped_pool = object()
    adapter = MCPReadOnlyAdapter(config=_small_config(), pool=pool)
    tenants = []

    def scope(tenant_id):
        tenants.append(tenant_id)
        return scoped_pool

    recorded = []

    async def record(repository, trace):
        assert repository.pool is scoped_pool
        recorded.append(trace)

    monkeypatch.setattr(adapter, "_content_pool", scope)
    monkeypatch.setattr(AsyncDBProvenanceRepository, "record_query_trace", record)
    service = adapter._build_retrieval_service("tenant-a")
    trace_service = service.trace_service
    assert isinstance(trace_service, RedactedObservabilityService)
    trace = trace_service.build_retrieval_query_trace(
        trace_id="durable-mcp-trace",
        tenant_id="tenant-a",
        query="private query text",
        trace_metadata={"stages": ["semantic"]},
    )
    await trace_service.record_query_trace(trace)
    assert tenants == ["tenant-a"]
    assert len(recorded) == 1
    assert recorded[0].tenant_id == "tenant-a"
    assert recorded[0].trace_id == "durable-mcp-trace"
    assert recorded[0].query.startswith("sha256:")
    assert "private query text" not in str(recorded[0])
    await service.close()


@pytest.mark.parametrize("score", [0.0, -1.5])
def test_query_result_identifies_readable_pixels_and_preserves_rerank_score(score: float) -> None:
    adapter = MCPReadOnlyAdapter(config=_small_config())
    result = SearchResult(
        chunk_id=uuid4(),
        text="",
        source_channel=SearchChannel.SEMANTIC,
        modality=Modality.IMAGE,
        image_data=b"private-image-bytes",
        final_score=score,
        rerank_score=score,
        rrf_score=0.03,
    )

    payload = adapter._search_result_payload(result)

    assert payload["modality"] == "image"
    assert payload["image_available"] is True
    assert payload["score"] == score
    assert payload["rerank_score"] == score
    assert "private-image-bytes" not in str(payload)


@pytest.mark.asyncio
async def test_query_exposes_evidence_chunk_id_for_expanded_parent_reference() -> None:
    evidence_chunk_id = str(uuid4())
    service = FakeRetrievalService(
        [
            SearchResult(
                chunk_id=uuid4(),
                document_id=uuid4(),
                text="expanded parent text",
                source_channel=SearchChannel.GRAPH,
                final_score=0.8,
                metadata={"evidence_chunk_id": evidence_chunk_id, "parent_id": "parent-a"},
            )
        ]
    )
    adapter = MCPReadOnlyAdapter(config=_small_config(), retrieval_service_factory=lambda: service)

    payload = await adapter.thr_query({"tenant_id": "tenant-a", "query": "q"}, _claims())

    result = payload["search_results"][0]
    assert result["evidence_chunk_id"] == evidence_chunk_id
    assert result["parent_id"] == "parent-a"
    assert result["chunk_id"] != evidence_chunk_id


@pytest.mark.asyncio
async def test_scoped_reader_receives_scope_and_legacy_reader_cannot_ignore_scope() -> None:
    calls: list[dict[str, Any]] = []

    async def scoped_reader(
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None,
        occurrence_id: str | None,
        document_id: str | None,
        collection: str | None,
        include_image: bool,
    ) -> dict[str, Any]:
        calls.append(
            {
                "tenant_id": tenant_id,
                "chunk_id": chunk_id,
                "evidence_chunk_id": evidence_chunk_id,
                "occurrence_id": occurrence_id,
                "document_id": document_id,
                "collection": collection,
                "include_image": include_image,
            }
        )
        return {
            "chunk_id": chunk_id,
            "evidence_chunk_id": evidence_chunk_id,
            "document_id": document_id,
            "occurrence_id": occurrence_id,
            "text": "scoped text",
            "metadata": {},
            "provenance": {},
        }

    adapter = MCPReadOnlyAdapter(config=_small_config(), chunk_reader=scoped_reader)
    args = {
        "tenant_id": "tenant-a",
        "chunk_id": "parent-public",
        "evidence_chunk_id": "child-readable",
        "occurrence_id": "occ-a",
        "document_id": "doc-a",
        "collection": "collection-a",
    }

    payload = await adapter.thr_get_chunk(args, _claims())

    assert calls == [{**args, "include_image": False}]
    assert payload["chunk_id"] == "parent-public"
    assert payload["evidence_chunk_id"] == "child-readable"
    assert payload["occurrence_id"] == "occ-a"

    async def legacy_reader(tenant_id: str, chunk_id: str) -> dict[str, Any]:
        return {"chunk_id": chunk_id, "text": "must not be returned"}

    stale = MCPReadOnlyAdapter(config=_small_config(), chunk_reader=legacy_reader)
    stale_payload = await stale.thr_get_chunk(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a", "collection": "collection-a"},
        _claims(),
    )

    assert stale_payload["error"]["code"] == "invalid_arguments"
    assert "scoped chunk lookup" in stale_payload["error"]["message"]
    assert "must not be returned" not in str(stale_payload)


@pytest.mark.asyncio
async def test_pool_scoped_ambiguous_occurrences_keep_top_level_occurrence_null() -> None:
    chunk_id = str(uuid4())
    doc_a = str(uuid4())
    doc_b = str(uuid4())
    occ_a = str(uuid4())
    occ_b = str(uuid4())
    pool = FakePool(
        fetch_results={
            "FROM rag_retrieval_occurrences ro": [
                _scoped_row(chunk_id, doc_a, occ_a, "parent-a", "file://a.txt"),
                _scoped_row(chunk_id, doc_b, occ_b, "parent-b", "file://b.txt"),
            ],
            "FROM rag_evidence_links": [],
        }
    )
    adapter = MCPReadOnlyAdapter(
        config=RAGConfig(**{**_small_config().model_dump(), "rag_mcp_max_response_bytes": 100_000}),
        pool=pool,
    )

    payload = await adapter.thr_get_chunk(
        {"tenant_id": "tenant-a", "chunk_id": chunk_id, "collection": "shared"}, _claims()
    )

    assert payload["chunk_id"] == chunk_id
    assert payload["occurrence_id"] is None
    assert payload["parent_id"] is None
    assert payload["document_id"] is None
    assert {item["occurrence_id"] for item in payload["occurrences"]} == {occ_a, occ_b}
    assert {item["document_id"] for item in payload["occurrences"]} == {doc_a, doc_b}


@pytest.mark.asyncio
async def test_pool_scoped_chunk_rejects_invalid_uuid_before_sql_cast() -> None:
    pool = FakePool(fetch_results={})
    adapter = MCPReadOnlyAdapter(config=_small_config(), pool=pool)

    payload = await adapter.thr_get_chunk(
        {"tenant_id": "tenant-a", "chunk_id": "not-a-uuid", "collection": "shared"}, _claims()
    )

    assert payload["error"] == {
        "code": "invalid_arguments",
        "message": "chunk_id must be a valid UUID",
        "status": 400,
    }
    assert pool.fetch_calls == []
    assert pool.fetchrow_calls == []


@pytest.mark.asyncio
async def test_scoped_sql_uses_canonical_view_exists_filters_and_scoped_evidence() -> None:
    chunk_id = str(uuid4())
    doc_id = str(uuid4())
    occ_id = str(uuid4())
    pool = FakePool(
        fetch_results={
            "FROM rag_retrieval_occurrences ro": [
                _scoped_row(chunk_id, doc_id, occ_id, "parent-a", "file://source.txt")
            ],
            "FROM rag_evidence_links e": [
                FakeRow(evidence_id="ev-scoped", document_id=doc_id, occurrence_id=occ_id)
            ],
        }
    )
    adapter = MCPReadOnlyAdapter(config=_small_config(), pool=pool)

    payload = await adapter.thr_get_chunk(
        {
            "tenant_id": "tenant-a",
            "chunk_id": chunk_id,
            "occurrence_id": occ_id,
            "document_id": doc_id,
            "collection": "collection-a",
        },
        _claims(),
    )

    assert payload["occurrence_id"] == occ_id
    scoped_sql = pool.fetch_calls[0][0]
    evidence_sql = pool.fetch_calls[1][0]
    assert "FROM rag_retrieval_occurrences ro" in scoped_sql
    assert "LEFT JOIN rag_document_collections" not in scoped_sql
    assert "EXISTS" in scoped_sql and "rag_document_collections" in scoped_sql
    assert "FROM rag_evidence_links e" in evidence_sql
    assert "e.occurrence_id = $3::uuid" in evidence_sql
    assert "e.document_id = $4::uuid" in evidence_sql
    assert pool.fetch_calls[0][1:] == (
        "tenant-a",
        chunk_id,
        occ_id,
        doc_id,
        "collection-a",
        None,
    )
    assert pool.fetch_calls[1][1:] == ("tenant-a", chunk_id, occ_id, doc_id, "collection-a", None)


@pytest.mark.asyncio
async def test_evidence_chunk_id_requires_real_parent_child_relation() -> None:
    parent_id = str(uuid4())
    child_id = str(uuid4())
    pool = FakePool(
        fetch_results={
            "FROM rag_retrieval_occurrences ro": [],
        }
    )
    adapter = MCPReadOnlyAdapter(config=_small_config(), pool=pool)

    payload = await adapter.thr_get_chunk(
        {"tenant_id": "tenant-a", "chunk_id": parent_id, "evidence_chunk_id": child_id},
        _claims(),
    )

    assert payload["error"]["code"] == "not_found"
    sql, *args = pool.fetch_calls[0]
    assert "ro.parent_id = $6::uuid OR ro.child_id = $6::uuid" in sql
    assert args == ["tenant-a", child_id, None, None, None, parent_id]


@pytest.mark.asyncio
async def test_occurrence_limit_detects_fifty_first_row_and_warns() -> None:
    chunk_id = str(uuid4())
    rows = [
        _scoped_row(chunk_id, str(uuid4()), str(uuid4()), f"parent-{index}", f"file://{index}.txt")
        for index in range(51)
    ]
    pool = FakePool(
        fetch_results={"FROM rag_retrieval_occurrences ro": rows, "FROM rag_evidence_links e": []}
    )
    adapter = MCPReadOnlyAdapter(
        config=RAGConfig(**{**_small_config().model_dump(), "rag_mcp_max_response_bytes": 100_000}),
        pool=pool,
    )

    payload = await adapter.thr_get_chunk(
        {"tenant_id": "tenant-a", "chunk_id": chunk_id, "collection": "shared"}, _claims()
    )

    assert len(payload["occurrences"]) == 50
    assert payload["warnings"] == [
        {
            "code": "occurrences_truncated",
            "message": "chunk reference matched more than 50 occurrences",
            "returned": 50,
        }
    ]
    assert "LIMIT 51" in pool.fetch_calls[0][0]


@pytest.mark.asyncio
async def test_image_cap_is_independent_from_text_chunk_cap_and_response_bound() -> None:
    image = b"0" * 64

    async def scoped_reader(
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None,
        occurrence_id: str | None,
        document_id: str | None,
        collection: str | None,
        include_image: bool,
    ) -> dict[str, Any]:
        assert include_image is True
        return {"chunk_id": chunk_id, "image_data": image, "metadata": {}}

    adapter = MCPReadOnlyAdapter(
        config=RAGConfig(
            **{
                **_small_config().model_dump(),
                "rag_mcp_max_chunk_bytes": 10,
                "rag_mcp_max_image_bytes": 128,
                "rag_mcp_max_response_bytes": 5_000,
            }
        ),
        chunk_reader=scoped_reader,
    )

    payload = await adapter.thr_get_chunk_image(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a", "max_bytes": 128}, _claims()
    )

    assert payload["bytes"] == 64
    assert payload["caps"]["max_image_bytes"] == 128
    assert payload["caps"]["max_response_bytes"] == 5_000


@pytest.mark.asyncio
async def test_chunk_image_tool_returns_authorized_scoped_image_with_mime_and_cap() -> None:
    chunk_id = str(uuid4())
    doc_id = str(uuid4())
    occ_id = str(uuid4())
    image = b"\x89PNG\r\n\x1a\n" + b"data"
    pool = FakePool(
        fetch_results={
            "FROM rag_retrieval_occurrences ro": [
                _scoped_row(
                    chunk_id,
                    doc_id,
                    occ_id,
                    "parent-a",
                    "file://image.png",
                    image_data=image,
                    modality="image",
                    metadata={"source_path": "/srv/private/image.png"},
                )
            ],
            "FROM rag_evidence_links": [FakeRow(evidence_id="ev-a", metadata={})],
        }
    )
    adapter = MCPReadOnlyAdapter(
        config=RAGConfig(
            **{
                **_small_config().model_dump(),
                "rag_mcp_max_chunk_bytes": 20,
                "rag_mcp_max_image_bytes": 4096,
            }
        ),
        pool=pool,
    )

    payload = await adapter.thr_get_chunk_image(
        {
            "tenant_id": "tenant-a",
            "chunk_id": chunk_id,
            "occurrence_id": occ_id,
            "document_id": doc_id,
            "collection": "images",
            "max_bytes": 20,
        },
        _claims(),
    )

    assert payload["mime_type"] == "image/png"
    assert base64.b64decode(payload["image_base64"]) == image
    assert payload["bytes"] == len(image)
    assert payload["stored_bytes"] == len(image)
    assert payload["stored_image_sha256"] == hashlib.sha256(image).hexdigest()
    assert payload["delivered_image_sha256"] == hashlib.sha256(image).hexdigest()
    assert payload["delivery_transform"]["normalized"] is False
    assert payload["metadata"]["source_path"] == "image.png"
    assert payload["provenance"]["evidence"][0]["evidence_id"] == "ev-a"


@pytest.mark.asyncio
async def test_chunk_image_tool_rejects_images_above_mcp_cap() -> None:
    async def scoped_reader(
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None,
        occurrence_id: str | None,
        document_id: str | None,
        collection: str | None,
        include_image: bool,
    ) -> dict[str, Any]:
        assert include_image is True
        return {"chunk_id": chunk_id, "image_data": b"01234567890", "metadata": {}}

    adapter = MCPReadOnlyAdapter(config=_small_config(), chunk_reader=scoped_reader)

    payload = await adapter.thr_get_chunk_image(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a", "max_bytes": 10}, _claims()
    )

    assert payload["error"]["code"] == "cap_exceeded"
    assert payload["error"]["status"] == 413


@pytest.mark.asyncio
async def test_chunk_image_tool_delivers_deterministic_preview_under_mcp_cap() -> None:
    image_mod = pytest.importorskip("PIL.Image")
    width = height = 640
    payload = _deterministic_bytes(width * height * 3, seed=b"mcp-preview")
    source = image_mod.frombytes("RGB", (width, height), payload)
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    stored_image = buffer.getvalue()
    assert len(stored_image) > 128 * 1024

    async def scoped_reader(
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None,
        occurrence_id: str | None,
        document_id: str | None,
        collection: str | None,
        include_image: bool,
    ) -> dict[str, Any]:
        assert include_image is True
        return {
            "chunk_id": chunk_id,
            "image_data": stored_image,
            "metadata": {"encoded_format": "PNG", "width": width, "height": height},
        }

    adapter = MCPReadOnlyAdapter(
        config=RAGConfig(
            **{
                **_small_config().model_dump(),
                "rag_mcp_max_image_bytes": 128 * 1024,
                "rag_mcp_max_response_bytes": 1_000_000,
            }
        ),
        chunk_reader=scoped_reader,
    )

    first = await adapter.thr_get_chunk_image(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a"}, _claims()
    )
    second = await adapter.thr_get_chunk_image(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a"}, _claims()
    )

    delivered = base64.b64decode(first["image_base64"])
    assert first["bytes"] <= 128 * 1024
    assert first["stored_bytes"] == len(stored_image)
    assert first["stored_image_sha256"] == hashlib.sha256(stored_image).hexdigest()
    assert first["delivered_image_sha256"] == hashlib.sha256(delivered).hexdigest()
    assert first["delivery_transform"]["normalized"] is True
    assert first["delivery_transform"]["source_sha256"] == first["stored_image_sha256"]
    assert first["image_base64"] == second["image_base64"]
    assert first["delivered_image_sha256"] == second["delivered_image_sha256"]


def _deterministic_bytes(size: int, *, seed: bytes) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(output[:size])


@pytest.mark.asyncio
async def test_multi_get_accepts_scoped_refs_and_applies_default_collection() -> None:
    calls: list[dict[str, Any]] = []

    async def scoped_reader(
        tenant_id: str,
        chunk_id: str,
        *,
        evidence_chunk_id: str | None,
        occurrence_id: str | None,
        document_id: str | None,
        collection: str | None,
        include_image: bool,
    ) -> dict[str, Any]:
        calls.append(
            {
                "chunk_id": chunk_id,
                "evidence_chunk_id": evidence_chunk_id,
                "occurrence_id": occurrence_id,
                "document_id": document_id,
                "collection": collection,
                "include_image": include_image,
            }
        )
        return {"chunk_id": chunk_id, "text": chunk_id, "metadata": {}, "provenance": {}}

    adapter = MCPReadOnlyAdapter(config=_small_config(), chunk_reader=scoped_reader)

    payload = await adapter.thr_multi_get(
        {
            "tenant_id": "tenant-a",
            "collection": "default-collection",
            "chunk_refs": [
                {"chunk_id": "parent-a", "evidence_chunk_id": "child-a"},
                {"chunk_id": "child-b", "collection": "override-collection"},
            ],
        },
        _claims(),
    )

    assert "error" not in payload
    assert [item["chunk_id"] for item in payload["items"]] == ["parent-a", "child-b"]
    assert calls == [
        {
            "chunk_id": "parent-a",
            "evidence_chunk_id": "child-a",
            "occurrence_id": None,
            "document_id": None,
            "collection": "default-collection",
            "include_image": False,
        },
        {
            "chunk_id": "child-b",
            "evidence_chunk_id": None,
            "occurrence_id": None,
            "document_id": None,
            "collection": "override-collection",
            "include_image": False,
        },
    ]


class FakeRetrievalService:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.requests: list[Any] = []

    async def retrieve(self, request: Any) -> RetrievalResult:
        self.requests.append(request)
        return RetrievalResult(query=request.query, results=self.results, metadata={})

    async def close(self) -> None:
        return None


class FakeRow(dict[str, Any]):
    def __getattr__(self, name: str) -> Any:
        return self[name]


class FakeConnection:
    def __init__(self, pool: FakePool) -> None:
        self.pool = pool

    async def fetch(self, sql: str, *args: Any) -> list[FakeRow]:
        self.pool.fetch_calls.append((sql, *args))
        # Match the outer query before nested provenance scope subqueries.
        matches = [
            (sql.index(marker), rows)
            for marker, rows in self.pool.fetch_results.items()
            if marker in sql
        ]
        return list(min(matches, key=lambda item: item[0])[1]) if matches else []

    async def fetchrow(self, sql: str, *args: Any) -> FakeRow | None:
        self.pool.fetchrow_calls.append((sql, *args))
        for marker, row in self.pool.fetchrow_results.items():
            if marker in sql:
                return row
        rows = await self.fetch(sql, *args)
        return rows[0] if rows else None


class FakeAcquire:
    def __init__(self, pool: FakePool) -> None:
        self.pool = pool

    async def __aenter__(self) -> FakeConnection:
        return FakeConnection(self.pool)

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(
        self,
        *,
        fetch_results: Mapping[str, Sequence[FakeRow]],
        fetchrow_results: Mapping[str, FakeRow | None] | None = None,
    ) -> None:
        self.fetch_results = fetch_results
        self.fetchrow_results = dict(fetchrow_results or {})
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self)


async def _chunk_reader(tenant_id: str, chunk_id: str) -> dict[str, Any] | None:
    assert tenant_id == "tenant-a"
    if chunk_id == "missing":
        return None
    return {"chunk_id": chunk_id, "text": "legacy text", "metadata": {}, "provenance": {}}


def _scoped_row(
    chunk_id: str,
    document_id: str,
    occurrence_id: str,
    parent_id: str,
    source_uri: str,
    *,
    image_data: bytes | None = None,
    modality: str = "text",
    metadata: Mapping[str, Any] | None = None,
) -> FakeRow:
    return FakeRow(
        evidence_chunk_id=chunk_id,
        chunk_id=chunk_id,
        document_id=document_id,
        parent_id=parent_id,
        text="shared text",
        page=1,
        modality=modality,
        metadata=dict(metadata or {}),
        image_data=image_data,
        title="Doc",
        file_name="doc.txt",
        collection="shared",
        source_uri=source_uri,
        occurrence_id=occurrence_id,
        occurrence_document_id=document_id,
        occurrence_parent_id=parent_id,
        occurrence_page=1,
        start_char_offset=0,
        end_char_offset=5,
    )


def _small_config() -> RAGConfig:
    return RAGConfig(
        default_tenant_id="tenant-a",
        rag_mcp_max_top_k=2,
        rag_mcp_max_chunk_bytes=10,
        rag_mcp_max_multi_get_count=2,
        rag_mcp_max_graph_depth=1,
        rag_mcp_max_graph_nodes=2,
        rag_mcp_max_graph_edges=2,
        rag_mcp_timeout_ms=1000,
        rag_mcp_max_response_bytes=10_000,
        rag_lexical_enabled=False,
        rag_semantic_enabled=False,
        rag_graph_enabled=False,
    )


def _claims() -> MCPSessionClaims:
    return MCPSessionClaims(subject_id="subject-a", allowed_tenant_ids=("tenant-a",))


def test_mcp_server_formats_chunk_image_as_real_mcp_image_content() -> None:
    from mcp.types import CallToolResult, ImageContent, TextContent

    from triple_hybrid_rag.mcp_server import _format_call_tool_result

    result = _format_call_tool_result(
        "thr_get_chunk_image",
        {
            "chunk_id": "chunk-a",
            "mime_type": "image/png",
            "image_base64": "aW1hZ2UtYnl0ZXM=",
            "bytes": 11,
        },
        call_tool_result_cls=CallToolResult,
        text_content_cls=TextContent,
        image_content_cls=ImageContent,
    )

    assert result.isError is False
    text, image = result.content
    assert isinstance(text, TextContent)
    assert isinstance(image, ImageContent)
    assert "image_base64" not in text.text
    assert "aW1hZ2UtYnl0ZXM=" not in text.text
    assert image.data == "aW1hZ2UtYnl0ZXM="
    assert image.mimeType == "image/png"
