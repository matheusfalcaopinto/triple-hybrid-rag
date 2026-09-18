# ruff: noqa: E402
# pyright: reportAny=false, reportExplicitAny=false, reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false, reportUnannotatedClassAttribute=false, reportUnusedParameter=false

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

import pytest

pytest.importorskip("openai")

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims
from triple_hybrid_rag.retrieval.service import RetrievalServiceRequest
from triple_hybrid_rag.types import RetrievalResult, SearchChannel, SearchResult


@pytest.mark.asyncio
async def test_thr_query_delegates_to_retrieval_with_caps_and_redaction() -> None:
    service = FakeRetrievalService()
    adapter = MCPReadOnlyAdapter(config=_small_config(), retrieval_service_factory=lambda: service)

    payload = await adapter.thr_query(
        {
            "tenant_id": "tenant-a",
            "query": "what is alpha?",
            "top_k": 50,
            "trace_id": "trace-secret",
            "collection": "default",
        },
        _claims(),
    )

    assert "error" not in payload
    assert service.requests[0].tenant_id == "tenant-a"
    assert service.requests[0].top_k == 2
    assert service.requests[0].subject is not None
    assert service.requests[0].subject.allowed_tenant_ids == ("tenant-a",)
    assert len(payload["search_results"]) == 2
    assert payload["search_results"][0]["document_content"].encode("utf-8") == b"Alpha cont"
    assert payload["caps"] == {"top_k": 2, "max_top_k": 2}
    assert payload["warnings"][-1] == {
        "code": "cap_clipped",
        "field": "top_k",
        "requested": 50,
        "effective": 2,
    }
    assert "sk-live-secret" not in str(payload)
    assert "Authorization" not in str(payload)
    assert service.closed is True


@pytest.mark.asyncio
async def test_all_tenant_scoped_tools_deny_wrong_tenant_without_content_leakage() -> None:
    async def chunk_reader(tenant_id: str, chunk_id: str) -> dict[str, Any]:
        return {"chunk_id": chunk_id, "document_id": "doc", "text": "should not leak"}

    adapter = MCPReadOnlyAdapter(config=_small_config(), chunk_reader=chunk_reader)
    claims = MCPSessionClaims(subject_id="subject", allowed_tenant_ids=("tenant-a",))

    cases: list[tuple[str, dict[str, Any]]] = [
        ("thr_query", {"tenant_id": "tenant-b", "query": "q"}),
        ("thr_get_chunk", {"tenant_id": "tenant-b", "chunk_id": "chunk-a"}),
        ("thr_multi_get", {"tenant_id": "tenant-b", "chunk_ids": ["chunk-a"]}),
        ("thr_graph_neighbors", {"tenant_id": "tenant-b", "entity_id": "entity-a"}),
        ("thr_provenance_check", {"tenant_id": "tenant-b", "chunk_id": "chunk-a"}),
        ("thr_eval_gate_status", {"tenant_id": "tenant-b"}),
        ("thr_ingestion_status", {"tenant_id": "tenant-b"}),
    ]

    for tool_name, arguments in cases:
        payload = await adapter.call_tool(tool_name, arguments, claims)
        assert payload["error"]["code"] == "subject_tenant_not_allowed"
        assert payload["error"]["status"] == 403
        assert "should not leak" not in str(payload)


@pytest.mark.asyncio
async def test_thr_get_chunk_caps_text_and_redacts_metadata_paths() -> None:
    adapter = MCPReadOnlyAdapter(
        config=_small_config(),
        chunk_reader=_chunk_reader,
    )

    payload = await adapter.thr_get_chunk(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a", "max_bytes": 99}, _claims()
    )

    assert payload["chunk_id"] == "chunk-a"
    assert payload["document_content"] == "secret doc"
    assert payload["caps"] == {"max_bytes": 10, "max_chunk_bytes": 10}
    assert payload["warnings"] == [
        {"code": "cap_clipped", "field": "max_bytes", "requested": 99, "effective": 10}
    ]
    assert payload["metadata"]["api_key"] == "<redacted>"
    assert "/srv/private/source.pdf" not in str(payload)
    assert payload["metadata"]["source_path"] == "source.pdf"
    assert "provider_internal_trace" not in payload["metadata"]


@pytest.mark.asyncio
async def test_thr_multi_get_preserves_order_and_returns_per_item_errors() -> None:
    adapter = MCPReadOnlyAdapter(
        config=RAGConfig(**{**_small_config().model_dump(), "rag_mcp_max_multi_get_count": 3}),
        chunk_reader=_chunk_reader,
    )

    payload = await adapter.thr_multi_get(
        {
            "tenant_id": "tenant-a",
            "chunk_ids": ["chunk-a", "missing", "chunk-b"],
            "max_bytes_per_chunk": 5,
        },
        _claims(),
    )

    assert [item["chunk_id"] for item in payload["items"]] == ["chunk-a", "missing", "chunk-b"]
    assert payload["items"][0]["document_content"] == "secre"
    assert payload["items"][1]["error"]["code"] == "not_found"
    assert payload["errors"][0]["code"] == "not_found"


@pytest.mark.asyncio
async def test_thr_multi_get_rejects_count_above_cap() -> None:
    adapter = MCPReadOnlyAdapter(config=_small_config())

    payload = await adapter.thr_multi_get(
        {"tenant_id": "tenant-a", "chunk_ids": ["a", "b", "c"]}, _claims()
    )

    assert payload["error"]["code"] == "cap_exceeded"
    assert payload["error"]["details"]["cap"] == 2


@pytest.mark.asyncio
async def test_thr_graph_neighbors_caps_nodes_edges_and_reports_truncation() -> None:
    async def graph_reader(
        tenant_id: str, entity_id: str, depth: int, max_nodes: int, max_edges: int
    ) -> dict[str, Any]:
        assert tenant_id == "tenant-a"
        assert entity_id == "entity-a"
        assert depth == 1
        assert max_nodes == 2
        assert max_edges == 2
        return {
            "nodes": [{"id": "n1"}, {"id": "n2"}, {"id": "n3"}],
            "edges": [{"id": "e1"}, {"id": "e2"}, {"id": "e3"}],
        }

    adapter = MCPReadOnlyAdapter(
        config=_small_config(graph_enabled=True), graph_reader=graph_reader
    )

    payload = await adapter.thr_graph_neighbors(
        {"tenant_id": "tenant-a", "entity_id": "entity-a", "depth": 99, "max_nodes": 99},
        _claims(),
    )

    assert [node["id"] for node in payload["nodes"]] == ["n1", "n2"]
    assert [edge["id"] for edge in payload["edges"]] == ["e1", "e2"]
    assert payload["truncated"] is True
    assert payload["caps"] == {"depth": 1, "max_nodes": 2, "max_edges": 2}
    assert payload["warnings"] == [
        {"code": "cap_clipped", "field": "depth", "requested": 99, "effective": 1},
        {"code": "cap_clipped", "field": "max_nodes", "requested": 99, "effective": 2},
    ]


@pytest.mark.asyncio
async def test_thr_graph_neighbors_defaults_to_canonical_neighborhood_seam() -> None:
    pool = FakePool(
        fetch_results={
            "WITH RECURSIVE walk": [
                FakeRow(
                    id="edge-1",
                    subject_entity_id="entity-a",
                    object_entity_id="entity-b",
                    relation_type="RELATED_TO",
                    confidence=0.9,
                    document_id="doc-a",
                    source_parent_id="parent-a",
                    metadata={"safe": True},
                )
            ]
        }
    )
    adapter = MCPReadOnlyAdapter(config=_small_config(graph_enabled=True), pool=pool)

    payload = await adapter.thr_graph_neighbors(
        {"tenant_id": "tenant-a", "entity_id": "entity-a", "depth": 1}, _claims()
    )

    assert payload["edges"][0]["id"] == "edge-1"
    assert payload["edges"][0]["source"] == "entity-a"
    assert payload["edges"][0]["target"] == "entity-b"
    assert payload["nodes"] == [
        {"id": "entity-a", "name": "entity-a"},
        {"id": "entity-b", "name": "entity-b"},
    ]
    assert pool.fetch_calls[0][1:4] == ("tenant-a", "entity-a", 1)


@pytest.mark.asyncio
async def test_thr_schema_validate_validates_only_bundled_known_schemas() -> None:
    adapter = MCPReadOnlyAdapter(config=_small_config())

    valid = await adapter.thr_schema_validate(
        {"schema_name": "thr_query", "payload": {"query": "hello"}}, _claims()
    )
    invalid = await adapter.thr_schema_validate(
        {"schema_name": "unknown", "payload": {}}, _claims()
    )
    missing = await adapter.thr_schema_validate(
        {"schema_name": "thr_get_chunk", "payload": {}}, _claims()
    )

    assert valid == {"valid": True, "errors": []}
    assert invalid["valid"] is False
    assert invalid["errors"][0]["path"] == "schema_name"
    assert missing["valid"] is False
    assert missing["errors"][0]["path"] == "chunk_id"


@pytest.mark.asyncio
async def test_thr_provenance_check_uses_readonly_status_seam() -> None:
    async def provenance_reader(tenant_id: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        assert tenant_id == "tenant-a"
        assert arguments["chunk_id"] == "chunk-a"
        return {
            "status": "consistent",
            "checks": [{"kind": "chunk", "present": True}],
            "warnings": [{"secret_token": "raw-secret"}],
        }

    adapter = MCPReadOnlyAdapter(config=_small_config(), provenance_reader=provenance_reader)

    payload = await adapter.thr_provenance_check(
        {"tenant_id": "tenant-a", "chunk_id": "chunk-a"}, _claims()
    )

    assert payload["status"] == "consistent"
    assert payload["checks"] == [{"kind": "chunk", "present": True}]
    assert payload["warnings"][0]["secret_token"] == "<redacted>"


@pytest.mark.asyncio
async def test_thr_eval_gate_status_filters_existing_read_model() -> None:
    async def eval_reader(tenant_id: str, gate_name: str | None) -> dict[str, Any]:
        assert tenant_id == "tenant-a"
        assert gate_name == "retrieval_quality"
        return {
            "gates": [{"name": gate_name, "status": "passing", "api_key": "secret"}],
            "computed_at": "2026-05-06T00:00:00+00:00",
        }

    adapter = MCPReadOnlyAdapter(config=_small_config(), eval_reader=eval_reader)

    payload = await adapter.thr_eval_gate_status(
        {"tenant_id": "tenant-a", "gate_name": "retrieval_quality"}, _claims()
    )

    assert payload["gates"][0]["name"] == "retrieval_quality"
    assert payload["gates"][0]["api_key"] == "<redacted>"
    assert payload["computed_at"] == "2026-05-06T00:00:00+00:00"


@pytest.mark.asyncio
async def test_thr_eval_gate_status_defaults_to_durable_gate_read_model() -> None:
    pool = FakePool(
        fetch_results={
            "FROM rag_eval_gates": [
                FakeRow(
                    gate_id="gate-a",
                    name="retrieval_quality",
                    status="passing",
                    required_for=["query"],
                    latest_run_id="run-a",
                    metrics={"recall": 1.0},
                    metadata={"api_key": "secret"},
                    updated_at="2026-05-06T00:00:00+00:00",
                )
            ]
        }
    )
    adapter = MCPReadOnlyAdapter(config=_small_config(), pool=pool)

    payload = await adapter.thr_eval_gate_status(
        {"tenant_id": "tenant-a", "gate_name": "retrieval_quality"}, _claims()
    )

    assert payload["gates"][0]["name"] == "retrieval_quality"
    assert payload["gates"][0]["metadata"]["api_key"] == "<redacted>"
    assert "AND name = $2" in pool.fetch_calls[0][0]


@pytest.mark.asyncio
async def test_thr_ingestion_status_is_readonly_status_view() -> None:
    async def ingestion_reader(
        tenant_id: str, job_id: str | None, document_id: str | None
    ) -> dict[str, Any]:
        assert tenant_id == "tenant-a"
        assert job_id == "job-a"
        assert document_id == "doc-a"
        return {
            "jobs": [{"job_id": job_id, "status": "completed", "secret": "raw"}],
            "documents": [{"document_id": document_id, "ingestion_status": "completed"}],
        }

    adapter = MCPReadOnlyAdapter(config=_small_config(), ingestion_reader=ingestion_reader)

    payload = await adapter.thr_ingestion_status(
        {"tenant_id": "tenant-a", "job_id": "job-a", "document_id": "doc-a"}, _claims()
    )

    assert payload["jobs"][0]["job_id"] == "job-a"
    assert payload["jobs"][0]["secret"] == "<redacted>"
    assert payload["documents"][0]["document_id"] == "doc-a"


@pytest.mark.asyncio
async def test_thr_ingestion_status_defaults_to_durable_job_and_document_reads() -> None:
    pool = FakePool(
        fetch_results={
            "FROM rag_workflow_jobs": [
                FakeRow(
                    job_id="job-a",
                    workflow_name="dashboard_ingestion",
                    status="completed",
                    active_step="done",
                    completed_steps=["receipt"],
                    payload={"safe": True},
                    metadata={"secret": "raw"},
                    error=None,
                    created_at="2026-05-06T00:00:00+00:00",
                    updated_at="2026-05-06T00:00:00+00:00",
                )
            ],
            "FROM rag_documents": [
                FakeRow(
                    document_id="doc-a",
                    file_name="doc.pdf",
                    title="Doc",
                    collection="default",
                    ingestion_status="completed",
                    metadata={"source_path": "/srv/private/doc.pdf"},
                    created_at="2026-05-06T00:00:00+00:00",
                    updated_at="2026-05-06T00:00:00+00:00",
                )
            ],
        }
    )
    adapter = MCPReadOnlyAdapter(config=_small_config(), pool=pool)

    payload = await adapter.thr_ingestion_status(
        {"tenant_id": "tenant-a", "job_id": "job-a", "document_id": "doc-a"}, _claims()
    )

    assert payload["jobs"][0]["job_id"] == "job-a"
    assert payload["jobs"][0]["metadata"]["secret"] == "<redacted>"
    assert payload["documents"][0]["metadata"]["source_path"] == "doc.pdf"
    assert "job_id = $2" in pool.fetch_calls[0][0]
    assert "id = $2" in pool.fetch_calls[1][0]


@pytest.mark.asyncio
async def test_unknown_tool_returns_structured_error() -> None:
    adapter = MCPReadOnlyAdapter(config=_small_config())

    payload = await adapter.call_tool("thr_delete_all", {}, _claims())

    assert payload["error"] == {
        "code": "unknown_tool",
        "message": "Unknown MCP tool 'thr_delete_all'",
        "status": 404,
    }


class FakeRetrievalService:
    def __init__(self) -> None:
        self.requests: list[RetrievalServiceRequest] = []
        self.closed = False

    async def retrieve(self, request: RetrievalServiceRequest) -> RetrievalResult:
        self.requests.append(request)
        return RetrievalResult(
            query=request.query,
            results=[
                _result("Alpha content from /srv/private/a.txt", channel=SearchChannel.SEMANTIC),
                _result("Beta content", channel=SearchChannel.LEXICAL),
                _result("Gamma content", channel=SearchChannel.GRAPH),
            ],
            metadata={
                "trace_id": request.trace_id,
                "citations": [{"citation_id": "c1"}],
                "warnings": [{"reason": "none"}],
                "provider": {"api_key": "sk-live-secret"},
                "query_trace": {"Authorization": "Bearer raw"},
            },
        )

    async def close(self) -> None:
        self.closed = True


class FakeRow(dict[str, Any]):
    def __getattr__(self, name: str) -> Any:
        return self[name]


class FakeConnection:
    def __init__(self, pool: FakePool) -> None:
        self.pool = pool

    async def fetch(self, sql: str, *args: Any) -> list[FakeRow]:
        self.pool.fetch_calls.append((sql, *args))
        for marker, rows in self.pool.fetch_results.items():
            if marker in sql:
                return list(rows)
        return []


class FakeAcquire:
    def __init__(self, pool: FakePool) -> None:
        self.pool = pool

    async def __aenter__(self) -> FakeConnection:
        return FakeConnection(self.pool)

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self, *, fetch_results: Mapping[str, Sequence[FakeRow]]) -> None:
        self.fetch_results = fetch_results
        self.fetch_calls: list[tuple[Any, ...]] = []

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self)


async def _chunk_reader(tenant_id: str, chunk_id: str) -> dict[str, Any] | None:
    assert tenant_id == "tenant-a"
    if chunk_id == "missing":
        return None
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-a",
        "text": "secret document text",
        "metadata": {
            "source_path": "/srv/private/source.pdf",
            "api_key": "sk-secret",
            "provider_internal_trace": "raw provider span",
        },
        "provenance": {"evidence": [{"evidence_id": "ev-a"}]},
    }


def _result(text: str, *, channel: SearchChannel) -> SearchResult:
    return SearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        text=text,
        source_channel=channel,
        final_score=0.7,
        metadata={"source_path": "/srv/private/source.pdf", "api_key": "secret"},
    )


def _small_config(*, graph_enabled: bool = False) -> RAGConfig:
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
        rag_graph_enabled=graph_enabled,
    )


def _claims() -> MCPSessionClaims:
    return MCPSessionClaims(subject_id="subject-a", allowed_tenant_ids=("tenant-a",))
