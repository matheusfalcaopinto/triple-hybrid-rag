from __future__ import annotations

import json
import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.citations import format_citations
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    EvidenceLink,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
)
from triple_hybrid_rag.provenance import ProvenanceRepository
from triple_hybrid_rag.types import Modality, QueryPlan, SearchChannel, SearchResult

_observability = import_module("triple_hybrid_rag.observability")
RedactedObservabilityService = cast(Any, _observability).RedactedObservabilityService
RequestIdMiddleware = cast(Any, _observability).RequestIdMiddleware
get_request_id = cast(Any, _observability).get_request_id
query_trace_to_dict = cast(Any, _observability).query_trace_to_dict


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "openai" not in sys.modules:
        fake_openai = ModuleType("openai")
        fake_openai_any = cast(Any, fake_openai)
        fake_openai_any.APIStatusError = Exception
        fake_openai_any.AsyncOpenAI = object
        sys.modules["openai"] = fake_openai
    if "tenacity" not in sys.modules:
        fake_tenacity = ModuleType("tenacity")
        fake_tenacity_any = cast(Any, fake_tenacity)
        fake_tenacity_any.retry = lambda *args, **kwargs: (lambda func: func)
        fake_tenacity_any.stop_after_attempt = lambda *_args, **_kwargs: None
        fake_tenacity_any.wait_exponential = lambda *_args, **_kwargs: None
        sys.modules["tenacity"] = fake_tenacity


def _evidence() -> EvidenceLink:
    return EvidenceLink(
        evidence_id="evidence-trace-1",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
        document_id="doc-1",
        chunk_id="chunk-1",
        span_offsets=SpanOffsets(page_start=2, page_end=2, char_start=4, char_end=42),
        weight=0.9,
        extractor_id="extractor-1",
        model_id="model-1",
        provider="semantic",
        provider_version="1",
        citation_label="[c1]",
        metadata={
            "span_text": "Refunds require an itemized receipt within 30 days.",
            "source_uri": "https://example.invalid/private/refunds.pdf",
        },
    )


@pytest.mark.asyncio
async def test_request_id_middleware_sets_uuid_header_state_and_context() -> None:
    seen_request_ids: list[str] = []

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        seen_request_ids.append(scope["state"]["request_id"])
        seen_request_ids.append(get_request_id())
        await send(
            {
                "type": "http.response.start",
                "status": 204,
                "headers": [],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    middleware = RequestIdMiddleware(app)
    await middleware(
        {"type": "http", "headers": [], "state": {}, "method": "GET", "path": "/health"},
        receive,
        send,
    )

    response_start = next(
        message for message in messages if message["type"] == "http.response.start"
    )
    headers = dict(response_start["headers"])
    request_id = headers[b"x-request-id"].decode("ascii")

    UUID(request_id)
    assert seen_request_ids == [request_id, request_id]


@pytest.mark.asyncio
async def test_redacted_query_trace_preserves_evidence_ids_and_persists() -> None:
    repository = ProvenanceRepository()
    service = RedactedObservabilityService(sink=repository)
    citations = format_citations([_evidence()], tenant_id="tenant-a")

    trace = service.build_query_trace(
        trace_id="trace-query-1",
        tenant_id="tenant-a",
        query="What private proof is required for a refund?",
        steps=[
            QueryTraceStep(
                step_id="retrieve-1",
                name="semantic",
                status=TraceStepStatus.COMPLETED,
                provider="jina",
                duration_ms=4.2,
                inputs={"query": "What private proof is required for a refund?"},
                outputs={"text": "Refunds require an itemized receipt within 30 days."},
            )
        ],
        citations=citations,
        metadata={
            "evidence_ids": ["evidence-trace-1"],
            "citation_ids": ["citation-1"],
            "source_span_ids": ["evidence-trace-1"],
        },
    )
    await service.record_query_trace(trace)

    stored = await repository.get_query_trace("tenant-a", "trace-query-1")
    assert stored is not None
    encoded = json.dumps(query_trace_to_dict(stored), sort_keys=True)

    assert stored.query.startswith("sha256:")
    assert "evidence-trace-1" in encoded
    assert "citation-1" in encoded
    assert "What private proof" not in encoded
    assert "Refunds require an itemized receipt" not in encoded
    assert "example.invalid/private" not in encoded


@pytest.mark.asyncio
async def test_canonical_retrieval_emits_redacted_query_trace_metadata() -> None:
    _install_optional_dependency_stubs()
    from triple_hybrid_rag.retrieval import service as retrieval_service

    config = RAGConfig(
        rag_lexical_enabled=False,
        rag_semantic_enabled=True,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=3,
    )
    query_planner = SimpleNamespace(
        plan=SimpleNamespace(
            __call__=None,
        )
    )

    async def plan(query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=["refund"],
            semantic_query_text=query,
            semantic_top_k=3,
            lexical_top_k=0,
            graph_top_k=0,
            weights={"lexical": 0.0, "semantic": 1.0, "graph": 0.0},
        )

    query_planner.plan = plan

    async def semantic_search(_query: str, top_k: int = 10) -> list[SearchResult]:
        result = SearchResult(
            chunk_id=uuid4(),
            parent_id=uuid4(),
            document_id=uuid4(),
            text="Refunds require an itemized receipt within 30 days.",
            page=2,
            modality=Modality.TEXT,
            source_channel=SearchChannel.SEMANTIC,
        )
        result.semantic_score = 0.9
        result.metadata.update(
            {
                "evidence_id": "evidence-retrieval-trace-1",
                "span_text": "Refunds require an itemized receipt within 30 days.",
                "source_uri": "https://example.invalid/private/refunds.pdf",
                "char_start": 0,
                "char_end": 54,
            }
        )
        return [result]

    trace_service = RedactedObservabilityService()
    service = retrieval_service.CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, query_planner),
        semantic_search_fn=semantic_search,
        trace_service=trace_service,
    )

    result = await service.retrieve(
        retrieval_service.RetrievalServiceRequest(
            query="What private proof is required for a refund?",
            tenant_id="tenant-a",
            explain=True,
            trace_id="trace-canonical-1",
        )
    )

    query_trace = result.metadata["query_trace"]
    encoded = json.dumps(query_trace, sort_keys=True)

    assert query_trace["trace_id"] == "trace-canonical-1"
    assert query_trace["query"].startswith("sha256:")
    assert "evidence-retrieval-trace-1" in encoded
    assert "citation-1" in encoded
    assert "What private proof" not in encoded
    assert "Refunds require an itemized receipt" not in encoded
    assert "example.invalid/private" not in encoded
    assert trace_service.query_traces[0].trace_id == "trace-canonical-1"
