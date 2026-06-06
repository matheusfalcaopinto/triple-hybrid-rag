# ruff: noqa: E402

"""End-to-end no-network platform flow across canonical service seams."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    PageRange,
    SpanOffsets,
)
from triple_hybrid_rag.ingestion.ingest import IngestResult, IngestStats
from triple_hybrid_rag.ingestion.service import (
    CANONICAL_INGESTION_STAGES,
    CHUNKING_STAGE,
    EMBEDDING_STAGE,
    OCR_STAGE,
    PARSING_STAGE,
    STORAGE_STAGE,
    CanonicalIngestionService,
    IngestionServiceRequest,
    IngestionWorkflowContext,
    InMemoryIngestionJobStore,
)
from triple_hybrid_rag.observability import RedactedObservabilityService
from triple_hybrid_rag.policy import TenantPolicyService
from triple_hybrid_rag.provenance import ProvenanceRepository
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService
from triple_hybrid_rag.types import QueryPlan, SearchResult

TENANT_ID = "tenant-a"
TENANT_HEADERS = {
    "X-Tenant-ID": TENANT_ID,
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": TENANT_ID,
}
DOCUMENT_TEXT = "Refund policy requires a receipt within 30 days for store credit."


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
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_fake_provider_module() -> ModuleType:
    module_path = Path(__file__).resolve().parent / "contracts" / "fake_providers.py"
    spec = importlib.util.spec_from_file_location("task31_fake_providers", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load fake provider module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_backend_task31_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _PlatformIngestionStrategy:
    def __init__(
        self,
        *,
        bundle: Any,
        provenance: ProvenanceRepository,
        vector_store: Any,
        lexical_documents: list[str],
    ) -> None:
        self.bundle = bundle
        self.provenance = provenance
        self.vector_store = vector_store
        self.lexical_documents = lexical_documents
        self.calls: list[str] = []

    async def parse(self, context: IngestionWorkflowContext) -> None:
        self.calls.append(PARSING_STAGE)
        content = Path(context.request.file_path).read_bytes()
        _parsed_receipt, pages = await self.bundle.parser.parse_document(
            content,
            tenant_id=context.request.tenant_id,
            source_uri=str(context.request.file_path),
        )
        for page in pages:
            page_for_receipt = replace(page, document_id=str(context.state.document_id))
            await self.provenance.put_page_artifact(page_for_receipt)
        context.stage_outputs[PARSING_STAGE] = {"pages": pages, "text": pages[0].metadata["text"]}

    async def process_ocr(self, context: IngestionWorkflowContext) -> None:
        self.calls.append(OCR_STAGE)
        ocr_page = await self.bundle.ocr.ocr_image(
            b"fake-image-bytes",
            tenant_id=context.request.tenant_id,
            document_id=str(context.state.document_id),
        )
        await self.provenance.put_page_artifact(ocr_page)
        context.stage_outputs[OCR_STAGE] = {"ocr_text": ocr_page.metadata["text"]}

    async def chunk(self, context: IngestionWorkflowContext) -> None:
        self.calls.append(CHUNKING_STAGE)
        chunk = ChunkArtifact(
            chunk_id="chunk-platform-refunds",
            document_id=str(context.state.document_id),
            tenant_id=context.request.tenant_id,
            page_range=PageRange(page_start=1, page_end=1),
            heading_path=["Refund Policy"],
            family=ChunkFamily.TEXT,
            text=DOCUMENT_TEXT,
            span_offsets=SpanOffsets(
                page_start=1, page_end=1, char_start=0, char_end=len(DOCUMENT_TEXT)
            ),
            token_count=len(DOCUMENT_TEXT.split()),
            content_hash=hashlib.sha256(DOCUMENT_TEXT.encode()).hexdigest(),
            parent_chunk_id="parent-platform-refunds",
            metadata={
                "collection": context.request.collection,
                "source_uri": str(context.request.file_path),
            },
        )
        await self.provenance.put_chunk_artifact(chunk)
        context.stage_outputs[CHUNKING_STAGE] = {"chunks": [chunk]}

    async def embed(self, context: IngestionWorkflowContext) -> None:
        self.calls.append(EMBEDDING_STAGE)
        chunks = cast(list[ChunkArtifact], context.stage_outputs[CHUNKING_STAGE]["chunks"])
        embeddings = await self.bundle.embedding.embed(
            [chunk.text for chunk in chunks],
            tenant_id=context.request.tenant_id,
        )
        aligned_embeddings = [
            replace(
                embedding,
                owner_id=chunks[index].chunk_id,
                chunk_id=chunks[index].chunk_id,
                document_id=chunks[index].document_id,
                metadata={
                    **embedding.metadata,
                    "text": chunks[index].text,
                    "collection": context.request.collection,
                    "source_uri": str(context.request.file_path),
                    "evidence_id": f"evidence-{chunks[index].chunk_id}",
                    "page_start": 1,
                    "page_end": 1,
                    "char_start": 0,
                    "char_end": len(chunks[index].text),
                    "span_text": chunks[index].text,
                },
            )
            for index, embedding in enumerate(embeddings)
        ]
        await self.provenance.upsert_embeddings(aligned_embeddings)
        await self.vector_store.upsert_embeddings(aligned_embeddings)
        context.stage_outputs[EMBEDDING_STAGE] = {"embeddings": aligned_embeddings}

    async def store(self, context: IngestionWorkflowContext) -> None:
        self.calls.append(STORAGE_STAGE)
        chunks = cast(list[ChunkArtifact], context.stage_outputs[CHUNKING_STAGE]["chunks"])
        self.lexical_documents.extend(chunk.text for chunk in chunks)
        context.legacy_result = IngestResult(
            success=True,
            source_document=Path(context.request.file_path).name,
            stats=IngestStats(
                documents_processed=1,
                pages_processed=2,
                parent_chunks=1,
                child_chunks=len(chunks),
                chunks_embedded=len(chunks),
                chunks_stored=len(chunks),
            ),
            chunk_ids=[chunk.chunk_id for chunk in chunks],
            parent_ids=["parent-platform-refunds"],
        )

    async def close(self) -> None:
        pass


class _FakeConnection:
    def __init__(self) -> None:
        self.execute_calls: list[tuple[Any, ...]] = []
        self.traces: dict[str, dict[str, Any]] = {}
        self.feedback: list[dict[str, Any]] = []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        sql = str(args[0]).lower()
        if "insert into rag_query_traces" in sql:
            self.traces[str(args[1])] = {
                "trace_id": args[1],
                "tenant_id": args[2],
                "query": args[3],
                "steps": args[4],
                "metadata": args[5],
            }
        if "insert into rag_dashboard_feedback" in sql:
            self.feedback.append(
                {
                    "feedback_id": args[1],
                    "tenant_id": args[2],
                    "trace_id": args[3],
                    "subject": args[4],
                    "target_kind": args[5],
                    "target_id": args[6],
                    "rating": args[7],
                    "outcome": args[8],
                    "comment": args[9],
                    "metadata": args[10],
                    "created_at": args[11],
                }
            )
        return "INSERT 0 1"

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        sql = str(args[0]).lower()
        if "from rag_query_traces" in sql:
            return list(self.traces.values())
        return []

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        sql = str(args[0]).lower()
        if "from rag_query_traces" in sql:
            return self.traces.get(str(args[2]))
        return None


class _FakeAcquire(AbstractAsyncContextManager[_FakeConnection]):
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _FakePool:
    def __init__(self) -> None:
        self.connection = _FakeConnection()

    def acquire(self) -> _FakeAcquire:
        return _FakeAcquire(self.connection)


class _FakeQueryPlanner:
    def __init__(self, _config: RAGConfig) -> None:
        pass

    async def plan(self, query: str) -> QueryPlan:
        return QueryPlan(
            original_query=query,
            keywords=["refund", "policy", "receipt"],
            semantic_query_text=query,
            semantic_top_k=3,
            lexical_top_k=3,
            graph_top_k=2,
            requires_graph=True,
        )

    def plan_advanced(self, query: str) -> Any:
        routes = {
            "dense": SimpleNamespace(enabled=True, candidate_cap=3, rerank_cap=3, max_depth=0),
            "sparse": SimpleNamespace(enabled=True, candidate_cap=3, rerank_cap=3, max_depth=0),
            "graph": SimpleNamespace(enabled=True, candidate_cap=2, rerank_cap=2, max_depth=2),
            "web": SimpleNamespace(enabled=False, candidate_cap=0, rerank_cap=0, max_depth=0),
        }
        return SimpleNamespace(
            routes=routes,
            max_cost=0.0,
            max_latency_ms=1000,
            to_dict=lambda: {
                "original_query": query,
                "routes": {
                    name: {
                        "enabled": route.enabled,
                        "candidate_cap": route.candidate_cap,
                        "rerank_cap": route.rerank_cap,
                    }
                    for name, route in routes.items()
                },
            },
        )


def _result_with_evidence(result: SearchResult, source_uri: str) -> SearchResult:
    result.metadata.update(
        {
            "tenant_id": TENANT_ID,
            "source_uri": source_uri,
            "title": "Refund Policy",
            "evidence_id": f"evidence-{result.chunk_id}",
            "page_start": 1,
            "page_end": 1,
            "char_start": 0,
            "char_end": len(DOCUMENT_TEXT),
            "span_text": DOCUMENT_TEXT,
        }
    )
    return result


@pytest.mark.asyncio
async def test_no_network_platform_flow_reaches_dashboard_feedback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_optional_dependency_stubs()
    fake_providers = _load_fake_provider_module()
    fake_providers.install_no_network_guard(monkeypatch)
    bundle = fake_providers.FakeProviderBundle()
    provenance = ProvenanceRepository()
    lexical_documents: list[str] = []
    source = tmp_path / "refund-policy.txt"
    source.write_text(DOCUMENT_TEXT, encoding="utf-8")
    strategy = _PlatformIngestionStrategy(
        bundle=bundle,
        provenance=provenance,
        vector_store=bundle.vector,
        lexical_documents=lexical_documents,
    )

    ingestion = CanonicalIngestionService(
        tenant_id=TENANT_ID,
        collection="policies",
        strategy=strategy,
        job_store=InMemoryIngestionJobStore(),
        provenance=provenance,
        object_storage=bundle.object_storage,
    )
    ingestion_result = await ingestion.ingest_file(
        IngestionServiceRequest(
            file_path=source,
            tenant_id=TENANT_ID,
            collection="policies",
            job_id="platform-flow-ingest",
        )
    )

    assert ingestion_result.success
    assert ingestion_result.completed_stages == list(CANONICAL_INGESTION_STAGES)
    assert ingestion_result.receipt is not None
    assert ingestion_result.receipt.object_ref in bundle.object_storage.objects
    assert strategy.calls == [
        PARSING_STAGE,
        OCR_STAGE,
        CHUNKING_STAGE,
        EMBEDDING_STAGE,
        STORAGE_STAGE,
    ]
    assert len(bundle.vector.embeddings) == 1
    assert lexical_documents == [DOCUMENT_TEXT]
    assert await provenance.evidence_for_owner(
        tenant_id=TENANT_ID,
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-platform-refunds",
    )

    async def semantic_search(query: str, *, top_k: int) -> Sequence[SearchResult]:
        embeddings = await bundle.embedding.embed([query], tenant_id=TENANT_ID)
        results = await bundle.vector.search_vector(
            embeddings[0].vector or [],
            tenant_id=TENANT_ID,
            top_k=top_k,
        )
        return [_result_with_evidence(result, str(source)) for result in results]

    async def lexical_search(query: str, *, top_k: int) -> Sequence[SearchResult]:
        bundle.lexical.documents = list(lexical_documents)
        results = await bundle.lexical.search_text(query, tenant_id=TENANT_ID, top_k=top_k)
        return [_result_with_evidence(result, str(source)) for result in results]

    async def graph_search(query: str, *, top_k: int) -> Sequence[SearchResult]:
        results = await bundle.graph.search_graph(query, tenant_id=TENANT_ID, top_k=top_k)
        for result in results:
            result.metadata["graph_paths"] = [
                {
                    "source": result.metadata["subject"],
                    "relation": result.metadata["predicate"],
                    "target": result.metadata["object"],
                }
            ]
            _result_with_evidence(result, str(source))
        return results

    trace_service = RedactedObservabilityService()
    config = RAGConfig(
        rag_query_planner_enabled=False,
        rag_lexical_enabled=True,
        rag_semantic_enabled=True,
        rag_graph_enabled=True,
        rag_rerank_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_final_top_k=3,
        rag_rerank_top_k=6,
        rag_embed_provider="fake",
        rag_rerank_provider="fake",
    )
    retrieval = CanonicalRetrievalService(
        config=config,
        query_planner=cast(Any, _FakeQueryPlanner(config)),
        semantic_search_fn=semantic_search,
        lexical_search_fn=lexical_search,
        graph_search_fn=graph_search,
        trace_service=trace_service,
    )
    retrieval_result = await retrieval.retrieve(
        __import__(
            "triple_hybrid_rag.retrieval.service", fromlist=["RetrievalServiceRequest"]
        ).RetrievalServiceRequest(
            query="What does the refund policy require for a receipt?",
            tenant_id=TENANT_ID,
            collection="policies",
            trace_id="trace-platform-flow",
            explain=True,
        )
    )

    assert retrieval_result.results
    assert retrieval_result.metadata["verification_status"] == "citations_ready"
    assert retrieval_result.metadata["citations"][0]["label"] == "[c1]"
    assert retrieval_result.metadata["evidence"]
    assert trace_service.query_traces[0].trace_id == "trace-platform-flow"
    assert retrieval_result.metadata["trace"]["channel_counts"] == {
        "lexical": 1,
        "semantic": 1,
        "graph": 2,
    }

    dashboard = _load_dashboard_main()
    pool = _FakePool()
    policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, TENANT_ID: {}}
    )
    dashboard.app.dependency_overrides[dashboard.get_db_pool] = lambda: pool
    dashboard.app.dependency_overrides[dashboard.get_policy_svc] = lambda: policy_service
    monkeypatch.setattr(dashboard, "get_settings", lambda: config)

    active_services: list[CanonicalRetrievalService] = []

    async def make_service(**_kwargs: Any) -> CanonicalRetrievalService:
        service = CanonicalRetrievalService(
            config=config,
            policy_service=policy_service,
            query_planner=cast(Any, _FakeQueryPlanner(config)),
            semantic_search_fn=semantic_search,
            lexical_search_fn=lexical_search,
            graph_search_fn=graph_search,
            trace_service=RedactedObservabilityService(),
        )
        active_services.append(service)
        return service

    class _DashboardRetrievalService:
        async def retrieve(self, request: Any) -> Any:
            service = await make_service()
            return await service.retrieve(request)

        async def close(self) -> None:
            if active_services:
                await active_services[-1].close()

    monkeypatch.setattr(
        dashboard, "create_retrieval_service", lambda **_kwargs: _DashboardRetrievalService()
    )
    client = TestClient(dashboard.app)

    try:
        query_response = client.post(
            "/v1/query",
            json={
                "query": "What does the refund policy require for a receipt?",
                "collection": "policies",
                "top_k": 3,
                "trace_id": "trace-dashboard-platform",
                "explain": True,
            },
            headers=TENANT_HEADERS,
        )
        trace_response = client.get("/v1/traces/trace-dashboard-platform", headers=TENANT_HEADERS)
        feedback_response = client.post(
            "/v1/feedback",
            json={
                "trace_id": "trace-dashboard-platform",
                "subject": "alice",
                "target_kind": "answer",
                "target_id": "answer-trace-dashboard-platform",
                "rating": 1,
                "outcome": "helpful",
                "comment": "useful answer with sk-test-secret",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        dashboard.app.dependency_overrides.clear()
        cast(Any, dashboard)._policy_service = None

    assert query_response.status_code == 200
    query_body = query_response.json()
    assert query_body["answer"] == ""
    assert query_body["answer_status"] == "retrieval_only"
    assert query_body["generation_status"] == "unconfigured"
    assert query_body["citations"][0]["label"] == "[c1]"
    assert query_body["evidence"]
    assert query_body["channels"] == {"semantic": 1, "lexical": 1, "graph": 2}
    assert query_body["graph_paths"]
    assert query_body["verification_status"] == "not_run"

    assert trace_response.status_code == 200
    assert trace_response.json()["trace"]["trace_id"] == "trace-dashboard-platform"
    assert "sk-test-secret" not in str(trace_response.json())

    assert feedback_response.status_code == 201
    feedback = feedback_response.json()["feedback"]
    assert feedback["tenant_id"] == TENANT_ID
    assert feedback["trace_id"] == "trace-dashboard-platform"
    assert feedback["comment"].startswith("sha256:")
    assert "sk-test-secret" not in str(feedback_response.json())
    assert pool.connection.feedback[0]["target_kind"] == "answer"
    assert fake_providers.lifecycle_totals(bundle.lifecycle_providers) == {
        provider.__class__.__name__: 0 for provider in bundle.lifecycle_providers
    }
