"""Versioned dashboard API contract tests."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.harness import run_eval_suite
from triple_hybrid_rag.graph.backends import GraphBackendHealth, GraphEdge, GraphNode
from triple_hybrid_rag.policy import TenantPolicyService
from triple_hybrid_rag.types import QueryPlan, RetrievalResult, SearchChannel, SearchResult

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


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


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_backend_contracts_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeConnection:
    def __init__(self) -> None:
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.fetchval_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_workflow_jobs" in sql:
            return [
                {
                    "job_id": "job-contract",
                    "tenant_id": "tenant-a",
                    "workflow_name": "dashboard_ingestion",
                    "status": "completed",
                    "payload": {"file_name": "contract.txt", "file_type": "txt"},
                    "metadata": {"progress": 1.0},
                    "error": None,
                    "created_at": datetime(2026, 4, 29, 12, 0, 0),
                    "updated_at": datetime(2026, 4, 29, 12, 1, 0),
                }
            ]
        if "from rag_query_traces" in sql:
            return [
                {
                    "trace_id": "trace-contract",
                    "tenant_id": "tenant-a",
                    "query": "sha256:query",
                    "steps": [],
                    "metadata": {"dashboard_trace": {"trace_id": "trace-contract", "steps": []}},
                    "created_at": datetime(2026, 4, 29, 12, 0, 0),
                }
            ]
        if "from rag_documents" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000001"),
                    "tenant_id": "tenant-a",
                    "file_name": "contract.txt",
                    "collection": "general",
                    "title": "Contract Doc",
                    "ingestion_status": "completed",
                    "chunk_count": 2,
                    "created_at": datetime(2026, 4, 29, 12, 0, 0),
                }
            ]
        if "from rag_parent_chunks" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000031"),
                    "index_in_document": 0,
                    "text": "Parent contract text",
                    "token_count": 3,
                    "page_start": 1,
                    "section_heading": "Overview",
                }
            ]
        if "from rag_child_chunks c" in sql and "has_image" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000032"),
                    "parent_id": uuid.UUID("00000000-0000-0000-0000-000000000031"),
                    "index_in_parent": 0,
                    "text": "Child contract text",
                    "token_count": 3,
                    "page": 1,
                    "modality": "text",
                    "content_hash": "hash",
                    "has_image": True,
                }
            ]
        if "from rag_entities e" in sql and "join rag_entity_mentions" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "name": "Entity A",
                    "entity_type": "ORG",
                    "child_chunk_id": uuid.UUID("00000000-0000-0000-0000-000000000032"),
                    "char_start": 0,
                    "char_end": 8,
                    "confidence": 0.9,
                }
            ]
        if "where r.subject_entity_id" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000012"),
                    "relation_type": "RELATED_TO",
                    "confidence": 0.8,
                    "target_id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "target_name": "Entity A",
                    "target_type": "ORG",
                    "metadata": {},
                }
            ]
        if "where r.object_entity_id" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000013"),
                    "relation_type": "REFERENCES",
                    "confidence": 0.7,
                    "source_id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "source_name": "Entity A",
                    "source_type": "ORG",
                    "metadata": {},
                }
            ]
        if "from rag_relations r" in sql and "source_name" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000012"),
                    "subject_entity_id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "object_entity_id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "relation_type": "RELATED_TO",
                    "confidence": 0.8,
                    "source_name": "Entity A",
                    "source_type": "ORG",
                    "target_name": "Entity A",
                    "target_type": "ORG",
                    "metadata": {},
                }
            ]
        if "from rag_entity_mentions m" in sql and "chunk_text" in sql:
            return [
                {
                    "child_chunk_id": uuid.UUID("00000000-0000-0000-0000-000000000032"),
                    "char_start": 0,
                    "char_end": 8,
                    "confidence": 0.9,
                    "chunk_text": "Entity A appears in contract text",
                    "file_name": "contract.txt",
                }
            ]
        if "from rag_entities" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "name": "Entity A",
                    "entity_type": "ORG",
                    "mention_count": 1,
                    "metadata": {},
                }
            ]
        if "from rag_relations" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000012"),
                    "subject_entity_id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "object_entity_id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "relation_type": "RELATED_TO",
                    "confidence": 0.8,
                    "metadata": {},
                }
            ]
        if "from rag_eval_gates" in sql:
            return [
                {
                    "gate_id": "tenant-a:retrieval_quality",
                    "name": "retrieval_quality",
                    "status": "not_configured",
                    "required_for": ["query"],
                    "latest_run_id": None,
                    "metrics": {},
                    "metadata": {},
                    "updated_at": datetime(2026, 4, 29, 12, 0, 0),
                }
            ]
        return []

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_workflow_jobs" in sql:
            return {
                "job_id": args[2],
                "tenant_id": args[1],
                "workflow_name": "dashboard_ingestion",
                "status": "completed",
                "payload": {"file_name": "contract.txt", "file_type": "txt"},
                "metadata": {"progress": 1.0},
                "error": None,
                "created_at": datetime(2026, 4, 29, 12, 0, 0),
                "updated_at": datetime(2026, 4, 29, 12, 1, 0),
            }
        if "from rag_query_traces" in sql:
            return {
                "trace_id": args[2],
                "tenant_id": args[1],
                "query": "sha256:query",
                "steps": [],
                "metadata": {"dashboard_trace": {"trace_id": args[2], "steps": []}},
                "created_at": datetime(2026, 4, 29, 12, 0, 0),
            }
        if "select file_name, file_path from rag_documents" in sql:
            return {"file_name": "contract-download.txt", "file_path": None}
        if "select id, tenant_id, file_name, collection, title" in sql:
            return {
                "id": args[1],
                "tenant_id": args[2],
                "file_name": "contract.txt",
                "collection": "general",
                "title": "Contract Doc",
                "ingestion_status": "completed",
                "created_at": datetime(2026, 4, 29, 12, 0, 0),
                "updated_at": datetime(2026, 4, 29, 12, 1, 0),
            }
        if "select image_data, modality" in sql:
            return {"image_data": b"PNGDATA", "modality": "image"}
        if "select e.id, e.name, e.entity_type, e.tenant_id" in sql:
            return {
                "id": args[1],
                "name": "Entity A",
                "entity_type": "ORG",
                "tenant_id": args[2],
                "metadata": {},
            }
        return None

    async def fetchval(self, *args: Any) -> int:
        self.fetchval_calls.append(args)
        return 1

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "INSERT 0 1"


class FakeAcquire(AbstractAsyncContextManager[FakeConnection]):
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


class EntityExtractionWorkflowConnection(FakeConnection):
    def __init__(self) -> None:
        super().__init__()
        self.workflow_rows = [
            {
                "job_id": "job-extraction-nonzero",
                "tenant_id": "tenant-a",
                "workflow_name": "dashboard_ingestion",
                "status": "completed",
                "payload": {"file_name": "nonzero.txt", "file_type": "txt"},
                "metadata": {
                    "progress": 1.0,
                    # Contract: extraction fields may be persisted at workflow metadata level.
                    "entity_extraction_status": "succeeded",
                    "entity_extraction_result": {"entities": 2, "relations": 1},
                    "entity_extraction_error": None,
                },
                "error": None,
                "created_at": datetime(2026, 5, 7, 12, 0, 0),
                "updated_at": datetime(2026, 5, 7, 12, 1, 0),
            },
            {
                "job_id": "job-extraction-zero",
                "tenant_id": "tenant-a",
                "workflow_name": "dashboard_ingestion",
                "status": "completed",
                "payload": {"file_name": "zero.txt", "file_type": "txt"},
                "metadata": {
                    "progress": 1.0,
                    "entity_extraction_status": "succeeded",
                    "entity_extraction_result": {"entities": 0, "relations": 0},
                    "entity_extraction_error": None,
                },
                "error": None,
                "created_at": datetime(2026, 5, 7, 12, 2, 0),
                "updated_at": datetime(2026, 5, 7, 12, 3, 0),
            },
            {
                "job_id": "job-extraction-failed",
                "tenant_id": "tenant-a",
                "workflow_name": "dashboard_ingestion",
                "status": "completed",
                "payload": {"file_name": "failed.txt", "file_type": "txt"},
                "metadata": {
                    "progress": 1.0,
                    "entity_extraction_status": "failed",
                    "entity_extraction_result": None,
                    "entity_extraction_error": "extractor unavailable",
                },
                "error": None,
                "created_at": datetime(2026, 5, 7, 12, 4, 0),
                "updated_at": datetime(2026, 5, 7, 12, 5, 0),
            },
        ]

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        sql = str(args[0]).lower()
        if "from rag_workflow_jobs" in sql:
            return [dict(row) for row in self.workflow_rows]
        return await super().fetch(*args)

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        sql = str(args[0]).lower()
        if "from rag_workflow_jobs" in sql:
            job_id = str(args[2])
            return next((dict(row) for row in self.workflow_rows if row["job_id"] == job_id), None)
        return await super().fetchrow(*args)


class EntityExtractionWorkflowPool(FakePool):
    def __init__(self) -> None:
        super().__init__()
        self.connection = EntityExtractionWorkflowConnection()


class FakeRetrievalService:
    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.close_calls = 0

    async def retrieve(self, request: Any) -> RetrievalResult:
        self.requests.append(request)
        chunk_id = uuid.UUID("00000000-0000-0000-0000-000000000021")
        document_id = uuid.UUID("00000000-0000-0000-0000-000000000022")
        result = SearchResult(
            chunk_id=chunk_id,
            parent_id=chunk_id,
            document_id=document_id,
            text="Canonical answer evidence",
            semantic_score=0.9,
            graph_score=0.42,
            rrf_score=0.8,
            rerank_score=0.81,
            final_score=0.73,
            source_channel=SearchChannel.SEMANTIC,
            metadata={"tenant_id": "tenant-a", "evidence_id": "evidence-1"},
        )
        graph_result = SearchResult(
            chunk_id=uuid.UUID("00000000-0000-0000-0000-000000000023"),
            parent_id=uuid.UUID("00000000-0000-0000-0000-000000000023"),
            document_id=document_id,
            text="Graph evidence",
            graph_score=0.4,
            source_channel=SearchChannel.GRAPH,
            metadata={"graph_paths": [{"source": "Entity A", "target": "Entity B"}]},
        )
        return RetrievalResult(
            query=request.query,
            query_plan=QueryPlan(original_query=request.query),
            results=[result],
            semantic_results=[result],
            graph_results=[graph_result],
            metadata={
                "trace_id": "trace-contract",
                "trace": {
                    "channel_counts": {"semantic": 1, "lexical": 0, "graph": 1},
                    "warnings": [
                        {
                            "channel": "graph",
                            "stage": "search",
                            "reason": "TimeoutError",
                            "degraded": True,
                        }
                    ],
                },
                "evidence": {"evidence-1": {"evidence_id": "evidence-1"}},
                "citations": [{"citation_id": "citation-1", "label": "[c1]"}],
                "verification_status": "citations_ready",
                "warnings": [
                    {
                        "channel": "graph",
                        "stage": "search",
                        "reason": "TimeoutError",
                        "degraded": True,
                    }
                ],
                "query_trace": {"trace_id": "trace-contract", "steps": []},
            },
        )

    async def close(self) -> None:
        self.close_calls += 1


class MissingScoreRetrievalService(FakeRetrievalService):
    async def retrieve(self, request: Any) -> RetrievalResult:
        retrieval = await super().retrieve(request)
        result = retrieval.results[0]
        result.graph_score = 0.37
        result.rerank_score = cast(Any, None)
        result.final_score = 0.0
        return retrieval


class FakeNeo4jGraphStore:
    def __init__(self) -> None:
        self.temporal_calls: list[dict[str, Any]] = []
        self.close_calls = 0

    async def health(self) -> GraphBackendHealth:
        return GraphBackendHealth(
            provider_name="neo4j",
            ready=True,
            status="ready",
            conditions={"Ready": True, "SchemaValidated": True},
        )

    async def list_nodes(self, *, tenant_id: str, limit: int) -> list[GraphNode]:
        return [
            GraphNode(
                node_id="neo4j-entity-a",
                tenant_id=tenant_id,
                name="Neo4j Entity A",
                entity_type="ORG",
                metadata={"mentions": 2},
            )
        ][:limit]

    async def temporal_slice(self, **kwargs: Any) -> list[GraphEdge]:
        self.temporal_calls.append(dict(kwargs))
        tenant_id = str(kwargs["tenant_id"])
        return [
            GraphEdge(
                edge_id="neo4j-relation-a",
                tenant_id=tenant_id,
                source_id="neo4j-entity-a",
                target_id="neo4j-entity-b",
                relation_type="RELATED_TO",
                confidence=0.8,
            )
        ]

    async def close(self) -> None:
        self.close_calls += 1


def _configure_app(
    monkeypatch: Any, main_module: Any, pool: FakePool, service: FakeRetrievalService
) -> None:
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}}
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    monkeypatch.setattr(
        main_module,
        "create_retrieval_service",
        lambda **_kwargs: service,
    )


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None


def test_v1_query_returns_explainable_contract(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/query",
            json={"query": "What is canonical?", "top_k": 3},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["api_version"] == "v1"
    assert body["answer"]
    assert "cannot answer" in body["answer"].lower()
    assert body["answer_status"] == "verification_failed"
    assert body["generation_status"] == "verification_failed"
    assert body["trace_id"] == "trace-contract"
    assert body["evidence"] == {"evidence-1": {"evidence_id": "evidence-1"}}
    assert body["citations"][0]["label"] == "[c1]"
    assert body["rerank_scores"] == [
        {
            "chunk_id": "00000000-0000-0000-0000-000000000021",
            "score": 0.81,
            "final_score": 0.73,
        }
    ]
    assert body["search_results"][0]["scores"]["graph"] == 0.42
    assert body["search_results"][0]["scores"]["rerank"] == 0.81
    assert body["search_results"][0]["scores"]["final"] == 0.73
    assert body["graph_paths"] == [{"source": "Entity A", "target": "Entity B"}]
    assert body["verification_status"] == "verification_failed"
    assert body["metadata"]["answer_generation"]["reason"] is None
    assert body["metadata"]["answer_generation"]["ran"] is False
    assert body["metadata"]["warnings"][0] == {
        "channel": "graph",
        "stage": "search",
        "reason": "TimeoutError",
        "degraded": True,
    }
    assert body["metadata"]["answer_verification"]["ran"] is True
    history = client.get("/v1/history", headers=TENANT_HEADERS)
    assert history.status_code == 200
    history_entry = history.json()["entries"][0]
    assert history_entry["id"]
    assert history_entry["query"] == "What is canonical?"
    assert history_entry["results_count"] == body["total_results"]
    assert datetime.fromisoformat(history_entry["timestamp"])
    assert len(service.requests) == 1
    assert service.requests[0].explain is True
    assert service.close_calls == 1
    trace_writes = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_query_traces" in str(call[0]).lower()
    ]
    assert len(trace_writes) == 1
    assert trace_writes[0][1:3] == ("trace-contract", "tenant-a")


def test_v1_query_score_contract_distinguishes_missing_rerank_from_legitimate_zero_final(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = MissingScoreRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    try:
        response = TestClient(main.app).post(
            "/v1/query",
            json={"query": "Which scores were produced?"},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["search_results"][0]["scores"]["graph"] == 0.37
    assert body["search_results"][0]["scores"]["final"] == 0.0
    assert body["search_results"][0]["scores"]["rerank"] is None
    assert body["rerank_scores"][0] == {
        "chunk_id": "00000000-0000-0000-0000-000000000021",
        "score": None,
        "final_score": 0.0,
    }


def _sse_events(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        event_name = "message"
        data = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            if line.startswith("data: "):
                data = line.removeprefix("data: ")
        events.append((event_name, cast(dict[str, Any], json.loads(data))))
    return events


def test_v1_query_stream_emits_named_terminal_sse_without_provider_network(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="")
    monkeypatch.setattr(main, "get_settings", lambda: config)

    try:
        response = TestClient(main.app).get(
            "/v1/query/stream?query=smoke",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(response.text)
    event_names = [name for name, _payload in events]
    assert event_names == ["token", "complete", "done"]
    complete = events[1][1]
    assert complete["query"] == "smoke"
    assert complete["complete"] is True
    assert complete["done"] is True
    assert complete["generation_status"] == "not_run"
    assert complete["answer_status"] == "retrieval_only"
    assert complete["stream_metadata"] == {"done": True, "terminal": True}
    assert events[2][1]["event"] == "done"


def test_v1_chat_stream_uses_canonical_sse_contract_and_no_legacy_api_route(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    config = RAGConfig(default_tenant_id="default", rag_llm_provider="")
    monkeypatch.setattr(main, "get_settings", lambda: config)

    try:
        response = TestClient(main.app).get(
            "/v1/chat/stream?query=smoke&agent=critic",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert [name for name, _payload in events] == ["token", "complete", "done"]
    complete = events[1][1]
    assert complete["stream_metadata"] == {
        "agent": "critic",
        "done": True,
        "surface": "bidirectional_chat",
        "terminal": True,
    }
    assert all(route.path != "/api/chat/stream" for route in main.app.routes)


def test_v1_ingestion_jobs_surface_extraction_nonzero_zero_and_failure_states(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    main = _load_dashboard_main()
    pool = EntityExtractionWorkflowPool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(main, "DOCUMENT_STORAGE_DIR", tmp_path)
    client = TestClient(main.app)

    try:
        listed = client.get("/v1/ingestion/jobs", headers=TENANT_HEADERS)
        failed_detail = client.get("/v1/ingestion/jobs/job-extraction-failed", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert listed.status_code == 200
    jobs = {job["job_id"]: job for job in listed.json()["jobs"]}
    assert jobs["job-extraction-nonzero"]["entity_extraction_status"] == "succeeded"
    assert jobs["job-extraction-nonzero"]["entity_extraction_result"] == {
        "entities": 2,
        "relations": 1,
    }
    assert jobs["job-extraction-zero"]["entity_extraction_status"] == "succeeded"
    assert jobs["job-extraction-zero"]["entity_extraction_result"] == {
        "entities": 0,
        "relations": 0,
    }
    assert failed_detail.status_code == 200
    assert failed_detail.json()["job"]["entity_extraction_status"] == "failed"
    assert failed_detail.json()["job"]["entity_extraction_error"] == "extractor unavailable"


def test_v1_contract_surfaces_are_stable(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    client = TestClient(main.app)

    try:
        documents = client.get("/v1/documents", headers=TENANT_HEADERS)
        graphs = client.get("/v1/graphs", headers=TENANT_HEADERS)
        providers = client.get("/v1/providers")
        evals = client.get("/v1/evals")
        feedback = client.post(
            "/v1/feedback",
            json={"trace_id": "trace-contract", "rating": 1, "outcome": "helpful"},
            headers=TENANT_HEADERS,
        )
        traces = client.get("/v1/traces", headers=TENANT_HEADERS)
        trace = client.get("/v1/traces/trace-contract", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert documents.status_code == 200
    assert documents.json()["documents"][0]["id"] == "00000000-0000-0000-0000-000000000001"
    assert graphs.status_code == 200
    assert graphs.json()["stats"]["total_nodes"] == 1
    assert providers.status_code == 200
    assert "embedding" in providers.json()["providers"]
    assert evals.status_code == 200
    assert evals.json()["evals"][0]["name"] == "retrieval_quality"
    assert evals.json()["evals"][0]["failure_reasons"] == [
        "no_eval_run",
        "stale_or_missing_run",
    ]
    assert feedback.status_code == 201
    assert feedback.json()["feedback"]["tenant_id"] == "tenant-a"
    assert traces.status_code == 200
    assert traces.json()["traces"][0]["trace_id"] == "trace-contract"
    assert trace.status_code == 200
    assert trace.json()["trace"]["trace_id"] == "trace-contract"
    feedback_writes = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_dashboard_feedback" in str(call[0]).lower()
    ]
    trace_reads = [
        call
        for call in pool.connection.fetch_calls
        if "from rag_query_traces" in str(call[0]).lower()
    ]
    trace_detail_reads = [
        call
        for call in pool.connection.fetchrow_calls
        if "from rag_query_traces" in str(call[0]).lower()
    ]
    assert len(feedback_writes) == 1
    assert feedback_writes[0][2:4] == ("tenant-a", "trace-contract")
    assert len(trace_reads) == 1
    assert len(trace_detail_reads) == 1


def test_v1_frontend_critical_contracts_are_tenant_scoped(monkeypatch: Any, tmp_path: Path) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(main, "DOCUMENT_STORAGE_DIR", tmp_path)
    (tmp_path / "contract-download.txt").write_bytes(b"contract file")
    client = TestClient(main.app)

    document_id = "00000000-0000-0000-0000-000000000001"
    chunk_id = "00000000-0000-0000-0000-000000000032"
    entity_id = "00000000-0000-0000-0000-000000000011"
    try:
        ingestion_jobs = client.get("/v1/ingestion/jobs", headers=TENANT_HEADERS)
        ingestion_job = client.get("/v1/ingestion/jobs/job-contract", headers=TENANT_HEADERS)
        database_stats = client.get("/v1/database/stats", headers=TENANT_HEADERS)
        document_details = client.get(
            f"/v1/documents/{document_id}/details", headers=TENANT_HEADERS
        )
        entities = client.get("/v1/database/entities", headers=TENANT_HEADERS)
        graph_entity = client.get(f"/v1/graphs/entities/{entity_id}", headers=TENANT_HEADERS)
        chunk_image = client.get(f"/v1/chunks/{chunk_id}/image", headers=TENANT_HEADERS)
        document_download = client.get(
            f"/v1/documents/{document_id}/download", headers=TENANT_HEADERS
        )
        documents = client.get("/v1/documents", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert ingestion_jobs.status_code == 200
    assert ingestion_jobs.json()["jobs"][0]["job_id"] == "job-contract"
    assert ingestion_job.status_code == 200
    assert ingestion_job.json()["job"]["job_id"] == "job-contract"
    assert database_stats.status_code == 200
    assert database_stats.json()["stats"]["documents"] == 1
    assert document_details.status_code == 200
    assert document_details.json()["document"]["tenant_id"] == "tenant-a"
    assert entities.status_code == 200
    assert entities.json()["entities"][0]["name"] == "Entity A"
    assert graph_entity.status_code == 200
    assert graph_entity.json()["entity"]["tenant_id"] == "tenant-a"
    assert chunk_image.status_code == 200
    assert chunk_image.content == b"PNGDATA"
    assert document_download.status_code == 200
    assert document_download.content == b"contract file"
    assert documents.status_code == 200
    assert documents.json()["documents"][0]["download_url"] == (
        "/v1/documents/00000000-0000-0000-0000-000000000001/download"
    )

    all_db_calls = (
        pool.connection.fetch_calls
        + pool.connection.fetchrow_calls
        + pool.connection.fetchval_calls
    )
    tenant_scoped_calls = [call for call in all_db_calls if "tenant-a" in call]
    assert tenant_scoped_calls
    assert all("tenant-a" in call for call in tenant_scoped_calls)


def test_eval_suite_result_persists_run_and_gate_records() -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    suite_result = run_eval_suite("smoke", no_network=True)

    run_id = asyncio.run(
        main._persist_eval_suite_result(
            pool,
            tenant_id="tenant-a",
            suite_result=suite_result,
            evidence_path=".sisyphus/evidence/task-17-eval-gates.json",
        )
    )

    eval_run_writes = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_eval_runs" in str(call[0]).lower()
    ]
    eval_gate_writes = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_eval_gates" in str(call[0]).lower()
    ]
    assert run_id
    assert len(eval_run_writes) == 1
    assert len(eval_gate_writes) == 2
    assert eval_run_writes[0][2:5] == ("tenant-a", "smoke", "passing")
    assert eval_gate_writes[0][5] == run_id


def test_api_info_advertises_supported_upload_formats(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    try:
        response = TestClient(main.app).get("/api/info")
    finally:
        _clear_app(main)

    assert response.status_code == 200
    supported_formats = response.json()["supported_formats"]
    assert supported_formats == list(main.SUPPORTED_UPLOAD_FORMATS)
    assert {"doc", "xls", "tiff", "tif", "bmp"}.issubset(supported_formats)


def test_v1_graphs_sql_and_neo4j_share_frontend_schema(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    client = TestClient(main.app)
    fake_neo4j = FakeNeo4jGraphStore()

    try:
        sql_response = client.get("/v1/graphs", headers=TENANT_HEADERS)

        import triple_hybrid_rag.providers as providers

        monkeypatch.setattr(
            main,
            "get_settings",
            lambda: RAGConfig(
                default_tenant_id="default",
                rag_graph_store_provider="neo4j",
                neo4j_uri="neo4j://neo4j.example.test:7687",
                neo4j_username="neo4j",
                neo4j_password="secret-value",
            ),
        )
        monkeypatch.setattr(providers, "create_graph_store", lambda **_kwargs: fake_neo4j)

        neo4j_response = client.get("/v1/graphs", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert sql_response.status_code == 200
    assert neo4j_response.status_code == 200
    sql_body = sql_response.json()
    neo4j_body = neo4j_response.json()
    assert set(sql_body) == {"api_version", "nodes", "edges", "stats", "pagination"}
    assert set(neo4j_body) == {"api_version", "nodes", "edges", "stats", "pagination"}
    assert set(sql_body["nodes"][0]) == {
        "id",
        "name",
        "type",
        "mentions",
        "metadata",
        "overlay",
    }
    assert set(neo4j_body["nodes"][0]) == {
        "id",
        "name",
        "type",
        "mentions",
        "metadata",
        "overlay",
    }
    assert set(sql_body["edges"][0]) == {
        "id",
        "source",
        "target",
        "type",
        "confidence",
        "metadata",
        "overlay",
    }
    assert set(neo4j_body["edges"][0]) == {
        "id",
        "source",
        "target",
        "type",
        "confidence",
        "metadata",
        "overlay",
    }
    assert (
        set(sql_body["stats"])
        == set(neo4j_body["stats"])
        == {
            "total_nodes",
            "total_edges",
            "entity_types",
        }
    )
    assert sql_body["pagination"] == {
        "next_cursor": None,
        "has_more": False,
        "total_nodes": 1,
        "total_edges": 1,
    }
    assert set(neo4j_body["pagination"]) == {"next_cursor", "has_more", "total_nodes", "total_edges"}
    assert neo4j_body["pagination"]["next_cursor"] is None
    assert neo4j_body["pagination"]["has_more"] is False
    assert fake_neo4j.temporal_calls[0]["tenant_id"] == "tenant-a"
    assert fake_neo4j.temporal_calls[0]["filters"] == {"tenant_id": "tenant-a"}
    assert fake_neo4j.close_calls == 1


def test_v1_graphs_uses_sql_corpus_graph_when_graphiti_memory_is_invalid(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    invalid_memory_config = RAGConfig(
        default_tenant_id="default",
        rag_graph_store_provider="postgres",
        rag_memory_store_provider="graphiti",
        graphiti_base_url="https://graphiti.invalid.example.test",
        graphiti_api_key="abc123-raw-key",
    )
    monkeypatch.setattr(main, "get_settings", lambda: invalid_memory_config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=invalid_memory_config, tenant_configs={"default": {}, "tenant-a": {}}
    )

    try:
        response = TestClient(main.app).get("/v1/graphs", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["api_version"] == "v1"
    assert body["stats"] == {"total_nodes": 1, "total_edges": 1, "entity_types": ["ORG"]}
    assert body["nodes"][0] == {
        "id": "00000000-0000-0000-0000-000000000011",
        "name": "Entity A",
        "type": "ORG",
        "mentions": 1,
        "metadata": {},
        "overlay": {
            "reviewStatus": None,
            "claimStatus": None,
            "sourceType": None,
            "relationType": None,
            "temporalValidity": None,
            "authoritative": None,
            "obsidianState": None,
            "claimIds": [],
            "conflictIds": [],
            "supersedesId": None,
            "supersededById": None,
            "invalidatedById": None,
            "currentClaimId": None,
            "evidenceId": None,
            "reviewItemId": None,
            "sourceId": None,
            "exportSnapshotId": None,
            "indicators": [],
        },
    }
    assert body["edges"][0]["type"] == "RELATED_TO"
    assert "abc123-raw-key" not in str(body)


def test_openapi_exposes_required_v1_paths() -> None:
    main = _load_dashboard_main()
    schema = main.app.openapi()

    for path in [
        "/v1/documents",
        "/v1/query",
        "/v1/query/stream",
        "/v1/chat/stream",
        "/v1/graphs",
        "/v1/providers",
        "/v1/evals",
        "/v1/traces",
        "/v1/feedback",
        "/v1/ingestion/jobs",
        "/v1/ingestion/jobs/{job_id}",
        "/v1/database/stats",
        "/v1/documents/{document_id}/details",
        "/v1/database/entities",
        "/v1/graphs/entities/{entity_id}",
        "/v1/chunks/{chunk_id}/image",
        "/v1/documents/{document_id}/download",
    ]:
        assert path in schema["paths"]


def test_no_api_v1_namespace_is_registered() -> None:
    main = _load_dashboard_main()

    assert all(not route.path.startswith("/api/v1") for route in main.app.routes)


def test_v1_query_degrades_without_retrieval_dependencies(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    monkeypatch.setattr(main, "get_settings", lambda: RAGConfig(default_tenant_id="default", rag_llm_provider=""))

    response = TestClient(main.app).post("/v1/query", json={"query": "local smoke"})

    assert response.status_code == 200
    body = response.json()
    assert body["api_version"] == "v1"
    assert body["generation_status"] == "not_run"
    assert body["metadata"]["warnings"][0]["degraded"] is True


def test_provider_matrix_canonical_routes_return_stable_shapes() -> None:
    main = _load_dashboard_main()
    client = TestClient(main.app)

    providers = client.get("/v1/providers")
    config = client.get("/v1/providers/config")
    readiness = client.post(
        "/v1/providers/readiness",
        json={"provider_kind": "embedding", "provider_name": "jina"},
    )

    assert providers.status_code == 200
    assert config.status_code == 200
    assert readiness.status_code == 200
    assert "embedding" in providers.json()["providers"]
    assert "embedding" in config.json()["providers"]
    assert set(readiness.json()["readiness"]) >= {"ready", "status", "condition_status"}



class ClaimEvidenceConnection:
    claim_id = uuid.UUID("00000000-0000-0000-0000-00000000c101")
    related_claim_id = uuid.UUID("00000000-0000-0000-0000-00000000c102")
    evidence_id = uuid.UUID("00000000-0000-0000-0000-00000000e101")
    citation_id = uuid.UUID("00000000-0000-0000-0000-00000000a101")
    document_id = uuid.UUID("00000000-0000-0000-0000-00000000d101")
    chunk_id = uuid.UUID("00000000-0000-0000-0000-00000000b101")

    def __init__(self, *, empty: bool = False) -> None:
        self.empty = empty
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchval_calls: list[tuple[Any, ...]] = []
        self.close_calls = 0

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        if self.empty:
            return []
        sql = str(args[0]).lower()
        if "from rag_claims c" in sql:
            return [
                {
                    "id": self.claim_id,
                    "tenant_id": "tenant-a",
                    "claim_text": "Entity A supports entity B.",
                    "status": "approved",
                    "confidence": 0.91,
                    "subject": "Entity A",
                    "predicate": "supports",
                    "object_value": "Entity B",
                    "lifecycle_status": "active",
                    "created_at": datetime(2026, 5, 8, 12, 0, 0),
                }
            ]
        if "from rag_evidence_links el" in sql:
            return [
                {
                    "id": self.evidence_id,
                    "document_id": self.document_id,
                    "chunk_id": self.chunk_id,
                    "span_start": 10,
                    "span_end": 32,
                    "evidence_text": "Entity A supports entity B in source text.",
                    "confidence": 0.87,
                    "checksum": "sha256:evidence",
                    "created_at": datetime(2026, 5, 8, 12, 1, 0),
                }
            ]
        if "from rag_answer_citations ac" in sql:
            return [
                {
                    "id": self.citation_id,
                    "citation_label": "[1]",
                    "text_snippet": "Entity A supports entity B",
                    "evidence_id": self.evidence_id,
                    "created_at": datetime(2026, 5, 8, 12, 2, 0),
                    "document_id": self.document_id,
                    "chunk_id": self.chunk_id,
                    "page_no": 3,
                }
            ]
        if "from rag_claim_chains cc" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-00000000c201"),
                    "claim_id": self.claim_id,
                    "claim_text": "Entity A supports entity B.",
                    "related_claim_id": self.related_claim_id,
                    "related_claim_text": "Entity B is supported by Entity A.",
                    "link_type": "supports",
                    "confidence": 0.74,
                    "created_at": datetime(2026, 5, 8, 12, 3, 0),
                }
            ]
        return []

    async def fetchval(self, *args: Any) -> int:
        self.fetchval_calls.append(args)
        return 0 if self.empty else 1

    async def close(self) -> None:
        self.close_calls += 1


def _install_claim_asyncpg(monkeypatch: Any, connection: ClaimEvidenceConnection) -> None:
    fake_asyncpg = ModuleType("asyncpg")

    async def connect(_database_url: str) -> ClaimEvidenceConnection:
        return connection

    cast(Any, fake_asyncpg).connect = connect
    monkeypatch.setitem(sys.modules, "asyncpg", fake_asyncpg)


def test_claim_evidence_routes_return_stable_populated_shapes(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    connection = ClaimEvidenceConnection()
    _install_claim_asyncpg(monkeypatch, connection)
    monkeypatch.setattr(main, "get_settings", lambda: RAGConfig(default_tenant_id="default"))
    client = TestClient(main.app)

    claim_id = str(connection.claim_id)
    claims = client.get(
        "/api/provenance/claims?tenant_id=tenant-a&status=approved",
        headers=TENANT_HEADERS,
    )
    evidence = client.get(
        f"/api/provenance/claims/{claim_id}/evidence?tenant_id=tenant-a",
        headers=TENANT_HEADERS,
    )
    chains = client.get(
        f"/api/provenance/claim-chains?tenant_id=tenant-a&claim_id={claim_id}",
        headers=TENANT_HEADERS,
    )

    assert claims.status_code == 200
    assert evidence.status_code == 200
    assert chains.status_code == 200
    claim = claims.json()["claims"][0]
    assert claim == {
        "claim_id": claim_id,
        "tenant_id": "tenant-a",
        "text": "Entity A supports entity B.",
        "status": "approved",
        "confidence": 0.91,
        "subject": "Entity A",
        "predicate": "supports",
        "object_value": "Entity B",
        "lifecycle_status": "active",
        "created_at": "2026-05-08T12:00:00",
    }
    assert evidence.json()["evidence"][0]["claim_id"] == claim_id
    assert evidence.json()["evidence"][0]["evidence_id"] == str(connection.evidence_id)
    assert evidence.json()["citations"][0]["claim_id"] == claim_id
    assert evidence.json()["citations"][0]["source_chunk_id"] == str(connection.chunk_id)
    chain = chains.json()["chains"][0]
    assert chain["claim_id"] == claim_id
    assert chain["related_claim_id"] == str(connection.related_claim_id)
    assert chain["link_type"] == "supports"
    assert connection.close_calls == 3


def test_claim_evidence_routes_return_empty_states(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    connection = ClaimEvidenceConnection(empty=True)
    _install_claim_asyncpg(monkeypatch, connection)
    monkeypatch.setattr(main, "get_settings", lambda: RAGConfig(default_tenant_id="default"))
    client = TestClient(main.app)

    claim_id = str(ClaimEvidenceConnection.claim_id)
    claims = client.get("/api/provenance/claims?tenant_id=tenant-empty", headers=TENANT_HEADERS)
    evidence = client.get(
        f"/api/provenance/claims/{claim_id}/evidence?tenant_id=tenant-empty",
        headers=TENANT_HEADERS,
    )
    chains = client.get(
        f"/api/provenance/claim-chains?tenant_id=tenant-empty&claim_id={claim_id}",
        headers=TENANT_HEADERS,
    )

    assert claims.status_code == 200
    assert evidence.status_code == 200
    assert chains.status_code == 200
    assert claims.json() == {"claims": [], "total": 0}
    assert evidence.json() == {"evidence": [], "citations": []}
    assert chains.json() == {"chains": []}
    assert connection.close_calls == 3
