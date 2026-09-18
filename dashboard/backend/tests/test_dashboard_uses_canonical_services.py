"""Dashboard compatibility shims route through canonical service seams."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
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
        "dashboard_backend_services_under_test", module_path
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
        self.execute_calls: list[tuple[Any, ...]] = []

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_workflow_jobs" in sql:
            return [
                {
                    "job_id": "job-legacy",
                    "tenant_id": args[1],
                    "workflow_name": "dashboard_ingestion",
                    "status": "completed",
                    "payload": {"file_name": "legacy.txt", "file_type": "txt"},
                    "metadata": {"progress": 1.0},
                    "error": None,
                    "created_at": datetime(2026, 4, 29, 12, 0, 0),
                    "updated_at": datetime(2026, 4, 29, 12, 1, 0),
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
                "payload": {"file_name": "legacy.txt", "file_type": "txt"},
                "metadata": {"progress": 1.0},
                "error": None,
                "created_at": datetime(2026, 4, 29, 12, 0, 0),
                "updated_at": datetime(2026, 4, 29, 12, 1, 0),
            }
        return None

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


class FakeRetrievalService:
    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.close_calls = 0

    async def retrieve(self, request: Any) -> RetrievalResult:
        self.requests.append(request)
        chunk_id = uuid.UUID("00000000-0000-0000-0000-000000000031")
        result = SearchResult(
            chunk_id=chunk_id,
            parent_id=chunk_id,
            document_id=uuid.UUID("00000000-0000-0000-0000-000000000032"),
            text="Legacy response evidence",
            semantic_score=0.8,
            rrf_score=0.6,
            rerank_score=0.5,
            final_score=0.5,
            source_channel=SearchChannel.SEMANTIC,
            metadata={"tenant_id": "tenant-a", "evidence_id": "legacy-evidence"},
        )
        return RetrievalResult(
            query=request.query,
            query_plan=QueryPlan(original_query=request.query),
            results=[result],
            semantic_results=[result],
            metadata={
                "trace_id": "trace-legacy",
                "trace": {"channel_counts": {"semantic": 1, "lexical": 0, "graph": 0}},
                "evidence": {"legacy-evidence": {"evidence_id": "legacy-evidence"}},
                "citations": [{"citation_id": "citation-1", "label": "[c1]"}],
                "verification_status": "evidence_ready",
                "query_trace": {"trace_id": "trace-legacy", "steps": []},
            },
        )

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
    main_module.app.state.allow_header_auth_fallback = True
    monkeypatch.setattr(main_module, "create_retrieval_service", lambda **_kwargs: service)


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None
    main_module.app.state.allow_header_auth_fallback = False


def test_legacy_api_retrieve_delegates_to_canonical_query_once(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    try:
        response = TestClient(main.app).post(
            "/api/retrieve",
            json={"query": "legacy compatibility", "top_k": 1},
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["trace_id"] == "trace-legacy"
    assert body["results"][0]["rerank_score"] == 0.5
    assert body["metadata"]["verification_status"] == "evidence_ready"
    assert len(service.requests) == 1
    assert service.requests[0].query == "legacy compatibility"
    assert service.requests[0].explain is True
    assert service.close_calls == 1
    trace_writes = [
        call
        for call in pool.connection.execute_calls
        if "insert into rag_query_traces" in str(call[0]).lower()
    ]
    assert len(trace_writes) == 1


def test_legacy_ingestion_routes_keep_shape_while_using_durable_canonical_jobs(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    try:
        client = TestClient(main.app)
        list_response = client.get("/api/ingest/jobs", headers=TENANT_HEADERS)
        status_response = client.get("/api/ingest/status/job-legacy", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert list_response.status_code == 200
    assert set(list_response.json()) == {"jobs"}
    assert list_response.json()["jobs"][0]["job_id"] == "job-legacy"
    assert status_response.status_code == 200
    assert "job" not in status_response.json()
    assert status_response.json()["job_id"] == "job-legacy"
    assert pool.connection.fetch_calls[0][1] == "tenant-a"
    assert pool.connection.fetchrow_calls[0][1:3] == ("tenant-a", "job-legacy")


@pytest.mark.asyncio
async def test_dashboard_ingestion_background_task_uses_canonical_service(
    monkeypatch: Any, tmp_path: Path
) -> None:
    main = _load_dashboard_main()
    job_id = "job-canonical"
    file_path = tmp_path / "canonical.txt"
    file_path.write_text("canonical", encoding="utf-8")
    main.ingestion_jobs[job_id] = main.IngestionJob(
        job_id=job_id,
        tenant_id="tenant-a",
        status="pending",
        file_name="canonical.txt",
        file_type="txt",
        progress=0.0,
        stages=[],
        created_at="2026-04-29T12:00:00",
        updated_at="2026-04-29T12:00:00",
    )
    calls: list[Any] = []

    class FakeCanonicalIngestionService:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(("init", kwargs))

        async def ingest_file(self, request: Any, progress_callback: Any = None) -> Any:
            calls.append(("ingest_file", request))
            if progress_callback is not None:
                state = main.ingestion_service.IngestionJobState(
                    job_id=job_id,
                    tenant_id="tenant-a",
                    source_uri=str(file_path),
                    collection="general",
                    status="processing",
                    completed_stages=[main.ingestion_service.RECEIPT_STAGE],
                )
                progress_callback(state)
            return SimpleNamespace(
                success=True,
                metadata={"document_id": "document-1"},
                stats=SimpleNamespace(
                    pages_processed=1,
                    ocr_pages_processed=0,
                    parent_chunks=1,
                    child_chunks=1,
                    chunks_stored=1,
                ),
                job_id=job_id,
                receipt=SimpleNamespace(document_id="receipt-1"),
                error=None,
            )

        async def close(self) -> None:
            calls.append(("close", None))

    monkeypatch.setattr(main, "get_settings", lambda: RAGConfig(default_tenant_id="default"))
    monkeypatch.setattr(
        main.ingestion_service, "CanonicalIngestionService", FakeCanonicalIngestionService
    )

    await main.run_ingestion(job_id, file_path, tenant_id="tenant-a")

    job = main.ingestion_jobs[job_id]
    assert job.status == "completed"
    assert job.result is not None
    assert job.result["document_id"] == "document-1"
    assert [name for name, _payload in calls] == ["init", "ingest_file", "close"]
    init_kwargs = calls[0][1]
    assert init_kwargs["tenant_id"] == "tenant-a"
    assert init_kwargs["collection"] == "general"
    assert "pool" in init_kwargs


@pytest.mark.asyncio
async def test_dashboard_ingestion_passes_scoped_pool_to_canonical_service(
    monkeypatch: Any, tmp_path: Path
) -> None:
    main = _load_dashboard_main()
    job_id = "job-scoped-pool"
    file_path = tmp_path / "scoped.txt"
    file_path.write_text("tenant scoped canonical ingestion", encoding="utf-8")
    main.ingestion_jobs[job_id] = main.IngestionJob(
        job_id=job_id,
        tenant_id="tenant-a",
        status="pending",
        file_name="scoped.txt",
        file_type="txt",
        progress=0.0,
        stages=[],
        created_at="2026-04-29T12:00:00",
        updated_at="2026-04-29T12:00:00",
    )
    raw_pool = object()
    scoped_pool = object()
    init_kwargs: dict[str, Any] = {}

    class FakeCanonicalIngestionService:
        def __init__(self, **kwargs: Any) -> None:
            init_kwargs.update(kwargs)

        async def ingest_file(self, request: Any, progress_callback: Any = None) -> Any:
            assert request.tenant_id == "tenant-a"
            assert request.collection == "general"
            return SimpleNamespace(
                success=True,
                metadata={"document_id": "00000000-0000-0000-0000-000000000111"},
                stats=SimpleNamespace(
                    pages_processed=1,
                    ocr_pages_processed=0,
                    parent_chunks=1,
                    child_chunks=1,
                    chunks_stored=1,
                ),
                error=None,
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main, "get_settings", lambda: RAGConfig(default_tenant_id="default"))
    monkeypatch.setattr(main, "_resolve_db_pool", AsyncMock(return_value=raw_pool))
    monkeypatch.setattr(
        main,
        "_content_pool_for_tenant",
        lambda pool, tenant_id: scoped_pool
        if pool is raw_pool and tenant_id == "tenant-a"
        else None,
    )
    monkeypatch.setattr(
        main, "_canonical_ingestion_persistence_failure", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        main.ingestion_service, "CanonicalIngestionService", FakeCanonicalIngestionService
    )

    await main.run_ingestion(job_id, file_path, tenant_id="tenant-a")

    assert init_kwargs["tenant_id"] == "tenant-a"
    assert init_kwargs["collection"] == "general"
    assert init_kwargs["pool"] is scoped_pool
    assert main.ingestion_jobs[job_id].status == "completed"
