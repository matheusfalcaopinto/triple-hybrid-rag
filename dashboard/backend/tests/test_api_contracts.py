"""Versioned dashboard API contract tests."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import uuid
import zipfile
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.graph.backends import GraphBackendHealth, GraphEdge, GraphNode
from triple_hybrid_rag.memory import InMemoryTemporalMemoryStore
from triple_hybrid_rag.policy import TenantPolicyService
from triple_hybrid_rag.types import QueryPlan, RetrievalResult, SearchChannel, SearchResult

TENANT_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
    "X-Subject-Roles": "owner",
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
        try:
            import python_multipart  # noqa: F401, PLC0415
        except ModuleNotFoundError:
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
    module.app.state.allow_header_auth_fallback = True
    return module


class FakeConnection:
    def __init__(self) -> None:
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.fetchval_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []
        self.workflow_state_rows: dict[tuple[str, str], dict[str, Any]] = {}

    def _workflow_row(
        self,
        *,
        job_id: str,
        tenant_id: str,
        workflow_name: str = "code_aware_ingestion",
        status: str = "pending",
        active_step: str | None = None,
        completed_steps: Any = None,
        payload: Any = None,
        metadata: Any = None,
        attempts: Any = None,
        error: str | None = None,
        max_attempts: int = 3,
        idempotency_key: str | None = None,
        lease_owner: str | None = None,
    ) -> dict[str, Any]:
        def decode(value: Any, default: Any) -> Any:
            if value is None:
                return default
            if isinstance(value, str):
                return json.loads(value)
            return value

        row = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "workflow_name": workflow_name,
            "status": status,
            "active_step": active_step,
            "completed_steps": decode(completed_steps, []),
            "payload": decode(payload, {}),
            "metadata": decode(metadata, {}),
            "attempts": decode(attempts, {}),
            "error": error,
            "max_attempts": max_attempts,
            "idempotency_key": idempotency_key,
            "lease_owner": lease_owner,
            "lease_expires_at": None,
            "last_heartbeat_at": datetime(2026, 4, 29, 12, 0, 0),
            "checkpoint_version": 1,
            "created_at": datetime(2026, 4, 29, 12, 0, 0),
            "updated_at": datetime(2026, 4, 29, 12, 1, 0),
        }
        self.workflow_state_rows[(tenant_id, job_id)] = row
        return row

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
                    "occurrence_id": uuid.UUID("00000000-0000-0000-0000-000000000033"),
                    "parent_chunk_id": uuid.UUID("00000000-0000-0000-0000-000000000031"),
                    "document_id": uuid.UUID("00000000-0000-0000-0000-000000000001"),
                    "page": 1,
                    "extractor_version": "entity-relation-occurrence-v2",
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
                    "occurrence_id": uuid.UUID("00000000-0000-0000-0000-000000000033"),
                    "parent_chunk_id": uuid.UUID("00000000-0000-0000-0000-000000000031"),
                    "document_id": uuid.UUID("00000000-0000-0000-0000-000000000001"),
                    "page": 1,
                    "extractor_id": "entity-relation-extractor",
                    "extractor_version": "entity-relation-occurrence-v2",
                    "model_id": "chat_gguf_qwen3",
                    "model_revision": "rev-a",
                    "chunk_text": "Entity A appears in contract text",
                    "file_name": "contract.txt",
                }
            ]
        if "from rag_entities" in sql:
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000011"),
                    "tenant_id": "tenant-a",
                    "name": "Entity A",
                    "entity_type": "ORG",
                    "mention_count": 1,
                    "created_at": datetime(2026, 4, 29, 12, 0, 0),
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
        if "insert into rag_workflow_jobs" in sql and "returning" in sql:
            return self._workflow_row(
                job_id=str(args[1]),
                tenant_id=str(args[2]),
                workflow_name=str(args[3]),
                status=str(args[4]),
                active_step=args[5],
                completed_steps=args[6],
                payload=args[7],
                metadata=args[8],
                attempts=args[9],
                error=args[10],
                max_attempts=int(args[11]),
                idempotency_key=args[12],
                lease_owner=args[13],
            )
        if "update rag_workflow_jobs" in sql and "returning" in sql:
            tenant_id = str(args[1])
            job_id = str(args[2])
            row = self.workflow_state_rows.get((tenant_id, job_id))
            if row is None:
                return None
            if "set lease_owner = $3" in sql:
                row["lease_owner"] = args[3]
            elif "set lease_expires_at" in sql:
                row["lease_owner"] = row.get("lease_owner") or args[3]
            elif "set lease_owner = null" in sql:
                row["lease_owner"] = None
            row["checkpoint_version"] = int(row.get("checkpoint_version", 0)) + 1
            return row
        if "from rag_workflow_jobs" in sql:
            if "workflow_name = $2" in sql and "idempotency_key" in sql:
                tenant_id = str(args[1])
                workflow_name = str(args[2])
                idempotency_key = str(args[3])
                return next(
                    (
                        row
                        for (row_tenant, _job_id), row in self.workflow_state_rows.items()
                        if row_tenant == tenant_id
                        and row.get("workflow_name") == workflow_name
                        and row.get("idempotency_key") == idempotency_key
                    ),
                    None,
                )
            tenant_id = str(args[1])
            job_id = str(args[2])
            row = self.workflow_state_rows.get((tenant_id, job_id))
            if row is not None:
                return row
            if job_id == "job-contract":
                return self._workflow_row(
                    job_id=job_id,
                    tenant_id=tenant_id,
                    workflow_name="dashboard_ingestion",
                    status="completed",
                    payload={"file_name": "contract.txt", "file_type": "txt"},
                    metadata={"progress": 1.0},
                )
            return None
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

    async def fetchval(self, *args: Any) -> int | bool:
        self.fetchval_calls.append(args)
        if "from pg_roles" in str(args[0]).lower():
            return False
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

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        return await self.connection.fetch(*args)

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        return await self.connection.fetchrow(*args)

    async def fetchval(self, *args: Any) -> int | bool:
        return await self.connection.fetchval(*args)


class DocumentListingConnection(FakeConnection):
    def __init__(self, *, rows: list[dict[str, Any]] | None = None, fail: bool = False) -> None:
        super().__init__()
        self.rows = (
            rows
            if rows is not None
            else [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000001"),
                    "tenant_id": "tenant-a",
                    "file_name": "contract.txt",
                    "collection": "general",
                    "title": "Contract Doc",
                    "ingestion_status": "completed",
                    "chunk_count": 3,
                    "created_at": datetime(2026, 4, 29, 12, 0, 0),
                    "updated_at": datetime(2026, 4, 29, 12, 1, 0),
                }
            ]
        )
        self.fail = fail
        self.document_listing_sql: list[str] = []
        self.sql_errors: list[str] = []

    @staticmethod
    def _assert_document_listing_sql(sql: str, args: tuple[Any, ...]) -> None:
        normalized = " ".join(sql.lower().split())
        select_clause = normalized.split(" from rag_documents", maxsplit=1)[0]
        assert "chunk_count, created_at" not in select_clause
        assert re.search(r"\bas\s+chunk_count\b", select_clause), sql
        assert "rag_child_chunks" in normalized, sql
        assert "rag_chunk_occurrences" in normalized, sql
        assert "not exists" in normalized, sql
        assert re.search(
            r"\bc\.document_id\s*=\s*d\.id\b|\bd\.id\s*=\s*c\.document_id\b", normalized
        ), sql
        assert re.search(
            r"\bc\.tenant_id\s*=\s*d\.tenant_id\b|\bd\.tenant_id\s*=\s*c\.tenant_id\b",
            normalized,
        ), sql
        assert re.search(
            r"\bo\.document_id\s*=\s*d\.id\b|\bd\.id\s*=\s*o\.document_id\b", normalized
        ), sql
        assert re.search(
            r"\bo\.tenant_id\s*=\s*d\.tenant_id\b|\bd\.tenant_id\s*=\s*o\.tenant_id\b",
            normalized,
        ), sql
        assert "tenant-a" in args

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        sql = str(args[0])
        normalized = " ".join(sql.lower().split())
        if "from rag_documents" in normalized and "order by" in normalized:
            self.fetch_calls.append(args)
            if self.fail:
                raise RuntimeError("database unavailable: password=super-secret")
            try:
                self._assert_document_listing_sql(sql, args)
            except AssertionError as exc:
                self.sql_errors.append(str(exc) or "document listing SQL assertion failed")
                raise RuntimeError("document listing SQL assertion failed") from exc
            return self.rows
        return await super().fetch(*args)


class DocumentListingPool(FakePool):
    connection: DocumentListingConnection

    def __init__(self, *, rows: list[dict[str, Any]] | None = None, fail: bool = False) -> None:
        self.connection = DocumentListingConnection(rows=rows, fail=fail)

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        return await self.connection.fetch(*args)


class InMemoryObjectStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.puts = 0

    async def put_object_with_result(self, content: bytes, *, tenant_id: str, name: str) -> Any:
        checksum = __import__("hashlib").sha256(content).hexdigest()
        ref = f"object://test/{tenant_id}/{checksum}/{name}"
        existed = ref in self.objects
        self.objects[ref] = content
        self.puts += 1
        return SimpleNamespace(
            ref=ref,
            checksum=checksum,
            size_bytes=len(content),
            existed=existed,
            metadata={},
        )

    async def get_object(self, ref: str) -> bytes:
        return self.objects[ref]

    async def close(self) -> None:
        return None


class EntityExtractionWorkflowConnection(FakeConnection):
    def __init__(self) -> None:
        super().__init__()
        self.workflow_rows: list[dict[str, Any]] = [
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
    main_module.app.state.allow_header_auth_fallback = True
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    monkeypatch.setattr(
        main_module,
        "create_retrieval_service",
        lambda **_kwargs: service,
    )


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    if hasattr(main_module.app.state, "allow_header_auth_fallback"):
        delattr(main_module.app.state, "allow_header_auth_fallback")
    cast(Any, main_module)._policy_service = None


def test_v1_query_returns_explainable_contract(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    async def synthesize_grounded_answer(**_kwargs: Any) -> dict[str, Any]:
        return {
            "answer": "I cannot answer from the available retrieval evidence.",
            "provider": {
                "provider_name": "deterministic_contract",
                "model": "fixture",
                "configured": True,
            },
            "ran": False,
            "reason": None,
            "generation_status": "verification_failed",
            "answer_status": "verification_failed",
        }

    async def verify_synthesized_answer(**_kwargs: Any) -> dict[str, str]:
        return {"status": "verification_failed"}

    monkeypatch.setattr(
        main, "_synthesize_grounded_answer", synthesize_grounded_answer, raising=False
    )
    monkeypatch.setattr(
        main, "_verify_synthesized_answer", verify_synthesized_answer, raising=False
    )

    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/query",
            json={"query": "What is canonical?", "top_k": 3},
            headers=TENANT_HEADERS,
        )
        history = client.get("/v1/history", headers=TENANT_HEADERS)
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


def test_legacy_retrieve_preserves_canonical_occurrence_and_parent(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, FakePool(), service)
    config: RAGConfig = cast(Any, RAGConfig)(
        _env_file=None, rag_config_toml_path="", rag_llm_provider=""
    )
    occurrence_id = uuid.UUID("00000000-0000-0000-0000-000000000024")
    parent_id = uuid.UUID("00000000-0000-0000-0000-000000000025")
    retrieve = service.retrieve

    async def retrieve_occurrence(request: Any) -> RetrievalResult:
        result = await retrieve(request)
        result.results[0].occurrence_id = occurrence_id
        result.results[0].parent_id = parent_id
        return result

    async def effective_config(*_args: Any, **_kwargs: Any) -> RAGConfig:
        return config

    monkeypatch.setattr(service, "retrieve", retrieve_occurrence)
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    try:
        response = TestClient(main.app).post(
            "/api/retrieve", json={"query": "Canonical provenance"}, headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["occurrence_id"] == str(occurrence_id)
    assert result["parent_id"] == str(parent_id)
    assert result["chunk_id"] == "00000000-0000-0000-0000-000000000021"
    assert result["document_id"] == "00000000-0000-0000-0000-000000000022"
    assert result["metadata"]["evidence_id"] == "evidence-1"
    assert service.close_calls == 1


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
            "/v1/chat/stream?query=smoke&agent=default",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert [name for name, _payload in events] == ["token", "complete", "done"]
    complete = events[1][1]
    assert complete["stream_metadata"] == {"done": True, "terminal": True}
    assert all(route.path != "/api/chat/stream" for route in main.app.routes)


def test_v1_chat_stream_returns_explicit_error_when_selected_agent_is_disabled(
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
    assert [name for name, _payload in events] == ["metadata", "error"]
    metadata = events[0][1]
    error = events[1][1]
    assert metadata["agent"] == "critic"
    assert metadata["reason"] == "agent_disabled"
    assert error["reason"] == "agent_disabled"
    assert error["stream_metadata"]["surface"] == "bidirectional_chat"


def test_memory_api_mount_uses_authorized_context_not_body(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    store = InMemoryTemporalMemoryStore()
    captured_kwargs: dict[str, Any] = {}

    def store_factory(**kwargs: Any) -> object:
        captured_kwargs.update(kwargs)
        return store

    main.app.state.allow_header_auth_fallback = True
    main.app.state.memory_store_factory = store_factory
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_memory_store_provider="postgres",
            rag_temporal_memory_enabled=True,
        ),
    )
    client = TestClient(main.app)

    try:
        response = client.post(
            "/v1/memory",
            headers=TENANT_HEADERS,
            json={
                "memory_id": "mem-mounted",
                "text": "server context owns tenant and subject",
                "metadata": {"tenant_id": "evil-tenant", "subject_id": "evil-subject"},
            },
        )
    finally:
        if hasattr(main.app.state, "memory_store_factory"):
            delattr(main.app.state, "memory_store_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["tenant_id"] == "tenant-a"
    assert body["subject_id"] == "alice"
    assert body["memory"]["tenant_id"] == "tenant-a"
    assert body["memory"]["subject_id"] == "alice"
    assert captured_kwargs["tenant_id"] == "tenant-a"
    assert captured_kwargs["config"].rag_memory_store_provider == "postgres"


def test_code_aware_ingestion_api_uses_authorized_tenant_and_persists_graph(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_code_ingestion_enabled=True,
            rag_code_ingestion_mode="code",
        ),
    )
    persisted_records: dict[str, Any] = {}
    canonical_calls: list[dict[str, Any]] = []

    class Store:
        async def persist(self, records: Any) -> None:
            persisted_records["records"] = records

    class CanonicalService:
        async def ingest_text(self, text: str, **kwargs: Any) -> Any:
            canonical_calls.append({"text": text, **kwargs})
            return SimpleNamespace(
                success=True,
                metadata={"document_id": "00000000-0000-0000-0000-00000000c0de"},
                stats=SimpleNamespace(
                    documents_processed=1,
                    parent_chunks=1,
                    child_chunks=2,
                    chunks_stored=2,
                ),
            )

        async def close(self) -> None:
            return None

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(
            "app.py",
            "import json\n\nclass Service:\n    def run(self):\n        return json.dumps({'ok': True})\n",
        )

    storage = InMemoryObjectStorage()
    main.app.state.allow_header_auth_fallback = True
    main.app.state.code_archive_object_storage_factory = lambda **_kwargs: storage
    main.app.state.code_graph_store_factory = lambda _pool: Store()
    main.app.state.code_canonical_ingestion_service_factory = lambda **_kwargs: CanonicalService()

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/code",
            headers=TENANT_HEADERS,
            data={"source_root_id": "repo-a", "collection": "code"},
            files={"file": ("repo.zip", io.BytesIO(archive.getvalue()), "application/zip")},
        )
    finally:
        if hasattr(main.app.state, "code_archive_object_storage_factory"):
            delattr(main.app.state, "code_archive_object_storage_factory")
        if hasattr(main.app.state, "code_graph_store_factory"):
            delattr(main.app.state, "code_graph_store_factory")
        if hasattr(main.app.state, "code_canonical_ingestion_service_factory"):
            delattr(main.app.state, "code_canonical_ingestion_service_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["job"]["tenant_id"] == "tenant-a"
    assert body["job"]["workflow_name"] == "code_aware_ingestion"
    assert body["state"]["persisted_graph"] is True
    assert body["state"]["persisted_searchable_content"] is True
    assert body["result"]["manifest"]["source_root_id"] == "repo-a"
    assert body["result"]["record_counts"]["rag_code_files"] == 1
    assert body["searchable_content"]["documents_processed"] == 1
    assert body["searchable_content"]["chunks_stored"] == 2
    assert canonical_calls[0]["tenant_id"] == "tenant-a"
    assert canonical_calls[0]["collection"] == "code"
    assert canonical_calls[0]["source_uri"] == "code-archive://repo-a/app.py"
    records = persisted_records["records"]
    assert {record.tenant_id for record in records.files} == {"tenant-a"}
    assert any(
        row["workflow_name"] == "code_aware_ingestion" and row["status"] == "completed"
        for row in pool.connection.workflow_state_rows.values()
    )


def test_code_aware_ingestion_api_fails_closed_when_flag_disabled(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_code_ingestion_enabled=False,
            rag_code_ingestion_mode="disabled",
        ),
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("app.py", "print('blocked')\n")
    storage = InMemoryObjectStorage()
    main.app.state.allow_header_auth_fallback = True
    main.app.state.code_archive_object_storage_factory = lambda **_kwargs: storage

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/code",
            headers=TENANT_HEADERS,
            data={"source_root_id": "repo-a"},
            files={"file": ("repo.zip", io.BytesIO(archive.getvalue()), "application/zip")},
        )
    finally:
        if hasattr(main.app.state, "code_archive_object_storage_factory"):
            delattr(main.app.state, "code_archive_object_storage_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 403, response.text
    detail = response.json()["detail"]
    assert detail["reason"] == "code_aware_ingestion_failed"
    assert detail["job_id"].startswith("code-aware-")
    assert any(
        call[3] == "code_aware_ingestion" and call[4] == "failed"
        for call in pool.connection.execute_calls
        if "INSERT INTO rag_workflow_jobs" in str(call[0])
    )


def test_code_aware_ingestion_api_rejects_foreign_workflow_job_id_without_handlers(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_code_ingestion_enabled=True,
            rag_code_ingestion_mode="code",
        ),
    )
    pool.connection._workflow_row(
        job_id="code-aware-foreign",
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
        metadata={},
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("app.py", "print('blocked')\n")
    graph_called = False
    canonical_called = False

    def graph_factory(_pool: Any) -> Any:
        nonlocal graph_called
        graph_called = True
        raise AssertionError("graph persistence must not run for job-id conflict")

    def canonical_factory(**_kwargs: Any) -> Any:
        nonlocal canonical_called
        canonical_called = True
        raise AssertionError("canonical ingestion must not run for job-id conflict")

    storage = InMemoryObjectStorage()
    main.app.state.allow_header_auth_fallback = True
    main.app.state.code_archive_object_storage_factory = lambda **_kwargs: storage
    main.app.state.code_graph_store_factory = graph_factory
    main.app.state.code_canonical_ingestion_service_factory = canonical_factory

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/code",
            headers=TENANT_HEADERS,
            data={"source_root_id": "repo-a", "job_id": "code-aware-foreign"},
            files={"file": ("repo.zip", io.BytesIO(archive.getvalue()), "application/zip")},
        )
    finally:
        if hasattr(main.app.state, "code_archive_object_storage_factory"):
            delattr(main.app.state, "code_archive_object_storage_factory")
        if hasattr(main.app.state, "code_graph_store_factory"):
            delattr(main.app.state, "code_graph_store_factory")
        if hasattr(main.app.state, "code_canonical_ingestion_service_factory"):
            delattr(main.app.state, "code_canonical_ingestion_service_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 409, response.text
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": "code-aware-foreign",
        "workflow_name": "other_workflow",
    }
    assert graph_called is False
    assert canonical_called is False
    assert (
        pool.connection.workflow_state_rows[("tenant-a", "code-aware-foreign")]["workflow_name"]
        == "other_workflow"
    )


def test_code_aware_ingestion_api_rejects_archive_traversal_before_persist(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_code_ingestion_enabled=True,
            rag_code_ingestion_mode="code",
        ),
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("../evil.py", "print('escape')\n")
    graph_called = False
    canonical_called = False

    def graph_factory(_pool: Any) -> Any:
        nonlocal graph_called
        graph_called = True
        raise AssertionError("graph persistence must not run for invalid archives")

    def canonical_factory(**_kwargs: Any) -> Any:
        nonlocal canonical_called
        canonical_called = True
        raise AssertionError("canonical ingestion must not run for invalid archives")

    storage = InMemoryObjectStorage()
    main.app.state.allow_header_auth_fallback = True
    main.app.state.code_archive_object_storage_factory = lambda **_kwargs: storage
    main.app.state.code_graph_store_factory = graph_factory
    main.app.state.code_canonical_ingestion_service_factory = canonical_factory

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/code",
            headers=TENANT_HEADERS,
            data={"source_root_id": "repo-a"},
            files={"file": ("evil.zip", io.BytesIO(archive.getvalue()), "application/zip")},
        )
    finally:
        if hasattr(main.app.state, "code_archive_object_storage_factory"):
            delattr(main.app.state, "code_archive_object_storage_factory")
        if hasattr(main.app.state, "code_graph_store_factory"):
            delattr(main.app.state, "code_graph_store_factory")
        if hasattr(main.app.state, "code_canonical_ingestion_service_factory"):
            delattr(main.app.state, "code_canonical_ingestion_service_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["reason"] == "code_aware_ingestion_failed"
    assert graph_called is False
    assert canonical_called is False


def test_code_aware_ingestion_api_resumes_failed_partial_job_without_replaying_graph(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_code_ingestion_enabled=True,
            rag_code_ingestion_mode="code",
        ),
    )

    graph_persist_calls = 0
    canonical_calls = 0

    class Store:
        async def persist(self, _records: Any) -> None:
            nonlocal graph_persist_calls
            graph_persist_calls += 1

    class FlakyCanonicalService:
        async def ingest_text(self, _text: str, **_kwargs: Any) -> Any:
            nonlocal canonical_calls
            canonical_calls += 1
            if canonical_calls == 1:
                raise RuntimeError("canonical interrupted after graph")
            return SimpleNamespace(
                success=True,
                metadata={"document_id": "00000000-0000-0000-0000-00000000cafe"},
                stats=SimpleNamespace(
                    documents_processed=1,
                    parent_chunks=1,
                    child_chunks=1,
                    chunks_stored=1,
                ),
            )

        async def close(self) -> None:
            return None

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("pkg/app.py", "def answer():\n    return 42\n")

    storage = InMemoryObjectStorage()
    main.app.state.allow_header_auth_fallback = True
    main.app.state.code_archive_object_storage_factory = lambda **_kwargs: storage
    main.app.state.code_graph_store_factory = lambda _pool: Store()
    main.app.state.code_canonical_ingestion_service_factory = (
        lambda **_kwargs: FlakyCanonicalService()
    )

    try:
        first = TestClient(main.app).post(
            "/v1/ingestion/code",
            headers=TENANT_HEADERS,
            data={
                "source_root_id": "repo-resume",
                "collection": "code",
                "job_id": "code-aware-resume",
            },
            files={"file": ("repo.zip", io.BytesIO(archive.getvalue()), "application/zip")},
        )
        second = TestClient(main.app).post(
            "/v1/ingestion/code",
            headers=TENANT_HEADERS,
            data={"job_id": "code-aware-resume"},
        )
    finally:
        if hasattr(main.app.state, "code_archive_object_storage_factory"):
            delattr(main.app.state, "code_archive_object_storage_factory")
        if hasattr(main.app.state, "code_graph_store_factory"):
            delattr(main.app.state, "code_graph_store_factory")
        if hasattr(main.app.state, "code_canonical_ingestion_service_factory"):
            delattr(main.app.state, "code_canonical_ingestion_service_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert first.status_code == 503, first.text
    first_detail = first.json()["detail"]
    assert first_detail["job"]["status"] == "failed"
    assert first_detail["state"]["persisted_graph"] is True
    assert first_detail["state"]["persisted_searchable_content"] is False
    assert first_detail["job"]["completed_steps"] == ["archive_validate", "code_graph_persist"]
    assert second.status_code == 201, second.text
    body = second.json()
    assert body["job"]["status"] == "completed"
    assert body["job"]["completed_steps"] == [
        "archive_validate",
        "code_graph_persist",
        "canonical_text_ingest",
    ]
    assert body["state"]["persisted_graph"] is True
    assert body["state"]["persisted_searchable_content"] is True
    assert body["searchable_content"]["documents_processed"] == 1
    assert graph_persist_calls == 1
    assert canonical_calls == 2
    assert storage.puts == 1


def test_feed_coordinator_api_validates_urls_and_reports_truthful_counts(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_feed_ingestion_enabled=True,
            feed_rss_enabled=True,
        ),
    )
    validated: list[dict[str, Any]] = []

    def validate_url(url: str, **kwargs: Any) -> str:
        validated.append({"url": url, **kwargs})
        return "https://feeds.example.test/rss"

    class Coordinator:
        async def ingest_all(self) -> list[Any]:
            return [
                SimpleNamespace(
                    source="rss",
                    status="success",
                    items_total=3,
                    items_accepted=2,
                    items_duplicate=1,
                    items_failed=0,
                    items_not_ingested=0,
                    error=None,
                    details={"urls": 1},
                ),
                SimpleNamespace(
                    source="gdelt",
                    status="disabled",
                    items_total=0,
                    items_accepted=0,
                    items_duplicate=0,
                    items_failed=0,
                    items_not_ingested=0,
                    error=None,
                    details={},
                ),
            ]

    captured_kwargs: dict[str, Any] = {}

    def coordinator_factory(**kwargs: Any) -> Coordinator:
        captured_kwargs.update(kwargs)
        return Coordinator()

    monkeypatch.setattr(main, "validate_provider_endpoint_url", validate_url)
    main.app.state.allow_header_auth_fallback = True
    main.app.state.feed_coordinator_factory = coordinator_factory

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/feeds",
            headers=TENANT_HEADERS,
            json={"feed_urls": ["https://feeds.example.test/rss"], "collection": "feeds-a"},
        )
    finally:
        if hasattr(main.app.state, "feed_coordinator_factory"):
            delattr(main.app.state, "feed_coordinator_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["job"]["tenant_id"] == "tenant-a"
    assert body["job"]["workflow_name"] == "feed_coordinator"
    assert body["summary"]["status"] == "completed"
    assert body["summary"]["items_total"] == 3
    assert body["summary"]["items_accepted"] == 2
    assert body["summary"]["items_duplicate"] == 1
    assert captured_kwargs["tenant_id"] == "tenant-a"
    assert captured_kwargs["collection"] == "feeds-a"
    assert captured_kwargs["pool"] is pool
    assert captured_kwargs["feed_urls"] == ["https://feeds.example.test/rss"]
    assert validated == [
        {
            "url": "https://feeds.example.test/rss",
            "allow_http": False,
            "allow_local_loopback": False,
            "resolve_hostname": True,
        }
    ]
    assert any(
        call[3] == "feed_coordinator" and call[4] == "completed"
        for call in pool.connection.execute_calls
        if "INSERT INTO rag_workflow_jobs" in str(call[0])
    )


def test_feed_coordinator_api_rejects_unsafe_url_before_producer(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(
            default_tenant_id="default",
            rag_feed_ingestion_enabled=True,
            feed_rss_enabled=True,
        ),
    )
    called = False

    def coordinator_factory(**_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("producer must not be constructed for unsafe URLs")

    def reject_url(_url: str, **_kwargs: Any) -> str:
        raise ValueError("blocked private address")

    monkeypatch.setattr(main, "validate_provider_endpoint_url", reject_url)
    main.app.state.allow_header_auth_fallback = True
    main.app.state.feed_coordinator_factory = coordinator_factory

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/feeds",
            headers=TENANT_HEADERS,
            json={"feed_urls": ["http://127.0.0.1/rss"]},
        )
    finally:
        if hasattr(main.app.state, "feed_coordinator_factory"):
            delattr(main.app.state, "feed_coordinator_factory")
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["reason"] == "unsafe_feed_url"
    assert called is False


def test_feed_coordinator_api_fails_closed_when_disabled(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: RAGConfig(default_tenant_id="default", rag_feed_ingestion_enabled=False),
    )
    main.app.state.allow_header_auth_fallback = True

    try:
        response = TestClient(main.app).post(
            "/v1/ingestion/feeds",
            headers=TENANT_HEADERS,
            json={"feed_urls": ["https://feeds.example.test/rss"]},
        )
    finally:
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert response.status_code == 403, response.text
    assert response.json()["detail"]["reason"] == "feed_ingestion_disabled"


def test_capabilities_report_effective_tenant_flags(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)

    async def effective_config(_pool: Any, tenant_id: str) -> RAGConfig:
        return RAGConfig(
            default_tenant_id="default",
            rag_code_ingestion_enabled=tenant_id == "tenant-a",
            rag_code_ingestion_mode="code" if tenant_id == "tenant-a" else "disabled",
            rag_feed_ingestion_enabled=tenant_id == "tenant-a",
            feed_rss_enabled=tenant_id == "tenant-a",
        )

    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app)

    try:
        tenant_a = client.get("/v1/ingestion/capabilities", headers=TENANT_HEADERS)
        legacy_tenant_a = client.get("/capabilities", headers=TENANT_HEADERS)
        tenant_b = client.get(
            "/v1/ingestion/capabilities",
            headers={
                **TENANT_HEADERS,
                "X-Tenant-ID": "tenant-b",
                "X-Subject-Tenants": "tenant-b",
            },
        )
    finally:
        main.app.state.allow_header_auth_fallback = False
        _clear_app(main)

    assert tenant_a.status_code == 200
    assert legacy_tenant_a.status_code == 200
    assert tenant_b.status_code == 200
    assert legacy_tenant_a.json() == tenant_a.json()
    assert tenant_a.json()["tenant_id"] == "tenant-a"
    assert tenant_a.json()["capabilities"]["code_ingestion"] == {
        "enabled": True,
        "mode": "code",
        "upload_archive": True,
        "server_source_path": False,
        "endpoint": "/v1/ingestion/code",
    }
    assert tenant_a.json()["capabilities"]["feed_ingestion"]["enabled"] is True
    assert tenant_a.json()["capabilities"]["feed_ingestion"]["sources"]["rss"] is True
    assert tenant_b.json()["tenant_id"] == "tenant-b"
    assert tenant_b.json()["capabilities"]["code_ingestion"]["enabled"] is False
    assert tenant_b.json()["capabilities"]["feed_ingestion"]["enabled"] is False


def test_ingestion_job_contracts_parse_json_string_payloads() -> None:
    main = _load_dashboard_main()
    row = {
        "job_id": "job-json",
        "tenant_id": "tenant-a",
        "workflow_name": "dashboard_ingestion",
        "status": "completed",
        "payload": json.dumps({"file_name": "contract.txt", "file_type": "txt"}),
        "metadata": json.dumps({"progress": 1.0, "stages": [], "result": {"chunks": 1}}),
        "error": None,
        "created_at": datetime(2026, 4, 29, 12, 0, 0),
        "updated_at": datetime(2026, 4, 29, 12, 1, 0),
    }

    legacy = main._dashboard_ingestion_job_row_to_model(row)
    versioned = main._workflow_job(row)

    assert legacy.file_name == "contract.txt"
    assert legacy.file_type == "txt"
    assert legacy.progress == 1.0
    assert legacy.result == {"chunks": 1}
    assert versioned["file_name"] == "contract.txt"
    assert versioned["file_type"] == "txt"
    assert versioned["progress"] == 1.0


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
        failed_detail = client.get(
            "/v1/ingestion/jobs/job-extraction-failed", headers=TENANT_HEADERS
        )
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


class IngestionJobsFailureConnection(FakeConnection):
    def __init__(self, *, fail_fetch: bool = False, fail_fetchrow: bool = False) -> None:
        super().__init__()
        self.fail_fetch = fail_fetch
        self.fail_fetchrow = fail_fetchrow

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        if "from rag_workflow_jobs" in str(args[0]).lower() and self.fail_fetch:
            raise RuntimeError("super-secret ingestion jobs password leaked")
        return await super().fetch(*args)

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        if "from rag_workflow_jobs" in str(args[0]).lower() and self.fail_fetchrow:
            raise RuntimeError("super-secret ingestion jobs password leaked")
        return await super().fetchrow(*args)


class IngestionJobsFailurePool(FakePool):
    def __init__(self, *, fail_fetch: bool = False, fail_fetchrow: bool = False) -> None:
        self.connection = IngestionJobsFailureConnection(
            fail_fetch=fail_fetch, fail_fetchrow=fail_fetchrow
        )


class MissingIngestionJobConnection(FakeConnection):
    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        if "from rag_workflow_jobs" in str(args[0]).lower():
            self.fetchrow_calls.append(args)
            return None
        return await super().fetchrow(*args)


class MissingIngestionJobPool(FakePool):
    def __init__(self) -> None:
        self.connection = MissingIngestionJobConnection()


def test_v1_ingestion_jobs_fail_closed_on_database_errors(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = IngestionJobsFailurePool(fail_fetch=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get("/v1/ingestion/jobs", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "ingestion_jobs_unavailable"}
    assert "super-secret" not in response.text
    assert "password" not in response.text


def test_v1_ingestion_jobs_fail_closed_when_authorized_content_pool_missing(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(
        main,
        "_policy_service",
        TenantPolicyService(config=config, tenant_configs={"default": {}, "tenant-a": {}}),
    )
    main.app.state.allow_header_auth_fallback = True
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: None

    async def no_pool() -> None:
        return None

    monkeypatch.setattr(main, "_resolve_db_pool", no_pool)

    try:
        response = TestClient(main.app).get("/v1/ingestion/jobs", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "ingestion_jobs_unavailable"}


def test_v1_ingestion_job_detail_fail_closed_on_database_errors(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = IngestionJobsFailurePool(fail_fetchrow=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get(
            "/v1/ingestion/jobs/job-contract", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "ingestion_jobs_unavailable"}
    assert "super-secret" not in response.text
    assert "password" not in response.text


def test_v1_ingestion_job_detail_fail_closed_when_authorized_content_pool_missing(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(
        main,
        "_policy_service",
        TenantPolicyService(config=config, tenant_configs={"default": {}, "tenant-a": {}}),
    )
    main.app.state.allow_header_auth_fallback = True
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: None

    async def no_pool() -> None:
        return None

    monkeypatch.setattr(main, "_resolve_db_pool", no_pool)

    try:
        response = TestClient(main.app).get(
            "/v1/ingestion/jobs/job-contract", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "ingestion_jobs_unavailable"}


def test_v1_ingestion_job_detail_preserves_404_for_legitimate_absence(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = MissingIngestionJobPool()
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get(
            "/v1/ingestion/jobs/job-missing", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "Ingestion job not found"}


def test_v1_ingestion_jobs_preserve_membership_denial_before_store_access(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = IngestionJobsFailurePool(fail_fetch=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get(
            "/v1/ingestion/jobs",
            headers={**TENANT_HEADERS, "X-Tenant-ID": "tenant-b"},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403, response.text
    assert pool.connection.fetch_calls == []


def test_v1_ingestion_job_detail_preserves_membership_denial_before_store_access(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = IngestionJobsFailurePool(fail_fetchrow=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get(
            "/v1/ingestion/jobs/job-contract",
            headers={**TENANT_HEADERS, "X-Tenant-ID": "tenant-b"},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403, response.text
    assert pool.connection.fetchrow_calls == []


def test_document_listing_routes_compute_chunk_counts_without_physical_column(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = DocumentListingPool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    client = TestClient(main.app, raise_server_exceptions=False)

    try:
        v1_documents = client.get("/v1/documents", headers=TENANT_HEADERS)
        database_documents = client.get("/api/database/documents?limit=50", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert pool.connection.sql_errors == []
    assert v1_documents.status_code == 200, v1_documents.text
    assert database_documents.status_code == 200, database_documents.text
    assert v1_documents.json()["documents"][0]["chunk_count"] == 3
    assert database_documents.json()["documents"][0]["chunk_count"] == 3
    assert len(pool.connection.fetch_calls) == 2


def test_document_listing_routes_return_valid_empty_lists(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = DocumentListingPool(rows=[])
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    client = TestClient(main.app, raise_server_exceptions=False)

    try:
        v1_documents = client.get("/v1/documents", headers=TENANT_HEADERS)
        database_documents = client.get("/api/database/documents?limit=50", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert pool.connection.sql_errors == []
    assert v1_documents.status_code == 200, v1_documents.text
    assert database_documents.status_code == 200, database_documents.text
    assert v1_documents.json() == {
        "api_version": "v1",
        "documents": [],
        "pagination": {"total": 0},
    }
    assert database_documents.json()["documents"] == []


def test_document_listing_routes_fail_closed_on_database_errors(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = DocumentListingPool(fail=True)
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    client = TestClient(main.app, raise_server_exceptions=False)

    try:
        v1_documents = client.get("/v1/documents", headers=TENANT_HEADERS)
        database_documents = client.get("/api/database/documents?limit=50", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    for response in (v1_documents, database_documents):
        assert response.status_code == 503, response.text
        body = response.text.lower()
        assert "super-secret" not in body
        assert "password" not in body


def test_document_listing_routes_return_503_without_database_pool(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default", database_url="postgresql://missing")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app, raise_server_exceptions=False)

    try:
        v1_documents = client.get("/v1/documents", headers=TENANT_HEADERS)
        database_documents = client.get("/api/database/documents?limit=50", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert v1_documents.status_code == 503, v1_documents.text
    assert database_documents.status_code == 503, database_documents.text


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
    assert feedback.json()["feedback"]["persistence"] == {
        "status": "persisted",
        "target": "rag_dashboard_feedback",
        "reason": "ok",
    }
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
    assert len(trace_detail_reads) == 2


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
    assert {"pdf", "docx", "xlsx", "csv", "txt", "md"}.issubset(supported_formats)
    assert "doc" not in supported_formats
    assert "xls" not in supported_formats


def test_v1_graphs_sql_and_neo4j_share_frontend_schema(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    service = FakeRetrievalService()
    _configure_app(monkeypatch, main, pool, service)
    client = TestClient(main.app)
    fake_neo4j = FakeNeo4jGraphStore()

    try:
        sql_response = client.get("/v1/graphs", headers=TENANT_HEADERS)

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
        monkeypatch.setattr(main.graph_runtime, "create_graph_store", lambda **_kwargs: fake_neo4j)

        neo4j_response = client.get("/v1/graphs", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert sql_response.status_code == 200
    assert neo4j_response.status_code == 200
    sql_body = sql_response.json()
    neo4j_body = neo4j_response.json()
    assert set(sql_body) == {"api_version", "nodes", "edges", "stats", "pagination", "metadata"}
    assert set(neo4j_body) == {"api_version", "nodes", "edges", "stats", "pagination", "metadata"}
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
    assert set(neo4j_body["pagination"]) == {
        "next_cursor",
        "has_more",
        "total_nodes",
        "total_edges",
    }
    assert neo4j_body["pagination"]["next_cursor"] is None
    assert neo4j_body["pagination"]["has_more"] is False
    assert fake_neo4j.temporal_calls[0]["tenant_id"] == "tenant-a"
    assert fake_neo4j.temporal_calls[0]["filters"] == {
        "tenant_id": "tenant-a",
        "namespace": "tenant:tenant-a",
    }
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
        "/capabilities",
        "/v1/ingestion/capabilities",
        "/v1/feedback",
        "/v1/ingestion/code",
        "/v1/ingestion/feeds",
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

    chat_stream = schema["paths"]["/v1/chat/stream"]["get"]
    assert chat_stream["parameters"]
    assert chat_stream["responses"]

    memory_create = schema["paths"]["/v1/memory"]["post"]
    assert memory_create["requestBody"]
    assert memory_create["responses"]

    assert schema["components"]["schemas"]
    assert "/api/code-aware/status" not in schema["paths"]


def test_no_api_v1_namespace_is_registered() -> None:
    main = _load_dashboard_main()

    assert all(not route.path.startswith("/api/v1") for route in main.app.routes)


def test_v1_query_degrades_without_retrieval_dependencies(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    monkeypatch.setattr(
        main, "get_settings", lambda: RAGConfig(default_tenant_id="default", rag_llm_provider="")
    )

    response = TestClient(main.app).post("/v1/query", json={"query": "local smoke"})

    assert response.status_code == 200
    body = response.json()
    assert body["api_version"] == "v1"
    assert body["generation_status"] == "not_run"
    assert body["metadata"]["warnings"][0]["degraded"] is True


def test_provider_matrix_canonical_routes_return_stable_shapes() -> None:
    main = _load_dashboard_main()
    main.app.state.allow_header_auth_fallback = True
    client = TestClient(main.app)

    providers = client.get("/v1/providers")
    config = client.get("/v1/providers/config")
    readiness = client.post(
        "/v1/providers/readiness",
        json={"provider_kind": "embedding", "provider_name": "jina"},
        headers=TENANT_HEADERS,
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


class TraceFailureConnection(FakeConnection):
    def __init__(self, *, fail_fetch: bool = False, fail_fetchrow: bool = False) -> None:
        super().__init__()
        self.fail_fetch = fail_fetch
        self.fail_fetchrow = fail_fetchrow

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "rag_query_traces" in query and self.fail_fetch:
            raise RuntimeError("super-secret trace store password leaked")
        return await super().fetch(query, *args)

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "rag_query_traces" in query and self.fail_fetchrow:
            raise RuntimeError("super-secret trace store password leaked")
        return await super().fetchrow(query, *args)


class TraceFailurePool(FakePool):
    def __init__(self, *, fail_fetch: bool = False, fail_fetchrow: bool = False) -> None:
        self.connection = TraceFailureConnection(fail_fetch=fail_fetch, fail_fetchrow=fail_fetchrow)


class MissingTraceConnection(FakeConnection):
    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append((query, *args))
        if "rag_query_traces" in query:
            return None
        return await super().fetchrow(query, *args)


class MissingTracePool(FakePool):
    def __init__(self) -> None:
        self.connection = MissingTraceConnection()


def test_v1_traces_fail_closed_on_database_errors(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = TraceFailurePool(fail_fetch=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get("/v1/traces", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "Query traces unavailable"}
    assert "super-secret" not in response.text
    assert "password" not in response.text


def test_v1_traces_fail_closed_when_authorized_content_pool_missing(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(
        main,
        "_policy_service",
        TenantPolicyService(config=config, tenant_configs={"default": {}, "tenant-a": {}}),
    )
    main.app.state.allow_header_auth_fallback = True
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: None

    async def no_pool() -> None:
        return None

    monkeypatch.setattr(main, "_resolve_db_pool", no_pool)

    try:
        response = TestClient(main.app).get("/v1/traces", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "Query traces unavailable"}


def test_v1_trace_detail_fail_closed_on_database_errors(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = TraceFailurePool(fail_fetchrow=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get("/v1/traces/trace-contract", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "Query traces unavailable"}
    assert "super-secret" not in response.text
    assert "password" not in response.text


def test_v1_trace_detail_fail_closed_when_authorized_content_pool_missing(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(
        main,
        "_policy_service",
        TenantPolicyService(config=config, tenant_configs={"default": {}, "tenant-a": {}}),
    )
    main.app.state.allow_header_auth_fallback = True
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: None

    async def no_pool() -> None:
        return None

    monkeypatch.setattr(main, "_resolve_db_pool", no_pool)

    try:
        response = TestClient(main.app).get("/v1/traces/trace-contract", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 503, response.text
    assert response.json() == {"detail": "Query traces unavailable"}


def test_v1_trace_detail_preserves_404_for_legitimate_absence(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = MissingTracePool()
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get("/v1/traces/trace-missing", headers=TENANT_HEADERS)
    finally:
        _clear_app(main)

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "Trace not found"}


def test_v1_traces_preserve_membership_denial_before_store_access(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = TraceFailurePool(fail_fetch=True)
    _configure_app(monkeypatch, main, pool, FakeRetrievalService())

    try:
        response = TestClient(main.app).get(
            "/v1/traces",
            headers={**TENANT_HEADERS, "X-Tenant-ID": "tenant-b"},
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403, response.text
    assert pool.connection.fetch_calls == []
