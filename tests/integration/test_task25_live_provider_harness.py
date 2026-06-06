# ruff: noqa: E402
# pyright: reportMissingTypeStubs=false, reportUnusedFunction=false

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("openai")

from triple_hybrid_rag.contracts import ArtifactKind, EmbeddingArtifact, QueryTrace
from triple_hybrid_rag.graph.backends import Neo4jGraphStore
from triple_hybrid_rag.memory import GraphitiMemoryStore, Mem0MemoryStore
from triple_hybrid_rag.providers import LangfuseObservabilityProvider, create_observability_provider
from triple_hybrid_rag.retrieval.stores import QdrantVectorStore, WeaviateVectorStore
from triple_hybrid_rag.web_search import BraveWebSearchProvider, ExaWebSearchProvider
from triple_hybrid_rag.workflows import TemporalWorkflowAdapter

pytestmark = pytest.mark.asyncio

EVIDENCE_PATH = (
    Path(__file__).resolve().parents[2] / ".sisyphus/evidence/task-25-provider-skips.txt"
)


@pytest.fixture(scope="module", autouse=True)
def _reset_provider_evidence() -> None:
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    evidence_header = (
        "# Task 25 Provider Integration Harness\n"
        "Statuses are PASS when live smoke ran, SKIP when required env/service is absent, "
        "and FAIL when configured live smoke failed. Secret values are redacted.\n"
    )
    _ = EVIDENCE_PATH.write_text(evidence_header, encoding="utf-8")


def _write_status(provider: str, status: str, reason: str) -> None:
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    safe_reason = reason
    for key in (
        "QDRANT_API_KEY",
        "WEAVIATE_API_KEY",
        "NEO4J_PASSWORD",
        "GRAPHITI_API_KEY",
        "MEM0_API_KEY",
        "BRAVE_API_KEY",
        "EXA_API_KEY",
        "TEMPORAL_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    ):
        raw = os.getenv(key)
        if raw:
            safe_reason = safe_reason.replace(raw, "<redacted>")
    with EVIDENCE_PATH.open("a", encoding="utf-8") as handle:
        _ = handle.write(f"{provider}: {status} - {safe_reason}\n")


def _require_env(provider: str, names: tuple[str, ...]) -> None:
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        reason = f"missing required env: {', '.join(missing)}"
        _write_status(provider, "SKIP", reason)
        pytest.skip(reason)


def _embedding(tenant_id: str, suffix: str, vector: list[float]) -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embedding_id=f"task25-{tenant_id}-{suffix}",
        owner_type=ArtifactKind.CHUNK,
        owner_id=f"chunk-task25-{tenant_id}-{suffix}",
        tenant_id=tenant_id,
        model_id="task-25-live-smoke-model",
        dimensions=len(vector),
        normalized=True,
        provider="task-25-live-smoke",
        version="test-v1",
        created_at=datetime.now(UTC),
        document_id=f"document-task25-{tenant_id}-{suffix}",
        chunk_id=f"chunk-task25-{tenant_id}-{suffix}",
        vector=vector,
        metadata={"text": f"task 25 live provider smoke {tenant_id}"},
    )


async def _run_provider_smoke(provider: str, smoke: Callable[[], Awaitable[str]]) -> None:
    try:
        detail = await smoke()
    except pytest.skip.Exception:
        raise
    except Exception as exc:
        _write_status(provider, "FAIL", f"{type(exc).__name__}: {exc}")
        raise
    _write_status(provider, "PASS", detail)


async def test_task25_live_qdrant_provider_smoke() -> None:
    _require_env("qdrant", ("QDRANT_URL",))

    async def smoke() -> str:
        store = QdrantVectorStore(
            url=str(os.environ["QDRANT_URL"]),
            api_key=os.getenv("QDRANT_API_KEY", ""),
            collection=os.getenv("QDRANT_COLLECTION", "thr_task25_live"),
            expected_dimensions=3,
        )
        try:
            await store.upsert_embeddings(
                [_embedding("tenant-task25-qdrant", "q", [1.0, 0.0, 0.0])]
            )
            results = await store.search_vector(
                [1.0, 0.0, 0.0],
                tenant_id="tenant-task25-qdrant",
                top_k=1,
                filters={"namespace": "tenant:tenant-task25-qdrant"},
            )
            assert results
            await store.delete_embeddings(tenant_id="tenant-task25-qdrant")
        finally:
            await store.close()
        return "upsert/search/delete succeeded"

    await _run_provider_smoke("qdrant", smoke)


async def test_task25_live_weaviate_provider_smoke() -> None:
    _require_env("weaviate", ("WEAVIATE_URL",))

    async def smoke() -> str:
        store = WeaviateVectorStore(
            url=str(os.environ["WEAVIATE_URL"]),
            api_key=os.getenv("WEAVIATE_API_KEY", ""),
            collection=os.getenv("WEAVIATE_COLLECTION", "ThrTask25Live"),
            expected_dimensions=3,
        )
        try:
            await store.upsert_embeddings(
                [_embedding("tenant-task25-weaviate", "w", [1.0, 0.0, 0.0])]
            )
            results = await store.search_vector(
                [1.0, 0.0, 0.0],
                tenant_id="tenant-task25-weaviate",
                top_k=1,
                filters={"namespace": "tenant:tenant-task25-weaviate"},
            )
            assert results
            await store.delete_embeddings(tenant_id="tenant-task25-weaviate")
        finally:
            await store.close()
        return "upsert/search/delete succeeded"

    await _run_provider_smoke("weaviate", smoke)


async def test_task25_live_neo4j_provider_smoke() -> None:
    _require_env("neo4j", ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"))

    async def smoke() -> str:
        graph = Neo4jGraphStore()
        try:
            health = await graph.health()
            assert health.ready is True
        finally:
            await graph.close()
        return "health/schema validation succeeded"

    await _run_provider_smoke("neo4j", smoke)


@pytest.mark.parametrize(
    ("provider", "store_cls", "env_names"),
    [
        ("graphiti", GraphitiMemoryStore, ("GRAPHITI_BASE_URL", "GRAPHITI_API_KEY")),
        ("mem0", Mem0MemoryStore, ("MEM0_BASE_URL", "MEM0_API_KEY")),
    ],
)
async def test_task25_live_memory_provider_smoke(
    provider: str,
    store_cls: type[GraphitiMemoryStore] | type[Mem0MemoryStore],
    env_names: tuple[str, ...],
) -> None:
    _require_env(provider, env_names)

    async def smoke() -> str:
        store = store_cls()
        try:
            health = await store.health()
            assert health.ready is True
        finally:
            await store.close()
        return "health endpoint reported ready"

    await _run_provider_smoke(provider, smoke)


@pytest.mark.parametrize(
    ("provider", "provider_cls", "env_name"),
    [
        ("brave", BraveWebSearchProvider, "BRAVE_API_KEY"),
        ("exa", ExaWebSearchProvider, "EXA_API_KEY"),
    ],
)
async def test_task25_live_web_search_provider_smoke(
    provider: str,
    provider_cls: type[BraveWebSearchProvider] | type[ExaWebSearchProvider],
    env_name: str,
) -> None:
    _require_env(provider, (env_name,))

    async def smoke() -> str:
        web_provider = provider_cls(api_key=str(os.environ[env_name]))
        try:
            results = await web_provider.search(
                "Triple Hybrid RAG", tenant_id="tenant-task25", top_k=1
            )
            assert len(results) <= 1
        finally:
            await web_provider.close()
        return "search completed with zero or one result"

    await _run_provider_smoke(provider, smoke)


async def test_task25_live_temporal_provider_smoke() -> None:
    _require_env("temporal", ("TEMPORAL_ADDRESS",))

    async def smoke() -> str:
        adapter = TemporalWorkflowAdapter(
            address=str(os.environ["TEMPORAL_ADDRESS"]),
            namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
            task_queue=os.getenv("TEMPORAL_TASK_QUEUE", "triple-hybrid-rag"),
            api_key=os.getenv("TEMPORAL_API_KEY", ""),
            tls=os.getenv("TEMPORAL_TLS", "").lower() in {"1", "true", "yes"},
        )
        readiness = await adapter.readiness()
        assert readiness["ready"] is True
        return "readiness connected"

    await _run_provider_smoke("temporal", smoke)


async def test_task25_live_langfuse_provider_smoke() -> None:
    _require_env("langfuse", ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))

    async def smoke() -> str:
        provider = create_observability_provider(provider_name="langfuse", no_network=False)
        assert isinstance(provider, LangfuseObservabilityProvider)
        trace = QueryTrace(
            trace_id=f"task25-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}",
            tenant_id="tenant-task25",
            query="task 25 live langfuse smoke",
            steps=[],
            metadata={"source": "task25-live-provider-harness"},
        )
        await provider.record_query_trace(trace)
        await provider.close()
        return "redacted query trace export completed"

    await _run_provider_smoke("langfuse", smoke)
