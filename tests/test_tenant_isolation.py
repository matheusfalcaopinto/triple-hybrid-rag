"""Contract-first tenant isolation tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    EmbeddingArtifact,
    PageRange,
    SpanOffsets,
    VectorStoreProtocol,
)
from triple_hybrid_rag.policy import (
    SubjectContext,
    TenantPolicyError,
    TenantPolicyService,
    security_audit_event,
)
from triple_hybrid_rag.provenance import ProvenanceRepository
from triple_hybrid_rag.tenant import TenantContext, get_current_tenant_id
from triple_hybrid_rag.types import SearchChannel, SearchResult

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "database" / "schema.sql"


def _schema_text() -> str:
    return SCHEMA_PATH.read_text()


class InMemoryVectorStore:
    """Small vector store fake that honors tenant and namespace filters."""

    def __init__(self) -> None:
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
        filters = dict(filters or {})
        results = []
        for embedding in self.embeddings:
            if embedding.tenant_id != tenant_id:
                continue
            if any(embedding.metadata.get(key) != value for key, value in filters.items()):
                continue
            score = sum(
                left * right
                for left, right in zip(query_vector, embedding.vector or [], strict=False)
            )
            result = SearchResult(
                text=f"vector:{embedding.owner_id}",
                source_channel=SearchChannel.SEMANTIC,
                metadata={"tenant_id": embedding.tenant_id, **embedding.metadata},
            )
            result.semantic_score = score
            result.final_score = score
            results.append(result)
        return sorted(results, key=lambda item: item.final_score, reverse=True)[:top_k]


class InMemoryGraphStore:
    """Small graph fake that records calls and honors tenant filters."""

    def __init__(self) -> None:
        self.rows = [
            SearchResult(
                text="graph:tenant-a",
                source_channel=SearchChannel.GRAPH,
                metadata={"tenant_id": "tenant-a"},
            ),
            SearchResult(
                text="graph:tenant-b",
                source_channel=SearchChannel.GRAPH,
                metadata={"tenant_id": "tenant-b"},
            ),
        ]
        self.calls: list[dict[str, Any]] = []

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        self.calls.append(
            {"query": query, "tenant_id": tenant_id, "top_k": top_k, "filters": dict(filters or {})}
        )
        return [row for row in self.rows if row.metadata.get("tenant_id") == tenant_id][:top_k]

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[Any]:
        del tenant_id, owner_type, owner_id
        return []

    async def neighborhood(self, *args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        return []

    async def find_paths(self, *args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        return []

    async def temporal_slice(self, *args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        return []


class FakeConnection:
    @asynccontextmanager
    async def transaction(self):
        yield self

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> str:
        self.calls.append((query, args))
        return "SELECT 1"


def _service() -> TenantPolicyService:
    return TenantPolicyService(
        config=RAGConfig(default_tenant_id="default"),
        tenant_configs={"tenant-a": {}, "tenant-b": {}, "default": {}},
    )


def _subject(tenant_id: str) -> SubjectContext:
    return SubjectContext(subject_id=f"user-{tenant_id}", allowed_tenant_ids=(tenant_id,))


def _embedding(tenant_id: str, namespace: str) -> EmbeddingArtifact:
    return EmbeddingArtifact(
        embedding_id=f"embedding-{tenant_id}",
        owner_type=ArtifactKind.CHUNK,
        owner_id="guessed-shared-owner",
        tenant_id=tenant_id,
        model_id="fake-model",
        dimensions=2,
        normalized=True,
        provider="local_vrag",
        version="v1",
        created_at=datetime(2026, 4, 28, 12, 0, 0),
        chunk_id="guessed-shared-owner",
        vector=[1.0, 0.0],
        metadata={"store_namespace": namespace},
    )


def _chunk(tenant_id: str) -> ChunkArtifact:
    return ChunkArtifact(
        chunk_id="guessed-shared-owner",
        document_id=f"document-{tenant_id}",
        tenant_id=tenant_id,
        page_range=PageRange(page_start=1, page_end=1),
        heading_path=[],
        family=ChunkFamily.CHILD,
        text=f"secret text for {tenant_id}",
        span_offsets=SpanOffsets(page_start=1, page_end=1),
        token_count=4,
        content_hash=f"hash-{tenant_id}",
    )


@pytest.mark.asyncio
async def test_cross_tenant_retrieval_blocked() -> None:
    """Tenant A cannot retrieve or access Tenant B artifacts when ids are guessed."""

    service = _service()
    context_a = await service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=_subject("tenant-a"),
        collection="contracts",
    )
    context_b = await service.resolve_context(
        requested_tenant_id="tenant-b",
        subject=_subject("tenant-b"),
        collection="contracts",
    )

    store = InMemoryVectorStore()
    vector_store = cast(VectorStoreProtocol, cast(object, store))
    await service.upsert_embeddings(
        vector_store, [_embedding("tenant-a", context_a.store_namespace)], context=context_a
    )
    await service.upsert_embeddings(
        vector_store, [_embedding("tenant-b", context_b.store_namespace)], context=context_b
    )

    results = await service.search_vector(vector_store, [1.0, 0.0], context=context_a, top_k=10)

    result_metadata = [cast(Any, result).metadata for result in results]
    assert [metadata["tenant_id"] for metadata in result_metadata] == ["tenant-a"]

    repository = ProvenanceRepository()
    await repository.put_chunk_artifact(_chunk("tenant-a"))
    await repository.put_chunk_artifact(_chunk("tenant-b"))

    guessed_tenant_b_chunk = await repository.get_chunk_artifact("tenant-b", "guessed-shared-owner")
    assert guessed_tenant_b_chunk is not None

    with pytest.raises(TenantPolicyError) as exc_info:
        service.assert_tenant_match(
            context=context_a,
            artifact_tenant_id=guessed_tenant_b_chunk.tenant_id,
            resource_type=ArtifactKind.CHUNK,
            resource_id=guessed_tenant_b_chunk.chunk_id,
        )

    assert exc_info.value.reason == "cross_tenant_artifact_denied"


@pytest.mark.asyncio
async def test_cross_tenant_graph_access_blocked() -> None:
    service = _service()
    context_a = await service.resolve_context(
        requested_tenant_id="tenant-a",
        subject=_subject("tenant-a"),
        collection="contracts",
    )
    graph_store = InMemoryGraphStore()

    results = await service.search_graph(
        cast(Any, graph_store),
        "shared entity",
        context=context_a,
        top_k=10,
    )

    assert [cast(Any, result).metadata["tenant_id"] for result in results] == ["tenant-a"]

    with pytest.raises(TenantPolicyError) as exc_info:
        await service.search_graph(
            cast(Any, graph_store),
            "shared entity",
            context=context_a,
            top_k=10,
            filters={"tenant_id": "tenant-b"},
        )

    assert exc_info.value.reason == "cross_tenant_scope_denied"
    assert len(graph_store.calls) == 1


@pytest.mark.asyncio
async def test_tenant_context_sets_request_scope_and_app_tenant_id() -> None:
    connection = FakeConnection()
    context = TenantContext(tenant_id="tenant-a", user_id="alice")

    assert get_current_tenant_id() is None
    async with context.bind_connection(connection):
        assert get_current_tenant_id() == "tenant-a"

    assert get_current_tenant_id() is None
    assert connection.calls == [("SELECT set_config('app.tenant_id', $1, $2)", ("tenant-a", True))]


def test_security_audit_event_redacts_secret_provider_config_and_sensitive_metadata() -> None:
    with TenantContext(tenant_id="tenant-a", user_id="alice").use():
        event = security_audit_event(
            tenant_id="tenant-a",
            user_id="alice",
            action="provider_config.updated",
            metadata={
                "provider_config": {
                    "api_key": "sk-test-secret-token-123456789",
                    "authorization": "Bearer raw-bearer-token-123456789",
                    "safe_provider": "local_vrag",
                },
                "password": "correct-horse-battery-staple",
                "document_content": "Raw customer payroll document body",
                "source_path": "/home/alice/private/payroll/source.pdf",
            },
        )

    encoded = json.dumps(event.to_dict(), sort_keys=True)

    assert event.tenant_id == "tenant-a"
    assert event.user_id == "alice"
    assert event.action == "provider_config.updated"
    assert "sk-test-secret" not in encoded
    assert "raw-bearer-token" not in encoded
    assert "correct-horse" not in encoded
    assert "Raw customer payroll" not in encoded
    assert "/home/alice/private" not in encoded
    assert "local_vrag" in encoded
    assert "sha256:" in encoded


@pytest.mark.parametrize(
    "table_name",
    [
        "rag_documents",
        "rag_parent_chunks",
        "rag_child_chunks",
        "rag_entities",
        "rag_relations",
        "rag_entity_mentions",
        "rag_llm_provider_profiles",
        "rag_evidence_links",
        "rag_candidate_facts",
        "rag_claims",
        "rag_claim_chains",
        "rag_claim_links",
        "rag_query_traces",
        "rag_answer_citations",
        "rag_audit_events",
        "rag_user_tenant_memberships",
        "rag_session_state",
    ],
)
def test_beta_schema_tenant_tables_define_tenant_id(table_name: str) -> None:
    schema = _schema_text()
    table_definition = _table_definition(schema, table_name)
    assert "tenant_id TEXT NOT NULL" in table_definition


def test_rls_tables_are_schema_defined() -> None:
    schema = _schema_text()
    create_tables = {
        "rag_documents",
        "rag_parent_chunks",
        "rag_child_chunks",
        "rag_entities",
        "rag_relations",
        "rag_entity_mentions",
        "rag_llm_provider_profiles",
        "rag_evidence_links",
        "rag_candidate_facts",
        "rag_claims",
        "rag_claim_chains",
        "rag_claim_links",
        "rag_query_traces",
        "rag_answer_citations",
        "rag_audit_events",
        "rag_users",
        "rag_tenants",
        "rag_user_tenant_memberships",
        "rag_session_state",
    }
    for table_name in create_tables:
        assert f"CREATE TABLE IF NOT EXISTS {table_name}" in schema


def test_beta_schema_defines_global_identity_tables_without_tenant_id() -> None:
    schema = _schema_text()

    for table_name in ("rag_users", "rag_tenants"):
        table_definition = _table_definition(schema, table_name)
        assert "tenant_id TEXT NOT NULL" not in table_definition


def test_schema_uses_session_tenant_context_and_not_headers() -> None:
    schema = _schema_text()

    assert "ENABLE ROW LEVEL SECURITY" in schema
    assert "current_setting(''app.tenant_id'',true)" in schema
    assert "FORCE ROW LEVEL SECURITY" in schema
    assert "X-Tenant-ID" not in schema


def _table_definition(schema: str, table_name: str) -> str:
    start_token = f"CREATE TABLE IF NOT EXISTS {table_name} ("
    start = schema.find(start_token)
    assert start >= 0, table_name
    end = schema.find("\n);", start)
    assert end >= 0, table_name
    return schema[start : end + len("\n);")]
