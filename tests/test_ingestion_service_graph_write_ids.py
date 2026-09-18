from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.entity_extractor import EntityExtraction, GraphExtractionResult
from triple_hybrid_rag.ingestion import service as module
from triple_hybrid_rag.types import ChildChunk


class MinimalStrategy:
    workflow_stages = (module.ENTITY_EXTRACTION_STAGE,)

    async def parse(self, context: module.IngestionWorkflowContext) -> None:  # pragma: no cover
        raise AssertionError("not used")

    async def process_ocr(
        self, context: module.IngestionWorkflowContext
    ) -> None:  # pragma: no cover
        raise AssertionError("not used")

    async def chunk(self, context: module.IngestionWorkflowContext) -> None:  # pragma: no cover
        raise AssertionError("not used")

    async def embed(self, context: module.IngestionWorkflowContext) -> None:  # pragma: no cover
        raise AssertionError("not used")

    async def store(self, context: module.IngestionWorkflowContext) -> None:  # pragma: no cover
        raise AssertionError("not used")

    async def close(self) -> None:
        return None


class FakeExtractor:
    def __init__(self, *, config: RAGConfig) -> None:
        self.config = config

    async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
        assert chunks
        return GraphExtractionResult(
            entities=[
                EntityExtraction(
                    chunk_id=str(chunks[0].id),
                    name="Acme",
                    canonical_name="acme",
                    entity_type="ORGANIZATION",
                )
            ]
        )


class RecordingGraphEntityStore:
    operation_ids: list[str | None] = []

    def __init__(self, *, config: RAGConfig, pool: Any) -> None:
        self.config = config
        self.pool = pool

    async def store(
        self,
        *,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: Any,
        graph_write_request_id: str | None = None,
    ) -> dict[str, int]:
        assert result.entities
        assert chunks
        assert tenant_id == "tenant-a"
        RecordingGraphEntityStore.operation_ids.append(graph_write_request_id)
        return {"entities": 1, "relations": 0, "mentions": 1, "candidate_facts": 0}

    async def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def patch_entity_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    RecordingGraphEntityStore.operation_ids.clear()
    monkeypatch.setattr(module, "EntityRelationExtractor", FakeExtractor)
    monkeypatch.setattr(module, "GraphEntityStore", RecordingGraphEntityStore)


def _request() -> module.IngestionServiceRequest:
    return module.IngestionServiceRequest(
        file_path="memory://stable-id.md",
        tenant_id="tenant-a",
        source_uri="memory://stable-id.md",
        text_content="Acme",
    )


def _state(*, job_id: str, document_id: str) -> module.IngestionJobState:
    return module.IngestionJobState(
        job_id=job_id,
        tenant_id="tenant-a",
        source_uri="memory://stable-id.md",
        collection="general",
        document_id=document_id,
    )


def _chunk(document_id: str) -> ChildChunk:
    parsed_document_id = UUID(document_id)
    return ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=parsed_document_id,
        tenant_id="tenant-a",
        text="Acme",
        content_hash="hash-acme",
    )


async def _run_entity_stage(
    service: module.CanonicalIngestionService,
    state: module.IngestionJobState,
) -> None:
    async def rehydrate(**kwargs: Any) -> list[ChildChunk]:
        assert kwargs["tenant_id"] == state.tenant_id
        assert kwargs["document_id"] == state.document_id
        return [_chunk(state.document_id or str(uuid4()))]

    service._rehydrate_entity_extraction_chunks = rehydrate  # type: ignore[method-assign]
    context = module.IngestionWorkflowContext(
        request=_request(), state=state, receipt=state.receipt
    )
    await service._run_entity_extraction(context)


@pytest.mark.asyncio
async def test_entity_graph_write_id_is_stable_across_service_restart_for_same_run() -> None:
    job_store = module.InMemoryIngestionJobStore()
    document_id = str(uuid4())
    await job_store.save(_state(job_id="ingest-run-1", document_id=document_id))

    first_service = module.CanonicalIngestionService(
        tenant_id="tenant-a",
        config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
        strategy=MinimalStrategy(),  # type: ignore[arg-type]
        job_store=job_store,
        pool=object(),
    )
    second_service = module.CanonicalIngestionService(
        tenant_id="tenant-a",
        config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
        strategy=MinimalStrategy(),  # type: ignore[arg-type]
        job_store=job_store,
        pool=object(),
    )

    first_state = await job_store.get("ingest-run-1")
    second_state = await job_store.get("ingest-run-1")
    assert first_state is not None and second_state is not None
    await _run_entity_stage(first_service, first_state)
    await _run_entity_stage(second_service, second_state)

    assert RecordingGraphEntityStore.operation_ids == [
        f"ingestion:ingest-run-1:document:{document_id}:entity_extraction:entity-store:v1",
        f"ingestion:ingest-run-1:document:{document_id}:entity_extraction:entity-store:v1",
    ]


@pytest.mark.asyncio
async def test_entity_graph_write_id_is_distinct_for_new_intentional_run_same_document() -> None:
    job_store = module.InMemoryIngestionJobStore()
    document_id = str(uuid4())
    await job_store.save(_state(job_id="ingest-run-a", document_id=document_id))
    await job_store.save(_state(job_id="ingest-run-b", document_id=document_id))
    service = module.CanonicalIngestionService(
        tenant_id="tenant-a",
        config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
        strategy=MinimalStrategy(),  # type: ignore[arg-type]
        job_store=job_store,
        pool=object(),
    )

    first_state = await job_store.get("ingest-run-a")
    second_state = await job_store.get("ingest-run-b")
    assert first_state is not None and second_state is not None
    await _run_entity_stage(service, first_state)
    await _run_entity_stage(service, second_state)

    assert RecordingGraphEntityStore.operation_ids == [
        f"ingestion:ingest-run-a:document:{document_id}:entity_extraction:entity-store:v1",
        f"ingestion:ingest-run-b:document:{document_id}:entity_extraction:entity-store:v1",
    ]
    assert RecordingGraphEntityStore.operation_ids[0] != RecordingGraphEntityStore.operation_ids[1]
