# ruff: noqa: E402, I001

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest
pytest.importorskip("openai")
from openai import APIStatusError

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.entity_extractor import (
    EntityExtraction,
    EntityRelationExtractor,
    GraphEntityStore,
    GraphExtractionResult,
    RelationExtraction,
    _parse_extraction_response,
)
from triple_hybrid_rag.graph.fact_promotion import CandidateFactStatus
from triple_hybrid_rag.types import ChildChunk


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeConnection:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.entity_id = uuid4()

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any]:
        self.executed.append((sql, args))
        return {"id": self.entity_id}

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "INSERT 0 1"


class FakePool:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


class FakeOntologySuggestionRepository:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    async def create_suggestion(self, **kwargs: Any) -> None:
        self.created.append(kwargs)


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeMessage(content)


class FakeChatCompletionResponse:
    def __init__(self, content: str) -> None:
        self.choices = [FakeChoice(content)]


class FakeChatCompletions:
    def __init__(self, first_error: APIStatusError | None = None) -> None:
        self.first_error = first_error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> FakeChatCompletionResponse:
        self.calls.append(kwargs)
        if self.first_error is not None:
            error = self.first_error
            self.first_error = None
            raise error
        return FakeChatCompletionResponse('{"entities": [], "relations": []}')


class FakeChat:
    def __init__(self, completions: FakeChatCompletions) -> None:
        self.completions = completions


class FakeOpenAIClient:
    def __init__(self, completions: FakeChatCompletions) -> None:
        self.chat = FakeChat(completions)


def _api_status_error(status_code: int, message: str) -> APIStatusError:
    request = httpx.Request("POST", "http://127.0.0.1:8087/v1/chat/completions")
    response = httpx.Response(
        status_code,
        request=request,
        json={"error": {"message": message}},
    )
    return APIStatusError(message, response=response, body={"error": {"message": message}})


def test_parse_extraction_response_marks_relations_as_pending_candidates() -> None:
    payload = {
        "entities": [
            {
                "chunk_id": "chunk-1",
                "name": "Acme Corp",
                "canonical_name": "acme corp",
                "entity_type": "ORGANIZATION",
                "mention_text": "Acme Corp",
                "confidence": 0.9,
            }
        ],
        "relations": [
            {
                "chunk_id": "chunk-1",
                "subject": "Acme Corp",
                "object": "Project Atlas",
                "relation_type": "RELATED_TO",
                "confidence": 0.88,
                "evidence": "Acme Corp supports Project Atlas.",
            }
        ],
    }

    result = _parse_extraction_response(str(payload).replace("'", '"'), RAGConfig())

    assert result.relations[0].status == CandidateFactStatus.PENDING.value
    assert result.relations[0].extractor_version == "candidate-fact-v1"
    assert result.relations[0].provider == "openai"
    assert result.relations[0].model_id == RAGConfig().rag_ner_model
    assert result.relations[0].confidence == pytest.approx(0.88)


def test_entity_extractor_rewrites_local_https_8087_to_http() -> None:
    config = RAGConfig(openai_base_url="https://localhost:8087/v1")

    extractor = EntityRelationExtractor(config=config)

    assert extractor._client_base_url == "http://localhost:8087/v1"


def test_entity_extractor_keeps_external_https_base_url() -> None:
    config = RAGConfig(openai_base_url="https://api.openai.com/v1")

    extractor = EntityRelationExtractor(config=config)

    assert extractor._client_base_url == "https://api.openai.com/v1"


@pytest.mark.asyncio
async def test_entity_extractor_retries_without_json_mode_for_llama_cpp_error() -> None:
    completions = FakeChatCompletions(
        first_error=_api_status_error(500, "llama.cpp does not support response_format")
    )
    client = FakeOpenAIClient(completions)
    extractor = EntityRelationExtractor(
        config=RAGConfig(rag_ner_model="Qwen3.5-4B-Q4_K_M.gguf"),
        client=cast(Any, client),
    )
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Tesla operates in Nevada.",
    )

    result = await extractor._extract_batch([chunk])

    assert result.status == "completed"
    # 3 calls: 1st fails (500), _create_chat_completion retries without json mode (2nd),
    # then _extract_batch sees empty result with response_format in kwargs and retries again (3rd)
    assert len(completions.calls) >= 2
    assert "response_format" in completions.calls[0]
    # The last call should NOT have response_format
    assert "response_format" not in completions.calls[-1]


@pytest.mark.asyncio
async def test_entity_extraction_creates_pending_suggestion_for_unknown_safe_label() -> None:
    config = RAGConfig(rag_ontology_unknown_label_policy="suggestion")
    repository = FakeOntologySuggestionRepository()
    extractor = EntityRelationExtractor(
        config=config,
        client=cast(Any, object()),
        ontology_suggestion_repository=repository,
    )
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Hydraulic Pump consumes Titanium.",
    )

    async def extract_batch(chunks: list[ChildChunk]) -> GraphExtractionResult:
        _ = chunks
        return _parse_extraction_response(
            json.dumps(
                {
                    "entities": [
                        {
                            "chunk_id": str(chunk.id),
                            "name": "Hydraulic Pump",
                            "entity_type": "component",
                            "confidence": 0.96,
                        }
                    ],
                    "relations": [],
                }
            ),
            config,
        )

    extractor._extract_batch = extract_batch  # type: ignore[method-assign]

    result = await extractor.extract([chunk])

    assert result.entities[0].entity_type == "CONCEPT"
    assert repository.created == [
        {
            "tenant_id": "tenant-a",
            "label": "COMPONENT",
            "label_kind": "entity",
            "confidence": 0.96,
            "source": "llm",
            "source_chunk_id": str(chunk.id),
            "ontology_version": "v1",
            "metadata": {
                "raw_label": "component",
                "canonical_label": "CONCEPT",
                "normalization_reason": "casefolded_uppercase_identifier",
            },
        }
    ]


@pytest.mark.asyncio
async def test_entity_extraction_fail_closed_inserts_no_heuristic_entities() -> None:
    config = RAGConfig(rag_entity_extraction_allow_fallback=False)
    extractor = EntityRelationExtractor(config=config, client=cast(Any, object()))

    async def fail_batch(chunks: list[ChildChunk]) -> GraphExtractionResult:
        _ = chunks
        raise RuntimeError("forced provider failure")

    extractor._extract_batch = fail_batch  # type: ignore[method-assign]
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Acme Corp supports Project Atlas.",
    )

    result = await extractor.extract([chunk])

    assert result.is_empty
    assert result.status == "failed"
    assert result.fallback_used is False
    assert "forced provider failure" in (result.error or "")


@pytest.mark.asyncio
async def test_entity_extraction_fallback_entities_store_explicit_metadata() -> None:
    config = RAGConfig(rag_entity_extraction_allow_fallback=True)
    extractor = EntityRelationExtractor(config=config, client=cast(Any, object()))

    async def fail_batch(chunks: list[ChildChunk]) -> GraphExtractionResult:
        _ = chunks
        raise RuntimeError("forced provider failure")

    extractor._extract_batch = fail_batch  # type: ignore[method-assign]
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme Corp supports Project Atlas.",
    )

    extraction = await extractor.extract([chunk])
    connection = FakeConnection()
    store = GraphEntityStore(config=config, pool=cast(Any, FakePool(connection)))
    stats = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)

    entity_insert = next(
        sql_args for sql_args in connection.executed if "rag_entities" in sql_args[0]
    )
    metadata = json.loads(entity_insert[1][-1])
    assert stats["entities"] >= 1
    assert extraction.status == "fallback"
    assert extraction.fallback_used is True
    assert metadata["fallback"] is True
    assert metadata["provider"] == "local-heuristic"
    assert metadata["extractor_id"] == "deterministic-heuristic-entity-extractor"
    assert metadata["confidence"] == pytest.approx(0.45)
    assert "forced provider failure" in metadata["warning"]


@pytest.mark.asyncio
async def test_graph_entity_store_writes_candidate_facts_not_canonical_relations() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme Corp supports Project Atlas.",
        start_char_offset=10,
        page=1,
    )
    extraction = GraphExtractionResult(
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                subject="acme corp",
                object="project atlas",
                relation_type="RELATED_TO",
                confidence=0.83,
                evidence="Acme Corp supports Project Atlas.",
                model_id="gpt-5-nano",
            )
        ]
    )

    stats = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    executed_sql = "\n".join(sql for sql, _args in connection.executed)

    assert stats["relations"] == 1
    assert stats["candidate_facts"] == 1
    assert "INSERT INTO rag_candidate_facts" in executed_sql
    assert "INSERT INTO rag_evidence_links" in executed_sql
    assert "INSERT INTO rag_relations" not in executed_sql


@pytest.mark.asyncio
async def test_graph_entity_store_records_entity_extractor_metadata() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme Corp supports Project Atlas.",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                name="Acme Corp",
                canonical_name="acme corp",
                entity_type="ORGANIZATION",
                mention_text="Acme Corp",
                confidence=0.92,
                model_id="gpt-5-nano",
            )
        ]
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    entity_insert = next(
        sql_args for sql_args in connection.executed if "rag_entities" in sql_args[0]
    )
    metadata = json.loads(entity_insert[1][-1])

    assert metadata["fallback"] is False
    assert metadata["provider"] == "openai"
    assert metadata["extractor_id"] == "entity-relation-extractor"
    assert metadata["model_id"] == "gpt-5-nano"
    assert metadata["confidence"] == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_graph_entity_store_preserves_ontology_metadata_for_dynamic_label() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Titanium is a material.",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                name="Titanium",
                canonical_name="titanium",
                entity_type="MATERIAL",
                mention_text="Titanium",
                confidence=0.93,
                model_id="gpt-5-nano",
                metadata={
                    "raw_label": "material",
                    "canonical_label": "MATERIAL",
                    "ontology_version": "v1",
                    "normalization_reason": "casefolded_uppercase_identifier",
                    "ontology_label_status": "approved",
                },
            )
        ]
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    entity_insert = next(
        sql_args for sql_args in connection.executed if "rag_entities" in sql_args[0]
    )
    metadata = json.loads(entity_insert[1][-1])

    assert entity_insert[1][3] == "MATERIAL"
    assert metadata["raw_label"] == "material"
    assert metadata["canonical_label"] == "MATERIAL"
    assert metadata["ontology_version"] == "v1"
    assert metadata["normalization_reason"] == "casefolded_uppercase_identifier"


@pytest.mark.asyncio
async def test_graph_entity_store_preserves_relation_metadata_and_confidence() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Acme Corp supplies Titanium to Project Atlas.",
    )
    extraction = GraphExtractionResult(
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                subject="acme corp",
                object="titanium",
                relation_type="SUPPLIES",
                confidence=0.77,
                evidence="Acme Corp supplies Titanium to Project Atlas.",
                metadata={"raw_label": " supplies ", "direction": "outbound"},
            )
        ]
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    candidate_insert = next(
        sql_args for sql_args in connection.executed if "rag_candidate_facts" in sql_args[0]
    )
    metadata = json.loads(candidate_insert[1][-1])

    assert candidate_insert[1][6] == "SUPPLIES"
    assert candidate_insert[1][8] == pytest.approx(0.77)
    assert metadata["canonical_predicate"] == "SUPPLIES"
    assert metadata["raw_label"] == " supplies "
    assert metadata["direction"] == "outbound"
