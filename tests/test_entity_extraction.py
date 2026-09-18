# ruff: noqa: E402, I001

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest

pytest.importorskip("openai")
from openai import APIStatusError

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.entity_extractor import (
    ENTITY_EXTRACTION_SCHEMA,
    EXTRACTOR_VERSION,
    EntityExtraction,
    EntityRelationExtractor,
    GraphEntityStore,
    GraphExtractionResult,
    RelationExtraction,
    _parse_extraction_response,
    _source_map,
)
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

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.executed.append((sql, args))
        if "FROM rag_candidate_facts" in sql:
            fact_ids = args[1] if len(args) > 1 else []
            return [
                {"status": "review_required", "promoted_relation_id": None} for _fact_id in fact_ids
            ]
        return []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "INSERT 0 1"


class CandidateConflictConnection(FakeConnection):
    def __init__(self) -> None:
        super().__init__()
        self.candidate_insert_attempts = 0

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        if "INSERT INTO rag_candidate_facts" in sql:
            self.candidate_insert_attempts += 1
            return "INSERT 0 1" if self.candidate_insert_attempts == 1 else "INSERT 0 0"
        return "INSERT 0 1"


class PromotedCandidateConnection(CandidateConflictConnection):
    def __init__(self) -> None:
        super().__init__()
        self.promoted_relation_id = uuid4()

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.executed.append((sql, args))
        if "FROM rag_candidate_facts" in sql:
            fact_ids = args[1] if len(args) > 1 else []
            if self.candidate_insert_attempts == 1:
                return [
                    {"status": "review_required", "promoted_relation_id": None}
                    for _fact_id in fact_ids
                ]
            return [
                {
                    "status": "promoted",
                    "promoted_relation_id": self.promoted_relation_id,
                }
                for _fact_id in fact_ids
            ]
        return []


class RejectedCandidateConnection(CandidateConflictConnection):
    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.executed.append((sql, args))
        if "FROM rag_candidate_facts" in sql:
            fact_ids = args[1] if len(args) > 1 else []
            if self.candidate_insert_attempts == 1:
                return [
                    {"status": "review_required", "promoted_relation_id": None}
                    for _fact_id in fact_ids
                ]
            return [{"status": "rejected", "promoted_relation_id": None} for _fact_id in fact_ids]
        return []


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


class FakeStructuredProvider:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    async def generate_json_schema(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        tenant_id: str,
        context: Sequence[str],
        max_output_tokens: int,
    ) -> Any:
        self.calls.append(
            {
                "prompt": prompt,
                "schema": schema,
                "tenant_id": tenant_id,
                "context": context,
                "max_output_tokens": max_output_tokens,
            }
        )
        return self.payload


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

    assert result.relations[0].status == "review_required"
    assert result.relations[0].extractor_version == EXTRACTOR_VERSION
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

    assert result.status == "empty"
    # 3 calls: 1st fails (500), _create_chat_completion retries without json mode (2nd),
    # then _extract_batch sees empty result with response_format in kwargs and retries again (3rd)
    assert len(completions.calls) >= 2
    assert "response_format" in completions.calls[0]
    # The last call should NOT have response_format
    assert "response_format" not in completions.calls[-1]


@pytest.mark.asyncio
async def test_entity_extractor_uses_structured_provider_with_occurrence_source_ids() -> None:
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    provider = FakeStructuredProvider(
        {
            "entities": [
                {
                    "source_id": str(occurrence_id),
                    "name": "Orion Labs",
                    "canonical_name": "orion labs",
                    "entity_type": "ORGANIZATION",
                    "mention_text": "Orion Labs",
                    "confidence": 0.91,
                    "char_start": 0,
                    "char_end": 10,
                }
            ],
            "relations": [
                {
                    "source_id": str(occurrence_id),
                    "subject": "Orion Labs",
                    "object": "Recife",
                    "relation_type": "HEADQUARTERED_IN",
                    "confidence": 0.87,
                    "evidence": "Orion Labs is headquartered in Recife.",
                }
            ],
        }
    )
    extractor = EntityRelationExtractor(
        config=RAGConfig(rag_ner_model="chat_gguf_qwen3"),
        llm_provider=provider,
        model_revision="qwen3-rev-a",
    )

    result = await extractor._extract_batch([chunk])

    assert result.status == "completed"
    assert result.extractor_version == EXTRACTOR_VERSION
    assert result.model_revision == "qwen3-rev-a"
    assert result.entities[0].chunk_id == str(chunk.id)
    assert result.entities[0].occurrence_id == str(occurrence_id)
    assert result.entities[0].char_start == 0
    assert result.entities[0].char_end == 10
    assert result.relations[0].occurrence_id == str(occurrence_id)
    assert provider.calls[0]["schema"] == ENTITY_EXTRACTION_SCHEMA
    assert provider.calls[0]["tenant_id"] == "tenant-a"
    assert provider.calls[0]["context"][0].startswith("You are an information extraction engine")
    provenance_context = json.loads(provider.calls[0]["context"][1])
    assert str(occurrence_id) in provenance_context["source_ids"]
    assert provenance_context["model_revision"] == "qwen3-rev-a"
    prompt = json.loads(provider.calls[0]["prompt"])
    assert prompt["chunks"][0]["source_id"] == str(occurrence_id)


class _PartialFailureStructuredProvider(FakeStructuredProvider):
    """Fails the first ``fail_calls`` requests, then returns a valid payload."""

    def __init__(self, *, fail_calls: int) -> None:
        super().__init__({})
        self.fail_calls = fail_calls
        self.calls_made = 0

    async def generate_json_schema(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        tenant_id: str,
        context: Sequence[str],
        max_output_tokens: int,
    ) -> Any:
        self.calls_made += 1
        if self.calls_made <= self.fail_calls:
            raise ValueError("structured output was not valid JSON: broken")
        source_id = json.loads(prompt)["chunks"][0]["source_id"]
        return {
            "entities": [
                {
                    "source_id": source_id,
                    "name": "Orion Labs",
                    "canonical_name": "orion labs",
                    "entity_type": "ORGANIZATION",
                    "mention_text": "Orion Labs",
                    "confidence": 0.9,
                }
            ],
            "relations": [],
        }


def _single_chunk_batch_config() -> RAGConfig:
    return RAGConfig(rag_ner_max_chunks_per_request=1)


@pytest.mark.asyncio
async def test_entity_extractor_keeps_parsed_batches_when_one_batch_fails() -> None:
    """A malformed batch must not discard the chunks that did parse."""

    # One chunk per request and two chunks: the first batch exhausts its three
    # retries, the second batch succeeds.
    provider = _PartialFailureStructuredProvider(fail_calls=3)
    extractor = EntityRelationExtractor(config=_single_chunk_batch_config(), llm_provider=provider)
    chunks = [
        ChildChunk(id=uuid4(), document_id=uuid4(), tenant_id="tenant-a", text="Broken text."),
        ChildChunk(
            id=uuid4(),
            document_id=uuid4(),
            tenant_id="tenant-a",
            text="Orion Labs is headquartered in Recife.",
        ),
    ]

    result = await extractor.extract(chunks)

    assert result.status == "completed"
    assert len(result.entities) == 1
    assert any("extraction batch failed" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_entity_extractor_fails_when_every_batch_fails() -> None:
    provider = _PartialFailureStructuredProvider(fail_calls=99)
    extractor = EntityRelationExtractor(config=_single_chunk_batch_config(), llm_provider=provider)
    chunks = [
        ChildChunk(id=uuid4(), document_id=uuid4(), tenant_id="tenant-a", text="Broken text."),
    ]

    result = await extractor.extract(chunks)

    assert result.status == "failed"
    assert "not valid JSON" in (result.error or "")


@pytest.mark.asyncio
async def test_entity_extractor_rejects_mixed_tenant_structured_batches() -> None:
    provider = FakeStructuredProvider({"entities": [], "relations": []})
    extractor = EntityRelationExtractor(config=RAGConfig(), llm_provider=provider)
    chunks = [
        ChildChunk(
            id=uuid4(),
            parent_id=uuid4(),
            document_id=uuid4(),
            tenant_id="tenant-a",
            text="Orion Labs is headquartered in Recife.",
        ),
        ChildChunk(
            id=uuid4(),
            parent_id=uuid4(),
            document_id=uuid4(),
            tenant_id="tenant-b",
            text="Orion Labs is headquartered in Recife.",
        ),
    ]

    result = await extractor.extract(chunks)

    assert result.status == "failed"
    assert "exactly one tenant" in (result.error or "")
    assert provider.calls == []


def test_parse_extraction_response_resolves_repeated_text_by_occurrence_source_id() -> None:
    document_id = uuid4()
    first_occurrence = uuid4()
    second_occurrence = uuid4()
    first_chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=first_occurrence,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    second_chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=second_occurrence,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    payload = {
        "entities": [
            {
                "source_id": str(first_occurrence),
                "name": "Orion Labs",
                "canonical_name": "orion labs",
                "entity_type": "ORGANIZATION",
                "mention_text": "Orion Labs",
                "confidence": 0.9,
            },
            {
                "source_id": str(second_occurrence),
                "name": "Orion Labs",
                "canonical_name": "orion labs",
                "entity_type": "ORGANIZATION",
                "mention_text": "Orion Labs",
                "confidence": 0.91,
            },
        ],
        "relations": [],
    }

    result = _parse_extraction_response(
        json.dumps(payload),
        RAGConfig(),
        source_map={
            str(first_occurrence): first_chunk,
            str(second_occurrence): second_chunk,
        },
    )

    assert [entity.chunk_id for entity in result.entities] == [
        str(first_chunk.id),
        str(second_chunk.id),
    ]
    assert [entity.occurrence_id for entity in result.entities] == [
        str(first_occurrence),
        str(second_occurrence),
    ]


def test_parse_extraction_response_rejects_ambiguous_repeated_chunk_id_source_alias() -> None:
    document_id = uuid4()
    repeated_chunk_id = uuid4()
    first_occurrence = uuid4()
    second_occurrence = uuid4()
    first_chunk = ChildChunk(
        id=repeated_chunk_id,
        occurrence_id=first_occurrence,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="First mention of Orion Labs.",
    )
    second_chunk = ChildChunk(
        id=repeated_chunk_id,
        occurrence_id=second_occurrence,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Second mention of Orion Labs.",
    )
    payload = {
        "entities": [
            {
                "source_id": str(repeated_chunk_id),
                "name": "Orion Labs",
                "canonical_name": "orion labs",
                "entity_type": "ORGANIZATION",
                "mention_text": "Orion Labs",
                "confidence": 0.9,
            }
        ],
        "relations": [],
    }

    with pytest.raises(ValueError, match="unknown source_id"):
        _parse_extraction_response(
            json.dumps(payload),
            RAGConfig(),
            source_map=_source_map([first_chunk, second_chunk]),
        )

    resolved = _parse_extraction_response(
        json.dumps(
            {
                "entities": [
                    {
                        "source_id": str(second_occurrence),
                        "name": "Orion Labs",
                        "canonical_name": "orion labs",
                        "entity_type": "ORGANIZATION",
                        "mention_text": "Orion Labs",
                        "confidence": 0.9,
                    }
                ],
                "relations": [],
            }
        ),
        RAGConfig(),
        source_map=_source_map([first_chunk, second_chunk]),
    )
    assert resolved.entities[0].occurrence_id == str(second_occurrence)
    assert resolved.entities[0].chunk_id == str(repeated_chunk_id)


def _single_chunk_with_text(text: str) -> ChildChunk:
    return ChildChunk(
        id=uuid4(),
        occurrence_id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text=text,
    )


def _span_payload(
    chunk: ChildChunk, mention_text: str, start: int | None, end: int | None
) -> dict[str, Any]:
    entity: dict[str, Any] = {
        "source_id": str(chunk.occurrence_id),
        "name": mention_text,
        "canonical_name": mention_text.lower(),
        "entity_type": "ORGANIZATION",
        "mention_text": mention_text,
        "confidence": 0.9,
    }
    if start is not None:
        entity["char_start"] = start
    if end is not None:
        entity["char_end"] = end
    return {"entities": [entity], "relations": []}


def _parse_single_span(
    chunk: ChildChunk, mention_text: str, start: int | None, end: int | None
) -> EntityExtraction:
    result = _parse_extraction_response(
        json.dumps(_span_payload(chunk, mention_text, start, end)),
        RAGConfig(),
        source_map={str(chunk.occurrence_id): chunk},
    )
    return result.entities[0]


def test_parse_extraction_response_keeps_valid_source_grounded_span() -> None:
    chunk = _single_chunk_with_text("Orion Labs is headquartered in Recife.")

    entity = _parse_single_span(chunk, "Orion Labs", 0, 10)

    assert entity.char_start == 0
    assert entity.char_end == 10
    assert entity.metadata["span_normalization_reason"] == "model_span_exact"
    assert entity.metadata["occurrence_id"] == str(chunk.occurrence_id)


def test_parse_extraction_response_resolves_wrong_unambiguous_span() -> None:
    chunk = _single_chunk_with_text("Orion Labs is headquartered in Recife.")

    entity = _parse_single_span(chunk, "Recife", 20, 25)

    assert entity.char_start == chunk.text.index("Recife")
    assert entity.char_end == entity.char_start + len("Recife")
    assert entity.metadata["span_normalization_reason"] == "model_span_mismatch_resolved"
    assert entity.chunk_id == str(chunk.id)


def test_parse_extraction_response_nulls_ambiguous_repeated_mention_span() -> None:
    chunk = _single_chunk_with_text("Recife met Recife again.")

    entity = _parse_single_span(chunk, "Recife", 99, 105)

    assert entity.char_start is None
    assert entity.char_end is None
    assert entity.metadata["span_normalization_reason"] == "ambiguous_exact_mention"


def test_parse_extraction_response_nulls_span_when_mention_not_in_source() -> None:
    chunk = _single_chunk_with_text("Orion Labs is headquartered in Recife.")

    entity = _parse_single_span(chunk, "São Paulo", 0, 9)

    assert entity.char_start is None
    assert entity.char_end is None
    assert entity.metadata["span_normalization_reason"] == "mention_not_found_in_source"


def test_parse_extraction_response_rejects_unknown_source_id_when_source_map_is_present() -> None:
    payload = {
        "entities": [
            {
                "source_id": str(uuid4()),
                "name": "Orion Labs",
                "canonical_name": "orion labs",
                "entity_type": "ORGANIZATION",
                "mention_text": "Orion Labs",
                "confidence": 0.9,
            }
        ],
        "relations": [],
    }

    with pytest.raises(ValueError, match="unknown source_id"):
        _parse_extraction_response(json.dumps(payload), RAGConfig(), source_map={})


def test_parse_extraction_response_rejects_fields_outside_schema() -> None:
    payload = {
        "entities": [
            {
                "chunk_id": "chunk-1",
                "name": "Orion Labs",
                "canonical_name": "orion labs",
                "entity_type": "ORGANIZATION",
                "mention_text": "Orion Labs",
                "confidence": 0.9,
                "invented": "repair me",
            }
        ],
        "relations": [],
    }

    with pytest.raises(ValueError, match="unsupported fields"):
        _parse_extraction_response(json.dumps(payload), RAGConfig())


@pytest.mark.asyncio
async def test_entity_extractor_reports_provider_invalid_json_without_fallback() -> None:
    provider = FakeStructuredProvider("not json")
    extractor = EntityRelationExtractor(
        config=RAGConfig(rag_entity_extraction_allow_fallback=False),
        llm_provider=provider,
    )
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )

    result = await extractor.extract([chunk])

    assert result.status == "failed"
    assert result.is_empty
    assert "valid JSON" in (result.error or "")


@pytest.mark.asyncio
async def test_entity_extractor_reports_unavailable_provider_without_fallback() -> None:
    extractor = EntityRelationExtractor(config=RAGConfig())
    extractor.client = None
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )

    result = await extractor.extract([chunk])

    assert result.status == "failed"
    assert result.error == "entity extraction provider unavailable"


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
async def test_entity_extraction_creates_pending_suggestion_for_unknown_relation_label() -> None:
    repository = FakeOntologySuggestionRepository()
    extractor = EntityRelationExtractor(
        config=RAGConfig(),
        client=cast(Any, object()),
        ontology_suggestion_repository=repository,
    )
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=uuid4(),
        tenant_id="tenant-a",
        text="Titanium composes Hydraulic Pump.",
    )

    async def extract_batch(chunks: list[ChildChunk]) -> GraphExtractionResult:
        _ = chunks
        return _parse_extraction_response(
            json.dumps(
                {
                    "entities": [],
                    "relations": [
                        {
                            "chunk_id": str(chunk.id),
                            "subject": "Titanium",
                            "object": "Hydraulic Pump",
                            "relation_type": "MADE_OF",
                            "confidence": 0.74,
                            "evidence": "Titanium composes Hydraulic Pump.",
                        }
                    ],
                }
            ),
            RAGConfig(),
        )

    extractor._extract_batch = extract_batch  # type: ignore[method-assign]

    result = await extractor.extract([chunk])

    assert result.relations[0].relation_type == "MADE_OF"
    assert repository.created == [
        {
            "tenant_id": "tenant-a",
            "label": "MADE_OF",
            "label_kind": "relation",
            "confidence": 0.74,
            "source": "llm",
            "source_chunk_id": str(chunk.id),
            "ontology_version": "v1",
            "metadata": {
                "raw_label": "MADE_OF",
                "canonical_label": "MADE_OF",
                "normalization_reason": "unknown_relation_label_requires_review",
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
        extractor_version="legacy-test",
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
        ],
    )

    stats = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    executed_sql = "\n".join(sql for sql, _args in connection.executed)

    assert stats["relations"] == 1
    assert stats["relations_extracted"] == 1
    assert stats["published_relations"] == 0
    assert stats["candidate_facts"] == 1
    assert stats["candidate_facts_inserted"] == 1
    assert stats["candidate_facts_total"] == 1
    assert stats["candidate_facts_pending"] == 1
    evidence_insert = next(
        sql_args
        for sql_args in connection.executed
        if "INSERT INTO rag_evidence_links" in sql_args[0]
    )

    assert "INSERT INTO rag_candidate_facts" in executed_sql
    assert "INSERT INTO rag_evidence_links" in executed_sql
    assert "INSERT INTO rag_relations" not in executed_sql
    assert len(evidence_insert[1]) == 25
    assert evidence_insert[1][8] == evidence_insert[1][10]
    assert str(evidence_insert[1][9]).startswith("evidence:")


@pytest.mark.asyncio
async def test_graph_entity_store_reports_existing_candidate_totals_on_conflict() -> None:
    connection = CandidateConflictConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    extraction = GraphExtractionResult(
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                subject="orion labs",
                object="recife",
                relation_type="HEADQUARTERED_IN",
                confidence=0.87,
                evidence="Orion Labs is headquartered in Recife.",
            )
        ],
        extractor_version=EXTRACTOR_VERSION,
    )

    first = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    second = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)

    assert first["candidate_facts"] == 1
    assert first["candidate_facts_total"] == 1
    assert second["candidate_facts"] == 0
    assert second["candidate_facts_total"] == 1
    assert second["candidate_facts_pending"] == 1
    assert second["published_relations"] == 0


@pytest.mark.asyncio
async def test_graph_entity_store_does_not_count_promoted_candidate_as_pending() -> None:
    connection = PromotedCandidateConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    extraction = GraphExtractionResult(
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                subject="orion labs",
                object="recife",
                relation_type="HEADQUARTERED_IN",
                confidence=0.87,
                evidence="Orion Labs is headquartered in Recife.",
            )
        ],
        extractor_version=EXTRACTOR_VERSION,
    )

    first = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    second = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)

    assert first["candidate_facts_pending"] == 1
    assert second["candidate_facts"] == 0
    assert second["candidate_facts_total"] == 1
    assert second["candidate_facts_pending"] == 0
    assert second["candidate_facts_promoted"] == 1
    assert second["candidate_facts_reviewed"] == 1
    assert second["published_relations"] == 1


@pytest.mark.asyncio
async def test_graph_entity_store_reports_rejected_candidate_as_reviewed_without_publish() -> None:
    connection = RejectedCandidateConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    extraction = GraphExtractionResult(
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                subject="orion labs",
                object="recife",
                relation_type="HEADQUARTERED_IN",
                confidence=0.87,
                evidence="Orion Labs is headquartered in Recife.",
            )
        ],
        extractor_version=EXTRACTOR_VERSION,
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    second = await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)

    assert second["candidate_facts"] == 0
    assert second["candidate_facts_total"] == 1
    assert second["candidate_facts_pending"] == 0
    assert second["candidate_facts_rejected"] == 1
    assert second["candidate_facts_reviewed"] == 1
    assert second["published_relations"] == 0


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
        extractor_version="legacy-test",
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
        ],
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
        extractor_version="legacy-test",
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
        ],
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
        extractor_version="legacy-test",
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
        ],
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    candidate_insert = next(
        sql_args for sql_args in connection.executed if "rag_candidate_facts" in sql_args[0]
    )
    metadata = json.loads(candidate_insert[1][-1])

    assert candidate_insert[1][5] == "SUPPLIES"
    assert candidate_insert[1][7] == pytest.approx(0.77)
    assert metadata["canonical_predicate"] == "SUPPLIES"
    assert metadata["raw_label"] == " supplies "
    assert metadata["direction"] == "outbound"


@pytest.mark.asyncio
async def test_graph_entity_store_uses_occurrence_aware_deterministic_mention_ids() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                name="Orion Labs",
                canonical_name="orion labs",
                entity_type="ORGANIZATION",
                mention_text="Orion Labs",
                confidence=0.92,
                char_start=0,
                char_end=10,
                metadata={
                    "extractor_version": EXTRACTOR_VERSION,
                    "model_revision": "qwen3-rev-a",
                },
            )
        ]
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    mention_inserts = [
        args for sql, args in connection.executed if "INSERT INTO rag_entity_mentions" in sql
    ]

    assert len(mention_inserts) == 2
    assert mention_inserts[0][0] == mention_inserts[1][0]
    assert mention_inserts[0][8:10] == (0, 10)
    assert mention_inserts[0][10] == occurrence_id
    assert mention_inserts[0][11] == "entity-relation-extractor"
    assert mention_inserts[0][12] == EXTRACTOR_VERSION
    assert json.loads(mention_inserts[0][15])["model_revision"] == "qwen3-rev-a"


@pytest.mark.asyncio
async def test_graph_entity_store_resolves_repeated_chunk_ids_by_occurrence_id() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    repeated_chunk_id = uuid4()
    target_occurrence_id = uuid4()
    other_occurrence_id = uuid4()
    target_chunk = ChildChunk(
        id=repeated_chunk_id,
        occurrence_id=target_occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs acquired MapCo.",
        start_char_offset=40,
        end_char_offset=68,
        page=4,
    )
    other_chunk = ChildChunk(
        id=repeated_chunk_id,
        occurrence_id=other_occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs opened a Recife office.",
        start_char_offset=0,
        end_char_offset=35,
        page=1,
    )
    extraction = GraphExtractionResult(
        extractor_version=EXTRACTOR_VERSION,
        entities=[
            EntityExtraction(
                chunk_id=str(repeated_chunk_id),
                occurrence_id=str(target_occurrence_id),
                name="Orion Labs",
                canonical_name="orion labs",
                entity_type="ORGANIZATION",
                mention_text="Orion Labs",
                confidence=0.92,
                char_start=40,
                char_end=50,
            )
        ],
        relations=[
            RelationExtraction(
                chunk_id=str(repeated_chunk_id),
                occurrence_id=str(target_occurrence_id),
                subject="orion labs",
                object="mapco",
                relation_type="ACQUIRED",
                confidence=0.81,
                evidence="Orion Labs acquired MapCo.",
            )
        ],
    )

    stats = await store.store(
        extraction,
        [target_chunk, other_chunk],
        tenant_id="tenant-a",
        document_id=document_id,
    )
    mention_insert = next(
        args for sql, args in connection.executed if "INSERT INTO rag_entity_mentions" in sql
    )
    candidate_insert = next(
        args for sql, args in connection.executed if "INSERT INTO rag_candidate_facts" in sql
    )
    evidence_insert = next(
        args for sql, args in connection.executed if "INSERT INTO rag_evidence_links" in sql
    )
    candidate_metadata = json.loads(candidate_insert[-1])

    assert stats["candidate_facts_total"] == 1
    assert mention_insert[6] == "Orion Labs"
    assert mention_insert[10] == target_occurrence_id
    assert candidate_insert[14] == target_occurrence_id
    assert evidence_insert[3] == 4
    assert evidence_insert[11] == target_occurrence_id
    assert candidate_metadata["occurrence_id"] == str(target_occurrence_id)


@pytest.mark.asyncio
async def test_graph_entity_store_rejects_canonical_write_without_occurrence_before_sql() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(chunk.id),
                name="Orion Labs",
                canonical_name="orion labs",
                entity_type="ORGANIZATION",
                mention_text="Orion Labs",
                confidence=0.92,
            )
        ]
    )

    with pytest.raises(ValueError, match="requires occurrence provenance"):
        await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)

    assert connection.executed == []


@pytest.mark.asyncio
async def test_graph_entity_store_rejects_ambiguous_legacy_chunk_fallback_before_sql() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    repeated_chunk_id = uuid4()
    chunks = [
        ChildChunk(
            id=repeated_chunk_id,
            occurrence_id=uuid4(),
            parent_id=uuid4(),
            document_id=document_id,
            tenant_id="tenant-a",
            text="First occurrence.",
        ),
        ChildChunk(
            id=repeated_chunk_id,
            occurrence_id=uuid4(),
            parent_id=uuid4(),
            document_id=document_id,
            tenant_id="tenant-a",
            text="Second occurrence.",
        ),
    ]
    extraction = GraphExtractionResult(
        entities=[
            EntityExtraction(
                chunk_id=str(repeated_chunk_id),
                name="Orion Labs",
                canonical_name="orion labs",
                entity_type="ORGANIZATION",
                mention_text="Orion Labs",
                confidence=0.92,
            )
        ]
    )

    with pytest.raises(ValueError, match="ambiguous source chunk provenance"):
        await store.store(extraction, chunks, tenant_id="tenant-a", document_id=document_id)

    assert connection.executed == []


@pytest.mark.asyncio
async def test_graph_entity_store_links_candidate_facts_to_deterministic_evidence_ids() -> None:
    connection = FakeConnection()
    store = GraphEntityStore(config=RAGConfig(), pool=cast(Any, FakePool(connection)))
    document_id = uuid4()
    occurrence_id = uuid4()
    chunk = ChildChunk(
        id=uuid4(),
        occurrence_id=occurrence_id,
        parent_id=uuid4(),
        document_id=document_id,
        tenant_id="tenant-a",
        text="Orion Labs is headquartered in Recife.",
    )
    extraction = GraphExtractionResult(
        relations=[
            RelationExtraction(
                chunk_id=str(chunk.id),
                occurrence_id=str(occurrence_id),
                subject="orion labs",
                object="recife",
                relation_type="HEADQUARTERED_IN",
                confidence=0.87,
                evidence="Orion Labs is headquartered in Recife.",
                model_id="chat_gguf_qwen3",
            )
        ],
        extractor_version=EXTRACTOR_VERSION,
        model_id="chat_gguf_qwen3",
        model_revision="qwen3-rev-a",
    )

    await store.store(extraction, [chunk], tenant_id="tenant-a", document_id=document_id)
    candidate_sql, candidate_insert = next(
        (sql, args) for sql, args in connection.executed if "INSERT INTO rag_candidate_facts" in sql
    )
    evidence_insert = next(
        args for sql, args in connection.executed if "INSERT INTO rag_evidence_links" in sql
    )
    metadata = json.loads(candidate_insert[-1])

    assert "'review_required'" in candidate_sql
    assert candidate_insert[-2] == metadata["evidence_ids"]
    assert metadata["evidence_ids"][0] == evidence_insert[9]
    assert metadata["metadata_links"]["evidence"][0]["occurrence_id"] == str(occurrence_id)
    assert metadata["model_revision"] == "qwen3-rev-a"
    assert evidence_insert[15:19] == (
        chunk.page,
        chunk.page,
        chunk.start_char_offset,
        chunk.end_char_offset,
    )
    assert evidence_insert[20:23] == ("chat_gguf_qwen3", "openai", "qwen3-rev-a")
