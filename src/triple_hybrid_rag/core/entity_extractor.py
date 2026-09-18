"""
Entity + Relation Extraction (NER/RE) using OpenAI GPT-5.

This module provides a toggleable extraction pipeline that turns chunks into
entities, relations, and mentions, and optionally persists them to PostgreSQL.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import asyncpg
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.graph.fact_promotion import (
    canonicalize_fact_term,
    canonicalize_predicate,
    stable_candidate_fact_id,
)
from triple_hybrid_rag.types import ChildChunk, EntityType, RelationType

logger = logging.getLogger(__name__)

EXTRACTOR_VERSION = "entity-relation-occurrence-v2"
EXTRACTOR_ID = "entity-relation-extractor"

ENTITY_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entities", "relations"],
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "source_id",
                    "name",
                    "canonical_name",
                    "entity_type",
                    "mention_text",
                    "confidence",
                ],
                "properties": {
                    "source_id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "canonical_name": {"type": "string"},
                    "entity_type": {"type": "string", "minLength": 1},
                    "description": {"type": ["string", "null"]},
                    "mention_text": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "char_start": {"type": ["integer", "null"], "minimum": 0},
                    "char_end": {"type": ["integer", "null"], "minimum": 0},
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "source_id",
                    "subject",
                    "object",
                    "relation_type",
                    "confidence",
                    "evidence",
                ],
                "properties": {
                    "source_id": {"type": "string", "minLength": 1},
                    "subject": {"type": "string", "minLength": 1},
                    "object": {"type": "string", "minLength": 1},
                    "relation_type": {"type": "string", "minLength": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "evidence": {"type": ["string", "null"]},
                },
            },
        },
    },
}


class EntityExtractionLLMProvider(Protocol):
    """Structured LLM provider seam used by profile-bound extraction."""

    async def generate_json_schema(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        tenant_id: str,
        context: Sequence[str],
        max_output_tokens: int,
    ) -> Any: ...


# Models that don't support temperature parameter (only default temperature=1.0)
# gpt-5-nano and similar reasoning models have this limitation
MODELS_WITHOUT_TEMPERATURE_SUPPORT = frozenset(
    {
        "gpt-5-nano",
        "o1",
        "o1-preview",
        "o1-mini",
        "o3",
        "o3-mini",
    }
)


def _model_supports_temperature(model: str) -> bool:
    """Check if the model supports the temperature parameter."""
    # Check exact match first
    if model.lower() in MODELS_WITHOUT_TEMPERATURE_SUPPORT:
        return False
    # Check if model name contains any of the unsupported model prefixes
    model_lower = model.lower()
    for unsupported in MODELS_WITHOUT_TEMPERATURE_SUPPORT:
        if unsupported in model_lower:
            return False
    return True


# Models that support reasoning_effort parameter (to control thinking depth)
MODELS_WITH_REASONING_EFFORT = frozenset(
    {
        "gpt-5-nano",
        "o1",
        "o1-preview",
        "o1-mini",
        "o3",
        "o3-mini",
    }
)


def _model_supports_reasoning_effort(model: str) -> bool:
    """Check if the model supports reasoning_effort parameter."""
    model_lower = model.lower()
    for model_name in MODELS_WITH_REASONING_EFFORT:
        if model_name in model_lower:
            return True
    return False


@dataclass
class EntityExtraction:
    chunk_id: str
    name: str
    canonical_name: str
    entity_type: str
    description: str | None = None
    mention_text: str = ""
    confidence: float = 0.0
    model_id: str = ""
    occurrence_id: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelationExtraction:
    chunk_id: str
    subject: str
    object: str
    relation_type: str
    confidence: float = 0.0
    evidence: str | None = None
    model_id: str = ""
    status: str = "review_required"
    extractor_version: str = EXTRACTOR_VERSION
    provider: str = "openai"
    occurrence_id: str | None = None
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphExtractionResult:
    entities: list[EntityExtraction] = field(default_factory=list)
    relations: list[RelationExtraction] = field(default_factory=list)
    status: str = "succeeded"
    fallback_used: bool = False
    provider: str = "openai"
    extractor_id: str = EXTRACTOR_ID
    extractor_version: str = EXTRACTOR_VERSION
    model_id: str = ""
    model_revision: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.entities and not self.relations


class EntityRelationExtractor:
    """
    Extract entities and relations from chunks using OpenAI GPT-5.

    The output can be stored using GraphEntityStore.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        client: AsyncOpenAI | None = None,
        llm_provider: EntityExtractionLLMProvider | None = None,
        ontology_suggestion_repository: Any | None = None,
        model_revision: str | None = None,
    ) -> None:
        self.config = config or get_settings()
        self._ontology_suggestion_repository = ontology_suggestion_repository
        self._model_revision_override = model_revision
        self.llm_provider = llm_provider
        self.client: Any
        if client is not None:
            self.client = client
        elif llm_provider is not None:
            self.client = None
        else:
            try:
                self.client = AsyncOpenAI(
                    api_key=self.config.openai_api_key,
                    base_url=self.config.openai_base_url,
                )
            except TypeError:
                self.client = None

    @property
    def _client_base_url(self) -> str:
        base = str(self.config.openai_base_url).rstrip("/")
        if base.startswith("https://localhost:") or base.startswith("https://127.0.0.1:"):
            base = base.replace("https://", "http://", 1)
        return base

    async def extract(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
        if not self.config.rag_entity_extraction_enabled:
            logger.info("Entity extraction disabled; skipping NER/RE")
            return GraphExtractionResult(status="skipped")
        if self.client is None and self.llm_provider is None:
            return GraphExtractionResult(
                status="failed",
                error="entity extraction provider unavailable",
                provider="unavailable",
            )

        if not chunks:
            return GraphExtractionResult(status="skipped", error="no chunks provided")

        usable_chunks = [c for c in chunks if c.text and c.modality.value == "text"]
        if not usable_chunks:
            return GraphExtractionResult(status="skipped", error="no text chunks")
        chunk_tenants = {str(chunk.id): chunk.tenant_id for chunk in usable_chunks} | {
            str(chunk.occurrence_id): chunk.tenant_id
            for chunk in usable_chunks
            if chunk.occurrence_id is not None
        }

        max_chunks = self.config.rag_ner_max_chunks_per_request
        results = GraphExtractionResult(
            model_id=str(self.config.rag_ner_model),
            model_revision=_model_revision(self.config, self._model_revision_override),
        )

        try:
            batches = list(_batched(usable_chunks, max_chunks))
            failed_batches = 0
            first_batch_error: BaseException | None = None
            for batch in batches:
                try:
                    batch_result = await self._extract_batch(batch)
                except Exception as exc:
                    # One malformed batch must not discard the whole document:
                    # record the failure, keep the batches that did parse, and
                    # fail closed only when every batch failed.
                    failed_batches += 1
                    if first_batch_error is None:
                        first_batch_error = exc
                    warning = f"extraction batch failed: {exc}"
                    logger.warning("Entity extraction batch failed: %s", exc)
                    results.warnings.append(warning)
                    continue
                results.entities.extend(batch_result.entities)
                results.relations.extend(batch_result.relations)
            if failed_batches == len(batches):
                assert first_batch_error is not None
                raise first_batch_error
            results.status = "empty" if results.is_empty else "completed"
            await self._record_ontology_suggestions(
                results.entities, results.relations, chunk_tenants
            )
        except Exception as exc:
            if getattr(self.config, "rag_entity_extraction_allow_fallback", False):
                logger.warning("Entity extraction failed, using heuristic fallback: %s", exc)
                results.status = "fallback"
                results.fallback_used = True
                results.provider = "local-heuristic"
                results.extractor_id = "deterministic-heuristic-entity-extractor"
                results.warnings.append(f"forced provider failure: {exc}")
                results.error = str(exc)
                fallback = _heuristic_fallback_extract(usable_chunks)
                results.entities.extend(fallback.entities)
                results.relations.extend(fallback.relations)
            else:
                logger.error("Entity extraction failed (no fallback): %s", exc)
                results.status = "failed"
                results.error = str(exc)
                results.warnings.append(f"forced provider failure: {exc}")

        return results

    async def _record_ontology_suggestions(
        self,
        entities: list[EntityExtraction],
        relations: list[RelationExtraction],
        chunk_tenants: dict[str, str],
    ) -> None:
        if self._ontology_suggestion_repository is None:
            return
        for entity in entities:
            metadata = entity.metadata or {}
            if metadata.get("ontology_label_status") != "suggestion_pending":
                continue
            tenant_id = str(metadata.get("tenant_id") or chunk_tenants.get(entity.chunk_id) or "")
            if not tenant_id:
                logger.warning(
                    "Skipping ontology suggestion without source tenant for chunk_id=%s",
                    entity.chunk_id,
                )
                continue
            await self._ontology_suggestion_repository.create_suggestion(
                tenant_id=tenant_id,
                label=str(metadata.get("suggested_label") or entity.entity_type),
                label_kind="entity",
                confidence=entity.confidence,
                source="llm",
                source_chunk_id=entity.chunk_id,
                ontology_version="v1",
                metadata={
                    "raw_label": metadata.get("raw_label"),
                    "canonical_label": metadata.get("canonical_label"),
                    "normalization_reason": metadata.get("normalization_reason"),
                },
            )
        for relation in relations:
            metadata = relation.metadata or {}
            if metadata.get("ontology_label_status") != "suggestion_pending":
                continue
            tenant_id = str(
                metadata.get("tenant_id")
                or chunk_tenants.get(relation.occurrence_id or "")
                or chunk_tenants.get(relation.chunk_id)
                or ""
            )
            if not tenant_id:
                logger.warning(
                    "Skipping ontology relation suggestion without source tenant for chunk_id=%s",
                    relation.chunk_id,
                )
                continue
            await self._ontology_suggestion_repository.create_suggestion(
                tenant_id=tenant_id,
                label=str(metadata.get("suggested_label") or relation.relation_type),
                label_kind="relation",
                confidence=relation.confidence,
                source="llm",
                source_chunk_id=relation.chunk_id,
                ontology_version="v1",
                metadata={
                    "raw_label": metadata.get("raw_label"),
                    "canonical_label": metadata.get("canonical_label"),
                    "normalization_reason": metadata.get("normalization_reason"),
                },
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def _extract_batch(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
        source_map = _source_map(chunks)
        prompt = _build_prompt(chunks, self.config)
        if self.llm_provider is not None:
            raw = await self.llm_provider.generate_json_schema(
                prompt,
                ENTITY_EXTRACTION_SCHEMA,
                tenant_id=_single_batch_tenant_id(chunks),
                context=(
                    _SYSTEM_PROMPT,
                    json.dumps(
                        {
                            "extractor_id": EXTRACTOR_ID,
                            "extractor_version": EXTRACTOR_VERSION,
                            "model_id": str(self.config.rag_ner_model),
                            "model_revision": _model_revision(
                                self.config, self._model_revision_override
                            ),
                            "source_ids": list(source_map),
                        },
                        sort_keys=True,
                    ),
                ),
                max_output_tokens=int(getattr(self.config, "rag_ner_max_output_tokens", 2048)),
            )
            result = _parse_extraction_payload(
                raw,
                self.config,
                source_map=source_map,
                model_revision=self._model_revision_override,
            )
            result.status = "empty" if result.is_empty else "completed"
            return result

        # Build API request kwargs - some models don't support temperature
        request_kwargs: dict[str, Any] = {
            "model": self.config.rag_ner_model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }

        # Only add temperature if the model supports it
        # gpt-5-nano and o1/o3 reasoning models don't support temperature
        if _model_supports_temperature(self.config.rag_ner_model):
            request_kwargs["temperature"] = self.config.rag_ner_temperature
        else:
            logger.debug(
                f"Model {self.config.rag_ner_model} doesn't support temperature parameter, skipping"
            )

        # Add reasoning_effort for reasoning models (gpt-5-nano, o1, o3)
        # "low" = faster + cheaper (good for NER), "medium" = balanced, "high" = most thorough
        if _model_supports_reasoning_effort(self.config.rag_ner_model):
            reasoning_effort = getattr(self.config, "rag_ner_reasoning_effort", "low")
            request_kwargs["reasoning_effort"] = reasoning_effort
            logger.debug(
                f"Model {self.config.rag_ner_model} supports reasoning_effort, using: {reasoning_effort}"
            )

        response = await self._create_chat_completion(request_kwargs)
        content = response.choices[0].message.content or "{}"
        result = _parse_extraction_response(
            content,
            self.config,
            source_map=source_map,
            model_revision=self._model_revision_override,
        )
        result.status = "empty" if result.is_empty else "completed"
        return result

    async def _create_chat_completion(self, request_kwargs: dict[str, Any]) -> Any:
        """Call chat completions, retrying once without JSON mode for local llama.cpp APIs."""

        try:
            return await self.client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            if "response_format" not in request_kwargs or not _is_response_format_unsupported(exc):
                raise
            fallback_kwargs = dict(request_kwargs)
            fallback_kwargs.pop("response_format", None)
            return await self.client.chat.completions.create(**fallback_kwargs)


class GraphEntityStore:
    """
    Persist extracted entities, relations, and mentions to PostgreSQL.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        pool: Any | None = None,
        *,
        graph_write_queue: Any | None = None,
        _inside_graph_write_queue: bool = False,
    ) -> None:
        self.config = config or get_settings()
        self._pool: asyncpg.Pool | None = pool
        self._owns_pool = pool is None
        self._graph_write_queue = graph_write_queue
        self._inside_graph_write_queue = _inside_graph_write_queue

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self.config.database_url,
                min_size=1,
                max_size=self.config.database_pool_size,
            )
            self._owns_pool = True
        return self._pool

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
        self._pool = None
        self._owns_pool = True

    async def store(
        self,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: UUID,
        *,
        graph_write_request_id: str | None = None,
    ) -> dict[str, int]:
        if result.is_empty:
            return {
                "entities": 0,
                "relations": 0,
                "relations_extracted": 0,
                "published_relations": 0,
                "mentions": 0,
                "candidate_facts": 0,
                "candidate_facts_inserted": 0,
                "candidate_facts_total": 0,
                "candidate_facts_pending": 0,
                "candidate_facts_promoted": 0,
                "candidate_facts_rejected": 0,
                "candidate_facts_reviewed": 0,
            }

        _validate_canonical_occurrence_provenance(result, chunks)

        if self._queue_enabled() and not self._inside_graph_write_queue:
            return await self._store_via_graph_write_queue(
                result=result,
                chunks=chunks,
                tenant_id=tenant_id,
                document_id=document_id,
                graph_write_request_id=graph_write_request_id,
            )

        chunk_lookup = _build_chunk_provenance_lookup(chunks)
        pool = await self._get_pool()

        async with pool.acquire() as conn:
            async with conn.transaction():
                await _set_local_tenant_context(conn, tenant_id)
                entity_id_map = await _upsert_entities(
                    conn,
                    result.entities,
                    tenant_id,
                    document_id,
                    result=result,
                )
                mention_count = await _insert_mentions(
                    conn,
                    result.entities,
                    chunk_lookup,
                    entity_id_map,
                    tenant_id,
                    document_id,
                    extractor_id=result.extractor_id,
                    model_id=result.model_id,
                    model_revision=result.model_revision,
                )
                candidate_stats = await _insert_candidate_facts(
                    conn,
                    result.relations,
                    chunk_lookup,
                    tenant_id,
                    document_id,
                    extractor_id=result.extractor_id,
                    model_id=result.model_id,
                    model_revision=result.model_revision,
                    provider=result.provider,
                    fallback_used=result.fallback_used,
                )

        return {
            "entities": len(entity_id_map),
            "relations": candidate_stats["inserted"],
            "relations_extracted": len(result.relations),
            "published_relations": candidate_stats["published_relations"],
            "mentions": mention_count,
            "candidate_facts": candidate_stats["inserted"],
            "candidate_facts_inserted": candidate_stats["inserted"],
            "candidate_facts_total": candidate_stats["total"],
            "candidate_facts_pending": candidate_stats["pending"],
            "candidate_facts_promoted": candidate_stats["promoted"],
            "candidate_facts_rejected": candidate_stats["rejected"],
            "candidate_facts_reviewed": candidate_stats["reviewed"],
        }

    async def _store_via_graph_write_queue(
        self,
        *,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: UUID,
        graph_write_request_id: str | None,
    ) -> dict[str, int]:
        pool = await self._get_pool()
        await _ensure_graph_write_allowed(pool=pool, config=self.config, tenant_id=tenant_id)
        queue = self._graph_write_queue or _postgres_graph_write_queue(pool)
        operation = _entity_store_operation(
            result=result,
            chunks=chunks,
            tenant_id=tenant_id,
            document_id=document_id,
            operation_id=graph_write_request_id or str(uuid4()),
        )

        queued = await queue.execute(
            operation,
            lambda operation, conn: handle_entity_store_operation(
                operation, conn, config=self.config
            ),
        )
        if not getattr(queued, "accepted", True):
            raise _graph_write_queue_error(
                f"graph write queue rejected entity extraction store: {getattr(queued, 'reason', 'failed')}"
            )
        return _coerce_store_counts(getattr(queued, "result", None))

    def _queue_enabled(self) -> bool:
        return bool(getattr(self.config, "rag_graph_write_queue_enabled", False))


ENTITY_STORE_OPERATION_VERSION = "ingestion.entity_extraction.store.v1"


def _entity_store_operation(
    *,
    result: GraphExtractionResult,
    chunks: list[ChildChunk],
    tenant_id: str,
    document_id: UUID,
    operation_id: str,
) -> Any:
    from triple_hybrid_rag.graph.write_queue import GraphWriteOperation

    return GraphWriteOperation(
        tenant_id=tenant_id,
        topic_id="ingestion.entity_extraction",
        entity_id=str(document_id),
        operation_type=ENTITY_STORE_OPERATION_VERSION,
        operation_id=operation_id,
        payload={
            "version": ENTITY_STORE_OPERATION_VERSION,
            "document_id": str(document_id),
            "result": _graph_extraction_result_to_json(result),
            "chunks": [_child_chunk_to_json(chunk) for chunk in chunks],
        },
        metadata={"source": "GraphEntityStore.store"},
    )


def _postgres_graph_write_queue(pool: Any) -> Any:
    try:
        from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
    except ImportError as exc:
        raise _graph_write_queue_error(
            "graph write queue is enabled but durable queue adapter is unavailable"
        ) from exc
    return PostgresGraphWriteQueue(pool, enabled=True)


async def _ensure_graph_write_allowed(*, pool: Any, config: RAGConfig, tenant_id: str) -> None:
    try:
        from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed
    except ImportError as exc:
        raise _graph_write_queue_error(
            "graph write queue is enabled but graph write runtime guard is unavailable"
        ) from exc
    await ensure_graph_write_allowed(pool, config, tenant_id)


def _connection_bound_pool(conn: Any) -> Any:
    try:
        from triple_hybrid_rag.tenant import ConnectionBoundPool  # type: ignore[attr-defined]
    except ImportError as exc:
        raise _graph_write_queue_error(
            "graph write queue handler requires ConnectionBoundPool"
        ) from exc
    return ConnectionBoundPool(conn)


def _graph_write_queue_error(message: str) -> Exception:
    from triple_hybrid_rag.graph.write_queue import GraphWriteQueueError

    return GraphWriteQueueError(message)


async def _set_local_tenant_context(conn: Any, tenant_id: str) -> None:
    execute = getattr(conn, "execute", None)
    if callable(execute):
        await execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


def _graph_extraction_result_to_json(result: GraphExtractionResult) -> dict[str, Any]:
    return {
        "entities": [_entity_extraction_to_json(entity) for entity in result.entities],
        "relations": [_relation_extraction_to_json(relation) for relation in result.relations],
        "status": result.status,
        "fallback_used": result.fallback_used,
        "provider": result.provider,
        "extractor_id": result.extractor_id,
        "extractor_version": result.extractor_version,
        "model_id": result.model_id,
        "model_revision": result.model_revision,
        "warnings": list(result.warnings),
        "error": result.error,
    }


def _entity_extraction_to_json(entity: EntityExtraction) -> dict[str, Any]:
    return {
        "chunk_id": entity.chunk_id,
        "name": entity.name,
        "canonical_name": entity.canonical_name,
        "entity_type": entity.entity_type,
        "description": entity.description,
        "mention_text": entity.mention_text,
        "confidence": entity.confidence,
        "model_id": entity.model_id,
        "occurrence_id": entity.occurrence_id,
        "char_start": entity.char_start,
        "char_end": entity.char_end,
        "metadata": dict(entity.metadata),
    }


def _relation_extraction_to_json(relation: RelationExtraction) -> dict[str, Any]:
    return {
        "chunk_id": relation.chunk_id,
        "subject": relation.subject,
        "object": relation.object,
        "relation_type": relation.relation_type,
        "confidence": relation.confidence,
        "evidence": relation.evidence,
        "model_id": relation.model_id,
        "status": relation.status,
        "extractor_version": relation.extractor_version,
        "provider": relation.provider,
        "occurrence_id": relation.occurrence_id,
        "evidence_ids": list(relation.evidence_ids),
        "metadata": dict(relation.metadata),
    }


def _child_chunk_to_json(chunk: ChildChunk) -> dict[str, Any]:
    return {
        "id": str(chunk.id),
        "occurrence_id": str(chunk.occurrence_id) if chunk.occurrence_id else None,
        "parent_id": str(chunk.parent_id),
        "document_id": str(chunk.document_id),
        "tenant_id": chunk.tenant_id,
        "index_in_parent": chunk.index_in_parent,
        "text": chunk.text,
        "token_count": chunk.token_count,
        "start_char_offset": chunk.start_char_offset,
        "end_char_offset": chunk.end_char_offset,
        "page": chunk.page,
        "modality": chunk.modality.value,
        "content_hash": chunk.content_hash,
        "metadata": dict(chunk.metadata),
    }


async def handle_entity_store_operation(
    operation: Any, conn: Any, *, config: RAGConfig
) -> dict[str, int]:
    """Replay one persisted entity-extraction graph store operation."""

    if conn is None:
        raise ValueError("entity graph store replay requires a transaction connection")
    decoded_result, decoded_chunks, decoded_document_id = _decode_entity_store_payload(
        dict(operation.payload)
    )
    _validate_entity_store_operation(
        operation,
        result=decoded_result,
        chunks=decoded_chunks,
        document_id=decoded_document_id,
    )
    handler_pool = _connection_bound_pool(conn)
    await _ensure_graph_write_allowed(
        pool=handler_pool, config=config, tenant_id=operation.tenant_id
    )
    inner = GraphEntityStore(
        config=config,
        pool=handler_pool,
        _inside_graph_write_queue=True,
    )
    return await inner.store(
        result=decoded_result,
        chunks=decoded_chunks,
        tenant_id=operation.tenant_id,
        document_id=decoded_document_id,
    )


def _decode_entity_store_payload(
    payload: dict[str, Any],
) -> tuple[GraphExtractionResult, list[ChildChunk], UUID]:
    if payload.get("version") != ENTITY_STORE_OPERATION_VERSION:
        raise ValueError("unsupported entity graph store operation version")
    return (
        _graph_extraction_result_from_json(dict(payload["result"])),
        [_child_chunk_from_json(dict(item)) for item in payload.get("chunks", [])],
        UUID(str(payload["document_id"])),
    )


def _validate_entity_store_operation(
    operation: Any,
    *,
    result: GraphExtractionResult,
    chunks: list[ChildChunk],
    document_id: UUID,
) -> None:
    if operation.operation_type != ENTITY_STORE_OPERATION_VERSION:
        raise ValueError("unsupported entity graph store operation type")
    if operation.entity_id != str(document_id):
        raise ValueError("entity graph store document mismatch")
    chunk_ids = {str(chunk.id) for chunk in chunks}
    for chunk in chunks:
        if chunk.tenant_id != operation.tenant_id:
            raise ValueError("entity graph store chunk tenant mismatch")
        if str(chunk.document_id) != str(document_id):
            raise ValueError("entity graph store chunk document mismatch")
    for entity in result.entities:
        if entity.chunk_id and str(entity.chunk_id) not in chunk_ids:
            raise ValueError("entity graph store entity chunk mismatch")
    for relation in result.relations:
        if relation.chunk_id and str(relation.chunk_id) not in chunk_ids:
            raise ValueError("entity graph store relation chunk mismatch")
    _validate_canonical_occurrence_provenance(result, chunks)


def _graph_extraction_result_from_json(payload: dict[str, Any]) -> GraphExtractionResult:
    return GraphExtractionResult(
        entities=[EntityExtraction(**dict(item)) for item in payload.get("entities", [])],
        relations=[RelationExtraction(**dict(item)) for item in payload.get("relations", [])],
        status=str(payload.get("status") or "succeeded"),
        fallback_used=bool(payload.get("fallback_used")),
        provider=str(payload.get("provider") or "openai"),
        extractor_id=str(payload.get("extractor_id") or EXTRACTOR_ID),
        extractor_version=str(payload.get("extractor_version") or EXTRACTOR_VERSION),
        model_id=str(payload.get("model_id") or ""),
        model_revision=str(payload.get("model_revision") or ""),
        warnings=[str(item) for item in payload.get("warnings", [])],
        error=payload.get("error"),
    )


def _child_chunk_from_json(payload: dict[str, Any]) -> ChildChunk:
    from triple_hybrid_rag.types import Modality

    return ChildChunk(
        id=UUID(str(payload["id"])),
        occurrence_id=UUID(str(payload["occurrence_id"])) if payload.get("occurrence_id") else None,
        parent_id=UUID(str(payload["parent_id"])),
        document_id=UUID(str(payload["document_id"])),
        tenant_id=str(payload.get("tenant_id") or ""),
        index_in_parent=int(payload.get("index_in_parent") or 0),
        text=str(payload.get("text") or ""),
        token_count=int(payload.get("token_count") or 0),
        start_char_offset=payload.get("start_char_offset"),
        end_char_offset=payload.get("end_char_offset"),
        page=payload.get("page"),
        modality=Modality(str(payload.get("modality") or "text")),
        content_hash=str(payload.get("content_hash") or ""),
        metadata=dict(payload.get("metadata") or {}),
    )


def _coerce_store_counts(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ValueError("graph write queue returned invalid entity store counts")
    return {
        key: int(value.get(key, 0))
        for key in (
            "entities",
            "relations",
            "relations_extracted",
            "published_relations",
            "mentions",
            "candidate_facts",
            "candidate_facts_inserted",
            "candidate_facts_total",
            "candidate_facts_pending",
            "candidate_facts_promoted",
            "candidate_facts_rejected",
            "candidate_facts_reviewed",
        )
    }


class _ChunkProvenanceLookup:
    def __init__(self, chunks: list[ChildChunk]) -> None:
        self.by_occurrence = {
            str(chunk.occurrence_id): chunk for chunk in chunks if chunk.occurrence_id is not None
        }
        self.by_chunk_id: dict[str, list[ChildChunk]] = {}
        for chunk in chunks:
            self.by_chunk_id.setdefault(str(chunk.id), []).append(chunk)

    def resolve(self, chunk_id: str, occurrence_id: str | None = None, *, label: str) -> ChildChunk:
        if occurrence_id:
            chunk = self.by_occurrence.get(str(occurrence_id))
            if chunk is None:
                raise ValueError(
                    f"missing source occurrence provenance for {label} (occurrence_id={occurrence_id})"
                )
            if str(chunk.id) != str(chunk_id):
                raise ValueError(
                    f"{label} occurrence does not match source chunk (chunk_id={chunk_id}, occurrence_id={occurrence_id})"
                )
            return chunk
        matches = self.by_chunk_id.get(str(chunk_id), [])
        if not matches:
            raise ValueError(f"missing source chunk provenance for {label} (chunk_id={chunk_id})")
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous source chunk provenance for {label} (chunk_id={chunk_id}); occurrence_id is required"
            )
        return matches[0]


def _build_chunk_provenance_lookup(chunks: list[ChildChunk]) -> _ChunkProvenanceLookup:
    return _ChunkProvenanceLookup(chunks)


def _validate_canonical_occurrence_provenance(
    result: GraphExtractionResult, chunks: list[ChildChunk]
) -> None:
    if result.fallback_used or result.extractor_version != EXTRACTOR_VERSION:
        return
    chunk_lookup = _build_chunk_provenance_lookup(chunks)
    for entity in result.entities:
        chunk = chunk_lookup.resolve(entity.chunk_id, entity.occurrence_id, label="entity")
        _require_matching_occurrence(
            declared_occurrence_id=entity.occurrence_id,
            chunk=chunk,
            label=f"entity {entity.canonical_name or entity.name}",
        )
    for relation in result.relations:
        chunk = chunk_lookup.resolve(relation.chunk_id, relation.occurrence_id, label="relation")
        _require_matching_occurrence(
            declared_occurrence_id=relation.occurrence_id,
            chunk=chunk,
            label=f"relation {relation.subject} {relation.relation_type} {relation.object}",
        )


def _require_matching_occurrence(
    *, declared_occurrence_id: str | None, chunk: ChildChunk, label: str
) -> None:
    if chunk.occurrence_id is None:
        raise ValueError(f"{label} requires occurrence provenance for canonical graph writes")
    if not declared_occurrence_id:
        raise ValueError(f"{label} is missing occurrence_id for canonical graph writes")
    if str(chunk.occurrence_id) != str(declared_occurrence_id):
        raise ValueError(f"{label} occurrence_id does not match source chunk occurrence_id")


_SYSTEM_PROMPT = (
    "You are an information extraction engine. "
    "Extract every entity and relation that the provided chunks support. "
    "Return valid JSON only."
)


def _build_prompt(chunks: list[ChildChunk], config: RAGConfig) -> str:
    entity_types = ", ".join(config.entity_types_list)
    relation_types = ", ".join(rt.value for rt in RelationType)

    payload = {
        "entity_types": entity_types,
        "relation_types": relation_types,
        "instructions": [
            "Extract every entity explicitly named in the text (organizations, locations, products, projects, technical terms, clauses).",
            "Extract a relation whenever two extracted entities are connected by the text.",
            "Return empty lists only when the text names no entities at all.",
            "Use only the provided entity_types and relation_types.",
            "Return canonical_name as a lowercase, punctuation-stripped version of name.",
            "Use source_id exactly as provided. It is an occurrence identifier when available.",
        ],
        "chunks": [
            {
                "source_id": _source_id(c),
                "chunk_id": str(c.id),
                "occurrence_id": str(c.occurrence_id) if c.occurrence_id else None,
                "document_id": str(c.document_id),
                "text": c.text[: config.rag_ner_max_chars_per_chunk],
            }
            for c in chunks
        ],
        "output_schema": {
            "entities": [
                {
                    "source_id": "string",
                    "name": "string",
                    "canonical_name": "string",
                    "entity_type": "string",
                    "description": "string|null",
                    "mention_text": "string",
                    "confidence": "number",
                    "char_start": "integer|null",
                    "char_end": "integer|null",
                }
            ],
            "relations": [
                {
                    "source_id": "string",
                    "subject": "canonical_name",
                    "object": "canonical_name",
                    "relation_type": "string",
                    "confidence": "number",
                    "evidence": "string|null",
                }
            ],
        },
    }

    return json.dumps(payload, ensure_ascii=False)


def _normalize_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9\s._-]", "", value)
    value = re.sub(r"\s+", " ", value)
    return value


def _parse_extraction_response(
    content: str,
    config: RAGConfig,
    *,
    source_map: Mapping[str, ChildChunk] | None = None,
    model_revision: str | None = None,
) -> GraphExtractionResult:
    data = _safe_json_loads(content)
    return _parse_extraction_payload(
        data, config, source_map=source_map, model_revision=model_revision
    )


def _parse_extraction_payload(
    payload: Any,
    config: RAGConfig,
    *,
    source_map: Mapping[str, ChildChunk] | None = None,
    model_revision: str | None = None,
) -> GraphExtractionResult:
    data = _coerce_extraction_mapping(payload)
    _validate_extraction_mapping(data)
    entities: list[EntityExtraction] = []
    relations: list[RelationExtraction] = []

    for raw in data.get("entities", []) or []:
        raw_mapping = _json_mapping(raw, "entity")
        source_id = _source_value(raw_mapping)
        chunk = _resolve_source_chunk(source_id, source_map)
        name = str(raw_mapping.get("name", "")).strip()
        canonical = str(raw_mapping.get("canonical_name", "")) or _normalize_name(name)
        raw_entity_type = str(raw_mapping.get("entity_type", ""))
        entity_type, entity_metadata = _normalize_entity_label(raw_entity_type, config)
        mention_text = str(raw_mapping.get("mention_text", name)).strip()
        occurrence_id = str(chunk.occurrence_id) if chunk and chunk.occurrence_id else None
        chunk_id = str(chunk.id) if chunk else str(raw_mapping.get("chunk_id") or source_id)
        char_start, char_end, span_metadata = _normalize_mention_span(
            text=chunk.text if chunk else None,
            mention_text=mention_text or name,
            raw_start=raw_mapping.get("char_start"),
            raw_end=raw_mapping.get("char_end"),
        )
        entities.append(
            EntityExtraction(
                chunk_id=chunk_id,
                name=name,
                canonical_name=_normalize_name(canonical),
                entity_type=entity_type,
                description=_optional_str(raw_mapping.get("description")),
                mention_text=mention_text,
                confidence=_safe_float(raw_mapping.get("confidence"), 0.6),
                model_id=str(config.rag_ner_model),
                occurrence_id=occurrence_id,
                char_start=char_start,
                char_end=char_end,
                metadata={
                    **entity_metadata,
                    **span_metadata,
                    "source_id": source_id,
                    "occurrence_id": occurrence_id,
                    "extractor_version": EXTRACTOR_VERSION,
                    "model_revision": _model_revision(config, model_revision),
                },
            )
        )

    for raw in data.get("relations", []) or []:
        raw_mapping = _json_mapping(raw, "relation")
        source_id = _source_value(raw_mapping)
        chunk = _resolve_source_chunk(source_id, source_map)
        relation_type, relation_metadata = _normalize_relation_label(
            str(raw_mapping.get("relation_type", "")), config
        )
        occurrence_id = str(chunk.occurrence_id) if chunk and chunk.occurrence_id else None
        chunk_id = str(chunk.id) if chunk else str(raw_mapping.get("chunk_id") or source_id)
        relations.append(
            RelationExtraction(
                chunk_id=chunk_id,
                subject=_normalize_name(str(raw_mapping.get("subject", ""))),
                object=_normalize_name(str(raw_mapping.get("object", ""))),
                relation_type=relation_type,
                confidence=_safe_float(raw_mapping.get("confidence"), 0.5),
                evidence=_optional_str(raw_mapping.get("evidence")),
                model_id=str(config.rag_ner_model),
                status="review_required",
                extractor_version=EXTRACTOR_VERSION,
                occurrence_id=occurrence_id,
                metadata={
                    **relation_metadata,
                    "source_id": source_id,
                    "occurrence_id": occurrence_id,
                    "extractor_version": EXTRACTOR_VERSION,
                    "model_revision": _model_revision(config, model_revision),
                },
            )
        )

    return GraphExtractionResult(
        entities=entities,
        relations=relations,
        status="empty" if not entities and not relations else "completed",
        extractor_id=EXTRACTOR_ID,
        extractor_version=EXTRACTOR_VERSION,
        model_id=str(config.rag_ner_model),
        model_revision=_model_revision(config, model_revision),
    )


def _normalize_entity_label(raw_label: str, config: RAGConfig) -> tuple[str, dict[str, Any]]:
    normalized = raw_label.strip().upper()
    allowed = {label.strip().upper() for label in config.rag_ontology_allowed_entity_types}
    if normalized in allowed or normalized in EntityType.__members__:
        return normalized, {
            "raw_label": raw_label,
            "canonical_label": normalized,
            "ontology_label_status": "approved",
            "normalization_reason": "already_canonical",
        }
    policy = str(getattr(config, "rag_ontology_unknown_label_policy", "concept")).lower()
    normalization_reason = (
        "casefolded_uppercase_identifier"
        if policy == "suggestion" and raw_label.strip() != normalized
        else "unknown_entity_label_normalized_to_concept"
    )
    metadata = {
        "raw_label": raw_label,
        "canonical_label": EntityType.CONCEPT.value,
        "suggested_label": normalized,
        "ontology_label_status": "suggestion_pending"
        if policy == "suggestion"
        else "normalized_to_concept",
        "normalization_reason": normalization_reason,
    }
    return EntityType.CONCEPT.value, metadata


def _normalize_relation_label(raw_label: str, config: RAGConfig) -> tuple[str, dict[str, Any]]:
    normalized = raw_label.strip().upper()
    allowed = {label.strip().upper() for label in config.rag_ontology_allowed_relation_types}
    if normalized in allowed or normalized in RelationType.__members__:
        return normalized, {
            "raw_label": raw_label,
            "canonical_label": normalized,
            "ontology_label_status": "approved",
            "normalization_reason": "already_canonical",
        }
    suggested = normalized or "UNKNOWN_RELATION"
    return suggested, {
        "raw_label": raw_label,
        "canonical_label": suggested,
        "suggested_label": suggested,
        "ontology_label_status": "suggestion_pending",
        "normalization_reason": "unknown_relation_label_requires_review",
    }


def _safe_json_loads(content: str) -> dict[str, Any]:
    try:
        return cast(dict[str, Any], json.loads(content))
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("entity extraction response is not valid JSON") from None
        try:
            return cast(dict[str, Any], json.loads(match.group(0)))
        except json.JSONDecodeError as exc:
            raise ValueError("entity extraction response is not valid JSON") from exc


def _coerce_extraction_mapping(payload: Any) -> dict[str, Any]:
    if isinstance(payload, Mapping):
        return dict(payload)
    data = getattr(payload, "data", None)
    if isinstance(data, Mapping):
        return dict(data)
    text = getattr(payload, "text", None)
    if isinstance(text, str):
        return _safe_json_loads(text)
    content = getattr(payload, "content", None)
    if isinstance(content, str):
        return _safe_json_loads(content)
    if isinstance(payload, str):
        return _safe_json_loads(payload)
    raise ValueError("entity extraction provider returned unsupported payload type")


def _validate_extraction_mapping(data: Mapping[str, Any]) -> None:
    if not isinstance(data.get("entities"), list):
        raise ValueError("entity extraction response must include an entities array")
    if not isinstance(data.get("relations"), list):
        raise ValueError("entity extraction response must include a relations array")
    entity_allowed = set(ENTITY_EXTRACTION_SCHEMA["properties"]["entities"]["items"]["properties"])
    relation_allowed = set(
        ENTITY_EXTRACTION_SCHEMA["properties"]["relations"]["items"]["properties"]
    )
    for index, raw in enumerate(data.get("entities") or []):
        entity = _json_mapping(raw, f"entities[{index}]")
        extra_keys = set(entity) - entity_allowed - {"chunk_id", "occurrence_id"}
        if extra_keys:
            raise ValueError(
                f"entities[{index}] contains unsupported fields: {', '.join(sorted(extra_keys))}"
            )
        if not _source_value(entity):
            raise ValueError(f"entities[{index}] must include source_id or chunk_id")
        if not str(entity.get("name") or "").strip():
            raise ValueError(f"entities[{index}] must include name")
        if "canonical_name" in entity and not isinstance(entity.get("canonical_name"), str):
            raise ValueError(f"entities[{index}].canonical_name must be a string")
        if not str(entity.get("entity_type") or "").strip():
            raise ValueError(f"entities[{index}] must include entity_type")
        if "mention_text" in entity and not isinstance(entity.get("mention_text"), str):
            raise ValueError(f"entities[{index}].mention_text must be a string")
        _validate_optional_confidence(entity, f"entities[{index}]")
    for index, raw in enumerate(data.get("relations") or []):
        relation = _json_mapping(raw, f"relations[{index}]")
        extra_keys = set(relation) - relation_allowed - {"chunk_id", "occurrence_id"}
        if extra_keys:
            raise ValueError(
                f"relations[{index}] contains unsupported fields: {', '.join(sorted(extra_keys))}"
            )
        if not _source_value(relation):
            raise ValueError(f"relations[{index}] must include source_id or chunk_id")
        if not str(relation.get("subject") or "").strip():
            raise ValueError(f"relations[{index}] must include subject")
        if not str(relation.get("object") or "").strip():
            raise ValueError(f"relations[{index}] must include object")
        if not str(relation.get("relation_type") or "").strip():
            raise ValueError(f"relations[{index}] must include relation_type")
        _validate_optional_confidence(relation, f"relations[{index}]")


def _json_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"entity extraction {label} must be an object")
    return dict(value)


def _source_value(value: Mapping[str, Any]) -> str:
    return str(value.get("source_id") or value.get("occurrence_id") or value.get("chunk_id") or "")


def _source_id(chunk: ChildChunk) -> str:
    return str(chunk.occurrence_id or chunk.id)


def _source_map(chunks: list[ChildChunk]) -> dict[str, ChildChunk]:
    result: dict[str, ChildChunk] = {}
    chunk_id_counts: dict[str, int] = {}
    for chunk in chunks:
        chunk_id_counts[str(chunk.id)] = chunk_id_counts.get(str(chunk.id), 0) + 1
    for chunk in chunks:
        if chunk_id_counts[str(chunk.id)] == 1:
            result[str(chunk.id)] = chunk
        if chunk.occurrence_id is not None:
            result[str(chunk.occurrence_id)] = chunk
    return result


def _resolve_source_chunk(
    source_id: str, source_map: Mapping[str, ChildChunk] | None
) -> ChildChunk | None:
    if source_map is None:
        return None
    chunk = source_map.get(source_id)
    if chunk is None:
        raise ValueError(f"entity extraction response referenced unknown source_id: {source_id}")
    return chunk


def _normalize_mention_span(
    *,
    text: str | None,
    mention_text: str,
    raw_start: Any,
    raw_end: Any,
) -> tuple[int | None, int | None, dict[str, Any]]:
    mention = mention_text.strip()
    start = _optional_int(raw_start)
    end = _optional_int(raw_end)
    metadata: dict[str, Any] = {"span_normalization_reason": "no_source_text"}
    if not text:
        return start, end, metadata

    metadata = {"span_normalization_reason": "missing_mention_text"}
    if not mention:
        return None, None, metadata

    if start is not None and end is not None:
        if 0 <= start <= end <= len(text) and text[start:end] == mention:
            return start, end, {"span_normalization_reason": "model_span_exact"}
        metadata = {"span_normalization_reason": "model_span_mismatch_resolved"}
    else:
        metadata = {"span_normalization_reason": "model_span_missing_resolved"}

    matches = [match.start() for match in re.finditer(re.escape(mention), text)]
    if len(matches) == 1:
        resolved_start = matches[0]
        return resolved_start, resolved_start + len(mention), metadata
    if len(matches) > 1:
        return None, None, {"span_normalization_reason": "ambiguous_exact_mention"}
    return None, None, {"span_normalization_reason": "mention_not_found_in_source"}


def _single_batch_tenant_id(chunks: list[ChildChunk]) -> str:
    tenants = {chunk.tenant_id for chunk in chunks}
    if len(tenants) != 1:
        raise ValueError("entity extraction batch must contain exactly one tenant")
    return next(iter(tenants))


def _model_revision(config: RAGConfig, override: str | None = None) -> str:
    return str(
        override
        or getattr(config, "rag_ner_model_revision", None)
        or getattr(config, "rag_llm_model_revision", None)
        or getattr(config, "local_llm_model_revision", None)
        or ""
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _validate_optional_confidence(value: Mapping[str, Any], label: str) -> None:
    if "confidence" not in value:
        return
    try:
        parsed = float(value["confidence"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.confidence must be numeric") from exc
    if parsed < 0 or parsed > 1:
        raise ValueError(f"{label}.confidence must be between 0 and 1")


def _insert_status_inserted(status: Any) -> bool:
    if not isinstance(status, str):
        return True
    return not status.rstrip().endswith(" 0")


def _is_response_format_unsupported(exc: Exception) -> bool:
    text = str(exc).lower()
    body = getattr(exc, "body", None)
    if body is not None:
        text = f"{text} {body}".lower()
    return "response_format" in text and (
        "llama.cpp" in text
        or "not support" in text
        or "unsupported" in text
        or "invalid parameter" in text
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _batched(items: list[ChildChunk], size: int) -> Iterable[list[ChildChunk]]:
    if size <= 0:
        yield items
        return
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


_HEURISTIC_ENTITY_PATTERNS = [
    (
        re.compile(r"\b([A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|of|and|&|in|at|for)\s*)+[A-Z][a-z]+)\b"),
        "ORGANIZATION",
    ),
    (
        re.compile(
            r"\b((?:[A-Z][a-z]*\.?\s*)+(?:Corp|Inc|LLC|Ltd|GmbH|S\.A\.|BV|PLC|Group|Company|Co\.))\b"
        ),
        "ORGANIZATION",
    ),
    (re.compile(r"\b((?:[A-Z][a-z]+\s)+[A-Z][a-z]+)\b"), "PERSON"),
]


def _heuristic_fallback_extract(chunks: list[ChildChunk]) -> GraphExtractionResult:
    """Basic regex-based fallback when LLM extraction fails."""
    entities: list[EntityExtraction] = []
    seen_names: set[str] = set()
    for chunk in chunks:
        text = str(getattr(chunk, "text", ""))
        for pattern, entity_type in _HEURISTIC_ENTITY_PATTERNS:
            for match in pattern.finditer(text):
                name = match.group(1).strip()
                canonical = _normalize_name(name)
                if canonical and canonical not in seen_names:
                    seen_names.add(canonical)
                    entities.append(
                        EntityExtraction(
                            chunk_id=str(chunk.id),
                            name=name,
                            canonical_name=canonical,
                            entity_type=entity_type,
                            mention_text=name,
                            confidence=0.45,
                            model_id="local-heuristic",
                        )
                    )
    return GraphExtractionResult(
        entities=entities,
        status="fallback",
        fallback_used=True,
        provider="local-heuristic",
        extractor_id="deterministic-heuristic-entity-extractor",
    )


def _provenance_source_id(relation: RelationExtraction, chunk: ChildChunk) -> str:
    return str(relation.occurrence_id or chunk.occurrence_id or relation.chunk_id)


def _candidate_evidence_public_id(
    fact_id: str, relation: RelationExtraction, chunk: ChildChunk
) -> str:
    return f"evidence:{fact_id}:{_provenance_source_id(relation, chunk)}"


def _stable_evidence_uuid(*, tenant_id: str, fact_id: str, evidence_id: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"thr:evidence:{tenant_id}:{fact_id}:{evidence_id}")


def _stable_mention_uuid(
    *,
    tenant_id: str,
    document_id: UUID,
    occurrence_id: UUID,
    entity_id: UUID,
    char_start: int | None,
    char_end: int | None,
    extractor_version: str,
    model_revision: str,
) -> UUID:
    return uuid5(
        NAMESPACE_URL,
        ":".join(
            [
                "thr:entity-mention",
                tenant_id,
                str(document_id),
                str(occurrence_id),
                str(entity_id),
                str(char_start if char_start is not None else ""),
                str(char_end if char_end is not None else ""),
                extractor_version,
                model_revision,
            ]
        ),
    )


def _dedupe_strings(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if not text or text in seen:
            continue
        result.append(text)
        seen.add(text)
    return result


async def _insert_candidate_facts(
    conn: asyncpg.Connection,
    relations: list[RelationExtraction],
    chunk_lookup: _ChunkProvenanceLookup,
    tenant_id: str,
    document_id: UUID,
    *,
    extractor_id: str = "entity-relation-extractor",
    model_id: str = "",
    model_revision: str = "",
    provider: str = "openai",
    fallback_used: bool = False,
) -> dict[str, int]:
    """Insert extracted relations as candidate facts into rag_candidate_facts."""
    inserted = 0
    fact_ids: set[str] = set()
    for rel in relations:
        chunk = chunk_lookup.resolve(rel.chunk_id, rel.occurrence_id, label="relation")
        canonical_subject = canonicalize_fact_term(rel.subject)
        canonical_object = canonicalize_fact_term(rel.object)
        fact_id = stable_candidate_fact_id(
            tenant_id=tenant_id,
            subject=rel.subject,
            predicate=rel.relation_type,
            object_value=rel.object,
            chunk_id=_provenance_source_id(rel, chunk),
        )
        fact_ids.add(fact_id)
        evidence_public_id = _candidate_evidence_public_id(fact_id, rel, chunk)
        evidence_uuid = _stable_evidence_uuid(
            tenant_id=tenant_id,
            fact_id=fact_id,
            evidence_id=evidence_public_id,
        )
        evidence_ids = _dedupe_strings([*rel.evidence_ids, evidence_public_id])
        occurrence_id = chunk.occurrence_id or (
            UUID(str(rel.occurrence_id)) if rel.occurrence_id else None
        )
        candidate_metadata = {
            "fallback": fallback_used,
            "provider": provider,
            "extractor_id": extractor_id,
            "extractor_version": rel.extractor_version,
            "extraction_method": extractor_id,
            "model_id": model_id or rel.model_id,
            "model_revision": model_revision,
            "confidence": rel.confidence,
            "evidence": rel.evidence,
            "evidence_ids": evidence_ids,
            "metadata_links": {
                "evidence": [
                    {
                        "evidence_id": evidence_public_id,
                        "chunk_id": str(chunk.id),
                        "occurrence_id": str(occurrence_id) if occurrence_id else None,
                    }
                ]
            },
            "chunk_id": rel.chunk_id,
            "occurrence_id": str(occurrence_id) if occurrence_id else None,
            "canonical_subject": canonical_subject,
            "canonical_predicate": canonicalize_predicate(rel.relation_type),
            "canonical_object": canonical_object,
            **(rel.metadata or {}),
        }
        candidate_status = await conn.execute(
            """
            INSERT INTO rag_candidate_facts (
                fact_id, tenant_id, document_id, chunk_id, subject, predicate, object_value,
                confidence, extractor_id, model_id, provider, canonical_subject,
                canonical_predicate, canonical_object, occurrence_id, status,
                review_required, owner_id, fact_text, evidence_ids, metadata
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                $11, $12, $13, $14, $15, 'review_required',
                TRUE, $16, $17, $18, $19
            )
            ON CONFLICT (tenant_id, fact_id) DO NOTHING
            """,
            fact_id,
            tenant_id,
            str(document_id),
            str(chunk.id),
            rel.subject,
            rel.relation_type,
            rel.object,
            rel.confidence,
            extractor_id,
            model_id or rel.model_id,
            provider,
            canonical_subject,
            canonicalize_predicate(rel.relation_type),
            canonical_object,
            occurrence_id,
            fact_id,
            f"{rel.subject} {rel.relation_type} {rel.object}",
            evidence_ids,
            json.dumps(candidate_metadata),
        )
        await conn.execute(
            """
            INSERT INTO rag_evidence_links (
                id, tenant_id, document_id, page_no, chunk_id, span_start, span_end,
                evidence_text, owner_type, owner_id, evidence_id, owner_public_id,
                occurrence_id, extractor_id, confidence, checksum, page_start, page_end,
                char_start, char_end, weight, model_id, provider, provider_version,
                citation_label, metadata
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, 'candidate_fact', $9, $10,
                $11, $12, $13, $14, $15, $16, $17, $18, $19, $20,
                $21, $22, $23, $24, $25
            )
            ON CONFLICT (tenant_id, evidence_id) DO NOTHING
            """,
            evidence_uuid,
            tenant_id,
            str(document_id),
            chunk.page,
            str(chunk.id),
            chunk.start_char_offset,
            chunk.end_char_offset,
            rel.evidence or chunk.text,
            fact_id,
            evidence_public_id,
            fact_id,
            occurrence_id,
            extractor_id,
            rel.confidence,
            chunk.content_hash or None,
            chunk.page,
            chunk.page,
            chunk.start_char_offset,
            chunk.end_char_offset,
            rel.confidence,
            model_id or rel.model_id,
            provider,
            model_revision,
            evidence_public_id,
            json.dumps(
                {
                    "fact_id": fact_id,
                    "provider": provider,
                    "model_id": model_id or rel.model_id,
                    "model_revision": model_revision,
                    "extractor_id": extractor_id,
                    "extractor_version": rel.extractor_version,
                    "occurrence_id": str(occurrence_id) if occurrence_id else None,
                    **(rel.metadata or {}),
                }
            ),
        )
        if _insert_status_inserted(candidate_status):
            inserted += 1
    status_counts = await _candidate_fact_status_counts(conn, tenant_id, fact_ids)
    return {"inserted": inserted, "total": len(fact_ids), **status_counts}


async def _candidate_fact_status_counts(
    conn: asyncpg.Connection, tenant_id: str, fact_ids: set[str]
) -> dict[str, int]:
    if not fact_ids:
        return {
            "pending": 0,
            "promoted": 0,
            "rejected": 0,
            "reviewed": 0,
            "published_relations": 0,
        }
    rows = await conn.fetch(
        """
        SELECT status, promoted_relation_id
        FROM rag_candidate_facts
        WHERE tenant_id = $1
          AND fact_id = ANY($2::uuid[])
        """,
        tenant_id,
        [UUID(fact_id) for fact_id in sorted(fact_ids)],
    )
    pending_statuses = {"candidate_pending", "pending", "review_required", "awaiting_review"}
    rejected_statuses = {"rejected", "superseded", "invalidated", "deleted"}
    pending = 0
    promoted = 0
    rejected = 0
    published_relation_ids: set[str] = set()
    for row in rows:
        status = str(row["status"])
        if status in pending_statuses:
            pending += 1
        elif status == "promoted":
            promoted += 1
            try:
                promoted_relation_id = row["promoted_relation_id"]
            except (KeyError, TypeError, IndexError):
                promoted_relation_id = None
            if promoted_relation_id:
                published_relation_ids.add(str(promoted_relation_id))
        elif status in rejected_statuses:
            rejected += 1
    reviewed = max(len(rows) - pending, 0)
    return {
        "pending": pending,
        "promoted": promoted,
        "rejected": rejected,
        "reviewed": reviewed,
        "published_relations": len(published_relation_ids),
    }


async def _upsert_entities(
    conn: asyncpg.Connection,
    entities: list[EntityExtraction],
    chunk_lookup_or_tenant_id: dict[str, ChildChunk] | str,
    tenant_id_or_document_id: str | UUID,
    document_id: UUID | None = None,
    *,
    result: GraphExtractionResult | None = None,
) -> dict[str, UUID]:
    if isinstance(chunk_lookup_or_tenant_id, dict):
        tenant_id = str(tenant_id_or_document_id)
        if document_id is None:
            raise TypeError("document_id is required when chunk lookup is supplied")
    else:
        tenant_id = str(chunk_lookup_or_tenant_id)
        document_id = cast(UUID, tenant_id_or_document_id)
    fallback_used = result.fallback_used if result else False
    provider = result.provider if result else "openai"
    extractor_id = result.extractor_id if result else "entity-relation-extractor"
    model_id = result.model_id if result else ""
    entity_id_map: dict[str, UUID] = {}
    for entity in entities:
        if not entity.canonical_name:
            continue
        row = await conn.fetchrow(
            """
            INSERT INTO rag_entities (
                id, tenant_id, document_id, entity_type, name, canonical_name, description, metadata
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (tenant_id, canonical_name)
            DO UPDATE SET
                name = EXCLUDED.name,
                entity_type = EXCLUDED.entity_type,
                description = COALESCE(EXCLUDED.description, rag_entities.description)
            RETURNING id
            """,
            uuid4(),
            tenant_id,
            document_id,
            entity.entity_type,
            entity.name,
            entity.canonical_name,
            entity.description,
            json.dumps(
                {
                    "source": "openai-gpt-5",
                    "fallback": fallback_used,
                    "provider": provider,
                    "extractor_id": extractor_id,
                    "extraction_method": extractor_id,
                    "model_id": model_id or entity.model_id,
                    "confidence": entity.confidence,
                    "chunk_id": entity.chunk_id,
                    "warning": result.warnings[0] if result and result.warnings else None,
                    **(entity.metadata or {}),
                }
            ),
        )
        entity_id_map[entity.canonical_name] = row["id"]

    return entity_id_map


async def _insert_mentions(
    conn: asyncpg.Connection,
    entities: list[EntityExtraction],
    chunk_lookup: _ChunkProvenanceLookup,
    entity_id_map: dict[str, UUID],
    tenant_id: str,
    document_id: UUID,
    *,
    extractor_id: str = EXTRACTOR_ID,
    model_id: str = "",
    model_revision: str = "",
) -> int:
    count = 0
    for entity in entities:
        chunk = chunk_lookup.resolve(entity.chunk_id, entity.occurrence_id, label="entity")
        entity_id = entity_id_map.get(entity.canonical_name)
        if not entity_id:
            continue
        occurrence_id = chunk.occurrence_id or (
            UUID(str(entity.occurrence_id)) if entity.occurrence_id else None
        )
        entity_extractor_version = str(
            entity.metadata.get("extractor_version") or EXTRACTOR_VERSION
        )
        entity_model_revision = str(entity.metadata.get("model_revision") or model_revision)
        mention_id = (
            _stable_mention_uuid(
                tenant_id=tenant_id,
                document_id=document_id,
                occurrence_id=occurrence_id,
                entity_id=entity_id,
                char_start=entity.char_start,
                char_end=entity.char_end,
                extractor_version=entity_extractor_version,
                model_revision=entity_model_revision,
            )
            if occurrence_id is not None
            else uuid4()
        )
        mention_metadata = {
            "chunk_id": str(chunk.id),
            "source_id": entity.metadata.get("source_id"),
            "extractor_id": extractor_id,
            "extractor_version": entity_extractor_version,
            "model_id": model_id or entity.model_id,
            "model_revision": entity_model_revision,
            **(entity.metadata or {}),
        }
        status = await conn.execute(
            """
            INSERT INTO rag_entity_mentions (
                id, tenant_id, entity_id, parent_chunk_id, child_chunk_id, document_id,
                mention_text, confidence, char_start, char_end, occurrence_id,
                extractor_id, extractor_version, model_id, model_revision, metadata
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                $11, $12, $13, $14, $15, $16
            )
            ON CONFLICT (id) DO NOTHING
            """,
            mention_id,
            tenant_id,
            entity_id,
            chunk.parent_id,
            chunk.id,
            document_id,
            entity.mention_text or entity.name,
            entity.confidence,
            entity.char_start,
            entity.char_end,
            occurrence_id,
            extractor_id,
            entity_extractor_version,
            model_id or entity.model_id,
            entity_model_revision,
            json.dumps(mention_metadata),
        )
        if _insert_status_inserted(status):
            count += 1
    return count


async def _insert_relations(
    conn: asyncpg.Connection,
    relations: list[RelationExtraction],
    chunk_lookup: _ChunkProvenanceLookup,
    entity_id_map: dict[str, UUID],
    tenant_id: str,
    document_id: UUID,
) -> int:
    count = 0
    for relation in relations:
        subject_id = entity_id_map.get(relation.subject)
        object_id = entity_id_map.get(relation.object)
        if not subject_id or not object_id:
            continue
        chunk = chunk_lookup.resolve(relation.chunk_id, relation.occurrence_id, label="relation")
        provenance_metadata = {
            "evidence": relation.evidence,
            "chunk_id": str(chunk.id),
            "occurrence_id": str(chunk.occurrence_id) if chunk.occurrence_id else None,
            **(relation.metadata or {}),
        }
        await conn.execute(
            """
            INSERT INTO rag_relations (
                id, tenant_id, document_id, relation_type, subject_entity_id,
                object_entity_id, confidence, source_parent_id, metadata
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            uuid4(),
            tenant_id,
            document_id,
            relation.relation_type,
            subject_id,
            object_id,
            relation.confidence,
            chunk.parent_id,
            json.dumps(provenance_metadata),
        )
        count += 1
    return count
