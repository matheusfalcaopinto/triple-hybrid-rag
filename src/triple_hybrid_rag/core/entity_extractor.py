"""
Entity + Relation Extraction (NER/RE) using OpenAI GPT-5.

This module provides a toggleable extraction pipeline that turns chunks into
entities, relations, and mentions, and optionally persists them to PostgreSQL.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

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

# Models that don't support temperature parameter (only default temperature=1.0)
# gpt-5-nano and similar reasoning models have this limitation
MODELS_WITHOUT_TEMPERATURE_SUPPORT = frozenset({
    "gpt-5-nano",
    "o1",
    "o1-preview",
    "o1-mini",
    "o3",
    "o3-mini",
})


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
MODELS_WITH_REASONING_EFFORT = frozenset({
    "gpt-5-nano",
    "o1",
    "o1-preview",
    "o1-mini",
    "o3",
    "o3-mini",
})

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
    status: str = "candidate_pending"
    extractor_version: str = "candidate-fact-v1"
    provider: str = "openai"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphExtractionResult:
    entities: list[EntityExtraction] = field(default_factory=list)
    relations: list[RelationExtraction] = field(default_factory=list)
    status: str = "succeeded"
    fallback_used: bool = False
    provider: str = "openai"
    extractor_id: str = "entity-relation-extractor"
    model_id: str = ""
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
        ontology_suggestion_repository: Any | None = None,
    ) -> None:
        self.config = config or get_settings()
        self._ontology_suggestion_repository = ontology_suggestion_repository
        self.client = client or AsyncOpenAI(
            api_key=self.config.openai_api_key,
            base_url=self.config.openai_base_url,
        )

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

        if not chunks:
            return GraphExtractionResult(status="skipped", error="no chunks provided")

        usable_chunks = [c for c in chunks if c.text and c.modality.value == "text"]
        if not usable_chunks:
            return GraphExtractionResult(status="skipped", error="no text chunks")

        max_chunks = self.config.rag_ner_max_chunks_per_request
        results = GraphExtractionResult(model_id=str(self.config.rag_ner_model))

        try:
            for batch in _batched(usable_chunks, max_chunks):
                batch_result = await self._extract_batch(batch)
                results.entities.extend(batch_result.entities)
                results.relations.extend(batch_result.relations)
        except Exception as exc:
            if getattr(self.config, "rag_entity_extraction_allow_fallback", False):
                logger.warning(
                    "Entity extraction failed, using heuristic fallback: %s", exc
                )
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

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6))
    async def _extract_batch(self, chunks: list[ChildChunk]) -> GraphExtractionResult:
        prompt = _build_prompt(chunks, self.config)

        # Build API request kwargs - some models don't support temperature
        request_kwargs = {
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
            logger.debug(f"Model {self.config.rag_ner_model} doesn't support temperature parameter, skipping")

        # Add reasoning_effort for reasoning models (gpt-5-nano, o1, o3)
        # "low" = faster + cheaper (good for NER), "medium" = balanced, "high" = most thorough
        if _model_supports_reasoning_effort(self.config.rag_ner_model):
            reasoning_effort = getattr(self.config, 'rag_ner_reasoning_effort', 'low')
            request_kwargs["reasoning_effort"] = reasoning_effort
            logger.debug(f"Model {self.config.rag_ner_model} supports reasoning_effort, using: {reasoning_effort}")

        response = await self.client.chat.completions.create(**request_kwargs)
        content = response.choices[0].message.content or "{}"
        result = _parse_extraction_response(content, self.config)
        result.status = "completed"
        return result


class GraphEntityStore:
    """
    Persist extracted entities, relations, and mentions to PostgreSQL.
    """

    def __init__(self, config: RAGConfig | None = None, pool: Any | None = None) -> None:
        self.config = config or get_settings()
        self._pool: asyncpg.Pool | None = pool

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self.config.database_url,
                min_size=1,
                max_size=self.config.database_pool_size,
            )
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def store(
        self,
        result: GraphExtractionResult,
        chunks: list[ChildChunk],
        tenant_id: str,
        document_id: UUID,
    ) -> dict[str, int]:
        if result.is_empty:
            return {"entities": 0, "relations": 0, "mentions": 0, "candidate_facts": 0}

        chunk_lookup = {str(c.id): c for c in chunks}
        pool = await self._get_pool()

        async with pool.acquire() as conn:
            async with conn.transaction():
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
                    document_id,
                )
                candidate_count = await _insert_candidate_facts(
                    conn,
                    result.relations,
                    chunk_lookup,
                    tenant_id,
                    document_id,
                    extractor_id=result.extractor_id,
                    model_id=result.model_id,
                    provider=result.provider,
                    fallback_used=result.fallback_used,
                )

        return {
            "entities": len(entity_id_map),
            "relations": candidate_count,
            "mentions": mention_count,
            "candidate_facts": candidate_count,
        }


_SYSTEM_PROMPT = (
    "You are an information extraction engine. "
    "Extract entities and relations strictly from the provided chunks. "
    "Return valid JSON only."
)


def _build_prompt(chunks: list[ChildChunk], config: RAGConfig) -> str:
    entity_types = ", ".join(config.entity_types_list)
    relation_types = ", ".join(rt.value for rt in RelationType)

    payload = {
        "entity_types": entity_types,
        "relation_types": relation_types,
        "instructions": [
            "Use only the provided entity_types and relation_types.",
            "Return canonical_name as a lowercase, punctuation-stripped version of name.",
            "Use chunk_id exactly as provided.",
            "If unsure, omit the entity/relation.",
        ],
        "chunks": [
            {
                "chunk_id": str(c.id),
                "text": c.text[: config.rag_ner_max_chars_per_chunk],
            }
            for c in chunks
        ],
        "output_schema": {
            "entities": [
                {
                    "chunk_id": "string",
                    "name": "string",
                    "canonical_name": "string",
                    "entity_type": "string",
                    "description": "string|null",
                    "mention_text": "string",
                    "confidence": "number"
                }
            ],
            "relations": [
                {
                    "chunk_id": "string",
                    "subject": "canonical_name",
                    "object": "canonical_name",
                    "relation_type": "string",
                    "confidence": "number",
                    "evidence": "string|null"
                }
            ]
        },
    }

    return json.dumps(payload, ensure_ascii=False)


def _normalize_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9\s._-]", "", value)
    value = re.sub(r"\s+", " ", value)
    return value


def _parse_extraction_response(content: str, config: RAGConfig) -> GraphExtractionResult:
    data = _safe_json_loads(content)
    entities: list[EntityExtraction] = []
    relations: list[RelationExtraction] = []

    for raw in data.get("entities", []) or []:
        name = str(raw.get("name", "")).strip()
        canonical = str(raw.get("canonical_name", "")) or _normalize_name(name)
        entity_type = str(raw.get("entity_type", "")).upper()
        if entity_type not in EntityType.__members__:
            entity_type = EntityType.CONCEPT.value
        mention_text = str(raw.get("mention_text", name)).strip()
        entities.append(
            EntityExtraction(
                chunk_id=str(raw.get("chunk_id", "")),
                name=name,
                canonical_name=_normalize_name(canonical),
                entity_type=entity_type,
                description=_optional_str(raw.get("description")),
                mention_text=mention_text,
                confidence=_safe_float(raw.get("confidence"), 0.6),
            )
        )

    for raw in data.get("relations", []) or []:
        relation_type = str(raw.get("relation_type", "")).upper()
        if relation_type not in RelationType.__members__:
            relation_type = RelationType.RELATED_TO.value
        relations.append(
            RelationExtraction(
                chunk_id=str(raw.get("chunk_id", "")),
                subject=_normalize_name(str(raw.get("subject", ""))),
                object=_normalize_name(str(raw.get("object", ""))),
                relation_type=relation_type,
                confidence=_safe_float(raw.get("confidence"), 0.5),
                evidence=_optional_str(raw.get("evidence")),
                model_id=str(config.rag_ner_model),
            )
        )

    return GraphExtractionResult(
        entities=entities,
        relations=relations,
        model_id=str(config.rag_ner_model),
    )


def _safe_json_loads(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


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
    (re.compile(r"\b([A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|of|and|&|in|at|for)\s*)+[A-Z][a-z]+)\b"), "ORGANIZATION"),
    (re.compile(r"\b((?:[A-Z][a-z]*\.?\s*)+(?:Corp|Inc|LLC|Ltd|GmbH|S\.A\.|BV|PLC|Group|Company|Co\.))\b"), "ORGANIZATION"),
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


async def _insert_candidate_facts(
    conn: asyncpg.Connection,
    relations: list[RelationExtraction],
    chunk_lookup: dict[str, ChildChunk],
    tenant_id: str,
    document_id: UUID,
    *,
    extractor_id: str = "entity-relation-extractor",
    model_id: str = "",
    provider: str = "openai",
    fallback_used: bool = False,
) -> int:
    """Insert extracted relations as candidate facts into rag_candidate_facts."""
    count = 0
    for rel in relations:
        chunk = chunk_lookup.get(rel.chunk_id)
        if chunk is None:
            raise ValueError(
                f"missing source chunk provenance for relation (chunk_id={rel.chunk_id})"
            )
        canonical_subject = canonicalize_fact_term(rel.subject)
        canonical_object = canonicalize_fact_term(rel.object)
        fact_id = stable_candidate_fact_id(
            tenant_id=tenant_id,
            subject=rel.subject,
            predicate=rel.relation_type,
            object_value=rel.object,
            chunk_id=rel.chunk_id,
        )
        await conn.execute(
            """
            INSERT INTO rag_candidate_facts (
                fact_id, tenant_id, document_id, chunk_id, subject, predicate, object_value,
                confidence, extractor_id, model_id, provider, canonical_subject,
                canonical_predicate, canonical_object, status, metadata
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, 'candidate_pending', $15)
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
            json.dumps({
                "fallback": fallback_used,
                "provider": provider,
                "extractor_id": extractor_id,
                "extraction_method": extractor_id,
                "model_id": model_id or rel.model_id,
                "confidence": rel.confidence,
                "evidence": rel.evidence,
                "chunk_id": rel.chunk_id,
                **(rel.metadata or {}),
            }),
        )
        count += 1
    return count


async def _upsert_entities(
    conn: asyncpg.Connection,
    entities: list[EntityExtraction],
    tenant_id: str,
    document_id: UUID,
    *,
    result: GraphExtractionResult | None = None,
) -> dict[str, UUID]:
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
            json.dumps({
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
            }),
        )
        entity_id_map[entity.canonical_name] = row["id"]

    return entity_id_map


async def _insert_mentions(
    conn: asyncpg.Connection,
    entities: list[EntityExtraction],
    chunk_lookup: dict[str, ChildChunk],
    entity_id_map: dict[str, UUID],
    document_id: UUID,
) -> int:
    count = 0
    for entity in entities:
        chunk = chunk_lookup.get(entity.chunk_id)
        if not chunk:
            continue
        entity_id = entity_id_map.get(entity.canonical_name)
        if not entity_id:
            continue
        await conn.execute(
            """
            INSERT INTO rag_entity_mentions (
                id, entity_id, parent_chunk_id, child_chunk_id, document_id,
                mention_text, confidence, char_start, char_end
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            uuid4(),
            entity_id,
            chunk.parent_id,
            chunk.id,
            document_id,
            entity.mention_text or entity.name,
            entity.confidence,
            None,
            None,
        )
        count += 1
    return count


async def _insert_relations(
    conn: asyncpg.Connection,
    relations: list[RelationExtraction],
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
            None,
            {"evidence": relation.evidence} if relation.evidence else {},
        )
        count += 1
    return count
