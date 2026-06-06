"""Durable ontology suggestion storage contracts."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


class OntologySuggestionLabelKind(str, Enum):
    """Allowed ontology label families."""

    ENTITY = "entity"
    RELATION = "relation"


class OntologySuggestionSource(str, Enum):
    """Allowed suggestion sources."""

    LLM = "llm"
    HEURISTIC = "heuristic"
    MANUAL = "manual"


class OntologySuggestionStatus(str, Enum):
    """Allowed review statuses for ontology suggestions."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True)
class OntologySuggestion:
    """One durable ontology label suggestion.

    Each suggestion carries a confidence score, entity type (label_kind),
    and domain for grouping related suggestions together.
    """

    id: UUID
    tenant_id: str
    label: str
    label_kind: OntologySuggestionLabelKind
    normalized_label: str
    definition: str | None = None
    examples: list[Any] = field(default_factory=list)
    confidence: float = 0.0
    status: OntologySuggestionStatus = OntologySuggestionStatus.PENDING
    source: OntologySuggestionSource = OntologySuggestionSource.HEURISTIC
    source_chunk_id: str | None = None
    ontology_version: str = "v1"
    metadata: dict[str, Any] = field(default_factory=dict)
    domain: str = "general"
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def entity_type(self) -> str:
        """Return the entity type as a plain string (alias for label_kind.value)."""
        return self.label_kind.value


class AsyncDBOntologySuggestionRepository:
    """Async DB repository for tenant-scoped ontology suggestions."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def create_suggestion(
        self,
        *,
        tenant_id: str,
        label: str,
        label_kind: OntologySuggestionLabelKind | str,
        definition: str | None = None,
        examples: Sequence[Any] | None = None,
        confidence: float = 0.0,
        source: OntologySuggestionSource | str = OntologySuggestionSource.HEURISTIC,
        source_chunk_id: str | None = None,
        ontology_version: str = "v1",
        metadata: Mapping[str, Any] | None = None,
        suggestion_id: UUID | None = None,
        domain: str = "general",
    ) -> OntologySuggestion:
        """Create or update one pending suggestion by tenant/kind/normalized label."""

        kind = OntologySuggestionLabelKind(label_kind)
        suggestion_source = OntologySuggestionSource(source)
        normalized_label = normalize_ontology_label(label)
        suggestion_metadata = _with_audit_metadata(
            metadata or {},
            from_status=None,
            to_status=OntologySuggestionStatus.PENDING,
            actor=str((metadata or {}).get("actor", suggestion_source.value)),
            reason="created_or_upserted",
        )
        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO rag_ontology_suggestions (
                    id, tenant_id, label, label_kind, normalized_label, definition,
                    examples, confidence, status, source, source_chunk_id,
                    ontology_version, metadata, domain, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $10, $11, $12,
                          $13::jsonb, $14, TIMEZONE('utc', NOW()))
                ON CONFLICT (tenant_id, label_kind, normalized_label) DO UPDATE SET
                    label = EXCLUDED.label,
                    definition = COALESCE(EXCLUDED.definition, rag_ontology_suggestions.definition),
                    examples = EXCLUDED.examples,
                    confidence = GREATEST(rag_ontology_suggestions.confidence, EXCLUDED.confidence),
                    source = EXCLUDED.source,
                    source_chunk_id = COALESCE(EXCLUDED.source_chunk_id, rag_ontology_suggestions.source_chunk_id),
                    ontology_version = EXCLUDED.ontology_version,
                    metadata = rag_ontology_suggestions.metadata || EXCLUDED.metadata,
                    domain = EXCLUDED.domain,
                    updated_at = EXCLUDED.updated_at
                RETURNING id, tenant_id, label, label_kind, normalized_label, definition,
                          examples, confidence, status, source, source_chunk_id,
                          ontology_version, metadata, domain, created_at, updated_at
                """,
                suggestion_id or uuid4(),
                tenant_id,
                label,
                kind.value,
                normalized_label,
                definition,
                json.dumps(list(examples or [])),
                confidence,
                OntologySuggestionStatus.PENDING.value,
                suggestion_source.value,
                source_chunk_id,
                ontology_version,
                json.dumps(suggestion_metadata),
                domain,
            )
        return _suggestion_from_row(row)

    async def get_suggestion(
        self, tenant_id: str, suggestion_id: UUID | str
    ) -> OntologySuggestion | None:
        """Read one suggestion by tenant and id."""

        async with _acquire_connection(self.pool) as conn:
            row = await conn.fetchrow(
                _select_suggestions_sql("WHERE tenant_id = $1 AND id = $2"),
                tenant_id,
                suggestion_id,
            )
        return _suggestion_from_row(row) if row is not None else None

    async def list_suggestions(
        self,
        tenant_id: str,
        *,
        status: OntologySuggestionStatus | str | None = None,
    ) -> list[OntologySuggestion]:
        """List suggestions for one tenant, optionally filtered by status."""

        args: list[Any] = [tenant_id]
        where = "WHERE tenant_id = $1"
        if status is not None:
            args.append(OntologySuggestionStatus(status).value)
            where += f" AND status = ${len(args)}"
        async with _acquire_connection(self.pool) as conn:
            rows = await conn.fetch(
                _select_suggestions_sql(where) + " ORDER BY updated_at DESC, label ASC",
                *args,
            )
        return [_suggestion_from_row(row) for row in rows]

    async def update_status(
        self,
        *,
        tenant_id: str,
        suggestion_id: UUID | str,
        status: OntologySuggestionStatus | str,
        actor: str,
        reason: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> OntologySuggestion | None:
        """Update review status and append transition audit metadata."""

        next_status = OntologySuggestionStatus(status)
        async with _acquire_connection(self.pool) as conn:
            existing = await conn.fetchrow(
                """
                SELECT status, metadata
                FROM rag_ontology_suggestions
                WHERE tenant_id = $1 AND id = $2
                """,
                tenant_id,
                suggestion_id,
            )
            if existing is None:
                return None
            previous_status = OntologySuggestionStatus(str(existing["status"]))
            next_metadata = _with_audit_metadata(
                _json_object(existing["metadata"]) | dict(metadata or {}),
                from_status=previous_status,
                to_status=next_status,
                actor=actor,
                reason=reason,
            )
            row = await conn.fetchrow(
                """
                UPDATE rag_ontology_suggestions
                SET status = $3,
                    metadata = $4::jsonb,
                    updated_at = TIMEZONE('utc', NOW())
                WHERE tenant_id = $1 AND id = $2
                RETURNING id, tenant_id, label, label_kind, normalized_label, definition,
                          examples, confidence, status, source, source_chunk_id,
                          ontology_version, metadata, domain, created_at, updated_at
                """,
                tenant_id,
                suggestion_id,
                next_status.value,
                json.dumps(next_metadata),
            )
        return _suggestion_from_row(row) if row is not None else None


def normalize_ontology_label(label: str) -> str:
    """Normalize labels for deterministic duplicate detection."""

    normalized = re.sub(r"\s+", "_", label.strip().lower())
    normalized = re.sub(r"[^a-z0-9_:-]", "", normalized)
    if not normalized:
        raise ValueError(
            "ontology suggestion label must contain at least one alphanumeric character"
        )
    return normalized


# ── Confidence scoring ────────────────────────────────────────────────────


def compute_suggestion_confidence(
    source: OntologySuggestionSource | str,
    frequency: int = 1,
) -> float:
    """Compute a confidence score for an ontology suggestion.

    Base confidence is determined by the suggestion source:
    - LLM: 0.75 (knowledge-derived)
    - Heuristic: 0.50 (pattern-matched)
    - Manual: 0.95 (human-defined)

    Confidence is then modulated by frequency (number of occurrences):
    frequency=1 → no boost, frequency>=5 → +0.15 cap.

    Returns a float clamped to [0.0, 1.0].
    """
    source_enum = OntologySuggestionSource(source) if isinstance(source, str) else source
    base: float = {
        OntologySuggestionSource.LLM: 0.75,
        OntologySuggestionSource.HEURISTIC: 0.50,
        OntologySuggestionSource.MANUAL: 0.95,
    }.get(source_enum, 0.5)

    freq_boost = min((frequency - 1) * 0.03, 0.15) if frequency > 1 else 0.0
    return min(base + freq_boost, 1.0)


# ── Entity type validation ────────────────────────────────────────────────


def validate_entity_type(label_kind: OntologySuggestionLabelKind | str) -> bool:
    """Return True if *label_kind* is a recognised entity type."""
    if isinstance(label_kind, OntologySuggestionLabelKind):
        return True
    try:
        OntologySuggestionLabelKind(label_kind)
        return True
    except ValueError:
        return False


# ── Domain inferral ───────────────────────────────────────────────────────


# Keyword → domain mappings used by infer_domain().
_DOMAIN_KEYWORDS: dict[str, str] = {
    # Materials / manufacturing
    "material": "manufacturing",
    "product": "manufacturing",
    "component": "manufacturing",
    "assembly": "manufacturing",
    "supplier": "supply_chain",
    "inventory": "supply_chain",
    "logistics": "supply_chain",
    # Users / access
    "user": "user_management",
    "account": "user_management",
    "permission": "user_management",
    "role": "user_management",
    # Finance
    "invoice": "finance",
    "payment": "finance",
    "budget": "finance",
    "revenue": "finance",
    # Data / content
    "document": "content_management",
    "article": "content_management",
    "content": "content_management",
    "metadata": "content_management",
    # Compliance
    "policy": "compliance",
    "regulation": "compliance",
    "audit": "compliance",
    "consent": "compliance",
}


def infer_domain(
    label: str,
    definition: str | None = None,
) -> str:
    """Infer a domain string from a suggestion's label and optional definition.

    Checks the label (lowercased) against known keyword mappings.
    Falls back to scanning the definition if no keyword matched in the label.
    Returns ``"general"`` when no domain can be inferred.
    """
    label_lower = label.strip().lower()
    for keyword, domain in _DOMAIN_KEYWORDS.items():
        if keyword in label_lower:
            return domain
    if definition:
        def_lower = definition.lower()
        for keyword, domain in _DOMAIN_KEYWORDS.items():
            if keyword in def_lower:
                return domain
    return "general"


# ── Domain grouping ───────────────────────────────────────────────────────


def group_suggestions_by_domain(
    suggestions: Sequence[OntologySuggestion],
) -> dict[str, list[OntologySuggestion]]:
    """Group a sequence of suggestions by their *domain* field.

    Returns an ``OrderedDict``-like dict (preserving insertion order) mapping
    each domain to the list of suggestions belonging to it.
    """
    groups: dict[str, list[OntologySuggestion]] = defaultdict(list)
    for suggestion in suggestions:
        groups[suggestion.domain].append(suggestion)
    return dict(groups)


# ── SQL helpers ───────────────────────────────────────────────────────────


def _select_suggestions_sql(where_clause: str) -> str:
    return f"""
        SELECT id, tenant_id, label, label_kind, normalized_label, definition,
               examples, confidence, status, source, source_chunk_id,
               ontology_version, metadata, domain, created_at, updated_at
        FROM rag_ontology_suggestions
        {where_clause}
    """


def _suggestion_from_row(row: Mapping[str, Any]) -> OntologySuggestion:
    return OntologySuggestion(
        id=UUID(str(row["id"])),
        tenant_id=str(row["tenant_id"]),
        label=str(row["label"]),
        label_kind=OntologySuggestionLabelKind(str(row["label_kind"])),
        normalized_label=str(row["normalized_label"]),
        definition=row["definition"],
        examples=_json_list(row["examples"]),
        confidence=float(row["confidence"]),
        status=OntologySuggestionStatus(str(row["status"])),
        source=OntologySuggestionSource(str(row["source"])),
        source_chunk_id=row["source_chunk_id"],
        ontology_version=str(row["ontology_version"]),
        metadata=_json_object(row["metadata"]),
        domain=str(row.get("domain", "general")),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _with_audit_metadata(
    metadata: Mapping[str, Any],
    *,
    from_status: OntologySuggestionStatus | None,
    to_status: OntologySuggestionStatus,
    actor: str,
    reason: str,
) -> dict[str, Any]:
    next_metadata = dict(metadata)
    transitions = list(next_metadata.get("status_transitions") or [])
    transitions.append(
        {
            "from": from_status.value if from_status is not None else None,
            "to": to_status.value,
            "actor": actor,
            "reason": reason,
            "at": datetime.now(UTC).isoformat(),
        }
    )
    next_metadata["status_transitions"] = transitions
    return next_metadata


def _json_object(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return dict(json.loads(value))
    return dict(value)


def _json_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return list(json.loads(value))
    return list(value)


@asynccontextmanager
async def _acquire_connection(pool: Any) -> AsyncIterator[Any]:
    if hasattr(pool, "acquire"):
        async with pool.acquire() as conn:
            yield conn
        return
    yield pool
