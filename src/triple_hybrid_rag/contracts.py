"""
Core domain contracts for convergence-era RAG components.

This module is intentionally implementation-free. It defines typed artifacts,
evidence/citation round-trip helpers, provider capability metadata, store
protocols, query traces, and policy checks that adapters can implement without
depending on concrete SDKs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:

    class SearchResult(Protocol):
        """Type-only shape matching the existing retrieval result contract."""

        text: str
        lexical_score: float
        semantic_score: float
        graph_score: float
        rrf_score: float
        final_score: float


type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]


class ArtifactKind(str, Enum):
    """Stable artifact owner kinds used by provenance and policy contracts."""

    DOCUMENT = "document"
    PAGE = "page"
    CHUNK = "chunk"
    EMBEDDING = "embedding"
    ENTITY = "entity"
    RELATION = "relation"
    ANSWER = "answer"
    MEMORY = "memory"


class ChunkFamily(str, Enum):
    """Chunk family labels for layout-aware retrieval units."""

    PARENT = "parent"
    CHILD = "child"
    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    FIGURE = "figure"
    FORMULA = "formula"
    IMAGE = "image"
    PAGE_REGION = "page_region"
    OCR_SPAN = "ocr_span"
    SUMMARY = "summary"


class ProviderKind(str, Enum):
    """Provider categories that can be advertised through capabilities."""

    EMBEDDING = "embedding"
    RERANKER = "reranker"
    LLM = "llm"
    OCR = "ocr"
    PARSER = "parser"
    STORE = "store"
    WEB_SEARCH = "web_search"


class PolicyDecision(str, Enum):
    """Outcome of a policy check."""

    ALLOW = "allow"
    DENY = "deny"
    REDACT = "redact"


class TraceStepStatus(str, Enum):
    """Execution status for a query trace step."""

    PLANNED = "planned"
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class MemoryScope(str, Enum):
    """Logical memory namespaces kept separate from corpus graph facts."""

    USER = "user"
    SESSION = "session"
    AGENT = "agent"
    RETRIEVAL_TRACE = "retrieval_trace"
    COMPRESSION = "compression"


class MemoryStatus(str, Enum):
    """Lifecycle states for temporal memory records."""

    ACTIVE = "active"
    TRUSTED = "trusted"
    PENDING_CONFLICT = "pending_conflict"
    DELETED = "deleted"
    EXPIRED = "expired"


class ClaimReviewStatus(str, Enum):
    """Review lifecycle states for extracted claim provenance records."""

    PENDING_REVIEW = "pending_review"
    REVIEW_REQUIRED = "review_required"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"
    CONTRADICTED = "contradicted"
    INVALIDATED = "invalidated"


class ClaimLifecycleStatus(str, Enum):
    """Derived authority lifecycle states for claim chain semantics."""

    ACTIVE = "active"
    DISPUTED = "disputed"
    SUPERSEDED = "superseded"
    INVALIDATED = "invalidated"
    DELETED = "deleted"


class ClaimChainLinkType(str, Enum):
    """Accepted Feature H v1 directed claim-chain link types."""

    SUPERSEDES = "supersedes"
    CONTRADICTS = "contradicts"
    INVALIDATES = "invalidates"


class ClaimChainSourceType(str, Enum):
    """Accepted sources that can author explicit claim-chain links."""

    REVIEW_ACTION = "review_action"
    PROMOTION_CONFLICT = "promotion_conflict"
    MANUAL_IMPORT_METADATA = "manual_import_metadata"
    INVALIDATION_EVENT = "invalidation_event"


_CHAIN_STATUS_BY_LINK_TYPE = {
    ClaimChainLinkType.SUPERSEDES: ClaimLifecycleStatus.SUPERSEDED,
    ClaimChainLinkType.CONTRADICTS: ClaimLifecycleStatus.DISPUTED,
    ClaimChainLinkType.INVALIDATES: ClaimLifecycleStatus.INVALIDATED,
}


def _claim_chain_link_type(value: ClaimChainLinkType | str) -> ClaimChainLinkType:
    if isinstance(value, ClaimChainLinkType):
        return value
    return ClaimChainLinkType(value)


def _claim_lifecycle_status(value: ClaimLifecycleStatus | str) -> ClaimLifecycleStatus:
    if isinstance(value, ClaimLifecycleStatus):
        return value
    return ClaimLifecycleStatus(value)


def _claim_chain_source_type(value: ClaimChainSourceType | str) -> ClaimChainSourceType:
    if isinstance(value, ClaimChainSourceType):
        return value
    return ClaimChainSourceType(value)


def _utc_now() -> datetime:
    """Return a naive UTC timestamp matching existing repository dataclasses."""

    return datetime.utcnow()


def _json_ready(value: object) -> JsonValue:
    """Convert nested contract values into stable JSON-compatible objects."""

    if is_dataclass(value) and not isinstance(value, type):
        return {
            contract_field.name: _json_ready(getattr(value, contract_field.name))
            for contract_field in fields(value)
        }
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_ready(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Value is not JSON serializable: {value!r}")


def _json_object(value: object) -> dict[str, JsonValue]:
    """Convert a contract object to a JSON-compatible mapping."""

    converted = _json_ready(value)
    if not isinstance(converted, dict):
        raise TypeError("Expected contract object to serialize to a JSON object")
    return converted


def _dumps_stable(value: object) -> str:
    """Serialize contract data with stable key ordering for evidence files/tests."""

    return json.dumps(_json_ready(value), sort_keys=True, separators=(",", ":"))


def _parse_datetime(value: str) -> datetime:
    """Parse datetimes emitted by contract JSON helpers."""

    return datetime.fromisoformat(value)


def stable_claim_id(
    *,
    tenant_id: str,
    normalized_claim_text: str,
    source_checksum: str,
    source_span_id: str,
    evidence_ids: Sequence[str],
    extractor_id: str,
    extractor_version: str,
    model_id: str,
    provider: str,
    provider_version: str,
) -> str:
    """Return a deterministic v1 claim id from immutable provenance fields."""

    payload = {
        "contract": "claim-level-provenance/v1",
        "tenant_id": tenant_id,
        "normalized_claim_text": normalized_claim_text,
        "source_checksum": source_checksum,
        "source_span_id": source_span_id,
        "evidence_ids": sorted(str(evidence_id) for evidence_id in evidence_ids),
        "extractor_id": extractor_id,
        "extractor_version": extractor_version,
        "model_id": model_id,
        "provider": provider,
        "provider_version": provider_version,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"claim_v1:sha256:{hashlib.sha256(raw).hexdigest()}"


def canonical_claim_chain_payload(
    *,
    tenant_id: str,
    source_claim_id: str,
    target_claim_id: str,
    link_type: ClaimChainLinkType | str,
    status_effect: ClaimLifecycleStatus | str,
    source_type: ClaimChainSourceType | str,
    source_event_id: str,
    reviewer_subject_id: str | None = None,
    confidence: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, JsonValue]:
    """Return the deterministic v1 payload used for chain idempotency."""

    link_type_value = _claim_chain_link_type(link_type).value
    status_effect_value = _claim_lifecycle_status(status_effect).value
    source_type_value = _claim_chain_source_type(source_type).value
    return {
        "contract": "claim-chain/v1",
        "confidence": confidence,
        "link_type": link_type_value,
        "metadata": _json_ready(dict(metadata or {})),
        "reviewer_subject_id": reviewer_subject_id,
        "source_claim_id": source_claim_id,
        "source_event_id": source_event_id,
        "source_type": source_type_value,
        "status_effect": status_effect_value,
        "target_claim_id": target_claim_id,
        "tenant_id": tenant_id,
    }


def canonical_claim_chain_payload_hash(
    *,
    tenant_id: str,
    source_claim_id: str,
    target_claim_id: str,
    link_type: ClaimChainLinkType | str,
    status_effect: ClaimLifecycleStatus | str,
    source_type: ClaimChainSourceType | str,
    source_event_id: str,
    reviewer_subject_id: str | None = None,
    confidence: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Return the deterministic sha256 hash for a claim-chain payload."""

    payload = canonical_claim_chain_payload(
        tenant_id=tenant_id,
        source_claim_id=source_claim_id,
        target_claim_id=target_claim_id,
        link_type=link_type,
        status_effect=status_effect,
        source_type=source_type,
        source_event_id=source_event_id,
        reviewer_subject_id=reviewer_subject_id,
        confidence=confidence,
        metadata=metadata,
    )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"claim_chain_v1:sha256:{hashlib.sha256(raw).hexdigest()}"


def stable_claim_chain_id(
    *,
    tenant_id: str,
    source_claim_id: str,
    target_claim_id: str,
    link_type: ClaimChainLinkType | str,
    source_event_id: str,
) -> str:
    """Return a deterministic id for one tenant-local source/target chain link."""

    payload = {
        "contract": "claim-chain-id/v1",
        "link_type": _claim_chain_link_type(link_type).value,
        "source_claim_id": source_claim_id,
        "source_event_id": source_event_id,
        "target_claim_id": target_claim_id,
        "tenant_id": tenant_id,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"claim_chain_v1:sha256:{hashlib.sha256(raw).hexdigest()}"


@dataclass(frozen=True)
class PageRange:
    """Inclusive page range for a document-derived artifact."""

    page_start: int
    page_end: int

    def __post_init__(self) -> None:
        if self.page_start < 1:
            raise ValueError("page_start must be one-based")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PageRange:
        """Create a page range from JSON-compatible data."""

        return cls(page_start=int(data["page_start"]), page_end=int(data["page_end"]))


@dataclass(frozen=True)
class SpanOffsets:
    """Optional page and character offsets for a source span."""

    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        if self.page_start is not None and self.page_start < 1:
            raise ValueError("page_start must be one-based when provided")
        if (
            self.page_end is not None
            and self.page_start is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must be greater than or equal to page_start")
        if self.char_start is not None and self.char_start < 0:
            raise ValueError("char_start must be non-negative when provided")
        if (
            self.char_end is not None
            and self.char_start is not None
            and self.char_end < self.char_start
        ):
            raise ValueError("char_end must be greater than or equal to char_start")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpanOffsets:
        """Create span offsets from JSON-compatible data."""

        return cls(
            page_start=data.get("page_start"),
            page_end=data.get("page_end"),
            char_start=data.get("char_start"),
            char_end=data.get("char_end"),
        )


@dataclass(frozen=True)
class DocumentReceipt:
    """System-of-record receipt for an ingested document artifact."""

    document_id: str
    tenant_id: str
    source_uri: str
    checksum: str
    mime_type: str
    language: str
    version: str
    status: str
    access_policy_id: str
    object_ref: str | None = None
    created_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PageArtifact:
    """Page-level parse, OCR, and layout evidence for a document."""

    artifact_id: str
    tenant_id: str
    document_id: str
    page_number: int
    parser: str
    ocr_engine: str
    layout_json: dict[str, Any] = field(default_factory=dict)
    ocr_confidence: float | None = None
    bbox_map: dict[str, Any] = field(default_factory=dict)
    text_ref: str | None = None
    image_ref: str | None = None
    created_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkArtifact:
    """Stable retrieval unit with page, heading, and span ancestry."""

    chunk_id: str
    document_id: str
    tenant_id: str
    page_range: PageRange
    heading_path: list[str]
    family: ChunkFamily
    text: str
    span_offsets: SpanOffsets
    token_count: int
    content_hash: str
    parent_chunk_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbeddingArtifact:
    """Versioned embedding artifact tied to a model and source owner."""

    embedding_id: str
    owner_type: ArtifactKind
    owner_id: str
    tenant_id: str
    model_id: str
    dimensions: int
    normalized: bool
    provider: str
    version: str
    created_at: datetime
    document_id: str | None = None
    chunk_id: str | None = None
    vector: list[float] | None = None
    vector_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id is required for embedding artifacts")
        if self.dimensions <= 0:
            raise ValueError("dimensions must be provided and greater than zero")
        if not self.provider:
            raise ValueError("provider is required for embedding artifacts")
        if not self.version:
            raise ValueError("version is required for embedding artifacts")
        if self.vector is None and self.vector_ref is None:
            raise ValueError("either vector or vector_ref is required")
        if self.vector is not None and len(self.vector) != self.dimensions:
            raise ValueError("vector length must match dimensions")


@dataclass(frozen=True)
class EvidenceLink:
    """Provenance link from an owner object back to a source chunk span."""

    evidence_id: str
    tenant_id: str
    owner_type: ArtifactKind
    owner_id: str
    document_id: str
    chunk_id: str
    span_offsets: SpanOffsets
    weight: float
    extractor_id: str
    model_id: str
    provider: str
    provider_version: str
    citation_label: str
    occurrence_id: str | None = None
    created_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a JSON-compatible representation of this evidence link."""

        return _json_object(self)

    def to_json(self) -> str:
        """Serialize this evidence link to stable JSON."""

        return _dumps_stable(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceLink:
        """Create an evidence link from JSON-compatible data."""

        return cls(
            evidence_id=str(data["evidence_id"]),
            tenant_id=str(data["tenant_id"]),
            owner_type=ArtifactKind(str(data["owner_type"])),
            owner_id=str(data["owner_id"]),
            document_id=str(data["document_id"]),
            chunk_id=str(data["chunk_id"]),
            occurrence_id=str(data["occurrence_id"]) if data.get("occurrence_id") else None,
            span_offsets=SpanOffsets.from_dict(data["span_offsets"]),
            weight=float(data["weight"]),
            extractor_id=str(data["extractor_id"]),
            model_id=str(data["model_id"]),
            provider=str(data["provider"]),
            provider_version=str(data["provider_version"]),
            citation_label=str(data["citation_label"]),
            created_at=_parse_datetime(str(data["created_at"])),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, payload: str) -> EvidenceLink:
        """Deserialize an evidence link from stable JSON."""

        return cls.from_dict(json.loads(payload))


@dataclass(frozen=True)
class Citation:
    """Answer citation with one or more provenance evidence links."""

    citation_id: str
    tenant_id: str
    label: str
    evidence_links: list[EvidenceLink]
    document_id: str
    chunk_id: str
    page_range: PageRange
    quoted_text: str
    title: str | None = None
    source_uri: str | None = None
    occurrence_id: str | None = None
    created_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a JSON-compatible representation of this citation."""

        return _json_object(self)

    def to_json(self) -> str:
        """Serialize this citation to stable JSON."""

        return _dumps_stable(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Citation:
        """Create a citation from JSON-compatible data."""

        return cls(
            citation_id=str(data["citation_id"]),
            tenant_id=str(data["tenant_id"]),
            label=str(data["label"]),
            evidence_links=[EvidenceLink.from_dict(item) for item in data["evidence_links"]],
            document_id=str(data["document_id"]),
            chunk_id=str(data["chunk_id"]),
            occurrence_id=str(data["occurrence_id"]) if data.get("occurrence_id") else None,
            page_range=PageRange.from_dict(data["page_range"]),
            quoted_text=str(data["quoted_text"]),
            title=data.get("title"),
            source_uri=data.get("source_uri"),
            created_at=_parse_datetime(str(data["created_at"])),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, payload: str) -> Citation:
        """Deserialize a citation from stable JSON."""

        return cls.from_dict(json.loads(payload))


@dataclass(frozen=True)
class Claim:
    """First-class claim-level provenance record tied to source evidence."""

    claim_id: str
    tenant_id: str
    claim_text: str
    normalized_claim_text: str
    source_document_id: str
    source_chunk_id: str
    source_span_id: str
    evidence_ids: list[str]
    source_checksum: str
    extractor_id: str
    extractor_version: str
    compiler_model: str
    model_id: str
    provider: str
    provider_version: str
    extraction_strategy: str
    confidence: float
    review_status: ClaimReviewStatus
    supersedes_claim_id: str | None = None
    contradicts_claim_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)
    occurrence_id: str | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a JSON-compatible representation of this claim."""

        return _json_object(self)

    def to_json(self) -> str:
        """Serialize this claim to stable JSON."""

        return _dumps_stable(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Claim:
        """Create a claim from JSON-compatible data."""

        return cls(
            claim_id=str(data["claim_id"]),
            tenant_id=str(data["tenant_id"]),
            claim_text=str(data["claim_text"]),
            normalized_claim_text=str(data["normalized_claim_text"]),
            source_document_id=str(data["source_document_id"]),
            source_chunk_id=str(data["source_chunk_id"]),
            source_span_id=str(data["source_span_id"]),
            occurrence_id=str(data["occurrence_id"]) if data.get("occurrence_id") else None,
            evidence_ids=[str(evidence_id) for evidence_id in data["evidence_ids"]],
            source_checksum=str(data["source_checksum"]),
            extractor_id=str(data["extractor_id"]),
            extractor_version=str(data["extractor_version"]),
            compiler_model=str(data["compiler_model"]),
            model_id=str(data["model_id"]),
            provider=str(data["provider"]),
            provider_version=str(data["provider_version"]),
            extraction_strategy=str(data["extraction_strategy"]),
            confidence=float(data["confidence"]),
            review_status=ClaimReviewStatus(str(data["review_status"])),
            supersedes_claim_id=data.get("supersedes_claim_id"),
            contradicts_claim_id=data.get("contradicts_claim_id"),
            metadata=dict(data.get("metadata", {})),
            created_at=_parse_datetime(str(data["created_at"])),
            updated_at=_parse_datetime(str(data["updated_at"])),
        )

    @classmethod
    def from_json(cls, payload: str) -> Claim:
        """Deserialize a claim from stable JSON."""

        return cls.from_dict(json.loads(payload))


@dataclass(frozen=True)
class ClaimChain:
    """Explicit tenant-local contradiction, supersession, or invalidation link."""

    chain_id: str
    tenant_id: str
    source_claim_id: str
    target_claim_id: str
    link_type: ClaimChainLinkType
    status_effect: ClaimLifecycleStatus
    source_type: ClaimChainSourceType
    source_event_id: str
    reviewer_subject_id: str | None = None
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)
    canonical_payload_hash: str = ""

    def __post_init__(self) -> None:
        if self.source_claim_id == self.target_claim_id:
            raise ValueError("claim chains cannot link a claim to itself")
        expected_effect = _CHAIN_STATUS_BY_LINK_TYPE[self.link_type]
        if self.status_effect is not expected_effect:
            raise ValueError(
                f"{self.link_type.value} chains must use status_effect={expected_effect.value}"
            )
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1 when provided")
        expected_hash = canonical_claim_chain_payload_hash(
            tenant_id=self.tenant_id,
            source_claim_id=self.source_claim_id,
            target_claim_id=self.target_claim_id,
            link_type=self.link_type,
            status_effect=self.status_effect,
            source_type=self.source_type,
            source_event_id=self.source_event_id,
            reviewer_subject_id=self.reviewer_subject_id,
            confidence=self.confidence,
            metadata=self.metadata,
        )
        if not self.canonical_payload_hash:
            object.__setattr__(self, "canonical_payload_hash", expected_hash)
        elif self.canonical_payload_hash != expected_hash:
            raise ValueError("canonical_payload_hash does not match chain payload")

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a JSON-compatible representation of this claim chain."""

        return _json_object(self)

    def to_json(self) -> str:
        """Serialize this claim chain to stable JSON."""

        return _dumps_stable(self)

    @classmethod
    def create(
        cls,
        *,
        tenant_id: str,
        source_claim_id: str,
        target_claim_id: str,
        link_type: ClaimChainLinkType | str,
        source_type: ClaimChainSourceType | str,
        source_event_id: str,
        reviewer_subject_id: str | None = None,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        chain_id: str | None = None,
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
    ) -> ClaimChain:
        """Create a chain with deterministic id, status effect, and payload hash."""

        parsed_link_type = _claim_chain_link_type(link_type)
        status_effect = _CHAIN_STATUS_BY_LINK_TYPE[parsed_link_type]
        stable_id = chain_id or stable_claim_chain_id(
            tenant_id=tenant_id,
            source_claim_id=source_claim_id,
            target_claim_id=target_claim_id,
            link_type=parsed_link_type,
            source_event_id=source_event_id,
        )
        return cls(
            chain_id=stable_id,
            tenant_id=tenant_id,
            source_claim_id=source_claim_id,
            target_claim_id=target_claim_id,
            link_type=parsed_link_type,
            status_effect=status_effect,
            source_type=_claim_chain_source_type(source_type),
            source_event_id=source_event_id,
            reviewer_subject_id=reviewer_subject_id,
            confidence=confidence,
            metadata=dict(metadata or {}),
            created_at=created_at or _utc_now(),
            updated_at=updated_at or _utc_now(),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClaimChain:
        """Create a claim chain from JSON-compatible data."""

        return cls(
            chain_id=str(data["chain_id"]),
            tenant_id=str(data["tenant_id"]),
            source_claim_id=str(data["source_claim_id"]),
            target_claim_id=str(data["target_claim_id"]),
            link_type=ClaimChainLinkType(str(data["link_type"])),
            status_effect=ClaimLifecycleStatus(str(data["status_effect"])),
            source_type=ClaimChainSourceType(str(data["source_type"])),
            source_event_id=str(data["source_event_id"]),
            reviewer_subject_id=data.get("reviewer_subject_id"),
            confidence=data.get("confidence"),
            metadata=dict(data.get("metadata", {})),
            created_at=_parse_datetime(str(data["created_at"])),
            updated_at=_parse_datetime(str(data["updated_at"])),
            canonical_payload_hash=str(data["canonical_payload_hash"]),
        )

    @classmethod
    def from_json(cls, payload: str) -> ClaimChain:
        """Deserialize a claim chain from stable JSON."""

        return cls.from_dict(json.loads(payload))


@dataclass(frozen=True)
class QueryTraceStep:
    """Single step in a query execution trace."""

    step_id: str
    name: str
    status: TraceStepStatus
    provider: str | None = None
    duration_ms: float = 0.0
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class QueryTrace:
    """Trace envelope for retrieval, reranking, and answer generation."""

    trace_id: str
    tenant_id: str
    query: str
    steps: list[QueryTraceStep] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    created_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderCapabilities:
    """Provider capability metadata declared before adapter activation."""

    provider_name: str
    provider_kind: ProviderKind
    version: str
    input_modalities: list[str] = field(default_factory=list)
    output_modalities: list[str] = field(default_factory=list)
    supported_dimensions: list[int] = field(default_factory=list)
    max_batch_size: int | None = None
    supports_batch: bool = False
    supports_streaming: bool = False
    supports_multimodal: bool = False
    requires_network: bool = False
    test_only: bool = False
    scaffold: bool = False
    production_ready: bool = True
    requires_configuration: bool = False
    failure_modes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WebSearchResult:
    """SDK-neutral bounded web-search result record."""

    result_id: str
    title: str
    url: str
    snippet: str
    provider: str
    score: float = 0.0
    tenant_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Return compact context text for retrieval/generation hooks."""

        return f"{self.title}\n{self.snippet}\nSource: {self.url}"

    def to_dict(self) -> dict[str, JsonValue]:
        """Return a JSON-compatible representation of this result."""

        return _json_object(self)


@dataclass(frozen=True)
class MemoryRecord:
    """Tenant- and subject-scoped temporal memory record.

    Memory records are intentionally not corpus graph entities or relations.
    They may represent user, session, agent, retrieval-trace, or compression
    facts and carry conflict/retention metadata without promotion to the
    canonical knowledge graph.
    """

    memory_id: str
    tenant_id: str
    text: str
    evidence_links: list[EvidenceLink] = field(default_factory=list)
    created_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    subject_id: str = ""
    scope: MemoryScope = MemoryScope.USER
    status: MemoryStatus = MemoryStatus.ACTIVE
    fact_key: str | None = None
    fact_value: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    source_trace_id: str | None = None
    confidence: float = 1.0
    updated_at: datetime = field(default_factory=_utc_now)
    expires_at: datetime | None = None
    deleted_at: datetime | None = None
    compression: dict[str, Any] = field(default_factory=dict)
    contradiction: dict[str, Any] = field(default_factory=dict)
    retention: dict[str, Any] = field(default_factory=dict)

    @property
    def is_trusted_context(self) -> bool:
        """Return whether this memory can be reused as trusted context."""

        return self.status in {MemoryStatus.ACTIVE, MemoryStatus.TRUSTED}


@dataclass(frozen=True)
class PolicyCheck:
    """Policy decision contract for tenant/provenance-aware access checks."""

    check_id: str
    tenant_id: str
    resource_type: ArtifactKind
    resource_id: str
    subject: str
    action: str
    decision: PolicyDecision
    constraints: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    evaluated_at: datetime = field(default_factory=_utc_now)


@runtime_checkable
class ProviderProtocol(Protocol):
    """Base protocol for provider adapters."""

    capabilities: ProviderCapabilities

    async def close(self) -> None:
        """Release provider resources."""
        ...


@runtime_checkable
class EmbeddingProviderProtocol(ProviderProtocol, Protocol):
    """Protocol for embedding providers returning versioned artifacts."""

    async def embed(self, texts: Sequence[str], *, tenant_id: str) -> list[EmbeddingArtifact]:
        """Embed texts without exposing a concrete SDK type."""
        ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Protocol for vector stores backed by any implementation."""

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        """Store embedding artifacts."""
        ...

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return existing SearchResult objects for vector retrieval."""
        ...


@runtime_checkable
class LexicalStoreProtocol(Protocol):
    """Protocol for lexical search stores."""

    async def search_text(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return existing SearchResult objects for lexical retrieval."""
        ...


@runtime_checkable
class GraphStoreProtocol(Protocol):
    """Protocol for graph stores and graph-backed retrieval."""

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return existing SearchResult objects for graph retrieval."""
        ...

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        """Return provenance evidence for a graph fact or owner object."""
        ...

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Return a bounded tenant-scoped graph neighborhood."""
        ...

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Return bounded tenant-scoped paths between two graph nodes."""
        ...

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Return tenant-scoped graph edges visible inside a time window."""
        ...


@runtime_checkable
class WebSearchProviderProtocol(ProviderProtocol, Protocol):
    """Protocol for safe, bounded web-search providers."""

    async def search(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 3,
    ) -> list[WebSearchResult]:
        """Return bounded SDK-neutral web-search results."""
        ...


@runtime_checkable
class MemoryStoreProtocol(Protocol):
    """Protocol for tenant-scoped memory stores."""

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Persist a memory record."""
        ...

    async def search_memory(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        subject_id: str | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        include_pending: bool = False,
        include_expired: bool = False,
        filters: Mapping[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """Retrieve trusted tenant-scoped memories unless explicitly widened."""
        ...

    async def export_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
    ) -> list[MemoryRecord]:
        """Export memories for one tenant subject only."""
        ...

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete memories for one tenant subject only."""
        ...

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int:
        """Apply retention policy for one tenant subject only."""
        ...


@runtime_checkable
class ObjectStorageProtocol(Protocol):
    """Protocol for tenant-scoped source-object storage."""

    async def put_object(self, content: bytes, *, tenant_id: str, name: str) -> str:
        """Persist bytes and return a stable object reference."""
        ...

    async def get_object(self, ref: str) -> bytes:
        """Return bytes for an object reference."""
        ...


@runtime_checkable
class PolicyCheckerProtocol(Protocol):
    """Protocol for policy engines that evaluate access decisions."""

    async def evaluate(self, check: PolicyCheck) -> PolicyCheck:
        """Evaluate or enrich a policy check."""
        ...


@runtime_checkable
class QueryTraceSinkProtocol(Protocol):
    """Protocol for trace sinks that record query lineage."""

    async def record_query_trace(self, trace: QueryTrace) -> None:
        """Persist query trace metadata."""
        ...


__all__ = [
    "ArtifactKind",
    "ChunkArtifact",
    "ChunkFamily",
    "Claim",
    "ClaimChain",
    "ClaimChainLinkType",
    "ClaimChainSourceType",
    "ClaimLifecycleStatus",
    "ClaimReviewStatus",
    "Citation",
    "DocumentReceipt",
    "EmbeddingArtifact",
    "EmbeddingProviderProtocol",
    "EvidenceLink",
    "GraphStoreProtocol",
    "LexicalStoreProtocol",
    "MemoryRecord",
    "MemoryScope",
    "MemoryStatus",
    "MemoryStoreProtocol",
    "ObjectStorageProtocol",
    "PageArtifact",
    "PageRange",
    "PolicyCheck",
    "PolicyCheckerProtocol",
    "PolicyDecision",
    "ProviderCapabilities",
    "ProviderKind",
    "ProviderProtocol",
    "QueryTrace",
    "QueryTraceSinkProtocol",
    "QueryTraceStep",
    "SpanOffsets",
    "TraceStepStatus",
    "VectorStoreProtocol",
    "WebSearchProviderProtocol",
    "WebSearchResult",
    "canonical_claim_chain_payload",
    "canonical_claim_chain_payload_hash",
    "stable_claim_chain_id",
    "stable_claim_id",
]
