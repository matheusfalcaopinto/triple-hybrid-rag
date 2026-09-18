"""
Triple-Hybrid-RAG Data Types

Shared data classes and types used throughout the library.
"""

from __future__ import annotations

import hashlib
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit
from uuid import UUID, uuid4

# ═══════════════════════════════════════════════════════════════════════════════
# ENUMS
# ═══════════════════════════════════════════════════════════════════════════════


class FileType(Enum):
    """Supported file types for ingestion."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    CSV = "csv"
    XLSX = "xlsx"
    JSON = "json"
    JSONL = "jsonl"
    LOG = "log"
    IMAGE = "image"
    UNKNOWN = "unknown"


class Modality(Enum):
    """Content modality types."""

    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    MIXED = "mixed"


class EntityType(Enum):
    """Entity types for knowledge graph."""

    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    PRODUCT = "PRODUCT"
    CLAUSE = "CLAUSE"
    DATE = "DATE"
    MONEY = "MONEY"
    PERCENTAGE = "PERCENTAGE"
    LOCATION = "LOCATION"
    TECHNICAL_TERM = "TECHNICAL_TERM"
    REGULATION = "REGULATION"
    EVENT = "EVENT"
    CONCEPT = "CONCEPT"
    RESOURCE = "RESOURCE"


class RelationType(Enum):
    """Relation types for knowledge graph edges."""

    WORKS_FOR = "WORKS_FOR"
    LOCATED_IN = "LOCATED_IN"
    PART_OF = "PART_OF"
    RELATED_TO = "RELATED_TO"
    MENTIONS = "MENTIONS"
    DEFINES = "DEFINES"
    REFERENCES = "REFERENCES"
    DEPENDS_ON = "DEPENDS_ON"
    CREATED_BY = "CREATED_BY"
    OWNED_BY = "OWNED_BY"


class IngestionStatus(Enum):
    """Document ingestion status."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SearchChannel(Enum):
    """Retrieval search channels."""

    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    GRAPH = "graph"


class SourceKind(Enum):
    """Canonical source kinds used by document identity contracts."""

    URL = "url"
    FILE = "file"
    FEED = "feed"
    TEXT = "text"


# ═══════════════════════════════════════════════════════════════════════════════
# DOCUMENT IDENTITY TYPES
# ═══════════════════════════════════════════════════════════════════════════════


IDENTITY_CONTRACT_VERSION = "identity/v1"
CHUNKER_CONTRACT_VERSION = "chunker/v1"
_TRACKING_QUERY_PREFIXES = ("utm_",)
_TRACKING_QUERY_KEYS = {"fbclid", "gclid", "dclid", "mc_cid", "mc_eid"}


@dataclass(frozen=True)
class StableId:
    """UUID plus the canonical string/hash material that produced it."""

    value: UUID
    canonical: str
    sha256_content_hash: str = ""

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class DocumentIdentity:
    """Stable document/source identity pair for a tenant-scoped artifact."""

    document_id: StableId
    source_id: StableId
    tenant_id: str
    source_kind: SourceKind
    sha256_content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IdentityConflict:
    """Same document content observed through two different canonical sources."""

    document_id: StableId
    existing_source_id: StableId
    incoming_source_id: StableId


def resolve_identity(
    source: str | Any,
    *,
    sha256_content_hash: str,
    tenant_id: str = "default",
    source_kind: SourceKind | str = SourceKind.TEXT,
    feed_guid: str | None = None,
    feed_url: str | None = None,
    feed_title: str | None = None,
) -> DocumentIdentity:
    """Resolve stable tenant-scoped document and source IDs."""

    kind = _coerce_source_kind(source_kind)
    canonical_source = _canonicalize_source(
        source,
        kind,
        feed_guid=feed_guid,
        feed_url=feed_url,
        feed_title=feed_title,
    )
    document_key = f"{tenant_id}:{sha256_content_hash}"
    source_key = f"{tenant_id}:{kind.value}:{canonical_source}"
    return DocumentIdentity(
        document_id=StableId(_uuid_from_key(document_key), document_key, sha256_content_hash),
        source_id=StableId(_uuid_from_key(source_key), canonical_source),
        tenant_id=tenant_id,
        source_kind=kind,
        sha256_content_hash=sha256_content_hash,
        metadata={
            "identity_contract": IDENTITY_CONTRACT_VERSION,
            "canonical_source": canonical_source,
            "source_kind": kind.value,
        },
    )


def identity_conflict(
    existing: DocumentIdentity, incoming: DocumentIdentity
) -> IdentityConflict | None:
    """Return a conflict when same content has different canonical sources."""

    if existing.document_id != incoming.document_id:
        return None
    if existing.source_id == incoming.source_id:
        return None
    return IdentityConflict(
        document_id=existing.document_id,
        existing_source_id=existing.source_id,
        incoming_source_id=incoming.source_id,
    )


def resolve_chunk_id(
    *,
    document_id: UUID,
    index_in_document: int,
    text: str,
    parent_index: int | None = None,
    index_in_parent: int | None = None,
    content_hash: str | None = None,
) -> StableId:
    """Resolve a stable chunk UUID from document, position, and content."""

    content_hash = content_hash or hashlib.sha256(text.encode("utf-8")).hexdigest()
    parts = [str(document_id), str(index_in_document), content_hash]
    if parent_index is not None:
        parts.append(str(parent_index))
    if index_in_parent is not None:
        parts.append(str(index_in_parent))
    canonical = ":".join(parts)
    return StableId(_uuid_from_key(canonical), canonical, content_hash)


def resolve_chunk_occurrence_id(
    *,
    document_id: UUID,
    chunk_id: UUID,
    index_in_document: int,
    text: str,
    parent_id: UUID | None = None,
    index_in_parent: int | None = None,
    chunker_version: str = CHUNKER_CONTRACT_VERSION,
) -> StableId:
    """Resolve a stable occurrence UUID without changing shared content identity."""

    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    parts = [str(document_id), str(index_in_document), content_hash, chunker_version]
    if parent_id is not None:
        parts.append(str(parent_id))
    if index_in_parent is not None:
        parts.append(str(index_in_parent))
    parts.append(str(chunk_id))
    canonical = ":".join(parts)
    return StableId(_uuid_from_key(canonical), canonical, content_hash)


def _coerce_source_kind(source_kind: SourceKind | str) -> SourceKind:
    if isinstance(source_kind, SourceKind):
        return source_kind
    return SourceKind(str(source_kind).lower())


def _canonicalize_source(
    source: str | Any,
    kind: SourceKind,
    *,
    feed_guid: str | None,
    feed_url: str | None,
    feed_title: str | None,
) -> str:
    source_text = str(source)
    if kind == SourceKind.URL:
        return _canonicalize_url(source_text)
    if kind == SourceKind.FILE:
        resolver = getattr(source, "resolve", None)
        if callable(resolver):
            return str(resolver())

        from pathlib import Path

        return str(Path(source_text).resolve())
    if kind == SourceKind.FEED:
        feed_name = source_text.strip()
        if feed_guid and feed_guid.strip():
            return f"feed:{feed_name}:guid:{feed_guid.strip()}"
        if feed_url and feed_url.strip():
            return f"feed:{feed_name}:url:{_canonicalize_url(feed_url)}"
        if feed_title and feed_title.strip():
            return f"feed:{feed_name}:title:{feed_title.strip()}"
        return f"feed:{feed_name}"
    return source_text.strip()


def _canonicalize_url(url: str) -> str:
    split = urlsplit(url.strip())
    scheme = (split.scheme or "https").lower()
    host = (split.hostname or "").lower()
    port = split.port
    netloc = host
    if port and not ((scheme == "https" and port == 443) or (scheme == "http" and port == 80)):
        netloc = f"{host}:{port}"
    raw_path = unquote(split.path or "/")
    normalized_path = posixpath.normpath(raw_path)
    if normalized_path == ".":
        normalized_path = "/"
    path = quote(normalized_path, safe="/:@")
    query_items = [
        (key, value)
        for key, value in parse_qsl(split.query, keep_blank_values=True)
        if key.lower() not in _TRACKING_QUERY_KEYS
        and not key.lower().startswith(_TRACKING_QUERY_PREFIXES)
    ]
    query = urlencode(sorted(query_items), doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def _uuid_from_key(key: str) -> UUID:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return UUID(bytes=digest[:16], version=5)


# ═══════════════════════════════════════════════════════════════════════════════
# DOCUMENT TYPES
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class Document:
    """
    A document in the RAG system.

    Represents a source document that has been or will be ingested.
    """

    id: UUID = field(default_factory=uuid4)
    tenant_id: str = ""  # Multi-tenancy support
    file_path: str = ""
    file_name: str = ""
    file_hash: str = ""  # SHA-256 for deduplication
    file_type: FileType = FileType.UNKNOWN
    mime_type: str = ""
    collection: str = "general"
    title: str | None = None
    tags: list[str] = field(default_factory=list)
    ingestion_status: IngestionStatus = IngestionStatus.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    error_message: str | None = None


@dataclass
class PageContent:
    """Content extracted from a single page or section of a document."""

    page_number: int
    text: str
    has_images: bool = False
    image_data: bytes | None = None  # Raw image bytes for OCR/embedding
    tables: list[str] = field(default_factory=list)  # Markdown tables
    is_scanned: bool = False  # True if page appears to be scanned/image-only
    ocr_confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    """Result of loading a document from file."""

    file_path: str
    file_type: FileType
    file_hash: str
    pages: list[PageContent]
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# CHUNK TYPES
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class ParentChunk:
    """
    A parent chunk in the hierarchical chunking system.

    Parent chunks provide context (800-1000 tokens) and contain
    multiple child chunks. They store metadata like page numbers,
    section headings, and OCR confidence.
    """

    id: UUID = field(default_factory=uuid4)
    document_id: UUID = field(default_factory=uuid4)
    tenant_id: str = ""
    index_in_document: int = 0
    text: str = ""
    token_count: int = 0
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str | None = None
    ocr_confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    # Child chunks (populated during retrieval)
    children: list[ChildChunk] = field(default_factory=list)


@dataclass
class ChildChunk:
    """
    A child chunk in the hierarchical chunking system.

    Child chunks are the retrieval units (~200 tokens). They have
    embeddings for vector search and are linked to parent chunks
    for context expansion.
    """

    id: UUID = field(default_factory=uuid4)
    occurrence_id: UUID | None = None
    parent_id: UUID = field(default_factory=uuid4)
    document_id: UUID = field(default_factory=uuid4)
    tenant_id: str = ""
    index_in_parent: int = 0
    text: str = ""
    token_count: int = 0
    start_char_offset: int | None = None
    end_char_offset: int | None = None
    page: int | None = None
    modality: Modality = Modality.TEXT
    content_hash: str = ""  # For deduplication

    # Embeddings
    embedding: list[float] | None = None  # Text embedding (1024d)
    image_embedding: list[float] | None = None  # Image embedding (1024d)
    image_data: bytes | None = None  # Raw image for multimodal

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    # Parent reference (populated during retrieval)
    parent: ParentChunk | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# ENTITY TYPES (Knowledge Graph)
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class Entity:
    """
    An entity in the knowledge graph.

    Entities are nodes extracted from documents using NER.
    """

    id: UUID = field(default_factory=uuid4)
    tenant_id: str = ""
    document_id: UUID | None = None
    entity_type: EntityType = EntityType.CONCEPT
    name: str = ""
    canonical_name: str = ""  # Normalized name for deduplication
    description: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    # Mentions (populated during retrieval)
    mentions: list[EntityMention] = field(default_factory=list)


@dataclass
class EntityMention:
    """
    A mention of an entity in a chunk.

    Links entities to the chunks where they appear.
    """

    id: UUID = field(default_factory=uuid4)
    tenant_id: str = ""
    entity_id: UUID = field(default_factory=uuid4)
    parent_chunk_id: UUID | None = None
    child_chunk_id: UUID | None = None
    document_id: UUID | None = None
    mention_text: str = ""
    confidence: float = 1.0
    char_start: int | None = None
    char_end: int | None = None
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Relation:
    """
    A relation (edge) in the knowledge graph.

    Relations connect two entities with a typed relationship.
    """

    id: UUID = field(default_factory=uuid4)
    tenant_id: str = ""
    document_id: UUID | None = None
    relation_type: RelationType = RelationType.RELATED_TO
    subject_entity_id: UUID = field(default_factory=uuid4)
    object_entity_id: UUID = field(default_factory=uuid4)
    confidence: float = 1.0
    source_parent_id: UUID | None = None  # Parent chunk where relation was found
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    # Populated during retrieval
    subject_entity: Entity | None = None
    object_entity: Entity | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# SEARCH & RETRIEVAL TYPES
# ═══════════════════════════════════════════════════════════════════════════════


_SEARCH_RESULT_PARENT_ID_OMITTED = UUID("00000000-0000-4000-8000-000000000518")


@dataclass
class SearchResult:
    """
    A single search result from any channel.

    Contains the chunk and scoring information.
    """

    chunk_id: UUID = field(default_factory=uuid4)
    occurrence_id: UUID | None = None
    parent_id: UUID = field(default_factory=lambda: _SEARCH_RESULT_PARENT_ID_OMITTED)
    document_id: UUID = field(default_factory=uuid4)
    text: str = ""
    page: int | None = None
    modality: Modality = Modality.TEXT

    # Scores from different channels
    lexical_score: float = 0.0
    semantic_score: float = 0.0
    graph_score: float = 0.0

    # Combined scores
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0

    # Source channel
    source_channel: SearchChannel = SearchChannel.SEMANTIC

    # Additional context
    title: str | None = None
    collection: str | None = None
    is_table: bool = False
    table_context: str | None = None
    alt_text: str | None = None
    image_data: bytes | None = None

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    # Parent chunk for context expansion
    parent_chunk: ParentChunk | None = None

    def __post_init__(self) -> None:
        parent_id_was_omitted = self.parent_id is _SEARCH_RESULT_PARENT_ID_OMITTED
        object.__setattr__(self, "_parent_id_explicit", not parent_id_was_omitted)
        if parent_id_was_omitted:
            generated_parent_id = uuid4()
            object.__setattr__(self, "parent_id", generated_parent_id)
            object.__setattr__(self, "_parent_id_generated_default", generated_parent_id)
        else:
            object.__setattr__(self, "_parent_id_generated_default", None)


@dataclass
class QueryPlan:
    """
    Query plan from the GPT query planner.

    Contains decomposed query components for each search channel.
    """

    original_query: str = ""

    # Lexical channel
    keywords: list[str] = field(default_factory=list)
    lexical_top_k: int = 50

    # Semantic channel
    semantic_query_text: str = ""
    semantic_top_k: int = 100

    # Graph channel
    cypher_query: str | None = None
    graph_top_k: int = 50
    requires_graph: bool = False

    # Channel weights (can override defaults)
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "lexical": 0.7,
            "semantic": 0.8,
            "graph": 1.0,
        }
    )

    # Detected query intent
    intent: str = "general"  # factual, procedural, comparative, entity_lookup, relational


@dataclass
class RetrievalResult:
    """
    Final result of the retrieval pipeline.

    Contains ranked results after fusion and reranking.
    """

    query: str = ""
    query_plan: QueryPlan | None = None
    results: list[SearchResult] = field(default_factory=list)

    # Channel-specific results (before fusion)
    lexical_results: list[SearchResult] = field(default_factory=list)
    semantic_results: list[SearchResult] = field(default_factory=list)
    graph_results: list[SearchResult] = field(default_factory=list)

    # Timing information
    total_duration_ms: float = 0.0
    lexical_duration_ms: float = 0.0
    semantic_duration_ms: float = 0.0
    graph_duration_ms: float = 0.0
    fusion_duration_ms: float = 0.0
    rerank_duration_ms: float = 0.0

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def top_result(self) -> SearchResult | None:
        """Get the top result."""
        return self.results[0] if self.results else None

    @property
    def context_text(self) -> str:
        """Get concatenated text from all results for LLM context."""
        return "\n\n---\n\n".join(r.text for r in self.results)


# ═══════════════════════════════════════════════════════════════════════════════
# OCR TYPES
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class OCRResult:
    """Result of OCR processing."""

    text: str = ""
    confidence: float = 0.0
    has_tables: bool = False
    tables: list[str] = field(default_factory=list)
    mode_used: str = ""
    error: str | None = None
    retry_count: int = 0

    # Gundam Tiling metadata
    tiles_processed: int = 0
    tile_confidences: list[float] = field(default_factory=list)

    metadata: dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
# INGESTION TYPES
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class IngestionResult:
    """Result of document ingestion."""

    document_id: UUID = field(default_factory=uuid4)
    success: bool = False
    parent_chunks_created: int = 0
    child_chunks_created: int = 0
    entities_extracted: int = 0
    relations_extracted: int = 0
    duration_ms: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TripleProvenance:
    """
    Provenance metadata for graph entities and relations.

    Tracks the source document, chunk, extraction method, and evidence
    for any triples (entity-relation-entity) in the knowledge graph.
    """

    source: str = ""
    confidence: float = 1.0
    extraction_method: str = ""
    document_id: str = ""
    chunk_id: str = ""
    occurrence_id: str = ""
    extractor_id: str = ""
    model_id: str = ""
    provider: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_metadata(
        cls, metadata: Mapping[str, Any], *, default_confidence: float | None = None
    ) -> TripleProvenance:
        """Build a TripleProvenance from a metadata dict, with fallback confidence."""
        return cls(
            source=str(metadata.get("source", "")),
            confidence=default_confidence
            if default_confidence is not None
            else float(metadata.get("confidence", 1.0)),
            extraction_method=str(metadata.get("extraction_method", "")),
            document_id=str(metadata.get("document_id", "")),
            chunk_id=str(metadata.get("chunk_id", "")),
            occurrence_id=str(metadata.get("occurrence_id", "")),
            extractor_id=str(metadata.get("extractor_id", "")),
            model_id=str(metadata.get("model_id", "")),
            provider=str(metadata.get("provider", "")),
            evidence_ids=list(metadata.get("evidence_ids", []) or []),
            metadata=dict(metadata.get("metadata", {}) or {}),
        )

    def to_metadata(self) -> dict[str, Any]:
        """Serialize this provenance to a plain dict for storage."""
        return {
            "source": self.source,
            "confidence": self.confidence,
            "extraction_method": self.extraction_method,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "occurrence_id": self.occurrence_id,
            "extractor_id": self.extractor_id,
            "model_id": self.model_id,
            "provider": self.provider,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass
class ExtractionResult:
    """Result of entity extraction."""

    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    mentions: list[EntityMention] = field(default_factory=list)
    duration_ms: float = 0.0
    error: str | None = None
