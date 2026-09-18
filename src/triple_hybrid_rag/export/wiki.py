"""Deterministic wiki exporter over persisted tenant-scoped state."""

from __future__ import annotations

import hashlib
import html
import json
import zipfile
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import asyncpg

from triple_hybrid_rag.code_blast_radius import CodeBlastRadiusTarget, CodeGraphSnapshot
from triple_hybrid_rag.code_graph import (
    CODE_GRAPH_CONFIDENCE,
    CODE_GRAPH_PARSER_ID,
    CODE_GRAPH_PARSER_VERSION,
    CODE_GRAPH_SOURCE,
    CodeEdgeRecord,
    CodeFileRecord,
    CodeModuleRecord,
    CodeSymbolRecord,
)
from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.tenant import (
    TenantContext,
    TenantScopedPool,
    assert_tenant_scope,
    validate_content_role,
)

from .wiki_contract import (
    BUNDLE_SCHEMA_VERSION,
    EXPORT_CONTRACT_NAME,
    GRAPH_CAPS,
    REDACTION_PROFILE,
    ZIP_METADATA,
    ExportObjectKind,
    JsonValue,
    assign_collision_safe_slugs,
    canonical_content_hash,
    canonical_json_bytes,
    canonical_manifest_hash,
    logical_file_path,
    normalize_markdown,
    slugify_export_title,
)

WIKI_EXPORT_SUMMARY_POLICY = "never_generate_during_export"
WIKI_EXPORT_MISSING_SUMMARY_STATUS = "missing"
WIKI_EXPORT_MEDIA_TYPES: Mapping[str, str] = {
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}

WikiExportFormat = Literal["markdown", "json", "zip"]


def exported_file_paths(files: Sequence[WikiLogicalFile], *, format: str) -> tuple[str, ...]:
    """Return the logical paths serialized for the requested export format."""

    if format == "zip" or format == "json":
        return tuple(file.path for file in files)
    if format == "markdown":
        return tuple(
            file.path for file in files if file.path.endswith(".md") or file.path == "manifest.json"
        )
    raise ValueError(f"unsupported wiki export format: {format}")


@dataclass(frozen=True)
class WikiDocumentSnapshot:
    """Persisted document fields used by wiki export."""

    document_id: str
    tenant_id: str
    title: str
    source_checksum: str
    collection: str | None = None
    chunk_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    claim_ids: tuple[str, ...] = ()
    occurrence_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    source_uris: tuple[str, ...] = ()


@dataclass(frozen=True)
class WikiChunkSnapshot:
    """Persisted chunk fields used by wiki export."""

    chunk_id: str
    tenant_id: str
    document_id: str
    text: str
    index_in_document: int = 0
    page: int | None = None
    start_char_offset: int | None = None
    end_char_offset: int | None = None
    occurrence_id: str | None = None


@dataclass(frozen=True)
class WikiEntitySnapshot:
    """Persisted entity fields used by wiki export."""

    entity_id: str
    tenant_id: str
    canonical_name: str
    entity_type: str
    document_ids: tuple[str, ...] = ()
    relation_ids: tuple[str, ...] = ()
    claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class WikiRelationSnapshot:
    """Persisted relation fields used by wiki export."""

    relation_id: str
    tenant_id: str
    relation_type: str
    subject_entity_id: str
    object_entity_id: str
    confidence: float | None = None
    authority: str = "authoritative"
    document_id: str | None = None
    source_parent_id: str | None = None
    chunk_id: str | None = None
    occurrence_ids: tuple[str, ...] = ()
    provenance_status: str = "missing"
    candidate_fact_ids: tuple[str, ...] = ()
    claim_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class WikiEvidenceSnapshot:
    """Persisted evidence-link fields used by wiki export."""

    evidence_id: str
    tenant_id: str
    owner_type: str
    owner_id: str
    document_id: str
    chunk_id: str
    citation_label: str
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    occurrence_id: str | None = None


@dataclass(frozen=True)
class WikiCandidateFactSnapshot:
    """Persisted candidate fact and review fields used by wiki export."""

    fact_id: str
    tenant_id: str
    document_id: str
    owner_id: str
    fact_text: str
    status: str = "candidate_pending"
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    promoted_relation_id: str | None = None


@dataclass(frozen=True)
class WikiClaimSnapshot:
    """Persisted claim fields used by wiki export."""

    claim_id: str
    tenant_id: str
    claim_text: str
    normalized_claim_text: str
    review_status: str
    source_document_id: str
    source_chunk_id: str
    source_span_id: str
    evidence_ids: tuple[str, ...] = ()
    supersedes_claim_id: str | None = None
    contradicts_claim_id: str | None = None
    occurrence_id: str | None = None


@dataclass(frozen=True)
class WikiClaimChainSnapshot:
    """Authoritative persisted claim-chain link used by wiki export."""

    chain_id: str
    tenant_id: str
    source_claim_id: str
    target_claim_id: str
    link_type: str
    status_effect: str
    source_type: str
    source_event_id: str
    reviewer_subject_id: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class WikiCitationSnapshot:
    """Persisted answer citation fields used by wiki export."""

    citation_id: str
    tenant_id: str
    trace_id: str | None
    document_id: str
    chunk_id: str
    label: str
    evidence_ids: tuple[str, ...] = ()
    claim_ids: tuple[str, ...] = ()
    occurrence_id: str | None = None


@dataclass(frozen=True)
class WikiTraceSnapshot:
    """Persisted query trace fields used by wiki export."""

    trace_id: str
    tenant_id: str
    query_hash: str
    redacted_steps: tuple[Mapping[str, JsonValue], ...] = ()
    redacted_metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    claim_ids: tuple[str, ...] = ()
    citation_ids: tuple[str, ...] = ()
    created_at: str = ""


@dataclass(frozen=True)
class WikiEvalGateSnapshot:
    """Persisted eval gate fields used by wiki export."""

    gate_id: str
    tenant_id: str
    name: str
    status: str
    metrics: Mapping[str, JsonValue] = field(default_factory=dict)
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class WikiExportSnapshot:
    """Complete tenant-scoped export snapshot."""

    tenant_id: str
    collection: str | None = None
    documents: tuple[WikiDocumentSnapshot, ...] = ()
    chunks: tuple[WikiChunkSnapshot, ...] = ()
    entities: tuple[WikiEntitySnapshot, ...] = ()
    relations: tuple[WikiRelationSnapshot, ...] = ()
    mentions: tuple[Mapping[str, JsonValue], ...] = ()
    evidence_links: tuple[WikiEvidenceSnapshot, ...] = ()
    candidate_facts: tuple[WikiCandidateFactSnapshot, ...] = ()
    claims: tuple[WikiClaimSnapshot, ...] = ()
    claim_chains: tuple[WikiClaimChainSnapshot, ...] = ()
    citations: tuple[WikiCitationSnapshot, ...] = ()
    traces: tuple[WikiTraceSnapshot, ...] = ()
    eval_gates: tuple[WikiEvalGateSnapshot, ...] = ()
    review_metadata: tuple[Mapping[str, JsonValue], ...] = ()
    code_files: tuple[CodeFileRecord, ...] = ()
    code_modules: tuple[CodeModuleRecord, ...] = ()
    code_symbols: tuple[CodeSymbolRecord, ...] = ()
    code_edges: tuple[CodeEdgeRecord, ...] = ()


@dataclass(frozen=True)
class WikiLogicalFile:
    """A deterministic logical file before filesystem serialization."""

    path: str
    media_type: str
    content: bytes
    content_role: str

    @property
    def sha256(self) -> str:
        """Return the hex SHA-256 digest for this logical file."""

        return hashlib.sha256(self.content).hexdigest()


@dataclass(frozen=True)
class WikiExportBundle:
    """Logical wiki export bundle with deterministic serialization helpers."""

    tenant_id: str
    collection: str | None
    generated_at: str
    files: tuple[WikiLogicalFile, ...]
    content_hash: str
    manifest_hash: str

    @property
    def logical_files(self) -> Mapping[str, bytes]:
        """Return logical files keyed by path for test inspection."""

        return {file.path: file.content for file in self.files}

    def write_to_directory(self, output: Path, *, format: WikiExportFormat) -> Path:
        """Write the bundle to the requested output target."""

        output = output.expanduser()
        exported_paths = frozenset(exported_file_paths(self.files, format=format))
        if format == "zip":
            return self.write_zip(output)
        output.mkdir(parents=True, exist_ok=True)
        for file in self.files:
            if file.path not in exported_paths:
                continue
            target = output / file.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file.content)
        return output

    def write_zip(self, output: Path) -> Path:
        """Write a byte-deterministic zip archive."""

        output = output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        compression = zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(output, "w", compression=compression) as archive:
            for file in sorted(self.files, key=lambda item: item.path):
                info = zipfile.ZipInfo(file.path, date_time=ZIP_METADATA.timestamp)
                info.compress_type = compression
                info.create_system = ZIP_METADATA.create_system
                info.external_attr = ZIP_METADATA.external_attr
                archive.writestr(info, file.content)
        return output


class WikiExportSnapshotRepository(Protocol):
    """Read-only repository seam for wiki export snapshots."""

    async def load_snapshot(self, tenant_id: str, collection: str | None) -> WikiExportSnapshot:
        """Load persisted tenant-scoped state without mutation."""

        ...


class AsyncPGWikiExportSnapshotRepository:
    """AsyncPG implementation of the read-only wiki snapshot repository."""

    def __init__(self, config: RAGConfig | None = None, *, pool: Any = None) -> None:
        self.config: RAGConfig = config or get_settings()
        self.pool = pool

    @asynccontextmanager
    async def _connection(self, tenant_id: str) -> AsyncIterator[Any]:
        if self.pool is not None:
            pool = self.pool
            if isinstance(pool, TenantScopedPool):
                pool = pool.for_tenant(tenant_id).raw_pool
            async with pool.acquire() as connection:
                yield connection
            return
        connection = await asyncpg.connect(self.config.database_url)
        try:
            yield connection
        finally:
            await connection.close()

    async def load_snapshot(self, tenant_id: str, collection: str | None) -> WikiExportSnapshot:
        """Load tenant-scoped persisted rows for the export service."""

        tenant_id = assert_tenant_scope(tenant_id)
        async with self._connection(tenant_id) as connection:
            async with connection.transaction(isolation="repeatable_read", readonly=True):
                await TenantContext(tenant_id).set_app_tenant_id(connection)
                await validate_content_role(connection)
                document_rows = await connection.fetch(
                    """
                    SELECT d.id::text AS document_id, d.tenant_id, d.title, d.file_name, d.hash_sha256,
                           d.collection, ARRAY(SELECT source_id FROM rag_document_sources ds
                             WHERE ds.tenant_id=d.tenant_id AND ds.document_id=d.id ORDER BY source_id) AS source_ids,
                           ARRAY(SELECT canonical_source FROM rag_document_sources ds
                             WHERE ds.tenant_id=d.tenant_id AND ds.document_id=d.id ORDER BY source_id) AS source_uris
                    FROM rag_documents d
                    WHERE d.tenant_id = $1 AND ($2::text IS NULL OR EXISTS(
                        SELECT 1 FROM rag_document_collections dc WHERE dc.tenant_id=d.tenant_id
                        AND dc.document_id=d.id AND dc.collection=$2))
                    ORDER BY d.id::text
                    """,
                    tenant_id,
                    collection,
                )
                document_ids = tuple(str(row["document_id"]) for row in document_rows)
                if document_ids:
                    chunks = await self._load_chunks(connection, tenant_id, document_ids)
                    evidence_links = await self._load_evidence(connection, tenant_id, document_ids)
                    claims = await self._load_claims(connection, tenant_id, document_ids)
                    claim_chains = await self._load_claim_chains(connection, tenant_id, claims)
                    candidate_facts = await self._load_candidate_facts(
                        connection, tenant_id, document_ids
                    )
                    entities = await self._load_entities(connection, tenant_id, document_ids)
                    relations = await self._load_relations(connection, tenant_id, document_ids)
                    mentions = await self._load_mentions(connection, tenant_id, document_ids)
                    citations = await self._load_citations(connection, tenant_id, document_ids)
                    traces = await self._load_traces(connection, tenant_id, citations)
                else:
                    chunks = ()
                    evidence_links = ()
                    claims = ()
                    candidate_facts = ()
                    claim_chains = ()
                    entities = ()
                    relations = ()
                    mentions = ()
                    citations = ()
                    traces = ()
                eval_gates = await self._load_eval_gates(connection, tenant_id)
                code_files = await self._load_code_files(connection, tenant_id)
                code_modules = await self._load_code_modules(connection, tenant_id)
                code_symbols = await self._load_code_symbols(connection, tenant_id)
                code_edges = await self._load_code_edges(connection, tenant_id)

                chunk_ids_by_document = _group_ids(chunks, "document_id", "chunk_id")
                evidence_ids_by_document = _group_ids(evidence_links, "document_id", "evidence_id")
                claim_ids_by_document = _group_ids(claims, "source_document_id", "claim_id")
                documents = tuple(
                    WikiDocumentSnapshot(
                        document_id=str(row["document_id"]),
                        tenant_id=str(row["tenant_id"]),
                        title=str(row["title"] or row["file_name"] or row["document_id"]),
                        source_checksum=str(row["hash_sha256"]),
                        collection=str(row["collection"])
                        if row["collection"] is not None
                        else None,
                        chunk_ids=chunk_ids_by_document.get(str(row["document_id"]), ()),
                        evidence_ids=evidence_ids_by_document.get(str(row["document_id"]), ()),
                        claim_ids=claim_ids_by_document.get(str(row["document_id"]), ()),
                        occurrence_ids=tuple(
                            chunk.occurrence_id
                            for chunk in chunks
                            if chunk.document_id == str(row["document_id"]) and chunk.occurrence_id
                        ),
                        source_ids=tuple(row.get("source_ids") or ()),
                        source_uris=tuple(row.get("source_uris") or ()),
                    )
                    for row in document_rows
                )

                return WikiExportSnapshot(
                    tenant_id=tenant_id,
                    collection=collection,
                    documents=documents,
                    chunks=chunks,
                    entities=entities,
                    relations=relations,
                    mentions=mentions,
                    evidence_links=evidence_links,
                    candidate_facts=candidate_facts,
                    claims=claims,
                    claim_chains=claim_chains,
                    citations=citations,
                    traces=traces,
                    eval_gates=eval_gates,
                    review_metadata=tuple(
                        _candidate_review_metadata(fact) for fact in candidate_facts
                    ),
                    code_files=code_files,
                    code_modules=code_modules,
                    code_symbols=code_symbols,
                    code_edges=code_edges,
                )

    async def _load_chunks(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiChunkSnapshot, ...]:
        rows = await connection.fetch(
            """
            WITH requested_documents AS (
                SELECT unnest($2::text[])::uuid AS document_id
            ), positions AS (
                SELECT c.id AS child_id, o.tenant_id, o.id AS occurrence_id,
                       o.document_id, c.text, o.page, o.index_in_document,
                       o.index_in_parent, o.start_char_offset, o.end_char_offset
                FROM rag_chunk_occurrences o
                JOIN requested_documents rd ON rd.document_id = o.document_id
                JOIN rag_child_chunks c
                  ON c.tenant_id = o.tenant_id AND c.id = o.chunk_id
                WHERE o.tenant_id = $1
                UNION ALL
                SELECT c.id, c.tenant_id, NULL::uuid, c.document_id, c.text, c.page,
                       c.index_in_parent, c.index_in_parent,
                       c.start_char_offset, c.end_char_offset
                FROM rag_child_chunks c
                JOIN requested_documents rd ON rd.document_id = c.document_id
                WHERE c.tenant_id = $1
                  AND NOT EXISTS (
                      SELECT 1
                      FROM rag_chunk_occurrences o
                      WHERE o.tenant_id = c.tenant_id
                        AND o.chunk_id = c.id
                        AND o.document_id = c.document_id
                  )
            )
            SELECT child_id::text AS chunk_id, tenant_id, document_id::text AS document_id,
                   text, index_in_document, index_in_parent, page,
                   start_char_offset, end_char_offset, occurrence_id
            FROM positions
            ORDER BY document_id::text, index_in_document, occurrence_id, child_id::text
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(
            WikiChunkSnapshot(
                chunk_id=str(row["chunk_id"]),
                tenant_id=str(row["tenant_id"]),
                document_id=str(row["document_id"]),
                text=str(row["text"]),
                index_in_document=int(row.get("index_in_document", row["index_in_parent"]) or 0),
                occurrence_id=str(row["occurrence_id"]) if row.get("occurrence_id") else None,
                page=cast(int | None, row["page"]),
                start_char_offset=cast(int | None, row["start_char_offset"]),
                end_char_offset=cast(int | None, row["end_char_offset"]),
            )
            for row in rows
        )

    async def _load_entities(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiEntitySnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT id::text AS entity_id, tenant_id, entity_type, canonical_name,
                   array_remove(array_agg(DISTINCT document_id::text), NULL) AS document_ids
            FROM rag_entities
            WHERE tenant_id = $1 AND document_id::text = ANY($2::text[])
            GROUP BY id, tenant_id, entity_type, canonical_name
            ORDER BY canonical_name, id::text
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(
            WikiEntitySnapshot(
                entity_id=str(row["entity_id"]),
                tenant_id=str(row["tenant_id"]),
                canonical_name=str(row["canonical_name"]),
                entity_type=str(row["entity_type"]),
                document_ids=tuple(sorted(str(item) for item in row["document_ids"] or [])),
            )
            for row in rows
        )

    async def _load_relations(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiRelationSnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT r.id::text AS relation_id, r.tenant_id, r.relation_type,
                   r.subject_entity_id::text AS subject_entity_id,
                   r.object_entity_id::text AS object_entity_id, r.confidence,
                   r.document_id::text AS document_id,
                   r.source_parent_id::text AS source_parent_id, r.metadata,
                   array_remove(array_agg(DISTINCT rel.evidence_id)
                     FILTER (WHERE rel.evidence_id IS NOT NULL), NULL) AS relation_evidence_ids,
                   array_remove(array_agg(DISTINCT rel.occurrence_id::text)
                     FILTER (WHERE rel.occurrence_id IS NOT NULL), NULL) AS relation_occurrence_ids,
                   array_remove(array_agg(DISTINCT cf.fact_id::text)
                     FILTER (WHERE cf.fact_id IS NOT NULL), NULL) AS resolved_candidate_fact_ids,
                   array_remove(array_agg(DISTINCT cfel.evidence_id)
                     FILTER (WHERE cfel.evidence_id IS NOT NULL), NULL) AS candidate_evidence_ids,
                   array_remove(array_agg(DISTINCT cfel.occurrence_id::text)
                     FILTER (WHERE cfel.occurrence_id IS NOT NULL), NULL) AS candidate_occurrence_ids
            FROM rag_relations r
            LEFT JOIN rag_evidence_links rel
              ON rel.tenant_id = r.tenant_id
             AND rel.document_id::text = ANY($2::text[])
             AND rel.owner_type = 'relation'
             AND (rel.owner_public_id = r.id::text OR rel.owner_id::text = r.id::text)
            LEFT JOIN rag_candidate_facts cf
              ON cf.tenant_id = r.tenant_id
             AND cf.document_id::text = ANY($2::text[])
             AND cf.promoted_relation_id = r.id
             AND cf.deleted_at IS NULL
            LEFT JOIN rag_evidence_links cfel
              ON cfel.tenant_id = r.tenant_id
             AND cfel.owner_type = 'relation'
             AND cfel.document_id::text = ANY($2::text[])
             AND cfel.evidence_id = ANY(cf.evidence_ids)
             AND (
                 cfel.owner_public_id = cf.fact_id::text
                 OR cfel.owner_id::text = cf.fact_id::text
                 OR (cfel.owner_public_id IS NULL AND cfel.owner_id IS NULL)
             )
            WHERE r.tenant_id = $1
              AND (r.document_id::text = ANY($2::text[])
                   OR rel.id IS NOT NULL OR cfel.id IS NOT NULL)
              AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
            GROUP BY r.id, r.tenant_id, r.relation_type, r.subject_entity_id,
                     r.object_entity_id, r.confidence, r.document_id,
                     r.source_parent_id, r.metadata
            ORDER BY r.subject_entity_id::text, r.relation_type, r.object_entity_id::text, r.id::text
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(_relation_snapshot_from_row(row) for row in rows)

    async def _load_mentions(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[Mapping[str, JsonValue], ...]:
        rows = await connection.fetch(
            """
            SELECT id::text AS mention_id, tenant_id, entity_id::text AS entity_id,
                   document_id::text AS document_id, child_chunk_id::text AS child_chunk_id,
                   mention_text, confidence, char_start, char_end
            FROM rag_entity_mentions
            WHERE tenant_id = $1 AND document_id::text = ANY($2::text[])
            ORDER BY entity_id::text, document_id::text, char_start, id::text
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(_row_public_mapping(row) for row in rows)

    async def _load_evidence(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiEvidenceSnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT evidence_id, tenant_id, owner_type, COALESCE(owner_public_id,owner_id::text) AS owner_id, document_id::text AS document_id,
                   chunk_id::text AS chunk_id, citation_label, page_start, page_end,
                   char_start, char_end, occurrence_id
            FROM rag_evidence_links
            WHERE tenant_id = $1 AND document_id::text = ANY($2::text[])
            ORDER BY evidence_id
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(
            WikiEvidenceSnapshot(
                evidence_id=str(row["evidence_id"]),
                tenant_id=str(row["tenant_id"]),
                owner_type=str(row["owner_type"]),
                owner_id=str(row["owner_id"]),
                document_id=str(row["document_id"]),
                chunk_id=str(row["chunk_id"]),
                citation_label=str(row["citation_label"]),
                page_start=cast(int | None, row["page_start"]),
                page_end=cast(int | None, row["page_end"]),
                char_start=cast(int | None, row["char_start"]),
                char_end=cast(int | None, row["char_end"]),
                occurrence_id=str(row["occurrence_id"]) if row.get("occurrence_id") else None,
            )
            for row in rows
        )

    async def _load_candidate_facts(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiCandidateFactSnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT fact_id, tenant_id, document_id::text AS document_id, owner_id,
                   COALESCE(fact_text,concat_ws(' ',subject,predicate,object_value)) AS fact_text,
                   status, reviewed_by, reviewed_at::text AS reviewed_at,
                   promoted_relation_id::text AS promoted_relation_id
            FROM rag_candidate_facts
            WHERE tenant_id = $1 AND document_id::text = ANY($2::text[]) AND deleted_at IS NULL
            ORDER BY fact_id
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(
            WikiCandidateFactSnapshot(
                fact_id=str(row["fact_id"]),
                tenant_id=str(row["tenant_id"]),
                document_id=str(row["document_id"]),
                owner_id=str(row["owner_id"]),
                fact_text=str(row["fact_text"]),
                status=str(row["status"]),
                reviewed_by=str(row["reviewed_by"]) if row["reviewed_by"] is not None else None,
                reviewed_at=str(row["reviewed_at"]) if row["reviewed_at"] is not None else None,
                promoted_relation_id=str(row["promoted_relation_id"])
                if row["promoted_relation_id"] is not None
                else None,
            )
            for row in rows
        )

    async def _load_claims(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiClaimSnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT claim_id, tenant_id, claim_text, normalized_claim_text,
                   review_status, source_document_id::text AS source_document_id,
                   source_chunk_id::text AS source_chunk_id, source_span_id, evidence_ids,
                   supersedes_claim_id, contradicts_claim_id, occurrence_id
            FROM rag_claims
            WHERE tenant_id = $1 AND source_document_id::text = ANY($2::text[])
            ORDER BY normalized_claim_text, claim_id
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(
            WikiClaimSnapshot(
                claim_id=str(row["claim_id"]),
                tenant_id=str(row["tenant_id"]),
                claim_text=str(row["claim_text"]),
                normalized_claim_text=str(row["normalized_claim_text"]),
                review_status=str(row["review_status"]),
                source_document_id=str(row["source_document_id"]),
                source_chunk_id=str(row["source_chunk_id"]),
                source_span_id=str(row["source_span_id"]),
                occurrence_id=str(row["occurrence_id"]) if row.get("occurrence_id") else None,
                evidence_ids=tuple(sorted(str(item) for item in row["evidence_ids"] or [])),
                supersedes_claim_id=str(row["supersedes_claim_id"])
                if row["supersedes_claim_id"] is not None
                else None,
                contradicts_claim_id=str(row["contradicts_claim_id"])
                if row["contradicts_claim_id"] is not None
                else None,
            )
            for row in rows
        )

    async def _load_claim_chains(
        self,
        connection: asyncpg.Connection,
        tenant_id: str,
        claims: tuple[WikiClaimSnapshot, ...],
    ) -> tuple[WikiClaimChainSnapshot, ...]:
        claim_ids = tuple(sorted({claim.claim_id for claim in claims}))
        if not claim_ids:
            return ()
        rows = await connection.fetch(
            """
            SELECT chain_id, tenant_id, source_claim_id, target_claim_id, link_type,
                   status_effect, source_type, source_event_id, reviewer_subject_id, confidence
            FROM rag_claim_chains
            WHERE tenant_id = $1
              AND (source_claim_id = ANY($2::text[]) OR target_claim_id = ANY($2::text[]))
            ORDER BY link_type, target_claim_id, source_claim_id, chain_id
            """,
            tenant_id,
            list(claim_ids),
        )
        return tuple(
            WikiClaimChainSnapshot(
                chain_id=str(row["chain_id"]),
                tenant_id=str(row["tenant_id"]),
                source_claim_id=str(row["source_claim_id"]),
                target_claim_id=str(row["target_claim_id"]),
                link_type=str(row["link_type"]),
                status_effect=str(row["status_effect"]),
                source_type=str(row["source_type"]),
                source_event_id=str(row["source_event_id"]),
                reviewer_subject_id=str(row["reviewer_subject_id"])
                if row["reviewer_subject_id"] is not None
                else None,
                confidence=float(row["confidence"]) if row["confidence"] is not None else None,
            )
            for row in rows
        )

    async def _load_citations(
        self, connection: asyncpg.Connection, tenant_id: str, document_ids: tuple[str, ...]
    ) -> tuple[WikiCitationSnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT c.citation_id, c.tenant_id, COALESCE(c.trace_id,c.query_trace_id) AS trace_id,
                   COALESCE(c.document_id,e.document_id)::text AS document_id,
                   COALESCE(c.chunk_id,e.chunk_id)::text AS chunk_id,
                   COALESCE(c.label,c.citation_label) AS label,
                   CASE WHEN cardinality(c.evidence_ids) > 0 THEN c.evidence_ids
                        WHEN e.evidence_id IS NOT NULL THEN ARRAY[e.evidence_id]
                        ELSE ARRAY[]::text[] END AS evidence_ids,
                   c.metadata, COALESCE(c.occurrence_id,e.occurrence_id) AS occurrence_id
            FROM rag_answer_citations c
            LEFT JOIN rag_evidence_links e ON e.id=c.evidence_id AND e.tenant_id=c.tenant_id
            WHERE c.tenant_id = $1 AND COALESCE(c.document_id,e.document_id)::text = ANY($2::text[])
            ORDER BY c.citation_id
            """,
            tenant_id,
            list(document_ids),
        )
        return tuple(
            WikiCitationSnapshot(
                citation_id=str(row["citation_id"]),
                tenant_id=str(row["tenant_id"]),
                trace_id=str(row["trace_id"]) if row["trace_id"] is not None else None,
                document_id=str(row["document_id"]),
                chunk_id=str(row["chunk_id"]),
                label=str(row["label"]),
                evidence_ids=tuple(sorted(str(item) for item in row["evidence_ids"] or [])),
                claim_ids=_tuple_from_json_array(_metadata(row).get("claim_ids")),
                occurrence_id=str(row["occurrence_id"]) if row.get("occurrence_id") else None,
            )
            for row in rows
        )

    async def _load_traces(
        self,
        connection: asyncpg.Connection,
        tenant_id: str,
        citations: tuple[WikiCitationSnapshot, ...],
    ) -> tuple[WikiTraceSnapshot, ...]:
        trace_ids = tuple(
            sorted({citation.trace_id for citation in citations if citation.trace_id})
        )
        if not trace_ids:
            return ()
        rows = await connection.fetch(
            """
            SELECT trace_id, tenant_id, query_text AS query, results_json->'steps' AS steps, provider_metadata AS metadata, created_at::text AS created_at
            FROM rag_query_traces
            WHERE tenant_id = $1 AND trace_id = ANY($2::text[])
            ORDER BY created_at, trace_id
            """,
            tenant_id,
            list(trace_ids),
        )
        citation_ids_by_trace: dict[str, list[str]] = {}
        claim_ids_by_trace: dict[str, list[str]] = {}
        for citation in citations:
            if citation.trace_id is None:
                continue
            citation_ids_by_trace.setdefault(citation.trace_id, []).append(citation.citation_id)
            claim_ids_by_trace.setdefault(citation.trace_id, []).extend(citation.claim_ids)
        return tuple(
            WikiTraceSnapshot(
                trace_id=str(row["trace_id"]),
                tenant_id=str(row["tenant_id"]),
                query_hash=_hash_text(str(row["query"])),
                redacted_steps=_redact_trace_steps(row["steps"]),
                redacted_metadata=_redact_trace_metadata(row["metadata"]),
                claim_ids=tuple(sorted(set(claim_ids_by_trace.get(str(row["trace_id"]), [])))),
                citation_ids=tuple(sorted(citation_ids_by_trace.get(str(row["trace_id"]), []))),
                created_at=str(row["created_at"]),
            )
            for row in rows
        )

    async def _load_eval_gates(
        self, connection: asyncpg.Connection, tenant_id: str
    ) -> tuple[WikiEvalGateSnapshot, ...]:
        rows = await connection.fetch(
            """
            SELECT gate_id, tenant_id, name, status, metrics, metadata
            FROM rag_eval_gates
            WHERE tenant_id = $1
            ORDER BY name, gate_id
            """,
            tenant_id,
        )
        return tuple(
            WikiEvalGateSnapshot(
                gate_id=str(row["gate_id"]),
                tenant_id=str(row["tenant_id"]),
                name=str(row["name"]),
                status=str(row["status"]),
                metrics=_json_mapping(row["metrics"]),
                metadata=_json_mapping(row["metadata"]),
            )
            for row in rows
        )

    async def _load_code_files(
        self, connection: asyncpg.Connection, tenant_id: str
    ) -> tuple[CodeFileRecord, ...]:
        rows = await connection.fetch(
            """
            SELECT file_id, tenant_id, repository_id, relative_path, language,
                   parse_status, content_hash, size_bytes, metadata
            FROM rag_code_files
            WHERE tenant_id = $1
            ORDER BY relative_path, file_id
            """,
            tenant_id,
        )
        return tuple(_code_file_from_row(row) for row in rows)

    async def _load_code_modules(
        self, connection: asyncpg.Connection, tenant_id: str
    ) -> tuple[CodeModuleRecord, ...]:
        rows = await connection.fetch(
            """
            SELECT module_id, tenant_id, file_id, module_name, metadata
            FROM rag_code_modules
            WHERE tenant_id = $1
            ORDER BY module_name, module_id
            """,
            tenant_id,
        )
        return tuple(_code_module_from_row(row) for row in rows)

    async def _load_code_symbols(
        self, connection: asyncpg.Connection, tenant_id: str
    ) -> tuple[CodeSymbolRecord, ...]:
        rows = await connection.fetch(
            """
            SELECT symbol_id, tenant_id, file_id, module_id, symbol_name,
                   qualified_name, symbol_kind, metadata
            FROM rag_code_symbols
            WHERE tenant_id = $1
            ORDER BY qualified_name, symbol_id
            """,
            tenant_id,
        )
        return tuple(_code_symbol_from_row(row) for row in rows)

    async def _load_code_edges(
        self, connection: asyncpg.Connection, tenant_id: str
    ) -> tuple[CodeEdgeRecord, ...]:
        rows = await connection.fetch(
            """
            SELECT edge_id, tenant_id, repository_id, relation_type, source_node_type,
                   source_node_id, target_node_type, target_node_id, confidence, metadata
            FROM rag_code_edges
            WHERE tenant_id = $1
            ORDER BY relation_type, edge_id
            """,
            tenant_id,
        )
        return tuple(_code_edge_from_row(row) for row in rows)


class WikiExportService:
    """Build deterministic wiki export bundles from a read-only snapshot."""

    def __init__(self, repository: WikiExportSnapshotRepository | None = None) -> None:
        self.repository: WikiExportSnapshotRepository = (
            repository or AsyncPGWikiExportSnapshotRepository()
        )

    async def export(
        self,
        *,
        tenant_id: str,
        collection: str | None = None,
        generated_at: str | None = None,
    ) -> WikiExportBundle:
        """Load a snapshot and build a deterministic logical bundle."""

        snapshot = await self.repository.load_snapshot(tenant_id, collection)
        return build_wiki_export_bundle(snapshot, generated_at=generated_at)


def build_wiki_export_bundle(
    snapshot: WikiExportSnapshot, *, generated_at: str | None = None
) -> WikiExportBundle:
    """Build a deterministic logical bundle without touching the filesystem."""

    generated_at = generated_at or datetime.now(UTC).replace(microsecond=0).isoformat()
    files_without_manifest = _build_content_files(snapshot)
    content_hash = canonical_content_hash(
        {file.path: file.content for file in files_without_manifest}
    )
    manifest = _build_manifest(
        snapshot=snapshot,
        generated_at=generated_at,
        content_hash=content_hash,
        manifest_hash="",
        files=files_without_manifest,
    )
    manifest_hash = canonical_manifest_hash(manifest)
    manifest = _build_manifest(
        snapshot=snapshot,
        generated_at=generated_at,
        content_hash=content_hash,
        manifest_hash=manifest_hash,
        files=files_without_manifest,
    )
    manifest_file = _json_file("manifest.json", manifest, "manifest")
    files = tuple(sorted((manifest_file, *files_without_manifest), key=lambda file: file.path))
    return WikiExportBundle(
        tenant_id=snapshot.tenant_id,
        collection=snapshot.collection,
        generated_at=generated_at,
        files=files,
        content_hash=content_hash,
        manifest_hash=manifest_hash,
    )


def _build_content_files(snapshot: WikiExportSnapshot) -> tuple[WikiLogicalFile, ...]:
    document_slugs = assign_collision_safe_slugs(
        tuple({"id": item.document_id, "title": item.title} for item in snapshot.documents),
        "title",
    )
    entity_slugs = assign_collision_safe_slugs(
        tuple({"id": item.entity_id, "title": item.canonical_name} for item in snapshot.entities),
        "title",
    )
    relation_slugs = assign_collision_safe_slugs(
        tuple({"id": item.relation_id, "title": item.relation_type} for item in snapshot.relations),
        "title",
    )
    claim_slugs = assign_collision_safe_slugs(
        tuple(
            {"id": item.claim_id, "title": item.normalized_claim_text} for item in snapshot.claims
        ),
        "title",
    )

    documents = tuple(sorted(snapshot.documents, key=lambda item: item.document_id))
    entities = tuple(
        sorted(snapshot.entities, key=lambda item: (item.canonical_name, item.entity_id))
    )
    relations = tuple(
        sorted(
            snapshot.relations,
            key=lambda item: (
                item.subject_entity_id,
                item.relation_type,
                item.object_entity_id,
                item.relation_id,
            ),
        )
    )
    claims = tuple(
        sorted(snapshot.claims, key=lambda item: (item.normalized_claim_text, item.claim_id))
    )
    traces = tuple(sorted(snapshot.traces, key=lambda item: (item.created_at, item.trace_id)))

    files: list[WikiLogicalFile] = [_markdown_file("index.md", _render_index(snapshot), "index")]
    files.extend(
        _markdown_file(
            logical_file_path(
                ExportObjectKind.DOCUMENT,
                document.document_id,
                document_slugs[document.document_id],
            ),
            _render_document(document, snapshot),
            "document",
        )
        for document in documents
    )
    files.extend(
        _markdown_file(
            logical_file_path(
                ExportObjectKind.ENTITY, entity.entity_id, entity_slugs[entity.entity_id]
            ),
            _render_entity(entity),
            "entity",
        )
        for entity in entities
    )
    files.extend(
        _markdown_file(
            logical_file_path(
                ExportObjectKind.RELATION,
                relation.relation_id,
                relation_slugs[relation.relation_id],
            ),
            _render_relation(relation),
            "relation",
        )
        for relation in relations
    )
    files.extend(
        _markdown_file(
            logical_file_path(ExportObjectKind.CLAIM, claim.claim_id, claim_slugs[claim.claim_id]),
            _render_claim(claim, snapshot),
            "claim",
        )
        for claim in claims
    )
    files.extend(
        _json_file(
            f"graph/neighborhoods/{entity.entity_id}.json",
            _build_graph_neighborhood(snapshot, entity.entity_id),
            "graph_neighborhood",
        )
        for entity in entities
    )
    files.append(
        _json_file(
            "reports/evals/eval-gate-summary.json", _build_eval_summary(snapshot), "eval_report"
        )
    )
    files.extend(
        _json_file(
            f"reports/traces/{trace.trace_id}.json", _trace_to_mapping(trace), "trace_report"
        )
        for trace in traces
    )
    files.extend(_build_code_wiki_files(snapshot))
    return tuple(sorted(files, key=lambda file: file.path))


def _build_code_wiki_files(snapshot: WikiExportSnapshot) -> tuple[WikiLogicalFile, ...]:
    if not (
        snapshot.code_files or snapshot.code_modules or snapshot.code_symbols or snapshot.code_edges
    ):
        return ()

    code_files = tuple(
        sorted(snapshot.code_files, key=lambda item: (item.relative_path, item.file_id))
    )
    modules = tuple(
        sorted(snapshot.code_modules, key=lambda item: (item.module_path, item.module_id))
    )
    symbols = tuple(
        sorted(snapshot.code_symbols, key=lambda item: (item.symbol_path, item.symbol_id))
    )
    edges = tuple(sorted(snapshot.code_edges, key=_code_edge_sort_key))
    public_files = tuple(file for file in code_files if _is_public_code_file(file))
    files_by_id = {file.file_id: file for file in code_files}
    modules_by_id = {module.module_id: module for module in modules}
    symbols_by_id = {symbol.symbol_id: symbol for symbol in symbols}

    logical_files: list[WikiLogicalFile] = [
        _markdown_file("code/file-tree.md", _render_code_file_tree(code_files), "code_file_tree"),
        _markdown_file(
            "code/modules/index.md", _render_code_module_index(modules), "code_module_index"
        ),
        _markdown_file(
            "code/symbols/index.md", _render_code_symbol_index(symbols), "code_symbol_index"
        ),
        _markdown_file(
            "code/dependencies.md",
            _render_code_dependency_summary(edges, files_by_id, modules_by_id, symbols_by_id),
            "code_dependency_summary",
        ),
        _markdown_file(
            "code/parser-coverage.md",
            _render_code_parser_coverage(code_files),
            "code_parser_coverage",
        ),
        _json_file(
            "code/parser-coverage.json",
            _code_parser_coverage_record(code_files),
            "code_parser_coverage",
        ),
    ]
    logical_files.extend(
        _markdown_file(
            _code_file_path(file), _render_code_file(file, modules, symbols), "code_file"
        )
        for file in public_files
    )
    logical_files.extend(
        _markdown_file(
            _code_module_path(module),
            _render_code_module(module, symbols, edges, modules_by_id, symbols_by_id, files_by_id),
            "code_module",
        )
        for module in modules
    )
    logical_files.extend(
        _markdown_file(
            _code_symbol_path(symbol),
            _render_code_symbol(symbol, edges, modules_by_id, symbols_by_id, files_by_id),
            "code_symbol",
        )
        for symbol in symbols
    )
    logical_files.extend(_build_code_blast_radius_link_files(snapshot))
    return tuple(sorted(logical_files, key=lambda file: file.path))


def _render_code_file_tree(files: Sequence[CodeFileRecord]) -> str:
    public_files = [file for file in files if _is_public_code_file(file)]
    return "\n".join(
        [
            "# Code File Tree",
            "",
            "## Files",
            *(
                f"- `{_markdown_text(file.relative_path)}` status=`{file.parser_status}` language=`{file.language}` lines={_line_ref(file.source_span)}"
                for file in public_files
            ),
            *(["- None"] if not public_files else []),
            "",
            "## Safe Skipped Aggregates",
            *_safe_skipped_aggregate_lines(files),
            "",
            "## Degraded Or Unsupported Files",
            *_degraded_file_lines(files),
        ]
    )


def _render_code_module_index(modules: Sequence[CodeModuleRecord]) -> str:
    return "\n".join(
        [
            "# Code Module Index",
            "",
            "## Modules",
            *(
                f"- `{_markdown_text(module.module_path)}` file=`{_markdown_text(module.relative_path)}` lines={_line_ref(module.source_span)} evidence={_evidence_ref(module.provenance_evidence_ids)}"
                for module in modules
            ),
            *(["- None"] if not modules else []),
        ]
    )


def _render_code_symbol_index(symbols: Sequence[CodeSymbolRecord]) -> str:
    return "\n".join(
        [
            "# Code Symbol Index",
            "",
            "## Symbols",
            *(
                f"- `{_markdown_text(symbol.symbol_path)}` kind=`{symbol.symbol_kind}` file=`{_markdown_text(symbol.relative_path)}` lines={_line_ref(symbol.source_span)} evidence={_evidence_ref(symbol.provenance_evidence_ids)}"
                for symbol in symbols
            ),
            *(["- None"] if not symbols else []),
        ]
    )


def _render_code_file(
    file: CodeFileRecord,
    modules: Sequence[CodeModuleRecord],
    symbols: Sequence[CodeSymbolRecord],
) -> str:
    file_modules = [module for module in modules if module.file_id == file.file_id]
    file_symbols = [symbol for symbol in symbols if symbol.file_id == file.file_id]
    complete = file.parser_status == "parsed"
    return "\n".join(
        [
            f"# {_markdown_text(file.relative_path)}",
            "",
            "## File Metadata",
            _fenced_json(_code_file_record(file)),
            "",
            "## Parser Status",
            f"parser_status=`{file.parser_status}` symbol_complete=`{str(complete).lower()}`",
            "",
            "## Provenance",
            f"- lines: {_line_ref(file.source_span)}",
            f"- evidence: {_evidence_ref(file.provenance_evidence_ids)}",
            "",
            "## Modules",
            *(f"- `{_markdown_text(module.module_path)}`" for module in file_modules),
            *(["- None"] if not file_modules else []),
            "",
            "## Symbols",
            *(
                f"- `{_markdown_text(symbol.symbol_path)}` kind=`{symbol.symbol_kind}`"
                for symbol in file_symbols
            ),
            *(["- None"] if not file_symbols else []),
            "",
            "## Blast Radius",
            f"- `code/blast-radius/file/{file.file_id}.md`",
        ]
    )


def _render_code_module(
    module: CodeModuleRecord,
    symbols: Sequence[CodeSymbolRecord],
    edges: Sequence[CodeEdgeRecord],
    modules_by_id: Mapping[str, CodeModuleRecord],
    symbols_by_id: Mapping[str, CodeSymbolRecord],
    files_by_id: Mapping[str, CodeFileRecord],
) -> str:
    module_symbols = [symbol for symbol in symbols if symbol.module_id == module.module_id]
    module_edges = [
        edge
        for edge in edges
        if edge.source_node_id == module.module_id or edge.target_node_id == module.module_id
    ]
    return "\n".join(
        [
            f"# {_markdown_text(module.module_path)}",
            "",
            "## Module Metadata",
            _fenced_json(_code_module_record(module)),
            "",
            "## Provenance",
            f"- file: `{_markdown_text(module.relative_path)}`",
            f"- lines: {_line_ref(module.source_span)}",
            f"- evidence: {_evidence_ref(module.provenance_evidence_ids)}",
            "",
            "## Symbols",
            *(
                f"- `{_markdown_text(symbol.symbol_path)}` kind=`{symbol.symbol_kind}`"
                for symbol in module_symbols
            ),
            *(["- None"] if not module_symbols else []),
            "",
            "## Dependencies",
            *(_edge_lines(module_edges, files_by_id, modules_by_id, symbols_by_id)),
            "",
            "## Unresolved Imports",
            *_unresolved_import_lines(module),
            "",
            "## Blast Radius",
            f"- `code/blast-radius/module/{module.module_id}.md`",
        ]
    )


def _render_code_symbol(
    symbol: CodeSymbolRecord,
    edges: Sequence[CodeEdgeRecord],
    modules_by_id: Mapping[str, CodeModuleRecord],
    symbols_by_id: Mapping[str, CodeSymbolRecord],
    files_by_id: Mapping[str, CodeFileRecord],
) -> str:
    symbol_edges = [
        edge
        for edge in edges
        if edge.source_node_id == symbol.symbol_id or edge.target_node_id == symbol.symbol_id
    ]
    return "\n".join(
        [
            f"# {_markdown_text(symbol.symbol_path)}",
            "",
            "## Symbol Metadata",
            _fenced_json(_code_symbol_record(symbol)),
            "",
            "## Provenance",
            f"- file: `{_markdown_text(symbol.relative_path)}`",
            f"- lines: {_line_ref(symbol.source_span)}",
            f"- evidence: {_evidence_ref(symbol.provenance_evidence_ids)}",
            "",
            "## Dependencies",
            *(_edge_lines(symbol_edges, files_by_id, modules_by_id, symbols_by_id)),
            "",
            "## Blast Radius",
            f"- `code/blast-radius/symbol/{symbol.symbol_id}.md`",
        ]
    )


def _render_code_dependency_summary(
    edges: Sequence[CodeEdgeRecord],
    files_by_id: Mapping[str, CodeFileRecord],
    modules_by_id: Mapping[str, CodeModuleRecord],
    symbols_by_id: Mapping[str, CodeSymbolRecord],
) -> str:
    return "\n".join(
        [
            "# Code Dependency Summary",
            "",
            "## Static Edges",
            *(_edge_lines(edges, files_by_id, modules_by_id, symbols_by_id)),
            "",
            "## Policy",
            "- Static code graph only; no runtime or call-impact claims are inferred.",
        ]
    )


def _render_code_parser_coverage(files: Sequence[CodeFileRecord]) -> str:
    coverage = _code_parser_coverage_record(files)
    return "\n".join(
        [
            "# Code Parser Coverage",
            "",
            "## Coverage JSON",
            _fenced_json(coverage),
            "",
            "## Degraded Or Unsupported Files",
            *_degraded_file_lines(files),
            "",
            "## Safe Skipped Aggregates",
            *_safe_skipped_aggregate_lines(files),
        ]
    )


def _build_code_blast_radius_link_files(
    snapshot: WikiExportSnapshot,
) -> tuple[WikiLogicalFile, ...]:
    graph_snapshot = CodeGraphSnapshot(
        tenant_id=snapshot.tenant_id,
        files=snapshot.code_files,
        modules=snapshot.code_modules,
        symbols=snapshot.code_symbols,
        edges=snapshot.code_edges,
    )
    logical_files: list[WikiLogicalFile] = []
    for file in sorted(
        (item for item in snapshot.code_files if _is_public_code_file(item)),
        key=lambda item: (item.relative_path, item.file_id),
    ):
        logical_files.append(
            _markdown_file(
                f"code/blast-radius/file/{file.file_id}.md",
                _render_code_blast_radius_link(
                    graph_snapshot, CodeBlastRadiusTarget(kind="file", value=file.relative_path)
                ),
                "code_blast_radius_link",
            )
        )
    for module in sorted(
        snapshot.code_modules, key=lambda item: (item.module_path, item.module_id)
    ):
        logical_files.append(
            _markdown_file(
                f"code/blast-radius/module/{module.module_id}.md",
                _render_code_blast_radius_link(
                    graph_snapshot, CodeBlastRadiusTarget(kind="module", value=module.module_path)
                ),
                "code_blast_radius_link",
            )
        )
    for symbol in sorted(
        snapshot.code_symbols, key=lambda item: (item.symbol_path, item.symbol_id)
    ):
        logical_files.append(
            _markdown_file(
                f"code/blast-radius/symbol/{symbol.symbol_id}.md",
                _render_code_blast_radius_link(
                    graph_snapshot, CodeBlastRadiusTarget(kind="symbol", value=symbol.symbol_path)
                ),
                "code_blast_radius_link",
            )
        )
    return tuple(logical_files)


def _render_code_blast_radius_link(
    snapshot: CodeGraphSnapshot, target: CodeBlastRadiusTarget
) -> str:
    return "\n".join(
        [
            "# Code Blast Radius Link",
            "",
            f"Target: `{target.kind}:{_markdown_text(target.value)}`",
            "",
            "## Evidence Policy",
            "Static code graph only; use the Task 59 blast-radius service for the full report.",
            "",
            "## Snapshot Counts",
            f"- files: {len(snapshot.files)}",
            f"- modules: {len(snapshot.modules)}",
            f"- symbols: {len(snapshot.symbols)}",
            f"- edges: {len(snapshot.edges)}",
        ]
    )


def _build_manifest(
    *,
    snapshot: WikiExportSnapshot,
    generated_at: str,
    content_hash: str,
    manifest_hash: str,
    files: Sequence[WikiLogicalFile],
) -> dict[str, JsonValue]:
    records: list[JsonValue] = [
        {
            "path": file.path,
            "media_type": file.media_type,
            "bytes": len(file.content),
            "sha256": file.sha256,
            "content_role": file.content_role,
        }
        for file in sorted(files, key=lambda item: item.path)
    ]
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "contract": EXPORT_CONTRACT_NAME,
        "tenant_id": snapshot.tenant_id,
        "content_hash": content_hash,
        "manifest_hash": manifest_hash,
        "files": records,
        "metadata": {
            "generated_at": generated_at,
            "collection": snapshot.collection,
            "generated_from_persisted_state_only": True,
            "summary_generation_policy": WIKI_EXPORT_SUMMARY_POLICY,
        },
        "redaction_profile": REDACTION_PROFILE.profile_id,
        "graph_caps": {
            "max_entities_per_neighborhood": GRAPH_CAPS.max_entities_per_neighborhood,
            "max_relations_per_neighborhood": GRAPH_CAPS.max_relations_per_neighborhood,
            "max_claims_per_entity": GRAPH_CAPS.max_claims_per_entity,
            "max_depth": GRAPH_CAPS.max_depth,
            "truncation_marker": GRAPH_CAPS.truncation_marker,
        },
        "zip_metadata": {
            "timestamp": list(ZIP_METADATA.timestamp),
            "compression": ZIP_METADATA.compression,
            "create_system": ZIP_METADATA.create_system,
            "external_attr": ZIP_METADATA.external_attr,
            "utf8_filenames": ZIP_METADATA.utf8_filenames,
            "entry_order": ZIP_METADATA.entry_order,
        },
    }


def _render_index(snapshot: WikiExportSnapshot) -> str:
    return "\n".join(
        [
            "# Wiki Export Index",
            "",
            "## Schema Version",
            BUNDLE_SCHEMA_VERSION,
            "",
            "## Tenant",
            snapshot.tenant_id,
            "",
            "## Content Hash",
            "See `manifest.json`.",
            "",
            "## Documents",
            *_bullet_ids(tuple(document.document_id for document in snapshot.documents)),
            "",
            "## Entities",
            *_bullet_ids(tuple(entity.entity_id for entity in snapshot.entities)),
            "",
            "## Relations",
            *_bullet_ids(tuple(relation.relation_id for relation in snapshot.relations)),
            "",
            "## Claims",
            *_bullet_ids(tuple(claim.claim_id for claim in snapshot.claims)),
            "",
            "## Reports",
            "- `reports/evals/eval-gate-summary.json`",
            "- `reports/traces/*.json`",
            "",
            "## Redaction Profile",
            REDACTION_PROFILE.profile_id,
        ]
    )


def _render_document(document: WikiDocumentSnapshot, snapshot: WikiExportSnapshot) -> str:
    chunks = sorted(
        (chunk for chunk in snapshot.chunks if chunk.document_id == document.document_id),
        key=lambda item: (item.index_in_document, item.chunk_id),
    )
    return "\n".join(
        [
            f"# {_markdown_text(document.title)}",
            "",
            "## Document Metadata",
            _fenced_json(_document_record(document)),
            "",
            "## Summary",
            'summary_status="missing"',
            "No LLM generation during export",
            "",
            "## Chunks",
            *(_format_chunk(chunk) for chunk in chunks),
            "",
            "## Evidence",
            *_bullet_ids(document.evidence_ids),
            "",
            "## Claims",
            *_bullet_ids(document.claim_ids),
        ]
    )


def _render_entity(entity: WikiEntitySnapshot) -> str:
    return "\n".join(
        [
            f"# {_markdown_text(entity.canonical_name)}",
            "",
            "## Entity Metadata",
            _fenced_json(_entity_record(entity)),
            "",
            "## Summary",
            'summary_status="missing"',
            "No LLM generation during export",
            "",
            "## Neighborhood",
            f"See `graph/neighborhoods/{entity.entity_id}.json`.",
            "",
            "## Relations",
            *_bullet_ids(entity.relation_ids),
            "",
            "## Claims",
            *_bullet_ids(entity.claim_ids),
        ]
    )


def _render_relation(relation: WikiRelationSnapshot) -> str:
    return "\n".join(
        [
            f"# {_markdown_text(relation.relation_type)}",
            "",
            "## Relation Metadata",
            _fenced_json(_relation_record(relation)),
            "",
            "## Subject",
            relation.subject_entity_id,
            "",
            "## Object",
            relation.object_entity_id,
            "",
            "## Authority",
            f'authority="{relation.authority}" for unreviewed candidates',
            "",
            "## Provenance",
            *_relation_provenance_lines(relation),
            "",
            "## Evidence",
            *_bullet_ids(relation.evidence_ids),
            "",
            "## Claims",
            *_bullet_ids(relation.claim_ids),
        ]
    )


def _render_claim(claim: WikiClaimSnapshot, snapshot: WikiExportSnapshot) -> str:
    chain_summary = _claim_chain_summary(claim, snapshot)
    lifecycle_status = str(chain_summary["lifecycle_status"])
    authority = _authority_for_lifecycle(claim.review_status, lifecycle_status)
    return "\n".join(
        [
            "# Claim",
            "",
            _markdown_text(claim.claim_text),
            "",
            "## Claim Metadata",
            _fenced_json(_claim_record(claim, snapshot)),
            "",
            "## Review Status",
            claim.review_status,
            "",
            "## Lifecycle Status",
            lifecycle_status,
            "",
            "## Authority",
            f'authority="{authority}" chain_lifecycle="{lifecycle_status}"',
            "",
            "## Source Span",
            claim.source_span_id,
            "",
            "## Evidence",
            *_bullet_ids(claim.evidence_ids),
            "",
            "## Supersession And Contradiction Links",
            f"- supersedes: {claim.supersedes_claim_id or ''}",
            f"- contradicts: {claim.contradicts_claim_id or ''}",
            "",
            "## Related Claim Links",
            *(_claim_chain_link_lines(chain_summary)),
        ]
    )


def _document_record(document: WikiDocumentSnapshot) -> dict[str, JsonValue]:
    return {
        "document_id": document.document_id,
        "tenant_id": document.tenant_id,
        "title": document.title,
        "slug": document.title,
        "source_checksum": document.source_checksum,
        "summary_status": WIKI_EXPORT_MISSING_SUMMARY_STATUS,
        "summary_generation_policy": WIKI_EXPORT_SUMMARY_POLICY,
        "chunk_ids": list(document.chunk_ids),
        "occurrence_ids": list(document.occurrence_ids),
        "source_ids": list(document.source_ids),
        "source_uris": [_redacted_json_value(uri) for uri in document.source_uris],
        "evidence_ids": list(document.evidence_ids),
        "claim_ids": list(document.claim_ids),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _entity_record(entity: WikiEntitySnapshot) -> dict[str, JsonValue]:
    return {
        "entity_id": entity.entity_id,
        "tenant_id": entity.tenant_id,
        "canonical_name": entity.canonical_name,
        "entity_type": entity.entity_type,
        "summary_status": WIKI_EXPORT_MISSING_SUMMARY_STATUS,
        "summary_generation_policy": WIKI_EXPORT_SUMMARY_POLICY,
        "document_ids": list(entity.document_ids),
        "relation_ids": list(entity.relation_ids),
        "claim_ids": list(entity.claim_ids),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _relation_record(relation: WikiRelationSnapshot) -> dict[str, JsonValue]:
    return {
        "relation_id": relation.relation_id,
        "tenant_id": relation.tenant_id,
        "relation_type": relation.relation_type,
        "subject_entity_id": relation.subject_entity_id,
        "object_entity_id": relation.object_entity_id,
        "confidence": relation.confidence,
        "authority": relation.authority,
        "document_id": relation.document_id,
        "source_parent_id": relation.source_parent_id,
        "chunk_id": relation.chunk_id,
        "occurrence_ids": list(relation.occurrence_ids),
        "provenance_status": relation.provenance_status,
        "candidate_fact_ids": list(relation.candidate_fact_ids),
        "claim_ids": list(relation.claim_ids),
        "evidence_ids": list(relation.evidence_ids),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _relation_provenance_lines(relation: WikiRelationSnapshot) -> tuple[str, ...]:
    occurrence_ids = ", ".join(relation.occurrence_ids) if relation.occurrence_ids else ""
    return (
        f"- document_id: {relation.document_id or ''}",
        f"- source_parent_id: {relation.source_parent_id or ''}",
        f"- chunk_id: {relation.chunk_id or ''}",
        f"- occurrence_ids: {occurrence_ids}",
        f"- provenance_status: {relation.provenance_status}",
    )


def _claim_record(
    claim: WikiClaimSnapshot, snapshot: WikiExportSnapshot | None = None
) -> dict[str, JsonValue]:
    chain_summary = _claim_chain_summary(claim, snapshot) if snapshot is not None else None
    lifecycle_status = str(chain_summary["lifecycle_status"]) if chain_summary else "active"
    return {
        "claim_id": claim.claim_id,
        "tenant_id": claim.tenant_id,
        "claim_text": claim.claim_text,
        "normalized_claim_text": claim.normalized_claim_text,
        "review_status": claim.review_status,
        "lifecycle_status": lifecycle_status,
        "authority": _authority_for_lifecycle(claim.review_status, lifecycle_status),
        "review_required": lifecycle_status == "disputed",
        "chain_summary": chain_summary,
        "source_document_id": claim.source_document_id,
        "source_chunk_id": claim.source_chunk_id,
        "occurrence_id": claim.occurrence_id,
        "source_span_id": claim.source_span_id,
        "evidence_ids": list(claim.evidence_ids),
        "supersedes_claim_id": claim.supersedes_claim_id,
        "contradicts_claim_id": claim.contradicts_claim_id,
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _build_graph_neighborhood(
    snapshot: WikiExportSnapshot, root_entity_id: str
) -> dict[str, JsonValue]:
    relations_by_entity: dict[str, list[WikiRelationSnapshot]] = {}
    for relation in snapshot.relations:
        relations_by_entity.setdefault(relation.subject_entity_id, []).append(relation)
        relations_by_entity.setdefault(relation.object_entity_id, []).append(relation)

    seen_entities: set[str] = {root_entity_id}
    seen_relations: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(root_entity_id, 0)])
    while queue:
        entity_id, depth = queue.popleft()
        if depth >= GRAPH_CAPS.max_depth:
            continue
        for relation in sorted(
            relations_by_entity.get(entity_id, []),
            key=lambda item: (
                item.relation_type,
                item.subject_entity_id,
                item.object_entity_id,
                item.relation_id,
            ),
        ):
            seen_relations.add(relation.relation_id)
            for next_entity_id in (relation.subject_entity_id, relation.object_entity_id):
                if next_entity_id not in seen_entities:
                    seen_entities.add(next_entity_id)
                    queue.append((next_entity_id, depth + 1))

    entities = sorted(
        (entity for entity in snapshot.entities if entity.entity_id in seen_entities),
        key=lambda item: (item.canonical_name, item.entity_id),
    )
    relations = sorted(
        (relation for relation in snapshot.relations if relation.relation_id in seen_relations),
        key=lambda item: (
            item.subject_entity_id,
            item.relation_type,
            item.object_entity_id,
            item.relation_id,
        ),
    )
    claims = sorted(
        (claim for claim in snapshot.claims if root_entity_id in claim.source_span_id),
        key=lambda item: (item.normalized_claim_text, item.claim_id),
    )
    truncated = False
    reasons: list[str] = []
    if len(entities) > GRAPH_CAPS.max_entities_per_neighborhood:
        entities = entities[: GRAPH_CAPS.max_entities_per_neighborhood]
        truncated = True
        reasons.append(f"{GRAPH_CAPS.truncation_marker}:entities")
    if len(relations) > GRAPH_CAPS.max_relations_per_neighborhood:
        relations = relations[: GRAPH_CAPS.max_relations_per_neighborhood]
        truncated = True
        reasons.append(f"{GRAPH_CAPS.truncation_marker}:relations")
    if len(claims) > GRAPH_CAPS.max_claims_per_entity:
        claims = claims[: GRAPH_CAPS.max_claims_per_entity]
        truncated = True
        reasons.append(f"{GRAPH_CAPS.truncation_marker}:claims")

    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "entity_id": root_entity_id,
        "tenant_id": snapshot.tenant_id,
        "depth": GRAPH_CAPS.max_depth,
        "caps": {
            "max_entities_per_neighborhood": GRAPH_CAPS.max_entities_per_neighborhood,
            "max_relations_per_neighborhood": GRAPH_CAPS.max_relations_per_neighborhood,
            "truncation_marker": GRAPH_CAPS.truncation_marker,
        },
        "entities": [_entity_record(entity) for entity in entities],
        "relations": [_relation_record(relation) for relation in relations],
        "claims": [_claim_record(claim, snapshot) for claim in claims],
        "truncated": truncated,
        "truncation_reason": ",".join(reasons) if reasons else None,
    }


def _build_eval_summary(snapshot: WikiExportSnapshot) -> dict[str, JsonValue]:
    statuses = [gate.status for gate in snapshot.eval_gates]
    overall_status = "not_configured"
    if any(status in {"failed", "error"} for status in statuses):
        overall_status = "failed"
    elif statuses and all(status in {"passed", "pass"} for status in statuses):
        overall_status = "passed"
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "tenant_id": snapshot.tenant_id,
        "generated_from_persisted_state_only": True,
        "gates": [
            {
                "gate_id": gate.gate_id,
                "name": gate.name,
                "status": gate.status,
                "metrics": dict(_redact_trace_metadata(gate.metrics)),
                "metadata": dict(_redact_trace_metadata(gate.metadata)),
            }
            for gate in sorted(snapshot.eval_gates, key=lambda item: (item.name, item.gate_id))
        ],
        "overall_status": overall_status,
        "summary_status": WIKI_EXPORT_MISSING_SUMMARY_STATUS,
        "summary_generation_policy": WIKI_EXPORT_SUMMARY_POLICY,
    }


def _trace_to_mapping(trace: WikiTraceSnapshot) -> dict[str, JsonValue]:
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "tenant_id": trace.tenant_id,
        "trace_id": trace.trace_id,
        "query_hash": trace.query_hash,
        "redacted_steps": [dict(_redact_trace_metadata(step)) for step in trace.redacted_steps],
        "redacted_metadata": dict(_redact_trace_metadata(trace.redacted_metadata)),
        "claim_ids": list(trace.claim_ids),
        "citation_ids": list(trace.citation_ids),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _code_file_record(file: CodeFileRecord) -> dict[str, JsonValue]:
    return {
        "file_id": file.file_id,
        "tenant_id": file.tenant_id,
        "source_root_id": file.source_root_id,
        "relative_path": file.relative_path,
        "language": file.language,
        "parse_status": file.parse_status,
        "parser_status": file.parser_status,
        "symbol_complete": file.parser_status == "parsed",
        "file_checksum": file.file_checksum,
        "size_bytes": file.size_bytes,
        "source_span": _to_json_value(file.source_span),
        "content_hash": file.content_hash,
        "parser_id": file.parser_id,
        "parser_version": file.parser_version,
        "confidence": file.confidence,
        "source": file.source,
        "provenance_evidence_ids": list(file.provenance_evidence_ids),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _code_module_record(module: CodeModuleRecord) -> dict[str, JsonValue]:
    return {
        "module_id": module.module_id,
        "tenant_id": module.tenant_id,
        "file_id": module.file_id,
        "source_root_id": module.source_root_id,
        "relative_path": module.relative_path,
        "module_path": module.module_path,
        "parser_status": module.parser_status,
        "source_span": _to_json_value(module.source_span),
        "content_hash": module.content_hash,
        "parser_id": module.parser_id,
        "parser_version": module.parser_version,
        "confidence": module.confidence,
        "source": module.source,
        "provenance_evidence_ids": list(module.provenance_evidence_ids),
        "unresolved_imports": _to_json_value(module.unresolved_imports),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _code_symbol_record(symbol: CodeSymbolRecord) -> dict[str, JsonValue]:
    return {
        "symbol_id": symbol.symbol_id,
        "tenant_id": symbol.tenant_id,
        "file_id": symbol.file_id,
        "module_id": symbol.module_id,
        "source_root_id": symbol.source_root_id,
        "relative_path": symbol.relative_path,
        "module_path": symbol.module_path,
        "symbol_path": symbol.symbol_path,
        "symbol_name": symbol.symbol_name,
        "symbol_kind": symbol.symbol_kind,
        "parser_status": symbol.parser_status,
        "source_span": _to_json_value(symbol.source_span),
        "content_hash": symbol.content_hash,
        "parser_id": symbol.parser_id,
        "parser_version": symbol.parser_version,
        "confidence": symbol.confidence,
        "source": symbol.source,
        "provenance_evidence_ids": list(symbol.provenance_evidence_ids),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _code_parser_coverage_record(files: Sequence[CodeFileRecord]) -> dict[str, JsonValue]:
    by_status: dict[str, int] = {}
    by_language: dict[str, int] = {}
    for file in files:
        by_status[file.parser_status] = by_status.get(file.parser_status, 0) + 1
        by_language[file.language] = by_language.get(file.language, 0) + 1
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "total_files": len(files),
        "parsed_files": by_status.get("parsed", 0),
        "degraded_or_unsupported_files": sum(
            count
            for status, count in by_status.items()
            if status in {"degraded", "unsupported", "parse_error"}
        ),
        "safe_skipped_counts": _safe_skipped_counts(files),
        "by_parser_status": dict(sorted(by_status.items())),
        "by_language": dict(sorted(by_language.items())),
        "redaction_profile": REDACTION_PROFILE.profile_id,
    }


def _code_file_path(file: CodeFileRecord) -> str:
    return f"code/files/{file.file_id}-{slugify_export_title(file.relative_path)}.md"


def _code_module_path(module: CodeModuleRecord) -> str:
    return f"code/modules/{module.module_id}-{slugify_export_title(module.module_path)}.md"


def _code_symbol_path(symbol: CodeSymbolRecord) -> str:
    return f"code/symbols/{symbol.symbol_id}-{slugify_export_title(symbol.symbol_path)}.md"


def _is_public_code_file(file: CodeFileRecord) -> bool:
    return file.parser_status not in {"skipped_ignored", "skipped_secret"}


def _safe_skipped_counts(files: Sequence[CodeFileRecord]) -> dict[str, JsonValue]:
    statuses = ("skipped_ignored", "skipped_secret")
    return {status: sum(1 for file in files if file.parser_status == status) for status in statuses}


def _safe_skipped_aggregate_lines(files: Sequence[CodeFileRecord]) -> list[str]:
    counts = _safe_skipped_counts(files)
    return [f"- {status}: {counts[status]}" for status in sorted(counts)]


def _degraded_file_lines(files: Sequence[CodeFileRecord]) -> list[str]:
    statuses = {"degraded", "unsupported", "parse_error", "skipped_binary", "skipped_oversize"}
    degraded = [file for file in files if file.parser_status in statuses]
    if not degraded:
        return ["- None"]
    return [
        f"- `{_markdown_text(file.relative_path)}` status=`{file.parser_status}` symbol_complete=`false` lines={_line_ref(file.source_span)}"
        for file in sorted(degraded, key=lambda item: (item.relative_path, item.file_id))
    ]


def _edge_lines(
    edges: Sequence[CodeEdgeRecord],
    files_by_id: Mapping[str, CodeFileRecord],
    modules_by_id: Mapping[str, CodeModuleRecord],
    symbols_by_id: Mapping[str, CodeSymbolRecord],
) -> list[str]:
    if not edges:
        return ["- None"]
    return [
        f"- `{edge.relation_type}` `{_markdown_text(_code_node_label(edge.source_node_id, files_by_id, modules_by_id, symbols_by_id))}` -> `{_markdown_text(_code_node_label(edge.target_node_id, files_by_id, modules_by_id, symbols_by_id))}` status=`{_markdown_text(str(edge.metadata.get('target_status', 'resolved')))}` lines={_line_ref(edge.source_span)} evidence={_evidence_ref(edge.provenance_evidence_ids)}"
        for edge in sorted(edges, key=_code_edge_sort_key)
    ]


def _unresolved_import_lines(module: CodeModuleRecord) -> list[str]:
    if not module.unresolved_imports:
        return ["- None"]
    lines: list[str] = []
    for item in sorted(
        module.unresolved_imports, key=lambda value: str(value.get("import_name", ""))
    ):
        span = _json_mapping(item.get("source_span"))
        lines.append(
            f"- `{_markdown_text(str(item.get('import_name', '')))}` status=`{_markdown_text(str(item.get('target_status', 'unresolved')))}` lines={_line_ref(span)}"
        )
    return lines


def _code_node_label(
    node_id: str,
    files_by_id: Mapping[str, CodeFileRecord],
    modules_by_id: Mapping[str, CodeModuleRecord],
    symbols_by_id: Mapping[str, CodeSymbolRecord],
) -> str:
    if node_id in symbols_by_id:
        return symbols_by_id[node_id].symbol_path
    if node_id in modules_by_id:
        return modules_by_id[node_id].module_path
    if node_id in files_by_id:
        return files_by_id[node_id].relative_path
    return node_id


def _code_edge_sort_key(edge: CodeEdgeRecord) -> tuple[str, str, str, str, str]:
    return (
        edge.relation_type,
        edge.source_node_type,
        edge.source_node_id,
        edge.target_node_type,
        edge.target_node_id,
    )


def _line_ref(span: Mapping[str, object]) -> str:
    start = span.get("start_line", "")
    end = span.get("end_line", start)
    return f"L{start}-L{end}"


def _evidence_ref(evidence_ids: Sequence[str]) -> str:
    if not evidence_ids:
        return "None"
    return ",".join(f"`{item}`" for item in sorted(evidence_ids))


def _markdown_file(path: str, markdown: str, role: str) -> WikiLogicalFile:
    return WikiLogicalFile(
        path=path,
        media_type=WIKI_EXPORT_MEDIA_TYPES[".md"],
        content=normalize_markdown(markdown).encode("utf-8"),
        content_role=role,
    )


def _json_file(path: str, value: Mapping[str, JsonValue], role: str) -> WikiLogicalFile:
    return WikiLogicalFile(
        path=path,
        media_type=WIKI_EXPORT_MEDIA_TYPES[".json"],
        content=canonical_json_bytes(value) + b"\n",
        content_role=role,
    )


def _fenced_json(value: Mapping[str, JsonValue]) -> str:
    return "```json\n" + canonical_json_bytes(value).decode("utf-8") + "\n```"


def _bullet_ids(values: Sequence[str] | tuple[str, ...]) -> list[str]:
    items = sorted(values)
    if not items:
        return ["- None"]
    return [f"- `{item}`" for item in items]


def _format_chunk(chunk: WikiChunkSnapshot) -> str:
    text = chunk.text.replace("\n", " ").strip()
    if len(text) > 240:
        text = f"{text[:237]}..."
    return f"- `{chunk.chunk_id}` occurrence={chunk.occurrence_id or 'legacy'} page={chunk.page or ''} chars={chunk.start_char_offset or ''}-{chunk.end_char_offset or ''}: {_markdown_text(text)}"


def _markdown_text(value: str) -> str:
    return html.escape(value, quote=False)


def _authority_for_review_status(status: str) -> str:
    return "authoritative" if status in {"approved", "promoted"} else "non_authoritative"


def _authority_for_lifecycle(review_status: str, lifecycle_status: str) -> str:
    if lifecycle_status in {"deleted", "invalidated", "superseded"}:
        return "non_authoritative"
    if lifecycle_status == "disputed":
        return "review_required"
    return _authority_for_review_status(review_status)


def _claim_chain_summary(
    claim: WikiClaimSnapshot, snapshot: WikiExportSnapshot | None
) -> dict[str, JsonValue]:
    incoming = tuple(
        sorted(
            (
                chain
                for chain in (snapshot.claim_chains if snapshot is not None else ())
                if chain.target_claim_id == claim.claim_id and chain.tenant_id == claim.tenant_id
            ),
            key=_claim_chain_sort_key,
        )
    )
    outgoing = tuple(
        sorted(
            (
                chain
                for chain in (snapshot.claim_chains if snapshot is not None else ())
                if chain.source_claim_id == claim.claim_id and chain.tenant_id == claim.tenant_id
            ),
            key=_claim_chain_sort_key,
        )
    )
    lifecycle_status = _claim_lifecycle_status_from_links(claim, incoming, outgoing)
    superseded_by = next(
        (chain.source_claim_id for chain in incoming if chain.link_type == "supersedes"), None
    )
    invalidated_by = tuple(
        chain.source_claim_id for chain in incoming if chain.link_type == "invalidates"
    )
    disputed_by = tuple(
        sorted(
            {
                chain.source_claim_id
                if chain.target_claim_id == claim.claim_id
                else chain.target_claim_id
                for chain in (*incoming, *outgoing)
                if chain.link_type == "contradicts"
            }
        )
    )
    return {
        "current_claim_id": superseded_by or claim.claim_id,
        "lifecycle_status": lifecycle_status,
        "superseded_by": superseded_by,
        "disputed_by": list(disputed_by),
        "invalidated_by": list(invalidated_by),
        "incoming": [_claim_chain_record(chain) for chain in incoming],
        "outgoing": [_claim_chain_record(chain) for chain in outgoing],
        "status_precedence": ["deleted", "invalidated", "superseded", "disputed", "active"],
    }


def _claim_lifecycle_status_from_links(
    claim: WikiClaimSnapshot,
    incoming: Sequence[WikiClaimChainSnapshot],
    outgoing: Sequence[WikiClaimChainSnapshot],
) -> str:
    if claim.review_status == "deleted":
        return "deleted"
    if claim.review_status == "invalidated" or any(
        chain.link_type == "invalidates" for chain in incoming
    ):
        return "invalidated"
    if claim.review_status == "superseded" or any(
        chain.link_type == "supersedes" for chain in incoming
    ):
        return "superseded"
    if claim.review_status == "contradicted" or any(
        chain.link_type == "contradicts" for chain in (*incoming, *outgoing)
    ):
        return "disputed"
    return "active"


def _claim_chain_record(chain: WikiClaimChainSnapshot) -> dict[str, JsonValue]:
    return {
        "chain_id": chain.chain_id,
        "source_claim_id": chain.source_claim_id,
        "target_claim_id": chain.target_claim_id,
        "link_type": chain.link_type,
        "status_effect": chain.status_effect,
        "source_type": chain.source_type,
        "source_event_id": chain.source_event_id,
        "reviewer_subject_id": chain.reviewer_subject_id,
        "confidence": chain.confidence,
    }


def _claim_chain_link_lines(summary: Mapping[str, JsonValue]) -> list[str]:
    links = [
        *cast(list[Mapping[str, JsonValue]], summary.get("incoming", [])),
        *cast(list[Mapping[str, JsonValue]], summary.get("outgoing", [])),
    ]
    if not links:
        return ["- None"]
    return [
        (
            f"- `{link['link_type']}` source=`{link['source_claim_id']}` "
            f"target=`{link['target_claim_id']}` status_effect=`{link['status_effect']}` "
            f"source_event_id=`{link['source_event_id']}`"
        )
        for link in sorted(
            links,
            key=lambda item: (
                str(item["link_type"]),
                str(item["target_claim_id"]),
                str(item["source_claim_id"]),
                str(item["chain_id"]),
            ),
        )
    ]


def _claim_chain_sort_key(
    chain: WikiClaimChainSnapshot,
) -> tuple[str, str, str, str]:
    return (chain.link_type, chain.target_claim_id, chain.source_claim_id, chain.chain_id)


def _group_ids(items: Sequence[Any], owner_attr: str, id_attr: str) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for item in items:
        grouped.setdefault(str(getattr(item, owner_attr)), []).append(str(getattr(item, id_attr)))
    return {key: tuple(sorted(values)) for key, values in grouped.items()}


def _tuple_from_json_array(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(sorted(str(item) for item in value))


def _relation_snapshot_from_row(row: Mapping[str, Any]) -> WikiRelationSnapshot:
    metadata = _metadata(row)
    document_id = _explicit_relation_handle(
        row.get("document_id"), metadata.get("document_id"), field_name="document_id"
    )
    source_parent_id = _explicit_relation_handle(
        row.get("source_parent_id"),
        metadata.get("source_parent_id"),
        metadata.get("parent_id"),
        field_name="source_parent_id",
    )
    chunk_id = _explicit_relation_handle(
        metadata.get("chunk_id"), metadata.get("child_chunk_id"), field_name="chunk_id"
    )
    resolved_candidate_fact_ids = _unique_string_tuple(row.get("resolved_candidate_fact_ids"))
    evidence_ids = _unique_string_tuple(
        row.get("relation_evidence_ids"),
        row.get("candidate_evidence_ids"),
    )
    occurrence_ids = _unique_string_tuple(
        row.get("relation_occurrence_ids"),
        row.get("candidate_occurrence_ids"),
    )
    provenance_status = _relation_provenance_status(
        document_id=document_id,
        source_parent_id=source_parent_id,
        chunk_id=chunk_id,
        evidence_ids=evidence_ids,
        occurrence_ids=occurrence_ids,
    )
    return WikiRelationSnapshot(
        relation_id=str(row["relation_id"]),
        tenant_id=str(row["tenant_id"]),
        relation_type=str(row["relation_type"]),
        subject_entity_id=str(row["subject_entity_id"]),
        object_entity_id=str(row["object_entity_id"]),
        confidence=float(row["confidence"]) if row["confidence"] is not None else None,
        document_id=document_id,
        source_parent_id=source_parent_id,
        chunk_id=chunk_id,
        occurrence_ids=occurrence_ids,
        provenance_status=provenance_status,
        candidate_fact_ids=resolved_candidate_fact_ids,
        claim_ids=_tuple_from_json_array(metadata.get("claim_ids")),
        evidence_ids=evidence_ids,
    )


def _relation_provenance_status(
    *,
    document_id: str | None,
    source_parent_id: str | None,
    chunk_id: str | None,
    evidence_ids: tuple[str, ...],
    occurrence_ids: tuple[str, ...],
) -> str:
    if evidence_ids or occurrence_ids:
        return "linked"
    if document_id or source_parent_id or chunk_id:
        return "metadata_only"
    return "missing"


def _explicit_relation_handle(*values: object, field_name: str) -> str | None:
    candidates = _unique_string_tuple(*values)
    if len(candidates) > 1:
        joined = ", ".join(candidates)
        raise ValueError(f"ambiguous relation provenance {field_name}: {joined}")
    return candidates[0] if candidates else None


def _unique_string_tuple(*values: object) -> tuple[str, ...]:
    items: set[str] = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            if value:
                items.add(value)
            continue
        if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
            for item in value:
                if item is not None and str(item):
                    items.add(str(item))
            continue
        if str(value):
            items.add(str(value))
    return tuple(sorted(items))


def _candidate_review_metadata(fact: WikiCandidateFactSnapshot) -> Mapping[str, JsonValue]:
    return {
        "fact_id": fact.fact_id,
        "status": fact.status,
        "reviewed_by": fact.reviewed_by,
        "reviewed_at": fact.reviewed_at,
        "promoted_relation_id": fact.promoted_relation_id,
    }


def _hash_text(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _redact_trace_steps(value: object) -> tuple[Mapping[str, JsonValue], ...]:
    if not isinstance(value, list):
        return ()
    redacted: list[Mapping[str, JsonValue]] = []
    for item in value:
        if isinstance(item, Mapping):
            redacted.append(_redact_trace_metadata(item))
    return tuple(redacted)


def _redact_trace_metadata(value: object) -> Mapping[str, JsonValue]:
    mapping = _json_mapping(value)
    blocked_fragments = (
        "secret",
        "token",
        "key",
        "credential",
        "password",
        "provider_internal",
        "image_bytes",
        "raw_image",
        "raw_query",
    )
    return {
        key: _redacted_json_value(item)
        for key, item in sorted(mapping.items())
        if not any(fragment in key.lower() for fragment in blocked_fragments)
    }


def _redacted_json_value(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return dict(_redact_trace_metadata(value))
    if isinstance(value, list):
        return [_redacted_json_value(item) for item in value]
    if isinstance(value, str) and _looks_sensitive_value(value):
        return "<redacted>"
    if isinstance(value, str) and (value.startswith("/") or "../" in value):
        return Path(value).name
    return value


def _looks_sensitive_value(value: str) -> bool:
    lowered = value.lower()
    sensitive_fragments = (
        "api_key=",
        "authorization:",
        "bearer ",
        "credential=",
        "password=",
        "secret=",
        "sk-",
        "token=",
    )
    return any(fragment in lowered for fragment in sensitive_fragments)


def _json_mapping(value: object) -> Mapping[str, JsonValue]:
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return _json_mapping(loaded)
    if not isinstance(value, Mapping):
        return {}
    return {str(key): _to_json_value(item) for key, item in value.items()}


def _metadata(row: Mapping[str, Any]) -> Mapping[str, JsonValue]:
    return _json_mapping(row.get("metadata"))


def _code_file_from_row(row: Mapping[str, Any]) -> CodeFileRecord:
    metadata = _metadata(row)
    return CodeFileRecord(
        file_id=str(row["file_id"]),
        tenant_id=str(row["tenant_id"]),
        source_root_id=str(row["repository_id"]),
        relative_path=str(row["relative_path"]),
        language=str(row["language"]),
        parse_status=str(row["parse_status"]),
        file_checksum=str(metadata.get("file_checksum", row["content_hash"])),
        size_bytes=int(row["size_bytes"] or 0),
        source_span=_code_span(metadata),
        content_hash=str(row["content_hash"]),
        parser_id=str(metadata.get("parser_id", CODE_GRAPH_PARSER_ID)),
        parser_version=str(metadata.get("parser_version", CODE_GRAPH_PARSER_VERSION)),
        parser_status=str(metadata.get("parser_status", row["parse_status"])),
        confidence=_code_float(metadata.get("confidence", CODE_GRAPH_CONFIDENCE)),
        source=str(metadata.get("source", CODE_GRAPH_SOURCE)),
        provenance_evidence_ids=_code_string_tuple(metadata.get("provenance_evidence_ids")),
        metadata=dict(metadata),
    )


def _code_module_from_row(row: Mapping[str, Any]) -> CodeModuleRecord:
    metadata = _metadata(row)
    return CodeModuleRecord(
        module_id=str(row["module_id"]),
        tenant_id=str(row["tenant_id"]),
        file_id=str(row["file_id"]),
        source_root_id=str(metadata.get("source_root_id", "")),
        relative_path=str(metadata.get("relative_path", "")),
        module_path=str(row["module_name"]),
        file_checksum=str(metadata.get("file_checksum", "")),
        source_span=_code_span(metadata),
        content_hash=str(metadata.get("content_hash", "")),
        parser_id=str(metadata.get("parser_id", CODE_GRAPH_PARSER_ID)),
        parser_version=str(metadata.get("parser_version", CODE_GRAPH_PARSER_VERSION)),
        parser_status=str(metadata.get("parser_status", "parsed")),
        confidence=_code_float(metadata.get("confidence", CODE_GRAPH_CONFIDENCE)),
        source=str(metadata.get("source", CODE_GRAPH_SOURCE)),
        provenance_evidence_ids=_code_string_tuple(metadata.get("provenance_evidence_ids")),
        unresolved_imports=_code_mapping_tuple(metadata.get("unresolved_imports")),
        metadata=dict(metadata),
    )


def _code_symbol_from_row(row: Mapping[str, Any]) -> CodeSymbolRecord:
    metadata = _metadata(row)
    return CodeSymbolRecord(
        symbol_id=str(row["symbol_id"]),
        tenant_id=str(row["tenant_id"]),
        file_id=str(row["file_id"]),
        module_id=str(row["module_id"]),
        source_root_id=str(metadata.get("source_root_id", "")),
        relative_path=str(metadata.get("relative_path", "")),
        module_path=str(metadata.get("module_path", "")),
        symbol_path=str(row["qualified_name"]),
        symbol_name=str(row["symbol_name"]),
        symbol_kind=str(row["symbol_kind"]),
        file_checksum=str(metadata.get("file_checksum", "")),
        source_span=_code_span(metadata),
        content_hash=str(metadata.get("content_hash", "")),
        parser_id=str(metadata.get("parser_id", CODE_GRAPH_PARSER_ID)),
        parser_version=str(metadata.get("parser_version", CODE_GRAPH_PARSER_VERSION)),
        parser_status=str(metadata.get("parser_status", "parsed")),
        confidence=_code_float(metadata.get("confidence", CODE_GRAPH_CONFIDENCE)),
        source=str(metadata.get("source", CODE_GRAPH_SOURCE)),
        provenance_evidence_ids=_code_string_tuple(metadata.get("provenance_evidence_ids")),
        metadata=dict(metadata),
    )


def _code_edge_from_row(row: Mapping[str, Any]) -> CodeEdgeRecord:
    metadata = _metadata(row)
    return CodeEdgeRecord(
        edge_id=str(row["edge_id"]),
        tenant_id=str(row["tenant_id"]),
        source_root_id=str(row["repository_id"]),
        relation_type=str(row["relation_type"]),
        source_node_type=str(row["source_node_type"]),
        source_node_id=str(row["source_node_id"]),
        target_node_type=str(row["target_node_type"]),
        target_node_id=str(row["target_node_id"]),
        relative_path=str(metadata.get("relative_path", "")),
        file_checksum=str(metadata.get("file_checksum", "")),
        source_span=_code_span(metadata),
        content_hash=str(metadata.get("content_hash", "")),
        parser_id=str(metadata.get("parser_id", CODE_GRAPH_PARSER_ID)),
        parser_version=str(metadata.get("parser_version", CODE_GRAPH_PARSER_VERSION)),
        parser_status=str(metadata.get("parser_status", "parsed")),
        confidence=_code_float(row["confidence"]),
        source=str(metadata.get("source", CODE_GRAPH_SOURCE)),
        provenance_evidence_ids=_code_string_tuple(metadata.get("provenance_evidence_ids")),
        metadata=dict(metadata),
    )


def _code_span(metadata: Mapping[str, JsonValue]) -> dict[str, int]:
    value = metadata.get("source_span")
    if not isinstance(value, Mapping):
        return {
            "start_line": 1,
            "end_line": 1,
            "start_column": 0,
            "end_column": 0,
            "start_char": 0,
            "end_char": 0,
            "start_byte": 0,
            "end_byte": 0,
        }
    return {str(key): int(item) for key, item in value.items() if isinstance(item, int | str)}


def _code_string_tuple(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(sorted(str(item) for item in value))


def _code_mapping_tuple(value: JsonValue) -> tuple[dict[str, object], ...]:
    if not isinstance(value, list):
        return ()
    records: list[dict[str, object]] = []
    for item in value:
        if isinstance(item, Mapping):
            records.append({str(key): object_value for key, object_value in item.items()})
    return tuple(records)


def _code_float(value: object) -> float:
    if isinstance(value, int | float | str):
        return float(value)
    return CODE_GRAPH_CONFIDENCE


def _row_public_mapping(row: Mapping[str, Any]) -> Mapping[str, JsonValue]:
    return {str(key): _to_json_value(value) for key, value in dict(row).items()}


def _to_json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        return [_to_json_value(item) for item in value]
    return str(value)
