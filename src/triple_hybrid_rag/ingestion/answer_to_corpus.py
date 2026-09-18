"""Answer-to-Corpus: high-confidence answers become searchable facts.

The default corpus is an in-memory index for local/library use. When an
asyncpg-compatible pool is supplied, accepted answers are also filed into the
existing ``rag_workflow_jobs`` durable table using an idempotency key. This
keeps answer filing replay-safe without creating a parallel storage surface.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from time import time
from typing import Any

from triple_hybrid_rag.config import RAGConfig

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\w']+")

DEFAULT_CONFIDENCE_THRESHOLD = 0.7
ANSWER_TO_CORPUS_WORKFLOW = "answer_to_corpus"
ANSWER_TO_CORPUS_COMPLETED_STEP = "file_answer"
ANSWER_TO_CORPUS_COLLECTION = "answer-corpus"


@dataclass(frozen=True)
class CorpusEntry:
    """A single searchable fact in the answer corpus.

    Args:
        entry_id: Stable unique identifier for this corpus entry.
        answer_text: The answer text stored as a searchable fact.
        confidence: Confidence score for this answer (0.0–1.0).
        sources: Document or chunk IDs that support this answer.
        metadata: Arbitrary caller metadata.
        timestamp: Unix timestamp when the entry was ingested.
        tenant_id: Tenant owner when filed durably.
        subject_id: Server/user subject when filed durably.
        status: Lifecycle status for durable filing.
    """

    entry_id: str
    answer_text: str
    confidence: float
    sources: tuple[str, ...]
    metadata: dict[str, str]
    timestamp: float
    tenant_id: str = ""
    subject_id: str = ""
    status: str = "completed"


class AnswerToCorpus:
    """Answer corpus that promotes high-confidence answers to searchable facts.

    With no ``pool`` this behaves exactly as an in-memory token-overlap corpus.
    With a tenant-scoped PostgreSQL pool it also persists accepted answers in
    ``rag_workflow_jobs`` as idempotent filing jobs.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        confidence_threshold: float | None = None,
        *,
        pool: Any | None = None,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        collection: str = ANSWER_TO_CORPUS_COLLECTION,
        ingestion_service_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        self.tenant_id = _optional_scope_value(tenant_id)
        self.subject_id = _optional_scope_value(subject_id)
        self.collection = collection
        self._ingestion_service_factory = ingestion_service_factory
        self._confidence_threshold: float = (
            confidence_threshold
            if confidence_threshold is not None
            else (
                config.rag_answer_corpus_confidence_threshold
                if config
                else DEFAULT_CONFIDENCE_THRESHOLD
            )
        )
        self._entries: dict[str, CorpusEntry] = {}
        self._tokenized: dict[str, frozenset[str]] = {}

    @property
    def enabled(self) -> bool:
        """Return whether the answer corpus is enabled via config."""
        if self.config is None:
            return True
        return bool(self.config.rag_answer_corpus_enabled)

    @property
    def confidence_threshold(self) -> float:
        """Minimum confidence for an answer to be searchable."""
        return self._confidence_threshold

    def is_searchable(self, confidence: float) -> bool:
        """Return ``True`` when an answer with the given confidence should be indexed.

        Args:
            confidence: A confidence score in the range 0.0–1.0.

        Returns:
            Whether the confidence meets or exceeds the configured threshold.
        """
        return confidence >= self._confidence_threshold

    async def ingest_answer(
        self,
        answer_text: str,
        confidence: float,
        sources: Sequence[str] | None = None,
        metadata: dict[str, str] | None = None,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        """Store a high-confidence answer as a searchable fact.

        Args:
            answer_text: The answer content to index.
            confidence: Confidence score (0.0–1.0). Must meet the threshold
                defined by ``is_searchable``.
            sources: Optional document or chunk identifiers supporting this answer.
            metadata: Optional arbitrary key-value metadata.
            tenant_id: Tenant owner for durable filing. Required when ``pool`` is configured.
            subject_id: Subject owner for durable filing. Required when ``pool`` is configured.
            idempotency_key: Optional replay key. If omitted, a stable key is derived.

        Returns:
            The unique entry ID for the stored fact.

        Raises:
            ValueError: When the answer cannot be indexed or durable scope is missing.
        """
        if not self.enabled:
            msg = "Answer corpus is disabled (rag_answer_corpus_enabled=False)"
            raise ValueError(msg)

        normalized_answer = answer_text.strip() if answer_text else ""
        if not normalized_answer:
            raise ValueError("answer_text must be non-empty")

        if not self.is_searchable(confidence):
            raise ValueError(
                f"Confidence {confidence:.2f} is below threshold {self._confidence_threshold:.2f}; "
                "answer will not be indexed"
            )

        metadata_copy = _public_entry_metadata(metadata or {})
        sources_tuple = tuple(sources) if sources else ()
        effective_tenant = _effective_scope("tenant_id", tenant_id, self.tenant_id, self.pool)
        effective_subject = _effective_scope("subject_id", subject_id, self.subject_id, self.pool)
        replay_key = idempotency_key or (metadata or {}).get("idempotency_key")
        replay_key = replay_key or _stable_idempotency_key(
            answer_text=normalized_answer,
            confidence=confidence,
            sources=sources_tuple,
            metadata=metadata_copy,
            tenant_id=effective_tenant,
            subject_id=effective_subject,
        )
        entry_id = _entry_id_from_key(replay_key)
        entry = CorpusEntry(
            entry_id=entry_id,
            answer_text=normalized_answer,
            confidence=confidence,
            sources=sources_tuple,
            metadata=metadata_copy,
            timestamp=time(),
            tenant_id=effective_tenant,
            subject_id=effective_subject,
        )
        if self.pool is not None:
            entry = await self._persist_entry(entry, replay_key)
        self._index_entry(entry)
        logger.info("Ingested answer %s (confidence=%.2f)", entry.entry_id, confidence)
        return entry.entry_id

    async def search_corpus(
        self,
        query: str,
        limit: int = 10,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> list[CorpusEntry]:
        """Search the corpus for answers matching *query*.

        Uses simple token overlap (fraction of query tokens found in each
        answer). Results are returned in descending order of overlap score.
        """
        if self.pool is not None:
            await self.load_durable_entries(tenant_id=tenant_id, subject_id=subject_id)
        if not self._entries:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        effective_tenant = _optional_scope_value(tenant_id) or self.tenant_id
        effective_subject = _optional_scope_value(subject_id) or self.subject_id
        scored: list[tuple[float, CorpusEntry]] = []
        for entry_id, entry in self._entries.items():
            if effective_tenant and entry.tenant_id and entry.tenant_id != effective_tenant:
                continue
            if effective_subject and entry.subject_id and entry.subject_id != effective_subject:
                continue
            if entry.status != "completed":
                continue
            entry_tokens = self._tokenized[entry_id]
            if not entry_tokens:
                continue
            overlap = len(query_tokens & entry_tokens)
            score = overlap / len(query_tokens)
            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda pair: (-pair[0], -pair[1].timestamp, pair[1].entry_id))
        return [entry for _, entry in scored[:limit]]

    async def load_durable_entries(
        self,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        include_deleted: bool = False,
    ) -> list[CorpusEntry]:
        """Hydrate the local search index from durable filed-answer jobs."""

        if self.pool is None:
            return list(self._entries.values())
        effective_tenant = _effective_scope("tenant_id", tenant_id, self.tenant_id, self.pool)
        effective_subject = _effective_scope("subject_id", subject_id, self.subject_id, self.pool)
        statuses = ("completed", "cancelled") if include_deleted else ("completed",)
        async with _acquire_connection(self.pool, tenant_id=effective_tenant) as conn:
            rows = await conn.fetch(
                """
                SELECT job_id, tenant_id, status, payload, metadata, created_at, updated_at
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND metadata->>'subject_id' = $3
                  AND status = ANY($4::text[])
                ORDER BY updated_at DESC, job_id ASC
                """,
                effective_tenant,
                ANSWER_TO_CORPUS_WORKFLOW,
                effective_subject,
                list(statuses),
            )
        self._drop_scope_entries(effective_tenant, effective_subject)
        entries = [_entry_from_row(row) for row in rows]
        for entry in entries:
            self._index_entry(entry)
        return entries

    async def delete_entry(
        self,
        entry_id: str,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> bool:
        """Mark a durable filed answer as deleted/cancelled and remove it from search."""

        if not entry_id.strip():
            raise ValueError("entry_id must be non-empty")
        if self.pool is None:
            existed = entry_id in self._entries
            self._entries.pop(entry_id, None)
            self._tokenized.pop(entry_id, None)
            return existed
        effective_tenant = _effective_scope("tenant_id", tenant_id, self.tenant_id, self.pool)
        effective_subject = _effective_scope("subject_id", subject_id, self.subject_id, self.pool)
        deleted_at = datetime.now(UTC).isoformat()
        async with _acquire_connection(self.pool, tenant_id=effective_tenant) as conn:
            result = await conn.execute(
                """
                UPDATE rag_workflow_jobs
                SET status = 'cancelled',
                    metadata = metadata || $4::jsonb,
                    updated_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1
                  AND job_id = $2
                  AND workflow_name = $3
                  AND metadata->>'subject_id' = $5
                  AND status <> 'cancelled'
                """,
                effective_tenant,
                entry_id,
                ANSWER_TO_CORPUS_WORKFLOW,
                _json_payload({"lifecycle": "deleted", "deleted_at": deleted_at}),
                effective_subject,
            )
            changed = _rows_changed(result) > 0
            if changed:
                await self._mark_canonical_entry_deleted(
                    conn,
                    tenant_id=effective_tenant,
                    subject_id=effective_subject,
                    entry_id=entry_id,
                    deleted_at=deleted_at,
                )
        if changed:
            self._entries.pop(entry_id, None)
            self._tokenized.pop(entry_id, None)
        return changed

    @property
    def size(self) -> int:
        """Number of entries currently in the corpus."""
        return len(self._entries)

    def clear(self) -> None:
        """Remove local indexed entries (useful for testing)."""
        self._entries.clear()
        self._tokenized.clear()

    async def _persist_entry(self, entry: CorpusEntry, idempotency_key: str) -> CorpusEntry:
        existing = await self._load_persisted_entry_by_key(entry.tenant_id, idempotency_key)
        if existing is not None:
            return existing

        canonical_result = await self._ingest_canonical_entry(entry)
        if not getattr(canonical_result, "success", False):
            error = getattr(canonical_result, "error", None) or "canonical answer ingestion failed"
            raise RuntimeError(str(error))

        payload = _entry_payload(entry)
        canonical_source_uri = _answer_source_uri(
            tenant_id=entry.tenant_id, subject_id=entry.subject_id, entry_id=entry.entry_id
        )
        metadata = {
            **entry.metadata,
            "capability": "filing_answers_back_into_corpus",
            "canonical_job_id": getattr(
                canonical_result, "job_id", _canonical_job_id(entry.entry_id)
            ),
            "canonical_source_uri": canonical_source_uri,
            "canonical_document_id": _canonical_document_id(canonical_result),
            "canonical_ingestion_success": "true",
            "collection": self.collection,
            "idempotency_key": idempotency_key,
            "lifecycle": "active",
            "subject_id": entry.subject_id,
            "source_count": str(len(entry.sources)),
        }
        async with _acquire_connection(self.pool, tenant_id=entry.tenant_id) as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step,
                    completed_steps, payload, metadata, attempts, error, max_attempts,
                    idempotency_key, updated_at
                ) VALUES (
                    $1, $2, $3, 'completed', NULL, $4::jsonb, $5::jsonb, $6::jsonb,
                    '{}'::jsonb, NULL, 1, $7, CURRENT_TIMESTAMP
                )
                ON CONFLICT (tenant_id, workflow_name, idempotency_key)
                WHERE idempotency_key IS NOT NULL
                DO UPDATE SET updated_at = rag_workflow_jobs.updated_at
                RETURNING job_id, tenant_id, status, payload, metadata, created_at, updated_at
                """,
                entry.entry_id,
                entry.tenant_id,
                ANSWER_TO_CORPUS_WORKFLOW,
                _json_payload([ANSWER_TO_CORPUS_COMPLETED_STEP]),
                _json_payload(payload),
                _json_payload(metadata),
                idempotency_key,
            )
        if row is None:
            raise RuntimeError("Answer-to-corpus filing did not return a durable row")
        return _entry_from_row(row)

    async def _load_persisted_entry_by_key(
        self, tenant_id: str, idempotency_key: str
    ) -> CorpusEntry | None:
        async with _acquire_connection(self.pool, tenant_id=tenant_id) as conn:
            row = await conn.fetchrow(
                """
                SELECT job_id, tenant_id, status, payload, metadata, created_at, updated_at
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND idempotency_key = $3
                ORDER BY updated_at DESC, job_id ASC
                LIMIT 1
                """,
                tenant_id,
                ANSWER_TO_CORPUS_WORKFLOW,
                idempotency_key,
            )
        return _entry_from_row(row) if row is not None else None

    async def _ingest_canonical_entry(self, entry: CorpusEntry) -> Any:
        service = self._make_ingestion_service(entry.tenant_id)
        source_uri = _answer_source_uri(
            tenant_id=entry.tenant_id, subject_id=entry.subject_id, entry_id=entry.entry_id
        )
        return await service.ingest_text(
            entry.answer_text,
            tenant_id=entry.tenant_id,
            collection=self.collection,
            title=f"Answer corpus entry {entry.entry_id}",
            source_uri=source_uri,
            source_kind=_text_source_kind(),
            source_metadata={
                **entry.metadata,
                "answer_corpus_entry_id": entry.entry_id,
                "answer_confidence": entry.confidence,
                "answer_source_refs": list(entry.sources),
                "answer_source_refs_verified": False,
                "claim_verified": False,
                "subject_id": entry.subject_id,
                "source_uri": source_uri,
            },
            job_id=_canonical_job_id(entry.entry_id),
            subject_id=entry.subject_id,
            resume=True,
        )

    def _make_ingestion_service(self, tenant_id: str) -> Any:
        if self._ingestion_service_factory is not None:
            return self._ingestion_service_factory(
                config=self.config,
                pool=self.pool,
                tenant_id=tenant_id,
                collection=self.collection,
            )
        from triple_hybrid_rag.ingestion.service import CanonicalIngestionService

        return CanonicalIngestionService(
            config=self.config,
            pool=self.pool,
            tenant_id=tenant_id,
            collection=self.collection,
        )

    async def _mark_canonical_entry_deleted(
        self,
        conn: Any,
        *,
        tenant_id: str,
        subject_id: str,
        entry_id: str,
        deleted_at: str,
    ) -> None:
        source_uri = _answer_source_uri(
            tenant_id=tenant_id, subject_id=subject_id, entry_id=entry_id
        )
        deleted_metadata = {
            "answer_corpus_entry_id": entry_id,
            "answer_corpus_lifecycle": "deleted",
            "answer_corpus_deleted_at": deleted_at,
        }
        source_rows = await conn.fetch(
            """
            SELECT document_id, source_id
            FROM rag_document_sources
            WHERE tenant_id = $1
              AND canonical_source = $2
            """,
            tenant_id,
            source_uri,
        )
        if not source_rows:
            source_rows = await conn.fetch(
                """
                SELECT id AS document_id, source_id
                FROM rag_documents
                WHERE tenant_id = $1
                  AND (file_path = $2 OR metadata->>'source_uri' = $2)
                """,
                tenant_id,
                source_uri,
            )
        for row in source_rows:
            document_id = row["document_id"]
            source_id = str(row["source_id"])
            await conn.execute(
                """
                UPDATE rag_document_sources
                SET metadata = COALESCE(metadata, '{}'::jsonb) || $4::jsonb
                WHERE tenant_id = $1
                  AND document_id = $2
                  AND source_id = $3
                """,
                tenant_id,
                document_id,
                source_id,
                _json_payload(deleted_metadata),
            )
            await conn.execute(
                """
                UPDATE rag_chunk_occurrences
                SET metadata = (
                    COALESCE(metadata, '{}'::jsonb)
                    - 'source_id'
                    - 'source_ids'
                ) || jsonb_build_object(
                    'source_ids',
                    (
                        SELECT COALESCE(jsonb_agg(to_jsonb(source_id) ORDER BY source_id), '[]'::jsonb)
                        FROM (
                            SELECT DISTINCT source_id
                            FROM jsonb_array_elements_text(
                                COALESCE(metadata->'source_ids', '[]'::jsonb)
                                || CASE
                                    WHEN metadata ? 'source_id'
                                    THEN jsonb_build_array(metadata->>'source_id')
                                    ELSE '[]'::jsonb
                                END
                            ) AS occurrence_source_aliases(source_id)
                            WHERE source_id <> $3
                        ) AS remaining_source_aliases
                    ),
                    'source_id',
                    (
                        SELECT to_jsonb(source_id)
                        FROM (
                            SELECT DISTINCT source_id
                            FROM jsonb_array_elements_text(
                                COALESCE(metadata->'source_ids', '[]'::jsonb)
                                || CASE
                                    WHEN metadata ? 'source_id'
                                    THEN jsonb_build_array(metadata->>'source_id')
                                    ELSE '[]'::jsonb
                                END
                            ) AS occurrence_source_aliases(source_id)
                            WHERE source_id <> $3
                            ORDER BY source_id
                            LIMIT 1
                        ) AS primary_remaining_source_alias
                    )
                )
                WHERE tenant_id = $1
                  AND document_id = $2
                """,
                tenant_id,
                document_id,
                source_id,
            )
            await conn.execute(
                """
                DELETE FROM rag_document_sources
                WHERE tenant_id = $1
                  AND document_id = $2
                  AND source_id = $3
                """,
                tenant_id,
                document_id,
                source_id,
            )
            active_answer_sources = await conn.fetchval(
                """
                SELECT count(*)
                FROM rag_document_sources
                WHERE tenant_id = $1
                  AND document_id = $2
                  AND metadata ? 'answer_corpus_entry_id'
                  AND COALESCE(metadata->>'answer_corpus_lifecycle', 'active') <> 'deleted'
                """,
                tenant_id,
                document_id,
            )
            if active_answer_sources:
                continue
            await conn.execute(
                """
                DELETE FROM rag_document_collections
                WHERE tenant_id = $1
                  AND document_id = $2
                  AND collection = $3
                """,
                tenant_id,
                document_id,
                self.collection,
            )
            active_collections = await conn.fetchval(
                """
                SELECT count(*)
                FROM rag_document_collections
                WHERE tenant_id = $1
                  AND document_id = $2
                """,
                tenant_id,
                document_id,
            )
            if active_collections:
                continue
            await conn.execute(
                """
                UPDATE rag_documents
                SET ingestion_status = 'deleted',
                    metadata = COALESCE(metadata, '{}'::jsonb) || $3::jsonb,
                    updated_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1
                  AND id = $2
                """,
                tenant_id,
                document_id,
                _json_payload(deleted_metadata),
            )

    def _drop_scope_entries(self, tenant_id: str, subject_id: str) -> None:
        stale_ids = [
            entry_id
            for entry_id, entry in self._entries.items()
            if entry.tenant_id == tenant_id and entry.subject_id == subject_id
        ]
        for entry_id in stale_ids:
            self._entries.pop(entry_id, None)
            self._tokenized.pop(entry_id, None)

    def _index_entry(self, entry: CorpusEntry) -> None:
        self._entries[entry.entry_id] = entry
        self._tokenized[entry.entry_id] = _tokenize(entry.answer_text)


def _answer_source_uri(*, tenant_id: str, subject_id: str, entry_id: str) -> str:
    return f"answer://{_source_uri_part(tenant_id)}/{_source_uri_part(subject_id)}/{_source_uri_part(entry_id)}"


def _source_uri_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._~:-]", "_", value.strip()) or "_"


def _canonical_job_id(entry_id: str) -> str:
    return f"{entry_id}:canonical-ingestion"


def _canonical_document_id(result: Any) -> str:
    receipt = getattr(result, "receipt", None)
    if receipt is not None:
        document_id = getattr(receipt, "document_id", None)
        if document_id:
            return str(document_id)
    metadata = getattr(result, "metadata", None)
    if isinstance(metadata, Mapping):
        document_id = metadata.get("document_id")
        if document_id:
            return str(document_id)
    return ""


def _text_source_kind() -> Any:
    from triple_hybrid_rag.types import SourceKind

    return SourceKind.TEXT


def _tokenize(text: str) -> frozenset[str]:
    """Lowercase token set from text.

    Handles punctuation and whitespace via ``_TOKEN_RE``.
    """
    tokens = {m.group().lower() for m in _TOKEN_RE.finditer(text)}
    return frozenset(tokens)


_RESERVED_ENTRY_METADATA_KEYS = frozenset({"tenant_id", "subject_id", "lifecycle"})


def _public_entry_metadata(metadata: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(key): str(value)
        for key, value in metadata.items()
        if str(key) not in _RESERVED_ENTRY_METADATA_KEYS
    }


def _optional_scope_value(value: str | None) -> str:
    return value.strip() if value and value.strip() else ""


def _effective_scope(name: str, supplied: str | None, configured: str, pool: Any | None) -> str:
    value = _optional_scope_value(supplied) or configured
    if not value and pool is not None:
        raise ValueError(f"{name} is required for durable answer corpus filing")
    return value


def _stable_idempotency_key(
    *,
    answer_text: str,
    confidence: float,
    sources: Sequence[str],
    metadata: Mapping[str, str],
    tenant_id: str,
    subject_id: str,
) -> str:
    payload = {
        "answer_text": answer_text,
        "confidence": round(confidence, 6),
        "metadata": dict(sorted(metadata.items())),
        "sources": list(sources),
        "subject_id": subject_id,
        "tenant_id": tenant_id,
        "version": "answer-to-corpus/v1",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"answer_to_corpus:{hashlib.sha256(raw).hexdigest()}"


def _entry_id_from_key(idempotency_key: str) -> str:
    digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:32]
    return f"answer_corpus:{digest}"


def _entry_payload(entry: CorpusEntry) -> dict[str, Any]:
    return {
        "entry_id": entry.entry_id,
        "answer_text": entry.answer_text,
        "confidence": entry.confidence,
        "sources": list(entry.sources),
        "metadata": dict(entry.metadata),
        "timestamp": entry.timestamp,
        "tenant_id": entry.tenant_id,
        "subject_id": entry.subject_id,
        "status": entry.status,
    }


def _entry_from_row(row: Mapping[str, Any]) -> CorpusEntry:
    payload = _json_value(row.get("payload"), {})
    metadata = _json_value(row.get("metadata"), {})
    if not isinstance(payload, Mapping):
        raise ValueError("Durable answer-to-corpus payload is not an object")
    if not isinstance(metadata, Mapping):
        metadata = {}
    raw_entry_metadata = payload.get("metadata")
    entry_metadata: Mapping[str, Any] = (
        raw_entry_metadata if isinstance(raw_entry_metadata, Mapping) else {}
    )
    status = str(row.get("status") or payload.get("status") or "completed")
    lifecycle = str(metadata.get("lifecycle") or "")
    if lifecycle == "deleted":
        status = "deleted"
    return CorpusEntry(
        entry_id=str(payload.get("entry_id") or row.get("job_id")),
        answer_text=str(payload.get("answer_text") or ""),
        confidence=float(payload.get("confidence") or 0.0),
        sources=tuple(str(item) for item in payload.get("sources") or ()),
        metadata={str(key): str(value) for key, value in dict(entry_metadata).items()},
        timestamp=float(payload.get("timestamp") or _timestamp(row.get("created_at"))),
        tenant_id=str(row.get("tenant_id") or payload.get("tenant_id") or ""),
        subject_id=str(payload.get("subject_id") or metadata.get("subject_id") or ""),
        status=status,
    )


@asynccontextmanager
async def _acquire_connection(pool: Any, *, tenant_id: str) -> AsyncIterator[Any]:
    if hasattr(pool, "for_tenant"):
        async with pool.for_tenant(tenant_id).acquire() as conn:
            yield conn
        return
    if hasattr(pool, "acquire"):
        async with pool.acquire() as conn:
            yield conn
        return
    yield pool


def _json_payload(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _json_value(value: Any, fallback: Any) -> Any:
    if value is None:
        return fallback
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return fallback
    return value


def _timestamp(value: Any) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    return time()


def _rows_changed(result: str) -> int:
    try:
        return int(result.rsplit(" ", 1)[-1])
    except (IndexError, ValueError):
        return 0
