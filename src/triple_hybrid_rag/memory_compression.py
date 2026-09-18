"""Deterministic temporal-memory compression.

This module compresses tenant- and subject-scoped temporal memory records without
calling external LLMs or crossing into corpus graph state. It supports:

- Extractive summarization that preserves facts and metadata.
- Scoped chunk merging for related memory records.
- Stale pruning based on age, expiry, and deletion status.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class MemoryCompressionStats:
    """Counters produced by one compression run."""

    input_count: int
    output_count: int
    stale_pruned: int
    merged_count: int
    summary_count: int
    disabled: bool = False
    reason: str = "compressed"


@dataclass(frozen=True)
class MemoryCompressionResult:
    """Compressed records plus deterministic run metadata."""

    records: list[MemoryRecord]
    pruned_records: list[MemoryRecord] = field(default_factory=list)
    stats: MemoryCompressionStats = field(
        default_factory=lambda: MemoryCompressionStats(
            input_count=0,
            output_count=0,
            stale_pruned=0,
            merged_count=0,
            summary_count=0,
        )
    )


class MemoryCompressor:
    """Compress temporal memory records with safe disabled defaults.

    Args:
        config: Optional RAG configuration. Defaults to ``get_settings()``.
        max_summary_chars: Target maximum characters for each summary record.
        min_merge_records: Minimum same-boundary records required before merging.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        max_summary_chars: int = 280,
        min_merge_records: int = 2,
    ) -> None:
        self.config = config or get_settings()
        self.max_summary_chars = max(80, max_summary_chars)
        self.min_merge_records = max(2, min_merge_records)

    def compress(
        self,
        records: Sequence[MemoryRecord],
        *,
        now: datetime | None = None,
        cutoff: datetime | None = None,
        enabled: bool | None = None,
    ) -> MemoryCompressionResult:
        """Return compressed memory records without mutating input records.

        Args:
            records: Candidate memory records from one or more tenants/subjects.
            now: Current timestamp used for deterministic tests and age cutoff.
            cutoff: Optional explicit stale cutoff. Overrides config age days.
            enabled: Optional call-level override for the feature flag.

        Returns:
            Compression output and run counters. When disabled, records are
            returned unchanged with ``reason='feature_disabled'``.
        """

        input_records = list(records)
        feature_enabled = self.config.rag_memory_compression_enabled if enabled is None else enabled
        if not feature_enabled:
            logger.info("Feature disabled: memory compression skipped")
            return MemoryCompressionResult(
                records=input_records,
                stats=MemoryCompressionStats(
                    input_count=len(input_records),
                    output_count=len(input_records),
                    stale_pruned=0,
                    merged_count=0,
                    summary_count=0,
                    disabled=True,
                    reason="feature_disabled",
                ),
            )

        reference_time = now or datetime.utcnow()
        stale_cutoff = cutoff or reference_time - timedelta(
            days=self.config.rag_memory_max_age_days
        )
        active_records, pruned_records = self._prune_stale(
            input_records, stale_cutoff, reference_time
        )
        compressed_records = self._merge_groups(active_records, reference_time)
        summary_count = sum(
            1 for record in compressed_records if record.scope == MemoryScope.COMPRESSION
        )

        return MemoryCompressionResult(
            records=compressed_records,
            pruned_records=pruned_records,
            stats=MemoryCompressionStats(
                input_count=len(input_records),
                output_count=len(compressed_records),
                stale_pruned=len(pruned_records),
                merged_count=max(0, len(active_records) - len(compressed_records)),
                summary_count=summary_count,
            ),
        )

    def summarize_group(
        self,
        records: Sequence[MemoryRecord],
        *,
        now: datetime | None = None,
    ) -> MemoryRecord:
        """Create one deterministic summary record for one scoped group."""

        if not records:
            raise ValueError("Cannot summarize an empty memory group")
        ordered_records = sorted(records, key=lambda record: (record.created_at, record.memory_id))
        first = ordered_records[0]
        summary_text = self._summarize_text(ordered_records)
        created_at = min(record.created_at for record in ordered_records)
        updated_at = now or max(record.updated_at for record in ordered_records)
        source_ids = [record.memory_id for record in ordered_records]
        compression = {
            "strategy": "deterministic_extractive",
            "source_memory_ids": source_ids,
            "source_count": len(ordered_records),
            "original_chars": sum(len(record.text) for record in ordered_records),
            "summary_chars": len(summary_text),
        }
        metadata = self._merge_metadata(ordered_records)
        metadata.update(
            {
                "compressed_from_count": len(ordered_records),
                "source_scope": first.scope.value,
                "source_memory_ids": source_ids,
                "tenant_id": first.tenant_id,
                "subject_id": first.subject_id,
            }
        )

        return MemoryRecord(
            memory_id=self._summary_id(ordered_records),
            tenant_id=first.tenant_id,
            subject_id=first.subject_id,
            scope=MemoryScope.COMPRESSION,
            status=MemoryStatus.TRUSTED,
            text=summary_text,
            fact_key=first.fact_key or "memory.summary",
            fact_value=summary_text,
            session_id=first.session_id,
            agent_id=first.agent_id,
            source_trace_id=first.source_trace_id,
            confidence=min(record.confidence for record in ordered_records),
            evidence_links=[link for record in ordered_records for link in record.evidence_links],
            metadata=metadata,
            compression=compression,
            retention={"source_retention": [record.retention for record in ordered_records]},
            created_at=created_at,
            updated_at=updated_at,
        )

    def _prune_stale(
        self,
        records: Sequence[MemoryRecord],
        cutoff: datetime,
        now: datetime,
    ) -> tuple[list[MemoryRecord], list[MemoryRecord]]:
        active_records: list[MemoryRecord] = []
        pruned_records: list[MemoryRecord] = []
        for record in records:
            if record.status in _TERMINAL_STATUSES or self._is_expired(record, now):
                pruned_records.append(self._mark_pruned(record, now, "terminal_or_expired"))
                continue
            if record.created_at < cutoff:
                pruned_records.append(self._mark_pruned(record, now, "max_age_exceeded"))
                continue
            active_records.append(record)
        return active_records, pruned_records

    def _merge_groups(self, records: Sequence[MemoryRecord], now: datetime) -> list[MemoryRecord]:
        output: list[MemoryRecord] = []
        grouped: dict[tuple[str, str, MemoryScope, str], list[MemoryRecord]] = {}
        for record in records:
            if record.scope == MemoryScope.COMPRESSION:
                output.append(record)
                continue
            grouped.setdefault(self._group_key(record), []).append(record)

        for group_records in grouped.values():
            ordered_records = sorted(
                group_records, key=lambda record: (record.created_at, record.memory_id)
            )
            if len(ordered_records) < self.min_merge_records:
                output.extend(ordered_records)
                continue
            output.append(self.summarize_group(ordered_records, now=now))
        return sorted(
            output,
            key=lambda record: (
                record.tenant_id,
                record.subject_id,
                record.created_at,
                record.memory_id,
            ),
        )

    def _summarize_text(self, records: Sequence[MemoryRecord]) -> str:
        original_chars = sum(len(record.text) for record in records)
        target_chars = min(self.max_summary_chars, max(40, original_chars - 1))
        facts = [
            self._fact_line(record) for record in records if record.fact_key and record.fact_value
        ]
        sentences: list[str] = []
        for record in records:
            sentences.extend(self._sentences(record.text))

        summary_parts: list[str] = []
        for part in [*facts, *sentences]:
            normalized = " ".join(part.split())
            if normalized and normalized not in summary_parts:
                summary_parts.append(normalized)
            candidate = "; ".join(summary_parts)
            if len(candidate) >= target_chars:
                break

        summary = "; ".join(summary_parts) or "Memory summary unavailable"
        if len(summary) <= target_chars:
            return summary
        return f"{summary[: target_chars - 3].rstrip()}..."

    def _fact_line(self, record: MemoryRecord) -> str:
        return f"{record.fact_key}: {record.fact_value}"

    def _sentences(self, text: str) -> list[str]:
        return [sentence.strip() for sentence in _SENTENCE_RE.split(text) if sentence.strip()]

    def _merge_metadata(self, records: Sequence[MemoryRecord]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        keywords: set[str] = set()
        for record in records:
            for key, value in record.metadata.items():
                if key == "keywords":
                    keywords.update(self._metadata_values(value))
                elif key not in merged:
                    merged[key] = value
        if keywords:
            merged["keywords"] = sorted(keywords)
        return merged

    def _metadata_values(self, value: Any) -> set[str]:
        if isinstance(value, str):
            return {item.strip() for item in value.split(",") if item.strip()}
        if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
            return {str(item).strip() for item in value if str(item).strip()}
        return set()

    def _group_key(self, record: MemoryRecord) -> tuple[str, str, MemoryScope, str]:
        topic = self._topic(record)
        return (record.tenant_id, record.subject_id, record.scope, topic)

    def _topic(self, record: MemoryRecord) -> str:
        if record.fact_key:
            return record.fact_key
        keywords = self._metadata_values(record.metadata.get("keywords", ""))
        if keywords:
            return sorted(keywords)[0]
        terms = [term.lower().strip(".,:;!?()[]{}\"'") for term in record.text.split()]
        return " ".join(term for term in terms if term)[:64]

    def _summary_id(self, records: Sequence[MemoryRecord]) -> str:
        payload = "|".join(
            [records[0].tenant_id, records[0].subject_id, records[0].scope.value]
            + sorted(record.memory_id for record in records)
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return f"memory_compression:{digest}"

    def _is_expired(self, record: MemoryRecord, now: datetime) -> bool:
        return record.expires_at is not None and record.expires_at <= now

    def _mark_pruned(self, record: MemoryRecord, now: datetime, reason: str) -> MemoryRecord:
        retention = {**record.retention, "pruned_by": "memory_compression", "prune_reason": reason}
        compression = {**record.compression, "pruned_by": "memory_compression"}
        return replace(
            record,
            status=MemoryStatus.EXPIRED,
            deleted_at=record.deleted_at or now,
            updated_at=now,
            retention=retention,
            compression=compression,
        )


def compress_memory_records(
    records: Sequence[MemoryRecord],
    *,
    config: RAGConfig | None = None,
    now: datetime | None = None,
    cutoff: datetime | None = None,
    enabled: bool | None = None,
) -> MemoryCompressionResult:
    """Convenience wrapper around ``MemoryCompressor.compress``."""

    return MemoryCompressor(config).compress(records, now=now, cutoff=cutoff, enabled=enabled)


__all__ = [
    "MemoryCompressionResult",
    "MemoryCompressionStats",
    "MemoryCompressor",
    "compress_memory_records",
]
