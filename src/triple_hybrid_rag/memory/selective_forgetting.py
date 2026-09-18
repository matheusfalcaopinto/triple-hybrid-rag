"""Access-pattern-based memory pruning with TTL expiry and cold archival.

This module provides a SelectiveForgettingManager that:
- Prunes memory records past a configurable max age (TTL-based expiry).
- Archives cold records based on last-access time and a cold threshold.
- Moves candidates to an in-memory archive store rather than deleting them.
- Respects pinned records and records with active references.
- Is disabled by default (``rag_selective_forgetting_enabled=false``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Protocol

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import MemoryRecord, MemoryStatus

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {MemoryStatus.DELETED, MemoryStatus.EXPIRED}


def _comparison_time(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


class MemoryArchiveStore(Protocol):
    """Durable sink used for archived selective-forgetting records."""

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord: ...


@dataclass
class ForgettingStats:
    """Counters produced by one selective-forgetting run.

    Attributes:
        total_records: Number of records inspected.
        expired_pruned: Records pruned due to TTL / max-age expiry.
        cold_archived: Records archived due to cold-access threshold.
        pinned_skipped: Records skipped because they are pinned or have active refs.
        active_remaining: Records that remain active after pruning.
        disabled: Whether the feature was disabled for this run.
        reason: Human-readable reason for the outcome.
    """

    total_records: int = 0
    expired_pruned: int = 0
    cold_archived: int = 0
    pinned_skipped: int = 0
    active_remaining: int = 0
    disabled: bool = False
    reason: str = ""


@dataclass
class ForgettingResult:
    """Output of a selective-forgetting run.

    Attributes:
        active_records: Records that remain active after pruning/archiving.
        archived_records: Records that were moved to the archive store.
        stats: Counters from this run.
    """

    active_records: list[MemoryRecord] = field(default_factory=list)
    archived_records: list[MemoryRecord] = field(default_factory=list)
    stats: ForgettingStats = field(default_factory=ForgettingStats)


class SelectiveForgettingManager:
    """Manage access-pattern-based memory pruning and cold archival.

    Args:
        config: Optional RAG configuration. Defaults to ``get_settings()``.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        archive_store: MemoryArchiveStore | None = None,
    ) -> None:
        self.config = config or get_settings()
        self._archive_store = archive_store
        self._archive: dict[str, MemoryRecord] = {}
        self._access_log: dict[str, datetime] = {}

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    async def prune_expired(
        self,
        records: Sequence[MemoryRecord],
        *,
        now: datetime | None = None,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        enabled: bool | None = None,
    ) -> ForgettingResult:
        """Prune records past the configured max age (TTL-based expiry).

        Expired records are moved to the archive store (``self._archive``)
        rather than permanently deleted.

        Args:
            records: Candidate memory records.
            now: Current timestamp for age calculation.
            tenant_id: Optional tenant filter.
            subject_id: Optional subject filter.
            enabled: Optional override for the feature flag.

        Returns:
            ``ForgettingResult`` with remaining active records, archived records,
            and run statistics.
        """
        feature_enabled = (
            self.config.rag_selective_forgetting_enabled if enabled is None else enabled
        )
        if not feature_enabled:
            logger.info("Feature disabled: selective forgetting skipped")
            return ForgettingResult(
                active_records=list(records),
                stats=ForgettingStats(
                    total_records=len(records),
                    active_remaining=len(records),
                    disabled=True,
                    reason="feature_disabled",
                ),
            )

        reference_time = _comparison_time(now or datetime.utcnow())
        max_age_cutoff = reference_time - timedelta(days=self.config.rag_memory_max_age_days)

        active: list[MemoryRecord] = []
        archived: list[MemoryRecord] = []
        pinned_skipped = 0

        for record in records:
            if tenant_id is not None and record.tenant_id != tenant_id:
                active.append(record)
                continue
            if subject_id is not None and record.subject_id != subject_id:
                active.append(record)
                continue

            # Never prune terminal-status records (they are already expired/deleted).
            if record.status in _TERMINAL_STATUSES:
                active.append(record)
                continue

            # Skip pinned or active-reference records.
            if self._is_protected(record):
                active.append(record)
                pinned_skipped += 1
                continue

            # TTL expiry: record created before max_age_cutoff.
            if _comparison_time(record.created_at) < max_age_cutoff:
                archived_record = self._mark_archived(record, reference_time, "max_age_expired")
                archived.append(archived_record)
                await self._archive_record(archived_record)
                continue

            # Also expire records with explicit expires_at in the past.
            if (
                record.expires_at is not None
                and _comparison_time(record.expires_at) <= reference_time
            ):
                archived_record = self._mark_archived(record, reference_time, "expires_at_passed")
                archived.append(archived_record)
                await self._archive_record(archived_record)
                continue

            active.append(record)

        return ForgettingResult(
            active_records=active,
            archived_records=archived,
            stats=ForgettingStats(
                total_records=len(records),
                expired_pruned=len(archived),
                cold_archived=0,
                pinned_skipped=pinned_skipped,
                active_remaining=len(active),
                reason="prune_expired",
            ),
        )

    async def archive_cold(
        self,
        records: Sequence[MemoryRecord],
        *,
        now: datetime | None = None,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        enabled: bool | None = None,
    ) -> ForgettingResult:
        """Archive records not accessed within the cold threshold.

        Cold records are moved to the archive store (``self._archive``)
        rather than permanently deleted.

        Args:
            records: Candidate memory records.
            now: Current timestamp for access-age calculation.
            tenant_id: Optional tenant filter.
            subject_id: Optional subject filter.
            enabled: Optional override for the feature flag.

        Returns:
            ``ForgettingResult`` with remaining active records, archived records,
            and run statistics.
        """
        feature_enabled = (
            self.config.rag_selective_forgetting_enabled if enabled is None else enabled
        )
        if not feature_enabled:
            logger.info("Feature disabled: cold archival skipped")
            return ForgettingResult(
                active_records=list(records),
                stats=ForgettingStats(
                    total_records=len(records),
                    active_remaining=len(records),
                    disabled=True,
                    reason="feature_disabled",
                ),
            )

        reference_time = _comparison_time(now or datetime.utcnow())
        cold_cutoff = reference_time - timedelta(days=self.config.rag_memory_cold_threshold_days)

        active: list[MemoryRecord] = []
        archived: list[MemoryRecord] = []
        pinned_skipped = 0

        for record in records:
            if tenant_id is not None and record.tenant_id != tenant_id:
                active.append(record)
                continue
            if subject_id is not None and record.subject_id != subject_id:
                active.append(record)
                continue

            if record.status in _TERMINAL_STATUSES:
                active.append(record)
                continue

            if self._is_protected(record):
                active.append(record)
                pinned_skipped += 1
                continue

            last_access = self._access_log.get(record.memory_id, record.updated_at)
            if _comparison_time(last_access) < cold_cutoff:
                archived_record = self._mark_archived(record, reference_time, "cold_access")
                archived.append(archived_record)
                await self._archive_record(archived_record)
                continue

            active.append(record)

        return ForgettingResult(
            active_records=active,
            archived_records=archived,
            stats=ForgettingStats(
                total_records=len(records),
                expired_pruned=0,
                cold_archived=len(archived),
                pinned_skipped=pinned_skipped,
                active_remaining=len(active),
                reason="archive_cold",
            ),
        )

    async def get_stats(
        self,
        records: Sequence[MemoryRecord],
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        now: datetime | None = None,
    ) -> ForgettingStats:
        """Compute forgetting statistics without mutating any records.

        Args:
            records: Memory records to analyse.
            tenant_id: Optional tenant filter.
            subject_id: Optional subject filter.
            now: Current timestamp for age/cold calculations.

        Returns:
            ``ForgettingStats`` with counts of what would be pruned/archived.
        """
        reference_time = _comparison_time(now or datetime.utcnow())
        max_age_cutoff = reference_time - timedelta(days=self.config.rag_memory_max_age_days)
        cold_cutoff = reference_time - timedelta(days=self.config.rag_memory_cold_threshold_days)

        total = 0
        expired_count = 0
        cold_count = 0
        pinned_count = 0
        active_count = 0

        for record in records:
            if tenant_id is not None and record.tenant_id != tenant_id:
                continue
            if subject_id is not None and record.subject_id != subject_id:
                continue

            total += 1

            if record.status in _TERMINAL_STATUSES:
                active_count += 1
                continue

            if self._is_protected(record):
                active_count += 1
                pinned_count += 1
                continue

            is_expired = record.created_at < max_age_cutoff or (
                record.expires_at is not None and record.expires_at <= reference_time
            )
            is_cold = (
                _comparison_time(self._access_log.get(record.memory_id, record.updated_at))
                < cold_cutoff
            )

            if is_expired:
                expired_count += 1
            elif is_cold:
                cold_count += 1
            else:
                active_count += 1

        return ForgettingStats(
            total_records=total,
            expired_pruned=expired_count,
            cold_archived=cold_count,
            pinned_skipped=pinned_count,
            active_remaining=active_count,
            disabled=not self.config.rag_selective_forgetting_enabled,
            reason="stats",
        )

    # ------------------------------------------------------------------ #
    #  Access tracking (call-site responsibility)
    # ------------------------------------------------------------------ #

    def record_access(self, memory_id: str, *, at: datetime | None = None) -> None:
        """Record that a memory record was accessed.

        Args:
            memory_id: Identifier of the accessed record.
            at: Timestamp of access. Defaults to ``datetime.utcnow()``.
        """
        self._access_log[memory_id] = at or datetime.utcnow()

    # ------------------------------------------------------------------ #
    #  Archive store
    # ------------------------------------------------------------------ #

    def get_archived(self, memory_id: str) -> MemoryRecord | None:
        """Retrieve an archived record by id.

        Args:
            memory_id: Identifier of the archived record.

        Returns:
            The archived ``MemoryRecord`` or ``None``.
        """
        return self._archive.get(memory_id)

    @property
    def archive_count(self) -> int:
        """Return the number of records currently in the archive store."""
        return len(self._archive)

    def clear_archive(self) -> None:
        """Remove all records from the process-local archive cache."""
        self._archive.clear()

    async def export_archived(
        self,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> list[MemoryRecord]:
        """Return archived records, reading the durable store when available."""

        if self._archive_store is not None and tenant_id is not None and subject_id is not None:
            export_memory = getattr(self._archive_store, "export_memory", None)
            if export_memory is not None:
                records = await export_memory(
                    tenant_id=tenant_id,
                    subject_id=subject_id,
                    include_deleted=True,
                )
                return [record for record in records if self._is_archived_record(record)]

        records = list(self._archive.values())
        if tenant_id is not None:
            records = [record for record in records if record.tenant_id == tenant_id]
        if subject_id is not None:
            records = [record for record in records if record.subject_id == subject_id]
        return sorted(records, key=lambda record: (record.created_at, record.memory_id))

    async def get_archived_durable(
        self,
        memory_id: str,
        *,
        tenant_id: str,
        subject_id: str,
    ) -> MemoryRecord | None:
        """Retrieve an archived record from the durable store when configured."""

        for record in await self.export_archived(tenant_id=tenant_id, subject_id=subject_id):
            if record.memory_id == memory_id:
                return record
        return None

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    async def _archive_record(self, record: MemoryRecord) -> None:
        self._archive[record.memory_id] = record
        if self._archive_store is not None:
            await self._archive_store.put_memory(record)

    @staticmethod
    def _is_protected(record: MemoryRecord) -> bool:
        """Check if a record is pinned or has active references."""
        retention = record.retention or {}
        if retention.get("pinned"):
            return True
        if retention.get("active_references"):
            return True
        return False

    @staticmethod
    def _is_archived_record(record: MemoryRecord) -> bool:
        return record.retention.get("archived_by") == "selective_forgetting"

    @staticmethod
    def _mark_archived(record: MemoryRecord, now: datetime, reason: str) -> MemoryRecord:
        """Create a copy of the record marked as expired/archived."""
        retention = {
            **record.retention,
            "archived_by": "selective_forgetting",
            "archive_reason": reason,
        }
        compression = {**record.compression, "archived_by": "selective_forgetting"}
        return replace(
            record,
            status=MemoryStatus.EXPIRED,
            deleted_at=record.deleted_at or now,
            updated_at=now,
            retention=retention,
            compression=compression,
        )


__all__ = [
    "ForgettingResult",
    "ForgettingStats",
    "MemoryArchiveStore",
    "SelectiveForgettingManager",
]
