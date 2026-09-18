from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord, MemoryStatus
from triple_hybrid_rag.memory.selective_forgetting import SelectiveForgettingManager

NOW = datetime(2026, 5, 15, 12, 0, 0)


class RecordingArchiveStore:
    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        self.records.append(memory)
        return memory


def _memory(
    memory_id: str,
    tenant_id: str,
    text: str,
    *,
    subject_id: str = "subject-1",
    created_at: datetime | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    expires_at: datetime | None = None,
    retention: dict[str, Any] | None = None,
    compression: dict[str, Any] | None = None,
) -> MemoryRecord:
    timestamp = created_at or NOW
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        text=text,
        status=status,
        created_at=timestamp,
        updated_at=timestamp,
        expires_at=expires_at,
        retention=retention or {},
        compression=compression or {},
    )


# --------------------------------------------------------------------------- #
#  1. Feature disabled by default
# --------------------------------------------------------------------------- #


async def test_selective_forgetting_disabled_by_default_returns_records_unchanged() -> None:
    config = RAGConfig(_env_file=None)
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("r1", "tenant-a", "Record one", created_at=NOW - timedelta(days=100)),
        _memory("r2", "tenant-a", "Record two"),
    ]

    result = await manager.prune_expired(records, now=NOW)
    assert len(result.active_records) == 2
    assert result.stats.disabled is True
    assert result.stats.reason == "feature_disabled"

    result2 = await manager.archive_cold(records, now=NOW)
    assert len(result2.active_records) == 2
    assert result2.stats.disabled is True
    assert result2.stats.reason == "feature_disabled"


async def test_selective_forgetting_explicit_disabled_returns_records_unchanged() -> None:
    config = RAGConfig(_env_file=None, rag_selective_forgetting_enabled=False)
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("r1", "tenant-a", "Record one", created_at=NOW - timedelta(days=100))]

    result = await manager.prune_expired(records, now=NOW, enabled=False)
    assert result.stats.disabled is True


# --------------------------------------------------------------------------- #
#  2. prune_expired – TTL expiry
# --------------------------------------------------------------------------- #


async def test_prune_expired_removes_old_records() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("old", "tenant-a", "Old record", created_at=NOW - timedelta(days=90)),
        _memory("recent", "tenant-a", "Recent record", created_at=NOW - timedelta(days=5)),
    ]

    result = await manager.prune_expired(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "recent"
    assert len(result.archived_records) == 1
    assert result.archived_records[0].memory_id == "old"
    assert result.archived_records[0].status == MemoryStatus.EXPIRED
    assert result.stats.expired_pruned == 1
    assert result.stats.active_remaining == 1
    assert result.stats.pinned_skipped == 0


async def test_prune_expired_explicit_expires_at_in_past() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory(
            "expiring",
            "tenant-a",
            "Expiring soon",
            created_at=NOW - timedelta(days=1),
            expires_at=NOW - timedelta(hours=1),
        ),
        _memory("normal", "tenant-a", "Normal", created_at=NOW - timedelta(days=1)),
    ]

    result = await manager.prune_expired(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "normal"
    assert len(result.archived_records) == 1
    assert result.archived_records[0].memory_id == "expiring"
    assert result.archived_records[0].status == MemoryStatus.EXPIRED


async def test_prune_expired_skips_terminal_status() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory(
            "already_deleted",
            "tenant-a",
            "Already deleted",
            created_at=NOW - timedelta(days=100),
            status=MemoryStatus.DELETED,
        ),
        _memory(
            "already_expired",
            "tenant-a",
            "Already expired",
            created_at=NOW - timedelta(days=100),
            status=MemoryStatus.EXPIRED,
        ),
        _memory("active", "tenant-a", "Active", created_at=NOW - timedelta(days=5)),
    ]

    result = await manager.prune_expired(records, now=NOW)
    assert len(result.active_records) == 3
    assert result.stats.expired_pruned == 0


# --------------------------------------------------------------------------- #
#  3. archive_cold – cold access threshold
# --------------------------------------------------------------------------- #


async def test_archive_cold_removes_unaccessed_records() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=14,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("cold", "tenant-a", "Cold record", created_at=NOW - timedelta(days=60)),
        _memory("warm", "tenant-a", "Warm record", created_at=NOW - timedelta(days=5)),
    ]
    # Simulate recent access on the warm record
    manager.record_access("warm", at=NOW - timedelta(days=2))

    result = await manager.archive_cold(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "warm"
    assert len(result.archived_records) == 1
    assert result.archived_records[0].memory_id == "cold"
    assert result.stats.cold_archived == 1


async def test_archive_cold_recorded_access_preserves_recently_accessed() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("r1", "tenant-a", "Old but accessed", created_at=NOW - timedelta(days=60)),
        _memory("r2", "tenant-a", "Old not accessed", created_at=NOW - timedelta(days=60)),
    ]
    manager.record_access("r1", at=NOW - timedelta(days=1))

    result = await manager.archive_cold(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "r1"
    assert len(result.archived_records) == 1
    assert result.archived_records[0].memory_id == "r2"


async def test_archive_cold_falls_back_to_updated_at_when_no_access_recorded() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    # Record with recent updated_at should stay active
    recent = _memory("recent", "tenant-a", "Recent", created_at=NOW - timedelta(days=1))
    old = _memory("old", "tenant-a", "Old", created_at=NOW - timedelta(days=60))
    records = [old, recent]

    result = await manager.archive_cold(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "recent"
    assert len(result.archived_records) == 1
    assert result.archived_records[0].memory_id == "old"


# --------------------------------------------------------------------------- #
#  4. Pinned and active-references protection
# --------------------------------------------------------------------------- #


async def test_prune_expired_skips_pinned_records() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory(
            "pinned-old",
            "tenant-a",
            "Pinned old record",
            created_at=NOW - timedelta(days=90),
            retention={"pinned": True},
        ),
        _memory("normal-old", "tenant-a", "Normal old", created_at=NOW - timedelta(days=90)),
    ]

    result = await manager.prune_expired(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "pinned-old"
    assert result.stats.pinned_skipped == 1
    assert result.stats.expired_pruned == 1


async def test_archive_cold_skips_active_references_records() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory(
            "ref-cold",
            "tenant-a",
            "Cold with refs",
            created_at=NOW - timedelta(days=60),
            retention={"active_references": True},
        ),
        _memory("plain-cold", "tenant-a", "Plain cold", created_at=NOW - timedelta(days=60)),
    ]

    result = await manager.archive_cold(records, now=NOW)
    assert len(result.active_records) == 1
    assert result.active_records[0].memory_id == "ref-cold"
    assert result.stats.pinned_skipped == 1
    assert result.stats.cold_archived == 1


# --------------------------------------------------------------------------- #
#  5. Tenant/subject filtering
# --------------------------------------------------------------------------- #


async def test_prune_expired_respects_tenant_filter() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("old-a", "tenant-a", "Old in A", created_at=NOW - timedelta(days=90)),
        _memory("old-b", "tenant-b", "Old in B", created_at=NOW - timedelta(days=90)),
    ]

    result = await manager.prune_expired(records, now=NOW, tenant_id="tenant-a")
    # Only tenant-a was filtered for expiry; tenant-b passes through to active
    assert any(r.memory_id == "old-a" for r in result.archived_records)
    assert any(r.memory_id == "old-b" for r in result.active_records)
    assert not any(r.memory_id == "old-b" for r in result.archived_records)
    assert result.stats.expired_pruned == 1


async def test_archive_cold_respects_subject_filter() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory(
            "s1", "tenant-a", "Subj 1", subject_id="subj-1", created_at=NOW - timedelta(days=60)
        ),
        _memory(
            "s2", "tenant-a", "Subj 2", subject_id="subj-2", created_at=NOW - timedelta(days=60)
        ),
    ]

    result = await manager.archive_cold(records, now=NOW, subject_id="subj-1")
    assert len(result.archived_records) == 1
    assert result.archived_records[0].memory_id == "s1"
    # s2 should pass through unchanged
    assert any(r.memory_id == "s2" for r in result.active_records)


# --------------------------------------------------------------------------- #
#  6. Archive store
# --------------------------------------------------------------------------- #


async def test_archive_store_persists_expired_records_to_configured_sink() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    archive_store = RecordingArchiveStore()
    manager = SelectiveForgettingManager(config=config, archive_store=archive_store)
    records = [_memory("old", "tenant-a", "Old record", created_at=NOW - timedelta(days=90))]

    result = await manager.prune_expired(records, now=NOW)

    assert [record.memory_id for record in result.archived_records] == ["old"]
    assert [record.memory_id for record in archive_store.records] == ["old"]
    assert archive_store.records[0].tenant_id == "tenant-a"
    assert archive_store.records[0].retention["archive_reason"] == "max_age_expired"


async def test_archive_store_persists_cold_records_to_configured_sink() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    archive_store = RecordingArchiveStore()
    manager = SelectiveForgettingManager(config=config, archive_store=archive_store)
    records = [_memory("cold", "tenant-a", "Cold record", created_at=NOW - timedelta(days=60))]

    result = await manager.archive_cold(records, now=NOW)

    assert [record.memory_id for record in result.archived_records] == ["cold"]
    assert [record.memory_id for record in archive_store.records] == ["cold"]
    assert archive_store.records[0].retention["archive_reason"] == "cold_access"


async def test_archive_store_retrieval_and_count() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("old", "tenant-a", "Old record", created_at=NOW - timedelta(days=90))]

    _result = await manager.prune_expired(records, now=NOW)
    assert manager.archive_count == 1
    archived = manager.get_archived("old")
    assert archived is not None
    assert archived.memory_id == "old"
    assert archived.status == MemoryStatus.EXPIRED
    assert archived.retention.get("archived_by") == "selective_forgetting"


async def test_clear_archive_removes_all() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("a", "tenant-a", "A", created_at=NOW - timedelta(days=90)),
        _memory("b", "tenant-a", "B", created_at=NOW - timedelta(days=90)),
    ]
    _result = await manager.prune_expired(records, now=NOW)
    assert manager.archive_count == 2

    manager.clear_archive()
    assert manager.archive_count == 0
    assert manager.get_archived("a") is None


# --------------------------------------------------------------------------- #
#  7. get_stats – non-mutating
# --------------------------------------------------------------------------- #


async def test_get_stats_reports_expected_counts() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("expired", "tenant-a", "Old expired", created_at=NOW - timedelta(days=90)),
        _memory("cold", "tenant-a", "Cold record", created_at=NOW - timedelta(days=14)),
        _memory(
            "pinned",
            "tenant-a",
            "Pinned",
            created_at=NOW - timedelta(days=90),
            retention={"pinned": True},
        ),
        _memory("active", "tenant-a", "Active recent", created_at=NOW - timedelta(days=1)),
    ]
    manager.record_access("active", at=NOW)

    stats = await manager.get_stats(records, now=NOW)
    assert stats.total_records == 4
    assert stats.expired_pruned == 1
    assert stats.cold_archived == 1
    assert stats.pinned_skipped == 1
    assert stats.active_remaining == 2
    # get_stats is non-mutating
    assert manager.archive_count == 0


async def test_get_stats_with_disabled_config() -> None:
    config = RAGConfig(_env_file=None, rag_selective_forgetting_enabled=False)
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("r1", "tenant-a", "Test", created_at=NOW - timedelta(days=200))]

    stats = await manager.get_stats(records, now=NOW)
    assert stats.disabled is True


async def test_get_stats_respects_tenant_subject_filters() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [
        _memory("a", "tenant-a", "In A", created_at=NOW - timedelta(days=90)),
        _memory("b", "tenant-b", "In B", created_at=NOW - timedelta(days=90)),
    ]
    stats = await manager.get_stats(records, now=NOW, tenant_id="tenant-a")
    assert stats.total_records == 1


# --------------------------------------------------------------------------- #
#  8. Config defaults
# --------------------------------------------------------------------------- #


def test_config_defaults_are_correct() -> None:
    config = RAGConfig(_env_file=None)
    assert config.rag_selective_forgetting_enabled is False
    assert config.rag_memory_max_age_days == 90
    assert config.rag_memory_cold_threshold_days == 30


async def test_enabled_via_config_override() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("old", "tenant-a", "Old", created_at=NOW - timedelta(days=90))]

    result = await manager.prune_expired(records, now=NOW)
    assert result.stats.disabled is False
    assert result.stats.expired_pruned == 1


# --------------------------------------------------------------------------- #
#  9. record_access
# --------------------------------------------------------------------------- #


async def test_record_access_tracks_timestamps() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("r1", "tenant-a", "Test", created_at=NOW - timedelta(days=60))]

    # Before recording access, record should be cold
    stats_before = await manager.get_stats(records, now=NOW)
    assert stats_before.cold_archived == 1

    # Record recent access
    manager.record_access("r1", at=NOW - timedelta(hours=1))
    stats_after = await manager.get_stats(records, now=NOW)
    assert stats_after.cold_archived == 0
    assert stats_after.active_remaining == 1


# --------------------------------------------------------------------------- #
# 10. Archived record metadata
# --------------------------------------------------------------------------- #


async def test_archived_record_carries_prune_reason_in_retention() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_max_age_days=30,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("r1", "tenant-a", "Old", created_at=NOW - timedelta(days=90))]

    result = await manager.prune_expired(records, now=NOW)
    archived = result.archived_records[0]
    assert archived.retention.get("archive_reason") == "max_age_expired"
    assert archived.retention.get("archived_by") == "selective_forgetting"


async def test_archived_cold_record_carries_cold_reason_in_retention() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_selective_forgetting_enabled=True,
        rag_memory_cold_threshold_days=7,
    )
    manager = SelectiveForgettingManager(config=config)
    records = [_memory("r1", "tenant-a", "Cold", created_at=NOW - timedelta(days=60))]

    result = await manager.archive_cold(records, now=NOW)
    archived = result.archived_records[0]
    assert archived.retention.get("archive_reason") == "cold_access"
