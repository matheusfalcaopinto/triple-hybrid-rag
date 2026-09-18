from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime

FIXED_STORE_TIME = datetime(2026, 5, 14, 12, 0, 0)


def _copy_mapping(value: Mapping[str, object] | None = None) -> dict[str, object]:
    return dict(value or {})


def _require_tenant(record_tenant_id: str, tenant_id: str) -> None:
    if record_tenant_id != tenant_id:
        raise ValueError(f"tenant mismatch: record={record_tenant_id!r}, request={tenant_id!r}")


def _matches_filters(record: object, filters: Mapping[str, object] | None) -> bool:
    if not filters:
        return True
    return all(getattr(record, key, None) == value for key, value in filters.items())


@dataclass(frozen=True)
class EvalRunRecord:
    run_id: str
    tenant_id: str
    suite: str
    status: str = "pending"
    metrics: dict[str, object] = field(default_factory=dict)
    started_at: datetime = FIXED_STORE_TIME
    completed_at: datetime | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME


@dataclass(frozen=True)
class EvalGateRecord:
    gate_id: str
    tenant_id: str
    name: str
    status: str = "unknown"
    required_for: tuple[str, ...] = ()
    latest_run_id: str | None = None
    metrics: dict[str, object] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME


@dataclass(frozen=True)
class AuditEventRecord:
    event_id: str
    tenant_id: str
    actor: str
    action: str
    resource_type: str
    resource_id: str
    outcome: str
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    tenant_id: str
    namespace: str
    owner_type: str
    owner_id: str
    state: dict[str, object] = field(default_factory=dict)
    version: int = 1
    expires_at: datetime | None = None
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryStoreRecord:
    memory_id: str
    tenant_id: str
    subject_id: str
    content: str
    memory_type: str = "semantic"
    importance: float = 0.0
    embedding_id: str | None = None
    source_trace_id: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME
    deleted_at: datetime | None = None


@dataclass(frozen=True)
class VaultMetadataRecord:
    vault_id: str
    tenant_id: str
    vault_name: str
    canonical_source: str
    source_kind: str = "obsidian"
    manifest_hash: str | None = None
    last_snapshot_at: datetime | None = None
    sync_status: str = "pending"
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME


@dataclass(frozen=True)
class FeedSourceRecord:
    source_id: str
    tenant_id: str
    source_kind: str
    display_name: str
    canonical_source: str
    poll_interval_seconds: int | None = None
    is_enabled: bool = True
    last_polled_at: datetime | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME


@dataclass(frozen=True)
class FeedItemRecord:
    item_id: str
    tenant_id: str
    source_id: str
    external_id: str
    document_id: str | None = None
    title: str | None = None
    item_uri: str | None = None
    checksum: str | None = None
    status: str = "pending"
    published_at: datetime | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    tenant_id: str
    subject_id: str
    state: dict[str, object] = field(default_factory=dict)
    last_trace_id: str | None = None
    expires_at: datetime | None = None
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RateLimitBucketRecord:
    bucket_id: str
    tenant_id: str
    subject_id: str
    action: str
    window_start: datetime
    window_seconds: int
    used_count: int
    limit_count: int
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: datetime = FIXED_STORE_TIME
    updated_at: datetime = FIXED_STORE_TIME

    @property
    def remaining(self) -> int:
        return max(self.limit_count - self.used_count, 0)

    @property
    def is_allowed(self) -> bool:
        return self.used_count <= self.limit_count


class FakeEvalGateStore:
    def __init__(self) -> None:
        self.runs: dict[str, EvalRunRecord] = {}
        self.gates: dict[str, EvalGateRecord] = {}

    async def create_run(self, record: EvalRunRecord) -> EvalRunRecord:
        self.runs[record.run_id] = record
        return record

    async def get_run(self, tenant_id: str, run_id: str) -> EvalRunRecord | None:
        record = self.runs.get(run_id)
        return record if record and record.tenant_id == tenant_id else None

    async def update_run(self, tenant_id: str, run_id: str, **updates: object) -> EvalRunRecord:
        record = self.runs[run_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, **updates)
        self.runs[run_id] = updated
        return updated

    async def delete_run(self, tenant_id: str, run_id: str) -> bool:
        record = await self.get_run(tenant_id, run_id)
        if record is None:
            return False
        del self.runs[run_id]
        return True

    async def list_runs(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[EvalRunRecord]:
        return [
            record
            for record in self.runs.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]

    async def create_gate(self, record: EvalGateRecord) -> EvalGateRecord:
        self.gates[record.gate_id] = record
        return record

    async def get_gate(self, tenant_id: str, gate_id: str) -> EvalGateRecord | None:
        record = self.gates.get(gate_id)
        return record if record and record.tenant_id == tenant_id else None

    async def get_gate_by_name(self, tenant_id: str, name: str) -> EvalGateRecord | None:
        for record in self.gates.values():
            if record.tenant_id == tenant_id and record.name == name:
                return record
        return None

    async def update_gate(self, tenant_id: str, gate_id: str, **updates: object) -> EvalGateRecord:
        record = self.gates[gate_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.gates[gate_id] = updated
        return updated

    async def delete_gate(self, tenant_id: str, gate_id: str) -> bool:
        record = await self.get_gate(tenant_id, gate_id)
        if record is None:
            return False
        del self.gates[gate_id]
        return True

    async def list_gates(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[EvalGateRecord]:
        return [
            record
            for record in self.gates.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]


class FakeAuditEventStore:
    def __init__(self) -> None:
        self.events: list[AuditEventRecord] = []

    async def create(self, record: AuditEventRecord) -> AuditEventRecord:
        self.events.append(record)
        return record

    async def get(self, tenant_id: str, event_id: str) -> AuditEventRecord | None:
        for record in self.events:
            if record.tenant_id == tenant_id and record.event_id == event_id:
                return record
        return None

    async def update(self, tenant_id: str, event_id: str, **updates: object) -> AuditEventRecord:
        _ = (tenant_id, event_id, updates)
        raise TypeError("audit events are append-only and cannot be updated")

    async def delete(self, tenant_id: str, event_id: str) -> bool:
        _ = (tenant_id, event_id)
        raise TypeError("audit events are append-only and cannot be deleted")

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[AuditEventRecord]:
        return [
            record
            for record in self.events
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]


class FakeCheckpointStore:
    def __init__(self) -> None:
        self.records: dict[str, CheckpointRecord] = {}

    async def create(self, record: CheckpointRecord) -> CheckpointRecord:
        self.records[record.checkpoint_id] = record
        return record

    async def get(self, tenant_id: str, checkpoint_id: str) -> CheckpointRecord | None:
        record = self.records.get(checkpoint_id)
        return record if record and record.tenant_id == tenant_id else None

    async def load(
        self, tenant_id: str, namespace: str, owner_type: str, owner_id: str
    ) -> CheckpointRecord | None:
        for record in self.records.values():
            if (
                record.tenant_id == tenant_id
                and record.namespace == namespace
                and record.owner_type == owner_type
                and record.owner_id == owner_id
            ):
                return record
        return None

    async def save(
        self,
        tenant_id: str,
        namespace: str,
        owner_type: str,
        owner_id: str,
        state: Mapping[str, object],
        metadata: Mapping[str, object] | None = None,
    ) -> CheckpointRecord:
        existing = await self.load(tenant_id, namespace, owner_type, owner_id)
        if existing is None:
            checkpoint_id = f"{tenant_id}:{namespace}:{owner_type}:{owner_id}"
            record = CheckpointRecord(
                checkpoint_id=checkpoint_id,
                tenant_id=tenant_id,
                namespace=namespace,
                owner_type=owner_type,
                owner_id=owner_id,
                state=_copy_mapping(state),
                metadata=_copy_mapping(metadata),
            )
        else:
            record = replace(
                existing,
                state=_copy_mapping(state),
                version=existing.version + 1,
                updated_at=FIXED_STORE_TIME,
                metadata=_copy_mapping(metadata) if metadata is not None else existing.metadata,
            )
        self.records[record.checkpoint_id] = record
        return record

    async def update(
        self, tenant_id: str, checkpoint_id: str, **updates: object
    ) -> CheckpointRecord:
        record = self.records[checkpoint_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.records[checkpoint_id] = updated
        return updated

    async def delete(self, tenant_id: str, checkpoint_id: str) -> bool:
        record = await self.get(tenant_id, checkpoint_id)
        if record is None:
            return False
        del self.records[checkpoint_id]
        return True

    async def delete_owner(
        self, tenant_id: str, namespace: str, owner_type: str, owner_id: str
    ) -> bool:
        record = await self.load(tenant_id, namespace, owner_type, owner_id)
        if record is None:
            return False
        del self.records[record.checkpoint_id]
        return True

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[CheckpointRecord]:
        return [
            record
            for record in self.records.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]


class FakeMemoryStore:
    def __init__(self) -> None:
        self.records: dict[str, MemoryStoreRecord] = {}

    async def create(self, record: MemoryStoreRecord) -> MemoryStoreRecord:
        self.records[record.memory_id] = record
        return record

    async def get(self, tenant_id: str, memory_id: str) -> MemoryStoreRecord | None:
        record = self.records.get(memory_id)
        if record is None or record.tenant_id != tenant_id or record.deleted_at is not None:
            return None
        return record

    async def update(self, tenant_id: str, memory_id: str, **updates: object) -> MemoryStoreRecord:
        record = self.records[memory_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.records[memory_id] = updated
        return updated

    async def delete(self, tenant_id: str, memory_id: str) -> bool:
        record = await self.get(tenant_id, memory_id)
        if record is None:
            return False
        self.records[memory_id] = replace(record, deleted_at=FIXED_STORE_TIME)
        return True

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[MemoryStoreRecord]:
        return [
            record
            for record in self.records.values()
            if record.tenant_id == tenant_id
            and record.deleted_at is None
            and _matches_filters(record, filters)
        ]

    async def search(
        self, tenant_id: str, query: str, top_k: int = 10, subject_id: str | None = None
    ) -> list[MemoryStoreRecord]:
        query_lower = query.lower()
        candidates = await self.list(
            tenant_id, {"subject_id": subject_id} if subject_id is not None else None
        )
        matches = [record for record in candidates if query_lower in record.content.lower()]
        return sorted(matches, key=lambda record: record.importance, reverse=True)[:top_k]


class FakeVaultMetadataStore:
    def __init__(self) -> None:
        self.records: dict[str, VaultMetadataRecord] = {}

    async def create(self, record: VaultMetadataRecord) -> VaultMetadataRecord:
        self.records[record.vault_id] = record
        return record

    async def get(self, tenant_id: str, vault_id: str) -> VaultMetadataRecord | None:
        record = self.records.get(vault_id)
        return record if record and record.tenant_id == tenant_id else None

    async def get_by_source(
        self, tenant_id: str, source_kind: str, canonical_source: str
    ) -> VaultMetadataRecord | None:
        for record in self.records.values():
            if (
                record.tenant_id == tenant_id
                and record.source_kind == source_kind
                and record.canonical_source == canonical_source
            ):
                return record
        return None

    async def update(self, tenant_id: str, vault_id: str, **updates: object) -> VaultMetadataRecord:
        record = self.records[vault_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.records[vault_id] = updated
        return updated

    async def delete(self, tenant_id: str, vault_id: str) -> bool:
        record = await self.get(tenant_id, vault_id)
        if record is None:
            return False
        del self.records[vault_id]
        return True

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[VaultMetadataRecord]:
        return [
            record
            for record in self.records.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]


class FakeFeedSourceStore:
    def __init__(self) -> None:
        self.sources: dict[str, FeedSourceRecord] = {}
        self.items: dict[str, FeedItemRecord] = {}

    async def create(self, record: FeedSourceRecord) -> FeedSourceRecord:
        self.sources[record.source_id] = record
        return record

    async def get(self, tenant_id: str, source_id: str) -> FeedSourceRecord | None:
        record = self.sources.get(source_id)
        return record if record and record.tenant_id == tenant_id else None

    async def update(self, tenant_id: str, source_id: str, **updates: object) -> FeedSourceRecord:
        record = self.sources[source_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.sources[source_id] = updated
        return updated

    async def delete(self, tenant_id: str, source_id: str) -> bool:
        record = await self.get(tenant_id, source_id)
        if record is None:
            return False
        del self.sources[source_id]
        self.items = {
            item_id: item
            for item_id, item in self.items.items()
            if not (item.tenant_id == tenant_id and item.source_id == source_id)
        }
        return True

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[FeedSourceRecord]:
        return [
            record
            for record in self.sources.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]

    async def create_item(self, record: FeedItemRecord) -> FeedItemRecord:
        source = await self.get(record.tenant_id, record.source_id)
        if source is None:
            raise KeyError(f"unknown feed source for tenant: {record.source_id}")
        self.items[record.item_id] = record
        return record

    async def get_item(self, tenant_id: str, item_id: str) -> FeedItemRecord | None:
        record = self.items.get(item_id)
        return record if record and record.tenant_id == tenant_id else None

    async def update_item(self, tenant_id: str, item_id: str, **updates: object) -> FeedItemRecord:
        record = self.items[item_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.items[item_id] = updated
        return updated

    async def delete_item(self, tenant_id: str, item_id: str) -> bool:
        record = await self.get_item(tenant_id, item_id)
        if record is None:
            return False
        del self.items[item_id]
        return True

    async def list_items(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[FeedItemRecord]:
        return [
            record
            for record in self.items.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]


class FakeSessionStore:
    def __init__(self) -> None:
        self.records: dict[str, SessionRecord] = {}

    async def create(self, record: SessionRecord) -> SessionRecord:
        self.records[record.session_id] = record
        return record

    async def get(self, tenant_id: str, session_id: str) -> SessionRecord | None:
        record = self.records.get(session_id)
        return record if record and record.tenant_id == tenant_id else None

    async def update(self, tenant_id: str, session_id: str, **updates: object) -> SessionRecord:
        record = self.records[session_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.records[session_id] = updated
        return updated

    async def delete(self, tenant_id: str, session_id: str) -> bool:
        record = await self.get(tenant_id, session_id)
        if record is None:
            return False
        del self.records[session_id]
        return True

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[SessionRecord]:
        return [
            record
            for record in self.records.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]


class FakeRateLimitStore:
    def __init__(self) -> None:
        self.records: dict[str, RateLimitBucketRecord] = {}

    def bucket_id(
        self,
        tenant_id: str,
        subject_id: str,
        action: str,
        window_start: datetime,
        window_seconds: int,
    ) -> str:
        return f"{tenant_id}:{subject_id}:{action}:{window_start.isoformat()}:{window_seconds}"

    async def create(self, record: RateLimitBucketRecord) -> RateLimitBucketRecord:
        self.records[record.bucket_id] = record
        return record

    async def get(self, tenant_id: str, bucket_id: str) -> RateLimitBucketRecord | None:
        record = self.records.get(bucket_id)
        return record if record and record.tenant_id == tenant_id else None

    async def update(
        self, tenant_id: str, bucket_id: str, **updates: object
    ) -> RateLimitBucketRecord:
        record = self.records[bucket_id]
        _require_tenant(record.tenant_id, tenant_id)
        updated = replace(record, updated_at=FIXED_STORE_TIME, **updates)
        self.records[bucket_id] = updated
        return updated

    async def delete(self, tenant_id: str, bucket_id: str) -> bool:
        record = await self.get(tenant_id, bucket_id)
        if record is None:
            return False
        del self.records[bucket_id]
        return True

    async def list(
        self, tenant_id: str, filters: Mapping[str, object] | None = None
    ) -> list[RateLimitBucketRecord]:
        return [
            record
            for record in self.records.values()
            if record.tenant_id == tenant_id and _matches_filters(record, filters)
        ]

    async def consume(
        self,
        tenant_id: str,
        subject_id: str,
        action: str,
        window_start: datetime,
        window_seconds: int,
        limit_count: int,
        cost: int = 1,
        metadata: Mapping[str, object] | None = None,
    ) -> RateLimitBucketRecord:
        bucket_id = self.bucket_id(tenant_id, subject_id, action, window_start, window_seconds)
        existing = await self.get(tenant_id, bucket_id)
        if existing is None:
            record = RateLimitBucketRecord(
                bucket_id=bucket_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                action=action,
                window_start=window_start,
                window_seconds=window_seconds,
                used_count=cost,
                limit_count=limit_count,
                metadata=_copy_mapping(metadata),
            )
        else:
            record = replace(
                existing,
                used_count=existing.used_count + cost,
                limit_count=limit_count,
                updated_at=FIXED_STORE_TIME,
                metadata=_copy_mapping(metadata) if metadata is not None else existing.metadata,
            )
        self.records[bucket_id] = record
        return record


@dataclass
class FakeStoreFactory:
    eval_gates: FakeEvalGateStore = field(default_factory=FakeEvalGateStore)
    audit_events: FakeAuditEventStore = field(default_factory=FakeAuditEventStore)
    checkpoints: FakeCheckpointStore = field(default_factory=FakeCheckpointStore)
    memory: FakeMemoryStore = field(default_factory=FakeMemoryStore)
    vault_metadata: FakeVaultMetadataStore = field(default_factory=FakeVaultMetadataStore)
    feed_sources: FakeFeedSourceStore = field(default_factory=FakeFeedSourceStore)
    sessions: FakeSessionStore = field(default_factory=FakeSessionStore)
    rate_limits: FakeRateLimitStore = field(default_factory=FakeRateLimitStore)

    @property
    def stores(self) -> Sequence[object]:
        return (
            self.eval_gates,
            self.audit_events,
            self.checkpoints,
            self.memory,
            self.vault_metadata,
            self.feed_sources,
            self.sessions,
            self.rate_limits,
        )
