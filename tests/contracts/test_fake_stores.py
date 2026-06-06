from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType

import pytest


def _load_fake_stores() -> ModuleType:
    module_path = Path(__file__).with_name("fake_stores.py")
    spec = importlib.util.spec_from_file_location("contract_fake_stores", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_fake_stores = _load_fake_stores()
_fake_store_items = vars(_fake_stores)

AuditEventRecord = _fake_store_items["AuditEventRecord"]
CheckpointRecord = _fake_store_items["CheckpointRecord"]
EvalGateRecord = _fake_store_items["EvalGateRecord"]
EvalRunRecord = _fake_store_items["EvalRunRecord"]
FakeStoreFactory = _fake_store_items["FakeStoreFactory"]
FeedItemRecord = _fake_store_items["FeedItemRecord"]
FeedSourceRecord = _fake_store_items["FeedSourceRecord"]
MemoryStoreRecord = _fake_store_items["MemoryStoreRecord"]
RateLimitBucketRecord = _fake_store_items["RateLimitBucketRecord"]
SessionRecord = _fake_store_items["SessionRecord"]
VaultMetadataRecord = _fake_store_items["VaultMetadataRecord"]


async def test_fake_store_factory_creates_all_no_infra_stores() -> None:
    factory = FakeStoreFactory()

    assert len(factory.stores) == 8
    assert factory.eval_gates.runs == {}
    assert factory.audit_events.events == []
    assert factory.checkpoints.records == {}
    assert factory.memory.records == {}
    assert factory.vault_metadata.records == {}
    assert factory.feed_sources.sources == {}
    assert factory.sessions.records == {}
    assert factory.rate_limits.records == {}


async def test_eval_gate_store_tracks_runs_gates_and_tenant_isolation() -> None:
    store = FakeStoreFactory().eval_gates

    run = await store.create_run(
        EvalRunRecord(run_id="run-1", tenant_id="tenant-a", suite="retrieval", status="running")
    )
    gate = await store.create_gate(
        EvalGateRecord(
            gate_id="gate-1",
            tenant_id="tenant-a",
            name="bm25",
            required_for=("bm25",),
            latest_run_id=run.run_id,
        )
    )

    assert await store.get_run("tenant-a", "run-1") == run
    assert await store.get_run("tenant-b", "run-1") is None
    assert await store.get_gate("tenant-a", "gate-1") == gate
    assert await store.get_gate_by_name("tenant-a", "bm25") == gate
    assert await store.list_runs("tenant-a", {"suite": "retrieval"}) == [run]
    assert await store.list_gates("tenant-b") == []

    updated_run = await store.update_run("tenant-a", "run-1", status="passing")
    updated_gate = await store.update_gate("tenant-a", "gate-1", status="passing")

    assert updated_run.status == "passing"
    assert updated_gate.status == "passing"
    assert await store.delete_gate("tenant-b", "gate-1") is False
    assert await store.delete_run("tenant-a", "run-1") is True


async def test_audit_store_is_append_only_and_tenant_filtered() -> None:
    store = FakeStoreFactory().audit_events
    event = AuditEventRecord(
        event_id="event-1",
        tenant_id="tenant-a",
        actor="user:1",
        action="read",
        resource_type="document",
        resource_id="doc-1",
        outcome="allow",
    )
    other_event = AuditEventRecord(
        event_id="event-2",
        tenant_id="tenant-b",
        actor="user:2",
        action="read",
        resource_type="document",
        resource_id="doc-1",
        outcome="allow",
    )

    await store.create(event)
    await store.create(other_event)

    assert await store.get("tenant-a", "event-1") == event
    assert await store.get("tenant-b", "event-1") is None
    assert await store.list("tenant-a", {"resource_id": "doc-1"}) == [event]

    with pytest.raises(TypeError):
        await store.update("tenant-a", "event-1", outcome="deny")
    with pytest.raises(TypeError):
        await store.delete("tenant-a", "event-1")


async def test_checkpoint_store_saves_loads_versions_and_deletes_by_owner() -> None:
    store = FakeStoreFactory().checkpoints

    created = await store.save("tenant-a", "ingest", "document", "doc-1", {"step": 1})
    updated = await store.save("tenant-a", "ingest", "document", "doc-1", {"step": 2})
    foreign = CheckpointRecord(
        checkpoint_id="checkpoint-foreign",
        tenant_id="tenant-b",
        namespace="ingest",
        owner_type="document",
        owner_id="doc-1",
    )
    await store.create(foreign)

    assert created.version == 1
    assert updated.version == 2
    assert updated.state == {"step": 2}
    assert await store.load("tenant-a", "ingest", "document", "doc-1") == updated
    assert await store.list("tenant-b") == [foreign]
    assert await store.delete_owner("tenant-a", "ingest", "document", "doc-1") is True
    assert await store.load("tenant-a", "ingest", "document", "doc-1") is None


async def test_memory_store_supports_crud_search_soft_delete_and_tenant_filters() -> None:
    store = FakeStoreFactory().memory
    memory = MemoryStoreRecord(
        memory_id="memory-1",
        tenant_id="tenant-a",
        subject_id="subject-1",
        content="refund receipt required",
        importance=0.8,
    )
    other_memory = MemoryStoreRecord(
        memory_id="memory-2",
        tenant_id="tenant-b",
        subject_id="subject-1",
        content="refund receipt required",
    )

    await store.create(memory)
    await store.create(other_memory)

    updated = await store.update("tenant-a", "memory-1", importance=1.0)

    assert updated.importance == 1.0
    assert await store.get("tenant-b", "memory-1") is None
    assert await store.search("tenant-a", "receipt", subject_id="subject-1") == [updated]
    assert await store.delete("tenant-a", "memory-1") is True
    assert await store.get("tenant-a", "memory-1") is None
    assert await store.list("tenant-a") == []


async def test_vault_feed_and_session_stores_support_crud_and_filters() -> None:
    factory = FakeStoreFactory()
    vault = VaultMetadataRecord(
        vault_id="vault-1",
        tenant_id="tenant-a",
        vault_name="Knowledge",
        canonical_source="/vault",
    )
    source = FeedSourceRecord(
        source_id="source-1",
        tenant_id="tenant-a",
        source_kind="rss",
        display_name="Updates",
        canonical_source="https://example.test/rss",
    )
    item = FeedItemRecord(
        item_id="item-1",
        tenant_id="tenant-a",
        source_id="source-1",
        external_id="external-1",
        title="Release notes",
    )
    session = SessionRecord(
        session_id="session-1",
        tenant_id="tenant-a",
        subject_id="user:1",
        state={"query": "refund"},
    )

    await factory.vault_metadata.create(vault)
    await factory.feed_sources.create(source)
    await factory.feed_sources.create_item(item)
    await factory.sessions.create(session)

    assert await factory.vault_metadata.get_by_source("tenant-a", "obsidian", "/vault") == vault
    assert await factory.vault_metadata.list("tenant-b") == []
    assert await factory.feed_sources.get("tenant-a", "source-1") == source
    assert await factory.feed_sources.list_items("tenant-a", {"source_id": "source-1"}) == [item]
    assert await factory.feed_sources.get_item("tenant-b", "item-1") is None
    assert await factory.sessions.list("tenant-a", {"subject_id": "user:1"}) == [session]

    updated_vault = await factory.vault_metadata.update("tenant-a", "vault-1", sync_status="ready")
    updated_item = await factory.feed_sources.update_item("tenant-a", "item-1", status="indexed")
    updated_session = await factory.sessions.update(
        "tenant-a", "session-1", state={"query": "updated"}
    )

    assert updated_vault.sync_status == "ready"
    assert updated_item.status == "indexed"
    assert updated_session.state == {"query": "updated"}
    assert await factory.feed_sources.delete("tenant-a", "source-1") is True
    assert await factory.feed_sources.list_items("tenant-a") == []
    assert await factory.sessions.delete("tenant-a", "session-1") is True


async def test_rate_limit_store_models_bucket_counters_per_tenant_subject_action_window() -> None:
    store = FakeStoreFactory().rate_limits
    window_start = datetime(2026, 5, 14, 12, 0, 0)
    seeded_bucket = RateLimitBucketRecord(
        bucket_id="seeded",
        tenant_id="tenant-b",
        subject_id="user:1",
        action="query",
        window_start=window_start,
        window_seconds=60,
        used_count=1,
        limit_count=2,
    )

    await store.create(seeded_bucket)
    first = await store.consume("tenant-a", "user:1", "query", window_start, 60, limit_count=2)
    second = await store.consume("tenant-a", "user:1", "query", window_start, 60, limit_count=2)
    third = await store.consume("tenant-a", "user:1", "query", window_start, 60, limit_count=2)

    assert first.used_count == 1
    assert second.remaining == 0
    assert second.is_allowed is True
    assert third.used_count == 3
    assert third.is_allowed is False
    assert await store.list("tenant-a", {"action": "query"}) == [third]
    assert await store.list("tenant-b") == [seeded_bucket]
    assert await store.delete("tenant-a", third.bucket_id) is True
