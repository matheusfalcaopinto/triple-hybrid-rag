"""Canonical session transaction boundaries against migrated PostgreSQL."""

import asyncio
import json
from collections.abc import AsyncIterator
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from control_plane.api.routers import ingest
from control_plane.app import app
from control_plane.config import settings
from control_plane.db.models.agent import Agent
from control_plane.db.models.call import (
    Call,
    CallEngineEventInbox,
    CallEvent,
    CallRecording,
    CallTranscriptSegment,
)
from control_plane.db.models.establishment import Establishment
from control_plane.db.session import (
    ControlPlaneSession,
    close_db,
    get_engine,
    get_session_factory,
    init_db,
)
from control_plane.events.broker import EventBroker
from control_plane.services.call_service import call_service
from tests.test_call_engine_ingest import _audit_event, _event, _store_raw_event
from tests.test_call_engine_replay import _event as _replay_event
from tests.test_migrations import (
    _alembic,
    _docker,
    _require_postgres_migration_integration,
    _start_postgres,
)

CONTRACT_ROOT = Path(__file__).resolve().parents[2] / "contracts/call-engine/v2/fixtures/valid"


@pytest_asyncio.fixture
async def postgres_sessions() -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres("session-transactions")
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
    owned_volumes: list[str] = []
    try:
        # _start_postgres supplies no named mounts. These anonymous volumes
        # belong only to this newly created disposable test container.
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        _alembic("upgrade", "head", database_url=database_url)
        await init_db(database_url)
        assert get_engine().dialect.name == "postgresql"
        yield get_session_factory()
    finally:
        await close_db()
        _docker("rm", "-f", "--volumes", container_name)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed", volume, removed.stderr
            )


@pytest.mark.integration
@pytest.mark.parametrize("commit", [False, True])
async def test_nested_write_and_callback_follow_outer_transaction_postgresql(
    postgres_sessions: async_sessionmaker[ControlPlaneSession],
    commit: bool,
) -> None:
    tenant_id = str(uuid4())
    callbacks = []

    async def after_commit() -> None:
        callbacks.append(tenant_id)

    async with postgres_sessions() as session:
        await session.execute(text("SELECT 1"))
        async with session.begin_nested():
            session.add(Establishment(id=tenant_id, name="Postgres transaction tenant"))
            await session.flush()
        session.add_post_commit_callback(after_commit)
        if commit:
            await session.commit()
        else:
            await session.rollback()

    async with postgres_sessions() as observer:
        persisted = await observer.scalar(
            select(Establishment.id).where(Establishment.id == tenant_id)
        )
    assert persisted == (tenant_id if commit else None)
    assert callbacks == ([tenant_id] if commit else [])


@pytest.mark.integration
async def test_rejected_v2_handoff_leaves_no_inbox_row_postgresql(
    postgres_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "isolated-postgresql-ingest-token"
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", token)
    monkeypatch.setattr(ingest, "event_broker", EventBroker())
    headers = {"Authorization": f"Bearer {token}"}
    tenant_id, agent_id = str(uuid4()), str(uuid4())
    async with postgres_sessions() as setup:
        setup.add(Establishment(id=tenant_id, name="Postgres ingest tenant"))
        await setup.flush()
        setup.add(Agent(id=agent_id, establishment_id=tenant_id, name="Postgres ingest agent"))
        await setup.commit()

    created = json.loads((CONTRACT_ROOT / "call.created.json").read_text())
    created.update(
        event_id=str(uuid4()),
        product_call_id=str(uuid4()),
        engine_call_id=str(uuid4()),
        tenant_id=tenant_id,
        provider_call_sid=None,
    )
    created["payload"].update(agent_id=agent_id, agent_version_id=None, runtime_id=None)
    handoff = deepcopy(created)
    handoff.update(
        event_id=str(uuid4()),
        event_type="call.handoff",
        sequence=2,
        provider="fake",
        channel="browser",
        payload=json.loads((CONTRACT_ROOT / "call.handoff.requested.json").read_text())["payload"],
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        accepted = await client.post("/api/v2/ingest/call-events", json=created, headers=headers)
        assert accepted.status_code == 202, accepted.text
        rejected = await client.post("/api/v2/ingest/call-events", json=handoff, headers=headers)
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"]["code"] == "call_engine_event_conflict"

    async with postgres_sessions() as observer:
        assert await observer.get(CallEngineEventInbox, handoff["event_id"]) is None
        call = await observer.scalar(
            select(Call).where(Call.engine_call_id == created["engine_call_id"])
        )
        assert call is not None
        assert (call.provider, call.channel, call.status, call.projected_sequence) == (
            "meta",
            "whatsapp",
            "queued",
            1,
        )
        assert await observer.get(CallEngineEventInbox, created["event_id"]) is not None


async def _seed_projected_call(
    sessions: async_sessionmaker[ControlPlaneSession],
) -> tuple[str, str]:
    tenant_id, agent_id = str(uuid4()), str(uuid4())
    async with sessions() as setup:
        setup.add(Establishment(id=tenant_id, name="Projection locking tenant"))
        await setup.flush()
        setup.add(Agent(id=agent_id, establishment_id=tenant_id, name="Projection locking agent"))
        await setup.flush()
        created = _event(tenant_id=tenant_id)
        created["payload"].update(agent_id=agent_id, agent_version_id=None, runtime_id=None)
        await _store_raw_event(setup, created)
        _, count, watermark = await call_service.project_available_engine_events(
            setup, engine_call_id=created["engine_call_id"]
        )
        assert (count, watermark) == (1, 1)
        await setup.commit()
    return tenant_id, created["engine_call_id"]


@pytest.mark.integration
async def test_projection_lock_refreshes_cached_watermark_postgresql(
    postgres_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    tenant_id, engine_call_id = await _seed_projected_call(postgres_sessions)
    async with postgres_sessions() as reader:
        cached = await reader.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert cached is not None and cached.projected_sequence == 1
        async with postgres_sessions() as writer:
            await _store_raw_event(writer, _audit_event(tenant_id, 2))
            _, count, watermark = await call_service.project_available_engine_events(
                writer, engine_call_id=engine_call_id
            )
            assert (count, watermark) == (1, 2)
            await writer.commit()

        call, count, watermark = await call_service.project_available_engine_events(
            reader, engine_call_id=engine_call_id
        )
        assert call is cached
        assert (count, watermark) == (0, 2)
        await reader.commit()


@pytest.mark.integration
async def test_projection_lock_preserves_pending_call_changes_postgresql(
    postgres_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    _, engine_call_id = await _seed_projected_call(postgres_sessions)
    async with postgres_sessions() as session:
        assert session.autoflush is False
        cached = await session.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert cached is not None
        cached.sentiment_label = "positive"

        call, count, watermark = await call_service.project_available_engine_events(
            session, engine_call_id=engine_call_id
        )
        assert call is cached
        assert (count, watermark) == (0, 1)
        assert call.sentiment_label == "positive"
        await session.commit()

    async with postgres_sessions() as observer:
        call = await observer.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert call is not None and call.sentiment_label == "positive"


@pytest.mark.integration
async def test_projection_reads_suffix_after_postgresql_lock_wait(
    postgres_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    tenant_id, engine_call_id = await _seed_projected_call(postgres_sessions)
    async with postgres_sessions() as reader, postgres_sessions() as writer:
        cached = await reader.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert cached is not None and cached.projected_sequence == 1
        reader_pid = await reader.scalar(text("SELECT pg_backend_pid()"))
        await _store_raw_event(writer, _audit_event(tenant_id, 2))
        # Hold the call row lock while the second projector starts. Event 2 is
        # not visible yet, so a pre-lock inbox snapshot sees the old gap.
        call, count, watermark = await call_service.project_available_engine_events(
            writer, engine_call_id=engine_call_id
        )
        assert (count, watermark) == (1, 2)
        await _store_raw_event(reader, _audit_event(tenant_id, 3))
        waiter = asyncio.create_task(
            call_service.project_available_engine_events(reader, engine_call_id=engine_call_id)
        )
        try:
            blocked = False
            async with postgres_sessions() as observer:
                for _attempt in range(200):
                    wait_type = await observer.scalar(
                        text("SELECT wait_event_type FROM pg_stat_activity WHERE pid = :pid"),
                        {"pid": reader_pid},
                    )
                    if wait_type == "Lock":
                        blocked = True
                        break
                    await observer.rollback()
                    await asyncio.sleep(0.01)
            assert blocked, "second projector did not reach the actual PostgreSQL row lock"
            await writer.commit()
            call, count, watermark = await asyncio.wait_for(waiter, timeout=5)
            assert call is cached
            assert (count, watermark) == (1, 3)
            await reader.commit()
        finally:
            await writer.rollback()
            if not waiter.done():
                waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async with postgres_sessions() as observer:
        call = await observer.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert call is not None and call.projected_sequence == 3
        rows = list((await observer.scalars(
            select(CallEngineEventInbox).where(CallEngineEventInbox.engine_call_id == engine_call_id)
        )).all())
        assert [(row.sequence, row.projection_status) for row in sorted(rows, key=lambda row: row.sequence)] == [
            (1, "projected"), (2, "projected"), (3, "projected")
        ]


@pytest.mark.integration
@pytest.mark.parametrize("preexisting_gap", [False, True])
async def test_replay_reads_complete_history_after_postgresql_lock_wait(
    postgres_sessions: async_sessionmaker[ControlPlaneSession],
    preexisting_gap: bool,
) -> None:
    tenant_id, engine_call_id = await _seed_projected_call(postgres_sessions)
    async with postgres_sessions() as reader, postgres_sessions() as writer:
        cached = await reader.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert cached is not None and cached.projected_sequence == 1
        reader_pid = await reader.scalar(text("SELECT pg_backend_pid()"))
        assert cached.product_call_id is not None and cached.provider_call_sid is not None
        pending_events = [
            _replay_event(
                tenant_id=tenant_id,
                product_call_id=cached.product_call_id,
                engine_call_id=engine_call_id,
                provider_call_sid=cached.provider_call_sid,
                sequence=sequence,
                event_type=event_type,
            )
            for sequence, event_type in enumerate(
                ("transcript.segment", "recording.available", "call.ended"), start=2
            )
        ]
        if preexisting_gap:
            for event in pending_events[1:]:
                await _store_raw_event(writer, event)
            await writer.commit()
        for event in pending_events[:1] if preexisting_gap else pending_events:
            await _store_raw_event(writer, event)
        written, count, watermark = await call_service.project_available_engine_events(
            writer, engine_call_id=engine_call_id
        )
        assert written is not None and written.status == "completed"
        assert (count, watermark) == (3, 4)
        # The writer holds the call lock and its newer history is uncommitted.
        # Replay must read that history after waiting, not reset from sequence 1.
        waiter = asyncio.create_task(
            call_service.replay_engine_events(reader, engine_call_id=engine_call_id)
        )
        try:
            blocked = False
            async with postgres_sessions() as observer:
                for _attempt in range(200):
                    wait_type = await observer.scalar(
                        text("SELECT wait_event_type FROM pg_stat_activity WHERE pid = :pid"),
                        {"pid": reader_pid},
                    )
                    if wait_type == "Lock":
                        blocked = True
                        break
                    await observer.rollback()
                    await asyncio.sleep(0.01)
            assert blocked, "replay did not reach the actual PostgreSQL row lock"
            await writer.commit()
            replayed, count = await asyncio.wait_for(waiter, timeout=5)
            assert replayed is cached
            assert (replayed.status, replayed.projected_sequence, count) == ("completed", 4, 4)
            await reader.commit()
        finally:
            await writer.rollback()
            if not waiter.done():
                waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async with postgres_sessions() as observer:
        call = await observer.scalar(select(Call).where(Call.engine_call_id == engine_call_id))
        assert call is not None
        assert (call.status, call.projected_sequence, call.duration_seconds) == ("completed", 4, 10)
        rows = list((await observer.scalars(
            select(CallEngineEventInbox)
            .where(CallEngineEventInbox.engine_call_id == engine_call_id)
            .order_by(CallEngineEventInbox.sequence)
        )).all())
        history = {row.event_id: deepcopy(row.raw_event) for row in rows}
        assert [(row.sequence, row.projection_status) for row in rows] == [
            (1, "projected"), (2, "projected"), (3, "projected"), (4, "projected")
        ]
        assert all(row.call_id == call.id for row in rows)
        for _attempt in range(2):
            events = list((await observer.scalars(
                select(CallEvent).where(CallEvent.call_id == call.id)
            )).all())
            assert len(events) == 4
            assert {event.idempotency_key for event in events} == set(history)
            transcript = (await observer.scalars(
                select(CallTranscriptSegment).where(CallTranscriptSegment.call_id == call.id)
            )).one()
            recording = (await observer.scalars(
                select(CallRecording).where(CallRecording.call_id == call.id)
            )).one()
            assert transcript.text == "Please send the confirmation."
            assert recording.recording_url == f"engine://recordings/{engine_call_id}"
            assert (call.transcript_status, call.recording_status) == ("available", "available")
            call, count = await call_service.replay_engine_events(
                observer, engine_call_id=engine_call_id
            )
            assert (call.status, call.projected_sequence, count) == ("completed", 4, 4)
            await observer.commit()
        rows = list((await observer.scalars(
            select(CallEngineEventInbox).where(CallEngineEventInbox.engine_call_id == engine_call_id)
            .execution_options(populate_existing=True)
        )).all())
        assert {row.event_id: row.raw_event for row in rows} == history
