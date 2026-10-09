"""PostgreSQL checks for the agent simulation durability migration."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException, Response
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from control_plane.api.routers.simulations import (
    create_agent_simulation,
    create_simulation_turn,
    create_simulation_voice_ticket,
    get_simulation_by_request_key,
    get_simulation_turn_by_request_key,
)
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, CallToolLog
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.schemas.simulation import SimulationCreateRequest, SimulationTurnRequest
from control_plane.services.call_engine import (
    AgentSimulationResult,
    SimulationTurnResult,
    SimulationVoiceResult,
    StartSimulationVoiceCommand,
)
from tests.test_migrations import (
    _alembic,
    _docker,
    _require_postgres_migration_integration,
    _start_postgres,
)


@asynccontextmanager
async def _agent_simulation_database(
    name_prefix: str,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres(name_prefix)
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
    db_engine = create_async_engine(database_url)
    owned_volumes: list[str] = []
    try:
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        _alembic("upgrade", "head", database_url=database_url)
        yield async_sessionmaker(db_engine, expire_on_commit=False)
    finally:
        await db_engine.dispose()
        _docker("rm", "-f", "--volumes", container_name, check=False)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed",
                volume,
                removed.stderr,
            )


@asynccontextmanager
async def _agent_simulation_database_at_revision(
    name_prefix: str,
    revision: str,
) -> AsyncIterator[tuple[str, async_sessionmaker[AsyncSession]]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres(name_prefix)
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
    db_engine = create_async_engine(database_url)
    owned_volumes: list[str] = []
    try:
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        _alembic("upgrade", revision, database_url=database_url)
        yield database_url, async_sessionmaker(db_engine, expire_on_commit=False)
    finally:
        await db_engine.dispose()
        _docker("rm", "-f", "--volumes", container_name, check=False)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed",
                volume,
                removed.stderr,
            )


class _CountingEngine:
    def __init__(self, sessions: async_sessionmaker[AsyncSession] | None = None) -> None:
        self.sessions = sessions
        self.starts = 0
        self.turns = 0
        self.voices = 0
        self.observed_simulation_count: int | None = None
        self.observed_call_status: str | None = None

    async def start_agent_simulation(
        self,
        command: object,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        del idempotency_key
        self.starts += 1
        if self.sessions is not None:
            async with self.sessions() as observer:
                self.observed_simulation_count = await observer.scalar(
                    select(func.count())
                    .select_from(AgentSimulation)
                    .where(AgentSimulation.id == getattr(command, "simulation_id"))
                )
                self.observed_call_status = await observer.scalar(
                    select(Call.status).where(Call.id == getattr(command, "call_id"))
                )
        return AgentSimulationResult(
            simulation_id=getattr(command, "simulation_id"),
            engine_simulation_id=f"engine_pg_start_{self.starts}",
            status="active",
            trace_id=getattr(command, "trace_id"),
            created_at=datetime.now(UTC),
        )

    async def simulate_text_turn(
        self,
        command: object,
        *,
        idempotency_key: str,
    ) -> SimulationTurnResult:
        del idempotency_key
        self.turns += 1
        return SimulationTurnResult(
            simulation_id=getattr(command, "simulation_id"),
            engine_turn_id=f"engine_pg_turn_{self.turns}",
            response_text=f"postgres reply {self.turns}",
            trace_id=getattr(command, "trace_id"),
            created_at=datetime.now(UTC),
        )

    async def start_simulation_voice(
        self,
        command: StartSimulationVoiceCommand,
        *,
        idempotency_key: str,
    ) -> SimulationVoiceResult:
        del idempotency_key
        self.voices += 1
        return SimulationVoiceResult(
            simulation_id=command.simulation_id,
            media_session_id=f"media_pg_{self.voices}",
            signaling_url=f"/v1/simulations/{command.engine_simulation_id}/voice/signaling",
            trace_id=command.trace_id,
            expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )


class _MetricRecorder:
    def __init__(self) -> None:
        self.operations: list[tuple[str, str]] = []

    def record_simulation_operation(self, operation: str, outcome: str) -> None:
        self.operations.append((operation, outcome))


async def _seed_postgres_agent(sessions: async_sessionmaker[AsyncSession]) -> User:
    async with sessions() as session:
        session.add(Establishment(id="est_pg_sim", name="PG Simulation Tenant"))
        user = User(
            id="user_pg_sim",
            email="pg-sim@example.com",
            hashed_password="hash",
            display_name="PG Simulation User",
            is_active=True,
        )
        session.add(user)
        await session.flush()
        session.add(
            EstablishmentUser(
                id="member_pg_sim",
                user_id=user.id,
                establishment_id="est_pg_sim",
                role="operator",
            )
        )
        version = AgentVersion(
            id="version_pg_current",
            agent_id="agent_pg_sim",
            name="current",
            status="published",
            prompt="Current PG prompt",
            model_config={"provider": "openai", "model": "gpt-4.1-mini"},
            tools_config={},
            published_at=datetime.now(UTC),
        )
        agent = Agent(
            id="agent_pg_sim",
            establishment_id="est_pg_sim",
            name="PG Simulation Agent",
            is_active=True,
            active_version_id=None,
        )
        session.add_all([agent, version])
        await session.flush()
        agent.active_version_id = version.id
        await session.commit()

    async with sessions() as session:
        loaded = await session.scalar(
            select(User).options(selectinload(User.memberships)).where(User.id == "user_pg_sim")
        )
        assert loaded is not None
        session.expunge(loaded)
        return loaded


@pytest.mark.integration
async def test_postgres_migration_adds_simulation_replay_and_fence_columns() -> None:
    """Fresh migrated PostgreSQL schema contains required simulator durability columns."""
    async with _agent_simulation_database("simulation-durability-schema") as sessions:
        async with sessions() as session:
            dialect = session.get_bind().dialect.name
            rows = await session.execute(
                text(
                    """
                    select table_name, column_name
                    from information_schema.columns
                    where table_name in ('agent_simulations', 'agent_simulation_turns')
                    """
                )
            )
            columns = {(row.table_name, row.column_name) for row in rows}

    assert dialect == "postgresql"
    assert {
        ("agent_simulations", "client_request_key_hash"),
        ("agent_simulations", "request_hash"),
        ("agent_simulations", "operation_status"),
        ("agent_simulations", "failure_code"),
        ("agent_simulations", "owner_token"),
        ("agent_simulations", "deadline_at"),
        ("agent_simulations", "dispatch_started_at"),
        ("agent_simulations", "finished_at"),
        ("agent_simulations", "execution_state"),
        ("agent_simulations", "next_turn_sequence"),
        ("agent_simulations", "active_turn_id"),
        ("agent_simulations", "voice_used"),
        ("agent_simulation_turns", "created_by_user_id"),
        ("agent_simulation_turns", "client_turn_key_hash"),
        ("agent_simulation_turns", "request_hash"),
        ("agent_simulation_turns", "sequence"),
        ("agent_simulation_turns", "operation_status"),
        ("agent_simulation_turns", "failure_code"),
        ("agent_simulation_turns", "owner_token"),
        ("agent_simulation_turns", "deadline_at"),
        ("agent_simulation_turns", "dispatch_started_at"),
        ("agent_simulation_turns", "finished_at"),
        ("agent_simulation_turns", "tool_manifest"),
    } <= columns


@pytest.mark.integration
async def test_postgres_migration_adds_replay_and_sequence_uniqueness_constraints() -> None:
    """Fresh migrated PostgreSQL schema enforces replay keys and ordered turns."""
    async with _agent_simulation_database("simulation-durability-constraints") as sessions:
        async with sessions() as session:
            dialect = session.get_bind().dialect.name
            rows = await session.execute(
                text(
                    """
                    select
                        c.conname,
                        r.relname as table_name,
                        array_agg(a.attname order by u.ordinality) as columns
                    from pg_constraint c
                    join pg_class r on r.oid = c.conrelid
                    join unnest(c.conkey) with ordinality as u(attnum, ordinality) on true
                    join pg_attribute a on a.attrelid = c.conrelid and a.attnum = u.attnum
                    where c.conrelid in (
                        'agent_simulations'::regclass,
                        'agent_simulation_turns'::regclass
                    )
                    and c.contype = 'u'
                    group by c.conname, r.relname
                    """
                )
            )
            constraints = {(row.table_name, tuple(row.columns)) for row in rows}

    assert dialect == "postgresql"
    assert {
        (
            "agent_simulations",
            (
                "establishment_id",
                "created_by_user_id",
                "agent_id",
                "client_request_key_hash",
            ),
        ),
        ("agent_simulation_turns", ("simulation_id", "created_by_user_id", "client_turn_key_hash")),
        ("agent_simulation_turns", ("simulation_id", "sequence")),
    } <= constraints


@pytest.mark.integration
async def test_postgres_durability_migration_backfills_legacy_simulation_history() -> None:
    """Legacy simulation rows become read-only and receive deterministic turn ordering."""
    async with _agent_simulation_database_at_revision(
        "simulation-legacy-backfill",
        "3c4d5e6f7a8b",
    ) as (database_url, sessions):
        first_created = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
        second_created = datetime(2026, 1, 1, 12, 1, 0, tzinfo=UTC)
        async with sessions() as session:
            await session.execute(
                text(
                    """
                    insert into establishments
                        (id, name, timezone, locale, is_active, created_at, updated_at)
                    values
                        ('est_legacy_sim', 'Legacy Tenant', 'UTC', 'pt-BR', true, now(), now())
                    """
                )
            )
            await session.execute(
                text(
                    """
                    insert into users
                        (
                            id, email, hashed_password, display_name, is_active, is_superuser,
                            created_at, updated_at
                        )
                    values
                        (
                            'user_legacy_sim', 'legacy-sim@example.com', 'hash', 'Legacy User',
                            true, false, now(), now()
                        )
                    """
                )
            )
            await session.execute(
                text(
                    """
                    insert into establishment_users
                        (id, establishment_id, user_id, role, created_at, updated_at)
                    values
                        (
                            'member_legacy_sim', 'est_legacy_sim', 'user_legacy_sim',
                            'operator', now(), now()
                        )
                    """
                )
            )
            await session.execute(
                text(
                    """
                    insert into agents
                        (
                            id, establishment_id, name, is_active, active_version_id,
                            created_at, updated_at
                        )
                    values
                        (
                            'agent_legacy_sim', 'est_legacy_sim', 'Legacy Agent', true, null,
                            now(), now()
                        )
                    """
                )
            )
            await session.execute(
                text(
                    """
                    insert into agent_versions
                        (
                            id, agent_id, name, status, prompt, model_config, tools_config,
                            published_at, created_at, updated_at
                        )
                    values
                        (
                            'version_legacy_sim', 'agent_legacy_sim', 'published', 'published',
                            'legacy prompt', '{"provider":"openai"}', '{}',
                            now(), now(), now()
                        )
                    """
                )
            )
            await session.execute(
                text(
                    """
                    update agents
                    set active_version_id = 'version_legacy_sim'
                    where id = 'agent_legacy_sim'
                    """
                )
            )
            await session.execute(
                text(
                    """
                    insert into calls
                        (
                            id, establishment_id, agent_id, agent_version_id, provider,
                            provider_call_sid, direction, from_e164, to_e164, status,
                            product_call_id, engine_call_id, created_at, updated_at
                        )
                    values
                        (
                            'call_legacy_sim', 'est_legacy_sim', 'agent_legacy_sim',
                            'version_legacy_sim', 'fake', 'sid_legacy_sim', 'inbound',
                            '+10000000001', '+10000000002', 'completed',
                            'product_legacy_sim', 'engine_call_legacy_sim', now(), now()
                        )
                    """
                )
            )
            await session.execute(
                text(
                    """
                    insert into agent_simulations
                        (
                            id, establishment_id, agent_id, agent_version_id, call_id,
                            created_by_user_id, engine_simulation_id, provider_mode, status,
                            prompt_snapshot, model_config_snapshot, tools_config_snapshot,
                            metadata_json, last_turn_at, created_at, updated_at
                        )
                    values
                        (
                            'sim_legacy_history', 'est_legacy_sim', 'agent_legacy_sim',
                            'version_legacy_sim', 'call_legacy_sim', 'user_legacy_sim',
                            'engine_sim_legacy', 'fake', 'active', 'legacy prompt',
                            '{"provider":"openai"}', '{}', '{}', :last_turn_at, now(), now()
                        )
                    """
                ),
                {"last_turn_at": second_created},
            )
            await session.execute(
                text(
                    """
                    insert into agent_simulation_turns
                        (
                            id, simulation_id, role, input_text, response_text, tool_results,
                            engine_turn_id, trace_id, created_at, updated_at
                        )
                    values
                        (
                            'turn_legacy_second', 'sim_legacy_history', 'user', 'second',
                            'second response', '[]', 'engine_turn_second', 'trace_second',
                            :second_created, :second_created
                        ),
                        (
                            'turn_legacy_first', 'sim_legacy_history', 'user', 'first',
                            'first response', '[]', 'engine_turn_first', 'trace_first',
                            :first_created, :first_created
                        )
                    """
                ),
                {"first_created": first_created, "second_created": second_created},
            )
            await session.commit()

        _alembic("upgrade", "head", database_url=database_url)

        async with sessions() as session:
            simulation_row = (
                await session.execute(
                    text(
                        """
                        select operation_status, execution_state, next_turn_sequence, voice_used
                        from agent_simulations
                        where id = 'sim_legacy_history'
                        """
                    )
                )
            ).one()
            turn_rows = (
                await session.execute(
                    text(
                        """
                        select id, sequence, operation_status, created_by_user_id
                        from agent_simulation_turns
                        where simulation_id = 'sim_legacy_history'
                        order by sequence
                        """
                    )
                )
            ).all()

    assert simulation_row.operation_status == "succeeded"
    assert simulation_row.execution_state == "legacy"
    assert simulation_row.next_turn_sequence == 3
    assert simulation_row.voice_used is False
    assert [(row.id, row.sequence, row.operation_status, row.created_by_user_id) for row in turn_rows] == [
        ("turn_legacy_first", 1, "succeeded", "user_legacy_sim"),
        ("turn_legacy_second", 2, "succeeded", "user_legacy_sim"),
    ]


@pytest.mark.integration
async def test_postgres_observer_sees_create_reservation_before_engine_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent PostgreSQL sessions see the reservation before engine side effects."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-visible-reservation") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine(sessions)
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )

        async with sessions() as session:
            response = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                session,
                user,
            )

        async with sessions() as observer:
            call_answered_at = await observer.scalar(
                select(Call.answered_at).where(Call.id == response.call_id)
            )

    assert response.operation_status == "succeeded"
    assert engine.observed_simulation_count == 1
    assert engine.observed_call_status == "queued"
    assert call_answered_at is None


@pytest.mark.integration
async def test_postgres_same_create_key_dispatches_once_and_changed_payload_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL replay constraints allow one create effect and reject payload drift."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-create-replay") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        request_key = str(uuid4())

        async with sessions() as first_session:
            first = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=request_key, metadata={"case": "same"}),
                first_session,
                user,
            )
        async with sessions() as replay_session:
            replay = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=request_key, metadata={"case": "same"}),
                replay_session,
                user,
            )
        async with sessions() as conflict_session:
            with pytest.raises(Exception) as exc_info:
                await create_agent_simulation(
                    "agent_pg_sim",
                    SimulationCreateRequest(
                        client_request_key=request_key,
                        metadata={"case": "changed"},
                    ),
                    conflict_session,
                    user,
                )

        async with sessions() as observer:
            rows = await observer.scalar(
                select(func.count())
                .select_from(AgentSimulation)
                .where(AgentSimulation.agent_id == "agent_pg_sim")
            )

    assert replay.simulation_id == first.simulation_id
    assert getattr(exc_info.value, "status_code", None) == 409
    assert engine.starts == 1
    assert rows == 1


@pytest.mark.integration
async def test_postgres_same_turn_key_replays_without_duplicate_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL turn replay returns the original row across independent sessions."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-turn-replay") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        turn_key = str(uuid4())
        async with sessions() as first_session:
            first = await create_simulation_turn(
                created.simulation_id,
                SimulationTurnRequest(client_turn_key=turn_key, message="hello"),
                first_session,
                user,
            )
        async with sessions() as replay_session:
            replay = await create_simulation_turn(
                created.simulation_id,
                SimulationTurnRequest(client_turn_key=turn_key, message="hello"),
                replay_session,
                user,
            )
        async with sessions() as observer:
            rows = await observer.scalar(
                select(func.count())
                .select_from(AgentSimulationTurn)
                .where(AgentSimulationTurn.simulation_id == created.simulation_id)
            )

    assert replay.turn_id == first.turn_id
    assert replay.sequence == 1
    assert engine.turns == 1
    assert rows == 1


@pytest.mark.integration
async def test_postgres_same_key_replay_returns_pending_without_waiting_for_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A same-key replay sees the pending reservation promptly while engine I/O is held."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-pending-replay") as sessions:
        user = await _seed_postgres_agent(sessions)
        started = asyncio.Event()
        release = asyncio.Event()

        class HoldingEngine(_CountingEngine):
            async def start_agent_simulation(
                self,
                command: object,
                *,
                idempotency_key: str,
            ) -> AgentSimulationResult:
                self.starts += 1
                started.set()
                await release.wait()
                return AgentSimulationResult(
                    simulation_id=getattr(command, "simulation_id"),
                    engine_simulation_id="engine_pg_released",
                    status="active",
                    trace_id=getattr(command, "trace_id"),
                    created_at=datetime.now(UTC),
                )

        engine = HoldingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        request_key = str(uuid4())

        async def create_once() -> object:
            async with sessions() as session:
                return await create_agent_simulation(
                    "agent_pg_sim",
                    SimulationCreateRequest(client_request_key=request_key),
                    session,
                    user,
                )

        first_task = asyncio.create_task(create_once())
        await asyncio.wait_for(started.wait(), timeout=2)
        replay_task = asyncio.create_task(create_once())
        done, _pending = await asyncio.wait({replay_task}, timeout=0.25)
        try:
            assert replay_task in done
            replay = replay_task.result()
            assert getattr(replay, "operation_status") == "pending"
            assert engine.starts == 1
        finally:
            if not replay_task.done():
                replay_task.cancel()
                with suppress(asyncio.CancelledError):
                    await replay_task
            release.set()
            await asyncio.wait_for(first_task, timeout=2)


@pytest.mark.integration
async def test_postgres_different_turn_keys_do_not_dispatch_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second turn key receives 409 while the first turn owns the active latch."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-turn-concurrency") as sessions:
        user = await _seed_postgres_agent(sessions)
        started = asyncio.Event()
        release = asyncio.Event()

        class HoldingTurnEngine(_CountingEngine):
            async def simulate_text_turn(
                self,
                command: object,
                *,
                idempotency_key: str,
            ) -> SimulationTurnResult:
                self.turns += 1
                started.set()
                await release.wait()
                return SimulationTurnResult(
                    simulation_id=getattr(command, "simulation_id"),
                    engine_turn_id="engine_pg_turn_released",
                    response_text="released",
                    trace_id=getattr(command, "trace_id"),
                    created_at=datetime.now(UTC),
                )

        engine = HoldingTurnEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )

        async def turn(message: str) -> object:
            async with sessions() as session:
                return await create_simulation_turn(
                    created.simulation_id,
                    SimulationTurnRequest(client_turn_key=str(uuid4()), message=message),
                    session,
                    user,
                )

        first_task = asyncio.create_task(turn("first"))
        await asyncio.wait_for(started.wait(), timeout=2)
        try:
            with pytest.raises(Exception) as exc_info:
                await asyncio.wait_for(turn("second"), timeout=1)
            assert getattr(exc_info.value, "status_code", None) == 409
            assert engine.turns == 1
        finally:
            release.set()
            await asyncio.wait_for(first_task, timeout=2)


@pytest.mark.integration
async def test_postgres_voice_does_not_dispatch_while_text_turn_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice admission loses to an active text turn without dispatching voice media."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-text-voice-concurrency") as sessions:
        user = await _seed_postgres_agent(sessions)
        started = asyncio.Event()
        release = asyncio.Event()

        class HoldingTurnEngine(_CountingEngine):
            async def simulate_text_turn(
                self,
                command: object,
                *,
                idempotency_key: str,
            ) -> SimulationTurnResult:
                self.turns += 1
                started.set()
                await release.wait()
                return SimulationTurnResult(
                    simulation_id=getattr(command, "simulation_id"),
                    engine_turn_id="engine_pg_text_voice_released",
                    response_text="released",
                    trace_id=getattr(command, "trace_id"),
                    created_at=datetime.now(UTC),
                )

        engine = HoldingTurnEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )

        async def start_text() -> object:
            async with sessions() as session:
                return await create_simulation_turn(
                    created.simulation_id,
                    SimulationTurnRequest(client_turn_key=str(uuid4()), message="text first"),
                    session,
                    user,
                )

        text_task = asyncio.create_task(start_text())
        await asyncio.wait_for(started.wait(), timeout=2)
        try:
            async with sessions() as voice_session:
                with pytest.raises(Exception) as exc_info:
                    await asyncio.wait_for(
                        create_simulation_voice_ticket(created.simulation_id, voice_session, user),
                        timeout=1,
                    )
            assert getattr(exc_info.value, "status_code", None) == 409
            assert engine.voices == 0
        finally:
            release.set()
            await asyncio.wait_for(text_task, timeout=2)


@pytest.mark.integration
async def test_postgres_text_does_not_dispatch_after_voice_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice-first admission makes the simulation text-read-only across independent sessions."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-voice-text-order") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        async with sessions() as voice_session:
            voice = await create_simulation_voice_ticket(
                created.simulation_id,
                voice_session,
                user,
            )
        async with sessions() as text_session:
            with pytest.raises(Exception) as exc_info:
                await create_simulation_turn(
                    created.simulation_id,
                    SimulationTurnRequest(client_turn_key=str(uuid4()), message="text after voice"),
                    text_session,
                    user,
                )

    assert voice.media_session_id == "media_pg_1"
    assert getattr(exc_info.value, "status_code", None) == 409
    assert engine.voices == 1
    assert engine.turns == 0


@pytest.mark.integration
async def test_postgres_expired_create_key_readback_marks_uncertain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL readback expires a stuck create reservation without redispatching."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-create-expiry") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        request_key = str(uuid4())
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=request_key),
                create_session,
                user,
            )
        async with sessions() as mutate_session:
            simulation = await mutate_session.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )
            assert simulation is not None
            simulation.operation_status = "pending"
            simulation.execution_state = "blocked"
            simulation.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
            await mutate_session.commit()
        async with sessions() as read_session:
            readback = await get_simulation_by_request_key(
                "agent_pg_sim",
                request_key,
                read_session,
                user,
            )

    assert readback.operation_status == "uncertain"
    assert readback.error_code == "uncertain_expired"
    assert engine.starts == 1


@pytest.mark.integration
async def test_postgres_expired_turn_key_readback_marks_uncertain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL readback expires a stuck turn reservation without redispatching."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-turn-expiry") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        turn_key = str(uuid4())
        async with sessions() as turn_session:
            turn_response = await create_simulation_turn(
                created.simulation_id,
                SimulationTurnRequest(client_turn_key=turn_key, message="expire pg turn"),
                turn_session,
                user,
            )
        async with sessions() as mutate_session:
            turn = await mutate_session.scalar(
                select(AgentSimulationTurn).where(AgentSimulationTurn.id == turn_response.turn_id)
            )
            simulation = await mutate_session.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )
            assert turn is not None
            assert simulation is not None
            turn.operation_status = "pending"
            turn.failure_code = None
            turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
            simulation.active_turn_id = turn.id
            simulation.execution_state = "blocked"
            await mutate_session.commit()
        async with sessions() as read_session:
            readback = await get_simulation_turn_by_request_key(
                created.simulation_id,
                turn_key,
                read_session,
                user,
            )

    assert readback.operation_status == "uncertain"
    assert readback.error_code == "uncertain_expired"
    assert engine.turns == 1


@pytest.mark.integration
async def test_postgres_late_create_finalization_keeps_pending_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PostgreSQL create result after its deadline cannot finalize the reservation."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr("control_plane.services.simulation_service.SIMULATION_DEADLINE_SECONDS", 1)
    async with _agent_simulation_database("simulation-create-late-fence") as sessions:
        user = await _seed_postgres_agent(sessions)

        class SlowCreateEngine(_CountingEngine):
            async def start_agent_simulation(
                self,
                command: object,
                *,
                idempotency_key: str,
            ) -> AgentSimulationResult:
                await asyncio.sleep(1.1)
                return await super().start_agent_simulation(
                    command,
                    idempotency_key=idempotency_key,
                )

        engine = SlowCreateEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as session:
            response = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                session,
                user,
            )
        async with sessions() as observer:
            simulation = await observer.scalar(
                select(AgentSimulation).where(AgentSimulation.id == response.simulation_id)
            )

    assert simulation is not None
    assert response.operation_status == "pending"
    assert simulation.operation_status == "pending"
    assert simulation.engine_simulation_id is None
    assert engine.starts == 1


@pytest.mark.integration
async def test_postgres_late_turn_finalization_keeps_active_turn_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PostgreSQL turn result after its deadline cannot clear the active-turn fence."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-turn-late-fence") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        monkeypatch.setattr("control_plane.services.simulation_service.SIMULATION_DEADLINE_SECONDS", 1)

        class SlowTurnEngine(_CountingEngine):
            async def simulate_text_turn(
                self,
                command: object,
                *,
                idempotency_key: str,
            ) -> SimulationTurnResult:
                await asyncio.sleep(1.1)
                return await super().simulate_text_turn(command, idempotency_key=idempotency_key)

        engine = SlowTurnEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as turn_session:
            response = await create_simulation_turn(
                created.simulation_id,
                SimulationTurnRequest(client_turn_key=str(uuid4()), message="late pg turn"),
                turn_session,
                user,
            )
        async with sessions() as observer:
            turn = await observer.scalar(
                select(AgentSimulationTurn).where(AgentSimulationTurn.id == response.turn_id)
            )
            simulation = await observer.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )

    assert turn is not None
    assert simulation is not None
    assert response.operation_status == "pending"
    assert turn.operation_status == "pending"
    assert turn.engine_turn_id is None
    assert simulation.active_turn_id == turn.id
    assert engine.turns == 1


@pytest.mark.integration
async def test_postgres_final_commit_db_down_recovers_missing_audit_link_on_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL readback reconstructs a committed audit missing from the manifest."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    async with _agent_simulation_database("simulation-final-commit-missing-link") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )

        commit_db_down = False

        class AuditCommitsThenDatabaseFails:
            def __init__(self) -> None:
                self.calls = 0

            async def execute(self, session: AsyncSession, request: object) -> object:
                nonlocal commit_db_down
                self.calls += 1
                call_id = getattr(request, "call_id")
                tool_name = getattr(request, "tool_name")
                invocation_id = getattr(request, "invocation_id")
                audit_id = "tl_pg_missing_manifest_link"
                session.add(
                    CallToolLog(
                        id=audit_id,
                        call_id=call_id,
                        tool_name=tool_name,
                        invocation_id=invocation_id,
                        trace_id=getattr(request, "trace_id"),
                        schema_hash=getattr(request, "schema_hash"),
                        outcome="success",
                        arguments={"reason": "postgres audit before manifest link"},
                        result={"handoff_requested": True, "success": True},
                        error=None,
                        occurred_at=datetime.now(UTC),
                        duration_ms=1,
                        idempotency_key=f"{call_id}:tool:{tool_name}:{invocation_id}",
                    )
                )
                await session.commit()
                commit_db_down = True
                return SimpleNamespace(
                    tool_name=tool_name,
                    outcome="success",
                    result={"handoff_requested": True, "success": True},
                    error=None,
                    audit_id=audit_id,
                )

        gateway = AuditCommitsThenDatabaseFails()
        monkeypatch.setattr("control_plane.api.routers.simulations.tool_gateway", gateway)
        turn_key = str(uuid4())
        async with sessions() as turn_session:
            original_commit = AsyncSession.commit
            original_control_plane_commit = ControlPlaneSession.commit

            async def guarded_commit(self: AsyncSession) -> None:
                if commit_db_down:
                    raise RuntimeError("synthetic postgres database unavailable")
                await original_commit(self)

            async def guarded_control_plane_commit(self: ControlPlaneSession) -> None:
                if commit_db_down:
                    raise RuntimeError("synthetic postgres database unavailable")
                await original_control_plane_commit(self)

            monkeypatch.setattr(AsyncSession, "commit", guarded_commit)
            monkeypatch.setattr(ControlPlaneSession, "commit", guarded_control_plane_commit)
            with pytest.raises(HTTPException) as exc_info:
                await create_simulation_turn(
                    created.simulation_id,
                    SimulationTurnRequest(
                        client_turn_key=turn_key,
                        message="postgres audit link is lost before finalization",
                        execution_mode="tool_diagnostic",
                        tool_invocations=[
                            {
                                "tool_name": "request_handoff",
                                "arguments": {"reason": "recover from audit key"},
                                "invocation_id": "pg-missing-link",
                            }
                        ],
                    ),
                    turn_session,
                    user,
                )
        assert exc_info.value.status_code == 503
        assert exc_info.value.detail["code"] == "simulation_finalization_uncertain"
        commit_db_down = False

        async with sessions() as mutate_session:
            turn = await mutate_session.scalar(
                select(AgentSimulationTurn).where(
                    AgentSimulationTurn.simulation_id == created.simulation_id
                )
            )
            simulation = await mutate_session.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )
            audit_count_before = await mutate_session.scalar(
                select(func.count()).select_from(CallToolLog)
            )
            assert turn is not None
            assert simulation is not None
            assert turn.operation_status == "pending"
            assert turn.tool_results == []
            assert turn.tool_manifest[0]["audit_id"] is None
            assert simulation.active_turn_id == turn.id
            assert audit_count_before == 1
            turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
            await mutate_session.commit()

        async with sessions() as read_session:
            recovered = await get_simulation_turn_by_request_key(
                created.simulation_id,
                turn_key,
                read_session,
                user,
            )
            audit_count_after = await read_session.scalar(select(func.count()).select_from(CallToolLog))

    assert recovered.operation_status == "uncertain"
    assert recovered.error_code == "uncertain_expired"
    assert [result.model_dump() for result in recovered.tool_results] == [
        {
            "tool_name": "request_handoff",
            "outcome": "success",
            "result": {"handoff_requested": True, "success": True},
            "error": None,
            "audit_id": "tl_pg_missing_manifest_link",
        }
    ]
    assert gateway.calls == 1
    assert engine.turns == 0
    assert audit_count_after == audit_count_before


@pytest.mark.integration
async def test_postgres_concurrent_expiry_recovery_records_one_winner_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent PostgreSQL readbacks expire one pending turn once and emit one winner metric."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    metrics = _MetricRecorder()
    monkeypatch.setattr("control_plane.services.simulation_service.metrics", metrics)
    async with _agent_simulation_database("simulation-concurrent-recovery-metrics") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        turn_key = str(uuid4())
        async with sessions() as turn_session:
            turn_response = await create_simulation_turn(
                created.simulation_id,
                SimulationTurnRequest(client_turn_key=turn_key, message="recover once"),
                turn_session,
                user,
            )
        async with sessions() as mutate_session:
            turn = await mutate_session.scalar(
                select(AgentSimulationTurn).where(AgentSimulationTurn.id == turn_response.turn_id)
            )
            simulation = await mutate_session.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )
            assert turn is not None
            assert simulation is not None
            turn.operation_status = "pending"
            turn.failure_code = None
            turn.finished_at = None
            turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
            simulation.active_turn_id = turn.id
            simulation.execution_state = "ready"
            await mutate_session.commit()
        metrics.operations.clear()

        async def recover_once() -> object:
            async with sessions() as read_session:
                return await get_simulation_turn_by_request_key(
                    created.simulation_id,
                    turn_key,
                    read_session,
                    user,
                )

        first, second = await asyncio.gather(recover_once(), recover_once())

        async with sessions() as verify_session:
            turn = await verify_session.scalar(
                select(AgentSimulationTurn).where(AgentSimulationTurn.id == turn_response.turn_id)
            )
            simulation = await verify_session.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )

    assert first.operation_status == "uncertain"
    assert second.operation_status == "uncertain"
    assert turn is not None
    assert simulation is not None
    assert turn.failure_code == "uncertain_expired"
    assert simulation.active_turn_id == turn.id
    assert simulation.execution_state == "blocked"
    assert metrics.operations.count(("turn", "uncertain")) == 1
    assert metrics.operations.count(("turn", "readback")) == 2


@pytest.mark.integration
async def test_postgres_expired_turn_get_and_post_replay_do_not_deadlock_or_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-key GET expiry and POST replay use one lock order and both return readback."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    metrics = _MetricRecorder()
    monkeypatch.setattr("control_plane.services.simulation_service.metrics", metrics)
    async with _agent_simulation_database("simulation-expired-replay-lock-order") as sessions:
        user = await _seed_postgres_agent(sessions)
        engine = _CountingEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        turn_key = str(uuid4())
        turn_request = SimulationTurnRequest(
            client_turn_key=turn_key,
            message="expired turn replay must not invert locks",
        )
        async with sessions() as turn_session:
            turn_response = await create_simulation_turn(
                created.simulation_id,
                turn_request,
                turn_session,
                user,
            )
        async with sessions() as mutate_session:
            turn = await mutate_session.scalar(
                select(AgentSimulationTurn).where(AgentSimulationTurn.id == turn_response.turn_id)
            )
            simulation = await mutate_session.scalar(
                select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
            )
            assert turn is not None
            assert simulation is not None
            turn.operation_status = "pending"
            turn.failure_code = None
            turn.finished_at = None
            turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
            simulation.active_turn_id = turn.id
            simulation.execution_state = "ready"
            await mutate_session.commit()
        metrics.operations.clear()

        child_expiry_updated = asyncio.Event()
        replay_parent_attempted = asyncio.Event()
        allow_replay_parent_select = asyncio.Event()
        original_execute = AsyncSession.execute
        original_scalar = AsyncSession.scalar

        async with sessions() as get_session, sessions() as replay_session:
            await get_session.execute(text("set lock_timeout = '1500ms'"))
            await replay_session.execute(text("set lock_timeout = '1500ms'"))
            await get_session.commit()
            await replay_session.commit()

            async def ordered_execute(
                self: AsyncSession,
                statement: object,
                *args: object,
                **kwargs: object,
            ) -> object:
                statement_text = str(statement)
                result = await original_execute(self, statement, *args, **kwargs)
                if self is get_session and statement_text.startswith("UPDATE agent_simulation_turns"):
                    child_expiry_updated.set()
                    await asyncio.wait_for(replay_parent_attempted.wait(), timeout=3)
                    allow_replay_parent_select.set()
                    await asyncio.sleep(0.1)
                return result

            async def ordered_scalar(
                self: AsyncSession,
                statement: object,
                *args: object,
                **kwargs: object,
            ) -> object:
                statement_text = str(statement)
                if (
                    self is replay_session
                    and statement_text.startswith("SELECT agent_simulations.")
                    and "FOR UPDATE" in statement_text
                ):
                    replay_parent_attempted.set()
                    await asyncio.wait_for(allow_replay_parent_select.wait(), timeout=3)
                return await original_scalar(self, statement, *args, **kwargs)

            monkeypatch.setattr(AsyncSession, "execute", ordered_execute)
            monkeypatch.setattr(AsyncSession, "scalar", ordered_scalar)

            async def get_expired_turn() -> object:
                return await get_simulation_turn_by_request_key(
                    created.simulation_id,
                    turn_key,
                    get_session,
                    user,
                )

            async def post_replay_expired_turn() -> object:
                route_response = Response()
                turn_response = await create_simulation_turn(
                    created.simulation_id,
                    turn_request,
                    replay_session,
                    user,
                    response=route_response,
                )
                return SimpleNamespace(
                    response=turn_response,
                    status_code=route_response.status_code,
                )

            get_task = asyncio.create_task(get_expired_turn())
            replay_task = asyncio.create_task(post_replay_expired_turn())
            await asyncio.wait_for(child_expiry_updated.wait(), timeout=3)
            await asyncio.wait_for(replay_parent_attempted.wait(), timeout=3)
            first, second = await asyncio.wait_for(
                asyncio.gather(get_task, replay_task),
                timeout=5,
            )

    assert first.operation_status == "uncertain"
    assert second.response.operation_status == "uncertain"
    assert second.status_code == 200
    assert metrics.operations.count(("turn", "uncertain")) == 1
    assert metrics.operations.count(("turn", "readback")) == 1
    assert metrics.operations.count(("turn", "replay")) == 1


@pytest.mark.integration
async def test_postgres_durability_downgrade_preserves_keyed_uncertain_recovery_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Downgrade refuses to erase keyed recovery rows and leaves schema/data/head unchanged."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")

    class FailingTurnEngine(_CountingEngine):
        async def simulate_text_turn(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> SimulationTurnResult:
            del command, idempotency_key
            self.turns += 1
            raise RuntimeError("synthetic pg uncertainty before downgrade")

    async with _agent_simulation_database_at_revision(
        "simulation-guarded-downgrade",
        "head",
    ) as (database_url, sessions):
        user = await _seed_postgres_agent(sessions)
        engine = FailingTurnEngine()
        monkeypatch.setattr(
            "control_plane.api.routers.simulations.get_call_engine_client",
            lambda: engine,
        )
        async with sessions() as create_session:
            created = await create_agent_simulation(
                "agent_pg_sim",
                SimulationCreateRequest(client_request_key=str(uuid4())),
                create_session,
                user,
            )
        async with sessions() as turn_session:
            turn = await create_simulation_turn(
                created.simulation_id,
                SimulationTurnRequest(client_turn_key=str(uuid4()), message="make uncertain"),
                turn_session,
                user,
            )
        async with sessions() as before_session:
            before_row = (
                await before_session.execute(
                    text(
                        """
                        select operation_status, client_turn_key_hash is not null as has_key
                        from agent_simulation_turns
                        where id = :turn_id
                        """
                    ),
                    {"turn_id": turn.turn_id},
                )
            ).one()

        downgrade = _alembic(
            "downgrade",
            "3c4d5e6f7a8b",
            database_url=database_url,
            check=False,
        )

        async with sessions() as after_session:
            head = await after_session.scalar(text("select version_num from alembic_version"))
            columns = {
                row.column_name
                for row in (
                    await after_session.execute(
                        text(
                            """
                            select column_name
                            from information_schema.columns
                            where table_name = 'agent_simulation_turns'
                            """
                        )
                    )
                )
            }
            after_row = (
                await after_session.execute(
                    text(
                        """
                        select operation_status, client_turn_key_hash is not null as has_key
                        from agent_simulation_turns
                        where id = :turn_id
                        """
                    ),
                    {"turn_id": turn.turn_id},
                )
            ).one()

    assert before_row.operation_status == "uncertain"
    assert before_row.has_key is True
    assert downgrade.returncode != 0
    assert "recovery records must be preserved" in f"{downgrade.stdout}\n{downgrade.stderr}"
    assert head == "4d5e6f7a8b9c"
    assert "client_turn_key_hash" in columns
    assert after_row == before_row
