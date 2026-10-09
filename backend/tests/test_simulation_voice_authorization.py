"""Simulation voice signaling follows current durable authorization."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import Mock

import pytest
import pytest_asyncio
from fastapi import WebSocket
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.api.routers import simulations
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.events.tickets import simulation_voice_tickets
from tests.test_tool_gateway_postgres import _tool_gateway_database

ESTABLISHMENT_ID = "est_sim_voice_auth"
AGENT_ID = "agt_sim_voice_auth"
VERSION_ID = "ver_sim_voice_auth"
CALL_ID = "call_sim_voice_auth"
SIMULATION_ID = "sim_voice_auth"
USER_ID = "user_sim_voice_auth"
CREATOR_ID = "creator_sim_voice_auth"
MEDIA_ID = "media_sim_voice_auth"
ENGINE_SIMULATION_ID = "engine_sim_voice_auth"
OTHER_ESTABLISHMENT_ID = "est_sim_voice_other"
OTHER_AGENT_ID = "agt_sim_voice_other"
OTHER_VERSION_ID = "ver_sim_voice_other"
OTHER_CALL_ID = "call_sim_voice_other"
OTHER_SIMULATION_ID = "sim_voice_other"


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def voice_sessions(
    request: pytest.FixtureRequest,
    test_engine: AsyncEngine,
) -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    if request.param == "postgres":
        async with _tool_gateway_database("simulation-voice-auth") as sessions:
            yield async_sessionmaker(
                sessions.kw["bind"],
                class_=ControlPlaneSession,
                expire_on_commit=False,
            )
    else:
        yield async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)


@pytest.fixture(autouse=True)
def voice_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "inert-engine-token")
    monkeypatch.setattr(settings, "agent_simulation_live_provider_enabled", False)
    monkeypatch.setattr(simulation_voice_tickets, "_tickets", {})


async def _seed(
    sessions: async_sessionmaker[ControlPlaneSession],
    *,
    role: str = "operator",
    superuser: bool = False,
    simulation_status: str = "active",
    deadline_at: datetime | None = None,
) -> User:
    async with sessions() as session:
        session.add(Establishment(id=ESTABLISHMENT_ID, name="Simulation voice auth"))
        await session.flush()
        user = User(
            id=USER_ID,
            email="simulation-voice-auth@example.com",
            display_name="Simulation Voice",
            hashed_password="hash",
            is_active=True,
            is_superuser=superuser,
        )
        if not superuser:
            user.memberships = [
                EstablishmentUser(
                    id="member_sim_voice_auth",
                    user_id=USER_ID,
                    establishment_id=ESTABLISHMENT_ID,
                    role=role,
                )
            ]
        creator = User(
            id=CREATOR_ID,
            email="simulation-voice-creator@example.com",
            display_name="Simulation Creator",
            hashed_password="hash",
            is_active=True,
            is_superuser=False,
        )
        session.add_all([user, creator])
        agent = Agent(
            id=AGENT_ID,
            establishment_id=ESTABLISHMENT_ID,
            name="Simulation Agent",
            is_active=True,
            active_version_id=None,
        )
        session.add(agent)
        await session.flush()
        version = AgentVersion(
            id=VERSION_ID,
            agent_id=AGENT_ID,
            name="published",
            status="published",
            prompt="You are a simulator agent.",
            model_config={"provider": "openai", "model": "gpt-4.1-mini"},
            tools_config={"runtime_tools": {"allowlist": ["request_handoff"]}},
            published_at=datetime.now(UTC),
        )
        session.add(version)
        await session.flush()
        agent.active_version_id = VERSION_ID
        await session.flush()
        session.add(
            Call(
                id=CALL_ID,
                establishment_id=ESTABLISHMENT_ID,
                agent_id=AGENT_ID,
                agent_version_id=VERSION_ID,
                product_call_id="11111111-1111-4111-8111-111111111111",
                engine_call_id="22222222-2222-4222-8222-222222222222",
                provider="fake",
                channel="simulation",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="in_progress",
            )
        )
        await session.flush()
        session.add(
            AgentSimulation(
                id=SIMULATION_ID,
                establishment_id=ESTABLISHMENT_ID,
                agent_id=AGENT_ID,
                agent_version_id=VERSION_ID,
                call_id=CALL_ID,
                created_by_user_id=CREATOR_ID,
                engine_simulation_id=ENGINE_SIMULATION_ID,
                voice_media_session_id=MEDIA_ID,
                voice_signaling_url="/v1/simulations/engine_sim_voice_auth/voice/signaling",
                provider_mode="fake",
                status=simulation_status,
                prompt_snapshot="You are a simulator agent.",
                model_config_snapshot={"provider": "openai", "model": "gpt-4.1-mini"},
                tools_config_snapshot={"runtime_tools": {"allowlist": ["request_handoff"]}},
                client_request_key_hash="request-key-hash",
                request_hash="request-hash",
                operation_status="succeeded",
                owner_token="owner-token",
                deadline_at=deadline_at or datetime.now(UTC) + timedelta(minutes=5),
                dispatch_started_at=datetime.now(UTC) - timedelta(minutes=1),
                finished_at=datetime.now(UTC),
                execution_state="ready",
                next_turn_sequence=1,
                active_turn_id=None,
                voice_used=True,
            )
        )
        await session.commit()
        return user


async def _cancel_proxy_task(
    task: asyncio.Task[None],
    *,
    browser: Browser,
    engine: Engine,
) -> None:
    owned_tasks = [
        relay_task
        for relay_task in (browser.receive_task, engine.iter_task)
        if relay_task is not None and not relay_task.done()
    ]
    for relay_task in owned_tasks:
        relay_task.cancel()
    if owned_tasks:
        await asyncio.gather(*owned_tasks, return_exceptions=True)
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _change(sessions: async_sessionmaker[ControlPlaneSession], change: str) -> None:
    async with sessions() as session:
        if change == "disabled_user":
            statement = update(User).values(is_active=False)
        elif change == "viewer":
            statement = update(EstablishmentUser).values(role="viewer")
        elif change == "membership_removed":
            await session.execute(delete(EstablishmentUser))
            await session.commit()
            return
        elif change == "media_replaced":
            statement = update(AgentSimulation).values(voice_media_session_id="media_replaced")
        elif change == "media_cleared":
            statement = update(AgentSimulation).values(voice_media_session_id=None)
        elif change == "deleted":
            await session.execute(delete(AgentSimulation))
            await session.commit()
            return
        elif change == "blocked":
            statement = update(AgentSimulation).values(execution_state="blocked")
        elif change == "terminal":
            statement = update(AgentSimulation).values(status="completed")
        elif change == "failed_operation":
            statement = update(AgentSimulation).values(operation_status="failed")
        elif change == "uncertain_operation":
            statement = update(AgentSimulation).values(operation_status="uncertain")
        elif change == "lost_voice_used":
            statement = update(AgentSimulation).values(voice_used=False)
        elif change == "live_provider_disabled":
            statement = update(AgentSimulation).values(provider_mode="live")
        elif change == "active_turn":
            turn = AgentSimulationTurn(
                id="turn_sim_voice_auth",
                simulation_id=SIMULATION_ID,
                role="user",
                input_text="hello",
                response_text=None,
                engine_turn_id=None,
                trace_id="trace_sim_voice_auth",
                created_by_user_id=USER_ID,
                client_turn_key_hash="turn-key-hash",
                request_hash="turn-request-hash",
                sequence=1,
                operation_status="pending",
                owner_token="turn-owner-token",
                deadline_at=datetime.now(UTC) + timedelta(minutes=5),
                dispatch_started_at=datetime.now(UTC),
                finished_at=None,
            )
            session.add(turn)
            await session.flush()
            statement = update(AgentSimulation).values(active_turn_id=turn.id)
        else:
            raise AssertionError(change)
        await session.execute(statement)
        await session.commit()


async def _move_user_to_other_tenant_with_valid_simulation(
    sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    async with sessions() as session:
        session.add(Establishment(id=OTHER_ESTABLISHMENT_ID, name="Other simulation voice tenant"))
        await session.flush()
        session.add(
            EstablishmentUser(
                id="member_sim_voice_other",
                user_id=USER_ID,
                establishment_id=OTHER_ESTABLISHMENT_ID,
                role="operator",
            )
        )
        await session.execute(
            delete(EstablishmentUser).where(
                EstablishmentUser.establishment_id == ESTABLISHMENT_ID,
                EstablishmentUser.user_id == USER_ID,
            )
        )
        agent = Agent(
            id=OTHER_AGENT_ID,
            establishment_id=OTHER_ESTABLISHMENT_ID,
            name="Other Simulation Agent",
            is_active=True,
            active_version_id=None,
        )
        session.add(agent)
        await session.flush()
        version = AgentVersion(
            id=OTHER_VERSION_ID,
            agent_id=OTHER_AGENT_ID,
            name="published",
            status="published",
            prompt="You are a simulator agent.",
            model_config={"provider": "openai", "model": "gpt-4.1-mini"},
            tools_config={"runtime_tools": {"allowlist": ["request_handoff"]}},
            published_at=datetime.now(UTC),
        )
        session.add(version)
        await session.flush()
        agent.active_version_id = OTHER_VERSION_ID
        await session.flush()
        session.add(
            Call(
                id=OTHER_CALL_ID,
                establishment_id=OTHER_ESTABLISHMENT_ID,
                agent_id=OTHER_AGENT_ID,
                agent_version_id=OTHER_VERSION_ID,
                product_call_id="33333333-3333-4333-8333-333333333333",
                engine_call_id="44444444-4444-4444-8444-444444444444",
                provider="fake",
                channel="simulation",
                direction="outbound",
                from_e164="+15550000003",
                to_e164="+15550000004",
                status="in_progress",
            )
        )
        await session.flush()
        session.add(
            AgentSimulation(
                id=OTHER_SIMULATION_ID,
                establishment_id=OTHER_ESTABLISHMENT_ID,
                agent_id=OTHER_AGENT_ID,
                agent_version_id=OTHER_VERSION_ID,
                call_id=OTHER_CALL_ID,
                created_by_user_id=CREATOR_ID,
                engine_simulation_id="engine_sim_voice_other",
                voice_media_session_id="media_sim_voice_other",
                voice_signaling_url="/v1/simulations/engine_sim_voice_other/voice/signaling",
                provider_mode="fake",
                status="active",
                prompt_snapshot="You are a simulator agent.",
                model_config_snapshot={"provider": "openai", "model": "gpt-4.1-mini"},
                tools_config_snapshot={"runtime_tools": {"allowlist": ["request_handoff"]}},
                client_request_key_hash="other-request-key-hash",
                request_hash="other-request-hash",
                operation_status="succeeded",
                owner_token="other-owner-token",
                deadline_at=datetime.now(UTC) + timedelta(minutes=5),
                dispatch_started_at=datetime.now(UTC) - timedelta(minutes=1),
                finished_at=datetime.now(UTC),
                execution_state="ready",
                next_turn_sequence=1,
                active_turn_id=None,
                voice_used=True,
            )
        )
        await session.commit()


def _ticket(user_id: str = USER_ID, media_id: str | None = MEDIA_ID) -> str:
    return simulation_voice_tickets.issue(
        establishment_id=ESTABLISHMENT_ID,
        simulation_id=SIMULATION_ID,
        user_id=user_id,
        media_session_id=media_id,
    ).ticket


class Browser:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.closed: tuple[int, str] | None = None
        self.accepted = asyncio.Event()
        self.incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.receiver_stopped = asyncio.Event()
        self.receive_task: asyncio.Task[Any] | None = None

    async def accept(self) -> None:
        pass

    async def send_json(self, message: dict[str, Any]) -> None:
        self.sent.append(message)
        if message.get("type") == "simulation.voice.accepted":
            self.accepted.set()

    async def send_text(self, message: str) -> None:
        self.sent.append(message)

    async def send_bytes(self, message: bytes) -> None:
        self.sent.append(message)

    async def receive(self) -> dict[str, Any]:
        current = asyncio.current_task()
        if current is not None:
            self.receive_task = current
        try:
            return await self.incoming.get()
        finally:
            self.receiver_stopped.set()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)


class Engine:
    def __init__(self) -> None:
        self.sent: list[str | bytes] = []
        self.incoming: asyncio.Queue[str | bytes] = asyncio.Queue()
        self.closed = False
        self.receiver_stopped = asyncio.Event()
        self.iter_task: asyncio.Task[Any] | None = None

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def close(self) -> None:
        self.closed = True

    async def __aiter__(self) -> AsyncIterator[str | bytes]:
        current = asyncio.current_task()
        if current is not None:
            self.iter_task = current
        try:
            while True:
                yield await self.incoming.get()
        finally:
            self.receiver_stopped.set()


@pytest.mark.parametrize(
    "change",
    [
        "disabled_user",
        "viewer",
        "membership_removed",
        "media_replaced",
        "media_cleared",
        "deleted",
        "blocked",
        "terminal",
        "failed_operation",
        "uncertain_operation",
        "lost_voice_used",
        "active_turn",
        "live_provider_disabled",
    ],
)
async def test_ticket_consumption_rechecks_current_simulation_voice_authority(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    await _seed(voice_sessions)
    ticket = _ticket()
    await _change(voice_sessions, change)
    connect = Mock(side_effect=AssertionError("Revoked simulation voice must not connect"))
    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser = Browser()
    async with voice_sessions() as session:
        await simulations.simulation_voice_signaling(
            cast(WebSocket, browser),
            SIMULATION_ID,
            session,
            ticket,
        )
    assert browser.closed is not None and browser.closed[0] in {4403, 4404}
    assert browser.sent == []
    connect.assert_not_called()


async def test_operator_membership_in_other_tenant_does_not_authorize_target_simulation(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed(voice_sessions)
    ticket = _ticket()
    await _move_user_to_other_tenant_with_valid_simulation(voice_sessions)
    connect = Mock(side_effect=AssertionError("Other-tenant membership must not connect"))
    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser = Browser()
    async with voice_sessions() as session:
        await asyncio.wait_for(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                ticket,
            ),
            timeout=2,
        )
    assert browser.closed is not None and browser.closed[0] == 4403
    assert browser.sent == []
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [("missing", 4401), ("invalid", 4401), ("replayed", 4401), ("cross_scope", 4403)],
)
async def test_invalid_or_wrong_scope_ticket_never_connects_to_engine(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_code: int,
) -> None:
    await _seed(voice_sessions)
    if case == "missing":
        ticket = ""
    elif case == "invalid":
        ticket = "not-issued"
    elif case == "replayed":
        ticket = _ticket()
        simulation_voice_tickets.consume(
            ticket=ticket,
            establishment_id=ESTABLISHMENT_ID,
            simulation_id=SIMULATION_ID,
        )
    elif case == "cross_scope":
        ticket = simulation_voice_tickets.issue(
            establishment_id="est_sim_voice_other",
            simulation_id=SIMULATION_ID,
            user_id=USER_ID,
            media_session_id=MEDIA_ID,
        ).ticket
    else:
        raise AssertionError(case)
    connect = Mock(side_effect=AssertionError("Invalid ticket must not connect"))
    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser = Browser()
    async with voice_sessions() as session:
        await asyncio.wait_for(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                ticket,
            ),
            timeout=2,
        )
    assert browser.closed is not None and browser.closed[0] == expected_code
    assert browser.sent == []
    connect.assert_not_called()


async def test_initial_authorization_rollback_timeout_fails_closed_without_engine_connect(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed(voice_sessions)
    monkeypatch.setattr(simulations, "SIMULATION_VOICE_CHECK_TIMEOUT_SECONDS", 0.02, raising=False)
    rollback_entered = asyncio.Event()

    class RollbackTimeoutSession(ControlPlaneSession):
        async def rollback(self) -> None:
            rollback_entered.set()
            await asyncio.Event().wait()

    failing_sessions = async_sessionmaker(
        voice_sessions.kw["bind"],
        class_=RollbackTimeoutSession,
        expire_on_commit=False,
    )
    connect = Mock(side_effect=AssertionError("Rollback timeout must not connect"))
    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser = Browser()
    async with failing_sessions() as session:
        await asyncio.wait_for(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            timeout=2,
        )
    assert browser.closed is not None and browser.closed[0] == 1011
    assert browser.sent == []
    assert rollback_entered.is_set()
    connect.assert_not_called()


@pytest.mark.parametrize("failure", ["exception", "timeout"])
async def test_initial_authorization_lookup_failure_fails_closed_without_engine_connect(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    await _seed(voice_sessions)
    monkeypatch.setattr(simulations, "SIMULATION_VOICE_CHECK_TIMEOUT_SECONDS", 0.02, raising=False)
    original_scalar = AsyncSession.scalar

    async def fail_read(*args: Any, **kwargs: Any) -> Any:
        if failure == "timeout":
            await asyncio.Event().wait()
        raise RuntimeError("synthetic unavailable authorization store")

    monkeypatch.setattr(AsyncSession, "scalar", fail_read)
    connect = Mock(side_effect=AssertionError("Failed authorization read must not connect"))
    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser = Browser()
    try:
        async with voice_sessions() as session:
            await asyncio.wait_for(
                simulations.simulation_voice_signaling(
                    cast(WebSocket, browser),
                    SIMULATION_ID,
                    session,
                    _ticket(),
                ),
                timeout=2,
            )
    finally:
        monkeypatch.setattr(AsyncSession, "scalar", original_scalar)
    assert browser.closed is not None and browser.closed[0] == 1011
    assert browser.sent == []
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("role", "superuser"),
    [("operator", False), ("admin", False), ("viewer", True)],
)
@pytest.mark.parametrize("simulation_status", ["active", "ready"])
async def test_current_member_or_superuser_can_connect_without_holding_request_transaction(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    superuser: bool,
    simulation_status: str,
) -> None:
    await _seed(
        voice_sessions,
        role=role,
        superuser=superuser,
        simulation_status=simulation_status,
        deadline_at=datetime.now(UTC) - timedelta(minutes=1),
    )
    engine = Engine()
    browser = Browser()
    await browser.incoming.put({"type": "websocket.disconnect"})
    async with voice_sessions() as session:
        @asynccontextmanager
        async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
            assert not session.in_transaction()
            assert kwargs["additional_headers"]["X-Media-Session-Id"] == MEDIA_ID
            assert kwargs["additional_headers"]["X-Tenant-Id"] == ESTABLISHMENT_ID
            try:
                yield engine
            finally:
                await engine.close()

        monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
        await asyncio.wait_for(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            timeout=2,
        )
    assert browser.accepted.is_set()
    assert engine.closed


async def test_revocation_during_engine_handshake_never_sends_acceptance(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed(voice_sessions)
    browser = Browser()
    engine = Engine()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        await asyncio.wait_for(_change(voice_sessions, "media_replaced"), timeout=2)
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    async with voice_sessions() as session:
        await asyncio.wait_for(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            timeout=3,
        )
    assert browser.closed is not None and browser.closed[0] == 4403
    assert browser.sent == []
    assert engine.sent == []
    assert engine.closed


@pytest.mark.parametrize("change", ["disabled_user", "media_replaced", "blocked", "active_turn"])
async def test_idle_signaling_revokes_after_independent_commit(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    await _seed(voice_sessions)
    monkeypatch.setattr(simulations, "SIMULATION_VOICE_CHECK_INTERVAL_SECONDS", 0.01, raising=False)
    engine = Engine()
    browser = Browser()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser_receiver_stopped_by_route = False
    engine_receiver_stopped_by_route = False
    async with voice_sessions() as session:
        task = asyncio.create_task(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            name="simulation-voice-signaling",
        )
        try:
            await asyncio.wait_for(browser.accepted.wait(), timeout=2)
            await asyncio.wait_for(_change(voice_sessions, change), timeout=2)
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
            browser_receiver_stopped_by_route = browser.receiver_stopped.is_set()
            engine_receiver_stopped_by_route = engine.receiver_stopped.is_set()
        finally:
            await _cancel_proxy_task(task, browser=browser, engine=engine)
    assert browser.closed is not None and browser.closed[0] == 4403
    assert engine.closed
    assert browser_receiver_stopped_by_route
    assert engine_receiver_stopped_by_route


@pytest.mark.parametrize("direction", ["browser", "engine"])
@pytest.mark.parametrize("message", ["stale simulation signal", b"stale simulation binary"])
async def test_revoked_messages_are_not_forwarded_between_idle_checks(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    message: str | bytes,
) -> None:
    await _seed(voice_sessions)
    monkeypatch.setattr(simulations, "SIMULATION_VOICE_CHECK_INTERVAL_SECONDS", 60.0, raising=False)
    engine = Engine()
    browser = Browser()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser_receiver_stopped_by_route = False
    engine_receiver_stopped_by_route = False
    async with voice_sessions() as session:
        task = asyncio.create_task(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            name="simulation-voice-signaling",
        )
        try:
            await asyncio.wait_for(browser.accepted.wait(), timeout=2)
            await _change(voice_sessions, "membership_removed")
            if direction == "browser":
                await browser.incoming.put(
                    {
                        "type": "websocket.receive",
                        "bytes" if isinstance(message, bytes) else "text": message,
                    }
                )
            else:
                await engine.incoming.put(message)
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
            browser_receiver_stopped_by_route = browser.receiver_stopped.is_set()
            engine_receiver_stopped_by_route = engine.receiver_stopped.is_set()
        finally:
            await _cancel_proxy_task(task, browser=browser, engine=engine)
    assert browser.closed is not None and browser.closed[0] == 4403
    assert message not in browser.sent and message not in engine.sent
    assert engine.closed
    assert browser_receiver_stopped_by_route
    assert engine_receiver_stopped_by_route


@pytest.mark.parametrize("failure", ["exception", "timeout"])
async def test_authorization_read_failure_after_connect_fails_closed(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    await _seed(voice_sessions)
    monkeypatch.setattr(simulations, "SIMULATION_VOICE_CHECK_TIMEOUT_SECONDS", 0.02, raising=False)
    engine = Engine()
    browser = Browser()
    original_scalar = AsyncSession.scalar

    async def fail_read(*args: Any, **kwargs: Any) -> Any:
        if failure == "timeout":
            await asyncio.Event().wait()
        raise RuntimeError("synthetic unavailable authorization store")

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        monkeypatch.setattr(AsyncSession, "scalar", fail_read)
        try:
            yield engine
        finally:
            monkeypatch.setattr(AsyncSession, "scalar", original_scalar)
            await engine.close()

    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    async with voice_sessions() as session:
        await asyncio.wait_for(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            timeout=2,
        )
    assert browser.closed is not None and browser.closed[0] == 1011
    assert browser.sent == [] and engine.sent == []
    assert engine.closed


async def test_proxy_cancellation_joins_all_forwarders(
    voice_sessions: async_sessionmaker[ControlPlaneSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed(voice_sessions)
    engine = Engine()
    browser = Browser()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser_receiver_stopped_by_route = False
    engine_receiver_stopped_by_route = False
    async with voice_sessions() as session:
        task = asyncio.create_task(
            simulations.simulation_voice_signaling(
                cast(WebSocket, browser),
                SIMULATION_ID,
                session,
                _ticket(),
            ),
            name="simulation-voice-signaling",
        )
        try:
            await asyncio.wait_for(browser.accepted.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            browser_receiver_stopped_by_route = browser.receiver_stopped.is_set()
            engine_receiver_stopped_by_route = engine.receiver_stopped.is_set()
        finally:
            await _cancel_proxy_task(task, browser=browser, engine=engine)
    assert engine.closed
    assert browser_receiver_stopped_by_route
    assert engine_receiver_stopped_by_route
