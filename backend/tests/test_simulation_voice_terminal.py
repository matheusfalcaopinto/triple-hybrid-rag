"""Only a terminal message from the bound engine closes product voice state."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import pytest
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.api.routers import simulations
from control_plane.config import settings
from control_plane.db.models.simulation import AgentSimulation
from control_plane.db.models.user import User
from control_plane.db.session import ControlPlaneSession
from control_plane.events.tickets import simulation_voice_tickets
from control_plane.services.call_engine import CallEngineError, FakeCallEngineClient
from control_plane.services.simulation_service import (
    SimulationVoiceScope,
    close_simulation,
    close_simulation_from_engine,
)
from tests.test_simulation_voice_authorization import (
    AGENT_ID,
    ENGINE_SIMULATION_ID,
    ESTABLISHMENT_ID,
    MEDIA_ID,
    SIMULATION_ID,
    Browser,
    Engine,
    _seed,
    _ticket,
)

READY = json.dumps({
    "type": "ready", "state": "ready",
    "engine_simulation_id": ENGINE_SIMULATION_ID, "media_session_id": MEDIA_ID,
})
ENDED = json.dumps({"type": "ended", "state": "ended"})
HANGUP_ACK = json.dumps({"type": "ack", "ack": "hangup", "state": "ended"})


class ClosingClient(FakeCallEngineClient):
    def __init__(self, sessions: async_sessionmaker[ControlPlaneSession]) -> None:
        super().__init__()
        self.sessions = sessions
        self.closes: list[tuple[str, str]] = []

    async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
        async with self.sessions() as session:
            row = await session.get(AgentSimulation, SIMULATION_ID)
            assert row is not None
            assert (row.status, row.execution_state) == ("closing", "unavailable")
        self.closes.append((engine_simulation_id, tenant_id))


class FiniteEngine(Engine):
    def __init__(self, messages: list[str | bytes]) -> None:
        super().__init__()
        self.messages = messages

    async def __aiter__(self) -> AsyncIterator[str | bytes]:
        try:
            for message in self.messages:
                yield message
        finally:
            self.receiver_stopped.set()


def _wire(monkeypatch: pytest.MonkeyPatch, engine: Engine, client: ClosingClient) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "inert-engine-token")
    monkeypatch.setattr(settings, "agent_simulation_live_provider_enabled", False)
    monkeypatch.setattr(simulation_voice_tickets, "_tickets", {})
    monkeypatch.setattr(simulations, "get_call_engine_client", lambda: client)

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)


async def _run_proxy(sessions: async_sessionmaker[ControlPlaneSession], browser: Browser,
                     ticket: str | None = None) -> None:
    async with sessions() as session:
        await asyncio.wait_for(simulations.simulation_voice_signaling(
            cast(WebSocket, browser), SIMULATION_ID, cast(AsyncSession, session),
            ticket if ticket is not None else _ticket(),
        ), timeout=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [ENDED, HANGUP_ACK], ids=["native_end_call", "engine_hangup_ack"])
async def test_engine_terminal_closes_durable_state_before_acknowledging_browser(
    test_engine, monkeypatch: pytest.MonkeyPatch, terminal: str,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    user = await _seed(sessions)
    client = ClosingClient(sessions)
    engine, browser = FiniteEngine([READY, terminal]), Browser()
    _wire(monkeypatch, engine, client)
    used_ticket, older_unused_ticket = _ticket(), _ticket()
    await _run_proxy(sessions, browser, used_ticket)
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None
        assert (row.status, row.execution_state) == ("closed", "unavailable")
    assert client.closes == [(ENGINE_SIMULATION_ID, ESTABLISHMENT_ID)]
    assert browser.sent[-1] == terminal
    assert browser.closed == (1000, "")
    assert engine.closed and engine.receiver_stopped.is_set()
    assert browser.receiver_stopped.is_set()
    for ticket, expected_code in ((used_ticket, 4401), (older_unused_ticket, 4403)):
        replay_browser = Browser()
        await _run_proxy(sessions, replay_browser, ticket)
        assert replay_browser.closed is not None and replay_browser.closed[0] == expected_code
        assert replay_browser.sent == []
    async with sessions() as session:
        with pytest.raises(HTTPException) as rejected:
            await simulations.create_simulation_voice_ticket(SIMULATION_ID, session, user)
        assert rejected.value.detail["code"] == "simulation_closed"
        await close_simulation(session, agent_id=AGENT_ID, simulation_id=SIMULATION_ID,
                               user=user, engine_client=client)
    assert len(client.closes) == 1


@pytest.mark.asyncio
async def test_terminal_cleanup_failure_stays_closing_and_authorized_delete_retries(
    test_engine, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    user = await _seed(sessions)

    class FailingClient(ClosingClient):
        fail = True

        async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
            await super().close_agent_simulation(engine_simulation_id, tenant_id)
            if self.fail:
                raise CallEngineError("synthetic release failure")

    client = FailingClient(sessions)
    engine, browser = FiniteEngine([READY, ENDED]), Browser()
    _wire(monkeypatch, engine, client)
    old_ticket = _ticket()
    await _run_proxy(sessions, browser)
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None
        assert (row.status, row.execution_state) == ("closing", "unavailable")
        await session.rollback()
        client.fail = False
        await close_simulation(session, agent_id=AGENT_ID, simulation_id=SIMULATION_ID,
                               user=user, engine_client=client)
        await session.refresh(row)
        assert row.status == "closed"
    assert len(client.closes) == 2
    assert browser.sent[-1] == ENDED
    assert browser.sent[-2]["error"] == "simulation_cleanup_unavailable"
    assert browser.sent[-2]["state"] == "closing"
    assert browser.closed is not None and browser.closed[0] == 1011
    replay_browser = Browser()
    await _run_proxy(sessions, replay_browser, old_ticket)
    assert replay_browser.closed is not None and replay_browser.closed[0] == 4403


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["client_ended", "browser_disconnect", "engine_eof"])
async def test_client_state_and_transport_end_are_not_engine_terminal_receipts(
    test_engine, monkeypatch: pytest.MonkeyPatch, signal: str,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    await _seed(sessions)
    client = ClosingClient(sessions)
    forwarded = asyncio.Event()

    class InputEngine(FiniteEngine):
        async def send(self, message: str | bytes) -> None:
            await super().send(message)
            forwarded.set()

        async def __aiter__(self) -> AsyncIterator[str | bytes]:
            yield READY
            if signal == "client_ended":
                await forwarded.wait()
            elif signal == "browser_disconnect":
                await asyncio.Event().wait()

    engine, browser = InputEngine([]), Browser()
    _wire(monkeypatch, engine, client)
    if signal == "client_ended":
        await browser.incoming.put({"type": "websocket.receive", "text": ENDED})
    elif signal == "browser_disconnect":
        await browser.incoming.put({"type": "websocket.disconnect"})
    await _run_proxy(sessions, browser)
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None
        assert (row.status, row.execution_state) == ("active", "ready")
    assert client.closes == []
    if signal == "client_ended":
        assert engine.sent == [ENDED]


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [
    "no_ready", "ready_engine", "ready_media", "simulation_id",
    "engine_simulation_id", "media_session_id", "tenant_id", "establishment_id",
])
async def test_terminal_requires_engine_handshake_and_matching_optional_identity(
    test_engine, monkeypatch: pytest.MonkeyPatch, mismatch: str,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    await _seed(sessions)
    ready, ended = json.loads(READY), json.loads(ENDED)
    if mismatch.startswith("ready_"):
        ready["engine_simulation_id" if mismatch == "ready_engine" else "media_session_id"] = "other"
    elif mismatch != "no_ready":
        ended[mismatch] = "other"
    terminal = json.dumps(ended)
    messages = [] if mismatch == "no_ready" else [json.dumps(ready)]
    client = ClosingClient(sessions)
    engine, browser = FiniteEngine([*messages, terminal]), Browser()
    _wire(monkeypatch, engine, client)
    await _run_proxy(sessions, browser)
    assert client.closes == []
    assert terminal not in browser.sent
    assert browser.closed is not None and browser.closed[0] == 4403
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None and row.status == "active"


def _scope() -> SimulationVoiceScope:
    return SimulationVoiceScope(
        establishment_id=ESTABLISHMENT_ID, simulation_id=SIMULATION_ID,
        engine_simulation_id=ENGINE_SIMULATION_ID, media_session_id=MEDIA_ID,
        voice_signaling_url="/v1/simulations/engine_sim_voice_auth/voice/signaling",
        provider_mode="fake",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["engine_simulation_id", "voice_media_session_id"])
@pytest.mark.parametrize("phase", ["before_closing", "during_drain"])
async def test_terminal_cas_preserves_replaced_engine_or_media_identity(
    test_engine, monkeypatch: pytest.MonkeyPatch, field: str, phase: str,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    await _seed(sessions)

    async def replace() -> None:
        async with sessions() as other:
            await other.execute(update(AgentSimulation).where(
                AgentSimulation.id == SIMULATION_ID,
            ).values(**{field: "replacement"}))
            await other.commit()

    class ReplacingClient(ClosingClient):
        async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
            await super().close_agent_simulation(engine_simulation_id, tenant_id)
            await replace()

    client = ReplacingClient(sessions)
    if phase == "before_closing":
        await replace()
    async with sessions() as session:
        matched = await close_simulation_from_engine(session, scope=_scope(), engine_client=client)
    assert matched == (phase == "during_drain")
    assert len(client.closes) == int(phase == "during_drain")
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None and getattr(row, field) == "replacement"
        assert row.status == ("active" if phase == "before_closing" else "closing")


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["route_cancel", "browser_send_failure"])
async def test_received_terminal_cleanup_is_drained_despite_browser_loss(
    test_engine, monkeypatch: pytest.MonkeyPatch, interrupt: str,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    await _seed(sessions)
    entered, release = asyncio.Event(), asyncio.Event()

    class WaitingClient(ClosingClient):
        async def close_agent_simulation(self, engine_simulation_id: str, tenant_id: str) -> None:
            await super().close_agent_simulation(engine_simulation_id, tenant_id)
            entered.set()
            await release.wait()

    class LostBrowser(Browser):
        async def send_text(self, message: str) -> None:
            if message == ENDED and interrupt == "browser_send_failure":
                raise WebSocketDisconnect()
            await super().send_text(message)

    client = WaitingClient(sessions)
    engine, browser = FiniteEngine([READY, ENDED]), LostBrowser()
    _wire(monkeypatch, engine, client)
    async with sessions() as session:
        task = asyncio.create_task(simulations.simulation_voice_signaling(
            cast(WebSocket, browser), SIMULATION_ID, session, _ticket(),
        ))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            if interrupt == "route_cancel":
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            if interrupt == "route_cancel":
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await asyncio.wait_for(task, 2)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None and row.status == "closed"
    assert len(client.closes) == 1 and engine.closed


@pytest.mark.asyncio
async def test_terminal_after_user_revocation_still_releases_only_bound_engine(
    test_engine, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    await _seed(sessions)

    class RevokingEngine(FiniteEngine):
        async def __aiter__(self) -> AsyncIterator[str | bytes]:
            yield READY
            async with sessions() as other:
                await other.execute(update(User).values(is_active=False))
                await other.commit()
            yield ENDED

    client = ClosingClient(sessions)
    engine, browser = RevokingEngine([]), Browser()
    _wire(monkeypatch, engine, client)
    monkeypatch.setattr(simulations, "SIMULATION_VOICE_CHECK_INTERVAL_SECONDS", 60)
    await _run_proxy(sessions, browser)
    async with sessions() as session:
        row = await session.get(AgentSimulation, SIMULATION_ID)
        assert row is not None and row.status == "closed"
    assert client.closes == [(ENGINE_SIMULATION_ID, ESTABLISHMENT_ID)]
    assert browser.sent[-1] == ENDED and browser.closed == (1000, "")
