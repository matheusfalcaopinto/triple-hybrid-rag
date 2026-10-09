"""Agent simulation API tests."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest
from fastapi import HTTPException, WebSocket
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.simulations import (
    _local_simulation_voice_contract,
    create_agent_simulation,
    create_simulation_turn,
    create_simulation_voice_ticket,
    simulation_voice_signaling,
)
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.events.tickets import simulation_voice_tickets
from control_plane.schemas.simulation import (
    SimulationCreateRequest,
    SimulationToolInvocation,
    SimulationTurnRequest,
)


def _operator(user_id: str, establishment_id: str, role: str = "operator") -> User:
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="hash",
        display_name=user_id,
        is_active=True,
        is_superuser=False,
    )
    user.memberships = [
        EstablishmentUser(
            id=f"member_{user_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role=role,
        )
    ]
    return user


async def _published_agent(db_session: AsyncSession) -> tuple[Agent, AgentVersion]:
    db_session.add(Establishment(id="est_sim", name="Simulation Tenant"))
    version = AgentVersion(
        id="version_sim",
        agent_id="agent_sim",
        name="published",
        status="published",
        prompt="You are a simulator agent. Follow the clinic script.",
        model_config={"provider": "openai", "model": "gpt-4.1-mini"},
        tools_config={
            "runtime_tools": {
                "allowlist": ["request_handoff"],
                "writes_enabled": True,
            }
        },
        published_at=datetime.now(UTC),
    )
    agent = Agent(
        id="agent_sim",
        establishment_id="est_sim",
        name="Simulation Agent",
        is_active=True,
        active_version_id=version.id,
    )
    db_session.add_all([agent, version])
    await db_session.flush()
    return agent, version


def _simulation_create_request(**overrides: object) -> SimulationCreateRequest:
    payload = {"client_request_key": str(uuid4())}
    payload.update(overrides)
    return SimulationCreateRequest(**payload)


def _simulation_turn_request(**overrides: object) -> SimulationTurnRequest:
    payload = {"client_turn_key": str(uuid4())}
    payload.update(overrides)
    return SimulationTurnRequest(**payload)


async def _persist_operator(
    db_session: AsyncSession,
    user_id: str,
    establishment_id: str,
    role: str = "operator",
) -> User:
    user = _operator(user_id, establishment_id, role)
    db_session.add(user)
    await db_session.flush()
    return _operator(user_id, establishment_id, role)


@pytest.mark.asyncio
async def test_create_agent_simulation_pins_published_version_and_fake_call(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, version = await _published_agent(db_session)

    response = await create_agent_simulation(
        agent.id,
        _simulation_create_request(),
        db_session,
        await _persist_operator(db_session, "operator_sim", "est_sim"),
    )

    assert response.agent_version_id == version.id
    assert response.provider_mode == "fake"
    assert response.engine_simulation_id

    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == response.simulation_id)
    )
    assert simulation is not None
    assert simulation.prompt_snapshot == version.prompt

    call = await db_session.scalar(select(Call).where(Call.id == response.call_id))
    assert call is not None
    assert call.provider == "fake"
    assert call.agent_version_id == version.id
    assert call.status == "in_progress"


@pytest.mark.asyncio
async def test_simulation_text_turn_uses_tool_gateway_allowlist(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    agent, _ = await _published_agent(db_session)
    created = await create_agent_simulation(
        agent.id,
        _simulation_create_request(),
        db_session,
        await _persist_operator(db_session, "operator_turn", "est_sim"),
    )

    response = await create_simulation_turn(
        created.simulation_id,
        _simulation_turn_request(
            message="What should I say?",
            execution_mode="tool_diagnostic",
            tool_invocations=[
                SimulationToolInvocation(
                    tool_name="request_handoff",
                    arguments={"reason": "simulation escalation"},
                    invocation_id="allowed-handoff",
                ),
                SimulationToolInvocation(
                    tool_name="create_task",
                    arguments={"title": "should not write"},
                    invocation_id="denied-task",
                ),
            ],
        ),
        db_session,
        _operator("operator_turn", "est_sim"),
    )

    assert response.response_text.startswith("Simulated agent response")
    assert [item.outcome for item in response.tool_results] == ["success", "denied"]
    assert response.tool_results[0].result is not None
    assert response.tool_results[0].result["handoff_requested"] is True

    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.id == response.turn_id)
    )
    assert turn is not None
    assert turn.engine_turn_id == response.engine_turn_id


@pytest.mark.asyncio
async def test_simulation_live_provider_requires_guard_and_kill_switch(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "agent_simulation_live_provider_enabled", False, raising=False)
    agent, _ = await _published_agent(db_session)

    with pytest.raises(HTTPException) as exc_info:
        await create_agent_simulation(
            agent.id,
            _simulation_create_request(provider_mode="live", allow_live_provider=True),
            db_session,
            await _persist_operator(db_session, "operator_live", "est_sim"),
        )

    assert exc_info.value.status_code == 409
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "live_provider_disabled"


@pytest.mark.asyncio
async def test_simulation_voice_ticket_is_tenant_scoped_and_one_time(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "turn_urls", "turn:turn.example:3478", raising=False)
    monkeypatch.setattr(settings, "turn_shared_secret", "turn-secret", raising=False)
    agent, _ = await _published_agent(db_session)
    operator = await _persist_operator(db_session, "operator_voice", "est_sim")
    created = await create_agent_simulation(
        agent.id,
        _simulation_create_request(),
        db_session,
        operator,
    )

    ticket = await create_simulation_voice_ticket(created.simulation_id, db_session, operator)

    assert ticket.signaling_url == f"/api/v1/simulations/{created.simulation_id}/voice/signaling"
    assert ticket.media_session_id
    assert ticket.turn is not None
    assert ticket.turn["urls"] == ["turn:turn.example:3478"]

    consumed = simulation_voice_tickets.consume(
        ticket=ticket.ticket,
        establishment_id="est_sim",
        simulation_id=created.simulation_id,
    )
    assert consumed.media_session_id == ticket.media_session_id

    with pytest.raises(KeyError):
        simulation_voice_tickets.consume(
            ticket=ticket.ticket,
            establishment_id="est_sim",
            simulation_id=created.simulation_id,
        )


@pytest.mark.asyncio
async def test_http_simulation_voice_ticket_mints_browser_turn_when_engine_omits_it(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "turn_urls", "turns:turn.example:5349", raising=False)
    monkeypatch.setattr(settings, "turn_shared_secret", "turn-secret", raising=False)
    agent, _ = await _published_agent(db_session)
    operator = await _persist_operator(db_session, "operator_http_turn", "est_sim")
    created = await create_agent_simulation(
        agent.id,
        _simulation_create_request(),
        db_session,
        operator,
    )

    class EngineWithoutBrowserTurn:
        async def start_simulation_voice(self, command: object, *, idempotency_key: str) -> object:
            del command, idempotency_key
            return SimpleNamespace(
                media_session_id="media_http_without_turn",
                signaling_url="/v1/simulations/engine/voice/signaling",
                expires_at=datetime.now(UTC) + timedelta(minutes=5),
                turn=None,
            )

    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: EngineWithoutBrowserTurn(),
    )

    ticket = await create_simulation_voice_ticket(created.simulation_id, db_session, operator)

    assert ticket.turn is not None
    assert ticket.turn["urls"] == ["turns:turn.example:5349"]
    assert ":simulation:media_http_without_turn" in str(ticket.turn["username"])


@pytest.mark.asyncio
async def test_simulation_voice_signaling_proxies_to_engine_websocket(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    operator = await _persist_operator(db_session, "operator_proxy", "est_sim")
    created = await create_agent_simulation(
        agent.id,
        _simulation_create_request(),
        db_session,
        operator,
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
    )
    assert simulation is not None
    simulation.voice_media_session_id = "media_proxy"
    simulation.voice_signaling_url = "/v1/simulations/engine_proxy/voice/signaling"
    simulation.voice_used = True
    await db_session.commit()
    issued = simulation_voice_tickets.issue(
        establishment_id="est_sim",
        simulation_id=created.simulation_id,
        user_id=operator.id,
        media_session_id="media_proxy",
    )

    fake_browser = _FakeBrowserWebSocket()
    fake_engine = _FakeEngineWebSocket()
    captured: dict[str, object] = {}

    def fake_connect(
        url: str,
        *,
        additional_headers: dict[str, str],
        open_timeout: float,
        close_timeout: float,
    ) -> _FakeEngineConnect:
        captured["url"] = url
        captured["headers"] = additional_headers
        captured["open_timeout"] = open_timeout
        captured["close_timeout"] = close_timeout
        return _FakeEngineConnect(fake_engine)

    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "engine-token")
    monkeypatch.setattr("control_plane.api.routers.simulations.EngineSignalingConnection", fake_connect)

    await asyncio.wait_for(
        simulation_voice_signaling(
            cast(WebSocket, fake_browser),
            created.simulation_id,
            db_session,
            issued.ticket,
        ),
        timeout=2,
    )

    assert captured["url"] == "wss://engine.example/v1/simulations/engine_proxy/voice/signaling"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer engine-token"
    assert headers["X-Simulation-Id"] == created.simulation_id
    assert headers["X-Engine-Simulation-Id"] == created.engine_simulation_id
    assert headers["X-Media-Session-Id"] == "media_proxy"
    assert fake_browser.accepted is True
    assert fake_browser.sent_json[0]["type"] == "simulation.voice.accepted"
    assert fake_engine.sent == ['{"type":"offer"}']
    assert fake_engine.closed is True
    assert fake_browser.sent_text == ['{"type":"answer"}']


@pytest.mark.asyncio
async def test_local_fake_voice_signaling_fails_closed_without_media_engine() -> None:
    websocket = _FakeBrowserWebSocket()
    simulation = AgentSimulation(id="sim_no_engine", establishment_id="est_sim")

    await _local_simulation_voice_contract(
        cast(WebSocket, websocket), simulation, "media_no_engine",
    )

    assert websocket.sent_json[0]["media_available"] is False
    assert websocket.sent_json[0]["error"] == "simulation_voice_requires_http_engine"
    assert websocket.sent_json[1]["type"] == "error"
    assert websocket.sent_json[2] == {"type": "ack", "ack": "hangup", "state": "ended"}
    assert websocket.closed == (1000, "")


class _FakeBrowserWebSocket:
    def __init__(self) -> None:
        self.accepted = False
        self.closed: tuple[int, str] | None = None
        self.sent_json: list[dict[str, object]] = []
        self.sent_text: list[str] = []
        self.sent_bytes: list[bytes] = []
        self._received = False
        self._received_json = 0
        self._answer_received = asyncio.Event()

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.closed = (code, reason or "")

    async def send_json(self, payload: dict[str, object]) -> None:
        self.sent_json.append(payload)

    async def send_text(self, payload: str) -> None:
        self.sent_text.append(payload)
        self._answer_received.set()

    async def send_bytes(self, payload: bytes) -> None:
        self.sent_bytes.append(payload)
        self._answer_received.set()

    async def receive(self) -> dict[str, object]:
        if not self._received:
            self._received = True
            return {"type": "websocket.receive", "text": '{"type":"offer"}'}
        await self._answer_received.wait()
        return {"type": "websocket.disconnect"}

    async def receive_json(self) -> dict[str, object]:
        self._received_json += 1
        if self._received_json == 1:
            return {"type": "offer", "sdp": "v=0"}
        return {"type": "hangup"}


class _FakeEngineWebSocket:
    def __init__(self) -> None:
        self.sent: list[str | bytes] = []
        self.closed = False
        self._yielded = False
        self._offer_received = asyncio.Event()

    async def send(self, payload: str | bytes) -> None:
        self.sent.append(payload)
        self._offer_received.set()

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> "_FakeEngineWebSocket":
        return self

    async def __anext__(self) -> str:
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        await self._offer_received.wait()
        return '{"type":"answer"}'


class _FakeEngineConnect:
    def __init__(self, websocket: _FakeEngineWebSocket) -> None:
        self.websocket = websocket

    async def __aenter__(self) -> _FakeEngineWebSocket:
        return self.websocket

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None
