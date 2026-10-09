"""Truthful readiness and handoff media availability; no external services."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Protocol, cast
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import WebSocket, WebSocketDisconnect
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

from control_plane.api.routers import calls, simulations
from control_plane.app import _configuration_readiness_issues
from control_plane.config import settings
from control_plane.events.tickets import HandoffMediaTicketStore, SimulationVoiceTicketStore


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_nondevelopment_readiness_requires_redis(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
) -> None:
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "redis_url", None)
    assert "REDIS_URL is required outside development" in _configuration_readiness_issues()


@pytest.mark.parametrize("environment", ["development", "staging", "production"])
def test_development_or_configured_redis_has_no_missing_dependency_issue(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
) -> None:
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "redis_url", None if environment == "development" else "redis://local")
    assert "REDIS_URL is required outside development" not in _configuration_readiness_issues()


class Browser:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed: tuple[int, str] | None = None
        self.reads = 0
        self.answer_received = asyncio.Event()

    async def accept(self) -> None:
        pass

    async def send_json(self, value: dict[str, Any]) -> None:
        self.sent.append(value)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)

    async def receive_json(self) -> dict[str, str]:
        self.reads += 1
        if self.reads > 1:
            raise WebSocketDisconnect()
        return {"type": "offer"}

    async def receive(self) -> dict[str, str]:
        self.reads += 1
        if self.reads == 1:
            return {"type": "websocket.receive", "text": '{"type":"offer"}'}
        await self.answer_received.wait()
        return {"type": "websocket.disconnect"}

    async def send_text(self, value: str) -> None:
        self.sent.append(json.loads(value))
        self.answer_received.set()


class SignalingBoundary(Protocol):
    accepted_type: str

    def invoke(self, browser: WebSocket) -> Awaitable[None]: ...

    def set_url(self, value: str) -> None: ...


@pytest.fixture
def handoff_boundary(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    handoff = SimpleNamespace(
        id="handoff_boundary", establishment_id="est_boundary", media_session_id="media_boundary",
        engine_handoff_id="engine_boundary", trace_id="trace_boundary",
        signaling_url="/v2/handoffs/engine_boundary/signaling",
    )
    session = SimpleNamespace(
        bind=None, rollback=AsyncMock(),
        execute=AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: handoff)),
    )
    # These tests isolate transport mode/forwarding. Current persisted ownership
    # is covered by the independent-database media authorization matrix.
    async def media_scope(*args: Any, **kwargs: Any) -> calls._HandoffMediaScope:
        return calls._HandoffMediaScope(
            engine_handoff_id=handoff.engine_handoff_id,
            signaling_url=handoff.signaling_url, trace_id=handoff.trace_id,
        )

    monkeypatch.setattr(calls, "_load_handoff_media_scope", media_scope)
    tickets = HandoffMediaTicketStore()
    monkeypatch.setattr(calls, "handoff_media_tickets", tickets)
    issued = tickets.issue(
        establishment_id=handoff.establishment_id, handoff_id=handoff.id,
        media_session_id=handoff.media_session_id, operator_user_id="operator_boundary",
        operator_session_id="ops_boundary",
    )
    return SimpleNamespace(handoff=handoff, session=session, ticket=issued.ticket, tickets=tickets)


@pytest.fixture
def simulation_boundary(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    simulation = SimpleNamespace(
        id="simulation_boundary", establishment_id="est_boundary",
        engine_simulation_id="engine_sim_boundary", voice_media_session_id="media_boundary",
        voice_signaling_url="/signaling",
    )
    session = SimpleNamespace(
        bind=None, rollback=AsyncMock(), scalar=AsyncMock(return_value=simulation.establishment_id),
    )
    # These tests isolate transport mode/forwarding. Current persisted simulation
    # voice authorization is covered by the independent-database authorization matrix.
    async def voice_scope(*args: Any, **kwargs: Any) -> simulations.SimulationVoiceScope:
        return simulations.SimulationVoiceScope(
            establishment_id=simulation.establishment_id,
            simulation_id=simulation.id,
            engine_simulation_id=simulation.engine_simulation_id,
            media_session_id=simulation.voice_media_session_id,
            voice_signaling_url=simulation.voice_signaling_url,
            provider_mode="fake",
        )

    monkeypatch.setattr(simulations, "_load_current_simulation_voice_scope", voice_scope)
    tickets = SimulationVoiceTicketStore()
    monkeypatch.setattr(simulations, "simulation_voice_tickets", tickets)
    issued = tickets.issue(
        establishment_id=simulation.establishment_id, simulation_id=simulation.id,
        user_id="operator_boundary", media_session_id="media_boundary",
    )
    return SimpleNamespace(simulation=simulation, session=session, ticket=issued.ticket)


@pytest.fixture(params=["handoff", "simulation"])
def signaling_boundary(
    request: pytest.FixtureRequest,
    handoff_boundary: SimpleNamespace,
    simulation_boundary: SimpleNamespace,
) -> SignalingBoundary:
    if request.param == "handoff":
        def invoke_handoff(browser: WebSocket) -> Awaitable[None]:
            return calls.handoff_signaling_proxy(
                browser, handoff_boundary.handoff.id, handoff_boundary.session,
                handoff_boundary.ticket,
            )

        def set_handoff_url(value: str) -> None:
            setattr(handoff_boundary.handoff, "signaling_url", value)

        return cast(SignalingBoundary, SimpleNamespace(
            invoke=invoke_handoff,
            set_url=set_handoff_url,
            accepted_type="handoff.signaling.accepted",
        ))

    def invoke_simulation(browser: WebSocket) -> Awaitable[None]:
        return simulations.simulation_voice_signaling(
            browser, simulation_boundary.simulation.id, simulation_boundary.session,
            simulation_boundary.ticket,
        )

    def set_simulation_url(value: str) -> None:
        setattr(simulation_boundary.simulation, "voice_signaling_url", value)

    return cast(SignalingBoundary, SimpleNamespace(
        invoke=invoke_simulation,
        set_url=set_simulation_url,
        accepted_type="simulation.voice.accepted",
    ))


@pytest.mark.asyncio
async def test_foreign_signaling_origin_is_rejected_before_connection(
    monkeypatch: pytest.MonkeyPatch,
    signaling_boundary: SignalingBoundary,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    signaling_boundary.set_url("wss://foreign.example/signaling")
    # Patch the transport at both callers. The loopback tests below additionally
    # exercise the real, unpatched connection and redirect implementation.
    connect = Mock(side_effect=AssertionError("Foreign origin must not connect"))
    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    monkeypatch.setattr(simulations, "EngineSignalingConnection", connect)
    browser = Browser()
    await asyncio.wait_for(signaling_boundary.invoke(cast(WebSocket, browser)), timeout=2)
    assert browser.closed is not None
    assert browser.closed[0] == 1011
    assert all(item.get("type") != signaling_boundary.accepted_type for item in browser.sent)
    assert browser.reads == 0
    connect.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_status", [300, 301, 302, 303, 307, 308])
@pytest.mark.parametrize("destination", ["same_origin", "foreign_origin"])
async def test_signaling_never_follows_redirect_with_service_credentials(
    monkeypatch: pytest.MonkeyPatch,
    signaling_boundary: SignalingBoundary,
    redirect_status: int,
    destination: str,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "inert-origin-token")
    monkeypatch.setattr(settings, "call_engine_connect_timeout_seconds", 1.0)
    initial_requests: list[Request] = []
    redirected_requests: list[Request] = []

    async def echo(connection: ServerConnection) -> None:
        async for message in connection:
            await connection.send(message)

    def record_destination(
        connection: ServerConnection,
        request: Request,
    ) -> Response | None:
        redirected_requests.append(request)
        return None

    async with serve(echo, "127.0.0.1", 0, process_request=record_destination) as target:
        target_port = list(target.sockets)[0].getsockname()[1]

        def redirect(connection: ServerConnection, request: Request) -> Response | None:
            if request.path == "/redirected":
                redirected_requests.append(request)
                return None
            initial_requests.append(request)
            response = connection.respond(redirect_status, "redirect")
            response.headers["Location"] = (
                "/redirected" if destination == "same_origin"
                else f"ws://127.0.0.1:{target_port}/redirected"
            )
            return response

        async with serve(echo, "127.0.0.1", 0, process_request=redirect) as engine:
            engine_port = list(engine.sockets)[0].getsockname()[1]
            monkeypatch.setattr(
                settings, "call_engine_base_url", f"http://127.0.0.1:{engine_port}",
            )
            signaling_boundary.set_url("/signaling")
            browser = Browser()
            await asyncio.wait_for(signaling_boundary.invoke(cast(WebSocket, browser)), timeout=3)

    assert len(initial_requests) == 1
    assert initial_requests[0].headers["Authorization"] == "Bearer inert-origin-token"
    # Check requests, not just headers: no redirected egress is permitted.
    assert redirected_requests == []
    assert browser.closed is not None
    assert browser.closed[0] == 1011
    assert all(item.get("type") != signaling_boundary.accepted_type for item in browser.sent)
    assert browser.reads == 0


@pytest.mark.asyncio
async def test_signaling_direct_engine_connection_preserves_real_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    signaling_boundary: SignalingBoundary,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "inert-origin-token")
    received: list[dict[str, Any]] = []
    headers: list[Any] = []

    async def engine_handler(connection: ServerConnection) -> None:
        assert connection.request is not None
        headers.append(connection.request.headers)
        async for message in connection:
            received.append(json.loads(message))
            if json.loads(message).get("type") == "offer":
                await connection.send('{"type":"answer"}')

    async with serve(engine_handler, "127.0.0.1", 0) as engine:
        port = list(engine.sockets)[0].getsockname()[1]
        monkeypatch.setattr(settings, "call_engine_base_url", f"http://127.0.0.1:{port}")
        signaling_boundary.set_url("/signaling")
        browser = Browser()
        await asyncio.wait_for(signaling_boundary.invoke(cast(WebSocket, browser)), timeout=3)

    assert len(headers) == 1
    assert headers[0]["Authorization"] == "Bearer inert-origin-token"
    assert {"type": "offer"} in received
    assert {"type": "answer"} in browser.sent
    assert browser.sent[0]["type"] == signaling_boundary.accepted_type


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,base_url,signaling_url", [
    ("fake", "https://engine.example", "/signaling"),
    ("disabled", "https://engine.example", "/signaling"),
    ("http", None, "/signaling"),
    ("http", "https://engine.example", None),
])
async def test_unsupported_handoff_media_never_claims_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    handoff_boundary: SimpleNamespace,
    mode: str,
    base_url: str | None,
    signaling_url: str | None,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", mode)
    monkeypatch.setattr(settings, "call_engine_base_url", base_url)
    handoff_boundary.handoff.signaling_url = signaling_url
    connect = Mock(side_effect=AssertionError("Unsupported media must not connect"))
    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    browser = Browser()
    await calls.handoff_signaling_proxy(
        cast(WebSocket, browser),
        handoff_boundary.handoff.id,
        handoff_boundary.session,
        handoff_boundary.ticket,
    )
    assert browser.sent[0]["type"] == "error"
    assert browser.sent[0]["code"] == "handoff_media_unavailable"
    assert browser.closed is not None
    assert browser.closed[0] == 1011
    assert browser.reads == 0
    connect.assert_not_called()
    replay = Browser()
    await calls.handoff_signaling_proxy(
        cast(WebSocket, replay),
        handoff_boundary.handoff.id,
        handoff_boundary.session,
        handoff_boundary.ticket,
    )
    assert replay.closed is not None
    assert replay.closed[0] == 4401


@pytest.mark.asyncio
async def test_handoff_bridge_preserves_authenticated_bidirectional_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    handoff_boundary: SimpleNamespace,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "inert-engine-token")
    browser = Browser()
    captured: dict[str, Any] = {}

    class Engine:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send(self, value: str) -> None:
            self.sent.append(json.loads(value))

        async def close(self) -> None:
            pass

        async def __aiter__(self) -> AsyncIterator[str]:
            yield '{"type":"answer"}'

    engine = Engine()

    @asynccontextmanager
    async def connect(url: str, **kwargs: Any) -> AsyncIterator[Engine]:
        captured.update(url=url, **kwargs)
        yield engine

    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    await asyncio.wait_for(calls.handoff_signaling_proxy(
        cast(WebSocket, browser),
        handoff_boundary.handoff.id,
        handoff_boundary.session,
        handoff_boundary.ticket,
    ), timeout=2)
    assert captured["url"] == "wss://engine.example/v2/handoffs/engine_boundary/signaling"
    assert captured["additional_headers"] == {
        "Authorization": "Bearer inert-engine-token", "X-Handoff-Id": "handoff_boundary",
        "X-Media-Session-Id": "media_boundary", "X-Trace-Id": "trace_boundary",
    }
    assert browser.sent[0]["type"] == "handoff.signaling.accepted"
    assert {"type": "answer"} in browser.sent
    assert engine.sent[0]["type"] == "handoff.signaling.accepted"
    assert {"type": "offer"} in engine.sent
