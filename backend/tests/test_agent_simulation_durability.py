"""Durability contract tests for agent text simulations."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.api.routers.simulations import (
    create_agent_simulation,
    create_simulation_turn,
)
from control_plane.auth.deps import get_current_user
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, CallToolLog
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.schemas.simulation import (
    SimulationCreateRequest,
    SimulationToolInvocation,
    SimulationTurnRequest,
)
from control_plane.services.call_engine import (
    AgentSimulationResult,
    CallEngineError,
    HttpCallEngineClient,
    SimulateTextTurnCommand,
    SimulationTurnResult,
    SimulationVoiceResult,
    StartSimulationVoiceCommand,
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


async def _published_agent(
    db_session: AsyncSession,
    *,
    establishment_id: str = "est_sim_durable",
    agent_id: str = "agent_sim_durable",
    version_id: str = "version_sim_durable",
) -> tuple[Agent, AgentVersion]:
    db_session.add(Establishment(id=establishment_id, name="Simulation Tenant"))
    version = AgentVersion(
        id=version_id,
        agent_id=agent_id,
        name="published",
        status="published",
        prompt="You are a simulator agent.",
        model_config={"provider": "openai", "model": "gpt-4.1-mini"},
        tools_config={"runtime_tools": {"allowlist": ["request_handoff"], "writes_enabled": True}},
        published_at=datetime.now(UTC),
    )
    agent = Agent(
        id=agent_id,
        establishment_id=establishment_id,
        name="Simulation Agent",
        is_active=True,
        active_version_id=version.id,
    )
    db_session.add_all([agent, version])
    await db_session.flush()
    return agent, version


class _CountingSimulationEngine:
    def __init__(self) -> None:
        self.starts = 0
        self.turns = 0
        self.voices = 0

    async def start_agent_simulation(
        self,
        command: object,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        del idempotency_key
        self.starts += 1
        prompt_hash = hashlib.sha256(getattr(command, "prompt").encode()).hexdigest()
        service_timezone = getattr(command, "service_timezone", None)
        effective_config = {
            "prompt_sha256": prompt_hash,
            "system_prompt_sha256": prompt_hash if service_timezone is None else hashlib.sha256(
                (getattr(command, "prompt") + "\nsynthetic timezone " + service_timezone).encode(),
            ).hexdigest(),
            "service_timezone": service_timezone,
            "tools_config_sha256": hashlib.sha256(json.dumps(
                getattr(command, "tools_config"), sort_keys=True, separators=(",", ":"),
            ).encode()).hexdigest(),
            "model_config": getattr(command, "model_config"),
        }
        effective_config["config_sha256"] = hashlib.sha256(json.dumps(
            effective_config, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        return AgentSimulationResult(
            simulation_id=getattr(command, "simulation_id"),
            engine_simulation_id=f"engine_start_{self.starts}",
            status="active",
            trace_id=getattr(command, "trace_id"),
            created_at=datetime.now(UTC),
            runtime_mode=getattr(command, "provider_mode", "fake"),
            effective_config=effective_config,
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
            engine_turn_id=f"engine_turn_{self.turns}",
            response_text=f"reply {self.turns}",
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
            media_session_id=f"media_{self.voices}",
            signaling_url=f"/v1/simulations/{command.engine_simulation_id}/voice/signaling",
            trace_id=command.trace_id,
            expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )


class _MetricRecorder:
    def __init__(self) -> None:
        self.operations: list[tuple[str, str]] = []

    def record_simulation_operation(self, operation: str, outcome: str) -> None:
        self.operations.append((operation, outcome))


def _override_user(test_app: FastAPI, user: User) -> None:
    async def current_user() -> User:
        return user

    test_app.dependency_overrides[get_current_user] = current_user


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
async def test_create_requires_client_request_key(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST create rejects missing client_request_key before reserving side effects."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = _operator("operator_create_key_required", agent.establishment_id)

    async def current_user() -> User:
        return user

    test_app.dependency_overrides[get_current_user] = current_user

    response = await client.post(f"/api/v1/agents/{agent.id}/simulations", json={})

    assert response.status_code == 422
    assert await db_session.scalar(select(func.count()).select_from(Call)) == 0
    assert await db_session.scalar(select(func.count()).select_from(AgentSimulation)) == 0


@pytest.mark.asyncio
async def test_create_replay_after_publish_returns_original_pinned_version(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same create key replays the first simulation after the active version changes."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, version = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_create_replay", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    request_key = str(uuid4())

    first = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key, "metadata": {"scenario": "first"}},
    )
    second_version = AgentVersion(
        id="version_sim_durable_second",
        agent_id=agent.id,
        name="second",
        status="published",
        prompt="New prompt must not affect replay.",
        model_config={"provider": "openai", "model": "gpt-4.1"},
        tools_config={},
        published_at=datetime.now(UTC),
    )
    db_session.add(second_version)
    agent.active_version_id = second_version.id
    await db_session.commit()

    replay = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key, "metadata": {"scenario": "first"}},
    )

    assert first.status_code == 201
    assert replay.status_code == 200
    assert replay.json()["simulation_id"] == first.json()["simulation_id"]
    assert replay.json()["agent_version_id"] == version.id
    assert replay.json()["pinned_version"] == version.id
    assert engine.starts == 1


@pytest.mark.asyncio
async def test_key_lookup_after_lost_create_response_recovers_without_second_post(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create-key lookup recovers a reserved simulation without redispatching."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_create_lookup", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    request_key = str(uuid4())

    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key},
    )
    recovered = await client.get(
        f"/api/v1/agents/{agent.id}/simulation-requests/{request_key}",
    )

    assert created.status_code == 201
    assert recovered.status_code == 200
    assert recovered.json()["simulation_id"] == created.json()["simulation_id"]
    assert engine.starts == 1


@pytest.mark.asyncio
async def test_same_create_key_changed_payload_conflicts_without_redispatch(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same create key with a different canonical payload returns 409."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_create_conflict", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    request_key = str(uuid4())

    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key, "metadata": {"case": "a"}},
    )
    conflict = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key, "metadata": {"case": "b"}},
    )

    assert created.status_code == 201
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "simulation_replay_hash_conflict"
    assert engine.starts == 1


@pytest.mark.asyncio
async def test_simulator_text_turn_uses_one_shot_http_boundary() -> None:
    """Simulator text dispatch does not retry an ambiguous HTTP timeout."""
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("synthetic lost reply", request=request)

    client = HttpCallEngineClient(
        "https://engine.example",
        "engine-token",
        max_attempts=3,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(CallEngineError):
        await client.simulate_text_turn(
            SimulateTextTurnCommand(
                simulation_id="sim_one_shot",
                engine_simulation_id="engine_one_shot",
                call_id="call_one_shot",
                tenant_id="est_one_shot",
                message="hello",
                trace_id="trace_one_shot",
                tool_results=[],
            ),
            idempotency_key="turn-one-shot",
        )

    assert attempts == 1


@pytest.mark.asyncio
async def test_create_reservation_is_committed_before_engine_start(
    test_engine: object,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A separate observer can read the simulator reservation before engine I/O starts."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    sessions = async_sessionmaker(
        test_engine,
        class_=ControlPlaneSession,
        expire_on_commit=False,
    )
    observed: dict[str, object] = {}

    class ObservingEngine:
        async def start_agent_simulation(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> AgentSimulationResult:
            del idempotency_key
            simulation_id = getattr(command, "simulation_id")
            call_id = getattr(command, "call_id")
            async with sessions() as observer:
                observed["simulation_count"] = await observer.scalar(
                    select(func.count())
                    .select_from(AgentSimulation)
                    .where(AgentSimulation.id == simulation_id)
                )
                observed["call_status"] = await observer.scalar(
                    select(Call.status).where(Call.id == call_id)
                )
                observed["call_answered_at"] = await observer.scalar(
                    select(Call.answered_at).where(Call.id == call_id)
                )
                observed["route_session_in_transaction"] = db_session.in_transaction()
            return AgentSimulationResult(
                simulation_id=simulation_id,
                engine_simulation_id="engine_visible_reservation",
                status="active",
                trace_id=getattr(command, "trace_id"),
                created_at=datetime.now(UTC),
            )

    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: ObservingEngine(),
    )

    response = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest.model_construct(
            client_request_key=str(uuid4()),
            provider_mode="fake",
            allow_live_provider=False,
            metadata=None,
        ),
        db_session,
        await _persist_operator(db_session, "operator_visible_reservation", agent.establishment_id),
    )

    assert response.simulation_id
    assert observed == {
        "simulation_count": 1,
        "call_status": "queued",
        "call_answered_at": None,
        "route_session_in_transaction": False,
    }


@pytest.mark.asyncio
async def test_same_turn_key_replays_without_duplicate_engine_effect(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same client_turn_key returns the original turn without a second engine feed."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)

    class CountingEngine:
        def __init__(self) -> None:
            self.turns = 0

        async def start_agent_simulation(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> AgentSimulationResult:
            del idempotency_key
            return AgentSimulationResult(
                simulation_id=getattr(command, "simulation_id"),
                engine_simulation_id="engine_turn_replay",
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
                engine_turn_id="engine_turn_once",
                response_text=f"answer {self.turns}",
                trace_id=getattr(command, "trace_id"),
                created_at=datetime.now(UTC),
            )

    engine = CountingEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    operator = await _persist_operator(db_session, "operator_turn_replay", agent.establishment_id)
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest.model_construct(
            client_request_key=str(uuid4()),
            provider_mode="fake",
            allow_live_provider=False,
            metadata=None,
        ),
        db_session,
        operator,
    )
    request = SimulationTurnRequest.model_construct(
        client_turn_key=str(uuid4()),
        message="What is next?",
        tool_invocations=[],
    )

    first = await create_simulation_turn(created.simulation_id, request, db_session, operator)
    second = await create_simulation_turn(created.simulation_id, request, db_session, operator)

    turn_count = await db_session.scalar(
        select(func.count())
        .select_from(AgentSimulationTurn)
        .where(AgentSimulationTurn.simulation_id == created.simulation_id)
    )
    assert second.turn_id == first.turn_id
    assert engine.turns == 1
    assert turn_count == 1


@pytest.mark.asyncio
async def test_turn_replay_after_later_sequence_returns_original_turn(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replayed old turn key returns its original sequence after later turns exist."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_turn_later_sequence", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    simulation_id = created.json()["simulation_id"]
    first_key = str(uuid4())

    first = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": first_key, "message": "first"},
    )
    later = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": str(uuid4()), "message": "second"},
    )
    replay = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": first_key, "message": "first"},
    )

    assert first.status_code == 201
    assert later.status_code == 201
    assert replay.status_code == 200
    assert replay.json()["turn_id"] == first.json()["turn_id"]
    assert replay.json()["sequence"] == 1
    assert later.json()["sequence"] == 2
    assert engine.turns == 2


@pytest.mark.asyncio
async def test_same_turn_key_changed_payload_conflicts_without_redispatch(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same turn key with changed text returns 409 and does not call the engine again."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_turn_conflict", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    simulation_id = created.json()["simulation_id"]
    turn_key = str(uuid4())

    first = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": turn_key, "message": "hello"},
    )
    conflict = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": turn_key, "message": "changed"},
    )

    assert first.status_code == 201
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "simulation_replay_hash_conflict"
    assert engine.turns == 1


@pytest.mark.asyncio
async def test_history_pagination_is_simulation_scoped(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn history is ordered by sequence and scoped to the requested simulation."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_history", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    first_sim = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    second_sim = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    first_sim_id = first_sim.json()["simulation_id"]
    second_sim_id = second_sim.json()["simulation_id"]
    for index in range(3):
        await client.post(
            f"/api/v1/simulations/{first_sim_id}/turns",
            json={"client_turn_key": str(uuid4()), "message": f"first {index}"},
        )
    await client.post(
        f"/api/v1/simulations/{second_sim_id}/turns",
        json={"client_turn_key": str(uuid4()), "message": "second tenant-visible sim"},
    )

    page = await client.get(
        f"/api/v1/agents/{agent.id}/simulations/{first_sim_id}/turns",
        params={"limit": 2},
    )

    assert page.status_code == 200
    body = page.json()
    assert [item["sequence"] for item in body["items"]] == [1, 2]
    assert all(item["simulation_id"] == first_sim_id for item in body["items"])
    assert body["next_cursor"] is not None


@pytest.mark.asyncio
async def test_tool_success_engine_error_preserves_uncertain_history(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool audit remains readable when engine dispatch fails after a tool effect."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)

    class EngineFailsTurn:
        async def start_agent_simulation(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> AgentSimulationResult:
            del idempotency_key
            return AgentSimulationResult(
                simulation_id=getattr(command, "simulation_id"),
                engine_simulation_id="engine_tool_then_fail",
                status="active",
                trace_id=getattr(command, "trace_id"),
                created_at=datetime.now(UTC),
            )

        async def simulate_text_turn(self, command: object, *, idempotency_key: str) -> object:
            del command, idempotency_key
            raise CallEngineError("synthetic engine failure after tool")

    class GatewaySucceeds:
        async def execute(self, session: AsyncSession, request: object) -> object:
            del session
            return SimpleNamespace(
                tool_name=getattr(request, "tool_name"),
                outcome="success",
                result={"handoff_requested": True},
                error=None,
                audit_id="audit_preserved_after_engine_error",
            )

    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: EngineFailsTurn(),
    )
    monkeypatch.setattr("control_plane.api.routers.simulations.tool_gateway", GatewaySucceeds())
    operator = await _persist_operator(db_session, "operator_tool_history", agent.establishment_id)
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest.model_construct(
            client_request_key=str(uuid4()),
            provider_mode="fake",
            allow_live_provider=False,
            metadata=None,
        ),
        db_session,
        operator,
    )

    response = await create_simulation_turn(
        created.simulation_id,
        SimulationTurnRequest.model_construct(
            client_turn_key=str(uuid4()),
            message="Please hand off",
            execution_mode="tool_diagnostic",
            tool_invocations=[
                SimulationToolInvocation(
                    tool_name="request_handoff",
                    arguments={"reason": "operator requested"},
                    invocation_id="handoff-once",
                )
            ],
        ),
        db_session,
        operator,
    )

    assert getattr(response, "operation_status") == "uncertain"
    assert response.response_text is None
    assert response.tool_results[0].audit_id == "audit_preserved_after_engine_error"

    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.id == response.turn_id)
    )
    assert turn is not None
    assert getattr(turn, "operation_status") == "uncertain"
    assert turn.tool_results == [
        {
            "tool_name": "request_handoff",
            "outcome": "success",
            "result": {"handoff_requested": True},
            "error": None,
            "audit_id": "audit_preserved_after_engine_error",
            "tool_call_id": None,
        }
    ]


@pytest.mark.asyncio
async def test_gateway_uncertainty_stops_remaining_effects_and_engine_dispatch(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An uncertain gateway result halts later tools and skips engine dispatch."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )

    class UncertainGateway:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def execute(self, session: AsyncSession, request: object) -> object:
            del session
            self.calls.append(getattr(request, "invocation_id"))
            return SimpleNamespace(
                tool_name=getattr(request, "tool_name"),
                outcome="uncertain",
                result=None,
                error="tool_execution_uncertain",
                audit_id="audit_uncertain_gateway",
            )

    gateway = UncertainGateway()
    monkeypatch.setattr("control_plane.api.routers.simulations.tool_gateway", gateway)
    operator = await _persist_operator(db_session, "operator_gateway_uncertain", agent.establishment_id)
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest.model_construct(
            client_request_key=str(uuid4()),
            provider_mode="fake",
            allow_live_provider=False,
            metadata=None,
        ),
        db_session,
        operator,
    )

    response = await create_simulation_turn(
        created.simulation_id,
        SimulationTurnRequest.model_construct(
            client_turn_key=str(uuid4()),
            message="Need help",
            execution_mode="tool_diagnostic",
            tool_invocations=[
                SimulationToolInvocation(
                    tool_name="request_handoff",
                    arguments={"reason": "uncertain"},
                    invocation_id="first-tool",
                ),
                SimulationToolInvocation(
                    tool_name="request_handoff",
                    arguments={"reason": "must-not-run"},
                    invocation_id="second-tool",
                ),
            ],
        ),
        db_session,
        operator,
    )

    assert response.operation_status == "uncertain"
    assert response.error_code == "tool_execution_uncertain"
    assert [result.audit_id for result in response.tool_results] == ["audit_uncertain_gateway"]
    assert gateway.calls == ["first-tool"]
    assert engine.turns == 0


@pytest.mark.asyncio
async def test_live_switch_off_preserves_authorized_audit_readback(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling live provider blocks new live dispatch but not authorized history reads."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "agent_simulation_live_provider_enabled", True, raising=False)
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_live_readback", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={
            "client_request_key": str(uuid4()),
            "provider_mode": "live",
            "allow_live_provider": True,
        },
    )

    monkeypatch.setattr(settings, "agent_simulation_live_provider_enabled", False, raising=False)
    rejected = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={
            "client_request_key": str(uuid4()),
            "provider_mode": "live",
            "allow_live_provider": True,
        },
    )
    readback = await client.get(
        f"/api/v1/agents/{agent.id}/simulations/{created.json()['simulation_id']}",
    )

    assert created.status_code == 201
    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "live_provider_disabled"
    assert readback.status_code == 200
    assert readback.json()["simulation_id"] == created.json()["simulation_id"]
    assert engine.starts == 1


@pytest.mark.asyncio
async def test_text_voice_mutual_admission_rejects_text_after_voice_claim(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulation with sticky voice_used rejects new text turns."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_voice_then_text", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    simulation_id = created.json()["simulation_id"]
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == simulation_id)
    )
    assert simulation is not None
    simulation.voice_used = True
    await db_session.commit()

    rejected = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": str(uuid4()), "message": "text after voice"},
    )

    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "simulation_voice_used"
    assert engine.turns == 0


@pytest.mark.asyncio
async def test_voice_ticket_rejects_pending_text_turn(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice admission is rejected while a text turn is still pending."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_text_then_voice", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    simulation_id = created.json()["simulation_id"]
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == simulation_id)
    )
    assert simulation is not None
    simulation.active_turn_id = "stn_pending_text"
    simulation.execution_state = "blocked"
    await db_session.commit()

    rejected = await client.post(f"/api/v1/simulations/{simulation_id}/voice-ticket")

    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "simulation_text_turn_in_progress"
    assert engine.voices == 0


@pytest.mark.asyncio
async def test_auth_revoked_during_tool_await_stops_next_effect(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh DB authority stops later effects even when stale user.memberships still allows them."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    user = await _persist_operator(db_session, "operator_revoked_mid_turn", agent.establishment_id)
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest(client_request_key=str(uuid4())),
        db_session,
        user,
    )

    class RevokingGateway:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def execute(self, session: AsyncSession, request: object) -> object:
            self.calls.append(getattr(request, "invocation_id"))
            await session.execute(
                delete(EstablishmentUser).where(
                    EstablishmentUser.user_id == user.id,
                    EstablishmentUser.establishment_id == agent.establishment_id,
                )
            )
            await session.commit()
            return SimpleNamespace(
                tool_name=getattr(request, "tool_name"),
                outcome="success",
                result={"ok": True},
                error=None,
                audit_id=f"audit_{getattr(request, 'invocation_id')}",
            )

    gateway = RevokingGateway()
    monkeypatch.setattr("control_plane.api.routers.simulations.tool_gateway", gateway)

    with pytest.raises(HTTPException) as exc_info:
        await create_simulation_turn(
            created.simulation_id,
            SimulationTurnRequest(
                client_turn_key=str(uuid4()),
                message="run one then stop",
                execution_mode="tool_diagnostic",
                tool_invocations=[
                    SimulationToolInvocation(
                        tool_name="request_handoff",
                        arguments={"reason": "first"},
                        invocation_id="before-revoke",
                    ),
                    SimulationToolInvocation(
                        tool_name="request_handoff",
                        arguments={"reason": "second"},
                        invocation_id="after-revoke",
                    ),
                ],
            ),
            db_session,
            user,
        )

    assert exc_info.value.status_code == 403
    assert gateway.calls == ["before-revoke"]
    assert engine.turns == 0


@pytest.mark.asyncio
async def test_cancelled_text_turn_keeps_pending_reservation_without_redispatch(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation propagates while leaving the committed pending turn identity."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_cancel_turn", agent.establishment_id)

    class CancellingEngine(_CountingSimulationEngine):
        async def simulate_text_turn(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> SimulationTurnResult:
            del command, idempotency_key
            self.turns += 1
            raise asyncio.CancelledError()

    engine = CancellingEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest(client_request_key=str(uuid4())),
        db_session,
        user,
    )
    turn_key = str(uuid4())

    with pytest.raises(asyncio.CancelledError):
        await create_simulation_turn(
            created.simulation_id,
            SimulationTurnRequest(client_turn_key=turn_key, message="cancel me"),
            db_session,
            user,
        )

    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(
            AgentSimulationTurn.simulation_id == created.simulation_id
        )
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
    )
    assert turn is not None
    assert simulation is not None
    assert turn.operation_status == "pending"
    assert simulation.active_turn_id == turn.id
    assert engine.turns == 1


@pytest.mark.asyncio
async def test_expired_create_replay_marks_pending_reservation_uncertain(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create-key readback fences off an expired pending reservation without redispatching."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_expired_create", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    request_key = str(uuid4())
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key},
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == created.json()["simulation_id"])
    )
    assert simulation is not None
    simulation.operation_status = "pending"
    simulation.execution_state = "blocked"
    simulation.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.commit()

    replay = await client.get(f"/api/v1/agents/{agent.id}/simulation-requests/{request_key}")

    assert replay.status_code == 200
    assert replay.json()["operation_status"] == "uncertain"
    assert replay.json()["error_code"] == "uncertain_expired"
    assert engine.starts == 1


@pytest.mark.asyncio
async def test_expired_turn_readback_marks_pending_turn_uncertain(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn-key readback expires a stuck pending turn without another engine dispatch."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_expired_turn", agent.establishment_id)
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    simulation_id = created.json()["simulation_id"]
    turn_key = str(uuid4())
    turn_response = await client.post(
        f"/api/v1/simulations/{simulation_id}/turns",
        json={"client_turn_key": turn_key, "message": "expire later"},
    )
    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(
            AgentSimulationTurn.id == turn_response.json()["turn_id"]
        )
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == simulation_id)
    )
    assert turn is not None
    assert simulation is not None
    turn.operation_status = "pending"
    turn.failure_code = None
    turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
    simulation.active_turn_id = turn.id
    simulation.execution_state = "blocked"
    await db_session.commit()

    replay = await client.get(f"/api/v1/simulations/{simulation_id}/turn-requests/{turn_key}")

    assert replay.status_code == 200
    assert replay.json()["operation_status"] == "uncertain"
    assert replay.json()["error_code"] == "uncertain_expired"
    assert engine.turns == 1


@pytest.mark.asyncio
async def test_late_create_finalization_keeps_pending_reservation_and_records_stale_metric(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A create result arriving after its fence does not overwrite the pending reservation."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr("control_plane.services.simulation_service.SIMULATION_DEADLINE_SECONDS", 1)
    metrics = _MetricRecorder()
    monkeypatch.setattr("control_plane.services.simulation_service.metrics", metrics)
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_late_create", agent.establishment_id)

    class SlowCreateEngine(_CountingSimulationEngine):
        async def start_agent_simulation(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> AgentSimulationResult:
            await asyncio.sleep(1.1)
            return await super().start_agent_simulation(command, idempotency_key=idempotency_key)

    engine = SlowCreateEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )

    response = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest(client_request_key=str(uuid4())),
        db_session,
        user,
    )

    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == response.simulation_id)
    )
    assert simulation is not None
    assert response.operation_status == "pending"
    assert simulation.operation_status == "pending"
    assert simulation.engine_simulation_id is None
    assert engine.starts == 1
    assert ("create", "stale_finalization") in metrics.operations


@pytest.mark.asyncio
async def test_late_turn_finalization_keeps_active_turn_and_records_stale_metric(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn result arriving after its fence cannot clear the active turn latch."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    metrics = _MetricRecorder()
    monkeypatch.setattr("control_plane.services.simulation_service.metrics", metrics)
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_late_turn", agent.establishment_id)

    class SlowTurnEngine(_CountingSimulationEngine):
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
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest(client_request_key=str(uuid4())),
        db_session,
        user,
    )
    monkeypatch.setattr("control_plane.services.simulation_service.SIMULATION_DEADLINE_SECONDS", 1)

    response = await create_simulation_turn(
        created.simulation_id,
        SimulationTurnRequest(client_turn_key=str(uuid4()), message="too late"),
        db_session,
        user,
    )

    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.id == response.turn_id)
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
    )
    assert turn is not None
    assert simulation is not None
    assert response.operation_status == "uncertain"
    assert turn.operation_status == "uncertain"
    assert turn.failure_code == "uncertain_expired"
    assert turn.engine_turn_id is None
    assert simulation.active_turn_id == turn.id
    assert engine.turns == 1
    assert ("turn", "stale_finalization") in metrics.operations


@pytest.mark.asyncio
async def test_cross_principal_create_key_readback_returns_404(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A browser replay key is scoped to the creating principal."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    creator = await _persist_operator(db_session, "operator_replay_owner", agent.establishment_id)
    other = await _persist_operator(db_session, "operator_replay_other", agent.establishment_id)
    request_key = str(uuid4())
    _override_user(test_app, creator)
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key},
    )
    assert created.status_code == 201

    _override_user(test_app, other)
    replay = await client.get(f"/api/v1/agents/{agent.id}/simulation-requests/{request_key}")

    assert replay.status_code == 404
    assert engine.starts == 1


@pytest.mark.asyncio
async def test_gateway_audit_manifest_readback_has_no_new_tool_effects(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical gateway audit IDs are manifest-linked and GET readback has no effects."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_audit_manifest", agent.establishment_id)
    _override_user(test_app, user)

    class EngineFailsAfterTool(_CountingSimulationEngine):
        async def simulate_text_turn(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> SimulationTurnResult:
            del command, idempotency_key
            self.turns += 1
            raise CallEngineError("synthetic engine failure after canonical tool audit")

    engine = EngineFailsAfterTool()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    turn_key = str(uuid4())
    submitted = await client.post(
        f"/api/v1/simulations/{created.json()['simulation_id']}/turns",
        json={
            "client_turn_key": turn_key,
            "message": "handoff then fail",
            "execution_mode": "tool_diagnostic",
            "tool_invocations": [
                {
                    "tool_name": "request_handoff",
                    "arguments": {"reason": "audit me", "phone": "+15555555555"},
                    "invocation_id": "handoff-manifest",
                }
            ],
        },
    )
    assert submitted.status_code == 201
    body = submitted.json()
    audit_id = body["tool_results"][0]["audit_id"]
    audit_count_before = await db_session.scalar(select(func.count()).select_from(CallToolLog))
    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.id == body["turn_id"])
    )
    assert turn is not None
    assert turn.tool_manifest == [
        {
            "ordinal": 0,
            "source": "tool_diagnostic",
            "tool_name": "request_handoff",
            "invocation_id": "handoff-manifest",
            "input_hash": turn.tool_manifest[0]["input_hash"],
            "audit_id": audit_id,
            "audit_key": f"{created.json()['call_id']}:tool:request_handoff:handoff-manifest",
        }
    ]

    readback = await client.get(
        f"/api/v1/simulations/{created.json()['simulation_id']}/turn-requests/{turn_key}"
    )
    audit_count_after = await db_session.scalar(select(func.count()).select_from(CallToolLog))

    assert readback.status_code == 200
    assert readback.json()["operation_status"] == "uncertain"
    assert readback.json()["tool_results"][0]["audit_id"] == audit_id
    assert readback.json()["tool_results"][0]["result"]["handoff_requested"] is True
    assert audit_count_before == 1
    assert audit_count_after == audit_count_before
    assert engine.turns == 1


@pytest.mark.asyncio
async def test_stale_finalization_preserves_gateway_audit_manifest_without_get_effects(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    test_engine: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A post-tool stale finalization keeps canonical audit manifest readback side-effect-free."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_late_manifest", agent.establishment_id)
    _override_user(test_app, user)
    observer_sessions = async_sessionmaker(
        test_engine,
        class_=ControlPlaneSession,
        expire_on_commit=False,
    )

    class EngineStealsTurnFenceBeforeReturning(_CountingSimulationEngine):
        async def simulate_text_turn(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> SimulationTurnResult:
            del idempotency_key
            self.turns += 1
            async with observer_sessions() as observer:
                simulation = await observer.scalar(
                    select(AgentSimulation).where(
                        AgentSimulation.id == getattr(command, "simulation_id")
                    )
                )
                assert simulation is not None
                assert simulation.active_turn_id is not None
                turn = await observer.scalar(
                    select(AgentSimulationTurn).where(
                        AgentSimulationTurn.id == simulation.active_turn_id
                    )
                )
                assert turn is not None
                turn.owner_token = f"stolen_{uuid4().hex}"
                await observer.commit()
            return SimulationTurnResult(
                simulation_id=getattr(command, "simulation_id"),
                engine_turn_id="engine_late_after_tool",
                response_text="must not commit after stale fence",
                trace_id=getattr(command, "trace_id"),
                created_at=datetime.now(UTC),
            )

    engine = EngineStealsTurnFenceBeforeReturning()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    metrics = _MetricRecorder()
    monkeypatch.setattr("control_plane.services.simulation_service.metrics", metrics)
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    turn_key = str(uuid4())
    submitted = await client.post(
        f"/api/v1/simulations/{created.json()['simulation_id']}/turns",
        json={
            "client_turn_key": turn_key,
            "message": "handoff then stale",
            "execution_mode": "tool_diagnostic",
            "tool_invocations": [
                {
                    "tool_name": "request_handoff",
                    "arguments": {"reason": "audit before stale"},
                    "invocation_id": "handoff-before-stale",
                }
            ],
        },
    )
    audit_count_before = await db_session.scalar(select(func.count()).select_from(CallToolLog))
    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(
            AgentSimulationTurn.id == submitted.json()["turn_id"]
        )
    )
    assert turn is not None
    turn.deadline_at = datetime.now(UTC) + timedelta(minutes=5)
    await db_session.commit()
    audit_id = submitted.json()["tool_results"][0]["audit_id"]

    readback = await client.get(
        f"/api/v1/simulations/{created.json()['simulation_id']}/turn-requests/{turn_key}"
    )
    audit_count_after = await db_session.scalar(select(func.count()).select_from(CallToolLog))

    assert submitted.status_code == 202
    assert submitted.json()["operation_status"] == "pending"
    assert submitted.json()["engine_turn_id"] is None
    assert turn.tool_manifest[0]["audit_id"] == audit_id
    assert readback.status_code == 200
    assert readback.json()["tool_results"][0]["audit_id"] == audit_id
    assert audit_count_before == 1
    assert audit_count_after == audit_count_before
    assert engine.turns == 1
    assert ("turn", "stale_finalization") in metrics.operations


@pytest.mark.asyncio
async def test_final_commit_db_down_preserves_pending_reservation_for_audit_recovery(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DB outage after committed audit returns opaque 503 and leaves readback recoverable."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(
        db_session,
        "operator_final_commit_db_down",
        agent.establishment_id,
    )
    _override_user(test_app, user)
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    commit_db_down = False
    original_commit = db_session.commit

    async def guarded_commit() -> None:
        if commit_db_down:
            raise RuntimeError("synthetic database unavailable after committed audit")
        await original_commit()

    monkeypatch.setattr(db_session, "commit", guarded_commit)

    class AuditCommitsThenDatabaseFails:
        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, session: AsyncSession, request: object) -> object:
            nonlocal commit_db_down
            self.calls += 1
            call_id = getattr(request, "call_id")
            tool_name = getattr(request, "tool_name")
            invocation_id = getattr(request, "invocation_id")
            audit_id = "tl_missing_manifest_link"
            session.add(
                CallToolLog(
                    id=audit_id,
                    call_id=call_id,
                    tool_name=tool_name,
                    invocation_id=invocation_id,
                    trace_id=getattr(request, "trace_id"),
                    schema_hash=getattr(request, "schema_hash"),
                    outcome="success",
                    arguments={"reason": "committed before route finalization"},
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
    created = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": str(uuid4())},
    )
    simulation_id = created.json()["simulation_id"]
    turn_key = str(uuid4())

    with pytest.raises(HTTPException) as exc_info:
        await create_simulation_turn(
            simulation_id,
            SimulationTurnRequest(
                client_turn_key=turn_key,
                message="commit audit then lose database",
                execution_mode="tool_diagnostic",
                tool_invocations=[
                    SimulationToolInvocation(
                        tool_name="request_handoff",
                        arguments={"reason": "recover me"},
                        invocation_id="missing-link",
                    )
                ],
            ),
            db_session,
            user,
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["code"] == "simulation_finalization_uncertain"
    commit_db_down = False
    await db_session.rollback()
    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.simulation_id == simulation_id)
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == simulation_id)
    )
    audit_count_before = await db_session.scalar(select(func.count()).select_from(CallToolLog))
    assert turn is not None
    assert simulation is not None
    assert turn.operation_status == "pending"
    assert turn.tool_results == []
    assert turn.tool_manifest[0]["audit_id"] is None
    assert simulation.active_turn_id == turn.id
    assert audit_count_before == 1

    turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.commit()
    recovered = await client.get(f"/api/v1/simulations/{simulation_id}/turn-requests/{turn_key}")
    audit_count_after = await db_session.scalar(select(func.count()).select_from(CallToolLog))

    assert recovered.status_code == 200
    assert recovered.json()["operation_status"] == "uncertain"
    assert recovered.json()["error_code"] == "uncertain_expired"
    assert recovered.json()["tool_results"] == [
        {
            "tool_name": "request_handoff",
            "outcome": "success",
            "result": {"handoff_requested": True, "success": True},
            "error": None,
            "audit_id": "tl_missing_manifest_link",
            "tool_call_id": None,
        }
    ]
    assert gateway.calls == 1
    assert engine.turns == 0
    assert audit_count_after == audit_count_before


@pytest.mark.asyncio
async def test_final_commit_failure_marks_turn_uncertain_with_preserved_audit_manifest(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed terminal commit falls back to uncertain without losing tool audit state."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(
        db_session,
        "operator_final_commit_fallback",
        agent.establishment_id,
    )
    fail_next_commit = False
    original_commit = db_session.commit

    async def fail_one_commit() -> None:
        nonlocal fail_next_commit
        if fail_next_commit:
            fail_next_commit = False
            raise RuntimeError("synthetic final commit failure")
        await original_commit()

    monkeypatch.setattr(db_session, "commit", fail_one_commit)

    class GatewayReturnsAudit:
        async def execute(self, session: AsyncSession, request: object) -> object:
            del session
            return SimpleNamespace(
                tool_name=getattr(request, "tool_name"),
                outcome="success",
                result={"handoff_requested": True, "success": True},
                error=None,
                audit_id="audit_before_final_commit_failure",
            )

    class EngineArmsFinalCommitFailure(_CountingSimulationEngine):
        async def simulate_text_turn(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> SimulationTurnResult:
            nonlocal fail_next_commit
            result = await super().simulate_text_turn(command, idempotency_key=idempotency_key)
            fail_next_commit = True
            return result

    engine = EngineArmsFinalCommitFailure()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    monkeypatch.setattr("control_plane.api.routers.simulations.tool_gateway", GatewayReturnsAudit())
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest(client_request_key=str(uuid4())),
        db_session,
        user,
    )

    response = await create_simulation_turn(
        created.simulation_id,
        SimulationTurnRequest(
            client_turn_key=str(uuid4()),
            message="commit fails after engine success",
            execution_mode="tool_diagnostic",
            tool_invocations=[
                SimulationToolInvocation(
                    tool_name="request_handoff",
                    arguments={"reason": "preserve audit"},
                    invocation_id="final-commit-fallback",
                )
            ],
        ),
        db_session,
        user,
    )

    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.id == response.turn_id)
    )
    simulation = await db_session.scalar(
        select(AgentSimulation).where(AgentSimulation.id == created.simulation_id)
    )
    assert turn is not None
    assert simulation is not None
    assert response.operation_status == "uncertain"
    assert response.error_code == "final_commit_uncertain"
    assert response.response_text is None
    assert response.tool_results[0].audit_id == "audit_before_final_commit_failure"
    assert turn.operation_status == "uncertain"
    assert turn.failure_code == "final_commit_uncertain"
    assert turn.tool_manifest[0]["audit_id"] == "audit_before_final_commit_failure"
    assert simulation.active_turn_id == turn.id
    assert simulation.execution_state == "blocked"
    assert engine.turns == 1


@pytest.mark.asyncio
async def test_manifest_audit_attachment_uses_tool_name_with_invocation_id(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same invocation_id on distinct tools attaches each audit to its own manifest entry."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    agent, version = await _published_agent(db_session)
    version.tools_config = {
        "runtime_tools": {
            "allowlist": ["request_handoff", "search_knowledge_base"],
            "writes_enabled": True,
        }
    }
    user = await _persist_operator(
        db_session,
        "operator_distinct_tool_same_invocation",
        agent.establishment_id,
    )

    class GatewayReturnsDistinctAudits:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def execute(self, session: AsyncSession, request: object) -> object:
            del session
            tool_name = getattr(request, "tool_name")
            self.calls.append(tool_name)
            return SimpleNamespace(
                tool_name=tool_name,
                outcome="success",
                result={"success": True, "tool": tool_name},
                error=None,
                audit_id=f"audit_{tool_name}",
            )

    gateway = GatewayReturnsDistinctAudits()
    engine = _CountingSimulationEngine()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    monkeypatch.setattr("control_plane.api.routers.simulations.tool_gateway", gateway)
    created = await create_agent_simulation(
        agent.id,
        SimulationCreateRequest(client_request_key=str(uuid4())),
        db_session,
        user,
    )

    response = await create_simulation_turn(
        created.simulation_id,
        SimulationTurnRequest(
            client_turn_key=str(uuid4()),
            message="use two tools with one model invocation id",
            execution_mode="tool_diagnostic",
            tool_invocations=[
                SimulationToolInvocation(
                    tool_name="request_handoff",
                    arguments={"reason": "first"},
                    invocation_id="same-model-id",
                ),
                SimulationToolInvocation(
                    tool_name="search_knowledge_base",
                    arguments={"query": "second"},
                    invocation_id="same-model-id",
                ),
            ],
        ),
        db_session,
        user,
    )

    turn = await db_session.scalar(
        select(AgentSimulationTurn).where(AgentSimulationTurn.id == response.turn_id)
    )
    assert turn is not None
    assert gateway.calls == ["request_handoff", "search_knowledge_base"]
    assert [entry["tool_name"] for entry in turn.tool_manifest] == [
        "request_handoff",
        "search_knowledge_base",
    ]
    assert [entry["audit_id"] for entry in turn.tool_manifest] == [
        "audit_request_handoff",
        "audit_search_knowledge_base",
    ]


@pytest.mark.asyncio
async def test_simulation_metrics_record_reservation_readback_replay_and_uncertainty(
    client: httpx.AsyncClient,
    test_app: FastAPI,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metrics expose coarse outcomes for durable create and turn operations."""
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    metrics = _MetricRecorder()
    monkeypatch.setattr("control_plane.services.simulation_service.metrics", metrics)
    agent, _ = await _published_agent(db_session)
    user = await _persist_operator(db_session, "operator_metrics", agent.establishment_id)
    _override_user(test_app, user)

    class EngineFailsTurn(_CountingSimulationEngine):
        async def simulate_text_turn(
            self,
            command: object,
            *,
            idempotency_key: str,
        ) -> SimulationTurnResult:
            del command, idempotency_key
            self.turns += 1
            raise CallEngineError("synthetic uncertainty for metrics")

    engine = EngineFailsTurn()
    monkeypatch.setattr(
        "control_plane.api.routers.simulations.get_call_engine_client",
        lambda: engine,
    )
    request_key = str(uuid4())
    create = await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key},
    )
    await client.post(
        f"/api/v1/agents/{agent.id}/simulations",
        json={"client_request_key": request_key},
    )
    await client.get(f"/api/v1/agents/{agent.id}/simulation-requests/{request_key}")
    turn_key = str(uuid4())
    turn = await client.post(
        f"/api/v1/simulations/{create.json()['simulation_id']}/turns",
        json={"client_turn_key": turn_key, "message": "metrics uncertainty"},
    )
    await client.get(f"/api/v1/simulations/{create.json()['simulation_id']}/turn-requests/{turn_key}")

    assert create.status_code == 201
    assert turn.status_code == 201
    assert turn.json()["operation_status"] == "uncertain"
    assert ("create", "reserved") in metrics.operations
    assert ("create", "succeeded") in metrics.operations
    assert ("create", "replay") in metrics.operations
    assert ("create", "readback") in metrics.operations
    assert ("turn", "reserved") in metrics.operations
    assert ("turn", "uncertain") in metrics.operations
    assert ("turn", "readback") in metrics.operations
