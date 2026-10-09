"""Fixed-deadline and per-effect ownership regressions (no provider I/O)."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import delete, select, update

from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser
from control_plane.schemas.simulation import SimulationCreateRequest, SimulationTurnRequest
from control_plane.services import simulation_service as service
from tests.test_agent_simulation_durability import (
    _CountingSimulationEngine,
    _persist_operator,
    _published_agent,
)


async def _setup(session, engine=None):
    agent, _ = await _published_agent(session)
    user = await _persist_operator(session, "operator_effect_fence", agent.establishment_id)
    engine = engine or _CountingSimulationEngine()
    result = await service.create_simulation(
        session, agent_id=agent.id, user=user, engine_client=engine,
        request=SimulationCreateRequest(client_request_key="46fb32a4-3d72-49d7-8c04-45a175bb9ace"),
        enforce_provider_mode=lambda _: None,
    )
    return user, engine, result


def _turn_request():
    return SimulationTurnRequest(
        client_turn_key="d88e97b7-b023-45ad-9056-6b7a725c1717", message="fenced turn",
        execution_mode="tool_diagnostic",
        tool_invocations=[
            {"tool_name": "request_handoff", "invocation_id": "first", "arguments": {}},
            {"tool_name": "request_handoff", "invocation_id": "second", "arguments": {}},
        ],
    )


@pytest.mark.asyncio
async def test_expired_before_create_dispatch_has_no_engine_effect(db_session, monkeypatch):
    monkeypatch.setattr(service, "SIMULATION_DEADLINE_SECONDS", -1)
    _, engine, result = await _setup(db_session)
    assert engine.starts == 0
    assert result.response.operation_status == "uncertain"
    assert result.response.error_code == "uncertain_expired"
    assert result.status_code == 201


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_fence", ["owner", "deadline", "parent"])
async def test_lost_ownership_after_tool_stops_all_next_effects(db_session, lost_fence):
    user, engine, created = await _setup(db_session)
    simulation_id = created.response.simulation_id

    class Gateway:
        calls = 0

        async def execute(self, session, request):
            self.calls += 1
            turn = await session.scalar(select(AgentSimulationTurn))
            if lost_fence == "parent":
                await session.execute(update(AgentSimulation).where(
                    AgentSimulation.id == simulation_id,
                ).values(active_turn_id=None, execution_state="blocked").execution_options(
                    synchronize_session=False,
                ))
            else:
                values = {"owner_token": "b33a04ef-9828-4e54-acb6-a378a783693b"}
                if lost_fence == "deadline":
                    values = {"deadline_at": datetime.now(UTC) - timedelta(seconds=1)}
                await session.execute(update(AgentSimulationTurn).where(
                    AgentSimulationTurn.id == turn.id,
                ).values(**values).execution_options(synchronize_session=False))
            await session.commit()
            return SimpleNamespace(tool_name=request.tool_name, outcome="success", result={},
                                   error=None, audit_id="audit_first")

    gateway = Gateway()
    result = await service.create_text_turn(
        db_session, simulation_id=simulation_id, user=user, engine_client=engine,
        gateway=gateway, request=_turn_request(),
    )
    assert gateway.calls == 1
    assert engine.turns == 0
    assert result.response.operation_status != "succeeded"


@pytest.mark.asyncio
async def test_changed_deadline_cannot_authorize_original_create_worker(db_session):
    class RenewingEngine(_CountingSimulationEngine):
        async def start_agent_simulation(self, command, *, idempotency_key):
            await db_session.execute(update(AgentSimulation).where(
                AgentSimulation.id == command.simulation_id,
            ).values(deadline_at=datetime.now(UTC) + timedelta(hours=1)).execution_options(
                synchronize_session=False,
            ))
            await db_session.commit()
            return await super().start_agent_simulation(command, idempotency_key=idempotency_key)

    _, engine, result = await _setup(db_session, RenewingEngine())
    assert engine.starts == 1
    assert result.response.operation_status == "pending"
    assert result.status_code == 202


@pytest.mark.asyncio
async def test_failed_expiry_cas_does_not_block_completed_parent(db_session):
    user, engine, created = await _setup(db_session)
    result = await service.create_text_turn(
        db_session, simulation_id=created.response.simulation_id, user=user, engine_client=engine,
        gateway=None, request=SimulationTurnRequest(
            client_turn_key="8d164ff9-f930-42e0-a744-dfddf572ab3b", message="one turn",
        ),
    )
    simulation = await db_session.get(AgentSimulation, created.response.simulation_id)
    turn = await db_session.get(AgentSimulationTurn, result.response.turn_id)
    turn.operation_status = "pending"
    turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.commit()
    # A concurrent finalizer won; leave this ORM instance as the stale GET snapshot.
    await db_session.execute(update(AgentSimulationTurn).where(
        AgentSimulationTurn.id == turn.id,
    ).values(operation_status="succeeded").execution_options(synchronize_session=False))
    await db_session.commit()
    await service._expire_pending_turn(db_session, simulation, turn)
    await db_session.refresh(simulation)
    assert simulation.execution_state == "ready"
    assert simulation.active_turn_id is None
    assert turn.operation_status == "succeeded"


@pytest.mark.asyncio
async def test_readback_expiry_uses_database_clock_not_fast_worker_clock(db_session, monkeypatch):
    _, _, created = await _setup(db_session)
    simulation = await db_session.get(AgentSimulation, created.response.simulation_id)
    simulation.operation_status = "pending"
    simulation.deadline_at = datetime.now(UTC) + timedelta(seconds=300)
    await db_session.commit()

    class FastWorkerClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=1)

    monkeypatch.setattr(service, "datetime", FastWorkerClock)
    await service._expire_pending_simulation(db_session, simulation)
    assert simulation.operation_status == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "turn"])
async def test_database_read_outage_after_effect_returns_opaque_503(db_session, monkeypatch, operation):
    original_execute = db_session.execute

    async def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic database read outage")

    class DatabaseFailingEngine(_CountingSimulationEngine):
        async def start_agent_simulation(self, command, *, idempotency_key):
            result = await super().start_agent_simulation(command, idempotency_key=idempotency_key)
            if operation == "create":
                monkeypatch.setattr(db_session, "execute", unavailable)
            return result

        async def simulate_text_turn(self, command, *, idempotency_key):
            result = await super().simulate_text_turn(command, idempotency_key=idempotency_key)
            monkeypatch.setattr(db_session, "execute", unavailable)
            return result

    engine = DatabaseFailingEngine()
    try:
        with pytest.raises(HTTPException) as exc:
            user, _, created = await _setup(db_session, engine)
            await service.create_text_turn(
                db_session, simulation_id=created.response.simulation_id, user=user,
                engine_client=engine, gateway=None, request=SimulationTurnRequest(
                    client_turn_key="0d3a00ec-0083-41c2-9992-0eab26d777e2", message="private input",
                ),
            )
        assert exc.value.status_code == 503
        assert exc.value.detail["simulation_id"].startswith("sim_")
        assert "private input" not in str(exc.value.detail)
        assert "synthetic database" not in str(exc.value.detail)
    finally:
        monkeypatch.setattr(db_session, "execute", original_execute)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "turn"])
async def test_revoked_authority_is_checked_after_failed_await(db_session, operation):
    class RevokingEngine(_CountingSimulationEngine):
        async def start_agent_simulation(self, command, *, idempotency_key):
            result = await super().start_agent_simulation(command, idempotency_key=idempotency_key)
            if operation == "create":
                await db_session.execute(delete(EstablishmentUser))
                await db_session.commit()
                raise RuntimeError("lost engine reply")
            return result

        async def simulate_text_turn(self, command, *, idempotency_key):
            await db_session.execute(delete(EstablishmentUser))
            await db_session.commit()
            raise RuntimeError("lost engine reply")

    with pytest.raises(HTTPException) as exc:
        user, engine, created = await _setup(db_session, RevokingEngine())
        if operation == "turn":
            await service.create_text_turn(
                db_session, simulation_id=created.response.simulation_id, user=user,
                engine_client=engine, gateway=None, request=SimulationTurnRequest(
                    client_turn_key="d4fc54b7-9681-4000-ae5b-1b7d8a17adcf", message="private input",
                ),
            )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_tool_progress_write_cannot_overwrite_new_terminal_owner(db_session, monkeypatch):
    user, engine, created = await _setup(db_session)
    simulation_id = created.response.simulation_id
    returned = False
    original_check = service._ensure_owned

    class Gateway:
        async def execute(self, session, request):
            nonlocal returned
            returned = True
            return SimpleNamespace(tool_name=request.tool_name, outcome="success", result={},
                                   error=None, audit_id="uncommitted_stale_audit")

    async def check_then_lose(*args, **kwargs):
        nonlocal returned
        await original_check(*args, **kwargs)
        if returned:
            returned = False
            await db_session.execute(update(AgentSimulationTurn).values(
                operation_status="uncertain", failure_code="uncertain_expired",
                tool_results=[],
            ).execution_options(synchronize_session=False))
            await db_session.execute(update(AgentSimulation).where(
                AgentSimulation.id == simulation_id,
            ).values(execution_state="blocked").execution_options(synchronize_session=False))
            await db_session.commit()

    monkeypatch.setattr(service, "_ensure_owned", check_then_lose)
    result = await service.create_text_turn(
        db_session, simulation_id=simulation_id, user=user, engine_client=engine,
        gateway=Gateway(), request=_turn_request(),
    )
    turn = await db_session.get(AgentSimulationTurn, result.response.turn_id)
    await db_session.refresh(turn)
    assert turn.operation_status == "uncertain"
    assert turn.tool_results == []
    assert turn.tool_manifest[0]["audit_id"] is None
    assert engine.turns == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("read_path", ["detail", "history"])
async def test_simulation_detail_and_history_expire_active_turn(db_session, monkeypatch, read_path):
    user, engine, created = await _setup(db_session)
    simulation_id = created.response.simulation_id

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(engine, "simulate_text_turn", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await service.create_text_turn(
            db_session, simulation_id=simulation_id, user=user, engine_client=engine,
            gateway=None, request=SimulationTurnRequest(
                client_turn_key="ec017109-5508-4304-bd7d-41dd3f8d9e32", message="pending",
            ),
        )
    turn = await db_session.scalar(select(AgentSimulationTurn))
    turn.deadline_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.commit()
    if read_path == "detail":
        detail = await service.get_simulation_detail(
            db_session, agent_id=created.response.agent_id, simulation_id=simulation_id, user=user,
        )
        assert detail.execution_state == "blocked"
    else:
        history = await service.list_turn_history(
            db_session, agent_id=created.response.agent_id, simulation_id=simulation_id,
            user=user, limit=50, cursor=None,
        )
        assert history.items[0].operation_status == "uncertain"
    await db_session.refresh(turn)
    assert turn.failure_code == "uncertain_expired"
