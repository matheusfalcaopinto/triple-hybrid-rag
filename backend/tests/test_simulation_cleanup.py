"""Simulation cleanup is authorized, idempotent and fences any late effects."""

import asyncio

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker

from control_plane.db.models.simulation import AgentSimulation
from control_plane.db.models.user import User
from control_plane.db.session import ControlPlaneSession
from control_plane.schemas.simulation import SimulationTurnRequest
from control_plane.services.call_engine import CallEngineError, HttpCallEngineClient
from control_plane.services.simulation_service import close_simulation, create_text_turn
from control_plane.services.tool_gateway import ToolGateway
from tests.test_agent_simulation_durability import _persist_operator
from tests.test_internal_tools import FakeCrmAdapter
from tests.test_simulation_model_tool_cycle import ScriptedEngine, _session


class ClosingEngine(ScriptedEngine):
    def __init__(self):
        super().__init__([])
        self.closes = []
        self.fail = False

    async def close_agent_simulation(self, engine_simulation_id, tenant_id):
        self.closes.append((engine_simulation_id, tenant_id))
        if self.fail:
            raise CallEngineError("synthetic cleanup unavailable")


@pytest.mark.asyncio
async def test_close_blocks_new_turns_preserves_history_and_replays_without_effect(db_session, monkeypatch):
    from uuid import uuid4

    engine = ClosingEngine()
    created, user, version = await _session(db_session, monkeypatch, engine, tools=[])
    request = SimulationTurnRequest(client_turn_key=str(uuid4()), message="Synthetic hello")
    original = await create_text_turn(
        db_session, simulation_id=created.simulation_id, request=request,
        user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
    )
    for _ in range(2):
        await close_simulation(
            db_session, agent_id=version.agent_id, simulation_id=created.simulation_id,
            user=user, engine_client=engine,
        )
    assert engine.closes == [(created.engine_simulation_id, created.establishment_id)]
    row = await db_session.get(AgentSimulation, created.simulation_id)
    assert row.status == "closed" and row.execution_state == "unavailable"
    replay = await create_text_turn(
        db_session, simulation_id=created.simulation_id, request=request,
        user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
    )
    assert replay.response.response_text == original.response.response_text
    assert engine.turns == 1
    with pytest.raises(HTTPException) as caught:
        await create_text_turn(
            db_session, simulation_id=created.simulation_id,
            request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="New effect"),
            user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
        )
    assert caught.value.detail["code"] == "simulation_closed"


@pytest.mark.asyncio
async def test_cleanup_failure_is_retryable_but_never_reopens_session(db_session, monkeypatch):
    engine = ClosingEngine()
    created, user, version = await _session(db_session, monkeypatch, engine, tools=[])
    engine.fail = True
    with pytest.raises(HTTPException) as caught:
        await close_simulation(
            db_session, agent_id=version.agent_id, simulation_id=created.simulation_id,
            user=user, engine_client=engine,
        )
    assert caught.value.status_code == 503
    row = await db_session.get(AgentSimulation, created.simulation_id)
    assert row.status == "closing" and row.execution_state == "unavailable"
    engine.fail = False
    await close_simulation(
        db_session, agent_id=version.agent_id, simulation_id=created.simulation_id,
        user=user, engine_client=engine,
    )
    await db_session.refresh(row)
    assert row.status == "closed" and len(engine.closes) == 2


@pytest.mark.asyncio
async def test_close_during_create_retains_late_engine_identity_until_cleanup_ack(db_session, monkeypatch):
    from control_plane.db.models.user import User

    class CloseDuringCreate(ClosingEngine):
        async def start_agent_simulation(self, command, *, idempotency_key):
            operator = await db_session.get(User, "operator_model_cycle")
            await close_simulation(
                db_session, agent_id=command.agent_id, simulation_id=command.simulation_id,
                user=operator, engine_client=self,
            )
            return await super().start_agent_simulation(command, idempotency_key=idempotency_key)

    engine = CloseDuringCreate()
    engine.fail = True
    created, user, version = await _session(db_session, monkeypatch, engine, tools=[])
    row = await db_session.get(AgentSimulation, created.simulation_id)
    assert row.status == "closing" and row.execution_state == "unavailable"
    assert row.engine_simulation_id is not None and len(engine.closes) == 1
    assert created.can_submit is False and engine.starts == 1
    engine.fail = False
    await close_simulation(
        db_session, agent_id=row.agent_id, simulation_id=created.simulation_id,
        user=user, engine_client=engine,
    )
    await db_session.refresh(row)
    assert row.status == "closed"
    assert engine.closes == [(row.engine_simulation_id, created.establishment_id)] * 2


@pytest.mark.asyncio
async def test_older_close_cannot_consume_late_engine_cleanup_obligation(
    db_session, test_engine, monkeypatch,
):
    sessions = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    closing_final, release_final = asyncio.Event(), asyncio.Event()

    class OverlappingClose(ClosingEngine):
        closing_task = None

        async def start_agent_simulation(self, command, *, idempotency_key):
            user = await db_session.get(User, "operator_model_cycle")
            # Release SQLite's read transaction before the second connection
            # commits closing; the test controls the final CAS interleaving.
            await db_session.commit()

            async def concurrent_close():
                async with sessions() as closing_session:
                    original_execute = closing_session.execute

                    async def gated_execute(statement, *args, **kwargs):
                        if (getattr(statement, "is_update", False)
                                and statement.table.name == "agent_simulations"
                                and statement.compile().params.get("status") == "closed"):
                            closing_final.set()
                            await release_final.wait()
                        return await original_execute(statement, *args, **kwargs)

                    monkeypatch.setattr(closing_session, "execute", gated_execute)
                    await close_simulation(closing_session, agent_id=command.agent_id,
                        simulation_id=command.simulation_id, user=user, engine_client=self)

            self.closing_task = asyncio.create_task(concurrent_close())
            await asyncio.wait_for(closing_final.wait(), 5)
            return await super().start_agent_simulation(command, idempotency_key=idempotency_key)

        async def close_agent_simulation(self, engine_simulation_id, tenant_id):
            self.closes.append((engine_simulation_id, tenant_id))
            if self.fail:
                release_final.set()
                await asyncio.wait_for(self.closing_task, 5)
                raise CallEngineError("synthetic late cleanup unavailable")

    engine = OverlappingClose()
    engine.fail = True
    try:
        created, user, _ = await _session(db_session, monkeypatch, engine, tools=[])
        async with sessions() as readback:
            row = await readback.get(AgentSimulation, created.simulation_id)
            assert row.status == "closing" and row.engine_simulation_id is not None
            engine_id, agent_id = row.engine_simulation_id, row.agent_id
        assert len(engine.closes) == 1
        engine.fail = False
        await close_simulation(db_session, agent_id=agent_id, simulation_id=created.simulation_id,
            user=user, engine_client=engine)
        async with sessions() as readback:
            row = await readback.get(AgentSimulation, created.simulation_id)
            assert row.status == "closed" and row.engine_simulation_id == engine_id
        assert engine.closes == [(engine_id, created.establishment_id)] * 2
    finally:
        release_final.set()
        if engine.closing_task is not None:
            if not engine.closing_task.done():
                engine.closing_task.cancel()
            await asyncio.gather(engine.closing_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cleanup_rechecks_operator_tenant_authority(db_session, monkeypatch):
    engine = ClosingEngine()
    created, user, version = await _session(db_session, monkeypatch, engine, tools=[])
    viewer = await _persist_operator(db_session, "cleanup_viewer", created.establishment_id, "viewer")
    with pytest.raises(HTTPException) as caught:
        await close_simulation(
            db_session, agent_id=version.agent_id, simulation_id=created.simulation_id,
            user=viewer, engine_client=engine,
        )
    assert caught.value.status_code == 403 and engine.closes == []
    with pytest.raises(HTTPException) as caught:
        await close_simulation(
            db_session, agent_id="wrong_agent", simulation_id=created.simulation_id,
            user=user, engine_client=engine,
        )
    assert caught.value.status_code == 404 and engine.closes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [204, 403, 500])
async def test_http_cleanup_checks_acknowledgement_and_tenant_scope(status):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.method == "DELETE"
        assert request.url.path == "/v1/simulations/engine_cleanup"
        assert request.url.params["tenant_id"] == "synthetic_tenant"
        assert request.headers["Authorization"] == "Bearer synthetic"
        return httpx.Response(status)

    client = HttpCallEngineClient(
        "https://engine.invalid", "synthetic", transport=httpx.MockTransport(handler),
    )
    if status == 204:
        await client.close_agent_simulation("engine_cleanup", "synthetic_tenant")
    else:
        with pytest.raises(CallEngineError):
            await client.close_agent_simulation("engine_cleanup", "synthetic_tenant")
    assert len(requests) == 1
