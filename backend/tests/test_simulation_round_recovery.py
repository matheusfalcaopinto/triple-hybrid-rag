"""Timeout recovery reads one admitted round without repeating model or CRM work."""

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy import delete

from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.models.user import EstablishmentUser
from control_plane.services.call_engine import (
    CallEngineError,
    HttpCallEngineClient,
    SimulateTextTurnCommand,
)
from control_plane.services.simulation_service import create_text_turn
from control_plane.services.tool_gateway import ToolGateway
from tests.test_internal_tools import FakeCrmAdapter
from tests.test_simulation_model_tool_cycle import ScriptedEngine, _session


def _command(**changes):
    return SimulateTextTurnCommand(**{
        "simulation_id": "sim_recovery", "engine_simulation_id": "engine_recovery",
        "call_id": "call_recovery", "tenant_id": "tenant_recovery", "message": "Olá",
        "trace_id": "trace_recovery", "tool_results": [], "client_turn_id": "turn_recovery",
        **changes,
    })


def _response(command, *, tools=None):
    return {"schema_version": 1, "simulation_id": command.simulation_id,
            "trace_id": command.trace_id, "engine_turn_id": "round_recovered",
            "created_at": datetime.now(UTC).isoformat(), "response_text": "" if tools else "Concluído.",
            "tool_calls": tools or [], "finish_reason": "tool_calls" if tools else "stop"}


def _fingerprint(command):
    return hashlib.sha256(json.dumps({
        "message": command.message, "tool_results": command.tool_results,
        "policy": command.tool_execution_policy,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_kind", ["read", "total"])
async def test_timeout_gets_existing_round_with_exact_identity_and_no_post_retry(timeout_kind):
    command = _command(recovery_deadline_at=datetime.now(UTC) + timedelta(seconds=2))
    requests = []

    async def handler(request):
        requests.append(request)
        if request.method == "POST":
            if timeout_kind == "total":
                await asyncio.sleep(1)
            raise httpx.ReadTimeout("response lost after admission", request=request)
        assert request.url.path == "/v1/simulations/engine_recovery/turns/turn_recovery/rounds/0"
        assert request.url.params["tenant_id"] == command.tenant_id
        assert request.url.params["request_fingerprint"] == _fingerprint(command)
        assert request.headers["Authorization"] == "Bearer synthetic"
        completed = len(requests) >= 3
        return httpx.Response(200, json={"status": "completed" if completed else "pending",
            "request_fingerprint": _fingerprint(command), "result": _response(command) if completed else None,
            "error": None})

    client = HttpCallEngineClient("http://engine.test", "synthetic", transport=httpx.MockTransport(handler),
                                  total_timeout_seconds=0.02, max_attempts=5)
    result = await client.simulate_text_turn(command, idempotency_key="same-round")
    assert result.response_text == "Concluído."
    assert [request.method for request in requests] == ["POST", "GET", "GET"]
    assert "recovery_deadline_at" not in json.loads(requests[0].content)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["missing", "tenant", "fingerprint", "failed", "malformed", "upstream"])
async def test_unrecoverable_round_never_resubmits_inference(fault):
    command = _command()
    requests = []

    def handler(request):
        requests.append(request)
        if request.method == "POST":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        if fault in {"missing", "tenant", "upstream"}:
            return httpx.Response({"missing": 404, "tenant": 403, "upstream": 500}[fault])
        return httpx.Response(200, json={
            "status": "failed" if fault == "failed" else "completed",
            "request_fingerprint": "wrong" if fault == "fingerprint" else _fingerprint(command),
            "result": {"invalid": True} if fault == "malformed" else _response(command),
            "error": {"code": "llm_failed"} if fault == "failed" else None,
        })

    client = HttpCallEngineClient("http://engine.test", "synthetic", transport=httpx.MockTransport(handler))
    with pytest.raises(CallEngineError):
        await client.simulate_text_turn(command, idempotency_key="same-round")
    assert [request.method for request in requests] == ["POST", "GET"]


@pytest.mark.asyncio
async def test_recovery_stops_at_original_backend_deadline():
    command = _command(recovery_deadline_at=datetime.now(UTC) + timedelta(seconds=0.04))
    requests = []

    def handler(request):
        requests.append(request)
        if request.method == "POST":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        return httpx.Response(200, json={"status": "pending", "request_fingerprint": _fingerprint(command),
                                        "result": None, "error": None})

    client = HttpCallEngineClient("http://engine.test", "synthetic", transport=httpx.MockTransport(handler))
    started = asyncio.get_running_loop().time()
    with pytest.raises(CallEngineError):
        await client.simulate_text_turn(command, idempotency_key="same-round")
    assert asyncio.get_running_loop().time() - started < 0.25
    assert [request.method for request in requests] == ["POST", "GET"]


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline_source", ["expired", "parent", "engine"])
async def test_shared_deadline_also_bounds_initial_post(monkeypatch, deadline_source):
    from control_plane.services import call_engine

    command = _command(recovery_deadline_at=datetime.now(UTC) + timedelta(
        seconds=-1 if deadline_source == "expired" else (0.04 if deadline_source == "parent" else 10),
    ))
    if deadline_source == "engine":
        monkeypatch.setattr(call_engine, "SIMULATION_ROUND_RECOVERY_SECONDS", 0.04)
    requests = []

    async def handler(request):
        requests.append(request)
        await asyncio.sleep(0.15)
        return httpx.Response(201, json=_response(command))

    client = HttpCallEngineClient("http://engine.test", "synthetic", transport=httpx.MockTransport(handler))
    started = asyncio.get_running_loop().time()
    with pytest.raises(CallEngineError):
        await client.simulate_text_turn(command, idempotency_key="same-round")
    assert asyncio.get_running_loop().time() - started < 0.13
    assert [request.method for request in requests] == ([] if deadline_source == "expired" else ["POST"])


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [False, True])
async def test_recovered_model_tool_is_governed_once_after_current_authority_check(
    db_session, monkeypatch, revoke,
):
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-test", {"id": "cust-test", "phone": "+15550000000"})
    requests = []

    class RecoveryEngine(ScriptedEngine):
        async def simulate_text_turn(self, command, *, idempotency_key):
            async def handler(request):
                requests.append(request)
                if request.method == "POST" and command.round_index == 0:
                    raise httpx.ReadTimeout("response lost after inference started", request=request)
                if request.method == "GET":
                    if revoke:
                        await db_session.execute(delete(EstablishmentUser))
                        await db_session.commit()
                    return httpx.Response(200, json={
                        "status": "completed", "request_fingerprint": _fingerprint(command), "error": None,
                        "result": _response(command, tools=[{"tool_call_id": "recovered_task",
                            "tool_name": "create_task", "arguments": {"customer_id": "cust-test", "title": "Once"}}]),
                    })
                assert command.tool_results[0]["tool_call_id"] == "recovered_task"
                assert command.tool_results[0]["result"]["outcome"] == "success"
                return httpx.Response(201, json=_response(command))

            client = HttpCallEngineClient("http://engine.test", "synthetic", transport=httpx.MockTransport(handler))
            return await client.simulate_text_turn(command, idempotency_key=idempotency_key)

    engine = RecoveryEngine([])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=["create_task"])
    db_session.add(EstablishmentCrmBinding(id="binding-recovery", establishment_id=created.establishment_id,
        provider="supabase", external_account_id="org-test", is_active=True))
    await db_session.commit()
    from control_plane.schemas.simulation import SimulationTurnRequest

    request = SimulationTurnRequest(client_turn_key=str(uuid4()), message="Crie uma tarefa")
    arguments = dict(simulation_id=created.simulation_id, request=request, user=user,
                     engine_client=engine, gateway=ToolGateway(crm_adapter=adapter))
    if revoke:
        with pytest.raises(HTTPException) as caught:
            await create_text_turn(db_session, **arguments)
        assert caught.value.status_code == 403 and adapter.created_tasks == 0
        assert [row.method for row in requests] == ["POST", "GET"]
    else:
        result = await create_text_turn(db_session, **arguments)
        assert result.response.operation_status == "succeeded" and adapter.created_tasks == 1
        replay = await create_text_turn(db_session, **arguments)
        assert replay.response == result.response and adapter.created_tasks == 1
        assert [row.method for row in requests] == ["POST", "GET", "POST"]
