"""Simulator-only one-shot HTTP and durable uncertain-response boundary."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.demo.seed import seed_demo_database
from control_plane.services.call_engine import (
    CallEngineError,
    HttpCallEngineClient,
    SimulateTextTurnCommand,
    StartAgentSimulationCommand,
)


def _engine_response(request: httpx.Request, fault: str | None) -> httpx.Response:
    if fault == "timeout":
        raise httpx.ReadTimeout("synthetic reply loss", request=request)
    if fault == "malformed_json":
        return httpx.Response(200, text="not JSON")
    if fault == "non_object":
        return httpx.Response(200, json=[])
    command = json.loads(request.content)
    body: dict[str, object] = {
        "schema_version": 1,
        "simulation_id": command["simulation_id"],
        "trace_id": command["trace_id"],
        "created_at": datetime.now(UTC).isoformat(),
        "engine_simulation_id": "engine_simulation_boundary",
        "engine_turn_id": "engine_turn_boundary",
        "response_text": "synthetic successful reply",
        "status": "active",
    }
    if fault == "wrong_simulation":
        body["simulation_id"] = "other_simulation"
    elif fault == "wrong_trace":
        body["trace_id"] = "other_trace"
    elif fault == "missing_identity":
        body.pop("engine_simulation_id")
        body.pop("engine_turn_id")
    elif fault == "invalid_date":
        body["created_at"] = "not-a-date"
    return httpx.Response(int(fault) if fault and fault.isdigit() else 200, json=body)


@pytest.mark.parametrize("operation", ["create", "turn"])
@pytest.mark.parametrize("fault", [
    "202", "204", "302", "400", "408", "429", "500", "timeout", "malformed_json",
    "non_object", "wrong_simulation", "wrong_trace", "missing_identity", "invalid_date",
])
async def test_simulator_invalid_or_ambiguous_reply_has_exactly_one_http_attempt(
    operation: str, fault: str,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _engine_response(request, fault)

    engine = HttpCallEngineClient(
        "https://engine.test", "synthetic-service-token", max_attempts=3,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(CallEngineError):
        if operation == "create":
            await engine.start_agent_simulation(StartAgentSimulationCommand(
                simulation_id="sim_boundary", tenant_id="tenant_boundary",
                agent_id="agent_boundary", agent_version_id="version_boundary",
                call_id="call_boundary", trace_id="trace_boundary", prompt="synthetic",
                model_config={}, tools_config={},
            ), idempotency_key="boundary_create")
        else:
            await engine.simulate_text_turn(SimulateTextTurnCommand(
                simulation_id="sim_boundary", engine_simulation_id="engine_boundary",
                tenant_id="tenant_boundary", call_id="call_boundary", trace_id="trace_boundary",
                message="synthetic", tool_results=[],
            ), idempotency_key="boundary_turn")
    assert len(requests) == 1


@pytest.mark.parametrize("operation", ["create", "turn"])
@pytest.mark.parametrize("fault", ["202", "wrong_simulation"])
async def test_actual_api_persists_ambiguous_engine_reply_as_uncertain_without_replay(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch,
    operation: str, fault: str,
) -> None:
    seeded = await seed_demo_database(db_session)
    await db_session.commit()
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": seeded.operator_email, "password": seeded.admin_password},
    )
    assert login.status_code == 200, login.text
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        is_turn = request.url.path.endswith("/turns")
        fail_this_operation = (operation == "turn") == is_turn
        return _engine_response(request, fault if fail_this_operation else None)

    engine = HttpCallEngineClient(
        "https://engine.test", "synthetic-service-token", max_attempts=3,
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr("control_plane.api.routers.simulations.get_call_engine_client", lambda: engine)
    create_url = f"/api/v1/agents/{seeded.agent_id}/simulations"
    create_key = str(uuid4())
    created = await client.post(
        create_url, headers=headers, json={"client_request_key": create_key},
    )
    assert created.status_code == 201, created.text
    if operation == "create":
        result = created
        replay_url = create_url
        replay_body = {"client_request_key": create_key}
        lookup_url = f"/api/v1/agents/{seeded.agent_id}/simulation-requests/{create_key}"
    else:
        assert created.json()["operation_status"] == "succeeded"
        simulation_id = created.json()["simulation_id"]
        turn_key = str(uuid4())
        replay_url = f"/api/v1/simulations/{simulation_id}/turns"
        replay_body = {"client_turn_key": turn_key, "message": "synthetic customer input"}
        lookup_url = f"/api/v1/simulations/{simulation_id}/turn-requests/{turn_key}"
        result = await client.post(replay_url, headers=headers, json=replay_body)
    assert result.status_code == 201, result.text
    assert result.json()["operation_status"] == "uncertain"
    assert result.json()["can_submit"] is False
    if operation == "turn":
        assert result.json()["response_text"] is None
    effects_before_readback = len(requests)
    recovered = await client.get(lookup_url, headers=headers)
    assert recovered.status_code == 200, recovered.text
    replayed = await client.post(replay_url, headers=headers, json=replay_body)
    assert replayed.status_code == 200, replayed.text
    assert recovered.json() == replayed.json() == result.json()
    assert len(requests) == effects_before_readback == (2 if operation == "turn" else 1)
