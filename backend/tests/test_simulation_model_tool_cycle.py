"""Model-driven text turns preserve prompt/config and govern every tool effect.

The engine doubles choose tools deterministically; these are offline protocol
regressions, not evidence of model inference or phone behavior.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import HTTPException, Response
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.calls import initiate_outbound_call
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, CallToolLog
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.models.simulation import AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser
from control_plane.schemas.agent import (
    MAX_AGENT_PROMPT_CHARS,
    AgentVersionCreate,
    ModelConfig,
    RuntimeToolsConfig,
)
from control_plane.schemas.call import OutboundCallRequest
from control_plane.schemas.simulation import (
    SimulationCreateRequest,
    SimulationToolInvocation,
    SimulationTurnRequest,
)
from control_plane.schemas.tools import ToolExecutionRequest
from control_plane.services.call_engine import (
    CallEngineError,
    FakeCallEngineClient,
    HttpCallEngineClient,
    SimulateTextTurnCommand,
    SimulationToolCall,
    SimulationTurnResult,
)
from control_plane.services.crm_adapter import CrmAdapterError
from control_plane.services.simulation_service import create_simulation, create_text_turn
from control_plane.services.tool_gateway import ToolGateway
from tests.test_agent_simulation_durability import (
    _CountingSimulationEngine,
    _persist_operator,
    _published_agent,
)
from tests.test_internal_tools import FakeCrmAdapter
from tests.test_outbound_policy import CapturingEngine


class ScriptedEngine(_CountingSimulationEngine):
    """A transparent test double: never a real model or live-certification receipt."""

    def __init__(self, rounds: list[tuple[SimulationToolCall, ...]]) -> None:
        super().__init__()
        self.rounds = rounds
        self.commands: list[SimulateTextTurnCommand] = []
        self.keys: list[str] = []
        self.created_commands: list[object] = []

    async def start_agent_simulation(self, command, *, idempotency_key):
        self.created_commands.append(command)
        return await super().start_agent_simulation(command, idempotency_key=idempotency_key)

    async def simulate_text_turn(self, command, *, idempotency_key):
        self.commands.append(command)
        self.keys.append(idempotency_key)
        self.turns += 1
        calls = self.rounds[command.round_index] if command.round_index < len(self.rounds) else ()
        return SimulationTurnResult(
            simulation_id=command.simulation_id,
            engine_turn_id=f"engine_round_{command.round_index}",
            response_text="" if calls else "Consultei o resultado; não vou repetir a gravação.",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
            tool_calls=calls,
            finish_reason="tool_calls" if calls else "stop",
        )


async def _session(db_session, monkeypatch, engine, *, tools, live=False, prompt=None, silent_tools=None):
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    monkeypatch.setattr(settings, "agent_simulation_live_provider_enabled", True)
    agent, version = await _published_agent(db_session)
    version.tools_config = {"runtime_tools": {"allowlist": tools, "writes_enabled": True}}
    if silent_tools is not None:
        version.tools_config["runtime_tools"]["silent_tools"] = silent_tools
    if prompt is not None:
        version.prompt = prompt
    user = await _persist_operator(db_session, "operator_model_cycle", agent.establishment_id)
    created = await create_simulation(
        db_session, agent_id=agent.id,
        request=SimulationCreateRequest(
            client_request_key=str(uuid4()), provider_mode="live" if live else "fake",
            allow_live_provider=live,
        ),
        user=user, engine_client=engine, enforce_provider_mode=lambda request: None,
    )
    return created.response, user, version


@pytest.mark.asyncio
async def test_model_selected_calculate_is_audited_then_returned_to_model_once(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = ScriptedEngine([(SimulationToolCall(
        "calc_1", "calculate", {"operation": "multiply", "a": 25, "b": 4},
    ),)])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=["calculate"])
    request = SimulationTurnRequest(client_turn_key=str(uuid4()), message="Quanto é 25 vezes 4?")
    gateway = ToolGateway(crm_adapter=FakeCrmAdapter())
    turn = await create_text_turn(
        db_session, simulation_id=created.simulation_id, request=request,
        user=user, engine_client=engine, gateway=gateway,
    )
    assert turn.response.operation_status == "succeeded"
    assert turn.response.execution_mode == "conversation"
    assert len(engine.commands) == 2
    initial, continuation = engine.commands
    assert initial.message == request.message and initial.tool_results == []
    assert initial.round_index == 0 and continuation.round_index == 1
    assert initial.client_turn_id == continuation.client_turn_id == turn.response.turn_id
    assert continuation.message == ""
    assert continuation.tool_results[0]["tool_call_id"] == "calc_1"
    result = continuation.tool_results[0]["result"]
    assert result["outcome"] == "success"
    assert result["result"] == {"success": True, "result": {"value": 100.0, "expression": "25 × 4"}, "tool": "calculate"}
    assert result["audit_id"] == turn.response.tool_results[0].audit_id
    assert len(set(engine.keys)) == 2
    saved = await db_session.get(AgentSimulationTurn, turn.response.turn_id)
    assert saved.tool_manifest[0]["source"] == "model"
    assert saved.tool_manifest[0]["tool_call_id"] == "calc_1"
    replay = await create_text_turn(
        db_session, simulation_id=created.simulation_id, request=request,
        user=user, engine_client=engine, gateway=gateway,
    )
    assert replay.response == turn.response
    assert engine.turns == 2
    assert await db_session.scalar(select(func.count()).select_from(CallToolLog)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_binding", ["tenant", "version"])
async def test_new_simulation_uuid_roundtrips_engine_identity_and_keeps_policy_scope(
    db_session, monkeypatch, invalid_binding,
):
    engine = ScriptedEngine([])
    created, _, version = await _session(db_session, monkeypatch, engine, tools=["calculate"])
    # The native engine preserves UUID call IDs through its UUID-typed media
    # context. Its remote gateway must receive the exact persisted identifier.
    engine_call_id = str(UUID(created.call_id))
    assert engine_call_id == created.call_id == engine.created_commands[0].call_id
    call = await db_session.get(Call, engine_call_id)
    assert call.establishment_id == created.establishment_id
    assert call.agent_version_id == version.id
    gateway = ToolGateway()

    async def execute():
        return await gateway.execute(db_session, ToolExecutionRequest(
            call_id=engine_call_id, tool_name="calculate", invocation_id=str(uuid4()),
            arguments={"operation": "multiply", "a": 7, "b": 6},
        ))

    result = await execute()
    assert result.outcome == "success" and result.result["result"]["value"] == 42
    db_session.add(Establishment(id="foreign-tenant", name="Other tenant"))
    await db_session.flush()
    db_session.add(Agent(id="foreign-agent", establishment_id="foreign-tenant", name="Other agent"))
    await db_session.flush()
    db_session.add(AgentVersion(id="foreign-version", agent_id="foreign-agent", name="Other version",
        status="published", prompt="Foreign policy", tools_config=version.tools_config))
    await db_session.flush()
    if invalid_binding == "tenant":
        call.establishment_id = "foreign-tenant"
    else:
        call.agent_version_id = "foreign-version"
    await db_session.flush()
    denied = await execute()
    assert denied.outcome == "denied" and denied.error == "call_policy_binding_invalid"


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments,error", [
    ({"operation": "divide", "a": 1, "b": 0}, "division_by_zero"),
    ({"operation": "add", "a": 1, "b": 2, "org_id": "foreign"}, "tenant_argument"),
])
async def test_tool_error_reaches_model_before_final_response(
    db_session, monkeypatch, arguments, error,
) -> None:
    engine = ScriptedEngine([(SimulationToolCall("bad_calc", "calculate", arguments),)])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=["calculate"])
    result = await create_text_turn(
        db_session, simulation_id=created.simulation_id,
        request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="Teste de erro"),
        user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
    )
    assert result.response.operation_status == "succeeded"
    assert engine.commands[1].tool_results[0]["result"]["error"] == error
    assert result.response.tool_results[0].error == error


@pytest.mark.asyncio
async def test_model_cannot_bypass_tool_allowlist(db_session, monkeypatch) -> None:
    adapter = FakeCrmAdapter()
    engine = ScriptedEngine([(SimulationToolCall(
        "denied_task", "create_task", {"title": "Forbidden", "customer_id": "customer"},
    ),)])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=["calculate"])
    result = await create_text_turn(
        db_session, simulation_id=created.simulation_id,
        request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="Crie tarefa"),
        user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=adapter),
    )
    assert result.response.operation_status == "succeeded"
    assert engine.commands[1].tool_results[0]["result"]["error"] == "tool_not_allowed"
    assert adapter.org_calls == [] and adapter.created_tasks == 0


@pytest.mark.asyncio
async def test_revoked_operator_cannot_execute_model_tool_response(db_session, monkeypatch):
    class RevokingEngine(ScriptedEngine):
        async def simulate_text_turn(self, command, *, idempotency_key):
            from sqlalchemy import delete

            result = await super().simulate_text_turn(command, idempotency_key=idempotency_key)
            await db_session.execute(delete(EstablishmentUser))
            await db_session.commit()
            return result

    engine = RevokingEngine([(SimulationToolCall(
        "no_effect", "calculate", {"operation": "add", "a": 1, "b": 2},
    ),)])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=["calculate"])
    with pytest.raises(HTTPException) as caught:
        await create_text_turn(
            db_session, simulation_id=created.simulation_id,
            request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="calculate"),
            user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
        )
    assert caught.value.status_code == 403
    assert engine.turns == 1
    assert await db_session.scalar(select(func.count()).select_from(CallToolLog)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("suppress_final", [False, True])
async def test_uncertain_write_allows_readback_but_never_second_mutation(
    db_session, monkeypatch, suppress_final,
):
    class WriteThenLoseReply(FakeCrmAdapter):
        async def create_task(self, *, org_id, customer_id, payload: Mapping[str, object]):
            await super().create_task(org_id=org_id, customer_id=customer_id, payload=payload)
            raise CrmAdapterError("reply_lost", "synthetic lost acknowledgement", uncertain=True)

    adapter = WriteThenLoseReply()
    adapter.add_customer("org-test", {"id": "cust-test", "phone": "+15550000000"})
    task_args = {"title": "Synthetic reconciliation", "customer_id": "cust-test"}
    class ReconciliationEngine(ScriptedEngine):
        async def simulate_text_turn(self, command, *, idempotency_key):
            from dataclasses import replace

            result = await super().simulate_text_turn(command, idempotency_key=idempotency_key)
            if suppress_final and command.round_index == 2:
                return replace(result, response_text="", llm_suppressed=True)
            return result

    engine = ReconciliationEngine([
        (SimulationToolCall("write_1", "create_task", task_args),),
        (
            SimulationToolCall("read_1", "get_pending_tasks", {"customer_id": "cust-test"}),
            SimulationToolCall("blind_retry", "create_task", task_args),
        ),
    ])
    created, user, _ = await _session(
        db_session, monkeypatch, engine, tools=["create_task", "get_pending_tasks"],
        silent_tools=["create_task", "get_pending_tasks"] if suppress_final else [],
    )
    db_session.add(EstablishmentCrmBinding(
        id="binding-test", establishment_id=created.establishment_id,
        provider="supabase", external_account_id="org-test", is_active=True,
    ))
    await db_session.commit()
    gateway = ToolGateway(crm_adapter=adapter)
    request = SimulationTurnRequest(client_turn_key=str(uuid4()), message="Crie tarefa e confira")
    result = await create_text_turn(
        db_session, simulation_id=created.simulation_id, request=request,
        user=user, engine_client=engine, gateway=gateway,
    )
    assert len(engine.commands) == 3
    assert [c.tool_execution_policy for c in engine.commands] == ["all", "read_only", "read_only"]
    uncertain = engine.commands[1].tool_results[0]["result"]
    assert uncertain["error"] == "tool_execution_uncertain"
    assert uncertain["result"]["uncertain"] is True
    reconciled, denied = engine.commands[2].tool_results
    assert reconciled["tool_call_id"] == "read_1"
    assert reconciled["result"]["result"]["tasks"][0]["title"] == task_args["title"]
    assert denied["result"]["error"] == "mutation_blocked_after_uncertainty"
    assert denied["result"]["outcome"] == "denied"
    assert adapter.created_tasks == 1
    assert result.response.operation_status == "uncertain"
    assert result.response.response_text == (
        None if suppress_final else "Consultei o resultado; não vou repetir a gravação."
    )
    assert result.response.can_submit is False
    assert [r.tool_call_id for r in result.response.tool_results] == ["write_1", "read_1", "blind_retry"]
    assert await db_session.scalar(select(func.count()).select_from(CallToolLog)) == 3
    replay = await create_text_turn(
        db_session, simulation_id=created.simulation_id, request=request,
        user=user, engine_client=engine, gateway=gateway,
    )
    assert replay.response == result.response and adapter.created_tasks == 1


@pytest.mark.asyncio
async def test_crm_reconciliation_reads_work_with_global_writes_disabled(db_session, monkeypatch):
    engine = ScriptedEngine([(SimulationToolCall(
        "read_only", "get_pending_tasks", {"customer_id": "cust-test"},
    ),)])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=["get_pending_tasks"])
    monkeypatch.setattr(settings, "crm_tools_write_enabled", False)
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-test", {"id": "cust-test", "phone": "+15550000000"})
    db_session.add(EstablishmentCrmBinding(
        id="binding-read", establishment_id=created.establishment_id,
        provider="supabase", external_account_id="org-test", is_active=True,
    ))
    await db_session.commit()
    result = await create_text_turn(
        db_session, simulation_id=created.simulation_id,
        request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="Confira tarefas"),
        user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=adapter),
    )
    assert result.response.tool_results[0].outcome == "success"
    assert engine.commands[1].tool_results[0]["result"]["result"]["tasks"] == []
    assert adapter.created_tasks == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("silent,operation", [(True, "multiply"), (False, "multiply"), (True, "invalid")])
async def test_empty_completion_is_accepted_only_for_successful_pinned_silent_tools(
    db_session, monkeypatch, silent, operation,
):
    class SuppressingEngine(ScriptedEngine):
        async def simulate_text_turn(self, command, *, idempotency_key):
            from dataclasses import replace

            result = await super().simulate_text_turn(command, idempotency_key=idempotency_key)
            return replace(result, response_text="", llm_suppressed=True) if command.round_index else result

    engine = SuppressingEngine([(SimulationToolCall(
        "silent_calc", "calculate", {"operation": operation, "a": 7, "b": 6},
    ),)])
    created, user, _ = await _session(
        db_session, monkeypatch, engine, tools=["calculate"],
        silent_tools=["calculate"] if silent else [],
    )
    result = await create_text_turn(
        db_session, simulation_id=created.simulation_id,
        request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="Execute silenciosamente"),
        user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
    )
    allowed_silence = silent and operation == "multiply"
    assert result.response.operation_status == ("succeeded" if allowed_silence else "uncertain")
    assert result.response.response_text == ("" if allowed_silence else None)
    assert len(engine.commands) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("format_name,formatted", [
    ("full", "Thursday, June 4, 2026"), ("short", "06/04/2026"),
    ("iso", "2026-06-04"), ("brazilian", "04/06/2026"),
])
async def test_local_date_utilities_are_model_callable_without_crm(
    db_session, monkeypatch, format_name, formatted,
):
    engine = ScriptedEngine([(
        SimulationToolCall("clock", "get_current_time", {}),
        SimulationToolCall("date", "format_date", {"date_string": "2026-06-04", "format": format_name}),
    )])
    created, user, _ = await _session(
        db_session, monkeypatch, engine, tools=["get_current_time", "format_date"],
    )
    monkeypatch.setattr(settings, "crm_tools_read_enabled", False)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", False)
    before = datetime.now(UTC).timestamp()
    result = await create_text_turn(
        db_session, simulation_id=created.simulation_id,
        request=SimulationTurnRequest(client_turn_key=str(uuid4()), message="Verifique horário e data"),
        user=user, engine_client=engine, gateway=ToolGateway(),
    )
    after = datetime.now(UTC).timestamp()
    assert result.response.operation_status == "succeeded"
    clock_result, date_result = engine.commands[1].tool_results
    assert clock_result["result"]["outcome"] == "success"
    clock = clock_result["result"]["result"]["result"]
    assert before <= clock["timestamp"] <= after
    assert datetime.fromisoformat(clock["datetime"]).timestamp() == clock["timestamp"]
    assert clock["timezone"]
    assert date_result["result"]["result"] == {
        "success": True, "tool": "format_date", "result": {
            "date_string": "2026-06-04", "format": format_name, "formatted": formatted,
        },
    }


@pytest.mark.asyncio
async def test_full_prompt_v4_reaches_simulation_and_outbound_without_slicing(db_session, monkeypatch):
    import hashlib

    prompt = (Path(__file__).resolve().parents[2] / "prompts/PROMPT_v4.md").read_text()
    assert len(prompt) > 4096
    assert AgentVersionCreate(name="v4", prompt=prompt).prompt == prompt
    engine = ScriptedEngine([])
    created, user, version = await _session(
        db_session, monkeypatch, engine, tools=["calculate"], live=True, prompt=prompt,
    )
    assert created.operation_status == "succeeded"
    assert created.runtime_mode == "live"
    assert engine.created_commands[0].prompt == prompt
    assert created.effective_config["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    outbound = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: outbound)
    await initiate_outbound_call(
        OutboundCallRequest(
            provider="fake", channel="pstn", to_e164="+15550002003",
            from_e164="+15550001000", agent_id=version.agent_id,
            idempotency_key="full-prompt-fake-dispatch",
        ), db_session, user, Response(), created.establishment_id,
    )
    command = outbound.commands[0]
    assert command.objective is None
    assert command.metadata["call_plan_prompt"] == prompt
    assert command.metadata["prompt_sha256"] == created.effective_config["prompt_sha256"]
    assert command.metadata["model_config"] == version.model_config
    assert command.metadata["tools_config"] == version.tools_config


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["fake_runtime", "prompt", "tools", "model"])
async def test_live_session_rejects_unacknowledged_configuration(db_session, monkeypatch, fault):
    class WrongReceipt(ScriptedEngine):
        async def start_agent_simulation(self, command, *, idempotency_key):
            from dataclasses import replace

            result = await super().start_agent_simulation(command, idempotency_key=idempotency_key)
            receipt = dict(result.effective_config)
            if fault == "prompt":
                receipt["prompt_sha256"] = "wrong"
            elif fault == "tools":
                receipt["tools_config_sha256"] = "wrong"
            elif fault == "model":
                receipt["model_config"] = {"provider": "different", "model": "different"}
            return replace(result, runtime_mode="fake" if fault == "fake_runtime" else "live",
                           effective_config=receipt)

    created, _, _ = await _session(db_session, monkeypatch, WrongReceipt([]), tools=[], live=True)
    assert created.operation_status == "uncertain"
    assert created.engine_simulation_id is not None  # identity remains available for cleanup
    assert created.can_submit is False


@pytest.mark.asyncio
async def test_fake_engine_never_certifies_live_configuration(db_session, monkeypatch):
    created, _, _ = await _session(
        db_session, monkeypatch, FakeCallEngineClient(), tools=[], live=True,
    )
    assert created.operation_status == "uncertain"
    assert created.runtime_mode != "live"


def test_version_prompt_limit_and_model_options_are_explicit():
    assert len(AgentVersionCreate(name="limit", prompt="a" * MAX_AGENT_PROMPT_CHARS).prompt) == MAX_AGENT_PROMPT_CHARS
    with pytest.raises(ValidationError):
        AgentVersionCreate(name="oversized", prompt="a" * (MAX_AGENT_PROMPT_CHARS + 1))
    config = ModelConfig(thinking={"type": "disabled"}, base_url="https://engine.invalid/v1")
    assert config.model_dump()["thinking"] == {"type": "disabled"}
    with pytest.raises(ValidationError):
        ModelConfig(thinking={"ignored": "option"})
    with pytest.raises(ValidationError):
        ModelConfig(api_key="must-not-be-a-version-option")


@pytest.mark.parametrize("allowlist,silent_tools", [
    (None, ["calculate"]), (["calculate"], ["get_pending_tasks"]),
    (["calculate"], ["calculate", "calculate"]),
])
def test_silent_policy_requires_unique_explicitly_allowed_tools(allowlist, silent_tools):
    with pytest.raises(ValidationError, match="silent_tools"):
        RuntimeToolsConfig(allowlist=allowlist, silent_tools=silent_tools)


@pytest.mark.asyncio
async def test_oversized_stored_prompt_is_rejected_before_engine_or_call_reservation(db_session, monkeypatch):
    engine = ScriptedEngine([])
    with pytest.raises(HTTPException) as caught:
        await _session(
            db_session, monkeypatch, engine, tools=[], prompt="a" * (MAX_AGENT_PROMPT_CHARS + 1),
        )
    assert caught.value.status_code == 422 and engine.starts == 0
    outbound = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: outbound)
    from tests.test_outbound_policy import _operator

    with pytest.raises(HTTPException) as caught:
        await initiate_outbound_call(
            OutboundCallRequest(
                provider="fake", channel="pstn", to_e164="+15550002003",
                from_e164="+15550001000", agent_id="agent_sim_durable",
                idempotency_key="oversized-fake-dispatch",
            ), db_session, _operator("operator_model_cycle", "est_sim_durable"), Response(),
            "est_sim_durable",
        )
    assert caught.value.status_code == 422
    assert outbound.commands == []
    assert await db_session.scalar(select(func.count()).select_from(Call)) == 0


def test_manual_invocations_require_explicit_diagnostic_mode():
    with pytest.raises(ValidationError, match="tool_diagnostic"):
        SimulationTurnRequest(
            client_turn_key=str(uuid4()), message="manual",
            tool_invocations=[SimulationToolInvocation(tool_name="calculate", invocation_id="manual")],
        )


@pytest.mark.asyncio
async def test_live_session_rejects_manual_tool_diagnostics(db_session, monkeypatch):
    engine = ScriptedEngine([])
    created, user, _ = await _session(db_session, monkeypatch, engine, tools=[], live=True)
    with pytest.raises(HTTPException) as caught:
        await create_text_turn(
            db_session, simulation_id=created.simulation_id,
            request=SimulationTurnRequest(
                client_turn_key=str(uuid4()), message="manual", execution_mode="tool_diagnostic",
                tool_invocations=[SimulationToolInvocation(tool_name="calculate", invocation_id="manual")],
            ), user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=FakeCrmAdapter()),
        )
    assert caught.value.detail["code"] == "manual_tools_require_fake_diagnostic"
    assert engine.turns == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("tools,finish_reason", [
    ([{"tool_call_id": "same", "tool_name": "calculate", "arguments": {}}] * 2, "tool_calls"),
    ([{"tool_call_id": "bad", "tool_name": "calculate", "arguments": []}], "tool_calls"),
    ([{"tool_call_id": "bad", "tool_name": "calculate", "arguments": {}}], "stop"),
    ([], "tool_calls"),
])
async def test_http_engine_rejects_ambiguous_tool_protocol_without_retry(tools, finish_reason):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={
            "schema_version": 1, "simulation_id": "sim_protocol", "trace_id": "trace_protocol",
            "engine_turn_id": "turn_protocol", "created_at": datetime.now(UTC).isoformat(),
            "response_text": "", "tool_calls": tools, "finish_reason": finish_reason,
        })

    client = HttpCallEngineClient(
        "https://engine.invalid", "synthetic", transport=httpx.MockTransport(handler),
    )
    with pytest.raises(CallEngineError):
        await client.simulate_text_turn(
            SimulateTextTurnCommand(
                simulation_id="sim_protocol", engine_simulation_id="engine_protocol",
                tenant_id="tenant_protocol", call_id="call_protocol", trace_id="trace_protocol",
                message="synthetic", tool_results=[], client_turn_id="stn_protocol",
            ), idempotency_key="protocol_once",
        )
    assert len(requests) == 1
