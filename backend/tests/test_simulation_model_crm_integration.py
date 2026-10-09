"""Backend model-tool seam against disposable real CRM storage and HTTP.

The scripted engine makes this an integration contract test, not LLM evidence.
"""

from uuid import uuid4

import httpx
import pytest

from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.schemas.simulation import SimulationTurnRequest
from control_plane.services.call_engine import SimulationToolCall
from control_plane.services.crm_adapter import SupabaseCrmAdapter
from control_plane.services.simulation_service import create_text_turn
from control_plane.services.tool_gateway import ToolGateway
from tests.test_crm_postgrest_integration import (
    ORG_A,
    RestV1ProxyTransport,
    _jwt_for_role,
    _psql_scalar,
    crm_postgrest_stack,
    supabase_adapter_for_postgrest,
)
from tests.test_simulation_model_tool_cycle import ScriptedEngine, _session


@pytest.mark.integration
@pytest.mark.asyncio
async def test_model_cycle_reconciles_lost_real_crm_write_without_duplicate(db_session, monkeypatch):
    with crm_postgrest_stack("sim-cycle-crm") as (postgres_name, url):
        async with supabase_adapter_for_postgrest(url) as adapter:
            customer = await adapter.create_customer(
                org_id=ORG_A, payload={"name": "Synthetic Cycle", "phone": "+15550005555"},
            )
        customer_id = customer["id"]
        task_args = {"customer_id": customer_id, "title": "Synthetic cycle reconciliation"}
        engine = ScriptedEngine([
            (SimulationToolCall("real_write", "create_task", task_args),),
            (
                SimulationToolCall("real_readback", "get_pending_tasks", {"customer_id": customer_id}),
                SimulationToolCall("repeated_write", "create_task", task_args),
            ),
        ])
        created, user, _ = await _session(
            db_session, monkeypatch, engine, tools=["create_task", "get_pending_tasks"],
        )
        db_session.add(EstablishmentCrmBinding(
            id="real-crm-binding", establishment_id=created.establishment_id,
            provider="supabase", external_account_id=ORG_A, is_active=True,
        ))
        await db_session.commit()

        class LoseTaskResponse(RestV1ProxyTransport):
            posts = 0

            async def handle_async_request(self, request):
                lose = request.method == "POST" and request.url.path.endswith("/action_items")
                # The destination adapter first tries its own key lookup after
                # losing the acknowledgement. Fail that read too, then allow the
                # model's authorized pending-task read to reconcile the commit.
                if request.method == "GET" and "idempotency_key" in request.url.params:
                    raise httpx.ReadTimeout("synthetic initial reconciliation outage", request=request)
                if lose:
                    self.posts += 1
                response = await super().handle_async_request(request)
                if lose:
                    await response.aread()
                    assert response.is_success
                    await response.aclose()
                    raise httpx.ReadTimeout("synthetic acknowledgement loss after CRM commit", request=request)
                return response

        transport = LoseTaskResponse(url)
        adapter = SupabaseCrmAdapter(
            supabase_url="http://supabase.local.test", service_role_key=_jwt_for_role("service_role"),
            transport=transport, allow_unsafe_test_url=True,
        )
        try:
            request = SimulationTurnRequest(client_turn_key=str(uuid4()), message="Crie e confira")
            result = await create_text_turn(
                db_session, simulation_id=created.simulation_id, request=request,
                user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=adapter),
            )
            assert result.response.operation_status == "uncertain"
            assert result.response.response_text
            assert result.response.tool_results[0].error == "tool_execution_uncertain"
            assert result.response.tool_results[1].outcome == "success"
            assert result.response.tool_results[2].error == "mutation_blocked_after_uncertainty"
            assert engine.commands[1].tool_results[0]["result"]["result"]["uncertain"] is True
            rows = engine.commands[2].tool_results[0]["result"]["result"]["tasks"]
            assert len(rows) == 1 and rows[0]["description"] == task_args["title"]
            replay = await create_text_turn(
                db_session, simulation_id=created.simulation_id, request=request,
                user=user, engine_client=engine, gateway=ToolGateway(crm_adapter=adapter),
            )
            assert replay.response == result.response
            assert transport.posts == 1 and engine.turns == 3
        finally:
            await transport.aclose()

        # Independent readback outside the tool cycle and its cached audit.
        async with supabase_adapter_for_postgrest(url) as fresh_adapter:
            rows = await fresh_adapter.list_pending_tasks(org_id=ORG_A, customer_id=customer_id)
            assert len(rows) == 1
        assert _psql_scalar(postgres_name, "select count(*) from action_items;") == "1"
