"""Every governed read tool against disposable, independently seeded CRM data.

No model inference or telephony is used. SQL seed is the only CRM mutation;
the destination transport rejects any write made while exercising the tools.
"""

import json
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest

from control_plane.config import settings
from control_plane.schemas.tools import ToolExecutionRequest
from control_plane.services.crm_adapter import SupabaseCrmAdapter
from control_plane.services.tool_gateway import (
    READ_TOOL_NAMES,
    REMOTE_TOOL_NAMES,
    UTILITY_TOOL_NAMES,
    ToolGateway,
)
from tests.test_crm_postgrest_integration import (
    ORG_A,
    ORG_B,
    RestV1ProxyTransport,
    _jwt_for_role,
    _psql,
    _psql_scalar,
    crm_postgrest_stack,
)
from tests.test_internal_tools import _seed_call

CUSTOMER_A = "11111111-1111-4111-8111-111111111111"
CUSTOMER_B = "22222222-2222-4222-8222-222222222222"
PHONE = "+15550009181"
MARKER = "RETORNO-918"
READS = [
    "get_customer_by_phone", "get_customer_by_id", "get_customer_facts",
    "get_pending_tasks", "get_call_history", "get_last_call", "get_call_script",
    "get_objection_handler", "search_knowledge_base", "calculate",
    "get_current_time", "format_date",
]
TABLES = ("customers", "customer_facts", "action_items", "calls", "call_scripts", "knowledge_base")


def _rows(postgres, table, condition="true", order="id"):
    return json.loads(_psql_scalar(postgres, f"""
        select coalesce(json_agg(row_to_json(row)), '[]') from (
            select * from {table} where {condition} order by {order}
        ) row;
    """))


@pytest.fixture(scope="module")
def seeded_catalog_crm():
    with crm_postgrest_stack("read-catalog") as (postgres, url):
        _psql(postgres, f"""
            insert into customers (id, org_id, name, phone) values
              ('{CUSTOMER_A}', '{ORG_A}', 'Cliente alvo I1', '{PHONE}'),
              ('{CUSTOMER_B}', '{ORG_B}', 'Cliente de outro tenant', '{PHONE}');
            insert into customer_facts (org_id, customer_id, fact_type, content) values
              ('{ORG_A}', '{CUSTOMER_A}', 'preferencia_contato', 'telefone à tarde'),
              ('{ORG_B}', '{CUSTOMER_B}', 'preferencia_contato', 'DADO PROIBIDO');
            insert into action_items (org_id, customer_id, description, status) values
              ('{ORG_A}', '{CUSTOMER_A}', 'Tarefa pendente I1', 'pending'),
              ('{ORG_A}', '{CUSTOMER_A}', 'Tarefa já encerrada I1', 'completed'),
              ('{ORG_B}', '{CUSTOMER_B}', 'DADO PROIBIDO', 'pending');
            insert into calls (org_id, customer_id, call_date, summary) values
              ('{ORG_A}', '{CUSTOMER_A}', '2024-03-01T12:00:00Z', 'Chamada anterior'),
              ('{ORG_A}', '{CUSTOMER_A}', '2024-03-02T12:00:00Z', 'Chamada mais recente'),
              ('{ORG_B}', '{CUSTOMER_B}', '2025-03-01T12:00:00Z', 'DADO PROIBIDO');
            insert into call_scripts (org_id, name, call_type, greeting) values
              ('{ORG_A}', 'roteiro-i1', 'inbound', 'Olá, roteiro conhecido I1.'),
              ('{ORG_B}', 'roteiro-i1', 'inbound', 'DADO PROIBIDO');
            insert into knowledge_base (org_id, category, title, content) values
              ('{ORG_A}', 'objection', 'Resposta conhecida I1', '{MARKER}: explique o retorno.'),
              ('{ORG_A}', 'general', 'Item sem correspondência', 'Texto que não corresponde à busca.'),
              ('{ORG_B}', 'objection', 'DADO PROIBIDO', '{MARKER}: DADO PROIBIDO');
        """)
        before = {table: _rows(postgres, table) for table in TABLES}
        yield postgres, url, before
        assert {table: _rows(postgres, table) for table in TABLES} == before


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", READS)
async def test_every_read_tool_reaches_real_destination_with_exact_seeded_values(
    db_session, monkeypatch, tmp_path, seeded_catalog_crm, tool_name,
):
    assert set(READS) == READ_TOOL_NAMES | UTILITY_TOOL_NAMES
    postgres, url, before = seeded_catalog_crm
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    # Keep the entire implemented catalog eligible; the read rehearsal does not
    # shrink the agent's allowlist to manufacture coverage or change tools.
    catalog = sorted(REMOTE_TOOL_NAMES)
    call = await _seed_call(db_session, call_id=str(uuid4()), org_id=ORG_A, phone=PHONE,
                           allowlist=catalog, writes_enabled=True)
    await db_session.commit()
    requests = []

    class ReadOnlyDestination(RestV1ProxyTransport):
        async def handle_async_request(self, request):
            requests.append({"method": request.method, "path": request.url.path,
                             "params": dict(request.url.params)})
            assert request.method == "GET", "read tool attempted a CRM mutation"
            assert request.url.params["org_id"] == f"eq.{ORG_A}"
            return await super().handle_async_request(request)

    arguments = {"customer_id": CUSTOMER_A}
    tenant = f"org_id = '{ORG_A}'"
    customer = f"{tenant} and customer_id = '{CUSTOMER_A}'"
    expected = None
    if tool_name in {"get_customer_by_phone", "get_customer_by_id"}:
        if tool_name == "get_customer_by_phone":
            arguments = {"phone_e164": PHONE}
        expected = {"success": True, "customer": _rows(postgres, "customers", f"{tenant} and id = '{CUSTOMER_A}'")[0]}
    elif tool_name == "get_customer_facts":
        expected = {"success": True, "facts": _rows(postgres, "customer_facts", customer, "created_at desc")}
    elif tool_name == "get_pending_tasks":
        expected = {"success": True, "tasks": _rows(postgres, "action_items", f"{customer} and status = 'pending'", "created_at desc")}
    elif tool_name in {"get_call_history", "get_last_call"}:
        history = _rows(postgres, "calls", customer, "call_date desc")
        expected = {"success": True, **({"calls": history} if tool_name == "get_call_history" else {"call": history[0]})}
    elif tool_name == "get_call_script":
        arguments = {"key": "roteiro-i1"}
        expected = {"success": True, "script": _rows(postgres, "call_scripts", f"{tenant} and name = 'roteiro-i1'")[0]}
    elif tool_name in {"search_knowledge_base", "get_objection_handler"}:
        results = _rows(postgres, "knowledge_base", f"{tenant} and content ilike '%{MARKER}%'")
        if tool_name == "search_knowledge_base":
            arguments = {"query": MARKER}
            expected = {"success": True, "results": results}
        else:
            arguments = {"objection": MARKER}
            expected = {"success": True, "objection": MARKER, "handler": results[0]}
    elif tool_name == "calculate":
        arguments = {"operation": "multiply", "a": 17, "b": 23}
        expected = {"success": True, "result": {"value": 391.0, "expression": "17 × 23"}, "tool": tool_name}
    elif tool_name == "format_date":
        arguments = {"date_string": "2024-02-29", "format": "iso"}
        expected = {"success": True, "result": {**arguments, "formatted": "2024-02-29"}, "tool": tool_name}
    else:
        arguments = {}
    transport = ReadOnlyDestination(url)
    try:
        adapter = SupabaseCrmAdapter(supabase_url="http://supabase.local.test",
            service_role_key=_jwt_for_role("service_role"), transport=transport, allow_unsafe_test_url=True)
        started = time.time()
        response = await ToolGateway(crm_adapter=adapter).execute(db_session, ToolExecutionRequest(
            call_id=call.id, tool_name=tool_name, arguments=arguments,
            invocation_id=f"i1:{tool_name}", trace_id=f"trace:i1:{tool_name}",
        ))
        ended = time.time()
        after = {table: _rows(postgres, table) for table in TABLES}
        checks = {
            "success": response.outcome == "success" and response.error is None,
            "database_unchanged": after == before,
            "crm_reads_are_real": bool(requests) if tool_name in READ_TOOL_NAMES else not requests,
            "tenant_scoped_http": all(row["params"].get("org_id") == f"eq.{ORG_A}" for row in requests),
        }
        if tool_name == "get_current_time":
            from datetime import datetime

            result = response.result["result"]
            parsed = datetime.fromisoformat(result["datetime"])
            checks["exact_clock_contract"] = started <= result["timestamp"] <= ended and abs(parsed.timestamp() - result["timestamp"]) < 0.001 and parsed.tzinfo is not None and bool(result["timezone"])
        else:
            checks["exact_sql_or_utility_result"] = response.result == expected
        evidence = {"tool_name": tool_name, "evidence_kind": "real_gateway_real_disposable_destination" if requests else "real_local_utility",
            "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "arguments": arguments, "allowed_catalog": catalog, "expected": expected,
            "result": response.model_dump(mode="json"), "destination_requests": requests,
            "llm_requests": 0, "crm_mutations_during_tool": 0,
            "limits": "Direct governed gateway invocation; no native LLM selection, speech or production credentials."}
        directory = Path(os.environ.get("I1_EVIDENCE_DIRECTORY", str(tmp_path)))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{tool_name}.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
        assert all(checks.values()), evidence
    finally:
        await transport.aclose()
