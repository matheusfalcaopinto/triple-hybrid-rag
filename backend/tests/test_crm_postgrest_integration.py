"""Supabase CRM adapter against real PostgREST and PostgreSQL."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import subprocess
import tempfile
import textwrap
import time
from collections.abc import AsyncIterator, Awaitable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.call import HandoffRequest
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.events.broker import EventBroker
from control_plane.services import handoff_fallback_service as fallback_module
from control_plane.services.crm_adapter import SupabaseCrmAdapter
from control_plane.services.handoff_fallback_service import handoff_fallback_service
from tests.test_handoff_fallback import FakeEngine, _engine, _seed_call_and_handoff
from tests.test_migrations import (
    _docker,
    _psql,
    _require_postgres_migration_integration,
    _start_postgres,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_SQL = REPO_ROOT / "database" / "schema.sql"

ORG_A = "00000000-0000-4000-8000-000000000001"
ORG_B = "00000000-0000-4000-8000-000000000002"
JWT_SECRET = "synthetic-postgrest-jwt-secret-32"


def _run_root_crm_probe(postgrest_url: str, payload: dict[str, object]) -> dict[str, object]:
    """Run real root SDK operations with no inherited credentials or repository .env."""
    executable = Path(os.environ.get("VOICE_AGENT_PYTHON", str(REPO_ROOT / ".venv/bin/python")))
    assert executable.is_file(), "mandatory root SDK environment is unavailable"
    script = textwrap.dedent(r'''
    import asyncio
    import dataclasses
    import enum
    import json
    import sys
    import httpx
    from supabase import ClientOptions, create_client
    from voice_agent.config import Settings
    from voice_agent.context import prefetch_customer_context
    from voice_agent.services import post_call as post_call_module
    from voice_agent.tools import (
        crm_calls,
        crm_customer,
        crm_facts,
        crm_knowledge,
        crm_scripts,
        crm_tasks,
    )
    from voice_agent.tools._crm_scope import resolve_standalone_crm_scope
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext
    from voice_agent.tools.server import MCPToolsServer

    payload = json.load(sys.stdin)
    target = httpx.URL(payload["url"])
    assert target.scheme == "http" and target.host == "127.0.0.1" and target.port
    summary_generation_count = {"value": 0}

    class RootPostgrestTransport(httpx.BaseTransport):
        def __init__(self):
            self.inner = httpx.HTTPTransport(trust_env=False)
            self.request_count = 0

        def handle_request(self, request):
            assert (request.url.scheme, request.url.host, request.url.port) == (
                target.scheme, target.host, target.port
            ), "unexpected root SDK destination"
            assert request.url.path.startswith("/rest/v1/")
            self.request_count += 1
            request.url = request.url.copy_with(path=request.url.path[len("/rest/v1"):])
            return self.inner.handle_request(request)

        def close(self):
            self.inner.close()

    def normalize_probe_value(value):
        if dataclasses.is_dataclass(value):
            return normalize_probe_value(dataclasses.asdict(value))
        if isinstance(value, enum.Enum):
            return value.value
        if isinstance(value, dict):
            return {key: normalize_probe_value(inner) for key, inner in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize_probe_value(inner) for inner in value]
        return value

    def build_settings(org_id, establishment_id=None):
        values = {
            "crm_default_org_id": org_id,
            "supabase_url": "",
            "supabase_service_role_key": "",
        }
        if establishment_id is not None:
            values["establishment_id"] = establishment_id
        return Settings(_env_file=None, **values)

    def build_tool_context(operation, scope):
        return ToolRuntimeContext(
            tenant_id=operation.get("tenant_id"),
            crm_scope=scope,
            environment="production",
        )

    def new_execution_session(operation, context):
        return ToolExecutionSession.from_runtime_context(
            context,
            call_sid=operation.get("call_sid") or "",
            coordinator=None,
            mutation_cache_limit=256,
        )

    async def call_tool(server, name, arguments, context, invocation_id):
        return await server.call_tool_async(
            name,
            arguments,
            context=context,
            invocation_id=invocation_id,
        )

    async def counted_summary(transcript):
        summary_generation_count["value"] += 1
        return payload.get("summary_text") or transcript

    transport = RootPostgrestTransport()
    with httpx.Client(transport=transport, trust_env=False) as http:
        client = create_client(payload["url"], payload["jwt"],
            options=ClientOptions(httpx_client=http))
        for module in (crm_customer, crm_calls, crm_facts, crm_tasks, crm_scripts, crm_knowledge):
            module.get_supabase_client = lambda: client
        post_call_module.generate_ai_summary = counted_summary
        sessions = {}
        transient_sessions = []

        def get_operation_session(operation, context):
            session_key = operation.get("session_key")
            if session_key:
                session = sessions.get(session_key)
                if session is None:
                    session = new_execution_session(operation, context)
                    sessions[session_key] = session
                return session
            if operation.get("use_execution_session"):
                session = new_execution_session(operation, context)
                transient_sessions.append(session)
                return session
            return None

        async def run_operation(operation):
            mode = operation["mode"]
            org_id = operation.get("org_id") or payload["org_id"]
            settings = build_settings(org_id, operation.get("establishment_id"))
            scope = None if mode in {"missing_scope", "managed"} else resolve_standalone_crm_scope(settings)
            context = build_tool_context(operation, scope)
            execution_session = get_operation_session(operation, context)
            if execution_session is not None:
                context = dataclasses.replace(context, execution_session=execution_session)
            server = MCPToolsServer(context=context)

            if mode == "tool":
                return await call_tool(
                    server,
                    operation["name"],
                    operation.get("arguments", {}),
                    context,
                    operation.get("invocation_id") or f"probe:{operation['label']}",
                )
            if mode == "direct":
                modules = {
                    "crm_calls": crm_calls,
                    "crm_customer": crm_customer,
                    "crm_facts": crm_facts,
                    "crm_knowledge": crm_knowledge,
                    "crm_scripts": crm_scripts,
                    "crm_tasks": crm_tasks,
                }
                function = getattr(modules[operation["module"]], operation["name"])
                return function(**operation.get("arguments", {}), _crm_scope=scope)
            if mode == "missing_scope":
                return await call_tool(
                    server,
                    operation["name"],
                    operation.get("arguments", {}),
                    context,
                    operation.get("invocation_id") or f"probe:{operation['label']}",
                )
            if mode == "managed":
                managed_scope = (
                    operation.get("with_forged_scope") and resolve_standalone_crm_scope(settings)
                )
                managed_context = build_tool_context(operation, managed_scope)
                managed_server = MCPToolsServer(context=managed_context)
                return await call_tool(
                    managed_server,
                    operation["name"],
                    operation.get("arguments", {}),
                    managed_context,
                    operation.get("invocation_id") or f"probe:{operation['label']}",
                )
            if mode == "prefetch":
                return await prefetch_customer_context(operation["phone"], crm_scope=scope)
            if mode == "post_call":
                post_call_module.SETTINGS.use_ai_summary_generation = True
                assert execution_session is not None
                return await post_call_module.process_post_call(
                    call_sid=operation["call_sid"],
                    caller_phone=operation["caller_phone"],
                    duration=operation.get("duration", 10.0),
                    messages=operation["messages"],
                    customer_id=operation.get("customer_id"),
                    call_type=operation.get("call_type", "inbound_support"),
                    crm_scope=scope,
                    execution_session=execution_session,
                )
            raise AssertionError(f"unknown operation mode: {mode}")

        async def main():
            results = []
            try:
                for operation in payload["operations"]:
                    before = transport.request_count
                    try:
                        value = await run_operation(operation)
                        value = normalize_probe_value(value)
                        results.append({
                            "name": operation.get("label") or operation.get("name") or operation["mode"],
                            "ok": True,
                            "value": value,
                            "http_count": transport.request_count - before,
                        })
                    except Exception as exc:
                        results.append({
                            "name": operation.get("label") or operation.get("name") or operation["mode"],
                            "ok": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "http_count": transport.request_count - before,
                        })
                return results
            finally:
                for session in [*sessions.values(), *transient_sessions]:
                    session.close()

        result = {
            "results": asyncio.run(main()),
            "http_count": transport.request_count,
            "summary_generation_count": summary_generation_count["value"],
        }
        print("ROOT_CRM_RESULT=" + json.dumps(result, default=str))
        ''').replace("\n\t", "\n")
    with tempfile.TemporaryDirectory(
        prefix="root-crm-sdk-", dir=os.environ.get("TMPDIR", REPO_ROOT / ".omx"),
    ) as cwd:
        env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CRM_DEFAULT_ORG_ID": str(payload["org_id"]),
            "SUPABASE_URL": "",
            "SUPABASE_KEY": "",
            "SUPABASE_SERVICE_ROLE_KEY": "",
            "SUPABASE_SERVICE_KEY": "",
        }
        if payload.get("establishment_id") is not None:
            env["ESTABLISHMENT_ID"] = str(payload["establishment_id"])
        result = subprocess.run(
            [str(executable), "-c", script],
            cwd=cwd,
            env=env,
            input=json.dumps({"url": postgrest_url, "jwt": _jwt_for_role("service_role"), **payload}),
            text=True,
            capture_output=True,
            timeout=45,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    outputs = [line.removeprefix("ROOT_CRM_RESULT=") for line in result.stdout.splitlines()
               if line.startswith("ROOT_CRM_RESULT=")]
    assert len(outputs) == 1, result.stdout
    return dict(json.loads(outputs[0]))


def _only_probe_result(probe: dict[str, object], name: str) -> dict[str, object]:
    matches = [
        item for item in probe["results"]
        if isinstance(item, dict) and item.get("name") == name
    ]
    assert len(matches) == 1, probe
    return matches[0]


def _post_call_phase(outcome: object, phase_name: str) -> dict[str, object]:
    assert isinstance(outcome, dict), outcome
    phase = outcome.get(phase_name)
    assert isinstance(phase, dict), outcome
    return phase


def _seed_root_crm_isolation_rows(postgres_name: str) -> dict[str, str]:
    ids = {
        "customer_a": "00000000-0000-4000-8000-0000000000a1",
        "customer_b": "00000000-0000-4000-8000-0000000000b1",
        "call_a": "00000000-0000-4000-8000-0000000000a2",
        "call_b": "00000000-0000-4000-8000-0000000000b2",
        "fact_a": "00000000-0000-4000-8000-0000000000a3",
        "fact_b": "00000000-0000-4000-8000-0000000000b3",
        "task_a": "00000000-0000-4000-8000-0000000000a4",
        "task_b": "00000000-0000-4000-8000-0000000000b4",
        "script_a": "00000000-0000-4000-8000-0000000000a5",
        "script_b": "00000000-0000-4000-8000-0000000000b5",
        "knowledge_a": "00000000-0000-4000-8000-0000000000a6",
        "knowledge_b": "00000000-0000-4000-8000-0000000000b6",
        "forged_call": "00000000-0000-4000-8000-00000000f0c1",
        "forged_fact": "00000000-0000-4000-8000-00000000f0f1",
        "forged_task": "00000000-0000-4000-8000-00000000f0a1",
        "new_call": "00000000-0000-4000-8000-00000000ca12",
        "foreign_customer_call": "00000000-0000-4000-8000-00000000ca13",
        "fact_delete_a": "00000000-0000-4000-8000-00000000da31",
        "task_complete_a": "00000000-0000-4000-8000-00000000da41",
        "task_update_a": "00000000-0000-4000-8000-00000000da42",
        "task_delete_a": "00000000-0000-4000-8000-00000000da43",
        "knowledge_delete_a": "00000000-0000-4000-8000-00000000da61",
    }
    _psql(
        postgres_name,
        f"""
        insert into customers(id, org_id, phone, name, email, company, status) values
        ('{ids['customer_b']}', '{ORG_B}', '+15550000421', 'Foreign B',
         'foreign@example.test', 'SharedCo', 'qualified'),
        ('{ids['customer_a']}', '{ORG_A}', '+15550000421', 'Scoped A',
         'scoped@example.test', 'SharedCo', 'contacted');

        insert into calls(id, org_id, customer_id, call_type, outcome, transcript, summary) values
        ('{ids['call_b']}', '{ORG_B}', '{ids['customer_b']}', 'inbound_support',
         'callback', 'foreign transcript', 'foreign callback'),
        ('{ids['call_a']}', '{ORG_A}', '{ids['customer_a']}', 'inbound_support',
         'callback', 'own transcript', 'own callback'),
        ('{ids['forged_call']}', '{ORG_A}', '{ids['customer_b']}', 'inbound_support',
         'callback', 'forged transcript', 'forged relationship');

        insert into customer_facts(id, org_id, customer_id, fact_type, content, learned_from_call) values
        ('{ids['fact_b']}', '{ORG_B}', '{ids['customer_b']}', 'preference',
         'Foreign preference', '{ids['call_b']}'),
        ('{ids['fact_a']}', '{ORG_A}', '{ids['customer_a']}', 'preference',
         'Scoped preference', '{ids['call_a']}'),
        ('{ids['forged_fact']}', '{ORG_A}', '{ids['customer_b']}', 'preference',
         'Forged cross relationship', '{ids['call_b']}');

        insert into action_items(id, org_id, customer_id, created_in_call, task_type,
                                 description, status, priority, assigned_to, due_date) values
        ('{ids['task_b']}', '{ORG_B}', '{ids['customer_b']}', '{ids['call_b']}',
         'follow_up', 'Foreign pending', 'pending', 'high', 'agent-a', '2026-09-08T12:00:00Z'),
        ('{ids['task_a']}', '{ORG_A}', '{ids['customer_a']}', '{ids['call_a']}',
         'follow_up', 'Scoped pending', 'pending', 'high', 'agent-a', '2026-09-08T12:00:00Z'),
        ('{ids['forged_task']}', '{ORG_A}', '{ids['customer_b']}', '{ids['call_b']}',
         'follow_up', 'Forged cross task', 'pending', 'high', 'agent-a', '2026-09-08T12:00:00Z');

        insert into call_scripts(id, org_id, name, call_type, industry, greeting,
                                 qualification_questions, objection_handlers,
                                 call_goals, closing_statements, active) values
        ('{ids['script_b']}', '{ORG_B}', 'Foreign script', 'inbound_support', null,
         'foreign greeting', '[]'::jsonb, '{{"price": "foreign"}}'::jsonb,
         '[]'::jsonb, 'foreign closing', true),
        ('{ids['script_a']}', '{ORG_A}', 'Scoped script', 'inbound_support', null,
         'scoped greeting', '[]'::jsonb, '{{"price": "scoped"}}'::jsonb,
         '[]'::jsonb, 'scoped closing', true);

        insert into knowledge_base(id, org_id, category, title, content, keywords, access_count) values
        ('{ids['knowledge_b']}', '{ORG_B}', 'faq', 'Foreign shared isolation',
         'foreign shared isolation answer', 'shared isolation', 50),
        ('{ids['knowledge_a']}', '{ORG_A}', 'faq', 'Scoped shared isolation',
         'scoped shared isolation answer', 'shared isolation', 40);
        """,
    )
    return ids


def test_root_crm_probe_honors_explicit_interpreter_without_forwarding_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    executable = tmp_path / "isolated-python"
    executable.touch()
    monkeypatch.setenv("VOICE_AGENT_PYTHON", str(executable))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-child")
    monkeypatch.setenv("SUPABASE_KEY", "must-not-reach-child")
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, 'ROOT_CRM_RESULT={"results": []}\n', "")

    monkeypatch.setattr(subprocess, "run", run)
    assert _run_root_crm_probe("http://127.0.0.1:12345", {"org_id": ORG_A}) == {"results": []}
    assert len(calls) == 1
    assert calls[0][0][0] == str(executable)
    assert Path(str(calls[0][1]["cwd"])).parent == tmp_path
    child_env = calls[0][1]["env"]
    assert isinstance(child_env, dict)
    assert "OPENAI_API_KEY" not in child_env
    assert child_env["SUPABASE_KEY"] == ""


@pytest.mark.integration
@pytest.mark.parametrize("phone", [
    "1,name.neq.null", '1",name.neq.null', r'1\",name.neq.null',
    "+55 (11) 99999-0001", "x.y:z", r"12\34",
])
def test_root_crm_real_postgrest_phone_filter_grammar(phone: str) -> None:
    with crm_postgrest_stack("filter-phone") as (postgres_name, postgrest_url):
        ids = _seed_root_crm_isolation_rows(postgres_name)
        # Two identical exact values in different orgs, plus the existing own
        # customer that the injected name.neq.null branch would otherwise select.
        literal = phone.replace("'", "''")
        own_id, foreign_id, call_id = (str(uuid4()) for _ in range(3))
        _psql(postgres_name, f"""
            insert into customers(id, org_id, phone, name) values
            ('{foreign_id}', '{ORG_B}', '{literal}', 'Foreign literal'),
            ('{own_id}', '{ORG_A}', '{literal}', 'Own literal');
        """)
        result = _run_root_crm_probe(postgrest_url, {"org_id": ORG_A, "operations": [
            {"mode": "direct", "module": "crm_customer", "label": "lookup",
             "name": "get_customer_by_phone", "arguments": {"phone": phone}},
            {"mode": "direct", "module": "crm_calls", "label": "create",
             "name": "create_call_record", "arguments": {
                 "call_id": call_id, "customer_id": "unknown", "customer_phone": phone}},
        ]})
        lookup = _only_probe_result(result, "lookup")["value"]
        assert lookup["found"] is True, lookup
        assert lookup["id"] == own_id
        assert lookup["org_id"] == ORG_A
        created = _only_probe_result(result, "create")["value"]
        assert created["success"] is True, created
        assert _psql_scalar(postgres_name,
                            f"select customer_id from calls where id = '{call_id}';") == own_id
        assert _psql_scalar(postgres_name,
                            f"select org_id from calls where id = '{call_id}';") == ORG_A
        assert _psql_scalar(postgres_name, "select count(*) from customers;") == "4"
        assert ids["customer_a"] != own_id


@pytest.mark.integration
@pytest.mark.parametrize(("query", "stored"), [
    ("Jane, Doe", "Jane, Doe"), ('Jane "JJ" Doe', 'Jane "JJ" Doe'),
    ("Jane (HQ)", "Jane (HQ)"), (r"Jane\\Doe", r"Jane\Doe"),
    ("x%,name.neq.null,email.ilike.%", "x%,name.neq.null,email.ilike.%"),
    ("example.test:team", "example.test:team"), ("jane%doe", "Jane Long Doe"),
    ("jane_doe", "Jane Doe"), ("jane*doe", "Jane Long Doe"),
])
def test_root_crm_real_postgrest_search_filter_grammar(query: str, stored: str) -> None:
    with crm_postgrest_stack("filter-search") as (postgres_name, postgrest_url):
        _seed_root_crm_isolation_rows(postgres_name)
        own_ids = [str(uuid4()) for _ in range(3)]
        foreign_id = str(uuid4())
        literal = stored.replace("'", "''")
        _psql(postgres_name, f"""
            insert into customers(id, org_id, phone, name, company, email) values
            ('{foreign_id}', '{ORG_B}', 'foreign', '{literal}', null, null),
            ('{own_ids[0]}', '{ORG_A}', 'name', '{literal}', null, null),
            ('{own_ids[1]}', '{ORG_A}', 'company', null, '{literal}', null),
            ('{own_ids[2]}', '{ORG_A}', 'email', null, null, '{literal}');
        """)
        result = _run_root_crm_probe(postgrest_url, {"org_id": ORG_A, "operations": [
            {"mode": "direct", "module": "crm_customer", "label": "search",
             "name": "search_customers", "arguments": {"query": query}},
        ]})
        searched = _only_probe_result(result, "search")["value"]
        assert searched["success"] is True, searched
        assert searched["count"] == 3
        assert {row["id"] for row in searched["customers"]} == set(own_ids)


@pytest.mark.integration
def test_root_crm_dispatcher_isolates_real_postgrest_duplicate_phone() -> None:
    with crm_postgrest_stack("root-crm-scope") as (postgres_name, postgrest_url):
        _seed_root_crm_isolation_rows(postgres_name)
        result = _run_root_crm_probe(
            postgrest_url,
            {
                "org_id": ORG_A,
                "operations": [
                    {
                        "mode": "tool",
                        "label": "duplicate_phone",
                        "name": "get_customer_by_phone",
                        "arguments": {"phone": "+15550000421"},
                        "tenant_id": ORG_B,
                    }
                ],
            },
        )
        duplicate_phone = _only_probe_result(result, "duplicate_phone")
        assert duplicate_phone["ok"] is True
        assert duplicate_phone["value"]["success"] is True
        assert duplicate_phone["value"]["result"]["org_id"] == ORG_A


@pytest.mark.integration
def test_root_crm_real_postgrest_reads_are_scoped_for_all_crm_families() -> None:
    with crm_postgrest_stack("root-crm-reads") as (postgres_name, postgrest_url):
        ids = _seed_root_crm_isolation_rows(postgres_name)
        result = _run_root_crm_probe(
            postgrest_url,
            {
                "org_id": ORG_A,
                "operations": [
                    {
                        "mode": "tool",
                        "label": "customer_search",
                        "name": "search_customers",
                        "arguments": {"query": "SharedCo"},
                    },
                    {
                        "mode": "tool",
                        "label": "customer_foreign_by_id",
                        "name": "get_customer_by_id",
                        "arguments": {"customer_id": ids["customer_b"]},
                    },
                    {
                        "mode": "tool",
                        "label": "facts_by_phone",
                        "name": "get_customer_facts",
                        "arguments": {"phone": "+15550000421"},
                    },
                    {
                        "mode": "tool",
                        "label": "facts_foreign_customer",
                        "name": "get_customer_facts",
                        "arguments": {"customer_id": ids["customer_b"]},
                    },
                    {
                        "mode": "tool",
                        "label": "calls_by_outcome",
                        "name": "get_calls_by_outcome",
                        "arguments": {"outcome": "callback", "limit": 10},
                    },
                    {
                        "mode": "direct",
                        "label": "call_own_transcript",
                        "module": "crm_calls",
                        "name": "get_transcript",
                        "arguments": {"call_id": ids["call_a"]},
                    },
                    {
                        "mode": "direct",
                        "label": "call_foreign_transcript",
                        "module": "crm_calls",
                        "name": "get_transcript",
                        "arguments": {"call_id": ids["call_b"]},
                    },
                    {
                        "mode": "tool",
                        "label": "tasks_all_pending",
                        "name": "get_all_pending_tasks",
                        "arguments": {"assigned_to": "agent-a"},
                    },
                    {
                        "mode": "tool",
                        "label": "tasks_foreign_customer",
                        "name": "get_pending_tasks",
                        "arguments": {"customer_id": ids["customer_b"]},
                    },
                    {
                        "mode": "tool",
                        "label": "scripts_list",
                        "name": "get_all_call_scripts",
                        "arguments": {},
                    },
                    {
                        "mode": "tool",
                        "label": "script_objections",
                        "name": "list_objections",
                        "arguments": {"call_type": "inbound_support"},
                    },
                    {
                        "mode": "tool",
                        "label": "knowledge_search",
                        "name": "search_knowledge_base",
                        "arguments": {"query": "shared isolation", "limit": 10},
                    },
                    {
                        "mode": "tool",
                        "label": "knowledge_categories",
                        "name": "list_categories",
                        "arguments": {},
                    },
                    {
                        "mode": "tool",
                        "label": "knowledge_foreign_by_id",
                        "name": "get_knowledge_by_id",
                        "arguments": {"kb_id": ids["knowledge_b"]},
                    },
                ],
            },
        )

        values = {item["name"]: item["value"] for item in result["results"]}
        assert values["customer_search"]["result"]["count"] == 1
        assert values["customer_search"]["result"]["customers"][0]["customer_id"] == ids["customer_a"]
        assert values["customer_foreign_by_id"]["result"].get("found") is False
        assert values["facts_by_phone"]["result"]["total_facts"] == 1
        assert values["facts_by_phone"]["result"]["facts"][0]["fact_id"] == ids["fact_a"]
        assert values["facts_foreign_customer"]["success"] is False
        assert "Foreign preference" not in json.dumps(values["facts_foreign_customer"])
        assert values["calls_by_outcome"]["result"]["count"] == 1
        assert values["calls_by_outcome"]["result"]["calls"][0]["call_id"] == ids["call_a"]
        assert values["call_own_transcript"] == {
            "success": True,
            "call_id": ids["call_a"],
            "transcript": "own transcript",
        }
        assert values["call_foreign_transcript"] == {
            "error": f"Call not found: {ids['call_b']}",
        }
        assert values["tasks_all_pending"]["result"]["task_count"] == 1
        assert values["tasks_all_pending"]["result"]["tasks"][0]["task_id"] == ids["task_a"]
        assert values["tasks_foreign_customer"]["success"] is False
        assert "Foreign pending" not in json.dumps(values["tasks_foreign_customer"])
        assert values["scripts_list"]["result"]["script_count"] == 1
        assert values["script_objections"]["result"]["script_id"] == ids["script_a"]
        assert values["knowledge_search"]["result"]["result_count"] == 1
        assert values["knowledge_search"]["result"]["results"][0]["kb_id"] == ids["knowledge_a"]
        assert values["knowledge_categories"]["result"]["categories"] == [
            {"category": "faq", "entry_count": 1}
        ]
        assert values["knowledge_foreign_by_id"]["result"].get("found") is False


@pytest.mark.integration
def test_root_crm_real_postgrest_mutations_use_trusted_scope_and_preserve_foreign_rows() -> None:
    with crm_postgrest_stack("root-crm-writes") as (postgres_name, postgrest_url):
        ids = _seed_root_crm_isolation_rows(postgres_name)
        _psql(
            postgres_name,
            f"""
            insert into customer_facts(id, org_id, customer_id, fact_type, content,
                                       learned_from_call) values
            ('{ids['fact_delete_a']}', '{ORG_A}', '{ids['customer_a']}', 'preference',
             'Delete scoped fact', '{ids['call_a']}');

            insert into action_items(id, org_id, customer_id, created_in_call, task_type,
                                     description, status, priority, assigned_to, due_date) values
            ('{ids['task_complete_a']}', '{ORG_A}', '{ids['customer_a']}', '{ids['call_a']}',
             'follow_up', 'Complete scoped task', 'pending', 'medium', 'agent-matrix',
             '2026-09-08T12:00:00Z'),
            ('{ids['task_update_a']}', '{ORG_A}', '{ids['customer_a']}', '{ids['call_a']}',
             'follow_up', 'Update scoped task', 'pending', 'medium', 'agent-matrix',
             '2026-09-08T12:00:00Z'),
            ('{ids['task_delete_a']}', '{ORG_A}', '{ids['customer_a']}', '{ids['call_a']}',
             'follow_up', 'Delete scoped task', 'pending', 'medium', 'agent-matrix',
             '2026-09-08T12:00:00Z');

            insert into knowledge_base(id, org_id, category, title, content, keywords,
                                       access_count) values
            ('{ids['knowledge_delete_a']}', '{ORG_A}', 'faq', 'Delete scoped knowledge',
             'delete scoped knowledge answer', 'delete scoped', 0);
            """,
        )
        result = _run_root_crm_probe(
            postgrest_url,
            {
                "org_id": ORG_A,
                "operations": [
                    {
                        "mode": "direct",
                        "label": "create_customer",
                        "module": "crm_customer",
                        "name": "create_customer",
                        "arguments": {"phone": "+15550000499", "name": "New A"},
                    },
                    {
                        "mode": "direct",
                        "label": "update_customer_status_own",
                        "module": "crm_customer",
                        "name": "update_customer_status",
                        "arguments": {"customer_id": ids["customer_a"], "status": "customer"},
                    },
                    {
                        "mode": "direct",
                        "label": "update_foreign_customer_status",
                        "module": "crm_customer",
                        "name": "update_customer_status",
                        "arguments": {"customer_id": ids["customer_b"], "status": "lost"},
                    },
                    {
                        "mode": "direct",
                        "label": "update_customer_info_own",
                        "module": "crm_customer",
                        "name": "update_customer_info",
                        "arguments": {
                            "customer_id": ids["customer_a"],
                            "email": "scoped-updated@example.test",
                            "company": "ScopedCo Updated",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "update_foreign_customer_info",
                        "module": "crm_customer",
                        "name": "update_customer_info",
                        "arguments": {"customer_id": ids["customer_b"], "email": "leak@example.test"},
                    },
                    {
                        "mode": "direct",
                        "label": "save_call_summary_own",
                        "module": "crm_calls",
                        "name": "save_call_summary",
                        "arguments": {"customer_id": ids["customer_a"], "summary": "Scoped summary"},
                    },
                    {
                        "mode": "direct",
                        "label": "save_call_summary_foreign_customer",
                        "module": "crm_calls",
                        "name": "save_call_summary",
                        "arguments": {"customer_id": ids["customer_b"], "summary": "Foreign summary"},
                    },
                    {
                        "mode": "direct",
                        "label": "update_transcript_own",
                        "module": "crm_calls",
                        "name": "update_call_transcript",
                        "arguments": {
                            "call_id": ids["call_a"],
                            "transcript": "scoped transcript updated",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "update_foreign_transcript",
                        "module": "crm_calls",
                        "name": "update_call_transcript",
                        "arguments": {"call_id": ids["call_b"], "transcript": "leaked"},
                    },
                    {
                        "mode": "direct",
                        "label": "create_call_record_trusted_org",
                        "module": "crm_calls",
                        "name": "create_call_record",
                        "arguments": {
                            "call_id": ids["new_call"],
                            "customer_id": "unknown",
                            "customer_phone": "+15550000498",
                            "summary": "New trusted call",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "create_call_record_foreign_customer",
                        "module": "crm_calls",
                        "name": "create_call_record",
                        "arguments": {
                            "call_id": ids["foreign_customer_call"],
                            "customer_id": ids["customer_b"],
                            "summary": "Foreign customer call",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "add_fact_own",
                        "module": "crm_facts",
                        "name": "add_customer_fact",
                        "arguments": {
                            "customer_id": ids["customer_a"],
                            "fact_type": "preference",
                            "content": "Scoped new fact",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "add_fact_foreign_call",
                        "module": "crm_facts",
                        "name": "add_customer_fact",
                        "arguments": {
                            "customer_id": ids["customer_a"],
                            "fact_type": "preference",
                            "content": "Foreign call fact",
                            "learned_from_call": ids["call_b"],
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "add_fact_foreign_customer",
                        "module": "crm_facts",
                        "name": "add_customer_fact",
                        "arguments": {
                            "customer_id": ids["customer_b"],
                            "fact_type": "preference",
                            "content": "Foreign customer fact",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "delete_fact_own",
                        "module": "crm_facts",
                        "name": "delete_customer_fact",
                        "arguments": {"fact_id": ids["fact_delete_a"]},
                    },
                    {
                        "mode": "direct",
                        "label": "delete_foreign_fact",
                        "module": "crm_facts",
                        "name": "delete_customer_fact",
                        "arguments": {"fact_id": ids["fact_b"]},
                    },
                    {
                        "mode": "direct",
                        "label": "create_task_own",
                        "module": "crm_tasks",
                        "name": "create_task",
                        "arguments": {
                            "customer_id": ids["customer_a"],
                            "description": "Create scoped task",
                            "created_in_call": ids["call_a"],
                            "priority": "high",
                            "assigned_to": "agent-matrix",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "create_task_foreign_customer",
                        "module": "crm_tasks",
                        "name": "create_task",
                        "arguments": {
                            "customer_id": ids["customer_b"],
                            "description": "Foreign customer task",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "create_task_foreign_call",
                        "module": "crm_tasks",
                        "name": "create_task",
                        "arguments": {
                            "customer_id": ids["customer_a"],
                            "description": "Foreign call task",
                            "created_in_call": ids["call_b"],
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "complete_task_own",
                        "module": "crm_tasks",
                        "name": "complete_task",
                        "arguments": {"task_id": ids["task_complete_a"]},
                    },
                    {
                        "mode": "direct",
                        "label": "complete_foreign_task",
                        "module": "crm_tasks",
                        "name": "complete_task",
                        "arguments": {"task_id": ids["task_b"]},
                    },
                    {
                        "mode": "direct",
                        "label": "update_task_own",
                        "module": "crm_tasks",
                        "name": "update_task",
                        "arguments": {
                            "task_id": ids["task_update_a"],
                            "description": "Updated scoped task",
                            "status": "in_progress",
                            "priority": "low",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "update_foreign_task",
                        "module": "crm_tasks",
                        "name": "update_task",
                        "arguments": {"task_id": ids["task_b"], "description": "leaked"},
                    },
                    {
                        "mode": "direct",
                        "label": "delete_task_own",
                        "module": "crm_tasks",
                        "name": "delete_task",
                        "arguments": {"task_id": ids["task_delete_a"]},
                    },
                    {
                        "mode": "direct",
                        "label": "delete_foreign_task",
                        "module": "crm_tasks",
                        "name": "delete_task",
                        "arguments": {"task_id": ids["task_b"]},
                    },
                    {
                        "mode": "direct",
                        "label": "add_knowledge",
                        "module": "crm_knowledge",
                        "name": "add_knowledge_item",
                        "arguments": {
                            "category": "faq",
                            "title": "New scoped knowledge",
                            "content": "Scoped only",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "update_knowledge_own",
                        "module": "crm_knowledge",
                        "name": "update_knowledge_item",
                        "arguments": {
                            "kb_id": ids["knowledge_a"],
                            "title": "Updated scoped knowledge",
                            "content": "Updated scoped only",
                        },
                    },
                    {
                        "mode": "direct",
                        "label": "update_foreign_knowledge",
                        "module": "crm_knowledge",
                        "name": "update_knowledge_item",
                        "arguments": {"kb_id": ids["knowledge_b"], "title": "leaked"},
                    },
                    {
                        "mode": "direct",
                        "label": "delete_knowledge_own",
                        "module": "crm_knowledge",
                        "name": "delete_knowledge_item",
                        "arguments": {"kb_id": ids["knowledge_delete_a"]},
                    },
                    {
                        "mode": "direct",
                        "label": "delete_foreign_knowledge",
                        "module": "crm_knowledge",
                        "name": "delete_knowledge_item",
                        "arguments": {"kb_id": ids["knowledge_b"]},
                    },
                ],
            },
        )
        assert all(item["ok"] for item in result["results"]), result["results"]

        assert _psql_scalar(
            postgres_name,
            "select org_id from customers where phone = '+15550000499';",
        ) == ORG_A
        assert _psql_scalar(
            postgres_name,
            f"select status from customers where id = '{ids['customer_a']}';",
        ) == "customer"
        assert _psql_scalar(
            postgres_name,
            f"select status from customers where id = '{ids['customer_b']}';",
        ) == "qualified"
        assert _psql_scalar(
            postgres_name,
            f"select email || ':' || company from customers where id = '{ids['customer_a']}';",
        ) == "scoped-updated@example.test:ScopedCo Updated"
        assert _psql_scalar(
            postgres_name,
            f"select email from customers where id = '{ids['customer_b']}';",
        ) == "foreign@example.test"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from calls where org_id = "
            f"'{ORG_A}' and summary = 'Scoped summary';",
        ) == "1"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from calls where org_id = "
            f"'{ORG_B}' and summary = 'Foreign summary';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select transcript from calls where id = '{ids['call_a']}';",
        ) == "scoped transcript updated"
        assert _psql_scalar(
            postgres_name,
            f"select transcript from calls where id = '{ids['call_b']}';",
        ) == "foreign transcript"
        assert _psql_scalar(
            postgres_name,
            f"select org_id from calls where id = '{ids['new_call']}';",
        ) == ORG_A
        assert _psql_scalar(
            postgres_name,
            f"select count(*) from calls where id = '{ids['foreign_customer_call']}';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select count(*) from customer_facts where content = 'Scoped new fact' and org_id = '{ORG_A}';",
        ) == "1"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from customer_facts where content = 'Foreign call fact';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from customer_facts where content = 'Foreign customer fact';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select count(*) from customer_facts where id = '{ids['fact_delete_a']}';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select count(*) from customer_facts where id = '{ids['fact_b']}';",
        ) == "1"
        assert _psql_scalar(
            postgres_name,
            "select org_id || ':' || priority from action_items where "
            "description = 'Create scoped task';",
        ) == f"{ORG_A}:high"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from action_items where description in "
            "('Foreign customer task', 'Foreign call task');",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select status from action_items where id = '{ids['task_complete_a']}';",
        ) == "completed"
        assert _psql_scalar(
            postgres_name,
            f"select description || ':' || status || ':' || priority "
            f"from action_items where id = '{ids['task_update_a']}';",
        ) == "Updated scoped task:in_progress:low"
        assert _psql_scalar(
            postgres_name,
            f"select count(*) from action_items where id = '{ids['task_delete_a']}';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select description || ':' || status from action_items where id = '{ids['task_b']}';",
        ) == "Foreign pending:pending"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from knowledge_base where org_id = "
            f"'{ORG_A}' and title = 'New scoped knowledge';",
        ) == "1"
        assert _psql_scalar(
            postgres_name,
            f"select title || ':' || content from knowledge_base where id = '{ids['knowledge_a']}';",
        ) == "Updated scoped knowledge:Updated scoped only"
        assert _psql_scalar(
            postgres_name,
            f"select count(*) from knowledge_base where id = '{ids['knowledge_delete_a']}';",
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            f"select title from knowledge_base where id = '{ids['knowledge_b']}';",
        ) == "Foreign shared isolation"


@pytest.mark.integration
def test_root_crm_real_postgrest_prefetch_and_post_call_use_scoped_carrier() -> None:
    with crm_postgrest_stack("root-crm-composed") as (postgres_name, postgrest_url):
        ids = _seed_root_crm_isolation_rows(postgres_name)
        expected_transcript = (
            "Cliente: Preciso de ajuda com a proposta.\n"
            "Agente: Claro, vou registrar o retorno."
        )
        result = _run_root_crm_probe(
            postgrest_url,
            {
                "org_id": ORG_A,
                "operations": [
                    {"mode": "prefetch", "label": "prefetch", "phone": "+15550000421"},
                    {
                        "mode": "post_call",
                        "label": "post_call_first",
                        "call_sid": "00000000-0000-4000-8000-00000000ca11",
                        "caller_phone": "+15550000421",
                        "session_key": "post-call-success",
                        "messages": [
                            {"role": "user", "content": "Preciso de ajuda com a proposta."},
                            {"role": "assistant", "content": "Claro, vou registrar o retorno."},
                        ],
                    },
                    {
                        "mode": "post_call",
                        "label": "post_call_replay",
                        "call_sid": "00000000-0000-4000-8000-00000000ca11",
                        "caller_phone": "+15550000421",
                        "session_key": "post-call-success",
                        "messages": [
                            {"role": "user", "content": "Preciso de ajuda com a proposta."},
                            {"role": "assistant", "content": "Claro, vou registrar o retorno."},
                        ],
                    },
                ],
                "summary_text": expected_transcript,
            },
        )
        assert all(item["ok"] for item in result["results"]), result["results"]
        assert result["summary_generation_count"] == 1
        values = {item["name"]: item["value"] for item in result["results"]}
        assert values["prefetch"]["customer_id"] == ids["customer_a"]
        assert values["prefetch"]["name"] == "Scoped A"
        assert [fact["fact_id"] for fact in values["prefetch"]["facts"]] == [ids["fact_a"]]
        assert values["prefetch"]["last_call_summary"] == "own callback"
        assert [task["task_id"] for task in values["prefetch"]["pending_tasks"]] == [ids["task_a"]]
        post_call_outcome = values["post_call_first"]
        replay_outcome = values["post_call_replay"]
        assert isinstance(post_call_outcome, dict)
        assert isinstance(replay_outcome, dict)
        assert post_call_outcome["status"] == "succeeded"
        assert replay_outcome["status"] == "succeeded"
        assert isinstance(post_call_outcome["call_id"], str)
        assert replay_outcome["call_id"] == post_call_outcome["call_id"]
        summary_phase = _post_call_phase(post_call_outcome, "summary")
        transcript_phase = _post_call_phase(post_call_outcome, "transcript")
        replay_summary_phase = _post_call_phase(replay_outcome, "summary")
        replay_transcript_phase = _post_call_phase(replay_outcome, "transcript")
        assert summary_phase["status"] == "succeeded"
        assert transcript_phase["status"] == "succeeded"
        assert replay_summary_phase["status"] == "succeeded"
        assert replay_transcript_phase["status"] == "succeeded"
        assert isinstance(summary_phase["attempt_id"], str)
        assert isinstance(transcript_phase["attempt_id"], str)
        assert replay_summary_phase["attempt_id"] == summary_phase["attempt_id"]
        assert replay_transcript_phase["attempt_id"] == transcript_phase["attempt_id"]
        assert _psql_scalar(
            postgres_name,
            f"select org_id from calls where id = '{post_call_outcome['call_id']}';",
        ) == ORG_A
        assert _psql_scalar(
            postgres_name,
            "select (summary = $$"
            f"{expected_transcript}"
            "$$ and transcript = $$"
            f"{expected_transcript}"
            f"$$)::text from calls where id = '{post_call_outcome['call_id']}';",
        ) == "true"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from calls where "
            f"org_id = '{ORG_A}' and customer_id = '{ids['customer_a']}' "
            "and summary = $$"
            f"{expected_transcript}"
            "$$ and transcript = $$"
            f"{expected_transcript}"
            "$$;",
        ) == "1"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "establishment_id"),
    [("missing_scope", None), ("managed", ""), ("managed", "est_managed_root")],
)
def test_root_crm_real_postgrest_scope_denial_happens_before_http(
    mode: str,
    establishment_id: str | None,
) -> None:
    with crm_postgrest_stack("root-crm-deny") as (postgres_name, postgrest_url):
        _psql(postgres_name, f"""
            insert into customers(org_id, phone, name) values
            ('{ORG_B}', '+15550000421', 'Foreign B'),
            ('{ORG_A}', '+15550000421', 'Scoped A');
        """)
        result = _run_root_crm_probe(
            postgrest_url,
            {
                "org_id": ORG_A,
                "operations": [
                    {
                        "mode": mode,
                        "label": "denied_lookup",
                        "name": "get_customer_by_phone",
                        "establishment_id": establishment_id,
                        "arguments": {"phone": "+15550000421"},
                    }
                ],
            },
        )
        denied = _only_probe_result(result, "denied_lookup")
        assert denied["http_count"] == 0
        assert denied["ok"] is True
        assert denied["value"]["success"] is False
        assert "crm_scope_" in json.dumps(denied["value"])


class RestV1ProxyTransport(httpx.AsyncBaseTransport):
    """Rewrite Supabase's /rest/v1 prefix to a local PostgREST root."""

    def __init__(self, target_base_url: str) -> None:
        self._target_base_url = httpx.URL(target_base_url.rstrip("/"))
        self._transport = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        prefix = "/rest/v1"
        if request.url.path == prefix:
            rewritten_path = "/"
        elif request.url.path.startswith(f"{prefix}/"):
            rewritten_path = request.url.path[len(prefix) :]
        else:
            rewritten_path = request.url.path
        request.url = request.url.copy_with(
            scheme=self._target_base_url.scheme,
            host=self._target_base_url.host,
            port=self._target_base_url.port,
            path=rewritten_path,
        )
        return await self._transport.handle_async_request(request)

    async def aclose(self) -> None:
        await self._transport.aclose()


@contextmanager
def crm_postgrest_stack(name_prefix: str) -> Iterator[tuple[str, str]]:
    """Start disposable PostgreSQL/PostgREST and return postgres name plus base URL."""
    _require_postgres_migration_integration()
    unique = f"{_docker_name_slug(name_prefix)}-{uuid4().hex[:8]}"
    network_name = f"voice-agent-v5-{unique}-net"
    postgrest_name = f"voice-agent-v5-{unique}-pgrst"
    postgres_name = ""
    owned_volumes: list[str] = []
    created_network = False
    try:
        _docker("network", "create", network_name)
        created_network = True
        postgres_name, _postgres_port = _start_postgres(unique)
        container = json.loads(_docker("inspect", postgres_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        _docker("network", "connect", network_name, postgres_name)
        _apply_test_schema(postgres_name)
        _docker(
            "run",
            "-d",
            "--name",
            postgrest_name,
            "--network",
            network_name,
            "-e",
            f"PGRST_DB_URI=postgres://postgres:postgres@{postgres_name}:5432/control_plane",
            "-e",
            "PGRST_DB_SCHEMAS=public",
            "-e",
            "PGRST_DB_ANON_ROLE=anon",
            "-e",
            f"PGRST_JWT_SECRET={JWT_SECRET}",
            "-e",
            "PGRST_DB_CONFIG=false",
            "-e",
            "PGRST_LOG_LEVEL=warn",
            "-p",
            "127.0.0.1::3000",
            "--pull",
            "never",
            "postgrest/postgrest:v13.0.7",
        )
        postgrest_port = _docker("port", postgrest_name, "3000/tcp").stdout.rsplit(
            ":", maxsplit=1
        )[-1]
        postgrest_url = f"http://127.0.0.1:{postgrest_port.strip()}"
        _wait_for_postgrest(postgrest_url)
        yield postgres_name, postgrest_url
    finally:
        _docker("rm", "-f", "--volumes", postgrest_name, check=False)
        if postgres_name:
            _docker("rm", "-f", "--volumes", postgres_name, check=False)
        if created_network:
            _docker("network", "rm", network_name, check=False)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed",
                volume,
                removed.stderr,
            )
        assert _docker("ps", "-a", "-q", "-f", f"name={unique}", check=False).stdout.strip() == ""
        assert _docker("network", "inspect", network_name, check=False).returncode != 0


def _apply_test_schema(postgres_name: str) -> None:
    auth_stub = "\n".join(
        (
            "create schema if not exists auth;",
            "create table if not exists auth.users (id uuid primary key);",
            (
                "create or replace function auth.uid() returns uuid "
                "language sql stable as 'select null::uuid';"
            ),
        )
    )
    _psql(
        postgres_name,
        f"""
        {auth_stub}
        {SCHEMA_SQL.read_text(encoding="utf-8")}
        create role anon nologin;
        create role service_role nologin bypassrls;
        grant usage on schema public to anon;
        grant usage on schema public to service_role;
        grant select, insert, update, delete on all tables in schema public to service_role;
        grant usage, select on all sequences in schema public to service_role;
        insert into organizations(id, name, slug)
        values ('{ORG_A}', 'Org A', 'org-a'), ('{ORG_B}', 'Org B', 'org-b');
        """,
    )


def _wait_for_postgrest(postgrest_url: str) -> None:
    deadline = time.monotonic() + 30
    last_error = ""
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{postgrest_url}/", timeout=2)
            if response.status_code in {200, 404}:
                return
            last_error = f"status={response.status_code} body={response.text[:200]}"
        except httpx.HTTPError as exc:
            last_error = repr(exc)
        time.sleep(0.2)
    raise AssertionError(f"PostgREST did not become ready: {last_error}")


def _psql_scalar(postgres_name: str, sql: str) -> str:
    return str(_psql(postgres_name, sql).strip())


def _docker_name_slug(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value.lower())[:12]


@asynccontextmanager
async def supabase_adapter_for_postgrest(
    postgrest_url: str,
) -> AsyncIterator[SupabaseCrmAdapter]:
    """Create the production adapter pointed at local PostgREST through /rest/v1 proxying."""
    transport = RestV1ProxyTransport(postgrest_url)
    try:
        yield SupabaseCrmAdapter(
            supabase_url="http://supabase.local.test",
            service_role_key=_jwt_for_role("service_role"),
            timeout_seconds=5.0,
            transport=transport,
            allow_unsafe_test_url=True,
        )
    finally:
        await transport.aclose()


@pytest.mark.integration
def test_crm_postgrest_stack_cleans_up_after_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StartupSentinelError(RuntimeError):
        pass

    def fail_after_containers_started(_postgrest_url: str) -> None:
        raise StartupSentinelError("synthetic postgrest readiness failure")

    monkeypatch.setattr(
        "tests.test_crm_postgrest_integration._wait_for_postgrest",
        fail_after_containers_started,
    )

    with pytest.raises(StartupSentinelError):
        with crm_postgrest_stack("crm-postgrest-startup-fails"):
            raise AssertionError("stack should fail before yielding")


@pytest.mark.integration
async def test_supabase_crm_adapter_uses_real_postgrest_with_fresh_schema() -> None:
    with crm_postgrest_stack("crm-postgrest") as (postgres_name, postgrest_url):
        async with supabase_adapter_for_postgrest(postgrest_url) as adapter:
            org_a_customer = await adapter.create_customer(
                org_id=ORG_A,
                payload={
                    "phone": "+15550000001",
                    "name": "Ada",
                    "lead_source": "postgrest-integration",
                },
            )
            org_a_replay = await adapter.create_customer(
                org_id=ORG_A,
                payload={
                    "phone": "+15550000001",
                    "name": "Ignored Replay",
                    "lead_source": "postgrest-integration-replay",
                },
            )
            org_b_customer = await adapter.create_customer(
                org_id=ORG_B,
                payload={
                    "phone": "+15550000001",
                    "name": "Grace",
                    "lead_source": "postgrest-integration",
                },
            )

            assert org_a_replay["id"] == org_a_customer["id"]
            assert org_a_customer["org_id"] == ORG_A
            assert org_a_customer["lead_source"] == "postgrest-integration"
            assert org_b_customer["org_id"] == ORG_B
            assert org_b_customer["id"] != org_a_customer["id"]

            found_by_phone = await adapter.get_customer_by_phone(
                org_id=ORG_A,
                phone="+15550000001",
            )
            assert found_by_phone is not None
            assert found_by_phone["id"] == org_a_customer["id"]
            assert found_by_phone["org_id"] == ORG_A

            updated_customer = await adapter.update_customer(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
                payload={"email": "ada@example.test", "status": "qualified"},
            )
            assert updated_customer["email"] == "ada@example.test"
            assert updated_customer["status"] == "qualified"

            blocked_cross_org_update = await _expect_adapter_failure(
                adapter.update_customer(
                    org_id=ORG_B,
                    customer_id=str(org_a_customer["id"]),
                    payload={"email": "cross-org@example.test"},
                )
            )
            assert blocked_cross_org_update == "crm_write_uncertain"
            assert _psql_scalar(
                postgres_name,
                (
                    "select email from customers "
                    f"where id = '{org_a_customer['id']}' and org_id = '{ORG_A}';"
                ),
            ) == "ada@example.test"

            fact = await adapter.add_customer_fact(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
                payload={
                    "key": "preference",
                    "value": "Prefers mornings",
                    "idempotency_key": "same-destination-key",
                },
            )
            fact_replay = await adapter.add_customer_fact(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
                payload={
                    "key": "preference",
                    "value": "Ignored duplicate",
                    "idempotency_key": "same-destination-key",
                },
            )
            org_b_fact = await adapter.add_customer_fact(
                org_id=ORG_B,
                customer_id=str(org_b_customer["id"]),
                payload={
                    "key": "preference",
                    "value": "Different org",
                    "idempotency_key": "same-destination-key",
                },
            )
            assert fact_replay["id"] == fact["id"]
            assert fact_replay["content"] == "Prefers mornings"
            assert org_b_fact["id"] != fact["id"]

            task = await adapter.create_task(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
                payload={
                    "title": "Call back",
                    "due_at": "2026-09-08T12:00:00Z",
                    "idempotency_key": "same-task-key",
                },
            )
            task_replay = await adapter.create_task(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
                payload={
                    "title": "Ignored duplicate",
                    "idempotency_key": "same-task-key",
                },
            )
            org_b_task = await adapter.create_task(
                org_id=ORG_B,
                customer_id=str(org_b_customer["id"]),
                payload={
                    "title": "Other org task",
                    "idempotency_key": "same-task-key",
                },
            )
            assert task_replay["id"] == task["id"]
            assert task_replay["description"] == "Call back"
            assert org_b_task["id"] != task["id"]

            completed_task = await adapter.complete_task(org_id=ORG_A, task_id=str(task["id"]))
            assert completed_task["status"] == "completed"

            org_a_facts = await adapter.list_customer_facts(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
            )
            org_b_facts_for_org_a_customer = await adapter.list_customer_facts(
                org_id=ORG_B,
                customer_id=str(org_a_customer["id"]),
            )
            org_a_tasks = await adapter.list_pending_tasks(
                org_id=ORG_A,
                customer_id=str(org_a_customer["id"]),
            )
            assert [row["id"] for row in org_a_facts] == [fact["id"]]
            assert org_b_facts_for_org_a_customer == []
            assert org_a_tasks == []

        assert _psql_scalar(
            postgres_name,
            "select count(*) from customers where phone = '+15550000001';",
        ) == "2"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from customer_facts where idempotency_key = 'same-destination-key';",
        ) == "2"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from action_items where idempotency_key = 'same-task-key';",
        ) == "2"


@pytest.mark.integration
@pytest.mark.parametrize("direction", ["inbound", "outbound"])
async def test_whatsapp_fallback_creates_callback_task_through_real_postgrest(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
) -> None:
    monkeypatch.setattr(fallback_module, "event_broker", EventBroker())
    expected_phone = "+15550001001" if direction == "inbound" else "+15550001002"
    business_phone = "+15550001002" if direction == "inbound" else "+15550001001"
    handoff = await _seed_call_and_handoff(
        db_session,
        establishment_id=f"est_real_postgrest_{direction}",
        call_id=f"call_real_postgrest_{direction}",
        handoff_id=f"hof_real_postgrest_{direction}",
        channel="whatsapp",
        direction=direction,
    )
    db_session.add(
        EstablishmentCrmBinding(
            id=f"crm_binding_real_postgrest_{direction}",
            establishment_id=handoff.establishment_id,
            provider="supabase",
            external_account_id=ORG_A,
            selection_source="manual",
            is_active=True,
        )
    )
    await db_session.flush()

    with crm_postgrest_stack(f"crm-fallback-{direction}") as (postgres_name, postgrest_url):
        async with supabase_adapter_for_postgrest(postgrest_url) as adapter:
            org_b_same_phone = await adapter.create_customer(
                org_id=ORG_B,
                payload={
                    "phone": expected_phone,
                    "name": "Wrong Tenant",
                    "lead_source": "historical",
                },
            )
            assert org_b_same_phone["org_id"] == ORG_B

            engine = FakeEngine()
            first = await handoff_fallback_service.process_due_fallbacks(
                db_session,
                worker_id=f"worker_real_postgrest_{direction}_a",
                engine_client=_engine(engine),
                crm_adapter=adapter,
            )
            await db_session.commit()

            stored_handoff = await db_session.scalar(
                select(HandoffRequest).where(HandoffRequest.id == handoff.id)
            )
            assert stored_handoff is not None
            await db_session.refresh(stored_handoff)
            assert first == 1
            assert engine.commands == []
            assert stored_handoff.status == "queued"
            assert stored_handoff.fallback_status == "succeeded"
            assert stored_handoff.fallback_attempts == 1
            assert stored_handoff.fallback_result is not None
            assert stored_handoff.fallback_result["kind"] == "crm_callback_task"
            assert stored_handoff.fallback_result["external_account_id"] == ORG_A

            second = await handoff_fallback_service.process_due_fallbacks(
                db_session,
                worker_id=f"worker_real_postgrest_{direction}_b",
                engine_client=_engine(engine),
                crm_adapter=adapter,
            )
            await db_session.commit()

            assert second == 0
            assert engine.commands == []

        org_a_customer_id = _psql_scalar(
            postgres_name,
            (
                "select id from customers "
                f"where org_id = '{ORG_A}' and phone = '{expected_phone}';"
            ),
        )
        assert org_a_customer_id
        assert _psql_scalar(
            postgres_name,
            (
                "select lead_source from customers "
                f"where id = '{org_a_customer_id}' and org_id = '{ORG_A}';"
            ),
        ) == "handoff_fallback"
        assert _psql_scalar(
            postgres_name,
            (
                "select count(*) from customers "
                f"where org_id = '{ORG_A}' and phone = '{business_phone}';"
            ),
        ) == "0"
        assert _psql_scalar(
            postgres_name,
            (
                "select count(*) from customers "
                f"where org_id = '{ORG_B}' and phone = '{expected_phone}' "
                "and lead_source = 'historical';"
            ),
        ) == "1"
        assert _psql_scalar(
            postgres_name,
            (
                "select customer_id from action_items "
                f"where org_id = '{ORG_A}' "
                f"and idempotency_key = 'handoff-fallback:{handoff.id}:attempt:1';"
            ),
        ) == org_a_customer_id
        assert _psql_scalar(
            postgres_name,
            (
                "select count(*) from action_items "
                f"where org_id = '{ORG_A}' "
                f"and idempotency_key = 'handoff-fallback:{handoff.id}:attempt:1';"
            ),
        ) == "1"
        assert _psql_scalar(
            postgres_name,
            (
                "select count(*) from action_items "
                f"where org_id = '{ORG_A}' and customer_id = '{org_a_customer_id}';"
            ),
        ) == "1"


@pytest.mark.integration
async def test_real_postgrest_rejects_legacy_customer_source_field_without_insert() -> None:
    with crm_postgrest_stack("crm-legacy-source") as (postgres_name, postgrest_url):
        async with supabase_adapter_for_postgrest(postgrest_url) as adapter:
            error_code = await _expect_adapter_failure(
                adapter.create_customer(
                    org_id=ORG_A,
                    payload={
                        "phone": "+15550009998",
                        "name": "Legacy Source",
                        "source": "handoff_fallback",
                    },
                )
            )

        assert error_code == "crm_request_failed"
        assert _psql_scalar(
            postgres_name,
            "select count(*) from customers where phone = '+15550009998';",
        ) == "0"


def _jwt_for_role(role: str) -> str:
    header: Mapping[str, object] = {"alg": "HS256", "typ": "JWT"}
    payload: Mapping[str, object] = {"role": role, "exp": int(time.time()) + 300}
    signing_input = (
        f"{_base64url_json(header)}.{_base64url_json(payload)}"
    ).encode()
    signature = hmac.new(JWT_SECRET.encode(), signing_input, hashlib.sha256).digest()
    return f"{signing_input.decode()}.{_base64url(signature)}"


def _base64url_json(value: Mapping[str, object]) -> str:
    encoded = json.dumps(value, separators=(",", ":")).encode()
    return _base64url(encoded)


def _base64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


async def _expect_adapter_failure(awaitable: Awaitable[object]) -> str:
    from control_plane.services.crm_adapter import CrmAdapterError

    try:
        await awaitable
    except CrmAdapterError as exc:
        return str(exc.code)
    raise AssertionError("expected CRM adapter failure")
