"""Internal runtime tool gateway tests."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.api.routers import internal_tools
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, CallToolLog, HandoffRequest
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.models.simulation import AgentSimulation, AgentSimulationTurn
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.simulation import (
    SimulationCreateRequest,
    SimulationToolInvocation,
    SimulationTurnRequest,
)
from control_plane.schemas.tools import ToolExecutionRequest
from control_plane.services.call_engine import AgentSimulationResult, SimulationTurnResult
from control_plane.services.crm_adapter import CrmAdapterError, SupabaseCrmAdapter
from control_plane.services.simulation_service import create_simulation, create_text_turn
from control_plane.services.tool_gateway import (
    ToolGateway,
    ToolGatewayError,
    _default_customer_phone,
)


class FakeCrmAdapter:
    def __init__(self) -> None:
        self.customers: dict[tuple[str, str], dict[str, object]] = {}
        self.tasks: dict[tuple[str, str], list[dict[str, object]]] = {}
        self.calls: dict[tuple[str, str], list[dict[str, object]]] = {}
        self.org_calls: list[str] = []
        self.phone_calls: list[str] = []
        self.created_tasks = 0

    def add_customer(self, org_id: str, customer: dict[str, object]) -> None:
        phone = str(customer["phone"])
        self.customers[(org_id, phone)] = dict(customer)
        self.customers[(org_id, str(customer["id"]))] = dict(customer)

    async def get_customer_by_phone(self, *, org_id: str, phone: str) -> dict[str, object] | None:
        self.org_calls.append(org_id)
        self.phone_calls.append(phone)
        return self.customers.get((org_id, phone))

    async def get_customer_by_id(
        self, *, org_id: str, customer_id: str
    ) -> dict[str, object] | None:
        self.org_calls.append(org_id)
        return self.customers.get((org_id, customer_id))

    async def create_customer(
        self, *, org_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        self.org_calls.append(org_id)
        customer = {"id": f"cust-{org_id}-{len(self.customers)}", **dict(payload)}
        self.add_customer(org_id, customer)
        return customer

    async def update_customer(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        self.org_calls.append(org_id)
        customer = dict(self.customers[(org_id, customer_id)])
        customer.update(dict(payload))
        self.add_customer(org_id, customer)
        return customer

    async def list_customer_facts(
        self, *, org_id: str, customer_id: str
    ) -> list[dict[str, object]]:
        self.org_calls.append(org_id)
        return []

    async def add_customer_fact(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        self.org_calls.append(org_id)
        return {"id": "fact-1", "customer_id": customer_id, **dict(payload)}

    async def list_pending_tasks(self, *, org_id: str, customer_id: str) -> list[dict[str, object]]:
        self.org_calls.append(org_id)
        return list(self.tasks.get((org_id, customer_id), []))

    async def create_task(
        self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
    ) -> dict[str, object]:
        self.org_calls.append(org_id)
        self.created_tasks += 1
        task = {
            "id": f"task-{len(self.tasks.get((org_id, customer_id), [])) + 1}",
            "customer_id": customer_id,
            "status": "pending",
            **dict(payload),
        }
        self.tasks.setdefault((org_id, customer_id), []).append(task)
        return task

    async def complete_task(self, *, org_id: str, task_id: str) -> dict[str, object]:
        self.org_calls.append(org_id)
        return {"id": task_id, "status": "completed"}

    async def get_call_history(self, *, org_id: str, customer_id: str) -> list[dict[str, object]]:
        self.org_calls.append(org_id)
        return list(self.calls.get((org_id, customer_id), []))

    async def get_call_script(
        self, *, org_id: str, key: str | None = None
    ) -> dict[str, object] | None:
        self.org_calls.append(org_id)
        return {"id": "script-1", "key": key or "default", "content": "Call script"}

    async def search_knowledge_base(self, *, org_id: str, query: str) -> list[dict[str, object]]:
        self.org_calls.append(org_id)
        return [{"id": "kb-1", "content": f"Handle {query}"}]


@pytest.fixture(autouse=True)
def service_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "tool_gateway_service_token", SecretStr("tool-test-token"))
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    monkeypatch.setattr(internal_tools, "tool_gateway", ToolGateway(crm_adapter=adapter))


async def _seed_call(
    session: AsyncSession,
    *,
    establishment_id: str = "est-tools",
    call_id: str = "call-tools",
    org_id: str = "org-a",
    phone: str = "+15551234567",
    writes_enabled: bool = False,
    allowlist: list[str] | None = None,
    schema_hashes: dict[str, str] | None = None,
    active_binding: bool = True,
) -> Call:
    establishment = Establishment(id=establishment_id, name=f"{establishment_id} Clinic")
    agent = Agent(id=f"agt-{establishment_id}", establishment_id=establishment.id, name="Agent")
    version = AgentVersion(
        id=f"ver-{establishment_id}",
        agent_id=agent.id,
        name="v1",
        status="published",
        prompt="Default call script.",
        tools_config={
            "runtime_tools": {
                "allowlist": allowlist
                or ["get_customer_by_phone", "create_task", "get_pending_tasks"],
                "writes_enabled": writes_enabled,
                "schema_hashes": schema_hashes or {},
            }
        },
    )
    call = Call(
        id=call_id,
        establishment_id=establishment.id,
        agent_id=agent.id,
        agent_version_id=version.id,
        provider="twilio",
        direction="inbound",
        from_e164=phone,
        to_e164="+15557654321",
        status="in_progress",
        started_at=datetime.now(UTC),
    )
    session.add(establishment)
    await session.flush()
    session.add(agent)
    await session.flush()
    session.add(version)
    await session.flush()
    agent.active_version_id = version.id
    session.add(call)
    if active_binding:
        session.add(
            EstablishmentCrmBinding(
                id=f"crm-{establishment_id}-{org_id}",
                establishment_id=establishment.id,
                provider="supabase",
                external_account_id=org_id,
                display_name=f"{org_id} CRM",
                is_active=True,
            )
        )
    await session.flush()
    return call


def _runtime_tools_config(
    *,
    allowlist: list[str],
    writes_enabled: bool = False,
    schema_hashes: dict[str, str] | None = None,
) -> dict[str, object]:
    return {
        "runtime_tools": {
            "allowlist": allowlist,
            "writes_enabled": writes_enabled,
            "schema_hashes": schema_hashes or {},
        }
    }


def _simulation_operator(user_id: str, establishment_id: str) -> User:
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
            id=f"member-{user_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role="operator",
        )
    ]
    return user


class CapturingSimulationEngine:
    def __init__(self) -> None:
        self.start_commands: list[object] = []
        self.turn_commands: list[object] = []

    async def start_agent_simulation(
        self,
        command: object,
        *,
        idempotency_key: str,
    ) -> AgentSimulationResult:
        del idempotency_key
        self.start_commands.append(command)
        return AgentSimulationResult(
            simulation_id=getattr(command, "simulation_id"),
            engine_simulation_id="engine-old-pin",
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
        self.turn_commands.append(command)
        return SimulationTurnResult(
            simulation_id=getattr(command, "simulation_id"),
            engine_turn_id="engine-turn-old-pin",
            response_text="old pin response",
            trace_id=getattr(command, "trace_id"),
            created_at=datetime.now(UTC),
        )


async def _seed_gateway_ownership_graph(
    session: AsyncSession,
    *,
    call_id: str = "call-owned",
    establishment_id: str = "est-a",
    agent_id: str | None = "agt-a1",
    agent_version_id: str | None = "ver-a1-pub",
) -> Call:
    est_a = Establishment(id="est-a", name="A Clinic")
    est_b = Establishment(id="est-b", name="B Clinic")
    agent_a1 = Agent(id="agt-a1", establishment_id="est-a", name="Agent A1")
    agent_a2 = Agent(id="agt-a2", establishment_id="est-a", name="Agent A2")
    agent_b1 = Agent(id="agt-b1", establishment_id="est-b", name="Agent B1")
    session.add_all([est_a, est_b])
    await session.flush()
    session.add_all([agent_a1, agent_a2, agent_b1])
    await session.flush()
    versions = [
        AgentVersion(
            id="ver-a1-pub",
            agent_id="agt-a1",
            name="A1 published",
            status="published",
            prompt="A1 published prompt.",
            tools_config=_runtime_tools_config(allowlist=["get_customer_by_phone"]),
        ),
        AgentVersion(
            id="ver-a1-archived-task",
            agent_id="agt-a1",
            name="A1 archived task",
            status="archived",
            prompt="A1 archived task prompt.",
            published_at=None,
            tools_config=_runtime_tools_config(
                allowlist=["create_task"],
                writes_enabled=True,
                schema_hashes={"create_task": "sha256:archived-create-task"},
            ),
        ),
        AgentVersion(
            id="ver-a1-active-new",
            agent_id="agt-a1",
            name="A1 active new",
            status="published",
            prompt="A1 new active prompt.",
            tools_config=_runtime_tools_config(
                allowlist=["get_customer_by_phone"],
                schema_hashes={"get_customer_by_phone": "sha256:new-active-read"},
            ),
        ),
        AgentVersion(
            id="ver-a1-draft",
            agent_id="agt-a1",
            name="A1 draft",
            status="draft",
            prompt="A1 draft prompt.",
            tools_config=_runtime_tools_config(allowlist=["get_customer_by_phone"]),
        ),
        AgentVersion(
            id="ver-a2-pub",
            agent_id="agt-a2",
            name="A2 published",
            status="published",
            prompt="A2 published prompt.",
            tools_config=_runtime_tools_config(allowlist=["get_customer_by_phone"]),
        ),
        AgentVersion(
            id="ver-b1-pub",
            agent_id="agt-b1",
            name="B1 published",
            status="published",
            prompt="B1 published prompt.",
            tools_config=_runtime_tools_config(allowlist=["get_customer_by_phone"]),
        ),
    ]
    session.add_all(versions)
    await session.flush()
    agent_a1.active_version_id = "ver-a1-active-new"
    agent_a2.active_version_id = "ver-a2-pub"
    agent_b1.active_version_id = "ver-b1-pub"
    session.add_all(
        [
            EstablishmentCrmBinding(
                id="crm-est-a-org-a",
                establishment_id="est-a",
                provider="supabase",
                external_account_id="org-a",
                display_name="A CRM",
                is_active=True,
            ),
            EstablishmentCrmBinding(
                id="crm-est-b-org-b",
                establishment_id="est-b",
                provider="supabase",
                external_account_id="org-b",
                display_name="B CRM",
                is_active=True,
            ),
        ]
    )
    call = Call(
        id=call_id,
        establishment_id=establishment_id,
        agent_id=agent_id,
        agent_version_id=agent_version_id,
        provider="twilio",
        direction="inbound",
        from_e164="+15551234567",
        to_e164="+15557654321",
        status="in_progress",
        started_at=datetime.now(UTC),
    )
    session.add(call)
    await session.flush()
    return call


async def _tool_log_by_key(session: AsyncSession, key: str) -> CallToolLog | None:
    return await session.scalar(select(CallToolLog).where(CallToolLog.idempotency_key == key))


def _tool_request(
    *,
    call_id: str = "call-tools",
    tool_name: str = "get_customer_by_phone",
    invocation_id: str = "inv-tool",
    arguments: dict[str, object] | None = None,
) -> ToolExecutionRequest:
    return ToolExecutionRequest(
        call_id=call_id,
        tool_name=tool_name,
        invocation_id=invocation_id,
        arguments=arguments or {},
    )


async def test_internal_tool_requires_service_bearer(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/internal/tools/execute",
        json={
            "call_id": "missing",
            "tool_name": "get_customer_by_phone",
            "invocation_id": "inv-1",
        },
    )

    assert response.status_code == 401


async def test_read_tool_resolves_customer_from_binding_org(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    await _seed_call(db_session)

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "get_customer_by_phone",
            "invocation_id": "inv-read",
            "arguments": {},
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["outcome"] == "success"
    assert payload["result"]["customer"]["id"] == "cust-a"


async def test_model_supplied_tenant_is_rejected_before_crm_access(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    await _seed_call(db_session)

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "get_customer_by_phone",
            "invocation_id": "inv-spoof",
            "arguments": {"org_id": "wrong"},
        },
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["error"] == "tenant_argument"


async def test_same_phone_is_scoped_by_establishment_crm_binding(db_session: AsyncSession) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    adapter.add_customer("org-b", {"id": "cust-b", "phone": "+15551234567", "name": "Bia"})
    gateway = ToolGateway(crm_adapter=adapter)
    await _seed_call(db_session, establishment_id="est-a", call_id="call-a", org_id="org-a")
    await _seed_call(db_session, establishment_id="est-b", call_id="call-b", org_id="org-b")

    first = await gateway.execute(
        db_session,
        ToolExecutionRequest(
            call_id="call-a",
            tool_name="get_customer_by_phone",
            invocation_id="inv-a",
        ),
    )
    second = await gateway.execute(
        db_session,
        ToolExecutionRequest(
            call_id="call-b",
            tool_name="get_customer_by_phone",
            invocation_id="inv-b",
        ),
    )

    assert first.result is not None
    assert second.result is not None
    assert first.result["customer"]["id"] == "cust-a"  # type: ignore[index]
    assert second.result["customer"]["id"] == "cust-b"  # type: ignore[index]
    assert adapter.org_calls == ["org-a", "org-b"]


@pytest.mark.parametrize(
    ("agent_id", "agent_version_id"),
    [
        pytest.param("agt-a1", "ver-b1-pub", id="foreign-tenant-version"),
        pytest.param("agt-b1", "ver-b1-pub", id="foreign-tenant-agent-and-version"),
        pytest.param("agt-a1", "ver-a2-pub", id="same-tenant-other-agent-version"),
        pytest.param("agt-a1", "ver-a1-draft", id="draft-version"),
        pytest.param("agt-a1", "ver-missing", id="missing-specified-version"),
        pytest.param(None, "ver-a1-pub", id="null-agent-specified-version"),
        pytest.param("agt-b1", None, id="foreign-agent-null-version"),
        pytest.param("agt-missing", None, id="missing-agent-null-version"),
    ],
)
async def test_gateway_denies_invalid_call_policy_binding_before_adapter_access(
    test_engine: AsyncEngine,
    agent_id: str | None,
    agent_version_id: str | None,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    gateway = ToolGateway(crm_adapter=adapter)
    handler_calls = 0

    async def counted_handler(
        _session: AsyncSession,
        _call: Call,
        _arguments: Mapping[str, object],
    ) -> dict[str, object]:
        nonlocal handler_calls
        handler_calls += 1
        return {"success": True, "unexpected": True}

    gateway._handlers["get_customer_by_phone"] = counted_handler
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id=agent_id,
            agent_version_id=agent_version_id,
        )
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await gateway.execute(
            run_session,
            _tool_request(call_id="call-owned", invocation_id="inv-invalid-binding"),
        )

    assert response.outcome == "denied"
    assert response.error == "call_policy_binding_invalid"
    assert response.result == {"success": False, "error": "call_policy_binding_invalid"}
    assert handler_calls == 0
    assert adapter.org_calls == []

    async with session_factory() as check_session:
        log = await _tool_log_by_key(
            check_session,
            "call-owned:tool:get_customer_by_phone:inv-invalid-binding",
        )
        logs = (await check_session.execute(select(CallToolLog))).scalars().all()
    assert log is not None
    assert log.outcome == "denied"
    assert log.error == "call_policy_binding_invalid"
    assert log.result == {"success": False, "error": "call_policy_binding_invalid"}
    assert log.id == response.audit_id
    assert len(logs) == 1


async def test_internal_tool_route_returns_categorical_policy_denial(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _seed_gateway_ownership_graph(
        db_session,
        agent_id="agt-a1",
        agent_version_id="ver-b1-pub",
    )
    foreign_agent = await db_session.get(Agent, "agt-b1")
    foreign_version = await db_session.get(AgentVersion, "ver-b1-pub")
    assert foreign_agent is not None
    assert foreign_version is not None
    foreign_agent.name = "Foreign SECRET_SENTINEL_AGENT"
    foreign_version.prompt = "Foreign SECRET_SENTINEL_POLICY"
    foreign_version.model_config = {"api_key": "FAKE_SECRET_SENTINEL_KEY"}
    foreign_version.tools_config = {
        **foreign_version.tools_config,
        "contact": "foreign-sentinel@example.invalid",
    }
    await db_session.commit()

    caplog.set_level(logging.DEBUG, logger="control_plane")
    caplog.clear()
    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-owned",
            "tool_name": "get_customer_by_phone",
            "invocation_id": "inv-route-invalid-binding",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["outcome"] == "denied"
    assert payload["error"] == "call_policy_binding_invalid"
    assert payload["result"] == {"success": False, "error": "call_policy_binding_invalid"}
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as check_session:
        logs = (await check_session.execute(select(CallToolLog))).scalars().all()
    assert len(logs) == 1
    assert logs[0].outcome == "denied"
    assert logs[0].error == "call_policy_binding_invalid"
    audit_text = json.dumps(
        {column.name: getattr(logs[0], column.name) for column in CallToolLog.__table__.columns},
        default=str,
    )
    diagnostic_text = response.text + audit_text + caplog.text
    for sentinel in (
        "est-b",
        "agt-b1",
        "ver-b1-pub",
        "SECRET_SENTINEL_AGENT",
        "SECRET_SENTINEL_POLICY",
        "FAKE_SECRET_SENTINEL_KEY",
        "foreign-sentinel@example.invalid",
    ):
        assert sentinel not in diagnostic_text


async def test_gateway_uses_archived_pinned_policy_not_new_active_version(
    test_engine: AsyncEngine,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id="agt-a1",
            agent_version_id="ver-a1-archived-task",
        )
        agent = await setup_session.get(Agent, "agt-a1")
        assert agent is not None
        agent.is_active = False
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await ToolGateway(crm_adapter=adapter).execute(
            run_session,
            _tool_request(
                call_id="call-owned",
                tool_name="create_task",
                invocation_id="inv-archived-policy",
                arguments={"title": "Pinned follow up"},
            ).model_copy(update={"schema_hash": "sha256:archived-create-task"}),
        )

    assert response.outcome == "success"
    assert adapter.created_tasks == 1
    assert adapter.tasks[("org-a", "cust-a")][0]["title"] == "Pinned follow up"


async def test_archived_pin_rejects_new_active_schema_hash(test_engine: AsyncEngine) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id="agt-a1",
            agent_version_id="ver-a1-archived-task",
        )
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await ToolGateway(crm_adapter=adapter).execute(
            run_session,
            _tool_request(
                call_id="call-owned",
                tool_name="create_task",
                invocation_id="inv-archived-wrong-hash",
                arguments={"title": "Pinned follow up"},
            ).model_copy(update={"schema_hash": "sha256:new-active-read"}),
        )

    assert response.outcome == "denied"
    assert response.error == "schema_hash_mismatch"
    assert adapter.created_tasks == 0


async def test_simulation_turn_preserves_created_policy_pin_after_active_version_changes(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    establishment = Establishment(id="est-sim-pin", name="Simulation Pin Clinic")
    agent = Agent(
        id="agt-sim-pin",
        establishment_id=establishment.id,
        name="Simulation Pin Agent",
        is_active=True,
    )
    old_version = AgentVersion(
        id="ver-sim-pin-old",
        agent_id=agent.id,
        name="old",
        status="published",
        prompt="Old pinned prompt.",
        model_config={"provider": "fake", "model": "old-model"},
        tools_config=_runtime_tools_config(
            allowlist=["create_task"],
            writes_enabled=True,
            schema_hashes={"create_task": "sha256:old-create-task"},
        ),
        published_at=datetime.now(UTC),
    )
    new_version = AgentVersion(
        id="ver-sim-pin-new",
        agent_id=agent.id,
        name="new",
        status="published",
        prompt="New active prompt.",
        model_config={"provider": "fake", "model": "new-model"},
        tools_config=_runtime_tools_config(
            allowlist=["get_customer_by_phone"],
            schema_hashes={"get_customer_by_phone": "sha256:new-read"},
        ),
        published_at=datetime.now(UTC),
    )
    operator = _simulation_operator("operator-sim-pin", establishment.id)
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+10000000001", "name": "Ada"})
    engine = CapturingSimulationEngine()
    db_session.add(establishment)
    await db_session.flush()
    db_session.add_all([agent, old_version, new_version, operator])
    await db_session.flush()
    agent.active_version_id = old_version.id
    db_session.add(
        EstablishmentCrmBinding(
            id="crm-sim-pin-org-a",
            establishment_id=establishment.id,
            provider="supabase",
            external_account_id="org-a",
            display_name="A CRM",
            is_active=True,
        )
    )
    await db_session.flush()

    created = await create_simulation(
        db_session,
        agent_id=agent.id,
        request=SimulationCreateRequest(client_request_key=str(uuid4())),
        user=operator,
        engine_client=engine,
        enforce_provider_mode=lambda request: None,
    )
    agent.active_version_id = new_version.id
    old_version.status = "archived"
    await db_session.flush()

    turn = await create_text_turn(
        db_session,
        simulation_id=created.response.simulation_id,
        request=SimulationTurnRequest(
            client_turn_key=str(uuid4()),
            message="Please create the follow-up task.",
            execution_mode="tool_diagnostic",
            tool_invocations=[
                SimulationToolInvocation(
                    tool_name="create_task",
                    arguments={"title": "Pinned follow up"},
                    invocation_id="sim-old-create-task",
                    schema_hash="sha256:old-create-task",
                )
            ],
        ),
        user=operator,
        engine_client=engine,
        gateway=ToolGateway(crm_adapter=adapter),
    )

    assert created.response.agent_version_id == old_version.id
    assert getattr(engine.start_commands[0], "agent_version_id") == old_version.id
    assert getattr(engine.start_commands[0], "tools_config") == old_version.tools_config
    assert turn.response.tool_results[0].outcome == "success"
    assert adapter.created_tasks == 1
    assert adapter.tasks[("org-a", "cust-a")][0]["title"] == "Pinned follow up"
    audit_id = turn.response.tool_results[0].audit_id
    assert audit_id is not None

    simulation = await db_session.get(AgentSimulation, created.response.simulation_id)
    assert simulation is not None
    assert simulation.agent_version_id == old_version.id
    assert simulation.prompt_snapshot == old_version.prompt
    assert simulation.tools_config_snapshot == old_version.tools_config
    call = await db_session.get(Call, created.response.call_id)
    assert call is not None
    assert call.agent_version_id == old_version.id
    tool_audit = await db_session.get(CallToolLog, audit_id)
    assert tool_audit is not None
    assert tool_audit.call_id == call.id
    assert tool_audit.tool_name == "create_task"
    assert tool_audit.outcome == "success"
    assert tool_audit.idempotency_key == f"{call.id}:tool:create_task:sim-old-create-task"
    persisted_turn = await db_session.get(AgentSimulationTurn, turn.response.turn_id)
    assert persisted_turn is not None
    assert persisted_turn.tool_results == [
        {
            "tool_name": "create_task",
            "outcome": "success",
            "result": {
                "success": True,
                "task": {
                    "customer_id": "cust-a",
                    "id": "task-1",
                    "status": "pending",
                    "title": "Pinned follow up",
                },
            },
            "error": None,
            "audit_id": audit_id,
            "tool_call_id": None,
        }
    ]


@pytest.mark.parametrize(
    "agent_id",
    [pytest.param(None, id="both-null"), pytest.param("agt-a1", id="owned-agent-null-version")],
)
async def test_null_policy_allows_default_read_with_establishment_crm_context(
    test_engine: AsyncEngine,
    agent_id: str | None,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id=agent_id,
            agent_version_id=None,
        )
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await ToolGateway(crm_adapter=adapter).execute(
            run_session,
            _tool_request(call_id="call-owned", invocation_id="inv-legacy-read"),
        )

    assert response.outcome == "success"
    assert response.result is not None
    assert response.result["customer"]["id"] == "cust-a"  # type: ignore[index]
    assert adapter.org_calls == ["org-a"]


@pytest.mark.parametrize(
    "agent_id",
    [pytest.param(None, id="both-null"), pytest.param("agt-a1", id="owned-agent-null-version")],
)
@pytest.mark.parametrize("tool_name", ["create_task", "request_handoff"])
async def test_null_policy_denies_writes_and_handoff_by_default(
    test_engine: AsyncEngine,
    tool_name: str,
    agent_id: str | None,
) -> None:
    adapter = FakeCrmAdapter()
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id=agent_id,
            agent_version_id=None,
        )
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await ToolGateway(crm_adapter=adapter).execute(
            run_session,
            _tool_request(
                call_id="call-owned",
                tool_name=tool_name,
                invocation_id=f"inv-legacy-denied-{tool_name}",
                arguments={"title": "Follow up", "reason": "customer_requested"},
            ),
        )
        await run_session.commit()

    assert response.outcome == "denied"
    assert response.error == "tool_not_allowed"
    assert adapter.created_tasks == 0
    async with session_factory() as check_session:
        handoffs = (await check_session.execute(select(HandoffRequest))).scalars().all()
    assert handoffs == []


@pytest.mark.parametrize(
    ("stored_outcome", "stored_result", "stored_error"),
    [
        pytest.param(
            "success",
            {"success": True, "customer": {"id": "stored-customer"}},
            None,
            id="success",
        ),
        pytest.param(
            "denied",
            {"success": False, "error": "tool_not_allowed"},
            "tool_not_allowed",
            id="denied",
        ),
        pytest.param(
            "failure",
            {"success": False, "error": "crm_unconfigured", "unconfigured": True},
            "crm_unconfigured",
            id="failure",
        ),
    ],
)
async def test_terminal_tool_replay_bypasses_invalid_graph_without_redispatch(
    test_engine: AsyncEngine,
    stored_outcome: str,
    stored_result: dict[str, object],
    stored_error: str | None,
) -> None:
    adapter = FakeCrmAdapter()
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id="agt-a1",
            agent_version_id="ver-b1-pub",
        )
        setup_session.add(
            CallToolLog(
                id="tl_terminal_replay",
                call_id="call-owned",
                tool_name="get_customer_by_phone",
                invocation_id="inv-terminal-replay",
                trace_id="trace-terminal",
                schema_hash=None,
                outcome=stored_outcome,
                arguments={},
                result=stored_result,
                error=stored_error,
                occurred_at=datetime.now(UTC),
                duration_ms=12,
                idempotency_key="call-owned:tool:get_customer_by_phone:inv-terminal-replay",
            )
        )
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await ToolGateway(crm_adapter=adapter).execute(
            run_session,
            _tool_request(call_id="call-owned", invocation_id="inv-terminal-replay"),
        )

    assert response.outcome == "duplicate"
    assert response.idempotent_replay is True
    assert response.audit_id == "tl_terminal_replay"
    assert response.result == stored_result
    assert response.error == stored_error
    assert adapter.org_calls == []

    async with session_factory() as check_session:
        log = await check_session.get(CallToolLog, "tl_terminal_replay")
    assert log is not None
    assert log.outcome == stored_outcome
    assert log.result == stored_result
    assert log.error == stored_error


@pytest.mark.parametrize(
    ("stored_id", "stored_outcome", "stored_result", "stored_error"),
    [
        pytest.param(
            "tl_reserved_invalid_graph",
            "reserved",
            None,
            None,
            id="reserved",
        ),
        pytest.param(
            "tl_uncertain_invalid_graph",
            "failure",
            {"success": False, "error": "tool_execution_uncertain", "uncertain": True},
            "tool_execution_uncertain",
            id="uncertain",
        ),
    ],
)
async def test_uncertain_tool_replay_bypasses_invalid_graph_without_redispatch(
    test_engine: AsyncEngine,
    stored_id: str,
    stored_outcome: str,
    stored_result: dict[str, object] | None,
    stored_error: str | None,
) -> None:
    adapter = FakeCrmAdapter()
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id="agt-a1",
            agent_version_id="ver-b1-pub",
        )
        setup_session.add(
            CallToolLog(
                id=stored_id,
                call_id="call-owned",
                tool_name="get_customer_by_phone",
                invocation_id="inv-uncertain-replay",
                trace_id=None,
                schema_hash=None,
                outcome=stored_outcome,
                arguments={},
                result=stored_result,
                error=stored_error,
                occurred_at=datetime.now(UTC),
                duration_ms=None,
                idempotency_key="call-owned:tool:get_customer_by_phone:inv-uncertain-replay",
            )
        )
        await setup_session.commit()

    async with session_factory() as run_session:
        response = await ToolGateway(crm_adapter=adapter).execute(
            run_session,
            _tool_request(call_id="call-owned", invocation_id="inv-uncertain-replay"),
        )

    assert response.outcome == "failure"
    assert response.error == "tool_execution_uncertain"
    assert response.idempotent_replay is True
    assert response.audit_id == stored_id
    assert response.result == {
        "success": False,
        "error": "tool_execution_uncertain",
        "uncertain": True,
    }
    assert adapter.org_calls == []

    async with session_factory() as check_session:
        log = await check_session.get(CallToolLog, stored_id)
    assert log is not None
    assert log.outcome == stored_outcome
    assert log.result == stored_result
    assert log.error == stored_error


async def test_new_invocation_after_reserved_replay_denies_invalid_graph(
    test_engine: AsyncEngine,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as setup_session:
        await _seed_gateway_ownership_graph(
            setup_session,
            agent_id="agt-a1",
            agent_version_id="ver-b1-pub",
        )
        setup_session.add(
            CallToolLog(
                id="tl_reserved_before_fresh",
                call_id="call-owned",
                tool_name="get_customer_by_phone",
                invocation_id="inv-reserved-before-fresh",
                trace_id=None,
                schema_hash=None,
                outcome="reserved",
                arguments={},
                result=None,
                error=None,
                occurred_at=datetime.now(UTC),
                duration_ms=None,
                idempotency_key="call-owned:tool:get_customer_by_phone:inv-reserved-before-fresh",
            )
        )
        await setup_session.commit()

    async with session_factory() as replay_session:
        replay = await ToolGateway(crm_adapter=adapter).execute(
            replay_session,
            _tool_request(call_id="call-owned", invocation_id="inv-reserved-before-fresh"),
        )
    async with session_factory() as fresh_session:
        fresh = await ToolGateway(crm_adapter=adapter).execute(
            fresh_session,
            _tool_request(call_id="call-owned", invocation_id="inv-fresh-after-reserved"),
        )

    assert replay.error == "tool_execution_uncertain"
    assert fresh.outcome == "denied"
    assert fresh.error == "call_policy_binding_invalid"
    assert adapter.org_calls == []
    async with session_factory() as check_session:
        logs = (await check_session.execute(select(CallToolLog))).scalars().all()
    assert sorted(log.outcome for log in logs) == ["denied", "reserved"]


@pytest.mark.parametrize(
    ("direction", "expected_phone"),
    [("inbound", "+15557654321"), ("outbound", "+15551234567"), ("unknown", None)],
)
def test_customer_phone_direction_contract(direction: str, expected_phone: str | None) -> None:
    call = Call(direction=direction, from_e164="+15557654321", to_e164="+15551234567")

    assert call.customer_phone == expected_phone
    assert "customer_phone" not in Call.__table__.columns


async def test_customer_lookup_defaults_to_outbound_destination(db_session: AsyncSession) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-business", "phone": "+15557654321"})
    adapter.add_customer("org-a", {"id": "cust-destination", "phone": "+15551234567"})
    gateway = ToolGateway(crm_adapter=adapter)
    await _seed_call(db_session, phone="+15557654321")
    call = await db_session.get(Call, "call-tools")
    assert call is not None
    call.direction = "outbound"
    call.to_e164 = "+15551234567"

    response = await gateway.execute(
        db_session,
        _tool_request(invocation_id="inv-outbound-default"),
    )

    assert response.result is not None
    assert response.result["customer"] == {"id": "cust-destination", "phone": "+15551234567"}
    assert adapter.phone_calls == ["+15551234567"]


async def test_customer_lookup_explicit_phone_overrides_direction_default(
    db_session: AsyncSession,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-explicit", "phone": "+15559990000"})
    gateway = ToolGateway(crm_adapter=adapter)
    await _seed_call(db_session)

    response = await gateway.execute(
        db_session,
        _tool_request(
            invocation_id="inv-explicit-phone",
            arguments={"phone_e164": "+15559990000"},
        ),
    )

    assert response.result is not None
    assert response.result["customer"] == {"id": "cust-explicit", "phone": "+15559990000"}
    assert adapter.phone_calls == ["+15559990000"]


async def test_customer_scoped_write_defaults_to_outbound_destination(
    db_session: AsyncSession,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-destination", "phone": "+15551234567"})
    gateway = ToolGateway(crm_adapter=adapter)
    await _seed_call(
        db_session,
        phone="+15557654321",
        writes_enabled=True,
        allowlist=["create_task"],
    )
    call = await db_session.get(Call, "call-tools")
    assert call is not None
    call.direction = "outbound"
    call.to_e164 = "+15551234567"

    response = await gateway.execute(
        db_session,
        _tool_request(
            tool_name="create_task",
            invocation_id="inv-write-outbound-default",
            arguments={"title": "Follow up"},
        ),
    )

    assert response.outcome == "success"
    assert adapter.phone_calls == ["+15551234567"]
    assert adapter.tasks[("org-a", "cust-destination")][0]["title"] == "Follow up"


async def test_unknown_direction_requires_explicit_customer_identifier() -> None:
    call = Call(
        id="call-defensive",
        establishment_id="est-defensive",
        provider="twilio",
        direction="inbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        status="in_progress",
    )
    call.__dict__["direction"] = "unknown"

    with pytest.raises(ToolGatewayError, match="customer identifier is required"):
        _default_customer_phone(call)


async def test_missing_binding_fails_closed(db_session: AsyncSession) -> None:
    adapter = FakeCrmAdapter()
    gateway = ToolGateway(crm_adapter=adapter)
    await _seed_call(db_session, active_binding=False)

    response = await gateway.execute(
        db_session,
        ToolExecutionRequest(
            call_id="call-tools",
            tool_name="get_customer_by_phone",
            invocation_id="inv-unconfigured",
        ),
    )

    assert response.outcome == "failure"
    assert response.error == "crm_unconfigured"
    assert response.result == {"success": False, "error": "crm_unconfigured", "unconfigured": True}


async def test_write_tool_denied_when_agent_version_writes_are_disabled(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    await _seed_call(db_session, writes_enabled=False)

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "create_task",
            "invocation_id": "inv-write-denied",
            "arguments": {"title": "Follow up"},
        },
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["error"] == "tool_not_allowed"


async def test_read_tool_fails_closed_when_global_read_switch_is_off(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    settings.crm_tools_read_enabled = False
    await _seed_call(db_session)

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "get_customer_by_phone",
            "invocation_id": "inv-read-disabled",
            "arguments": {},
        },
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["error"] == "crm_read_disabled"


async def test_write_tool_fails_closed_when_global_write_switch_is_off(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    settings.crm_tools_write_enabled = False
    await _seed_call(db_session, writes_enabled=True)

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "create_task",
            "invocation_id": "inv-global-write-disabled",
            "arguments": {"title": "Follow up"},
        },
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["error"] == "crm_write_disabled"


async def test_write_tool_is_idempotent(client: AsyncClient, db_session: AsyncSession) -> None:
    await _seed_call(db_session, writes_enabled=True)
    request = {
        "call_id": "call-tools",
        "tool_name": "create_task",
        "invocation_id": "inv-write",
        "trace_id": "trace-write",
        "schema_hash": "sha256:create-task",
        "arguments": {"title": "Follow up"},
    }

    first = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json=request,
    )
    second = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json=request,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["outcome"] == "success"
    assert second.json()["outcome"] == "duplicate"
    assert second.json()["idempotent_replay"] is True

    logs = (
        (
            await db_session.execute(
                select(CallToolLog).where(
                    CallToolLog.idempotency_key == "call-tools:tool:create_task:inv-write"
                )
            )
        )
        .scalars()
        .all()
    )
    assert len(logs) == 1
    assert logs[0].invocation_id == "inv-write"
    assert logs[0].trace_id == "trace-write"
    assert logs[0].schema_hash == "sha256:create-task"
    assert logs[0].outcome == "success"


async def test_reserved_replay_returns_uncertain_without_rerunning_external_work(
    db_session: AsyncSession,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    gateway = ToolGateway(crm_adapter=adapter)
    await _seed_call(db_session, writes_enabled=True)
    db_session.add(
        CallToolLog(
            id="tl_reserved",
            call_id="call-tools",
            tool_name="create_task",
            invocation_id="inv-reserved",
            trace_id=None,
            schema_hash=None,
            outcome="reserved",
            arguments={"title": "Follow up"},
            result=None,
            error=None,
            occurred_at=datetime.now(UTC),
            duration_ms=None,
            idempotency_key="call-tools:tool:create_task:inv-reserved",
        )
    )
    await db_session.flush()

    response = await gateway.execute(
        db_session,
        _tool_request(
            tool_name="create_task",
            invocation_id="inv-reserved",
            arguments={"title": "Follow up"},
        ),
    )

    assert response.outcome == "failure"
    assert response.error == "tool_execution_uncertain"
    assert response.idempotent_replay is True
    assert response.result == {
        "success": False,
        "error": "tool_execution_uncertain",
        "uncertain": True,
    }
    assert adapter.created_tasks == 0
    assert (await db_session.get(CallToolLog, "tl_reserved")).outcome == "reserved"  # type: ignore[union-attr]


async def test_concurrent_write_tool_reserves_audit_before_side_effect(
    test_engine: AsyncEngine,
) -> None:
    class GatedAdapter(FakeCrmAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def create_task(
            self, *, org_id: str, customer_id: str, payload: Mapping[str, object]
        ) -> dict[str, object]:
            self.entered.set()
            await self.release.wait()
            return await super().create_task(org_id=org_id, customer_id=customer_id, payload=payload)

    adapter = GatedAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    gateway = ToolGateway(crm_adapter=adapter)
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as seed_session:
        await _seed_call(seed_session, writes_enabled=True)
        await seed_session.commit()

    request = ToolExecutionRequest(
        call_id="call-tools",
        tool_name="create_task",
        invocation_id="inv-concurrent-write",
        arguments={"title": "Follow up"},
    )

    async def run_once() -> str:
        async with session_factory() as session:
            response = await gateway.execute(session, request)
            await session.commit()
            return response.outcome

    first = asyncio.create_task(run_once())
    await asyncio.wait_for(adapter.entered.wait(), timeout=5)
    second = asyncio.create_task(run_once())
    second_outcome = await asyncio.wait_for(second, timeout=5)
    adapter.release.set()
    first_outcome = await asyncio.wait_for(first, timeout=5)

    assert sorted([first_outcome, second_outcome]) == ["failure", "success"]
    assert second_outcome == "failure"
    assert adapter.created_tasks == 1
    async with session_factory() as check_session:
        logs = (
            (
                await check_session.execute(
                    select(CallToolLog).where(
                        CallToolLog.idempotency_key
                        == "call-tools:tool:create_task:inv-concurrent-write"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert len(logs) == 1


async def test_schema_hash_mismatch_is_denied(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    await _seed_call(
        db_session,
        schema_hashes={"get_customer_by_phone": "sha256:expected"},
    )

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "get_customer_by_phone",
            "invocation_id": "inv-schema",
            "schema_hash": "sha256:wrong",
        },
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["error"] == "schema_hash_mismatch"


async def test_request_handoff_creates_idempotent_handoff_request(
    client: AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    await _seed_call(
        db_session,
        writes_enabled=True,
        allowlist=["request_handoff"],
    )
    request = {
        "call_id": "call-tools",
        "tool_name": "request_handoff",
        "invocation_id": "inv-handoff",
        "arguments": {"reason": "customer_requested"},
    }

    first = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json=request,
    )
    second = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json=request,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["outcome"] == "success"
    assert second.json()["outcome"] == "duplicate"

    handoffs = (
        (
            await db_session.execute(
                select(HandoffRequest).where(HandoffRequest.call_id == "call-tools")
            )
        )
        .scalars()
        .all()
    )
    assert len(handoffs) == 1
    assert handoffs[0].status == "queued"


async def test_request_handoff_denied_when_global_handoff_gate_is_off(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", False)
    await _seed_call(
        db_session,
        writes_enabled=True,
        allowlist=["request_handoff"],
    )

    response = await client.post(
        "/api/v1/internal/tools/execute",
        headers={"Authorization": "Bearer tool-test-token"},
        json={
            "call_id": "call-tools",
            "tool_name": "request_handoff",
            "invocation_id": "inv-handoff-disabled",
            "arguments": {"reason": "customer_requested"},
        },
    )

    assert response.status_code == 200
    assert response.json()["outcome"] == "denied"
    assert response.json()["error"] == "operator_handoff_disabled"


async def test_supabase_adapter_adds_org_filter_and_service_role_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[{"id": "cust-a", "org_id": "org-a"}])

    adapter = SupabaseCrmAdapter(
        supabase_url="https://example.supabase.co",
        service_role_key="service-role",
        transport=httpx.MockTransport(handler),
    )

    customer = await adapter.get_customer_by_phone(org_id="org-a", phone="+15551234567")

    assert customer == {"id": "cust-a", "org_id": "org-a"}
    assert seen[0].url.path == "/rest/v1/customers"
    assert "org_id=eq.org-a" in str(seen[0].url)
    assert seen[0].headers["apikey"] == "service-role"
    assert seen[0].headers["authorization"] == "Bearer service-role"


async def test_supabase_adapter_translates_tool_fields_to_crm_schema() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        return httpx.Response(201, json=[{"id": "created", **body}])

    adapter = SupabaseCrmAdapter(
        supabase_url="https://example.supabase.co",
        service_role_key="service-role",
        transport=httpx.MockTransport(handler),
    )

    fact = await adapter.add_customer_fact(
        org_id="org-a",
        customer_id="cust-a",
        payload={"key": "preference", "value": "Prefers mornings", "idempotency_key": "fact-1"},
    )
    task = await adapter.create_task(
        org_id="org-a",
        customer_id="cust-a",
        payload={
            "title": "Call back",
            "due_at": "2026-08-25T12:00:00Z",
            "idempotency_key": "task-1",
        },
    )

    fact_payload = json.loads(seen[0].content)
    task_payload = json.loads(seen[1].content)
    assert seen[0].url.path == "/rest/v1/customer_facts"
    assert seen[0].url.params["on_conflict"] == "org_id,idempotency_key"
    assert fact_payload == {
        "org_id": "org-a",
        "customer_id": "cust-a",
        "fact_type": "preference",
        "content": "Prefers mornings",
        "idempotency_key": "fact-1",
    }
    assert fact["fact_type"] == "preference"
    assert seen[1].url.path == "/rest/v1/action_items"
    assert seen[1].url.params["on_conflict"] == "org_id,idempotency_key"
    assert task_payload == {
        "org_id": "org-a",
        "customer_id": "cust-a",
        "description": "Call back",
        "status": "pending",
        "due_date": "2026-08-25T12:00:00Z",
        "idempotency_key": "task-1",
    }
    assert task["description"] == "Call back"


async def test_supabase_adapter_returns_existing_row_after_idempotent_conflict() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(201, json=[])
        return httpx.Response(
            200,
            json=[
                {
                    "id": "task-existing",
                    "org_id": "org-a",
                    "customer_id": "cust-a",
                    "description": "Call back",
                    "idempotency_key": "task-1",
                }
            ],
        )

    adapter = SupabaseCrmAdapter(
        supabase_url="https://example.supabase.co",
        service_role_key="service-role",
        transport=httpx.MockTransport(handler),
    )

    task = await adapter.create_task(
        org_id="org-a",
        customer_id="cust-a",
        payload={"title": "Call back", "idempotency_key": "task-1"},
    )

    assert task["id"] == "task-existing"
    assert [request.method for request in seen] == ["POST", "GET"]
    assert seen[1].url.params["org_id"] == "eq.org-a"
    assert seen[1].url.params["idempotency_key"] == "eq.task-1"


async def test_supabase_adapter_uses_real_schema_columns_for_reads() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[])

    adapter = SupabaseCrmAdapter(
        supabase_url="https://example.supabase.co",
        service_role_key="service-role",
        transport=httpx.MockTransport(handler),
    )

    await adapter.get_call_history(org_id="org-a", customer_id="cust-a")
    await adapter.get_call_script(org_id="org-a", key="renewal")

    assert seen[0].url.params["order"] == "call_date.desc"
    assert seen[1].url.params["name"] == "eq.renewal"
    assert "key" not in seen[1].url.params


async def test_supabase_adapter_rejects_unsafe_service_role_targets() -> None:
    with pytest.raises(CrmAdapterError) as http_exc:
        SupabaseCrmAdapter(supabase_url="http://example.supabase.co", service_role_key="secret")
    assert http_exc.value.code == "crm_invalid_url"

    with pytest.raises(CrmAdapterError) as localhost_exc:
        SupabaseCrmAdapter(supabase_url="https://localhost", service_role_key="secret")
    assert localhost_exc.value.code == "crm_invalid_url"

    with pytest.raises(CrmAdapterError) as private_exc:
        SupabaseCrmAdapter(supabase_url="https://10.0.0.5", service_role_key="secret")
    assert private_exc.value.code == "crm_invalid_url"

    adapter = SupabaseCrmAdapter(
        supabase_url="http://127.0.0.1:54321",
        service_role_key="secret",
        allow_unsafe_test_url=True,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[])),
    )
    assert adapter.supabase_url == "http://127.0.0.1:54321"


async def test_establishment_allows_only_one_active_crm_binding(db_session: AsyncSession) -> None:
    establishment = Establishment(id="est-one-active", name="One Active")
    db_session.add(establishment)
    await db_session.flush()
    db_session.add_all(
        [
            EstablishmentCrmBinding(
                id="crm-one-active-a",
                establishment_id=establishment.id,
                provider="supabase",
                external_account_id="org-a",
                is_active=True,
            ),
            EstablishmentCrmBinding(
                id="crm-one-active-b",
                establishment_id=establishment.id,
                provider="supabase",
                external_account_id="org-b",
                is_active=True,
            ),
        ]
    )

    with pytest.raises(IntegrityError):
        await db_session.flush()
