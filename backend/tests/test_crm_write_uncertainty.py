"""Unknown CRM mutation completion must not become a definite failure or retry."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.api.routers import internal_tools
from control_plane.config import settings
from control_plane.db.models.call import CallToolLog
from control_plane.services.crm_adapter import (
    CrmAdapterError,
    SupabaseCrmAdapter,
    crm_adapter_from_settings,
)
from control_plane.services.tool_gateway import ToolGateway
from tests.test_internal_tools import _seed_call, _tool_request
from tests.test_tool_gateway_postgres import _tool_gateway_database


@pytest.fixture(autouse=True)
def gateway_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    monkeypatch.setattr(settings, "tool_gateway_service_token", SecretStr("uncertainty-test"))


def _adapter(
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
) -> SupabaseCrmAdapter:
    return SupabaseCrmAdapter(
        supabase_url="https://crm.example.test",
        service_role_key="synthetic-secret",
        transport=httpx.MockTransport(handler),
    )


WRITE_CASES: list[tuple[str, dict[str, object]]] = [
    ("create_customer", {"phone_e164": "+15550009999", "name": "Test"}),
    ("update_customer_info", {"customer_id": "cust-a", "email": "private@example.test"}),
    ("update_customer_status", {"customer_id": "cust-a", "status": "contacted"}),
    ("add_customer_fact", {"customer_id": "cust-a", "key": "preference", "value": "AM"}),
    ("create_task", {"customer_id": "cust-a", "title": "Call back"}),
    ("complete_task", {"task_id": "task-a"}),
]


@pytest.mark.parametrize(("tool_name", "arguments"), WRITE_CASES)
async def test_lost_write_response_is_persisted_and_replayed_without_dispatch(
    db_session: AsyncSession,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    arguments: dict[str, object],
) -> None:
    mutations: list[httpx.Request] = []
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method != "GET":
            mutations.append(request)  # Simulate a committed mutation, then lost response.
            raise httpx.ReadTimeout("synthetic lost response", request=request)
        if not mutations and tool_name != "create_customer":
            return httpx.Response(200, json=[{"id": "cust-a", "org_id": "org-a"}])
        return httpx.Response(200, json=[])  # Absence cannot prove the write failed.

    await _seed_call(db_session, writes_enabled=True, allowlist=[tool_name])
    adapter = _adapter(handler)
    monkeypatch.setattr(internal_tools, "tool_gateway", ToolGateway(adapter))
    request = _tool_request(tool_name=tool_name, arguments=arguments)
    first = await client.post(
        "/api/v1/internal/tools/execute",
        json=request.model_dump(),
        headers={"Authorization": "Bearer uncertainty-test"},
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["error"] == "tool_execution_uncertain"
    assert body["result"]["uncertain"] is True
    assert body["idempotent_replay"] is False
    log = await db_session.get(CallToolLog, body["audit_id"])
    assert log is not None
    assert log.outcome == "failure"
    assert log.error == "tool_execution_uncertain"
    assert log.result == body["result"]
    if "email" in arguments:
        assert log.arguments is not None
        assert log.arguments["email"] == "[redacted]"

    # A new gateway and database session must use the stored audit, not adapter state.
    count = len(requests)
    factory = async_sessionmaker(db_session.bind, expire_on_commit=False)
    async with factory() as fresh_session:
        replay = await ToolGateway(adapter).execute(fresh_session, request)
    assert replay.error == "tool_execution_uncertain"
    assert replay.result == body["result"]
    assert replay.idempotent_replay is True
    assert replay.audit_id == body["audit_id"]
    assert len(requests) == count
    assert len(mutations) == 1


@pytest.mark.parametrize("timeout_stage", ["preflight", "mutation"])
async def test_outer_deadline_distinguishes_preflight_from_mutation(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    timeout_stage: str,
) -> None:
    entered = asyncio.Event()
    mutations: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            if timeout_stage == "preflight":
                entered.set()
                await asyncio.Event().wait()
            return httpx.Response(200, json=[{"id": "cust-a", "org_id": "org-a"}])
        mutations.append(request)
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(settings, "tool_gateway_write_timeout_seconds", 0.1)
    await _seed_call(db_session, writes_enabled=True)
    gateway = ToolGateway(_adapter(handler))
    request = _tool_request(tool_name="create_task", arguments={"title": "Call back"})
    response = await gateway.execute(db_session, request)
    assert entered.is_set()
    expected = "tool_timeout" if timeout_stage == "preflight" else "tool_execution_uncertain"
    assert response.error == expected
    assert bool(response.result and response.result.get("uncertain")) == (
        timeout_stage == "mutation"
    )
    assert len(mutations) == (timeout_stage == "mutation")
    replay = await gateway.execute(db_session, request)
    assert replay.error == expected
    assert replay.idempotent_replay is True
    assert len(mutations) == (timeout_stage == "mutation")


@pytest.mark.parametrize(
    ("error_type", "uncertain"),
    [
        (httpx.ConnectError, False),
        (httpx.ConnectTimeout, False),
        (httpx.PoolTimeout, False),
        (httpx.ReadTimeout, True),
        (httpx.ReadError, True),
        (httpx.WriteTimeout, True),
        (httpx.WriteError, True),
        (httpx.RemoteProtocolError, True),
        (httpx.CloseError, True),
    ],
)
async def test_adapter_classifies_transport_failures_without_retry(
    error_type: type[httpx.RequestError],
    uncertain: bool,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise error_type("synthetic secret response", request=request)

    with pytest.raises(CrmAdapterError) as caught:
        await _adapter(handler).complete_task(org_id="org-a", task_id="task-a")
    assert caught.value.uncertain is uncertain
    assert caught.value.code == ("crm_write_uncertain" if uncertain else "crm_request_failed")
    assert "synthetic" not in str(caught.value)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("status", "uncertain"),
    [(400, False), (401, False), (409, False), (408, True), (500, True), (502, True)],
)
async def test_adapter_classifies_http_write_rejections(status: int, uncertain: bool) -> None:
    adapter = _adapter(lambda request: httpx.Response(status, text="synthetic secret"))
    with pytest.raises(CrmAdapterError) as caught:
        await adapter.complete_task(org_id="org-a", task_id="task-a")
    assert caught.value.uncertain is uncertain
    assert "synthetic" not in str(caught.value)


@pytest.mark.parametrize("body", [b"not-json", b"[]", b"{}", b"[null]", b"[{}]", b'[{"id":""}]'])
async def test_successful_malformed_write_response_is_uncertain(body: bytes) -> None:
    adapter = _adapter(lambda request: httpx.Response(200, content=body))
    with pytest.raises(CrmAdapterError) as caught:
        await adapter.complete_task(org_id="org-a", task_id="task-a")
    assert caught.value.uncertain is True


async def test_read_transport_failure_is_not_write_uncertainty() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic response timeout", request=request)

    with pytest.raises(CrmAdapterError) as caught:
        await _adapter(handler).get_customer_by_id(org_id="org-a", customer_id="cust-a")
    assert caught.value.code == "crm_request_failed"
    assert caught.value.uncertain is False


@pytest.mark.parametrize("mode", ["lost", "malformed", "conflict"])
@pytest.mark.parametrize("readback", ["found", "missing", "timeout", "invalid"])
@pytest.mark.parametrize("tool_name", ["create_customer", "add_customer_fact", "create_task"])
async def test_idempotent_post_uses_only_scoped_readback(
    db_session: AsyncSession,
    mode: str,
    readback: str,
    tool_name: str,
) -> None:
    requests: list[httpx.Request] = []
    stored: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            stored.update(json.loads(request.content))
            stored["id"] = "stored-row"
            if mode == "lost":
                raise httpx.ReadTimeout("lost after commit", request=request)
            return httpx.Response(200, content=b"broken" if mode == "malformed" else b"[]")
        if not stored:
            rows = [] if tool_name == "create_customer" else [{"id": "cust-a", "org_id": "org-a"}]
            return httpx.Response(200, json=rows)
        assert request.url.params["org_id"] == "eq.org-a"
        if tool_name == "create_customer":
            assert request.url.params["phone"] == f"eq.{stored['phone']}"
        else:
            assert request.url.params["idempotency_key"] == f"eq.{stored['idempotency_key']}"
        if readback == "timeout":
            raise httpx.ConnectTimeout("readback failed", request=request)
        if readback == "invalid":
            return httpx.Response(200, content=b"broken")
        return httpx.Response(200, json=[stored] if readback == "found" else [])

    await _seed_call(db_session, writes_enabled=True, allowlist=[tool_name])
    arguments = next(args for name, args in WRITE_CASES if name == tool_name)
    request = _tool_request(tool_name=tool_name, arguments=arguments)
    gateway = ToolGateway(_adapter(handler))
    response = await gateway.execute(db_session, request)
    assert [r.method for r in requests] == ["GET", "POST", "GET"]
    assert response.outcome == ("success" if readback == "found" else "failure")
    if readback == "found":
        assert response.result is not None
        row_key = {
            "create_customer": "customer",
            "add_customer_fact": "fact",
            "create_task": "task",
        }[tool_name]
        row = response.result[row_key]
        assert isinstance(row, dict)
        assert row["id"] == "stored-row"
        assert "idempotency_key" not in row
    else:
        assert response.error == "tool_execution_uncertain"
    replay = await gateway.execute(db_session, request)
    assert replay.idempotent_replay is True
    assert replay.error == response.error
    assert len(requests) == 3


async def test_adapter_uses_method_specific_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "supabase_url", "https://crm.example.test")
    monkeypatch.setattr(settings, "supabase_service_role_key", SecretStr("synthetic-secret"))
    monkeypatch.setattr(settings, "tool_gateway_read_timeout_seconds", 1.25)
    monkeypatch.setattr(settings, "tool_gateway_write_timeout_seconds", 4.5)
    adapter = crm_adapter_from_settings()
    assert isinstance(adapter, SupabaseCrmAdapter)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[{"id": "task-a"}])

    adapter.transport = httpx.MockTransport(handler)
    await adapter.get_customer_by_id(org_id="org-a", customer_id="cust-a")
    await adapter.complete_task(org_id="org-a", task_id="task-a")
    assert seen[0].extensions["timeout"] == dict.fromkeys(
        ["connect", "pool", "read", "write"], 1.25
    )
    assert seen[1].extensions["timeout"] == dict.fromkeys(["connect", "pool", "read", "write"], 4.5)


@pytest.mark.integration
async def test_concurrent_and_sequential_requests_do_not_share_mutation_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutation_entered = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH":
            mutation_entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(settings, "tool_gateway_write_timeout_seconds", 0.2)
    monkeypatch.setattr(settings, "tool_gateway_read_timeout_seconds", 0.1)
    gateway = ToolGateway(_adapter(handler))
    async with _tool_gateway_database("crm-task-isolation") as factory:
        async with factory() as seed:
            await _seed_call(
                seed, writes_enabled=True, allowlist=["complete_task", "get_customer_by_phone"]
            )
            await seed.commit()

        async def write_then_read() -> None:
            async with factory() as session:
                write = await gateway.execute(
                    session,
                    _tool_request(
                        tool_name="complete_task",
                        invocation_id="write",
                        arguments={"task_id": "task-a"},
                    ),
                )
                assert write.error == "tool_execution_uncertain"
                read = await gateway.execute(session, _tool_request(invocation_id="sequential-read"))
                assert read.error == "tool_timeout"
                assert read.result is not None and not read.result.get("uncertain")

        writer = asyncio.create_task(write_then_read())
        try:
            await asyncio.wait_for(mutation_entered.wait(), 2)
            async with factory() as reader_session:
                read = await gateway.execute(
                    reader_session, _tool_request(invocation_id="concurrent-read")
                )
            assert read.error == "tool_timeout"
            assert read.result is not None and not read.result.get("uncertain")
        finally:
            await asyncio.wait_for(writer, 2)


async def test_external_cancellation_propagates_and_reserved_replay_never_dispatches(
    db_session: AsyncSession,
) -> None:
    mutation_entered = asyncio.Event()
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        mutation_entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    await _seed_call(db_session, writes_enabled=True, allowlist=["complete_task"])
    await db_session.commit()
    factory = async_sessionmaker(db_session.bind, expire_on_commit=False)
    adapter = _adapter(handler)
    request = _tool_request(tool_name="complete_task", arguments={"task_id": "task-a"})

    async def dispatch() -> None:
        async with factory() as session:
            await ToolGateway(adapter).execute(session, request)

    task = asyncio.create_task(dispatch())
    try:
        await asyncio.wait_for(mutation_entered.wait(), 2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    async with factory() as session:
        response = await ToolGateway(adapter).execute(session, request)
        log = await session.get(CallToolLog, response.audit_id)
        assert log is not None and log.outcome == "reserved"
    assert response.error == "tool_execution_uncertain"
    assert response.idempotent_replay is True
    assert len(requests) == 1


@pytest.mark.parametrize("stage", ["preflight", "mutation"])
async def test_unexpected_error_is_uncertain_only_after_mutation_entry(
    db_session: AsyncSession,
    stage: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and stage == "mutation":
            return httpx.Response(200, json=[{"id": "cust-a", "org_id": "org-a"}])
        raise RuntimeError("synthetic private implementation failure")

    await _seed_call(db_session, writes_enabled=True)
    response = await ToolGateway(_adapter(handler)).execute(
        db_session, _tool_request(tool_name="create_task", arguments={"title": "Call back"})
    )
    assert response.result is not None
    assert response.result["error"] == (
        "tool_execution_uncertain" if stage == "mutation" else "tool_execution_failed"
    )
    assert "private" not in str(response.result)


@asynccontextmanager
async def _delayed_http_crm() -> AsyncIterator[tuple[str, list[bytes]]]:
    """Local HTTP peer applies a PATCH, then withholds its response until cleanup."""
    received: list[bytes] = []
    handlers: set[asyncio.Task[None]] = set()
    release = asyncio.Event()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            length = next(
                int(line.split(b":", 1)[1])
                for line in headers.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            body = await asyncio.wait_for(reader.readexactly(length), 5)
            assert headers.startswith(b"PATCH /rest/v1/action_items?")
            assert b"org_id=eq.org-a" in headers
            received.append(body)
            await release.wait()
        finally:
            writer.close()
            await writer.wait_closed()

    def connected(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handlers.add(asyncio.create_task(serve(reader, writer)))

    server = await asyncio.start_server(connected, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}", received
    finally:
        server.close()
        release.set()
        await asyncio.gather(*handlers)
        await server.wait_closed()


@pytest.mark.integration
async def test_real_http_timeout_persists_uncertainty_in_postgres() -> None:
    async with _tool_gateway_database("crm-http-uncertainty") as sessions:
        async with sessions() as seed:
            await _seed_call(seed, writes_enabled=True, allowlist=["complete_task"])
            await seed.commit()
        async with _delayed_http_crm() as (url, received):
            adapter = SupabaseCrmAdapter(
                supabase_url=url,
                service_role_key="synthetic-secret",
                timeout_seconds=1,
                write_timeout_seconds=0.05,
                allow_unsafe_test_url=True,
            )
            request = _tool_request(tool_name="complete_task", arguments={"task_id": "task-a"})
            async with sessions() as first_session:
                first = await ToolGateway(adapter).execute(first_session, request)
            assert received == [b'{"status":"completed"}']
            assert first.error == "tool_execution_uncertain"
            async with sessions() as observer:
                log = await observer.get(CallToolLog, first.audit_id)
                assert log is not None and log.outcome == "failure"
                assert log.result is not None and log.result["uncertain"] is True
            async with sessions() as second_session:
                replay = await ToolGateway(adapter).execute(second_session, request)
            assert replay.idempotent_replay is True
            assert replay.error == "tool_execution_uncertain"
            assert len(received) == 1
