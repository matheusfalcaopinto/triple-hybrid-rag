"""Durable handoff fallback tests."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers import calls
from control_plane.api.routers.calls import refresh_handoff_media_ticket
from control_plane.db.models.call import Call, CallEvent, HandoffRequest
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.events.broker import EventBroker
from control_plane.schemas.call import HandoffQueueItem
from control_plane.services import handoff_fallback_service as fallback_module
from control_plane.services.call_engine import (
    CallEngineClient,
    HandoffCallCommand,
    HandoffCommandResult,
)
from control_plane.services.crm_adapter import CrmAdapter, CrmAdapterError, SupabaseCrmAdapter
from control_plane.services.handoff_fallback_service import handoff_fallback_service


class FakeEngine:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.commands: list[HandoffCallCommand] = []

    async def handoff_call(
        self,
        command: HandoffCallCommand,
        *,
        idempotency_key: str,
    ) -> HandoffCommandResult:
        self.commands.append(command)
        if self.fail:
            raise RuntimeError("provider unavailable")
        return HandoffCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=command.engine_call_id,
            status="handoff",
            handoff_e164=command.handoff_e164,
            trace_id=command.trace_id,
        )


class AbortAfterFirstTransfer(BaseException):
    """Simulate a worker crash after an earlier fallback already used external I/O."""


class AbortOnSecondEngine(FakeEngine):
    async def handoff_call(
        self,
        command: HandoffCallCommand,
        *,
        idempotency_key: str,
    ) -> HandoffCommandResult:
        if self.commands:
            raise AbortAfterFirstTransfer()
        return await super().handoff_call(command, idempotency_key=idempotency_key)


class FakeCrm:
    def __init__(self, *, fail_task_uncertain: bool = False) -> None:
        self.fail_task_uncertain = fail_task_uncertain
        self.tasks: list[tuple[str, str, Mapping[str, object]]] = []
        self.customers: dict[tuple[str, str], dict[str, object]] = {}

    async def get_customer_by_phone(self, *, org_id: str, phone: str) -> dict[str, object] | None:
        return self.customers.get((org_id, phone))

    async def create_customer(self, *, org_id: str, payload: Mapping[str, object]) -> dict[str, object]:
        phone = str(payload["phone"])
        customer: dict[str, object] = {"id": f"cust_{org_id}_{phone[-4:]}", "phone": phone}
        self.customers[(org_id, phone)] = customer
        return customer

    async def create_task(
        self,
        *,
        org_id: str,
        customer_id: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        self.tasks.append((org_id, customer_id, payload))
        if self.fail_task_uncertain:
            raise CrmAdapterError(
                "crm_write_uncertain",
                "CRM write completion could not be confirmed",
                uncertain=True,
            )
        return {"id": f"task_{len(self.tasks)}"}


class FailingBroker:
    async def publish(
        self,
        _establishment_id: str,
        _channel: str,
        _event_type: str,
        _data: dict[str, Any],
    ) -> int:
        raise RuntimeError("redis unavailable with token secret-from-payload")


def _engine(fake: FakeEngine | None = None) -> CallEngineClient:
    return cast(CallEngineClient, fake or FakeEngine())


def _crm(fake: FakeCrm) -> CrmAdapter:
    return cast(CrmAdapter, fake)


def _user(user_id: str, establishment_id: str) -> User:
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
            id=f"mem_{user_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role="operator",
        )
    ]
    return user


async def _seed_call_and_handoff(
    session: AsyncSession,
    *,
    establishment_id: str = "est_fallback",
    call_id: str = "call_fallback",
    handoff_id: str = "hof_fallback",
    channel: str = "pstn",
    direction: str = "inbound",
    status: str = "queued",
    fallback_status: str = "pending",
    product_call_id: str = "11111111-1111-4111-8111-111111111111",
    engine_call_id: str = "22222222-2222-4222-8222-222222222222",
    provider_call_sid: str = "CA111111111111",
) -> HandoffRequest:
    session.add(Establishment(id=establishment_id, name=establishment_id))
    call = Call(
        id=call_id,
        establishment_id=establishment_id,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider="twilio" if channel == "pstn" else "meta",
        channel=channel,
        provider_call_sid=provider_call_sid,
        direction=direction,
        from_e164="+15550001001",
        to_e164="+15550001002",
        status="in_progress",
    )
    handoff = HandoffRequest(
        id=handoff_id,
        establishment_id=establishment_id,
        call_id=call_id,
        requested_by_user_id=None,
        idempotency_key=f"idem_{handoff_id}",
        status=status,
        mode="warm_browser",
        fallback_mode="crm_callback_task" if channel == "whatsapp" else "pstn_cold_transfer",
        handoff_e164="+15550009999",
        reason="timeout",
        trace_id=f"trace_{handoff_id}",
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
        fallback_status=fallback_status,
        fallback_next_attempt_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    session.add_all([call, handoff])
    await session.flush()
    return handoff


@pytest.mark.asyncio
async def test_expired_pstn_handoff_executes_cold_transfer_once(db_session: AsyncSession) -> None:
    handoff = await _seed_call_and_handoff(db_session)
    engine = FakeEngine()

    first = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(engine),
    )
    second = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_b",
        engine_client=_engine(engine),
    )

    assert first == 1
    assert second == 0
    assert len(engine.commands) == 1
    assert handoff.fallback_status == "succeeded"
    assert handoff.status == "completed"
    assert handoff.fallback_result == {
        "kind": "pstn_cold_transfer",
        "handoff_e164": "+15550009999",
        "engine_call_id": "22222222-2222-4222-8222-222222222222",
    }


@pytest.mark.asyncio
async def test_completed_fallback_survives_later_batch_abort(db_session: AsyncSession) -> None:
    first = await _seed_call_and_handoff(
        db_session,
        establishment_id="est_batch_commit",
        call_id="call_batch_commit_first",
        handoff_id="hof_batch_commit_first",
    )
    await _seed_call_and_handoff(
        db_session,
        establishment_id="est_batch_commit_second",
        call_id="call_batch_commit_second",
        handoff_id="hof_batch_commit_second",
        product_call_id="33333333-3333-4333-8333-333333333333",
        engine_call_id="44444444-4444-4444-8444-444444444444",
        provider_call_sid="CA222222222222",
    )
    engine = AbortOnSecondEngine()

    with pytest.raises(AbortAfterFirstTransfer):
        await handoff_fallback_service.process_due_fallbacks(
            db_session,
            worker_id="worker_a",
            engine_client=_engine(engine),
        )
    await db_session.rollback()

    stored = await db_session.scalar(select(HandoffRequest).where(HandoffRequest.id == first.id))
    assert stored is not None
    assert stored.fallback_status == "succeeded"
    assert stored.status == "completed"
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_expired_running_fallback_becomes_uncertain_without_new_attempt(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("control_plane.services.handoff_fallback_service._max_attempts", lambda: 1)
    handoff = await _seed_call_and_handoff(
        db_session,
        fallback_status="running",
    )
    handoff.fallback_attempts = 1
    handoff.lease_owner = "dead_worker"
    handoff.locked_until = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.flush()
    engine = FakeEngine()

    processed = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_b",
        engine_client=_engine(engine),
    )

    assert processed == 1
    assert engine.commands == []
    assert handoff.fallback_attempts == 1
    assert handoff.fallback_status == "failed"
    assert handoff.fallback_result is not None
    assert handoff.fallback_result["uncertain"] is True


@pytest.mark.asyncio
async def test_fallback_event_publishes_only_after_explicit_commit(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = EventBroker()
    monkeypatch.setattr(fallback_module, "event_broker", broker)
    queue = await broker.subscribe("est_fallback", "calls")
    await _seed_call_and_handoff(db_session)

    processed = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(),
    )

    assert processed == 1

    event = await asyncio.wait_for(queue.get(), timeout=1)
    assert event["type"] == "call.handoff.fallback.succeeded"
    assert event["data"]["call_id"] == "call_fallback"


@pytest.mark.asyncio
async def test_rollback_discards_queued_fallback_event(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = EventBroker()
    monkeypatch.setattr(fallback_module, "event_broker", broker)
    queue = await broker.subscribe("est_fallback", "calls")
    handoff = await _seed_call_and_handoff(db_session)

    await handoff_fallback_service.schedule_fallback(
        db_session,
        handoff,
        reason="operator_timeout",
    )
    await db_session.rollback()
    await db_session.commit()

    assert queue.empty()


@pytest.mark.asyncio
async def test_postcommit_broker_failure_does_not_fail_committed_fallback(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(fallback_module, "event_broker", FailingBroker())
    handoff = await _seed_call_and_handoff(db_session)

    processed = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(),
    )

    assert processed == 1
    assert handoff.fallback_status == "succeeded"

    with caplog.at_level(logging.WARNING):
        await db_session.commit()

    assert handoff.fallback_status == "succeeded"
    assert "Post-commit callback failed: RuntimeError" in caplog.text
    assert "secret-from-payload" not in caplog.text


@pytest.mark.asyncio
async def test_provider_failure_retries_then_marks_observable_failure(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("control_plane.services.handoff_fallback_service._max_attempts", lambda: 1)
    handoff = await _seed_call_and_handoff(db_session)

    processed = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(FakeEngine(fail=True)),
    )

    assert processed == 1
    assert handoff.fallback_status == "failed"
    assert handoff.status == "fallback_failed"
    assert handoff.fallback_completed_at is not None


@pytest.mark.asyncio
async def test_whatsapp_fallback_creates_crm_task_and_never_calls_pstn(
    db_session: AsyncSession,
) -> None:
    handoff = await _seed_call_and_handoff(
        db_session,
        establishment_id="est_whatsapp_fb",
        call_id="call_whatsapp_fb",
        handoff_id="hof_whatsapp_fb",
        channel="whatsapp",
    )
    db_session.add(
        EstablishmentCrmBinding(
            id="crm_binding_fb",
            establishment_id="est_whatsapp_fb",
            provider="supabase",
            external_account_id="org_whatsapp_fb",
            selection_source="manual",
            is_active=True,
        )
    )
    await db_session.flush()
    engine = FakeEngine()
    crm = FakeCrm()

    processed = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(engine),
        crm_adapter=_crm(crm),
    )

    assert processed == 1
    assert engine.commands == []
    assert handoff.fallback_status == "succeeded"
    assert crm.tasks[0][0] == "org_whatsapp_fb"
    assert crm.tasks[0][2]["idempotency_key"] == "handoff-fallback:hof_whatsapp_fb:attempt:1"


@pytest.mark.parametrize("direction", ["inbound", "outbound"])
@pytest.mark.parametrize("customer_exists", [False, True])
async def test_whatsapp_fallback_uses_customer_endpoint_and_crm_schema(
    db_session: AsyncSession,
    direction: str,
    customer_exists: bool,
) -> None:
    handoff = await _seed_call_and_handoff(
        db_session, channel="whatsapp", direction=direction
    )
    db_session.add(
        EstablishmentCrmBinding(
            id="crm_callback_contract",
            establishment_id=handoff.establishment_id,
            provider="supabase",
            external_account_id="org-callback",
            selection_source="manual",
            is_active=True,
        )
    )
    await db_session.flush()
    expected_phone = "+15550001001" if direction == "inbound" else "+15550001002"
    customer = {"id": "customer-callback", "phone": expected_phone, "org_id": "org-callback"}
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/rest/v1/customers":
            if request.method == "GET":
                return httpx.Response(200, json=[customer] if customer_exists else [])
            if request.method == "POST":
                if "source" in json.loads(request.content):
                    return httpx.Response(400, json={"code": "PGRST204"})
                return httpx.Response(201, json=[customer])
        if request.url.path == "/rest/v1/action_items":
            if request.method == "GET":
                return httpx.Response(200, json=[])
            if request.method == "POST":
                return httpx.Response(201, json=[{"id": "task-callback"}])
        raise AssertionError(f"unexpected CRM request: {request.method} {request.url.path}")

    adapter = SupabaseCrmAdapter(
        supabase_url="https://crm.example.test",
        service_role_key="synthetic-secret",
        transport=httpx.MockTransport(handler),
    )
    engine = FakeEngine()
    first = await handoff_fallback_service.process_due_fallbacks(
        db_session, worker_id="worker_a", engine_client=_engine(engine), crm_adapter=adapter
    )
    first_request_count = len(requests)
    second = await handoff_fallback_service.process_due_fallbacks(
        db_session, worker_id="worker_b", engine_client=_engine(engine), crm_adapter=adapter
    )

    assert first == 1
    assert second == 0
    assert len(requests) == first_request_count
    assert engine.commands == []
    assert requests[0].url.params["org_id"] == "eq.org-callback"
    assert requests[0].url.params["phone"] == f"eq.{expected_phone}"
    customer_posts = [
        json.loads(request.content)
        for request in requests
        if request.method == "POST" and request.url.path == "/rest/v1/customers"
    ]
    assert customer_posts == (
        []
        if customer_exists
        else [{
            "org_id": "org-callback",
            "phone": expected_phone,
            "name": None,
            "status": "new",
            "lead_source": "handoff_fallback",
        }]
    )
    task_posts = [
        json.loads(request.content)
        for request in requests
        if request.method == "POST" and request.url.path == "/rest/v1/action_items"
    ]
    assert len(task_posts) == 1
    assert task_posts[0]["org_id"] == "org-callback"
    assert task_posts[0]["customer_id"] == "customer-callback"
    assert task_posts[0]["idempotency_key"] == "handoff-fallback:hof_fallback:attempt:1"
    assert handoff.fallback_status == "succeeded"
    assert handoff.fallback_attempts == 1
    assert handoff.fallback_result is not None
    assert handoff.fallback_result["task_id"] == "task-callback"
    assert handoff.fallback_next_attempt_at is None


@pytest.mark.parametrize("direction", ["", "unknown"])
async def test_whatsapp_callback_unknown_direction_makes_no_crm_request(
    db_session: AsyncSession,
    direction: str,
) -> None:
    handoff = await _seed_call_and_handoff(db_session, channel="whatsapp")
    db_session.add(
        EstablishmentCrmBinding(
            id="crm_callback_unknown_direction",
            establishment_id=handoff.establishment_id,
            provider="supabase",
            external_account_id="org-callback",
            selection_source="manual",
            is_active=True,
        )
    )
    await db_session.flush()
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[{"id": "unexpected-customer-or-task"}])

    adapter = SupabaseCrmAdapter(
        supabase_url="https://crm.example.test",
        service_role_key="synthetic-secret",
        transport=httpx.MockTransport(handler),
    )
    # Exercise the boundary defensively without persisting an invalid enum.
    call = Call(direction=direction, from_e164="+15550001001", to_e164="+15550001002")
    with pytest.raises(CrmAdapterError) as exc:
        await handoff_fallback_service._create_crm_callback(
            db_session, handoff, call, crm_adapter=adapter
        )

    assert exc.value.code == "customer_identifier_required"
    assert exc.value.uncertain is False
    assert requests == []


@pytest.mark.asyncio
async def test_uncertain_whatsapp_crm_task_write_stops_without_retrying(
    db_session: AsyncSession,
) -> None:
    handoff = await _seed_call_and_handoff(
        db_session,
        establishment_id="est_whatsapp_uncertain_fb",
        call_id="call_whatsapp_uncertain_fb",
        handoff_id="hof_whatsapp_uncertain_fb",
        channel="whatsapp",
    )
    db_session.add(
        EstablishmentCrmBinding(
            id="crm_binding_uncertain_fb",
            establishment_id="est_whatsapp_uncertain_fb",
            provider="supabase",
            external_account_id="org_whatsapp_uncertain_fb",
            selection_source="manual",
            is_active=True,
        )
    )
    await db_session.flush()
    crm = FakeCrm(fail_task_uncertain=True)

    first = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(),
        crm_adapter=_crm(crm),
    )
    second = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_b",
        engine_client=_engine(),
        crm_adapter=_crm(crm),
    )

    assert first == 1
    assert second == 0
    assert len(crm.tasks) == 1
    assert crm.tasks[0][2]["idempotency_key"] == "handoff-fallback:hof_whatsapp_uncertain_fb:attempt:1"
    assert handoff.fallback_status == "failed"
    assert handoff.status == "fallback_failed"
    assert handoff.fallback_next_attempt_at is None
    assert handoff.fallback_completed_at is not None
    assert handoff.fallback_result == {
        "error": "crm_write_uncertain",
        "message": "CRM write completion could not be confirmed",
        "retry": False,
        "uncertain": True,
    }
    event = await db_session.scalar(
        select(CallEvent).where(
            CallEvent.call_id == "call_whatsapp_uncertain_fb",
            CallEvent.event_type == "call.handoff.fallback.failed",
        )
    )
    assert event is not None
    assert event.payload is not None
    assert event.payload["retry"] is False
    assert event.payload["uncertain"] is True


@pytest.mark.asyncio
async def test_supabase_lost_post_and_failed_readback_stops_without_second_process(
    db_session: AsyncSession,
) -> None:
    handoff = await _seed_call_and_handoff(
        db_session,
        establishment_id="est_whatsapp_supabase_uncertain_fb",
        call_id="call_whatsapp_supabase_uncertain_fb",
        handoff_id="hof_whatsapp_supabase_uncertain_fb",
        channel="whatsapp",
    )
    db_session.add(
        EstablishmentCrmBinding(
            id="crm_binding_supabase_uncertain_fb",
            establishment_id="est_whatsapp_supabase_uncertain_fb",
            provider="supabase",
            external_account_id="org_whatsapp_supabase_uncertain_fb",
            selection_source="manual",
            is_active=True,
        )
    )
    await db_session.flush()
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/customers"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "cust_whatsapp_supabase_uncertain",
                        "org_id": "org_whatsapp_supabase_uncertain_fb",
                    }
                ],
            )
        if request.method == "POST" and request.url.path.endswith("/action_items"):
            raise httpx.ReadTimeout("lost task response", request=request)
        if request.method == "GET" and request.url.path.endswith("/action_items"):
            raise httpx.ConnectTimeout("readback failed", request=request)
        raise AssertionError(f"unexpected CRM request: {request.method} {request.url}")

    adapter = SupabaseCrmAdapter(
        supabase_url="https://crm.example.test",
        service_role_key="synthetic-secret",
        transport=httpx.MockTransport(handler),
    )

    first = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(),
        crm_adapter=adapter,
    )
    second = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_b",
        engine_client=_engine(),
        crm_adapter=adapter,
    )

    assert first == 1
    assert second == 0
    assert [request.method for request in requests] == ["GET", "POST", "GET"]
    assert handoff.fallback_attempts == 1
    assert handoff.fallback_status == "failed"
    assert handoff.status == "fallback_failed"
    assert handoff.fallback_next_attempt_at is None
    assert handoff.fallback_completed_at is not None
    assert handoff.fallback_result == {
        "error": "crm_write_uncertain",
        "message": "CRM write completion could not be confirmed",
        "retry": False,
        "uncertain": True,
    }
    event = await db_session.scalar(
        select(CallEvent).where(
            CallEvent.call_id == "call_whatsapp_supabase_uncertain_fb",
            CallEvent.event_type == "call.handoff.fallback.failed",
        )
    )
    assert event is not None
    assert event.payload is not None
    assert event.payload["retry"] is False
    assert event.payload["uncertain"] is True


@pytest.mark.asyncio
async def test_definite_whatsapp_crm_configuration_failure_remains_retryable(
    db_session: AsyncSession,
) -> None:
    handoff = await _seed_call_and_handoff(
        db_session,
        establishment_id="est_whatsapp_definite_fb",
        call_id="call_whatsapp_definite_fb",
        handoff_id="hof_whatsapp_definite_fb",
        channel="whatsapp",
    )

    processed = await handoff_fallback_service.process_due_fallbacks(
        db_session,
        worker_id="worker_a",
        engine_client=_engine(),
        crm_adapter=_crm(FakeCrm()),
    )

    assert processed == 1
    assert handoff.fallback_status == "retry"
    assert handoff.status == "queued"
    assert handoff.fallback_next_attempt_at is not None
    assert handoff.fallback_completed_at is None
    assert handoff.fallback_result == {
        "error": "crm_unconfigured",
        "message": "active CRM binding is not configured",
        "retry": True,
    }


@pytest.mark.asyncio
async def test_refresh_media_ticket_is_assigned_operator_scoped(db_session: AsyncSession) -> None:
    handoff = await _seed_call_and_handoff(
        db_session,
        status="bridging",
        fallback_status="pending",
    )
    handoff.assigned_operator_user_id = "operator_fb"
    handoff.media_session_id = "media_fb"
    handoff.expires_at = datetime.now(UTC) + timedelta(minutes=1)
    user = _user("operator_fb", "est_fallback")
    db_session.add(user)
    operator_session = await calls._resolve_operator_session_for_claim(
        db_session, user=user, establishment_id=handoff.establishment_id,
        operator_session_id=None,
    )
    operator_session.status = "busy"
    operator_session.current_handoff_id = handoff.id
    handoff.operator_session_id = operator_session.id
    await db_session.flush()

    response = await refresh_handoff_media_ticket(handoff.id, db_session, user)

    assert response.media_ticket
    assert response.media_session_id == "media_fb"
    assert response.fallback_status == "pending"


def test_handoff_queue_schema_exposes_fallback_state() -> None:
    item = HandoffQueueItem(
        handoff_id="hof",
        call_id="call",
        establishment_id="est",
        status="queued",
        mode="warm_browser",
        fallback_mode="pstn_cold_transfer",
        fallback_status="retry",
        fallback_attempts=2,
        created_at=datetime.now(UTC),
        expires_at=datetime.now(UTC),
        trace_id="trace",
    )

    assert item.fallback_status == "retry"
    assert item.fallback_attempts == 2
