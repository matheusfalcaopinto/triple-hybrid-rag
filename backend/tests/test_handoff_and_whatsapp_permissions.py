"""Handoff queue and WhatsApp outbound permission tests."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException, Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.api.routers import calls as calls_router
from control_plane.api.routers.calls import (
    cancel_handoff,
    claim_handoff,
    decline_handoff,
    get_whatsapp_call_permission,
    grant_whatsapp_call_permission,
    handoff_call,
    initiate_outbound_call,
    list_handoff_queue,
    request_whatsapp_call_permission,
    revoke_whatsapp_call_permission,
)
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, WhatsAppCallPermission
from control_plane.db.models.establishment import Establishment, EstablishmentTelephonyPolicy
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.schemas.call import (
    CallHandoffRequest,
    HandoffClaimRequest,
    HandoffDeclineRequest,
    OutboundCallRequest,
    WhatsAppCallPermissionGrantRequest,
    WhatsAppCallPermissionRequest,
    WhatsAppCallPermissionResponse,
    WhatsAppCallPermissionRevokeRequest,
)


class RecordingBroker:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.events: list[tuple[str, str, str, dict[str, object]]] = []

    async def publish(
        self,
        establishment_id: str,
        channel: str,
        event_type: str,
        data: dict[str, object],
    ) -> int:
        self.events.append((establishment_id, channel, event_type, dict(data)))
        if self.fail:
            raise RuntimeError("broker down")
        return 1


class CommitFailingControlPlaneSession(ControlPlaneSession):
    fail_commits_remaining = 1

    async def commit(self) -> None:
        if self.fail_commits_remaining:
            self.fail_commits_remaining -= 1
            await self.rollback()
            raise RuntimeError("synthetic commit failure")
        await super().commit()


class BridgeCommitFailingControlPlaneSession(ControlPlaneSession):
    commit_count = 0

    async def commit(self) -> None:
        self.commit_count += 1
        if self.commit_count == 3:
            await self.rollback()
            raise RuntimeError("synthetic bridge commit failure")
        await super().commit()


def _user(user_id: str, establishment_id: str, role: str = "operator") -> User:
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
            id=f"member_{user_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role=role,
        )
    ]
    return user


async def _tenant_call(db_session: AsyncSession, *, provider: str = "twilio") -> Call:
    db_session.add(Establishment(id="est_ops", name="Ops Tenant"))
    db_session.add(
        EstablishmentTelephonyPolicy(
            id="policy_ops",
            establishment_id="est_ops",
            handoff_e164="+15550009999",
        )
    )
    call = Call(
        id="call_ops",
        establishment_id="est_ops",
        product_call_id="11111111-1111-4111-8111-111111111111",
        engine_call_id="22222222-2222-4222-8222-222222222222",
        provider=provider,
        provider_call_sid="CAOPS",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
        status="in_progress",
    )
    db_session.add(call)
    await db_session.flush()
    return call


async def _prepare_whatsapp_permission_event_case(
    session: AsyncSession,
    *,
    operation: str,
    establishment_id: str,
    phone_e164: str,
) -> None:
    session.add(Establishment(id=establishment_id, name=f"{operation} Permission Tenant"))
    if operation in {"grant", "revoke"}:
        session.add(
            WhatsAppCallPermission(
                id=f"wap_{operation}_{establishment_id}",
                establishment_id=establishment_id,
                phone_e164=phone_e164,
                status="requested" if operation == "grant" else "granted",
                provider="meta",
                source="manual",
                requested_at=datetime.now(UTC) - timedelta(minutes=1),
                granted_at=datetime.now(UTC) - timedelta(seconds=30)
                if operation == "revoke"
                else None,
            )
        )
    await session.flush()


async def _run_whatsapp_permission_event_case(
    session: AsyncSession,
    *,
    operation: str,
    establishment_id: str,
    phone_e164: str,
    user: User,
) -> WhatsAppCallPermissionResponse:
    if operation == "request":
        return await request_whatsapp_call_permission(
            WhatsAppCallPermissionRequest(
                phone_e164=phone_e164,
                evidence={"source": "test"},
            ),
            session,
            user,
            establishment_id,
        )
    if operation == "grant":
        return await grant_whatsapp_call_permission(
            phone_e164,
            WhatsAppCallPermissionGrantRequest(
                evidence={"provider_event": "opt-in"},
                expires_at=datetime.now(UTC) + timedelta(days=1),
            ),
            session,
            user,
            establishment_id,
        )
    return await revoke_whatsapp_call_permission(
        phone_e164,
        WhatsAppCallPermissionRevokeRequest(reason="test"),
        session,
        user,
        establishment_id,
    )


@pytest.mark.asyncio
async def test_handoff_request_queue_and_claim_create_media_ticket(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    call = await _tenant_call(db_session)
    operator = _user("operator_ops", "est_ops")
    db_session.add(operator)

    first = await handoff_call(
        call.id,
        CallHandoffRequest(reason="human requested", idempotency_key="handoff-key-1"),
        db_session,
        operator,
    )
    second = await handoff_call(
        call.id,
        CallHandoffRequest(reason="human requested", idempotency_key="handoff-key-1"),
        db_session,
        operator,
    )

    assert second.handoff_id == first.handoff_id
    assert first.status == "queued"

    queue = await list_handoff_queue(db_session, operator, "est_ops")
    assert [item.handoff_id for item in queue.items] == [first.handoff_id]

    claimed = await claim_handoff(
        first.handoff_id,
        HandoffClaimRequest(),
        db_session,
        operator,
    )

    assert claimed.status == "bridging"
    assert claimed.media_session_id
    assert claimed.media_ticket
    assert claimed.signaling_url == f"/api/v1/calls/handoffs/{first.handoff_id}/signaling"
    assert claimed.media_ticket_expires_at is not None


@pytest.mark.asyncio
async def test_handoff_requested_event_publishes_only_after_successful_commit(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    session_factory = async_sessionmaker(
        test_engine,
        class_=CommitFailingControlPlaneSession,
        expire_on_commit=False,
    )

    async with session_factory() as session:
        call = await _tenant_call(session)
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            await handoff_call(
                call.id,
                CallHandoffRequest(reason="human requested", idempotency_key="failed-commit"),
                session,
                _user("operator_failed_commit", "est_ops"),
            )

    assert broker.events == []


@pytest.mark.asyncio
async def test_handoff_requested_broker_outage_does_not_fail_committed_command(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)
    call = await _tenant_call(db_session)

    response = await handoff_call(
        call.id,
        CallHandoffRequest(reason="human requested", idempotency_key="broker-outage"),
        db_session,
        _user("operator_broker_outage", "est_ops"),
    )

    assert response.status == "queued"
    assert [event[2] for event in broker.events] == ["call.handoff.requested"]


@pytest.mark.asyncio
async def test_handoff_claim_is_single_operator_and_returns_turn_credentials(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "turn_urls", "turn:turn.example.com")
    monkeypatch.setattr(settings, "turn_shared_secret", "turn-secret")
    call = await _tenant_call(db_session)
    first_operator = _user("operator_first", "est_ops")
    second_operator = _user("operator_second", "est_ops")
    db_session.add_all([first_operator, second_operator])
    queued = await handoff_call(
        call.id,
        CallHandoffRequest(reason="race", idempotency_key="handoff-key-race"),
        db_session,
        first_operator,
    )

    first_claim = await claim_handoff(
        queued.handoff_id,
        HandoffClaimRequest(),
        db_session,
        first_operator,
    )

    assert first_claim.status == "bridging"
    assert first_claim.turn
    assert first_claim.turn["urls"] == ["turn:turn.example.com"]

    with pytest.raises(HTTPException) as exc_info:
        await claim_handoff(
            queued.handoff_id,
            HandoffClaimRequest(),
            db_session,
            second_operator,
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "handoff_not_claimable"


@pytest.mark.asyncio
async def test_handoff_claimed_event_publishes_only_after_successful_commit(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)

    setup_factory = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    async with setup_factory() as setup_session:
        call = await _tenant_call(setup_session)
        queued = await handoff_call(
            call.id,
            CallHandoffRequest(reason="human requested", idempotency_key="claim-failed-setup"),
            setup_session,
            _user("operator_claim_setup", "est_ops"),
        )
    broker.events.clear()

    fail_factory = async_sessionmaker(
        test_engine,
        class_=CommitFailingControlPlaneSession,
        expire_on_commit=False,
    )
    async with fail_factory() as session:
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            await claim_handoff(
                queued.handoff_id,
                HandoffClaimRequest(),
                session,
                _user("operator_claim_failed_commit", "est_ops"),
            )

    assert broker.events == []


@pytest.mark.asyncio
async def test_same_operator_can_replay_claim_after_bridge_commit_failure(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")

    setup_factory = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    operator = _user("operator_claim_replay", "est_ops")
    async with setup_factory() as setup_session:
        call = await _tenant_call(setup_session)
        setup_session.add(operator)
        queued = await handoff_call(
            call.id,
            CallHandoffRequest(reason="human requested", idempotency_key="claim-replay"),
            setup_session,
            operator,
        )

    fail_factory = async_sessionmaker(
        test_engine,
        class_=BridgeCommitFailingControlPlaneSession,
        expire_on_commit=False,
    )
    async with fail_factory() as session:
        with pytest.raises(RuntimeError, match="synthetic bridge commit failure"):
            await claim_handoff(queued.handoff_id, HandoffClaimRequest(), session, operator)

    async with setup_factory() as verify_session:
        stored = await verify_session.get(calls_router.HandoffRequestModel, queued.handoff_id)
        assert stored is not None
        assert stored.status == "claimed"
        assert stored.assigned_operator_user_id == operator.id
        assert stored.media_session_id is None

    async with setup_factory() as replay_session:
        replay = await claim_handoff(queued.handoff_id, HandoffClaimRequest(), replay_session, operator)

    assert replay.status == "bridging"
    assert replay.media_session_id
    assert replay.media_ticket


@pytest.mark.asyncio
async def test_handoff_claimed_broker_outage_does_not_fail_committed_command(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    call = await _tenant_call(db_session)
    operator = _user("operator_claim_broker_outage", "est_ops")
    db_session.add(operator)
    queued = await handoff_call(
        call.id,
        CallHandoffRequest(reason="human requested", idempotency_key="claim-broker-outage"),
        db_session,
        operator,
    )

    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)

    response = await claim_handoff(
        queued.handoff_id,
        HandoffClaimRequest(),
        db_session,
        operator,
    )

    assert response.status == "bridging"
    assert [event[2] for event in broker.events] == ["call.handoff.claimed"]


@pytest.mark.asyncio
async def test_handoff_declined_event_publishes_only_after_successful_commit(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)

    setup_factory = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    async with setup_factory() as setup_session:
        call = await _tenant_call(setup_session)
        queued = await handoff_call(
            call.id,
            CallHandoffRequest(reason="human requested", idempotency_key="decline-failed-setup"),
            setup_session,
            _user("operator_decline_setup", "est_ops"),
        )
    broker.events.clear()

    fail_factory = async_sessionmaker(
        test_engine,
        class_=CommitFailingControlPlaneSession,
        expire_on_commit=False,
    )
    async with fail_factory() as session:
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            await decline_handoff(
                queued.handoff_id,
                HandoffDeclineRequest(reason="no capacity"),
                session,
                _user("operator_decline_failed_commit", "est_ops"),
            )

    assert broker.events == []


@pytest.mark.asyncio
async def test_handoff_declined_broker_outage_does_not_fail_committed_command(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    call = await _tenant_call(db_session)
    operator = _user("operator_decline_broker_outage", "est_ops")
    queued = await handoff_call(
        call.id,
        CallHandoffRequest(reason="human requested", idempotency_key="decline-broker-outage"),
        db_session,
        operator,
    )

    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)

    response = await decline_handoff(
        queued.handoff_id,
        HandoffDeclineRequest(reason="no capacity"),
        db_session,
        operator,
    )

    assert response.status == "declined"
    assert [event[2] for event in broker.events] == ["call.handoff.declined"]


@pytest.mark.asyncio
async def test_handoff_cancelled_event_publishes_only_after_successful_commit(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)

    setup_factory = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    async with setup_factory() as setup_session:
        call = await _tenant_call(setup_session)
        queued = await handoff_call(
            call.id,
            CallHandoffRequest(reason="human requested", idempotency_key="cancel-failed-setup"),
            setup_session,
            _user("operator_cancel_setup", "est_ops"),
        )
    broker.events.clear()

    fail_factory = async_sessionmaker(
        test_engine,
        class_=CommitFailingControlPlaneSession,
        expire_on_commit=False,
    )
    async with fail_factory() as session:
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            await cancel_handoff(
                queued.handoff_id,
                session,
                _user("operator_cancel_failed_commit", "est_ops"),
            )

    assert broker.events == []


@pytest.mark.asyncio
async def test_handoff_cancelled_broker_outage_does_not_fail_committed_command(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    call = await _tenant_call(db_session)
    operator = _user("operator_cancel_broker_outage", "est_ops")
    queued = await handoff_call(
        call.id,
        CallHandoffRequest(reason="human requested", idempotency_key="cancel-broker-outage"),
        db_session,
        operator,
    )

    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)

    response = await cancel_handoff(
        queued.handoff_id,
        db_session,
        operator,
    )

    assert response.status == "cancelled"
    assert [event[2] for event in broker.events] == ["call.handoff.cancelled"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "event_type", "expected_status"),
    [
        ("request", "whatsapp.permission.requested", "requested"),
        ("grant", "whatsapp.permission.granted", "granted"),
        ("revoke", "whatsapp.permission.revoked", "revoked"),
    ],
)
async def test_whatsapp_permission_event_publishes_only_after_successful_commit(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    event_type: str,
    expected_status: str,
) -> None:
    monkeypatch.setattr(settings, "whatsapp_permission_requests_enabled", True)
    broker = RecordingBroker()
    monkeypatch.setattr(calls_router, "event_broker", broker)
    establishment_id = f"est_whatsapp_{operation}_failed_commit"
    phone_e164 = "+15550007777"
    user = _user(f"admin_whatsapp_{operation}_failed_commit", establishment_id, role="admin")

    setup_factory = async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)
    async with setup_factory() as setup_session:
        await _prepare_whatsapp_permission_event_case(
            setup_session,
            operation=operation,
            establishment_id=establishment_id,
            phone_e164=phone_e164,
        )
        await setup_session.commit()

    fail_factory = async_sessionmaker(
        test_engine,
        class_=CommitFailingControlPlaneSession,
        expire_on_commit=False,
    )
    async with fail_factory() as session:
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            await _run_whatsapp_permission_event_case(
                session,
                operation=operation,
                establishment_id=establishment_id,
                phone_e164=phone_e164,
                user=user,
            )

    assert broker.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "event_type", "expected_status"),
    [
        ("request", "whatsapp.permission.requested", "requested"),
        ("grant", "whatsapp.permission.granted", "granted"),
        ("revoke", "whatsapp.permission.revoked", "revoked"),
    ],
)
async def test_whatsapp_permission_broker_outage_does_not_fail_committed_command(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    event_type: str,
    expected_status: str,
) -> None:
    monkeypatch.setattr(settings, "whatsapp_permission_requests_enabled", True)
    broker = RecordingBroker(fail=True)
    monkeypatch.setattr(calls_router, "event_broker", broker)
    establishment_id = f"est_whatsapp_{operation}_broker_outage"
    phone_e164 = "+15550008888"
    user = _user(f"admin_whatsapp_{operation}_broker_outage", establishment_id, role="admin")
    await _prepare_whatsapp_permission_event_case(
        db_session,
        operation=operation,
        establishment_id=establishment_id,
        phone_e164=phone_e164,
    )

    response = await _run_whatsapp_permission_event_case(
        db_session,
        operation=operation,
        establishment_id=establishment_id,
        phone_e164=phone_e164,
        user=user,
    )

    assert response.status == expected_status
    assert [event[2] for event in broker.events] == [event_type]


@pytest.mark.asyncio
async def test_whatsapp_outbound_requires_granted_permission(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "whatsapp_permission_requests_enabled", True)
    db_session.add(Establishment(id="est_whatsapp", name="WhatsApp Tenant"))
    agent = Agent(
        id="agent_whatsapp",
        establishment_id="est_whatsapp",
        name="WhatsApp Agent",
        is_active=True,
        active_version_id="version_whatsapp",
    )
    version = AgentVersion(
        id="version_whatsapp",
        agent_id="agent_whatsapp",
        name="published",
        status="published",
        prompt="Call the lead.",
        model_config={},
        tools_config={},
    )
    db_session.add_all([agent, version])
    await db_session.flush()
    operator = _user("operator_whatsapp", "est_whatsapp")
    outbound = OutboundCallRequest(
        provider="fake",
        channel="whatsapp",
        to_e164="+15550000002",
        from_e164="+15550000001",
        agent_id="agent_whatsapp",
        agent_version_id="version_whatsapp",
        idempotency_key="whatsapp-call-key",
    )

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(outbound, db_session, operator, Response(), "est_whatsapp")

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "whatsapp_call_permission_required"

    await request_whatsapp_call_permission(
        WhatsAppCallPermissionRequest(
            phone_e164="+15550000002",
            provider="fake",
            evidence={"source": "test"},
        ),
        db_session,
        operator,
        "est_whatsapp",
    )
    await grant_whatsapp_call_permission(
        "+15550000002",
        WhatsAppCallPermissionGrantRequest(
            provider="fake",
            evidence={"provider_event": "opt-in"},
            expires_at=datetime.now(UTC) + timedelta(days=1),
        ),
        db_session,
        _user("admin_whatsapp", "est_whatsapp", role="admin"),
        "est_whatsapp",
    )

    response = await initiate_outbound_call(
        outbound,
        db_session,
        operator,
        Response(),
        "est_whatsapp",
    )

    assert response.provider == "fake"
    assert response.channel == "whatsapp"
    assert response.outbound_dispatch_status == "dispatched"


@pytest.mark.asyncio
async def test_whatsapp_permission_request_gate_and_connected_quota(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    db_session.add(Establishment(id="est_whatsapp_quota", name="WhatsApp Quota Tenant"))
    agent = Agent(
        id="agent_whatsapp_quota",
        establishment_id="est_whatsapp_quota",
        name="WhatsApp Quota Agent",
        is_active=True,
        active_version_id="version_whatsapp_quota",
    )
    version = AgentVersion(
        id="version_whatsapp_quota",
        agent_id="agent_whatsapp_quota",
        name="published",
        status="published",
        prompt="Call the lead.",
        model_config={},
        tools_config={},
    )
    db_session.add_all([agent, version])
    await db_session.flush()
    operator = _user("operator_whatsapp_quota", "est_whatsapp_quota")

    with pytest.raises(HTTPException) as gate_exc:
        await request_whatsapp_call_permission(
            WhatsAppCallPermissionRequest(
                phone_e164="+15550000003",
                evidence={"source": "test"},
            ),
            db_session,
            operator,
            "est_whatsapp_quota",
        )
    assert gate_exc.value.status_code == 403

    monkeypatch.setattr(settings, "whatsapp_permission_requests_enabled", True)
    permission = WhatsAppCallPermission(
        id="wap_quota",
        establishment_id="est_whatsapp_quota",
        phone_e164="+15550000003",
        status="granted",
        provider="meta",
        source="provider_callback",
        requested_at=datetime.now(UTC) - timedelta(days=1),
        granted_at=datetime.now(UTC) - timedelta(hours=1),
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    db_session.add(permission)
    now = datetime.now(UTC)
    for index in range(5):
        db_session.add(
            Call(
                id=f"call_quota_{index}",
                establishment_id="est_whatsapp_quota",
                provider="meta",
                channel="whatsapp",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000003",
                status="completed",
                started_at=now - timedelta(hours=index),
            )
        )
    await db_session.flush()

    with pytest.raises(HTTPException) as quota_exc:
        await initiate_outbound_call(
            OutboundCallRequest(
                provider="meta",
                channel="whatsapp",
                to_e164="+15550000003",
                from_e164="+15550000001",
                agent_id="agent_whatsapp_quota",
                agent_version_id="version_whatsapp_quota",
                idempotency_key="whatsapp-quota-key",
            ),
            db_session,
            operator,
            Response(),
            "est_whatsapp_quota",
        )

    assert quota_exc.value.status_code == 429
    assert quota_exc.value.detail["code"] == "whatsapp_call_quota_exceeded"
    assert "next_allowed_at" in quota_exc.value.detail


@pytest.mark.asyncio
async def test_whatsapp_permission_read_and_revoke_are_provider_scoped(
    db_session: AsyncSession,
) -> None:
    db_session.add(Establishment(id="est_whatsapp_scope", name="WhatsApp Scope Tenant"))
    now = datetime.now(UTC)
    db_session.add_all(
        [
            WhatsAppCallPermission(
                id="wap_scope_meta",
                establishment_id="est_whatsapp_scope",
                phone_e164="+15550000004",
                status="granted",
                provider="meta",
                source="provider_callback",
                requested_at=now,
                granted_at=now,
            ),
            WhatsAppCallPermission(
                id="wap_scope_fake",
                establishment_id="est_whatsapp_scope",
                phone_e164="+15550000004",
                status="requested",
                provider="fake",
                source="manual",
                requested_at=now,
            ),
        ]
    )
    await db_session.flush()
    operator = _user("operator_whatsapp_scope", "est_whatsapp_scope")

    fake_permission = await get_whatsapp_call_permission(
        "+15550000004",
        db_session,
        operator,
        "est_whatsapp_scope",
        "fake",
    )
    assert fake_permission.permission_id == "wap_scope_fake"

    revoked = await revoke_whatsapp_call_permission(
        "+15550000004",
        WhatsAppCallPermissionRevokeRequest(reason="test"),
        db_session,
        operator,
        "est_whatsapp_scope",
        "fake",
    )
    assert revoked.permission_id == "wap_scope_fake"
    assert revoked.status == "revoked"

    meta_permission = await get_whatsapp_call_permission(
        "+15550000004",
        db_session,
        operator,
        "est_whatsapp_scope",
        "meta",
    )
    assert meta_permission.permission_id == "wap_scope_meta"
    assert meta_permission.status == "granted"
