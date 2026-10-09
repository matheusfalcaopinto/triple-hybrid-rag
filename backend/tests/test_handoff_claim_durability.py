"""Warm bridge results cannot override independently committed operator decisions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import selectinload

from control_plane.api.routers import calls
from control_plane.config import settings
from control_plane.db.models.call import Call, CallEvent, HandoffRequest, OperatorSession
from control_plane.db.models.establishment import Establishment, EstablishmentTelephonyPolicy
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.events.tickets import handoff_media_tickets
from control_plane.schemas.call import (
    CallHandoffRequest,
    HandoffClaimRequest,
    HandoffDeclineRequest,
)
from control_plane.services.call_engine import (
    CallEngineError,
    FakeCallEngineClient,
    StartWarmHandoffCommand,
    WarmHandoffResult,
)
from tests.test_tool_gateway_postgres import _tool_gateway_database


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def claim_sessions(
    request: pytest.FixtureRequest, test_engine: AsyncEngine,
) -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    if request.param == "postgres":
        async with _tool_gateway_database("handoff-claim") as sessions:
            yield async_sessionmaker(
                sessions.kw["bind"], class_=ControlPlaneSession, expire_on_commit=False,
            )
    else:
        yield async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)


@pytest.fixture(autouse=True)
def handoff_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "call_engine_mode", "fake")


async def _seed(sessions: async_sessionmaker[ControlPlaneSession]) -> tuple[str, User]:
    async with sessions() as session:
        session.add(Establishment(id="est_ops", name="Handoff durability"))
        await session.flush()
        operators = []
        for user_id in ("operator_claim", "operator_other"):
            user = User(
                id=user_id, email=f"{user_id}@example.com", hashed_password="hash",
                display_name=user_id, is_active=True, is_superuser=False,
            )
            user.memberships = [EstablishmentUser(
                id=f"member_{user_id}", user_id=user_id, establishment_id="est_ops", role="operator",
            )]
            session.add(user)
            operators.append(user)
        await session.flush()
        operator = operators[0]
        session.add(EstablishmentTelephonyPolicy(
            id="policy_ops", establishment_id="est_ops", handoff_e164="+15550009999",
        ))
        call = Call(
            id="call_ops", establishment_id="est_ops",
            product_call_id="11111111-1111-4111-8111-111111111111",
            engine_call_id="22222222-2222-4222-8222-222222222222",
            provider="twilio", provider_call_sid="CAOPS", direction="inbound",
            from_e164="+15550001001", to_e164="+15550001002", status="in_progress",
        )
        session.add(call)
        await session.flush()
        response = await calls.handoff_call(
            call.id, CallHandoffRequest(reason="durability", idempotency_key="claim-durability"),
            session, operator,
        )
        return response.handoff_id, operator


class DelayedEngine(FakeCallEngineClient):
    def __init__(self, session: ControlPlaneSession, *, fail: bool = False) -> None:
        self.session = session
        self.fail = fail
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.commands: list[StartWarmHandoffCommand] = []
        self.keys: list[str] = []
        self.open_transaction = False
        self.result: WarmHandoffResult | None = None

    async def start_warm_handoff(
        self, command: StartWarmHandoffCommand, *, idempotency_key: str,
    ) -> WarmHandoffResult:
        self.commands.append(command)
        self.keys.append(idempotency_key)
        self.open_transaction = self.session.in_transaction()
        self.entered.set()
        await self.release.wait()
        if self.fail:
            raise CallEngineError("synthetic delayed bridge failure")
        self.result = await super().start_warm_handoff(command, idempotency_key=idempotency_key)
        return self.result


@pytest.mark.parametrize("replay", [False, True], ids=["new-claim", "same-owner-replay"])
async def test_claim_cannot_steal_operator_session_work_before_dispatch(
    claim_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    replay: bool,
) -> None:
    handoff_id, operator = await _seed(claim_sessions)
    async with claim_sessions() as setup:
        handoff = await setup.get(HandoffRequest, handoff_id)
        assert handoff is not None
        operator_session = await calls._resolve_operator_session_for_claim(
            setup, user=operator, establishment_id="est_ops", operator_session_id=None,
        )
        operator_session.status = "busy"
        operator_session.current_handoff_id = "newer-operator-work"
        if replay:
            handoff.status = "claimed"
            handoff.assigned_operator_user_id = operator.id
            handoff.operator_session_id = operator_session.id
            handoff.claimed_at = operator_session.last_seen_at
            handoff.lease_owner = operator_session.id
            handoff.locked_until = handoff.expires_at
        operator_session_id = operator_session.id
        await setup.commit()
    issue_ticket = Mock(wraps=handoff_media_tickets.issue)
    monkeypatch.setattr(handoff_media_tickets, "issue", issue_ticket)
    async with claim_sessions() as session:
        engine = DelayedEngine(session)
        engine.release.set()
        monkeypatch.setattr(calls, "get_call_engine_client", lambda: engine)
        with pytest.raises(HTTPException) as caught:
            await calls.claim_handoff(handoff_id, HandoffClaimRequest(), session, operator)
        assert caught.value.status_code == 409
    assert engine.commands == []
    issue_ticket.assert_not_called()
    async with claim_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        assert handoff.status == ("claimed" if replay else "queued")
        observed_operator = await observer.get(OperatorSession, operator_session_id)
        assert observed_operator is not None
        assert (observed_operator.status, observed_operator.current_handoff_id) == (
            "busy", "newer-operator-work",
        )


@pytest.mark.parametrize("change", [
    "disabled_user", "viewer", "membership_removed", "call_ended", "call_final", "call_terminal",
])
async def test_new_claim_revalidates_after_reservation_before_engine_dispatch(
    claim_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    handoff_id, operator = await _seed(claim_sessions)

    class ChangedAfterReservationSession(ControlPlaneSession):
        commits = 0

        async def commit(self) -> None:
            await super().commit()
            self.commits += 1
            if self.commits != 1:
                return
            async with claim_sessions() as actor:
                if change == "disabled_user":
                    await actor.execute(update(User).where(User.id == operator.id).values(is_active=False))
                elif change == "viewer":
                    await actor.execute(update(EstablishmentUser).where(
                        EstablishmentUser.user_id == operator.id,
                    ).values(role="viewer"))
                elif change == "membership_removed":
                    await actor.execute(delete(EstablishmentUser).where(
                        EstablishmentUser.user_id == operator.id,
                    ))
                elif change == "call_ended":
                    await actor.execute(update(Call).values(ended_at=datetime.now(UTC)))
                elif change == "call_final":
                    await actor.execute(update(Call).values(final_status="completed"))
                else:
                    await actor.execute(update(Call).values(status="completed"))
                await actor.commit()

    changed_sessions = async_sessionmaker(
        claim_sessions.kw["bind"], class_=ChangedAfterReservationSession, expire_on_commit=False,
    )
    broker = AsyncMock()
    monkeypatch.setattr(calls, "event_broker", broker)
    issue_ticket = Mock(wraps=handoff_media_tickets.issue)
    monkeypatch.setattr(handoff_media_tickets, "issue", issue_ticket)
    async with changed_sessions() as session:
        engine = DelayedEngine(session)
        engine.release.set()
        monkeypatch.setattr(calls, "get_call_engine_client", lambda: engine)
        with pytest.raises(HTTPException) as caught:
            await calls.claim_handoff(handoff_id, HandoffClaimRequest(), session, operator)
        assert caught.value.status_code == 409
        assert isinstance(caught.value.detail, dict)
        assert caught.value.detail["code"] == "handoff_claim_lost"
    assert engine.commands == []
    issue_ticket.assert_not_called()
    broker.publish.assert_not_called()
    async with claim_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None and handoff.status == "claimed"
        assert handoff.media_session_id is None and handoff.engine_handoff_id is None
        events = (await observer.scalars(select(CallEvent).where(
            CallEvent.event_type == "call.handoff.bridge.reconciliation_required",
        ))).all()
        assert events == []


async def test_claim_is_durable_and_engine_io_has_no_product_transaction(
    claim_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
) -> None:
    handoff_id, operator = await _seed(claim_sessions)
    async with claim_sessions() as session:
        engine = DelayedEngine(session)
        monkeypatch.setattr(calls, "get_call_engine_client", lambda: engine)
        task = asyncio.create_task(calls.claim_handoff(
            handoff_id, HandoffClaimRequest(), session, operator,
        ))
        try:
            await asyncio.wait_for(engine.entered.wait(), timeout=5)
            async with claim_sessions() as observer:
                handoff = await observer.get(HandoffRequest, handoff_id)
                assert handoff is not None and handoff.status == "claimed"
                assert handoff.assigned_operator_user_id == operator.id
                operator_session = await observer.get(OperatorSession, handoff.operator_session_id)
                assert operator_session is not None
                assert (operator_session.status, operator_session.current_handoff_id) == (
                    "busy", handoff_id,
                )
            engine.release.set()
            response = await asyncio.wait_for(task, timeout=5)
            assert response.status == "bridging" and response.media_ticket
            assert engine.open_transaction is False
            assert engine.keys == [calls._stable_outbound_uuid("est_ops", handoff_id, "warm")]
        finally:
            engine.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("decision", ["decline", "cancel", "call_ended", "call_final", "call_terminal"])
@pytest.mark.parametrize("fail", [False, True], ids=["accepted", "error"])
async def test_late_bridge_cannot_overwrite_committed_terminal_decision(
    claim_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    decision: str, fail: bool,
) -> None:
    handoff_id, operator = await _seed(claim_sessions)
    broker = AsyncMock()
    monkeypatch.setattr(calls, "event_broker", broker)
    issue_ticket = Mock(wraps=handoff_media_tickets.issue)
    monkeypatch.setattr(handoff_media_tickets, "issue", issue_ticket)
    async with claim_sessions() as session:
        engine = DelayedEngine(session, fail=fail)
        monkeypatch.setattr(calls, "get_call_engine_client", lambda: engine)
        task = asyncio.create_task(calls.claim_handoff(
            handoff_id, HandoffClaimRequest(), session, operator,
        ))
        try:
            await asyncio.wait_for(engine.entered.wait(), timeout=5)
            async with claim_sessions() as actor:
                if decision == "decline":
                    await asyncio.wait_for(calls.decline_handoff(
                        handoff_id, HandoffDeclineRequest(reason="changed decision"), actor, operator,
                    ), timeout=5)
                elif decision == "cancel":
                    await asyncio.wait_for(calls.cancel_handoff(
                        handoff_id, actor, operator,
                    ), timeout=5)
                else:
                    call = await actor.get(Call, "call_ops")
                    assert call is not None
                    if decision == "call_ended":
                        call.ended_at = datetime.now(UTC)
                    elif decision == "call_final":
                        call.final_status = "completed"
                    else:
                        call.status = "completed"
                    await actor.commit()
            engine.release.set()
            with pytest.raises(HTTPException) as caught:
                await asyncio.wait_for(task, timeout=5)
            assert caught.value.status_code == 409
            assert isinstance(caught.value.detail, dict)
            assert caught.value.detail["code"] == "handoff_claim_lost"
        finally:
            engine.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async with claim_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        expected_status = {"decline": "declined", "cancel": "cancelled"}.get(decision, "claimed")
        assert handoff.status == expected_status
        assert handoff.media_session_id is None and handoff.engine_handoff_id is None
        assert handoff.signaling_url is None
        if decision in {"decline", "cancel"}:
            assert handoff.lease_owner is None and handoff.locked_until is None
        operator_session = await observer.get(OperatorSession, handoff.operator_session_id)
        assert operator_session is not None
        assert (operator_session.status, operator_session.current_handoff_id) == (
            ("available", None) if decision in {"decline", "cancel"} else ("busy", handoff_id)
        )
        observation = await observer.scalar(select(CallEvent).where(
            CallEvent.event_type == "call.handoff.bridge.reconciliation_required",
        ))
        assert observation is not None and observation.payload is not None
        assert observation.payload["idempotency_key"] == engine.keys[0]
        assert observation.payload["reconciliation_required"] is True
        assert observation.payload["outcome"] == ("error" if fail else "accepted")
        if engine.result:
            assert observation.payload["engine_handoff_id"] == engine.result.engine_handoff_id
            assert observation.payload["media_session_id"] == engine.result.media_session_id
    assert not any(event.args[2] == "call.handoff.claimed" for event in broker.publish.call_args_list)
    issue_ticket.assert_not_called()


@pytest.mark.parametrize("failed_commit", [1, 2, 3], ids=["reservation", "pre-dispatch", "result"])
async def test_commit_failure_has_no_ticket_and_replay_preserves_original_command(
    claim_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    failed_commit: int,
) -> None:
    handoff_id, operator = await _seed(claim_sessions)

    class FailingCommitSession(ControlPlaneSession):
        commits = 0

        async def commit(self) -> None:
            self.commits += 1
            if self.commits == failed_commit:
                raise RuntimeError("synthetic claim commit failure")
            await super().commit()

    failing_sessions = async_sessionmaker(
        claim_sessions.kw["bind"], class_=FailingCommitSession, expire_on_commit=False,
    )
    issue_ticket = Mock(wraps=handoff_media_tickets.issue)
    monkeypatch.setattr(handoff_media_tickets, "issue", issue_ticket)
    broker = AsyncMock()
    monkeypatch.setattr(calls, "event_broker", broker)
    async with failing_sessions() as session:
        engine = DelayedEngine(session)
        engine.release.set()
        monkeypatch.setattr(calls, "get_call_engine_client", lambda: engine)
        with pytest.raises(RuntimeError, match="synthetic claim commit failure"):
            await calls.claim_handoff(handoff_id, HandoffClaimRequest(), session, operator)
    issue_ticket.assert_not_called()
    broker.publish.assert_not_called()
    dispatched = int(failed_commit == 3)
    assert len(engine.commands) == dispatched
    assert engine.open_transaction is False

    async with claim_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        assert handoff.status == ("queued" if failed_commit == 1 else "claimed")
        assert handoff.media_session_id is None and handoff.engine_handoff_id is None
        original_claim = (handoff.claimed_at, handoff.lease_owner, handoff.locked_until)

    async with claim_sessions() as replay_session:
        engine.session = replay_session
        # Auth and route dependencies share a session in actual HTTP requests.
        # A detached fixture user hides rollback-expiration failures on replay.
        request_operator = await replay_session.scalar(
            select(User).where(User.id == operator.id).options(selectinload(User.memberships)),
        )
        assert request_operator is not None
        response = await calls.claim_handoff(
            handoff_id, HandoffClaimRequest(), replay_session, request_operator,
        )
        assert response.status == "bridging" and response.media_ticket
    issue_ticket.assert_called_once()
    assert len(engine.commands) == dispatched + 1
    assert engine.open_transaction is False
    assert engine.keys == [calls._stable_outbound_uuid("est_ops", handoff_id, "warm")] * (dispatched + 1)
    if failed_commit == 3:
        assert engine.commands[0] == engine.commands[1]
        async with claim_sessions() as observer:
            handoff = await observer.get(HandoffRequest, handoff_id)
            assert handoff is not None
            assert (handoff.claimed_at, handoff.lease_owner) == original_claim[:2]
            assert engine.result is not None
            assert handoff.media_session_id == engine.result.media_session_id


@pytest.mark.parametrize("changed_field", [
    "lease_owner", "locked_until", "claimed_at", "assigned_operator_user_id", "operator_work",
    "operator_session_id", "expires_at", "operator_status",
    "disabled_user", "viewer", "membership_removed",
])
@pytest.mark.parametrize("fail", [False, True], ids=["accepted", "error"])
async def test_late_bridge_respects_changed_claim_fingerprint_and_operator_work(
    claim_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    changed_field: str, fail: bool,
) -> None:
    handoff_id, operator = await _seed(claim_sessions)
    issue_ticket = Mock(wraps=handoff_media_tickets.issue)
    monkeypatch.setattr(handoff_media_tickets, "issue", issue_ticket)
    async with claim_sessions() as session:
        engine = DelayedEngine(session, fail=fail)
        monkeypatch.setattr(calls, "get_call_engine_client", lambda: engine)
        task = asyncio.create_task(calls.claim_handoff(
            handoff_id, HandoffClaimRequest(), session, operator,
        ))
        try:
            await asyncio.wait_for(engine.entered.wait(), timeout=5)
            async with claim_sessions() as actor:
                handoff = await actor.get(HandoffRequest, handoff_id)
                assert handoff is not None
                operator_session = await actor.get(OperatorSession, handoff.operator_session_id)
                assert operator_session is not None
                if changed_field == "lease_owner":
                    handoff.lease_owner = "replacement-owner"
                elif changed_field == "locked_until":
                    assert handoff.locked_until is not None
                    handoff.locked_until += timedelta(seconds=60)
                elif changed_field == "claimed_at":
                    assert handoff.claimed_at is not None
                    handoff.claimed_at += timedelta(seconds=1)
                elif changed_field == "assigned_operator_user_id":
                    handoff.assigned_operator_user_id = "operator_other"
                elif changed_field == "operator_work":
                    operator_session.current_handoff_id = "other-handoff"
                elif changed_field == "operator_session_id":
                    other_session = OperatorSession(
                        id="ops_other", establishment_id="est_ops", user_id="operator_other",
                        status="busy", current_handoff_id=handoff_id,
                        last_seen_at=operator_session.last_seen_at,
                    )
                    actor.add(other_session)
                    await actor.flush()
                    handoff.operator_session_id = other_session.id
                elif changed_field == "expires_at":
                    handoff.expires_at += timedelta(seconds=60)
                elif changed_field == "operator_status":
                    operator_session.status = "available"
                else:
                    changed_user = await actor.get(User, operator.id)
                    assert changed_user is not None
                    await actor.refresh(changed_user, ["memberships"])
                    if changed_field == "disabled_user":
                        changed_user.is_active = False
                    elif changed_field == "viewer":
                        changed_user.memberships[0].role = "viewer"
                    else:
                        changed_user.memberships.clear()
                expected_claim = (
                    handoff.lease_owner, handoff.locked_until, handoff.claimed_at,
                    handoff.assigned_operator_user_id, handoff.operator_session_id, handoff.expires_at,
                )
                await asyncio.wait_for(actor.commit(), timeout=5)
            engine.release.set()
            with pytest.raises(HTTPException) as caught:
                await asyncio.wait_for(task, timeout=5)
            assert caught.value.status_code == 409
            assert isinstance(caught.value.detail, dict)
            assert caught.value.detail["code"] == "handoff_claim_lost"
        finally:
            engine.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async with claim_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None and handoff.status == "claimed"
        assert handoff.media_session_id is None
        assert (
            handoff.lease_owner, handoff.locked_until, handoff.claimed_at,
            handoff.assigned_operator_user_id, handoff.operator_session_id, handoff.expires_at,
        ) == expected_claim
        operator_session = await observer.get(OperatorSession, handoff.operator_session_id)
        assert operator_session is not None
        assert operator_session.status == ("available" if changed_field == "operator_status" else "busy")
        assert operator_session.current_handoff_id == (
            "other-handoff" if changed_field == "operator_work" else handoff_id
        )
    issue_ticket.assert_not_called()
