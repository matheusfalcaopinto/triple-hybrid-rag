"""Media admission and connected signaling follow current durable ownership."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import Mock

import pytest
import pytest_asyncio
from fastapi import HTTPException, WebSocket
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.api.routers import calls
from control_plane.config import settings
from control_plane.db.models.call import Call, HandoffRequest, OperatorSession
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import ControlPlaneSession
from control_plane.events.tickets import handoff_media_tickets
from control_plane.schemas.call import HandoffClaimRequest, HandoffDeclineRequest
from tests.test_tool_gateway_postgres import _tool_gateway_database

HANDOFF_ID = "hof_media_auth"
MEDIA_ID = "media_auth"
OPERATOR_ID = "operator_media_auth"
ESTABLISHMENT_ID = "est_media_auth"
OPERATOR_SESSION_ID = "ops_media_auth"


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def media_sessions(
    request: pytest.FixtureRequest, test_engine: AsyncEngine,
) -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    if request.param == "postgres":
        async with _tool_gateway_database("handoff-media") as sessions:
            yield async_sessionmaker(
                sessions.kw["bind"], class_=ControlPlaneSession, expire_on_commit=False,
            )
    else:
        yield async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)


@pytest.fixture(autouse=True)
def media_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "call_engine_base_url", "https://engine.example")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "inert-engine-token")
    monkeypatch.setattr(handoff_media_tickets, "_tickets", {})


async def _seed(sessions: async_sessionmaker[ControlPlaneSession]) -> User:
    async with sessions() as session:
        session.add(Establishment(id=ESTABLISHMENT_ID, name="Media authorization"))
        await session.flush()
        operator = User(
            id=OPERATOR_ID, email="media-auth@example.com", display_name="Operator",
            hashed_password="hash", is_active=True, is_superuser=False,
        )
        operator.memberships = [EstablishmentUser(
            id="member_media_auth", user_id=OPERATOR_ID,
            establishment_id=ESTABLISHMENT_ID, role="operator",
        )]
        session.add(operator)
        await session.flush()
        session.add(Call(
            id="call_media_auth", establishment_id=ESTABLISHMENT_ID,
            product_call_id="11111111-1111-4111-8111-111111111111",
            engine_call_id="22222222-2222-4222-8222-222222222222",
            provider="twilio", direction="inbound", from_e164="+15550000001",
            to_e164="+15550000002", status="in_progress",
        ))
        session.add(OperatorSession(
            id=OPERATOR_SESSION_ID, establishment_id=ESTABLISHMENT_ID,
            user_id=OPERATOR_ID, status="busy", current_handoff_id=HANDOFF_ID,
            last_seen_at=datetime.now(UTC),
        ))
        await session.flush()
        session.add(HandoffRequest(
            id=HANDOFF_ID, establishment_id=ESTABLISHMENT_ID, call_id="call_media_auth",
            assigned_operator_user_id=OPERATOR_ID, operator_session_id=OPERATOR_SESSION_ID,
            status="bridging", mode="warm_browser", fallback_mode="pstn_cold_transfer",
            idempotency_key="media-auth", engine_handoff_id="engine_media_auth",
            media_session_id=MEDIA_ID, signaling_url="/v2/handoffs/engine_media_auth/signaling",
            trace_id="trace_media_auth", expires_at=datetime.now(UTC) + timedelta(minutes=5),
        ))
        await session.commit()
        return operator


async def _change(sessions: async_sessionmaker[ControlPlaneSession], change: str) -> None:
    async with sessions() as session:
        if change in {"declined", "cancelled", "completed", "failed", "expired", "queued", "claimed"}:
            statement = update(HandoffRequest).values(status=change)
        elif change == "deadline":
            statement = update(HandoffRequest).values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
        elif change == "media":
            statement = update(HandoffRequest).values(media_session_id="replacement-media")
        elif change == "operator_work":
            statement = update(OperatorSession).values(current_handoff_id="newer-work")
        elif change == "operator_offline":
            statement = update(OperatorSession).values(status="offline")
        elif change == "operator_session":
            statement = update(HandoffRequest).values(operator_session_id=None)
        elif change == "operator_session_replaced":
            await session.execute(update(HandoffRequest).values(operator_session_id=None))
            await session.execute(delete(OperatorSession))
            session.add(OperatorSession(
                id="ops_replacement", establishment_id=ESTABLISHMENT_ID,
                user_id=OPERATOR_ID, status="busy", current_handoff_id=HANDOFF_ID,
                last_seen_at=datetime.now(UTC),
            ))
            await session.flush()
            statement = update(HandoffRequest).values(operator_session_id="ops_replacement")
        elif change == "assignment":
            statement = update(HandoffRequest).values(assigned_operator_user_id=None)
        elif change == "disabled_user":
            statement = update(User).values(is_active=False)
        elif change == "viewer":
            statement = update(EstablishmentUser).values(role="viewer")
        elif change == "membership_removed":
            await session.execute(delete(EstablishmentUser))
            await session.commit()
            return
        elif change == "call_ended":
            statement = update(Call).values(ended_at=datetime.now(UTC))
        elif change == "call_final":
            statement = update(Call).values(final_status="completed")
        elif change == "call_terminal":
            statement = update(Call).values(status="completed")
        else:
            raise AssertionError(change)
        await session.execute(statement)
        await session.commit()


def _ticket() -> str:
    return handoff_media_tickets.issue(
        establishment_id=ESTABLISHMENT_ID, handoff_id=HANDOFF_ID,
        media_session_id=MEDIA_ID, operator_user_id=OPERATOR_ID,
        operator_session_id=OPERATOR_SESSION_ID,
    ).ticket


class Browser:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.closed: tuple[int, str] | None = None
        self.accepted = asyncio.Event()
        self.incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.receiver_stopped = asyncio.Event()

    async def accept(self) -> None:
        pass

    async def send_json(self, message: dict[str, Any]) -> None:
        self.sent.append(message)
        if message.get("type") == "handoff.signaling.accepted":
            self.accepted.set()

    async def send_text(self, message: str) -> None:
        self.sent.append(message)

    async def send_bytes(self, message: bytes) -> None:
        self.sent.append(message)

    async def receive(self) -> dict[str, Any]:
        try:
            return await self.incoming.get()
        finally:
            self.receiver_stopped.set()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)


class Engine:
    def __init__(self) -> None:
        self.sent: list[str | bytes] = []
        self.incoming: asyncio.Queue[str | bytes] = asyncio.Queue()
        self.closed = False
        self.receiver_stopped = asyncio.Event()

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def close(self) -> None:
        self.closed = True

    async def __aiter__(self) -> AsyncIterator[str | bytes]:
        try:
            while True:
                yield await self.incoming.get()
        finally:
            self.receiver_stopped.set()


@pytest.mark.parametrize("change", [
    "operator_work", "operator_offline", "operator_session", "call_ended", "call_final", "call_terminal",
    "disabled_user", "viewer", "membership_removed",
])
async def test_ticket_refresh_rejects_stale_ownership_and_parent_call(
    media_sessions: async_sessionmaker[ControlPlaneSession], change: str,
) -> None:
    operator = await _seed(media_sessions)
    async with media_sessions() as session:
        cached = await session.get(HandoffRequest, HANDOFF_ID)
        await session.commit()
        await _change(media_sessions, change)
        with pytest.raises(HTTPException) as caught:
            await calls.refresh_handoff_media_ticket(HANDOFF_ID, session, operator)
        assert caught.value.status_code == 409
        assert cached is not None  # Keep the stale ORM identity live during the request.


@pytest.mark.parametrize("change", [
    "declined", "cancelled", "completed", "failed", "expired", "queued", "claimed", "deadline",
    "media", "assignment", "operator_work", "operator_offline", "operator_session",
    "operator_session_replaced",
    "disabled_user", "viewer", "membership_removed", "call_ended", "call_final", "call_terminal",
])
async def test_ticket_consumption_rechecks_current_durable_authority(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    await _seed(media_sessions)
    ticket = _ticket()
    await _change(media_sessions, change)
    connect = Mock(side_effect=AssertionError("Revoked media must not connect to the engine"))
    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    browser = Browser()
    async with media_sessions() as session:
        await calls.handoff_signaling_proxy(cast(WebSocket, browser), HANDOFF_ID, session, ticket)
    assert browser.closed is not None and browser.closed[0] == 4403
    assert browser.sent == []
    connect.assert_not_called()


async def test_concurrent_claim_replay_cannot_issue_ticket_for_other_operator_work(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
) -> None:
    operator = await _seed(media_sessions)
    async with media_sessions() as session:
        cached = await session.get(HandoffRequest, HANDOFF_ID)
        assert cached is not None
        cached.status = "claimed"
        await session.commit()
        async with media_sessions() as other:
            await other.execute(update(HandoffRequest).values(status="bridging"))
            await other.execute(update(OperatorSession).values(current_handoff_id="newer-work"))
            await other.commit()
        issue = Mock(wraps=handoff_media_tickets.issue)
        monkeypatch.setattr(handoff_media_tickets, "issue", issue)
        with pytest.raises(HTTPException) as caught:
            await calls.claim_handoff(HANDOFF_ID, HandoffClaimRequest(), session, operator)
        assert caught.value.status_code == 409
        issue.assert_not_called()


@pytest.mark.parametrize("handoff_status", ["bridging", "connected"])
@pytest.mark.parametrize("role", ["operator", "admin", "superuser"])
async def test_current_owner_can_refresh_and_connect_without_holding_transaction(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    handoff_status: str, role: str,
) -> None:
    operator = await _seed(media_sessions)
    async with media_sessions() as setup:
        await setup.execute(update(HandoffRequest).values(status=handoff_status))
        if role == "superuser":
            await setup.execute(update(User).values(is_superuser=True))
            await setup.execute(delete(EstablishmentUser))
            operator.is_superuser = True
            operator.memberships = []
        else:
            await setup.execute(update(EstablishmentUser).values(role=role))
        await setup.commit()
    engine = Engine()
    browser = Browser()
    await browser.incoming.put({"type": "websocket.disconnect"})
    async with media_sessions() as session:
        response = await calls.refresh_handoff_media_ticket(HANDOFF_ID, session, operator)
        await session.commit()
        assert response.media_ticket is not None

        @asynccontextmanager
        async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
            assert not session.in_transaction()
            assert kwargs["additional_headers"]["X-Media-Session-Id"] == MEDIA_ID
            try:
                yield engine
            finally:
                await engine.close()

        monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
        await asyncio.wait_for(calls.handoff_signaling_proxy(
            cast(WebSocket, browser), HANDOFF_ID, session, response.media_ticket,
        ), timeout=2)
    assert browser.accepted.is_set()
    assert engine.closed


@pytest.mark.parametrize("change", [
    "cancelled", "operator_work", "media", "disabled_user", "viewer", "membership_removed",
    "call_ended", "deadline", "operator_session_replaced",
])
async def test_idle_signaling_revokes_after_independent_commit(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    await _seed(media_sessions)
    monkeypatch.setattr(calls, "HANDOFF_MEDIA_CHECK_INTERVAL_SECONDS", 0.01, raising=False)
    engine = Engine()
    browser = Browser()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    async with media_sessions() as session:
        task = asyncio.create_task(calls.handoff_signaling_proxy(
            cast(WebSocket, browser), HANDOFF_ID, session, _ticket(),
        ))
        try:
            await asyncio.wait_for(browser.accepted.wait(), timeout=2)
            await asyncio.wait_for(_change(media_sessions, change), timeout=2)
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert browser.closed is not None and browser.closed[0] == 4403
    assert engine.closed
    assert browser.receiver_stopped.is_set()
    assert engine.receiver_stopped.is_set()


@pytest.mark.parametrize("direction", ["browser", "engine"])
@pytest.mark.parametrize("message", ["stale signal", b"stale binary signal"])
async def test_revoked_messages_are_not_forwarded_between_idle_checks(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    direction: str, message: str | bytes,
) -> None:
    await _seed(media_sessions)
    monkeypatch.setattr(calls, "HANDOFF_MEDIA_CHECK_INTERVAL_SECONDS", 60.0)
    engine = Engine()
    browser = Browser()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    async with media_sessions() as session:
        task = asyncio.create_task(calls.handoff_signaling_proxy(
            cast(WebSocket, browser), HANDOFF_ID, session, _ticket(),
        ))
        try:
            await asyncio.wait_for(browser.accepted.wait(), timeout=2)
            await _change(media_sessions, "cancelled")
            if direction == "browser":
                await browser.incoming.put({
                    "type": "websocket.receive",
                    "bytes" if isinstance(message, bytes) else "text": message,
                })
            else:
                await engine.incoming.put(message)
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert browser.closed is not None and browser.closed[0] == 4403
    assert message not in browser.sent and message not in engine.sent
    assert engine.closed


async def test_proxy_cancellation_joins_all_forwarders(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed(media_sessions)
    engine = Engine()
    browser = Browser()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    async with media_sessions() as session:
        task = asyncio.create_task(calls.handoff_signaling_proxy(
            cast(WebSocket, browser), HANDOFF_ID, session, _ticket(),
        ))
        try:
            await asyncio.wait_for(browser.accepted.wait(), timeout=2)
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert engine.closed
    assert browser.receiver_stopped.is_set()
    assert engine.receiver_stopped.is_set()


@pytest.mark.parametrize("failure", ["exception", "timeout"])
async def test_authorization_read_failure_after_connect_fails_closed(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    await _seed(media_sessions)
    monkeypatch.setattr(calls, "HANDOFF_MEDIA_CHECK_TIMEOUT_SECONDS", 0.02)
    engine = Engine()
    browser = Browser()
    original_scalar = AsyncSession.scalar

    async def fail_read(*args: Any, **kwargs: Any) -> Any:
        if failure == "timeout":
            await asyncio.Event().wait()
        raise RuntimeError("synthetic unavailable authorization store")

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        monkeypatch.setattr(AsyncSession, "scalar", fail_read)
        try:
            yield engine
        finally:
            monkeypatch.setattr(AsyncSession, "scalar", original_scalar)
            await engine.close()

    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    async with media_sessions() as session:
        await asyncio.wait_for(calls.handoff_signaling_proxy(
            cast(WebSocket, browser), HANDOFF_ID, session, _ticket(),
        ), timeout=2)
    assert browser.closed is not None and browser.closed[0] == 1011
    assert browser.sent == [] and engine.sent == []
    assert engine.closed


@pytest.mark.parametrize("action", ["cancel", "decline"])
async def test_terminal_control_does_not_release_newer_operator_work(
    media_sessions: async_sessionmaker[ControlPlaneSession], action: str,
) -> None:
    operator = await _seed(media_sessions)
    await _change(media_sessions, "operator_work")
    async with media_sessions() as session:
        if action == "cancel":
            await calls.cancel_handoff(HANDOFF_ID, session, operator)
        else:
            await calls.decline_handoff(HANDOFF_ID, HandoffDeclineRequest(), session, operator)
    async with media_sessions() as observer:
        current = await observer.get(OperatorSession, OPERATOR_SESSION_ID)
        assert current is not None
        assert (current.status, current.current_handoff_id) == ("busy", "newer-work")
async def test_revocation_during_engine_connect_never_sends_acceptance(
    media_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed(media_sessions)
    browser = Browser()
    engine = Engine()

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[Engine]:
        await asyncio.wait_for(_change(media_sessions, "cancelled"), timeout=2)
        try:
            yield engine
        finally:
            await engine.close()

    monkeypatch.setattr(calls, "EngineSignalingConnection", connect)
    async with media_sessions() as session:
        await asyncio.wait_for(calls.handoff_signaling_proxy(
            cast(WebSocket, browser), HANDOFF_ID, session, _ticket(),
        ), timeout=3)
    assert browser.closed is not None and browser.closed[0] == 4403
    assert browser.sent == []
    assert engine.sent == []
    assert engine.closed
