"""Outbound dispatch acceptance reconciliation tests."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.services.call_service import CallEngineEventConflictError, call_service


async def _reserved_call(
    session: AsyncSession,
    *,
    tenant_id: str | None = None,
    status: str = "queued",
    engine_call_id: str | None = None,
    provider_call_sid: str | None = None,
) -> Call:
    tenant_id = tenant_id or str(uuid4())
    session.add(Establishment(id=tenant_id, name="Outbound Reconciliation Tenant"))
    call = Call(
        id=f"call_{uuid4().hex[:12]}",
        establishment_id=tenant_id,
        product_call_id=str(uuid4()),
        engine_call_id=engine_call_id,
        provider="fake",
        provider_call_sid=provider_call_sid,
        outbound_idempotency_key=f"idem_{uuid4().hex}",
        outbound_request_fingerprint="a" * 64,
        outbound_dispatch_status="dispatching",
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        status=status,
    )
    session.add(call)
    await session.commit()
    await session.refresh(call)
    return call


@pytest.mark.asyncio
async def test_accepted_response_cannot_regress_terminal_call(
    db_session: AsyncSession,
) -> None:
    call = await _reserved_call(
        db_session,
        status="completed",
        engine_call_id="engine-terminal",
        provider_call_sid="CAterminal",
    )
    dispatched_at = datetime.now(UTC)

    reconciled = await call_service.mark_outbound_dispatch_accepted(
        db_session,
        call,
        engine_call_id="engine-terminal",
        provider="fake",
        provider_call_sid="CAterminal",
        engine_status="dialing",
        dispatched_at=dispatched_at,
    )

    assert reconciled.status == "completed"
    assert reconciled.outbound_dispatch_status == "dispatched"
    assert reconciled.outbound_dispatch_error is None
    assert reconciled.outbound_dispatched_at == dispatched_at


@pytest.mark.asyncio
async def test_accepted_response_cannot_regress_newer_nonterminal_call(
    db_session: AsyncSession,
) -> None:
    call = await _reserved_call(db_session, status="in_progress", engine_call_id="engine-active")

    reconciled = await call_service.mark_outbound_dispatch_accepted(
        db_session,
        call,
        engine_call_id="engine-active",
        provider="fake",
        provider_call_sid="CAactive",
        engine_status="created",
        dispatched_at=datetime.now(UTC),
    )

    assert reconciled.status == "in_progress"
    assert reconciled.provider_call_sid == "CAactive"
    assert reconciled.outbound_dispatch_status == "dispatched"


@pytest.mark.asyncio
async def test_accepted_response_can_advance_older_nonterminal_call(
    db_session: AsyncSession,
) -> None:
    call = await _reserved_call(db_session, status="queued")

    reconciled = await call_service.mark_outbound_dispatch_accepted(
        db_session,
        call,
        engine_call_id="engine-answered",
        provider="fake",
        provider_call_sid="CAanswered",
        engine_status="in_progress",
        dispatched_at=datetime.now(UTC),
    )

    assert reconciled.status == "in_progress"
    assert reconciled.engine_call_id == "engine-answered"
    assert reconciled.provider_call_sid == "CAanswered"


@pytest.mark.asyncio
async def test_duplicate_accepted_response_preserves_existing_provider_sid(
    db_session: AsyncSession,
) -> None:
    original_dispatched_at = datetime.now(UTC) - timedelta(seconds=30)
    call = await _reserved_call(
        db_session,
        status="ringing",
        engine_call_id="engine-repeat",
        provider_call_sid="CArepeat",
    )
    call.outbound_dispatch_status = "dispatched"
    call.outbound_dispatched_at = original_dispatched_at
    await db_session.commit()
    await db_session.refresh(call)
    persisted_dispatched_at = call.outbound_dispatched_at

    reconciled = await call_service.mark_outbound_dispatch_accepted(
        db_session,
        call,
        engine_call_id="engine-repeat",
        provider="fake",
        provider_call_sid=None,
        engine_status="dialing",
        dispatched_at=datetime.now(UTC),
    )

    assert reconciled.status == "ringing"
    assert reconciled.provider_call_sid == "CArepeat"
    assert reconciled.outbound_dispatch_status == "dispatched"
    assert reconciled.outbound_dispatched_at == persisted_dispatched_at


@pytest.mark.asyncio
async def test_accepted_response_rejects_engine_identity_mismatch(
    db_session: AsyncSession,
) -> None:
    call = await _reserved_call(db_session, engine_call_id="engine-original")

    with pytest.raises(CallEngineEventConflictError):
        await call_service.mark_outbound_dispatch_accepted(
            db_session,
            call,
            engine_call_id="engine-other",
            provider="fake",
            provider_call_sid=None,
            engine_status="dialing",
            dispatched_at=datetime.now(UTC),
        )


@pytest.mark.asyncio
async def test_accepted_response_rejects_provider_sid_mismatch(
    db_session: AsyncSession,
) -> None:
    call = await _reserved_call(
        db_session,
        engine_call_id="engine-provider",
        provider_call_sid="CAoriginal",
    )

    with pytest.raises(CallEngineEventConflictError):
        await call_service.mark_outbound_dispatch_accepted(
            db_session,
            call,
            engine_call_id="engine-provider",
            provider="fake",
            provider_call_sid="CAother",
            engine_status="dialing",
            dispatched_at=datetime.now(UTC),
        )
