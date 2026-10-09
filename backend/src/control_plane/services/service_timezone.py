"""Resolve an authorized tenant's timezone and pin it before engine dispatch."""

from datetime import UTC, datetime
from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.call import Call, CallEvent
from control_plane.db.models.establishment import Establishment
from control_plane.timezones import validate_service_timezone


def _validated_timezone(value: object) -> str:
    try:
        if not isinstance(value, str):
            raise ValueError("timezone is missing")
        return validate_service_timezone(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "invalid_service_timezone"},
        ) from exc


async def resolve_service_timezone(session: AsyncSession, establishment_id: str) -> str:
    """Caller must authorize the establishment before resolving this administrative value."""
    value = await session.scalar(select(Establishment.timezone).where(
        Establishment.id == establishment_id,
    ))
    return _validated_timezone(value)


async def pin_call_service_timezone(session: AsyncSession, call: Call, *, new_call: bool) -> str:
    """Use the first saved value on retry; persist using the existing call event store."""
    key = f"{call.id}:service_timezone"
    snapshot = await session.scalar(select(CallEvent).where(
        CallEvent.call_id == call.id,
        CallEvent.idempotency_key == key,
        CallEvent.event_type == "service_timezone_snapshot",
    ))
    if snapshot is not None:
        return _validated_timezone((snapshot.payload or {}).get("service_timezone"))
    if not new_call:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "service_timezone_snapshot_missing"},
        )
    value = await resolve_service_timezone(session, call.establishment_id)
    session.add(CallEvent(
        id=f"evt_{uuid4().hex[:12]}", call_id=call.id,
        event_type="service_timezone_snapshot", occurred_at=datetime.now(UTC),
        idempotency_key=key, payload={"service_timezone": value},
    ))
    await session.flush()
    return value
