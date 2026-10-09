"""Call-engine ingest routes."""

from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import require_call_engine_bearer
from control_plane.db.session import add_post_commit_callback, get_session
from control_plane.events.broker import event_broker
from control_plane.observability.metrics import metrics
from control_plane.schemas.ingest import (
    CallEngineEventBody,
    CallEngineEventEnvelope,
    CallEngineEventEnvelopeV2,
    IngestResponse,
    ReplayResponse,
)
from control_plane.services.call_service import CallEngineEventConflictError, call_service

router = APIRouter()
v2_router = APIRouter()


def _broker_establishment_id(tenant_id: str) -> UUID | str:
    """Use UUID tenant keys for SSE broker compatibility when possible."""
    try:
        return UUID(tenant_id)
    except ValueError:
        return tenant_id


@router.post("/call-events", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_call_engine_event(
    request: CallEngineEventBody,
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_call_engine_bearer)],
) -> IngestResponse:
    """Accept v1 and existing v2 senders on the compatibility endpoint."""
    return await _ingest_call_engine_event(request, session)


@v2_router.post("/call-events", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_call_engine_event_v2(
    request: CallEngineEventEnvelopeV2,
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_call_engine_bearer)],
) -> IngestResponse:
    """Accept only v2 envelopes without changing historical v1 serialization."""
    return await _ingest_call_engine_event(request, session)


async def _ingest_call_engine_event(
    request: CallEngineEventEnvelope,
    session: AsyncSession,
) -> IngestResponse:
    """Store one call-engine event and update the projection in the same transaction."""
    lag_seconds = (datetime.now(UTC) - request.occurred_at).total_seconds()
    try:
        existing_event, inserted = await call_service.store_engine_event(
            session,
            event_id=str(request.event_id),
            call_id=None,
            product_call_id=str(request.product_call_id),
            engine_call_id=str(request.engine_call_id),
            provider_call_sid=request.provider_call_sid,
            event_type=request.event_type,
            sequence=request.sequence,
            tenant_id=request.tenant_id,
            trace_id=request.trace_id,
            occurred_at=request.occurred_at,
            raw_event=request.model_dump(mode="json"),
            projection_status="stored",
        )
        if not inserted:
            metrics.record_ingest_event(request.event_type, "duplicate", lag_seconds)
            return IngestResponse(
                status="duplicate",
                event_id=existing_event.event_id,
                engine_call_id=existing_event.engine_call_id,
                projected_sequence=existing_event.sequence,
            )

        call, projected_events, projected_sequence = await call_service.project_available_engine_events(
            session,
            engine_call_id=str(request.engine_call_id),
        )
        if call:
            existing_event.call_id = call.id
        existing_event.projection_status = (
            "projected" if call and request.sequence <= call.projected_sequence else "stored"
        )
        await session.flush()
        if call:
            _enqueue_broker_event(
                session,
                establishment_id=_broker_establishment_id(request.tenant_id),
                event_type=request.event_type,
                data={
                    "call_id": call.id,
                    "product_call_id": str(request.product_call_id),
                    "engine_call_id": str(request.engine_call_id),
                    "sequence": request.sequence,
                    "projected": request.sequence <= call.projected_sequence,
                    "trace_id": request.trace_id,
                },
            )
        await session.commit()
    except CallEngineEventConflictError as exc:
        await session.rollback()
        metrics.record_ingest_event(request.event_type, "conflict", lag_seconds)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "call_engine_event_conflict", "message": str(exc)},
        ) from exc

    metrics.record_ingest_event(request.event_type, "accepted", lag_seconds)
    response_status = "accepted" if call and request.sequence <= call.projected_sequence else "stored"
    return IngestResponse(
        status=response_status,
        event_id=str(request.event_id),
        engine_call_id=str(request.engine_call_id),
        projected_sequence=projected_sequence,
        projected_events=projected_events,
    )


@router.post(
    "/call-events/{engine_call_id}/replay",
    response_model=ReplayResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def replay_call_engine_events(
    engine_call_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    _: Annotated[None, Depends(require_call_engine_bearer)],
) -> ReplayResponse:
    """Replay one call-engine inbox stream into the call projection."""
    try:
        call, replayed_events = await call_service.replay_engine_events(
            session,
            engine_call_id=engine_call_id,
        )
        _enqueue_broker_event(
            session,
            establishment_id=_broker_establishment_id(str(call.establishment_id)),
            event_type="call.replayed",
            data={
                "call_id": call.id,
                "product_call_id": call.product_call_id,
                "engine_call_id": call.engine_call_id,
                "projected_sequence": call.projected_sequence,
            },
        )
        await session.commit()
    except CallEngineEventConflictError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "call_engine_replay_conflict", "message": str(exc)},
        ) from exc

    return ReplayResponse(
        status="replayed",
        engine_call_id=engine_call_id,
        call_id=call.id,
        replayed_events=replayed_events,
        projected_sequence=call.projected_sequence,
    )


def _enqueue_broker_event(
    session: AsyncSession,
    *,
    establishment_id: UUID | str,
    event_type: str,
    data: dict[str, object],
) -> None:
    event_data = dict(data)

    async def publish_after_commit() -> None:
        await event_broker.publish(
            establishment_id=establishment_id,
            channel="calls",
            event_type=event_type,
            data=event_data,
        )

    add_post_commit_callback(session, publish_after_commit)
