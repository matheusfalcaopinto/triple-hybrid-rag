"""Tenant-scoped external product API routes."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.api_key import require_api_key_scope
from control_plane.db.models.call import Call
from control_plane.db.session import get_session
from control_plane.schemas.call import (
    CallArtifactStatuses,
    CallResponse,
    CallsListResponse,
    SentimentInfo,
)
from control_plane.services.api_key_service import AuthenticatedApiKey
from control_plane.services.call_service import call_service
from control_plane.services.report_service import report_service

router = APIRouter(prefix="/external")


@router.get("/calls", response_model=CallsListResponse)
async def list_external_calls(
    session: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[AuthenticatedApiKey, Depends(require_api_key_scope("calls:read"))],
    agent_id: Annotated[str | None, Query()] = None,
    call_status: Annotated[str | None, Query(alias="status")] = None,
    direction: Annotated[str | None, Query()] = None,
    from_date: Annotated[datetime | None, Query()] = None,
    to_date: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> CallsListResponse:
    """List calls for the tenant authenticated by the product API key."""
    calls, total = await call_service.get_calls(
        session,
        establishment_id=principal.establishment_id,
        agent_id=agent_id,
        status=call_status,
        direction=direction,
        from_date=from_date,
        to_date=to_date,
        limit=limit,
        offset=offset,
    )
    return CallsListResponse(
        items=[_call_to_response(call) for call in calls],
        total=total,
    )


@router.get("/reports/operational")
async def get_external_operational_report(
    session: Annotated[AsyncSession, Depends(get_session)],
    principal: Annotated[AuthenticatedApiKey, Depends(require_api_key_scope("reports:read"))],
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> dict[str, object]:
    """Return operational aggregates for the API key tenant."""
    return cast(
        dict[str, object],
        await report_service.operational_analytics(
            session,
            establishment_id=principal.establishment_id,
            days=days,
        ),
    )


def _call_to_response(call: Call) -> CallResponse:
    sentiment = None
    if call.sentiment_label:
        sentiment = SentimentInfo(
            label=call.sentiment_label,
            score=call.sentiment_score,
            computed_at=call.sentiment_computed_at,
        )
    return CallResponse(
        call_id=call.id,
        product_call_id=call.product_call_id,
        engine_call_id=call.engine_call_id,
        provider=call.provider,
        channel=call.channel,
        provider_call_sid=call.provider_call_sid,
        outbound_dispatch_status=call.outbound_dispatch_status,
        establishment_id=call.establishment_id,
        agent_id=call.agent_id,
        agent_version_id=call.agent_version_id,
        status=call.status,
        direction=call.direction,
        from_e164=call.from_e164,
        to_e164=call.to_e164,
        started_at=call.started_at,
        answered_at=call.answered_at,
        ended_at=call.ended_at,
        duration_seconds=call.duration_seconds,
        sentiment=sentiment,
        artifacts=CallArtifactStatuses(
            transcript=call.transcript_status,
            recording=call.recording_status,
            post_call=call.post_call_status,
        ),
        hangup_by=call.hangup_by,
        final_status=call.final_status,
    )
