"""Call routes."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any
from uuid import UUID, uuid4, uuid5

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Path,
    Query,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy import Select, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.auth.deps import RoleChecker, get_current_user
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import (
    Call,
    OperatorSession,
    WhatsAppCallPermission,
)
from control_plane.db.models.call import (
    HandoffRequest as HandoffRequestModel,
)
from control_plane.db.models.establishment import EstablishmentTelephonyPolicy
from control_plane.db.models.lead import Lead
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import add_post_commit_callback, get_session
from control_plane.events.broker import event_broker
from control_plane.events.tickets import HandoffMediaTicket, handoff_media_tickets
from control_plane.schemas.agent import MAX_AGENT_PROMPT_CHARS
from control_plane.schemas.call import (
    ActiveCallsResponse,
    CallArtifactStatuses,
    CallHandoffRequest,
    CallHandoffResponse,
    CallResponse,
    CallsListResponse,
    HandoffClaimRequest,
    HandoffDeclineRequest,
    HandoffQueueItem,
    HandoffQueueResponse,
    OperatorSessionRequest,
    OperatorSessionResponse,
    OutboundCallRequest,
    SentimentInfo,
    TranscriptResponse,
    TranscriptSegmentResponse,
    WhatsAppCallPermissionGrantRequest,
    WhatsAppCallPermissionRequest,
    WhatsAppCallPermissionResponse,
    WhatsAppCallPermissionRevokeRequest,
)
from control_plane.services.call_engine import (
    CallEngineError,
    StartOutboundCallCommand,
    StartWarmHandoffCommand,
    WarmHandoffResult,
    get_call_engine_client,
)
from control_plane.services.call_service import (
    TERMINAL_STATUSES,
    CallEngineEventConflictError,
    call_service,
)
from control_plane.services.engine_signaling import (
    EngineSignalingConnection,
    engine_signaling_ws_url,
)
from control_plane.services.handoff_fallback_service import handoff_fallback_service
from control_plane.services.outbound_policy import evaluate_outbound_eligibility
from control_plane.services.service_timezone import pin_call_service_timezone
from control_plane.services.turn_credentials import build_turn_credentials

router = APIRouter()

# Role checkers
require_operator = RoleChecker(["admin", "operator"])
require_viewer = RoleChecker(["admin", "operator", "viewer"])
MAX_ENGINE_PROMPT_CHARS = MAX_AGENT_PROMPT_CHARS
MAX_ENGINE_CONTEXT_CHARS = 4096
MAX_LEAD_NOTES_CHARS = 500
OUTBOUND_DISPATCHING_STALE_AFTER_SECONDS = 300
OUTBOUND_CALL_NAMESPACE = UUID("7c81a9a8-b0d9-43ec-9a4c-14966d836d8e")
_OUTBOUND_DISPATCH_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}
HANDOFF_ACTIVE_STATUSES = {"queued", "claimed", "bridging"}
HANDOFF_MEDIA_STATUSES = {"bridging", "connected"}
HANDOFF_MEDIA_CHECK_INTERVAL_SECONDS = 1.0
HANDOFF_MEDIA_CHECK_TIMEOUT_SECONDS = 5.0
WHATSAPP_PERMISSION_ACTIVE_STATUSES = {"granted"}


def _setting_int(name: str, default: int) -> int:
    value = getattr(settings, name, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _call_to_response(call: Call) -> CallResponse:
    """Convert Call model to response."""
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
        channel=getattr(call, "channel", "pstn"),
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


def _browser_handoff_signaling_url(handoff: HandoffRequestModel) -> str | None:
    if not handoff.media_session_id or not handoff.signaling_url:
        return None
    return f"/api/v1/calls/handoffs/{handoff.id}/signaling"


def _handoff_to_queue_item(handoff: HandoffRequestModel) -> HandoffQueueItem:
    return HandoffQueueItem(
        handoff_id=handoff.id,
        call_id=handoff.call_id,
        establishment_id=handoff.establishment_id,
        status=handoff.status,
        mode=handoff.mode,
        fallback_mode=handoff.fallback_mode,
        fallback_status=handoff.fallback_status,
        fallback_attempts=handoff.fallback_attempts,
        fallback_result=handoff.fallback_result,
        fallback_next_attempt_at=handoff.fallback_next_attempt_at,
        fallback_completed_at=handoff.fallback_completed_at,
        reason=handoff.reason,
        handoff_e164=handoff.handoff_e164,
        requested_by_user_id=handoff.requested_by_user_id,
        assigned_operator_user_id=handoff.assigned_operator_user_id,
        media_session_id=handoff.media_session_id,
        signaling_url=_browser_handoff_signaling_url(handoff),
        created_at=handoff.created_at,
        expires_at=handoff.expires_at,
        claimed_at=handoff.claimed_at,
        trace_id=handoff.trace_id,
    )


def _permission_to_response(permission: WhatsAppCallPermission) -> WhatsAppCallPermissionResponse:
    return WhatsAppCallPermissionResponse(
        permission_id=permission.id,
        establishment_id=permission.establishment_id,
        phone_e164=permission.phone_e164,
        status=permission.status,
        provider=permission.provider,
        source=permission.source,
        provider_request_id=permission.provider_request_id,
        requested_at=permission.requested_at,
        granted_at=permission.granted_at,
        expires_at=permission.expires_at,
        revoked_at=permission.revoked_at,
        revocation_reason=permission.revocation_reason,
    )


def _membership_for_establishment(
    user: User,
    establishment_id: str,
) -> EstablishmentUser | None:
    """Return the user's membership for an establishment, if any."""
    return next(
        (m for m in user.memberships if str(m.establishment_id) == str(establishment_id)),
        None,
    )


def _require_establishment_access(user: User, establishment_id: str) -> None:
    """Require viewer-level access to an establishment."""
    if user.is_superuser:
        return
    if not _membership_for_establishment(user, establishment_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this establishment",
        )


def _require_operator_access(user: User, establishment_id: str) -> None:
    """Require operator-level access to an establishment."""
    if user.is_superuser:
        return
    membership = _membership_for_establishment(user, establishment_id)
    if not membership or membership.role not in ["admin", "operator"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operator access required",
        )


def _require_admin_access(user: User, establishment_id: str) -> None:
    """Require admin-level access to an establishment."""
    if user.is_superuser:
        return
    membership = _membership_for_establishment(user, establishment_id)
    if not membership or membership.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )


def _resolve_establishment_id(user: User, establishment_id: str | None) -> str:
    """Resolve the requested establishment or the user's default membership."""
    if establishment_id:
        _require_establishment_access(user, establishment_id)
        return establishment_id
    if user.memberships:
        if user.default_establishment_id:
            default_membership = _membership_for_establishment(
                user,
                str(user.default_establishment_id),
            )
            if default_membership:
                return str(default_membership.establishment_id)
        return str(user.memberships[0].establishment_id)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="establishment_id is required",
    )


async def _require_call_access(
    session: AsyncSession,
    user: User,
    call_id: str,
    *,
    operator: bool = False,
) -> Call:
    """Load a call and require the current user to have tenant access to it."""
    call = await call_service.get_call(session, call_id)
    if not call:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Call not found",
        )

    if operator:
        _require_operator_access(user, call.establishment_id)
    else:
        _require_establishment_access(user, call.establishment_id)

    return call


async def _resolve_outbound_agent_version(
    session: AsyncSession,
    *,
    establishment_id: str,
    agent_id: str | None,
    agent_version_id: str | None,
) -> tuple[Agent, AgentVersion]:
    """Resolve an active tenant agent and a published version before engine dispatch."""
    if not agent_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="agent_id is required for outbound calls",
        )

    agent_result = await session.execute(
        select(Agent).where(
            Agent.id == agent_id,
            Agent.establishment_id == establishment_id,
        )
    )
    agent = agent_result.scalar_one_or_none()
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found for this establishment",
        )
    if not agent.is_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Agent is inactive",
        )

    selected_version_id = agent_version_id or agent.active_version_id
    if not selected_version_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Agent has no active published version",
        )

    version_result = await session.execute(
        select(AgentVersion).where(
            AgentVersion.id == selected_version_id,
            AgentVersion.agent_id == agent.id,
        )
    )
    version = version_result.scalar_one_or_none()
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent version not found for this agent",
        )
    if version.status != "published":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Agent version is not published",
        )

    return agent, version


def _lead_context_from_lead(lead: Lead | None) -> dict[str, str] | None:
    """Resolve bounded read-only lead context without exposing custom fields."""
    if lead is None:
        return None
    context: dict[str, str] = {
        "lead_id": lead.id,
        "status": lead.status,
    }
    if lead.name:
        context["name"] = lead.name
    if lead.source:
        context["source"] = lead.source
    if lead.notes:
        context["notes"] = lead.notes[:MAX_LEAD_NOTES_CHARS]
    return context


def _outbound_policy_exception(reason: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": reason,
            "message": "Outbound destination is not eligible for dialing",
        },
    )


async def _existing_outbound_call_for_idempotency(
    session: AsyncSession,
    *,
    establishment_id: str,
    idempotency_key: str,
) -> Call | None:
    existing: Call | None = await session.scalar(
        select(Call).where(
            Call.establishment_id == establishment_id,
            Call.outbound_idempotency_key == idempotency_key,
        )
    )
    return existing


def _outbound_idempotency_conflict(message: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "outbound_idempotency_conflict",
            "message": message,
        },
    )


async def _existing_handoff_for_idempotency(
    session: AsyncSession,
    *,
    establishment_id: str,
    idempotency_key: str,
) -> HandoffRequestModel | None:
    result = await session.execute(
        select(HandoffRequestModel).where(
            HandoffRequestModel.establishment_id == establishment_id,
            HandoffRequestModel.idempotency_key == idempotency_key,
        )
    )
    return result.scalar_one_or_none()


def _handoff_idempotency_conflict() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "handoff_idempotency_conflict",
            "message": "Handoff idempotency key conflicts with an existing request",
        },
    )


def _require_same_handoff_request(
    handoff: HandoffRequestModel,
    *,
    call_id: str,
    request: CallHandoffRequest,
) -> None:
    if (
        handoff.call_id != call_id
        or handoff.mode != request.mode
        or handoff.reason != request.reason
    ):
        raise _handoff_idempotency_conflict() from None


async def _require_whatsapp_call_permission(
    session: AsyncSession,
    *,
    establishment_id: str,
    phone_e164: str,
    provider: str,
) -> None:
    now = datetime.now(UTC)
    result = await session.execute(
        select(WhatsAppCallPermission).where(
            WhatsAppCallPermission.establishment_id == establishment_id,
            WhatsAppCallPermission.phone_e164 == phone_e164,
            WhatsAppCallPermission.provider == provider,
        )
    )
    permission = result.scalar_one_or_none()
    if (
        not permission
        or permission.status not in WHATSAPP_PERMISSION_ACTIVE_STATUSES
        or permission.revoked_at is not None
        or (permission.expires_at is not None and _aware_utc(permission.expires_at) <= now)
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "whatsapp_call_permission_required",
                "message": "WhatsApp outbound calls require an active call permission",
            },
        )
    await _require_whatsapp_call_quota(
        session,
        establishment_id=establishment_id,
        phone_e164=phone_e164,
        provider=provider,
        now=now,
    )


async def _require_whatsapp_call_quota(
    session: AsyncSession,
    *,
    establishment_id: str,
    phone_e164: str,
    provider: str,
    now: datetime,
) -> None:
    window_start = now - timedelta(hours=24)
    result = await session.execute(
        select(Call.started_at)
        .where(
            Call.establishment_id == establishment_id,
            Call.to_e164 == phone_e164,
            Call.provider == provider,
            Call.channel == "whatsapp",
            Call.direction == "outbound",
            Call.started_at.isnot(None),
            Call.started_at >= window_start,
            Call.status.in_(("in_progress", "handoff", "completed")),
        )
        .order_by(Call.started_at)
    )
    connected_at = [value for value in result.scalars().all() if value is not None]
    if len(connected_at) < 5:
        return
    oldest = _aware_utc(connected_at[0])
    next_allowed_at = oldest + timedelta(hours=24)
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail={
            "code": "whatsapp_call_quota_exceeded",
            "message": "WhatsApp outbound calls are limited to 5 connected calls per 24 hours",
            "next_allowed_at": next_allowed_at.isoformat(),
        },
    )


def _outbound_context(
    *,
    agent: Agent,
    version: AgentVersion,
    lead_context: dict[str, str] | None,
) -> str | None:
    sections = [
        f"Agent: {agent.name}",
        f"Agent version: {version.name}",
    ]
    if lead_context:
        lead_lines = [
            f"{key}: {value}"
            for key, value in lead_context.items()
            if key not in {"lead_id"}
        ]
        if lead_lines:
            sections.append("Lead context:\n" + "\n".join(lead_lines))
    context = "\n\n".join(sections).strip()
    return context[:MAX_ENGINE_CONTEXT_CHARS] or None


def _normalize_outbound_idempotency_key(
    request_key: str | None,
    header_key: str | None,
) -> str:
    body_key = request_key.strip() if request_key else None
    header = header_key.strip() if header_key else None
    if body_key and header and body_key != header:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "idempotency_key_conflict",
                "message": "Body idempotency_key and Idempotency-Key header differ",
            },
        )
    idempotency_key = body_key or header
    if not idempotency_key:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "idempotency_key_required",
                "message": "Outbound calls require idempotency_key or Idempotency-Key",
            },
        )
    if len(idempotency_key) < 8 or len(idempotency_key) > 255:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "idempotency_key_invalid_length",
                "message": "Idempotency key must be between 8 and 255 characters",
            },
        )
    return idempotency_key


def _stable_outbound_uuid(establishment_id: str, idempotency_key: str, purpose: str) -> str:
    name = f"{purpose}:{establishment_id}:{idempotency_key}"
    return str(uuid5(OUTBOUND_CALL_NAMESPACE, name))


def _engine_idempotency_key(establishment_id: str, public_idempotency_key: str) -> str:
    return _stable_outbound_uuid(
        establishment_id,
        public_idempotency_key,
        "engine-idempotency",
    )


def _outbound_request_fingerprint(
    *,
    establishment_id: str,
    request: OutboundCallRequest,
    agent_id: str,
    agent_version_id: str,
    objective: str,
    context: str | None,
) -> str:
    payload = {
        "establishment_id": establishment_id,
        "provider": request.provider,
        "channel": request.channel,
        "to_e164": request.to_e164,
        "from_e164": request.from_e164,
        "agent_id": agent_id,
        "agent_version_id": agent_version_id,
        "lead_id": request.lead_id,
        "campaign_id": request.campaign_id,
        "objective": objective,
        "context": context,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _outbound_dispatch_lock(establishment_id: str, idempotency_key: str) -> asyncio.Lock:
    return _OUTBOUND_DISPATCH_LOCKS.setdefault((establishment_id, idempotency_key), asyncio.Lock())


def _outbound_dispatch_is_in_flight(call: Call) -> bool:
    if call.outbound_dispatch_status != "dispatching":
        return False
    updated_at = call.updated_at
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    stale_after = datetime.now(UTC) - timedelta(
        seconds=OUTBOUND_DISPATCHING_STALE_AFTER_SECONDS
    )
    return updated_at > stale_after


def _handoff_response(
    handoff: HandoffRequestModel,
    call_id: str,
    media_ticket: str | None = None,
    media_ticket_expires_at: datetime | None = None,
    turn: dict[str, object] | None = None,
) -> CallHandoffResponse:
    return CallHandoffResponse(
        call_id=call_id,
        handoff_id=handoff.id,
        status=handoff.status,
        mode=handoff.mode,
        fallback_mode=handoff.fallback_mode,
        fallback_status=handoff.fallback_status,
        fallback_attempts=handoff.fallback_attempts,
        fallback_result=handoff.fallback_result,
        fallback_next_attempt_at=handoff.fallback_next_attempt_at,
        fallback_completed_at=handoff.fallback_completed_at,
        handoff_e164=handoff.handoff_e164,
        media_session_id=handoff.media_session_id,
        media_ticket=media_ticket,
        media_ticket_expires_at=media_ticket_expires_at,
        turn=turn,
        signaling_url=_browser_handoff_signaling_url(handoff),
        expires_at=handoff.expires_at,
        trace_id=handoff.trace_id,
    )


def _build_turn_credentials(media_session_id: str) -> dict[str, object] | None:
    return build_turn_credentials(scope="handoff", subject_id=media_session_id)


def _enqueue_call_event_publish(
    session: AsyncSession,
    *,
    establishment_id: str,
    event_type: str,
    data: dict[str, Any],
) -> None:
    """Best-effort call event notification after the database command commits."""
    event_data = dict(data)

    async def publish_after_commit() -> None:
        await event_broker.publish(establishment_id, "calls", event_type, event_data)

    add_post_commit_callback(session, publish_after_commit)


def _engine_signaling_ws_url(signaling_url: str) -> str | None:
    return engine_signaling_ws_url(signaling_url, settings.call_engine_base_url)


def _rowcount(result: object) -> int:
    return int(getattr(result, "rowcount", 0) or 0)


async def _resolve_operator_session_for_claim(
    session: AsyncSession,
    *,
    user: User,
    establishment_id: str,
    operator_session_id: str | None,
) -> OperatorSession:
    statement = select(OperatorSession).where(
        OperatorSession.establishment_id == establishment_id,
        OperatorSession.user_id == user.id,
    )
    if operator_session_id:
        statement = statement.where(OperatorSession.id == operator_session_id)
    result = await session.execute(statement)
    operator_session = result.scalar_one_or_none()
    if operator_session:
        return operator_session

    now = datetime.now(UTC)
    operator_session = OperatorSession(
        id=f"ops_{uuid5(OUTBOUND_CALL_NAMESPACE, f'ops:{establishment_id}:{user.id}').hex[:20]}",
        establishment_id=establishment_id,
        user_id=user.id,
        status="available",
        display_name=user.display_name,
        last_seen_at=now,
    )
    session.add(operator_session)
    await session.flush()
    return operator_session


async def _load_operator_handoff(
    session: AsyncSession,
    user: User,
    handoff_id: str,
) -> HandoffRequestModel:
    result = await session.execute(
        select(HandoffRequestModel).where(HandoffRequestModel.id == handoff_id)
    )
    handoff = result.scalar_one_or_none()
    if not handoff:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Handoff not found")
    _require_operator_access(user, handoff.establishment_id)
    return handoff


def _current_operator_statement(
    establishment_id: str, operator_user_id: str,
) -> Select[tuple[str]]:
    return select(User.id).where(
        User.id == operator_user_id,
        User.is_active.is_(True),
        or_(
            User.is_superuser.is_(True),
            select(EstablishmentUser.id).where(
                EstablishmentUser.user_id == operator_user_id,
                EstablishmentUser.establishment_id == establishment_id,
                EstablishmentUser.role.in_(("admin", "operator")),
            ).exists(),
        ),
    )


def _handoff_media_statement(
    handoff_id: str, establishment_id: str, operator_user_id: str,
) -> Select[tuple[HandoffRequestModel]]:
    """One media ownership predicate; queue/claim states are not media admission."""
    return (
        select(HandoffRequestModel)
        .join(OperatorSession, OperatorSession.id == HandoffRequestModel.operator_session_id)
        .join(Call, Call.id == HandoffRequestModel.call_id)
        .where(
            HandoffRequestModel.id == handoff_id,
            HandoffRequestModel.establishment_id == establishment_id,
            _current_operator_statement(establishment_id, operator_user_id).exists(),
            HandoffRequestModel.status.in_(HANDOFF_MEDIA_STATUSES),
            HandoffRequestModel.expires_at > datetime.now(UTC),
            HandoffRequestModel.media_session_id.is_not(None),
            HandoffRequestModel.assigned_operator_user_id == operator_user_id,
            OperatorSession.establishment_id == HandoffRequestModel.establishment_id,
            OperatorSession.user_id == operator_user_id,
            OperatorSession.status == "busy",
            OperatorSession.current_handoff_id == handoff_id,
            Call.establishment_id == HandoffRequestModel.establishment_id,
            Call.status.notin_(TERMINAL_STATUSES),
            Call.final_status.is_(None),
            Call.ended_at.is_(None),
        )
        .execution_options(populate_existing=True)
    )


async def _issue_handoff_media_response(
    session: AsyncSession, handoff: HandoffRequestModel, user: User,
) -> CallHandoffResponse:
    current = await session.scalar(
        _handoff_media_statement(handoff.id, handoff.establishment_id, user.id),
    )
    if current is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "handoff_media_unavailable", "message": "Handoff media ownership lost"},
        )
    assert current.media_session_id is not None and current.operator_session_id is not None
    # No ticket for an uncommitted response; consumption revalidates any change
    # committed after this fresh user/role and ownership check.
    await session.commit()
    issued = handoff_media_tickets.issue(
        establishment_id=current.establishment_id, handoff_id=current.id,
        media_session_id=current.media_session_id, operator_user_id=user.id,
        operator_session_id=current.operator_session_id,
    )
    return _handoff_response(
        current, current.call_id, issued.ticket, issued.expires_at,
        _build_turn_credentials(current.media_session_id),
    )


async def _release_handoff_operator(
    session: AsyncSession, handoff: HandoffRequestModel, now: datetime,
) -> None:
    """A terminal control action cannot release newer work or override offline."""
    if handoff.operator_session_id:
        await session.execute(
            update(OperatorSession).where(
                OperatorSession.id == handoff.operator_session_id,
                OperatorSession.establishment_id == handoff.establishment_id,
                OperatorSession.user_id == handoff.assigned_operator_user_id,
                OperatorSession.status == "busy",
                OperatorSession.current_handoff_id == handoff.id,
            ).values(status="available", current_handoff_id=None, last_seen_at=now)
            .execution_options(synchronize_session=False)
        )


@dataclass(frozen=True)
class _HandoffMediaScope:
    engine_handoff_id: str | None
    signaling_url: str | None
    trace_id: str


class _HandoffMediaRevokedError(Exception):
    """The consumed ticket no longer owns current product media/signaling."""


async def _load_handoff_media_scope(
    sessions: async_sessionmaker[AsyncSession], ticket: HandoffMediaTicket,
) -> _HandoffMediaScope | None:
    # Each check owns and closes its transaction. Never share an AsyncSession
    # between the two forwarding tasks or retain a connection while idle.
    async with asyncio.timeout(HANDOFF_MEDIA_CHECK_TIMEOUT_SECONDS):
        async with sessions() as session:
            handoff = await session.scalar(
                _handoff_media_statement(
                    ticket.handoff_id, ticket.establishment_id, ticket.operator_user_id,
                )
                .where(
                    HandoffRequestModel.media_session_id == ticket.media_session_id,
                    HandoffRequestModel.operator_session_id == ticket.operator_session_id,
                )
            )
            if handoff is None:
                return None
            return _HandoffMediaScope(
                engine_handoff_id=handoff.engine_handoff_id,
                signaling_url=handoff.signaling_url, trace_id=handoff.trace_id,
            )


@dataclass(frozen=True)
class _WarmHandoffClaim:
    """Original product ownership, independent of cached ORM state after engine I/O."""

    command: StartWarmHandoffCommand
    call_id: str
    operator_session_id: str
    claimed_at: datetime | None
    lease_owner: str | None
    locked_until: datetime | None
    expires_at: datetime
    idempotency_key: str


async def _fence_warm_handoff_result(session: AsyncSession, claim: _WarmHandoffClaim) -> bool:
    # Lock handoff, operator, then parent call. These locks last through outcome
    # commit; a parent EXISTS alone could race with a concurrent call termination.
    with session.no_autoflush:
        result = await session.execute(
            update(HandoffRequestModel)
            .where(
                HandoffRequestModel.id == claim.command.handoff_id,
                HandoffRequestModel.establishment_id == claim.command.tenant_id,
                HandoffRequestModel.call_id == claim.call_id,
                HandoffRequestModel.status == "claimed",
                HandoffRequestModel.assigned_operator_user_id == claim.command.operator_user_id,
                HandoffRequestModel.operator_session_id == claim.operator_session_id,
                HandoffRequestModel.claimed_at == claim.claimed_at,
                HandoffRequestModel.lease_owner == claim.lease_owner,
                HandoffRequestModel.locked_until == claim.locked_until,
                HandoffRequestModel.expires_at == claim.expires_at,
                HandoffRequestModel.expires_at > datetime.now(UTC),
            )
            .values(status="claimed")
            .execution_options(synchronize_session=False)
        )
        if _rowcount(result) != 1:
            return False
        operator_result = await session.execute(
            update(OperatorSession)
            .where(
                OperatorSession.id == claim.operator_session_id,
                OperatorSession.establishment_id == claim.command.tenant_id,
                OperatorSession.user_id == claim.command.operator_user_id,
                OperatorSession.status == "busy",
                OperatorSession.current_handoff_id == claim.command.handoff_id,
            )
            .values(status="busy")
            .execution_options(synchronize_session=False)
        )
        if _rowcount(operator_result) != 1:
            return False
        call_result = await session.execute(
            update(Call).where(
                Call.id == claim.call_id,
                Call.establishment_id == claim.command.tenant_id,
                Call.product_call_id == claim.command.product_call_id,
                Call.engine_call_id == claim.command.engine_call_id,
                Call.status.notin_(TERMINAL_STATUSES),
                Call.final_status.is_(None),
                Call.ended_at.is_(None),
                _current_operator_statement(
                    claim.command.tenant_id, claim.command.operator_user_id,
                ).exists(),
            ).values(status=Call.status)
            .execution_options(synchronize_session=False)
        )
        return _rowcount(call_result) == 1


async def _record_lost_warm_handoff_result(
    session: AsyncSession, claim: _WarmHandoffClaim,
    result: WarmHandoffResult | None, error: CallEngineError | None,
) -> None:
    # Rollback expires ORM objects; use only the immutable pre-dispatch snapshot.
    # Each delivery gets an observation, retaining the original engine command key.
    # No generic call cancellation: declining a bridge must not end the customer call.
    payload: dict[str, Any] = {
        "handoff_id": claim.command.handoff_id,
        "product_call_id": claim.command.product_call_id,
        "engine_call_id": claim.command.engine_call_id,
        "operator_user_id": claim.command.operator_user_id,
        "operator_session_id": claim.operator_session_id,
        "claimed_at": _aware_utc(claim.claimed_at).isoformat() if claim.claimed_at else None,
        "lease_owner": claim.lease_owner,
        "locked_until": _aware_utc(claim.locked_until).isoformat() if claim.locked_until else None,
        "idempotency_key": claim.idempotency_key,
        "outcome": "accepted" if result is not None else "error",
        "uncertain": True,
        "reconciliation_required": True,
        "trace_id": claim.command.trace_id,
    }
    if result is not None:
        payload.update(
            engine_handoff_id=result.engine_handoff_id,
            media_session_id=result.media_session_id,
            engine_status=result.status,
            engine_expires_at=_aware_utc(result.expires_at).isoformat(),
        )
    if error is not None:
        payload["error_type"] = type(error).__name__
        payload["error"] = str(error)[:255]
    await call_service.add_call_event(
        session, call_id=claim.call_id,
        event_type="call.handoff.bridge.reconciliation_required",
        occurred_at=datetime.now(UTC),
        idempotency_key=f"{claim.command.handoff_id}:bridge-observed:{uuid4().hex}",
        payload=payload,
    )
    await session.commit()


async def _load_whatsapp_permission(
    session: AsyncSession,
    establishment_id: str,
    phone_e164: str,
    provider: str,
) -> WhatsAppCallPermission:
    result = await session.execute(
        select(WhatsAppCallPermission).where(
            WhatsAppCallPermission.establishment_id == establishment_id,
            WhatsAppCallPermission.phone_e164 == phone_e164,
            WhatsAppCallPermission.provider == provider,
        )
    )
    permission = result.scalar_one_or_none()
    if not permission:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="WhatsApp call permission not found",
        )
    return permission


@router.get("/active", response_model=ActiveCallsResponse)
async def get_active_calls(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> ActiveCallsResponse:
    """Get all active calls."""
    establishment_ids = None

    if not user.is_superuser:
        if establishment_id:
            _require_establishment_access(user, establishment_id)
        else:
            establishment_ids = [str(m.establishment_id) for m in user.memberships]

    calls = await call_service.get_active_calls(
        session,
        establishment_id=establishment_id,
        establishment_ids=establishment_ids,
    )

    return ActiveCallsResponse(
        items=[_call_to_response(c) for c in calls]
    )


@router.get("", response_model=CallsListResponse)
async def list_calls(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
    agent_id: Annotated[str | None, Query()] = None,
    call_status: Annotated[str | None, Query(alias="status")] = None,
    direction: Annotated[str | None, Query()] = None,
    from_date: Annotated[datetime | None, Query()] = None,
    to_date: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> CallsListResponse:
    """List calls with filters."""
    resolved_establishment_id = _resolve_establishment_id(user, establishment_id)

    calls, total = await call_service.get_calls(
        session,
        establishment_id=resolved_establishment_id,
        agent_id=agent_id,
        status=call_status,
        direction=direction,
        from_date=from_date,
        to_date=to_date,
        limit=limit,
        offset=offset,
    )

    return CallsListResponse(
        items=[_call_to_response(c) for c in calls],
        total=total,
    )


@router.get("/handoffs/queue", response_model=HandoffQueueResponse)
async def list_handoff_queue(
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str | None, Query()] = None,
) -> HandoffQueueResponse:
    """List tenant-scoped handoffs visible to operators."""
    resolved_establishment_id = _resolve_establishment_id(user, establishment_id)
    _require_operator_access(user, resolved_establishment_id)
    now = datetime.now(UTC)
    result = await session.execute(
        select(HandoffRequestModel)
        .where(
            HandoffRequestModel.establishment_id == resolved_establishment_id,
            HandoffRequestModel.status.in_(HANDOFF_ACTIVE_STATUSES),
            HandoffRequestModel.expires_at > now,
        )
        .order_by(HandoffRequestModel.created_at)
    )
    return HandoffQueueResponse(
        items=[_handoff_to_queue_item(item) for item in result.scalars().all()]
    )


@router.post("/handoffs/operator-session", response_model=OperatorSessionResponse)
async def upsert_operator_session(
    request: OperatorSessionRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
) -> OperatorSessionResponse:
    """Register operator availability for warm handoff claims."""
    _require_operator_access(user, establishment_id)
    now = datetime.now(UTC)
    result = await session.execute(
        select(OperatorSession).where(
            OperatorSession.establishment_id == establishment_id,
            OperatorSession.user_id == user.id,
        )
    )
    operator_session = result.scalar_one_or_none()
    if not operator_session:
        operator_session = OperatorSession(
            id=f"ops_{uuid5(OUTBOUND_CALL_NAMESPACE, f'ops:{establishment_id}:{user.id}').hex[:20]}",
            establishment_id=establishment_id,
            user_id=user.id,
            status=request.status,
            display_name=request.display_name or user.display_name,
            last_seen_at=now,
        )
        session.add(operator_session)
    else:
        operator_session.status = request.status
        operator_session.display_name = request.display_name or operator_session.display_name
        operator_session.last_seen_at = now
        if request.status in {"available", "offline"}:
            operator_session.current_handoff_id = None
    await session.commit()
    return OperatorSessionResponse(
        operator_session_id=operator_session.id,
        establishment_id=operator_session.establishment_id,
        user_id=operator_session.user_id,
        status=operator_session.status,
        display_name=operator_session.display_name,
        current_handoff_id=operator_session.current_handoff_id,
        last_seen_at=operator_session.last_seen_at,
    )


@router.post("/handoffs/{handoff_id}/claim", response_model=CallHandoffResponse)
async def claim_handoff(
    handoff_id: Annotated[str, Path()],
    request: HandoffClaimRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> CallHandoffResponse:
    """Atomically claim one queued handoff and request an engine media bridge."""
    result = await session.execute(
        select(HandoffRequestModel).where(HandoffRequestModel.id == handoff_id)
    )
    handoff = result.scalar_one_or_none()
    if not handoff:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Handoff not found")
    _require_operator_access(user, handoff.establishment_id)
    now = datetime.now(UTC)
    if handoff.status not in {"queued", "claimed"} or _aware_utc(handoff.expires_at) <= now:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_not_claimable", "message": "Handoff is not claimable"},
        )
    if handoff.assigned_operator_user_id and handoff.assigned_operator_user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_already_claimed", "message": "Handoff is claimed"},
        )
    operator_session = await _resolve_operator_session_for_claim(
        session,
        user=user,
        establishment_id=handoff.establishment_id,
        operator_session_id=request.operator_session_id,
    )
    call = await _require_call_access(session, user, handoff.call_id, operator=True)
    if not call.product_call_id or not call.engine_call_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_unavailable", "message": "Call has no engine session"},
        )
    lease_until = now + timedelta(seconds=_setting_int("handoff_claim_lease_seconds", 30))
    claim_result = await session.execute(
        update(HandoffRequestModel)
        .where(
            HandoffRequestModel.id == handoff_id,
            HandoffRequestModel.establishment_id == handoff.establishment_id,
            HandoffRequestModel.status == "queued",
            HandoffRequestModel.expires_at > now,
            HandoffRequestModel.assigned_operator_user_id.is_(None),
            or_(
                HandoffRequestModel.locked_until.is_(None),
                HandoffRequestModel.locked_until <= now,
            ),
        )
        .values(
            status="claimed",
            assigned_operator_user_id=user.id,
            operator_session_id=operator_session.id,
            claimed_at=now,
            lease_owner=operator_session.id,
            locked_until=lease_until,
        )
        .execution_options(synchronize_session=False)
    )
    replaying_claim = _rowcount(claim_result) != 1
    if replaying_claim:
        await session.rollback()
        if user in session:
            # HTTP auth shares this session: rollback expires its User and
            # memberships too. Reload explicitly before authorization/access.
            await session.refresh(
                user, ["id", "is_active", "is_superuser", "display_name", "memberships"],
            )
            if not user.is_active:
                raise HTTPException(status_code=403, detail="User account is disabled")
        current = await _load_operator_handoff(session, user, handoff_id)
        if (
            current.assigned_operator_user_id == user.id
            and current.media_session_id
            and current.status in {"bridging", "connected"}
            and _aware_utc(current.expires_at) > now
        ):
            return await _issue_handoff_media_response(session, current, user)
        if (
            current.assigned_operator_user_id == user.id
            and current.status == "claimed"
            and _aware_utc(current.expires_at) > now
        ):
            handoff = current
            call = await _require_call_access(session, user, handoff.call_id, operator=True)
            operator_session = await _resolve_operator_session_for_claim(
                session,
                user=user,
                establishment_id=handoff.establishment_id,
                operator_session_id=current.operator_session_id or request.operator_session_id,
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "handoff_not_claimable", "message": "Handoff is not claimable"},
            )
    else:
        reserved_operator = await session.execute(
            update(OperatorSession)
            .where(
                OperatorSession.id == operator_session.id,
                OperatorSession.establishment_id == handoff.establishment_id,
                OperatorSession.user_id == user.id,
                or_(
                    OperatorSession.current_handoff_id.is_(None),
                    OperatorSession.current_handoff_id == handoff_id,
                ),
            )
            .values(status="busy", current_handoff_id=handoff_id, last_seen_at=now)
            .execution_options(synchronize_session=False)
        )
        if _rowcount(reserved_operator) != 1:
            await session.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "operator_busy", "message": "Operator has another handoff"},
            )
        await session.refresh(operator_session)
        await session.refresh(handoff)
        await session.commit()
    if not call.product_call_id or not call.engine_call_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_unavailable", "message": "Call has no engine session"},
        )

    command = StartWarmHandoffCommand(
        product_call_id=call.product_call_id,
        engine_call_id=call.engine_call_id,
        handoff_id=handoff.id,
        tenant_id=handoff.establishment_id,
        operator_user_id=user.id,
        trace_id=handoff.trace_id,
        intro_text="Vou te transferir para um atendente agora.",
        fallback_mode=handoff.fallback_mode,
        handoff_e164=handoff.handoff_e164,
        metadata={"call_id": call.id, "operator_session_id": operator_session.id},
    )
    claim = _WarmHandoffClaim(
        command=command, call_id=call.id, operator_session_id=operator_session.id,
        claimed_at=handoff.claimed_at, lease_owner=handoff.lease_owner,
        locked_until=handoff.locked_until, expires_at=handoff.expires_at,
        idempotency_key=_stable_outbound_uuid(handoff.establishment_id, handoff.id, "warm"),
    )
    # New and replayed claims both revalidate after reservation. Request auth
    # is not continuing authority after a committed revocation or call end.
    if not await _fence_warm_handoff_result(session, claim):
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_claim_lost", "message": "Original claim is no longer owned"},
        )
    await session.commit()
    bridge_error: CallEngineError | None = None
    result_bridge: WarmHandoffResult | None = None
    try:
        result_bridge = await get_call_engine_client().start_warm_handoff(
            command, idempotency_key=claim.idempotency_key,
        )
    except CallEngineError as exc:
        bridge_error = exc

    if not await _fence_warm_handoff_result(session, claim):
        await session.rollback()
        await _record_lost_warm_handoff_result(session, claim, result_bridge, bridge_error)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "handoff_claim_lost",
                "message": "Handoff ownership changed; reconcile the original bridge operation",
            },
        )
    await session.refresh(handoff)
    if bridge_error is not None:
        handoff.status = "failed"
        handoff.failure_reason = str(bridge_error)[:255]
        await handoff_fallback_service.schedule_fallback(
            session,
            handoff,
            reason="handoff_bridge_failed",
        )
        operator_session.status = "available"
        operator_session.current_handoff_id = None
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "handoff_bridge_failed", "message": str(bridge_error)},
        ) from bridge_error

    assert result_bridge is not None
    handoff.status = result_bridge.status
    handoff.engine_handoff_id = result_bridge.engine_handoff_id
    handoff.media_session_id = result_bridge.media_session_id
    handoff.signaling_url = result_bridge.signaling_url
    handoff.expires_at = result_bridge.expires_at
    handoff.locked_until = result_bridge.expires_at
    _enqueue_call_event_publish(
        session,
        establishment_id=handoff.establishment_id,
        event_type="call.handoff.claimed",
        data={"call_id": call.id, "handoff_id": handoff.id, "trace_id": handoff.trace_id},
    )
    await session.commit()
    return await _issue_handoff_media_response(session, handoff, user)


@router.post("/handoffs/{handoff_id}/decline", response_model=HandoffQueueItem)
async def decline_handoff(
    handoff_id: Annotated[str, Path()],
    request: HandoffDeclineRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> HandoffQueueItem:
    """Decline a queued or claimed handoff without mutating call lifecycle."""
    handoff = await _load_operator_handoff(session, user, handoff_id)
    now = datetime.now(UTC)
    if handoff.status not in {"queued", "claimed", "bridging"} or _aware_utc(handoff.expires_at) <= now:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_not_declineable", "message": "Handoff cannot be declined"},
        )
    if handoff.assigned_operator_user_id and handoff.assigned_operator_user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Handoff is assigned")
    decline_result = await session.execute(
        update(HandoffRequestModel)
        .where(
            HandoffRequestModel.id == handoff_id,
            HandoffRequestModel.establishment_id == handoff.establishment_id,
            HandoffRequestModel.status.in_(("queued", "claimed", "bridging")),
            HandoffRequestModel.expires_at > now,
            or_(
                HandoffRequestModel.assigned_operator_user_id.is_(None),
                HandoffRequestModel.assigned_operator_user_id == user.id,
            ),
        )
        .values(
            status="declined",
            declined_at=now,
            failure_reason=request.reason,
            lease_owner=None,
            locked_until=None,
        )
        .execution_options(synchronize_session=False)
    )
    if _rowcount(decline_result) != 1:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_not_declineable", "message": "Handoff cannot be declined"},
        )
    await session.refresh(handoff)
    await _release_handoff_operator(session, handoff, now)
    handoff = await _load_operator_handoff(session, user, handoff_id)
    await handoff_fallback_service.schedule_fallback(
        session,
        handoff,
        reason="operator_declined",
        due_at=now,
    )
    _enqueue_call_event_publish(
        session,
        establishment_id=handoff.establishment_id,
        event_type="call.handoff.declined",
        data={"call_id": handoff.call_id, "handoff_id": handoff.id, "trace_id": handoff.trace_id},
    )
    await session.commit()
    handoff = await _load_operator_handoff(session, user, handoff_id)
    return _handoff_to_queue_item(handoff)


@router.websocket("/handoffs/{handoff_id}/signaling")
async def handoff_signaling_proxy(
    websocket: WebSocket,
    handoff_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    ticket: Annotated[str, Query()],
) -> None:
    """Validate a media ticket and proxy browser signaling to the call engine."""
    await websocket.accept()
    result = await session.execute(
        select(HandoffRequestModel).where(HandoffRequestModel.id == handoff_id)
    )
    handoff = result.scalar_one_or_none()
    if not handoff or not handoff.media_session_id:
        await session.rollback()
        await websocket.close(code=4404, reason="handoff media session not found")
        return
    establishment_id = handoff.establishment_id
    # Release the initial lookup before any network I/O. Fresh checks use the
    # same bound database (including request/test overrides), not a new engine.
    sessions = async_sessionmaker(session.bind, expire_on_commit=False)
    await session.rollback()
    try:
        media_ticket = handoff_media_tickets.consume(
            ticket=ticket,
            establishment_id=establishment_id,
            handoff_id=handoff_id,
        )
    except PermissionError:
        await websocket.close(code=4403, reason="handoff media ticket scope mismatch")
        return
    except KeyError:
        await websocket.close(code=4401, reason="handoff media ticket invalid or expired")
        return

    try:
        scope = await _load_handoff_media_scope(sessions, media_ticket)
        if scope is None:
            raise _HandoffMediaRevokedError

        async def check_access() -> None:
            if await _load_handoff_media_scope(sessions, media_ticket) != scope:
                raise _HandoffMediaRevokedError

        accepted_payload = {
            "type": "handoff.signaling.accepted", "handoff_id": handoff_id,
            "media_session_id": media_ticket.media_session_id,
            "engine_handoff_id": scope.engine_handoff_id, "trace_id": scope.trace_id,
        }
        engine_ws_url = (
            _engine_signaling_ws_url(scope.signaling_url) if scope.signaling_url else None
        )
        if settings.call_engine_mode != "http" or not engine_ws_url:
            await websocket.send_json({
                "type": "error", "code": "handoff_media_unavailable",
                "message": "Handoff media requires a configured engine bridge",
                "handoff_id": handoff_id, "media_session_id": media_ticket.media_session_id,
                "trace_id": scope.trace_id,
            })
            await websocket.close(code=1011, reason="handoff media unavailable")
            return

        headers = {
            "Authorization": f"Bearer {settings.call_engine_service_bearer_token}",
            "X-Handoff-Id": handoff_id,
            "X-Media-Session-Id": media_ticket.media_session_id,
            "X-Trace-Id": scope.trace_id,
        }
        async with EngineSignalingConnection(
            engine_ws_url,
            additional_headers=headers,
            open_timeout=settings.call_engine_connect_timeout_seconds,
            close_timeout=settings.call_engine_connect_timeout_seconds,
        ) as engine_ws:
            # Ownership can change during a slow engine handshake.
            await check_access()
            async with asyncio.timeout(settings.call_engine_connect_timeout_seconds):
                await websocket.send_json(accepted_payload)
                await engine_ws.send(json.dumps(accepted_payload))

            async def browser_to_engine() -> None:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        await engine_ws.close()
                        return
                    await check_access()
                    if "text" in message:
                        await engine_ws.send(message["text"])
                    elif "bytes" in message:
                        await engine_ws.send(message["bytes"])

            async def engine_to_browser() -> None:
                async for message in engine_ws:
                    await check_access()
                    if isinstance(message, bytes):
                        await websocket.send_bytes(message)
                    else:
                        await websocket.send_text(message)

            async def watch_access() -> None:
                while True:
                    await asyncio.sleep(HANDOFF_MEDIA_CHECK_INTERVAL_SECONDS)
                    await check_access()

            tasks = {
                asyncio.create_task(browser_to_engine()),
                asyncio.create_task(engine_to_browser()),
                asyncio.create_task(watch_access()),
            }
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except _HandoffMediaRevokedError:
        await websocket.close(code=4403, reason="handoff media access revoked")
        return
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.close(code=1011, reason="handoff signaling proxy failed")
        return


@router.post("/handoffs/{handoff_id}/media-ticket", response_model=CallHandoffResponse)
async def refresh_handoff_media_ticket(
    handoff_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> CallHandoffResponse:
    """Issue a fresh one-time media ticket for the assigned operator."""
    handoff = await _load_operator_handoff(session, user, handoff_id)
    if handoff.assigned_operator_user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Handoff is not assigned")
    if handoff.status not in HANDOFF_MEDIA_STATUSES or not handoff.media_session_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_media_unavailable", "message": "Handoff media is unavailable"},
        )
    if _aware_utc(handoff.expires_at) <= datetime.now(UTC):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_expired", "message": "Handoff media session expired"},
        )
    return await _issue_handoff_media_response(session, handoff, user)


@router.post("/handoffs/{handoff_id}/cancel", response_model=HandoffQueueItem)
async def cancel_handoff(
    handoff_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> HandoffQueueItem:
    """Cancel a handoff request before it completes."""
    handoff = await _load_operator_handoff(session, user, handoff_id)
    if handoff.status in {"completed", "cancelled"}:
        return _handoff_to_queue_item(handoff)
    now = datetime.now(UTC)
    cancel_result = await session.execute(
        update(HandoffRequestModel)
        .where(
            HandoffRequestModel.id == handoff_id,
            HandoffRequestModel.establishment_id == handoff.establishment_id,
            HandoffRequestModel.status.notin_(("completed", "cancelled")),
            or_(
                HandoffRequestModel.assigned_operator_user_id.is_(None),
                HandoffRequestModel.assigned_operator_user_id == user.id,
                HandoffRequestModel.requested_by_user_id == user.id,
            ),
        )
        .values(
            status="cancelled",
            cancelled_at=now,
            lease_owner=None,
            locked_until=None,
        )
        .execution_options(synchronize_session=False)
    )
    if _rowcount(cancel_result) != 1:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "handoff_not_cancellable", "message": "Handoff cannot be cancelled"},
        )
    await session.refresh(handoff)
    await _release_handoff_operator(session, handoff, now)
    handoff = await _load_operator_handoff(session, user, handoff_id)
    if handoff.requested_by_user_id == user.id:
        await handoff_fallback_service.skip_fallback(
            session,
            handoff,
            reason="initiator_cancelled",
        )
    else:
        await handoff_fallback_service.schedule_fallback(
            session,
            handoff,
            reason="operator_cancelled",
            due_at=now,
        )
    _enqueue_call_event_publish(
        session,
        establishment_id=handoff.establishment_id,
        event_type="call.handoff.cancelled",
        data={"call_id": handoff.call_id, "handoff_id": handoff.id, "trace_id": handoff.trace_id},
    )
    await session.commit()
    handoff = await _load_operator_handoff(session, user, handoff_id)
    return _handoff_to_queue_item(handoff)


@router.post("/whatsapp/permissions", response_model=WhatsAppCallPermissionResponse)
async def request_whatsapp_call_permission(
    request: WhatsAppCallPermissionRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
) -> WhatsAppCallPermissionResponse:
    """Create or refresh a tenant-scoped WhatsApp outbound call permission."""
    if not settings.whatsapp_permission_requests_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "whatsapp_permission_requests_disabled",
                "message": "WhatsApp permission requests are disabled",
            },
        )
    _require_operator_access(user, establishment_id)
    now = datetime.now(UTC)
    result = await session.execute(
        select(WhatsAppCallPermission).where(
            WhatsAppCallPermission.establishment_id == establishment_id,
            WhatsAppCallPermission.phone_e164 == request.phone_e164,
            WhatsAppCallPermission.provider == request.provider,
        )
    )
    permission = result.scalar_one_or_none()
    if not permission:
        permission = WhatsAppCallPermission(
            id=f"wap_{uuid5(OUTBOUND_CALL_NAMESPACE, f'wap:{establishment_id}:{request.provider}:{request.phone_e164}').hex[:20]}",
            establishment_id=establishment_id,
            phone_e164=request.phone_e164,
            status="requested",
            provider=request.provider,
            source=request.source,
            provider_request_id=request.provider_request_id,
            requested_by_user_id=user.id,
            requested_at=now,
            granted_at=None,
            expires_at=None,
        )
        session.add(permission)
    else:
        permission.source = request.source
        permission.provider_request_id = request.provider_request_id
        permission.requested_by_user_id = user.id
        permission.requested_at = now
        permission.status = "requested"
        permission.granted_at = None
        permission.expires_at = None
        permission.revoked_at = None
        permission.revocation_reason = None
    _enqueue_call_event_publish(
        session,
        establishment_id=establishment_id,
        event_type="whatsapp.permission.requested",
        data={
            "permission_id": permission.id,
            "phone_e164": permission.phone_e164,
            "provider": permission.provider,
            "source": permission.source,
            "requested_by_user_id": user.id,
            "evidence": request.evidence,
        },
    )
    await session.commit()
    return _permission_to_response(permission)


@router.post(
    "/whatsapp/permissions/{phone_e164}/grant",
    response_model=WhatsAppCallPermissionResponse,
)
async def grant_whatsapp_call_permission(
    phone_e164: Annotated[str, Path()],
    request: WhatsAppCallPermissionGrantRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
) -> WhatsAppCallPermissionResponse:
    """Grant a WhatsApp outbound permission after provider/user evidence is verified."""
    if not settings.whatsapp_permission_requests_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "whatsapp_permission_requests_disabled",
                "message": "WhatsApp permission requests are disabled",
            },
        )
    _require_admin_access(user, establishment_id)
    now = datetime.now(UTC)
    permission = await _load_whatsapp_permission(
        session,
        establishment_id,
        phone_e164,
        request.provider,
    )
    permission.status = "granted"
    permission.source = request.source
    permission.provider_request_id = request.provider_request_id or permission.provider_request_id
    permission.granted_at = now
    permission.expires_at = request.expires_at
    permission.revoked_at = None
    permission.revocation_reason = None
    _enqueue_call_event_publish(
        session,
        establishment_id=establishment_id,
        event_type="whatsapp.permission.granted",
        data={
            "permission_id": permission.id,
            "phone_e164": permission.phone_e164,
            "provider": permission.provider,
            "source": permission.source,
            "granted_by_user_id": user.id,
            "evidence": request.evidence,
        },
    )
    await session.commit()
    return _permission_to_response(permission)


@router.get("/whatsapp/permissions/{phone_e164}", response_model=WhatsAppCallPermissionResponse)
async def get_whatsapp_call_permission(
    phone_e164: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    provider: Annotated[str, Query(pattern="^(meta|twilio|fake)$")] = "meta",
) -> WhatsAppCallPermissionResponse:
    """Read permission state without exposing provider credentials."""
    _require_establishment_access(user, establishment_id)
    permission = await _load_whatsapp_permission(session, establishment_id, phone_e164, provider)
    return _permission_to_response(permission)


@router.post(
    "/whatsapp/permissions/{phone_e164}/revoke",
    response_model=WhatsAppCallPermissionResponse,
)
async def revoke_whatsapp_call_permission(
    phone_e164: Annotated[str, Path()],
    request: WhatsAppCallPermissionRevokeRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    establishment_id: Annotated[str, Query()],
    provider: Annotated[str, Query(pattern="^(meta|twilio|fake)$")] = "meta",
) -> WhatsAppCallPermissionResponse:
    """Revoke a tenant-scoped WhatsApp outbound permission."""
    _require_operator_access(user, establishment_id)
    permission = await _load_whatsapp_permission(session, establishment_id, phone_e164, provider)
    permission.status = "revoked"
    permission.revoked_at = datetime.now(UTC)
    permission.revocation_reason = request.reason
    _enqueue_call_event_publish(
        session,
        establishment_id=establishment_id,
        event_type="whatsapp.permission.revoked",
        data={
            "permission_id": permission.id,
            "phone_e164": permission.phone_e164,
            "provider": permission.provider,
            "revoked_by_user_id": user.id,
            "reason": request.reason,
        },
    )
    await session.commit()
    return _permission_to_response(permission)


@router.get("/{call_id}", response_model=CallResponse)
async def get_call(
    call_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> CallResponse:
    """Get call details."""
    call = await _require_call_access(session, user, call_id)

    return _call_to_response(call)


@router.get("/{call_id}/transcript", response_model=TranscriptResponse)
async def get_call_transcript(
    call_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    cursor: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> TranscriptResponse:
    """Get call transcript with cursor pagination."""
    await _require_call_access(session, user, call_id)

    segments, next_cursor, is_complete = await call_service.get_transcript(
        session, call_id, cursor, limit
    )

    return TranscriptResponse(
        call_id=call_id,
        items=[
            TranscriptSegmentResponse(
                segment_id=s.segment_id,
                speaker=s.speaker,
                text=s.text,
                started_at=s.started_at,
                ended_at=s.ended_at,
                confidence=s.confidence,
            )
            for s in segments
        ],
        cursor=next_cursor,
        is_complete=is_complete,
    )


@router.get("/{call_id}/recording")
async def get_call_recording(
    call_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Get call recording URL."""
    call = await _require_call_access(session, user, call_id)
    recording = await call_service.get_recording(session, call_id)

    if not recording:
        return {
            "call_id": call_id,
            "status": call.recording_status,
            "recording_url": None,
            "content_type": None,
            "duration_seconds": None,
        }

    return {
        "call_id": call_id,
        "status": "available",
        "recording_url": (
            f"/api/v1/calls/{call_id}/recording/content"
            if recording.engine_recording_id
            else None
        ),
        "content_type": recording.content_type,
        "duration_seconds": recording.duration_seconds,
    }


@router.get("/{call_id}/recording/content")
async def get_call_recording_content(
    call_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> Response:
    """Proxy call recording content through tenant authorization."""
    call = await _require_call_access(session, user, call_id)
    recording = await call_service.get_recording(session, call_id)
    if call.recording_status != "available" or not recording:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="recording is not available",
        )
    if not recording.engine_recording_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="recording is not available through the call engine",
        )

    try:
        content = await get_call_engine_client().fetch_recording_content(recording.engine_recording_id)
    except CallEngineError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="recording content unavailable",
        ) from exc

    return Response(
        content=content.content,
        media_type=content.content_type,
        headers={
            "Content-Length": str(content.content_length),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{call_id}/tool-log")
async def get_call_tool_log(
    call_id: Annotated[str, Path()],
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> dict[str, Any]:
    """Get tool call log for a call."""
    await _require_call_access(session, user, call_id)
    logs = await call_service.get_tool_logs(session, call_id)

    return {
        "call_id": call_id,
        "items": [
            {
                "id": log.id,
                "tool_name": log.tool_name,
                "arguments": log.arguments,
                "result": log.result,
                "error": log.error,
                "occurred_at": log.occurred_at,
                "duration_ms": log.duration_ms,
            }
            for log in logs
        ],
    }


@router.post("/outbound", response_model=CallResponse, status_code=status.HTTP_201_CREATED)
async def initiate_outbound_call(
    request: OutboundCallRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
    response: Response,
    establishment_id: Annotated[str, Query()],
    idempotency_key_header: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> CallResponse:
    """Initiate an outbound call."""
    _require_operator_access(user, establishment_id)
    idempotency_key = _normalize_outbound_idempotency_key(
        request.idempotency_key,
        idempotency_key_header,
    )
    agent, version = await _resolve_outbound_agent_version(
        session,
        establishment_id=establishment_id,
        agent_id=request.agent_id,
        agent_version_id=request.agent_version_id,
    )
    eligibility = await evaluate_outbound_eligibility(
        session,
        establishment_id=establishment_id,
        to_e164=request.to_e164,
        provider=request.provider,
        channel=request.channel,
        lead_id=request.lead_id,
    )
    if eligibility.lead_not_found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Lead not found for this establishment",
        )
    if eligibility.lead_phone_mismatch:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Lead phone does not match outbound destination",
        )
    lead_context = _lead_context_from_lead(eligibility.lead)

    if not version.prompt or len(version.prompt) > MAX_ENGINE_PROMPT_CHARS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "agent_prompt_too_large", "max_characters": MAX_ENGINE_PROMPT_CHARS},
        )
    objective = None
    context = _outbound_context(
        agent=agent,
        version=version,
        lead_context=lead_context,
    )
    product_call_id = _stable_outbound_uuid(establishment_id, idempotency_key, "product")
    engine_idempotency_key = _engine_idempotency_key(establishment_id, idempotency_key)
    trace_id = f"trace_{uuid5(OUTBOUND_CALL_NAMESPACE, f'trace:{product_call_id}').hex}"
    request_fingerprint = _outbound_request_fingerprint(
        establishment_id=establishment_id,
        request=request,
        agent_id=agent.id,
        agent_version_id=version.id,
        objective=version.prompt,
        context=context,
    )
    if eligibility.denial_reason is not None:
        existing = await _existing_outbound_call_for_idempotency(
            session,
            establishment_id=establishment_id,
            idempotency_key=idempotency_key,
        )
        if existing is not None:
            if existing.outbound_request_fingerprint != request_fingerprint:
                raise _outbound_idempotency_conflict(
                    "outbound idempotency key already exists with different request"
                )
            if existing.outbound_dispatch_status == "dispatched":
                response.status_code = status.HTTP_200_OK
                return _call_to_response(existing)
            if _outbound_dispatch_is_in_flight(existing):
                response.status_code = status.HTTP_202_ACCEPTED
                return _call_to_response(existing)
        raise _outbound_policy_exception(eligibility.denial_reason)
    if request.channel == "whatsapp":
        await _require_whatsapp_call_permission(
            session,
            establishment_id=establishment_id,
            phone_e164=request.to_e164,
            provider=request.provider,
        )
    # Validation (including authentication) has only read product state. End
    # that transaction before awaiting the per-key lock: a waiting SQLite reader
    # would otherwise prevent the lock holder from committing its reservation.
    await session.commit()
    async with _outbound_dispatch_lock(establishment_id, idempotency_key):
        try:
            call, created = await call_service.reserve_outbound_call(
                session,
                establishment_id=establishment_id,
                provider=request.provider,
                from_e164=request.from_e164 or "",
                to_e164=request.to_e164,
                agent_id=agent.id,
                agent_version_id=version.id,
                campaign_id=request.campaign_id,
                lead_id=request.lead_id,
                product_call_id=product_call_id,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                channel=request.channel,
            )
            service_timezone = None
            if created or not (
                call.outbound_dispatch_status == "dispatched" or _outbound_dispatch_is_in_flight(call)
            ):
                service_timezone = await pin_call_service_timezone(session, call, new_call=created)
            await session.commit()
        except CallEngineEventConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "outbound_idempotency_conflict",
                    "message": str(exc),
                },
            ) from exc

        if not created and call.outbound_dispatch_status == "dispatched":
            response.status_code = status.HTTP_200_OK
            return _call_to_response(call)
        if not created and _outbound_dispatch_is_in_flight(call):
            response.status_code = status.HTTP_202_ACCEPTED
            return _call_to_response(call)

        call = await call_service.mark_outbound_dispatching(session, call)
        await session.commit()

    engine_client = get_call_engine_client()

    try:
        engine_result = await engine_client.start_outbound_call(
            StartOutboundCallCommand(
                product_call_id=call.product_call_id or product_call_id,
                tenant_id=establishment_id,
                agent_id=agent.id,
                agent_version_id=version.id,
                to_number=request.to_e164,
                from_number=request.from_e164,
                trace_id=trace_id,
                objective=objective,
                context=context,
                service_timezone=service_timezone,
                metadata={
                    "campaign_id": request.campaign_id,
                    "lead_id": request.lead_id,
                    "provider": request.provider,
                    "channel": request.channel,
                    "agent_name": agent.name,
                    "agent_version_name": version.name,
                    "lead_context": lead_context,
                    "call_plan_prompt": version.prompt,
                    "prompt_sha256": hashlib.sha256(version.prompt.encode("utf-8")).hexdigest(),
                    "model_config": version.model_config,
                    "tools_config": version.tools_config,
                },
            ),
            idempotency_key=engine_idempotency_key,
        )
    except CallEngineError as exc:
        await call_service.mark_outbound_dispatch_failed(session, call, error=str(exc))
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    if engine_result.provider != request.provider:
        await call_service.mark_outbound_dispatch_failed(
            session,
            call,
            error="manual_provider_mismatch",
        )
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "manual_provider_mismatch",
                "message": "Call engine returned a different provider than requested",
            },
        )

    try:
        if engine_result.accepted_pending:
            call = await call_service.mark_outbound_dispatch_pending(
                session,
                call,
                engine_call_id=engine_result.engine_call_id,
                provider=engine_result.provider,
                engine_status=engine_result.status,
            )
            response.status_code = (
                status.HTTP_200_OK
                if call.outbound_dispatch_status == "dispatched"
                else status.HTTP_202_ACCEPTED
            )
        else:
            call = await call_service.mark_outbound_dispatch_accepted(
                session,
                call,
                engine_call_id=engine_result.engine_call_id,
                provider=engine_result.provider,
                provider_call_sid=engine_result.provider_call_sid,
                engine_status=engine_result.status,
                dispatched_at=engine_result.created_at,
            )
        await session.commit()
    except CallEngineEventConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "outbound_dispatch_conflict",
                "message": str(exc),
            },
        ) from exc

    return _call_to_response(call)


@router.post("/{call_id}/handoff", response_model=CallHandoffResponse)
async def handoff_call(
    call_id: Annotated[str, Path()],
    request: CallHandoffRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    user: Annotated[User, Depends(get_current_user)],
) -> CallHandoffResponse:
    """Create or reuse a warm handoff queue item for an active call."""
    if not settings.operator_handoff_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "operator_handoff_disabled",
                "message": "Operator handoff is disabled",
            },
        )

    call = await _require_call_access(session, user, call_id, operator=True)

    if call.status != "in_progress":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "invalid_call_state",
                "message": "Can only handoff active calls",
            },
        )
    policy_result = await session.execute(
        select(EstablishmentTelephonyPolicy).where(
            EstablishmentTelephonyPolicy.establishment_id == call.establishment_id
        )
    )
    policy = policy_result.scalar_one_or_none()
    fallback_mode = "crm_callback_task" if call.channel == "whatsapp" else "pstn_cold_transfer"
    handoff_e164 = policy.handoff_e164 if policy else None
    if fallback_mode == "pstn_cold_transfer" and not handoff_e164:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "handoff_not_configured",
                "message": "No handoff number configured",
            },
        )

    idempotency_key = request.idempotency_key or _stable_outbound_uuid(
        call.establishment_id,
        call.id,
        "handoff",
    )
    now = datetime.now(UTC)
    existing = await _existing_handoff_for_idempotency(
        session,
        establishment_id=call.establishment_id,
        idempotency_key=idempotency_key,
    )
    if existing:
        _require_same_handoff_request(existing, call_id=call.id, request=request)
        return _handoff_response(existing, existing.call_id)

    handoff_id = f"hof_{uuid5(OUTBOUND_CALL_NAMESPACE, f'hof:{call.establishment_id}:{idempotency_key}').hex[:20]}"
    trace_id = f"trace_{uuid5(OUTBOUND_CALL_NAMESPACE, f'handoff:{handoff_id}').hex}"
    handoff = HandoffRequestModel(
        id=handoff_id,
        establishment_id=call.establishment_id,
        call_id=call.id,
        requested_by_user_id=user.id,
        idempotency_key=idempotency_key,
        status="queued",
        mode=request.mode,
        fallback_mode=fallback_mode,
        handoff_e164=handoff_e164,
        reason=request.reason,
        trace_id=trace_id,
        expires_at=now + timedelta(seconds=_setting_int("handoff_queue_timeout_seconds", 120)),
        fallback_status="pending",
        fallback_next_attempt_at=now + timedelta(seconds=_setting_int("handoff_queue_timeout_seconds", 120)),
    )
    nested = await session.begin_nested()
    try:
        session.add(handoff)
        await session.flush([handoff])
    except IntegrityError:
        await nested.rollback()
        existing = await _existing_handoff_for_idempotency(
            session,
            establishment_id=call.establishment_id,
            idempotency_key=idempotency_key,
        )
        if existing is None:
            raise
        _require_same_handoff_request(existing, call_id=call.id, request=request)
        return _handoff_response(existing, existing.call_id)
    await nested.commit()

    await call_service.add_call_event(
        session,
        call_id=call.id,
        event_type="call.handoff.requested",
        occurred_at=now,
        idempotency_key=f"handoff:{handoff.id}:requested",
        payload={
            "handoff_id": handoff.id,
            "fallback_mode": fallback_mode,
            "handoff_e164": handoff_e164,
            "reason": request.reason,
            "trace_id": trace_id,
        },
    )
    _enqueue_call_event_publish(
        session,
        establishment_id=call.establishment_id,
        event_type="call.handoff.requested",
        data={"call_id": call.id, "handoff_id": handoff.id, "trace_id": trace_id},
    )
    await session.commit()

    return _handoff_response(handoff, handoff.call_id)
