"""Call service - call management and artifacts."""

import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, desc, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import (
    Call,
    CallEngineEventInbox,
    CallEvent,
    CallRecording,
    CallSummary,
    CallToolLog,
    CallTranscriptSegment,
    PostCallJob,
)
from control_plane.schemas.ingest import (
    CallEngineEventEnvelope,
    call_engine_event_channel,
    parse_call_engine_event,
)
from control_plane.services.call_policy import (
    CallPolicyBindingError,
    resolve_call_policy_version,
)

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"completed", "failed", "busy", "no_answer", "cancelled"}
ENGINE_EVENT_PROJECTION_BATCH_SIZE = 100


class CallEngineEventConflictError(RuntimeError):
    """A call-engine event conflicts with an existing projection/inbox invariant."""


class CallService:
    """Service for managing calls and their artifacts."""

    async def create_call(
        self,
        session: AsyncSession,
        establishment_id: str,
        provider: str,
        provider_call_sid: str | None,
        direction: str,
        from_e164: str,
        to_e164: str,
        channel: str = "pstn",
        agent_id: str | None = None,
        agent_version_id: str | None = None,
        runtime_id: str | None = None,
        campaign_id: str | None = None,
        lead_id: str | None = None,
        product_call_id: str | None = None,
        engine_call_id: str | None = None,
    ) -> Call:
        """Create a new call record."""
        call = Call(
            id=f"call_{uuid4().hex[:12]}",
            establishment_id=establishment_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider=provider,
            channel=channel,
            provider_call_sid=provider_call_sid,
            direction=direction,
            from_e164=from_e164,
            to_e164=to_e164,
            agent_id=agent_id,
            agent_version_id=agent_version_id,
            runtime_id=runtime_id,
            campaign_id=campaign_id,
            lead_id=lead_id,
            status="queued",
            transcript_status="pending",
            recording_status="pending",
            post_call_status="pending",
        )
        session.add(call)
        await session.flush()
        return call

    async def reserve_outbound_call(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        provider: str,
        from_e164: str,
        to_e164: str,
        agent_id: str,
        agent_version_id: str,
        campaign_id: str | None,
        lead_id: str | None,
        product_call_id: str,
        idempotency_key: str,
        request_fingerprint: str,
        channel: str = "pstn",
    ) -> tuple[Call, bool]:
        """Reserve an outbound call before dispatching to the call engine."""
        result = await session.execute(
            select(Call).where(
                Call.establishment_id == establishment_id,
                Call.outbound_idempotency_key == idempotency_key,
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            if existing.outbound_request_fingerprint != request_fingerprint:
                raise CallEngineEventConflictError(
                    "outbound idempotency key already exists with different request"
                )
            if str(existing.establishment_id) != str(establishment_id):
                raise CallEngineEventConflictError(
                    "outbound idempotency key already belongs to another establishment"
                )
            return existing, False

        try:
            async with session.begin_nested():
                call = Call(
                    id=f"call_{uuid4().hex[:12]}",
                    establishment_id=establishment_id,
                    product_call_id=product_call_id,
                    engine_call_id=None,
                    provider=provider,
                    channel=channel,
                    provider_call_sid=None,
                    direction="outbound",
                    from_e164=from_e164,
                    to_e164=to_e164,
                    agent_id=agent_id,
                    agent_version_id=agent_version_id,
                    campaign_id=campaign_id,
                    lead_id=lead_id,
                    status="queued",
                    transcript_status="pending",
                    recording_status="pending",
                    post_call_status="pending",
                    outbound_idempotency_key=idempotency_key,
                    outbound_request_fingerprint=request_fingerprint,
                    outbound_dispatch_status="reserved",
                )
                session.add(call)
                await session.flush()
        except IntegrityError as exc:
            result = await session.execute(
                select(Call).where(
                    Call.establishment_id == establishment_id,
                    Call.outbound_idempotency_key == idempotency_key,
                )
            )
            existing = result.scalar_one_or_none()
            if existing:
                if existing.outbound_request_fingerprint != request_fingerprint:
                    raise CallEngineEventConflictError(
                        "outbound idempotency key already exists with different request"
                    ) from exc
                return existing, False
            raise
        return call, True

    async def mark_outbound_dispatch_accepted(
        self,
        session: AsyncSession,
        call: Call,
        *,
        engine_call_id: str,
        provider: str,
        provider_call_sid: str | None,
        engine_status: str,
        dispatched_at: datetime,
    ) -> Call:
        """Commit successful engine acceptance onto a reserved outbound call."""
        refreshed = await session.scalar(
            select(Call)
            .where(Call.id == call.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if refreshed is None:
            raise CallEngineEventConflictError("outbound call disappeared during dispatch")
        call = refreshed
        if call.engine_call_id and call.engine_call_id != engine_call_id:
            raise CallEngineEventConflictError("outbound call already has a different engine id")
        if call.provider_call_sid and provider_call_sid and call.provider_call_sid != provider_call_sid:
            raise CallEngineEventConflictError("outbound call already has a different provider sid")

        call.engine_call_id = engine_call_id
        call.provider = provider
        if provider_call_sid:
            call.provider_call_sid = provider_call_sid
        call.status = _reconcile_call_status(call.status, _status_for_engine_acceptance(engine_status))
        call.outbound_dispatch_status = "dispatched"
        call.outbound_dispatch_error = None
        call.outbound_dispatched_at = call.outbound_dispatched_at or dispatched_at
        await session.flush()
        return call

    async def mark_outbound_dispatch_pending(
        self,
        session: AsyncSession,
        call: Call,
        *,
        engine_call_id: str,
        provider: str,
        engine_status: str,
    ) -> Call:
        """Persist engine identity while provider placement is still reconciling."""
        refreshed = await session.scalar(
            select(Call)
            .where(Call.id == call.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if refreshed is None:
            raise CallEngineEventConflictError("outbound call disappeared during dispatch")
        call = refreshed
        if call.engine_call_id and call.engine_call_id != engine_call_id:
            raise CallEngineEventConflictError("outbound call already has a different engine id")
        if call.outbound_dispatch_status == "dispatched":
            return call

        call.engine_call_id = engine_call_id
        call.provider = provider
        call.status = "queued" if engine_status == "created" else engine_status
        call.outbound_dispatch_status = "dispatching"
        call.outbound_dispatch_error = None
        await session.flush()
        return call

    async def mark_outbound_dispatching(self, session: AsyncSession, call: Call) -> Call:
        """Mark a reserved outbound call as having an in-flight dispatch attempt."""
        call.outbound_dispatch_status = "dispatching"
        call.outbound_dispatch_error = None
        await session.flush()
        return call

    async def mark_outbound_dispatch_failed(
        self,
        session: AsyncSession,
        call: Call,
        *,
        error: str,
    ) -> Call:
        """Record an uncertain dispatch failure without changing call lifecycle state."""
        call.outbound_dispatch_status = "dispatch_failed"
        call.outbound_dispatch_error = error[:255]
        await session.flush()
        return call

    async def get_call_by_sid(
        self, session: AsyncSession, provider_call_sid: str
    ) -> Call | None:
        """Get a call by provider call SID."""
        if not provider_call_sid:
            return None
        result = await session.execute(
            select(Call).where(Call.provider_call_sid == provider_call_sid)
        )
        return result.scalar_one_or_none()

    async def get_call_by_engine_identity(
        self,
        session: AsyncSession,
        *,
        product_call_id: str | None = None,
        engine_call_id: str | None = None,
        provider_call_sid: str | None = None,
        for_update: bool = False,
    ) -> Call | None:
        """Get a call by one of the versioned engine identity fields."""
        predicates = []
        if product_call_id:
            predicates.append(Call.product_call_id == product_call_id)
        if engine_call_id:
            predicates.append(Call.engine_call_id == engine_call_id)
        if provider_call_sid:
            predicates.append(Call.provider_call_sid == provider_call_sid)
        if not predicates:
            return None

        statement = select(Call).where(or_(*predicates))
        bind = session.get_bind()
        if for_update and bind.dialect.name == "postgresql":
            # Canonical sessions disable autoflush. Preserve pending local writes
            # before refreshing a cached projection after a competing lock holder.
            await session.flush()
            statement = statement.with_for_update().execution_options(populate_existing=True)
        result = await session.execute(statement)
        calls = result.scalars().all()
        if len(calls) > 1:
            raise CallEngineEventConflictError("engine identity matches multiple calls")
        return calls[0] if calls else None

    async def get_call(self, session: AsyncSession, call_id: str) -> Call | None:
        """Get a call by ID."""
        result = await session.execute(
            select(Call).where(Call.id == call_id)
        )
        return result.scalar_one_or_none()

    async def update_call_status(
        self,
        session: AsyncSession,
        call_id: str,
        status: str,
        **kwargs: Any,
    ) -> Call | None:
        """Update call status and optional fields."""
        call = await self.get_call(session, call_id)
        if not call:
            return None

        call.status = status
        for key, value in kwargs.items():
            if hasattr(call, key):
                setattr(call, key, value)

        await session.flush()
        return call

    async def store_engine_event(
        self,
        session: AsyncSession,
        *,
        event_id: str,
        call_id: str | None,
        product_call_id: str,
        engine_call_id: str,
        provider_call_sid: str | None,
        event_type: str,
        sequence: int,
        tenant_id: str,
        trace_id: str,
        occurred_at: datetime,
        raw_event: dict[str, Any],
        projection_status: str,
    ) -> tuple[CallEngineEventInbox, bool]:
        """Store a raw engine event by event_id, returning whether it was newly inserted."""
        result = await session.execute(
            select(CallEngineEventInbox).where(CallEngineEventInbox.event_id == event_id)
        )
        existing = result.scalar_one_or_none()
        if existing:
            if existing.raw_event != raw_event:
                raise CallEngineEventConflictError(
                    f"event_id {event_id} already exists with different payload"
                )
            return existing, False

        result = await session.execute(
            select(CallEngineEventInbox).where(
                CallEngineEventInbox.engine_call_id == engine_call_id,
                CallEngineEventInbox.sequence == sequence,
            )
        )
        sequence_conflict = result.scalar_one_or_none()
        if sequence_conflict:
            raise CallEngineEventConflictError(
                f"engine_call_id {engine_call_id} already has sequence {sequence}"
            )

        inbox_event = CallEngineEventInbox(
            event_id=event_id,
            call_id=call_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid=provider_call_sid,
            event_type=event_type,
            sequence=sequence,
            tenant_id=tenant_id,
            trace_id=trace_id,
            occurred_at=occurred_at,
            raw_event=raw_event,
            projection_status=projection_status,
        )
        try:
            async with session.begin_nested():
                session.add(inbox_event)
                await session.flush()
        except IntegrityError as exc:
            result = await session.execute(
                select(CallEngineEventInbox).where(CallEngineEventInbox.event_id == event_id)
            )
            existing = result.scalar_one_or_none()
            if existing:
                if existing.raw_event != raw_event:
                    raise CallEngineEventConflictError(
                        f"event_id {event_id} already exists with different payload"
                    ) from exc
                return existing, False

            result = await session.execute(
                select(CallEngineEventInbox).where(
                    CallEngineEventInbox.engine_call_id == engine_call_id,
                    CallEngineEventInbox.sequence == sequence,
                )
            )
            sequence_conflict = result.scalar_one_or_none()
            if sequence_conflict:
                raise CallEngineEventConflictError(
                    f"engine_call_id {engine_call_id} already has sequence {sequence}"
                ) from exc

            raise CallEngineEventConflictError("call-engine inbox insert conflicted") from exc
        return inbox_event, True

    async def apply_engine_event_projection(
        self,
        session: AsyncSession,
        envelope: CallEngineEventEnvelope,
    ) -> tuple[Call, bool]:
        """Apply one validated engine event to the product projection."""
        product_call_id = str(envelope.product_call_id)
        engine_call_id = str(envelope.engine_call_id)
        provider_call_sid = envelope.provider_call_sid
        channel = call_engine_event_channel(envelope)

        call = await self.get_call_by_engine_identity(
            session,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid=provider_call_sid,
            for_update=True,
        )

        if call:
            identities = {
                "product_call_id": product_call_id,
                "engine_call_id": engine_call_id,
                "provider_call_sid": provider_call_sid,
            }
            for field_name, incoming in identities.items():
                existing = getattr(call, field_name)
                if incoming and existing and existing != incoming:
                    raise CallEngineEventConflictError(
                        f"{field_name} mismatch for call {call.id}"
                    )
            if str(call.establishment_id) != envelope.tenant_id:
                raise CallEngineEventConflictError(
                    f"tenant mismatch for call {call.id}"
                )
            if envelope.event_type == "call.created":
                await _validate_existing_call_policy_binding(session, call, envelope)
            if envelope.event_type == "call.handoff" and (
                call.provider != envelope.provider or call.channel != channel
            ):
                raise CallEngineEventConflictError(
                    f"handoff cannot change original call transport for call {call.id}"
                )
            if envelope.sequence <= call.projected_sequence:
                return call, False
        else:
            if envelope.event_type != "call.created":
                raise CallEngineEventConflictError(
                    "first projected event for an unknown call must be call.created"
                )
            payload = envelope.payload
            await _validate_call_policy_binding(
                session,
                establishment_id=envelope.tenant_id,
                agent_id=_policy_id(payload["agent_id"]),
                agent_version_id=_policy_id(payload.get("agent_version_id")),
            )
            call = await self.create_call(
                session,
                establishment_id=envelope.tenant_id,
                provider=envelope.provider,
                channel=channel,
                provider_call_sid=provider_call_sid,
                direction=payload["direction"],
                from_e164=payload["from_e164"],
                to_e164=payload["to_e164"],
                agent_id=payload["agent_id"],
                agent_version_id=payload.get("agent_version_id"),
                runtime_id=payload.get("runtime_id"),
                product_call_id=product_call_id,
                engine_call_id=engine_call_id,
            )

        if not call.product_call_id:
            call.product_call_id = product_call_id
        if not call.engine_call_id:
            call.engine_call_id = engine_call_id
        if provider_call_sid and not call.provider_call_sid:
            call.provider_call_sid = provider_call_sid
        call.provider = envelope.provider
        call.channel = channel

        if (
            envelope.event_type == "call.created"
            and call.direction == "outbound"
            and call.outbound_dispatch_status == "dispatching"
        ):
            call.outbound_dispatch_status = "dispatched"
            call.outbound_dispatch_error = None
            call.outbound_dispatched_at = envelope.occurred_at

        projected = await self._reduce_engine_event(session, call, envelope)
        if projected:
            await self.add_call_event(
                session,
                call_id=call.id,
                event_type=envelope.event_type,
                occurred_at=envelope.occurred_at,
                idempotency_key=str(envelope.event_id),
                payload=envelope.payload,
            )
            call.projected_sequence = envelope.sequence
            await session.flush()
        return call, projected

    async def project_available_engine_events(
        self,
        session: AsyncSession,
        *,
        engine_call_id: str,
    ) -> tuple[Call | None, int, int | None]:
        """Project the pending contiguous suffix under the call's current watermark."""
        first_events = await self._get_engine_inbox_events(session, engine_call_id, limit=1)
        if not first_events:
            return None, 0, None

        first_envelope = parse_call_engine_event(first_events[0].raw_event)
        call = await self.get_call_by_engine_identity(
            session,
            product_call_id=str(first_envelope.product_call_id),
            engine_call_id=str(first_envelope.engine_call_id),
            provider_call_sid=first_envelope.provider_call_sid,
            for_update=True,
        )
        expected_sequence = call.projected_sequence + 1 if call else 1
        projected_count = 0

        while True:
            # Read after acquiring the call lock: a previous projector may have
            # committed both a new watermark and the event that fills a gap.
            inbox_events = await self._get_engine_inbox_events(
                session,
                engine_call_id,
                after_sequence=expected_sequence - 1,
                limit=ENGINE_EVENT_PROJECTION_BATCH_SIZE,
            )
            if not inbox_events:
                break

            gap_found = False
            for inbox_event in inbox_events:
                if inbox_event.sequence > expected_sequence:
                    gap_found = True
                    break

                envelope = parse_call_engine_event(inbox_event.raw_event)
                call, projected = await self.apply_engine_event_projection(session, envelope)
                inbox_event.call_id = call.id
                inbox_event.projection_status = "projected" if projected else "stored"
                projected_count += int(projected)
                expected_sequence += 1

            if gap_found or len(inbox_events) < ENGINE_EVENT_PROJECTION_BATCH_SIZE:
                break

        await session.flush()
        projected_sequence = call.projected_sequence if call else None
        return call, projected_count, projected_sequence

    async def replay_engine_events(
        self,
        session: AsyncSession,
        *,
        engine_call_id: str,
    ) -> tuple[Call, int]:
        """Rebuild one call projection from its raw inbox events in sequence order."""
        first_events = await self._get_engine_inbox_events(session, engine_call_id, limit=1)
        if not first_events:
            raise CallEngineEventConflictError(f"engine_call_id {engine_call_id} has no events")

        first = parse_call_engine_event(first_events[0].raw_event)
        call = await self.get_call_by_engine_identity(
            session,
            product_call_id=str(first.product_call_id),
            engine_call_id=str(first.engine_call_id),
            provider_call_sid=first.provider_call_sid,
            for_update=True,
        )
        # A competing ingest may commit newer events while this replay waits
        # for the call lock. Only the post-lock history can safely rebuild it.
        inbox_events = await self._get_engine_inbox_events(session, engine_call_id)
        expected_sequence = 1
        for inbox_event in inbox_events:
            if inbox_event.sequence != expected_sequence:
                raise CallEngineEventConflictError(
                    f"engine_call_id {engine_call_id} has sequence gap before "
                    f"{inbox_event.sequence}; expected {expected_sequence}"
                )
            expected_sequence += 1

        envelopes = [
            parse_call_engine_event(inbox_event.raw_event)
            for inbox_event in inbox_events
        ]
        if envelopes[0].event_type != "call.created":
            raise CallEngineEventConflictError(
                "canonical replay requires sequence 1 to be call.created"
            )

        if call:
            await self._reset_engine_projection(session, call, envelopes)

        replayed_count = 0
        for inbox_event, envelope in zip(inbox_events, envelopes, strict=True):
            call, projected = await self.apply_engine_event_projection(session, envelope)
            inbox_event.call_id = call.id
            inbox_event.projection_status = "projected" if projected else "stored"
            replayed_count += int(projected)

        if call is None:
            raise CallEngineEventConflictError("replay did not produce a call projection")
        await session.flush()
        return call, replayed_count

    async def _get_engine_inbox_events(
        self,
        session: AsyncSession,
        engine_call_id: str,
        *,
        after_sequence: int | None = None,
        limit: int | None = None,
    ) -> list[CallEngineEventInbox]:
        statement = (
            select(CallEngineEventInbox)
            .where(CallEngineEventInbox.engine_call_id == engine_call_id)
            .order_by(CallEngineEventInbox.sequence)
        )
        if after_sequence is not None:
            statement = statement.where(CallEngineEventInbox.sequence > after_sequence)
        if limit is not None:
            statement = statement.limit(limit)
        result = await session.execute(statement)
        return list(result.scalars().all())

    async def _reset_engine_projection(
        self,
        session: AsyncSession,
        call: Call,
        envelopes: list[CallEngineEventEnvelope],
    ) -> None:
        event_ids = [str(envelope.event_id) for envelope in envelopes]
        tool_idempotency_keys: list[str] = []
        recording_ids: list[str] = []
        for envelope in envelopes:
            if envelope.event_type == "tool.started":
                tool_idempotency_keys.append(str(envelope.payload["invocation_id"]))
            elif envelope.event_type == "tool.completed":
                tool_idempotency_keys.append(f"{envelope.payload['invocation_id']}:completed")
            elif envelope.event_type == "recording.available":
                recording_ids.append(envelope.payload["recording_id"])

        await session.execute(delete(CallEvent).where(CallEvent.idempotency_key.in_(event_ids)))
        await session.execute(
            delete(CallTranscriptSegment).where(
                CallTranscriptSegment.idempotency_key.in_(event_ids)
            )
        )
        if tool_idempotency_keys:
            await session.execute(
                delete(CallToolLog).where(CallToolLog.idempotency_key.in_(tool_idempotency_keys))
            )
        if recording_ids:
            await session.execute(
                delete(CallRecording).where(CallRecording.engine_recording_id.in_(recording_ids))
            )

        existing_summary = await self.get_summary(session, call.id)
        call.status = "queued"
        call.started_at = None
        call.answered_at = None
        call.ended_at = None
        call.duration_seconds = None
        call.hangup_by = None
        call.final_status = None
        call.projected_sequence = 0
        call.transcript_status = "pending"
        call.recording_status = "pending"
        call.post_call_status = "available" if existing_summary else "pending"
        await session.flush()

    async def _reduce_engine_event(
        self,
        session: AsyncSession,
        call: Call,
        envelope: CallEngineEventEnvelope,
    ) -> bool:
        """Reduce one event into call projection and artifacts."""
        event_type = envelope.event_type
        payload = envelope.payload
        next_status = _status_for_engine_event(event_type, payload)

        if call.status in TERMINAL_STATUSES and next_status is not None:
            if next_status in TERMINAL_STATUSES and next_status != call.status:
                raise CallEngineEventConflictError(
                    f"terminal call {call.id} cannot transition from {call.status} to {next_status}"
                )
            return False

        if next_status:
            call.status = next_status

        if event_type == "call.created":
            call.started_at = call.started_at or envelope.occurred_at
        elif event_type == "call.ringing":
            ringing_at = _parse_engine_datetime(payload.get("ringing_at"))
            call.started_at = call.started_at or ringing_at or envelope.occurred_at
        elif event_type == "call.in_progress":
            call.started_at = _parse_engine_datetime(payload["started_at"])
        elif event_type == "call.answered":
            call.answered_at = _parse_engine_datetime(payload["answered_at"])
            call.started_at = call.started_at or call.answered_at
        elif event_type == "call.ended":
            call.ended_at = _parse_engine_datetime(payload["ended_at"])
            call.duration_seconds = payload["duration_seconds"]
            call.hangup_by = payload.get("hangup_by")
            call.final_status = payload.get("provider_status") or payload["status"]
            _ensure_terminal_artifact_states(call)
            await self.ensure_post_call_job(session, call)
        elif event_type == "call.failed":
            call.ended_at = _parse_engine_datetime(payload["ended_at"])
            call.final_status = payload.get("provider_status") or payload["failure_class"]
            _ensure_terminal_artifact_states(call)
            await self.ensure_post_call_job(session, call)
        elif event_type == "transcript.segment":
            await self.add_transcript_segment(
                session,
                call_id=call.id,
                segment_id=payload["segment_id"],
                speaker=payload["speaker"],
                text=payload["text"],
                started_at=_require_engine_datetime(payload["started_at"]),
                ended_at=_require_engine_datetime(payload["ended_at"]),
                confidence=payload.get("confidence"),
                idempotency_key=str(envelope.event_id),
            )
            call.transcript_status = "available"
        elif event_type == "tool.started":
            await self.add_tool_log(
                session,
                call_id=call.id,
                tool_name=payload["tool_name"],
                occurred_at=_require_engine_datetime(payload["started_at"]),
                idempotency_key=str(payload["invocation_id"]),
                arguments=payload.get("arguments"),
            )
        elif event_type == "tool.completed":
            await self.add_tool_log(
                session,
                call_id=call.id,
                tool_name=payload["tool_name"],
                occurred_at=_require_engine_datetime(payload["completed_at"]),
                idempotency_key=f"{payload['invocation_id']}:completed",
                result=payload.get("result"),
                error=payload.get("error"),
                duration_ms=payload["duration_ms"],
            )
        elif event_type == "recording.available":
            existing_recording = await self.get_recording(session, call.id)
            if not existing_recording:
                await self.add_recording(
                    session,
                    call_id=call.id,
                    engine_recording_id=payload["recording_id"],
                    recording_url=payload["artifact_uri"],
                    storage_provider="call-engine",
                    content_type=payload["content_type"],
                    duration_seconds=payload.get("duration_seconds"),
                    file_size_bytes=payload.get("size_bytes"),
                )
            call.recording_status = "available"
        elif event_type == "runtime.error":
            component = payload.get("component")
            if component == "recording":
                call.recording_status = "failed"
            elif component == "post_call":
                call.post_call_status = "failed"
            elif component == "stt":
                call.transcript_status = "failed"

        return True

    async def get_active_calls(
        self,
        session: AsyncSession,
        establishment_id: str | None = None,
        establishment_ids: list[str] | None = None,
    ) -> list[Call]:
        """Get all active calls, optionally filtered by establishment."""
        query = select(Call).where(
            Call.status.in_(["queued", "ringing", "in_progress"])
        )
        if establishment_id:
            query = query.where(Call.establishment_id == establishment_id)
        elif establishment_ids is not None:
            if not establishment_ids:
                return []
            query = query.where(Call.establishment_id.in_(establishment_ids))
        query = query.order_by(desc(Call.started_at))

        result = await session.execute(query)
        return list(result.scalars().all())

    async def get_calls(
        self,
        session: AsyncSession,
        establishment_id: str,
        agent_id: str | None = None,
        status: str | None = None,
        direction: str | None = None,
        from_date: datetime | None = None,
        to_date: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Call], int]:
        """Get calls with filters and pagination."""
        query = select(Call).where(Call.establishment_id == establishment_id)

        if agent_id:
            query = query.where(Call.agent_id == agent_id)
        if status:
            query = query.where(Call.status == status)
        if direction:
            query = query.where(Call.direction == direction)
        if from_date:
            query = query.where(Call.started_at >= from_date)
        if to_date:
            query = query.where(Call.started_at <= to_date)

        # Get total count
        count_query = select(func.count()).select_from(query.subquery())
        total = (await session.execute(count_query)).scalar() or 0

        # Get paginated results
        query = query.order_by(desc(Call.started_at)).offset(offset).limit(limit)
        result = await session.execute(query)

        return list(result.scalars().all()), total

    async def add_call_event(
        self,
        session: AsyncSession,
        call_id: str,
        event_type: str,
        occurred_at: datetime,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
    ) -> CallEvent | None:
        """Add a call event (idempotent)."""
        # Check for existing event with same idempotency key
        result = await session.execute(
            select(CallEvent).where(CallEvent.idempotency_key == idempotency_key)
        )
        existing = result.scalar_one_or_none()
        if existing:
            logger.debug(f"Duplicate event ignored: {idempotency_key}")
            return existing

        event = CallEvent(
            id=f"evt_{uuid4().hex[:12]}",
            call_id=call_id,
            event_type=event_type,
            occurred_at=occurred_at,
            idempotency_key=idempotency_key,
            payload=payload,
        )
        session.add(event)
        await session.flush()
        return event

    async def add_transcript_segment(
        self,
        session: AsyncSession,
        call_id: str,
        segment_id: str,
        speaker: str,
        text: str,
        started_at: datetime,
        ended_at: datetime,
        idempotency_key: str,
        confidence: float | None = None,
    ) -> CallTranscriptSegment | None:
        """Add a transcript segment (idempotent)."""
        # Check for existing segment
        result = await session.execute(
            select(CallTranscriptSegment).where(
                CallTranscriptSegment.idempotency_key == idempotency_key
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            return existing

        segment = CallTranscriptSegment(
            id=f"seg_{uuid4().hex[:12]}",
            call_id=call_id,
            segment_id=segment_id,
            speaker=speaker,
            text=text,
            started_at=started_at,
            ended_at=ended_at,
            confidence=confidence,
            idempotency_key=idempotency_key,
        )
        session.add(segment)
        await session.flush()
        return segment

    async def get_transcript(
        self,
        session: AsyncSession,
        call_id: str,
        cursor: str | None = None,
        limit: int = 100,
    ) -> tuple[list[CallTranscriptSegment], str | None, bool]:
        """Get transcript segments with cursor pagination."""
        query = select(CallTranscriptSegment).where(
            CallTranscriptSegment.call_id == call_id
        )

        if cursor:
            # Cursor is the segment_id to start after
            query = query.where(CallTranscriptSegment.segment_id > cursor)

        query = query.order_by(CallTranscriptSegment.started_at).limit(limit + 1)
        result = await session.execute(query)
        segments = list(result.scalars().all())

        # Check if there are more results
        has_more = len(segments) > limit
        if has_more:
            segments = segments[:limit]

        # Get next cursor
        next_cursor = segments[-1].segment_id if segments and has_more else None

        # Check if call is complete
        call = await self.get_call(session, call_id)
        is_complete = call is not None and call.status in [
            "completed",
            "failed",
            "busy",
            "no_answer",
            "cancelled",
        ]

        return segments, next_cursor, is_complete

    async def add_tool_log(
        self,
        session: AsyncSession,
        call_id: str,
        tool_name: str,
        occurred_at: datetime,
        idempotency_key: str,
        arguments: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        duration_ms: int | None = None,
    ) -> CallToolLog | None:
        """Add a tool call log (idempotent)."""
        # Check for existing
        existing = await session.execute(
            select(CallToolLog).where(CallToolLog.idempotency_key == idempotency_key)
        )
        if existing.scalar_one_or_none():
            return None

        log = CallToolLog(
            id=f"tl_{uuid4().hex[:12]}",
            call_id=call_id,
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            error=error,
            occurred_at=occurred_at,
            duration_ms=duration_ms,
            idempotency_key=idempotency_key,
        )
        session.add(log)
        await session.flush()
        return log

    async def get_tool_logs(
        self, session: AsyncSession, call_id: str
    ) -> list[CallToolLog]:
        """Get all tool logs for a call."""
        result = await session.execute(
            select(CallToolLog)
            .where(CallToolLog.call_id == call_id)
            .order_by(CallToolLog.occurred_at)
        )
        return list(result.scalars().all())

    async def add_recording(
        self,
        session: AsyncSession,
        call_id: str,
        recording_url: str,
        storage_provider: str,
        content_type: str = "audio/wav",
        duration_seconds: int | None = None,
        file_size_bytes: int | None = None,
        engine_recording_id: str | None = None,
    ) -> CallRecording:
        """Add recording reference."""
        recording = CallRecording(
            id=f"rec_{uuid4().hex[:12]}",
            call_id=call_id,
            engine_recording_id=engine_recording_id,
            recording_url=recording_url,
            storage_provider=storage_provider,
            content_type=content_type,
            duration_seconds=duration_seconds,
            file_size_bytes=file_size_bytes,
        )
        session.add(recording)
        await session.flush()
        return recording

    async def get_recording(
        self, session: AsyncSession, call_id: str
    ) -> CallRecording | None:
        """Get recording for a call."""
        result = await session.execute(
            select(CallRecording).where(CallRecording.call_id == call_id)
        )
        return result.scalar_one_or_none()

    async def add_summary(
        self,
        session: AsyncSession,
        call_id: str,
        summary_text: str,
        key_points: list[str] | None = None,
        action_items: list[str] | None = None,
        customer_intent: str | None = None,
        resolution_status: str | None = None,
        model_used: str | None = None,
    ) -> CallSummary:
        """Add call summary."""
        summary = CallSummary(
            id=f"sum_{uuid4().hex[:12]}",
            call_id=call_id,
            summary_text=summary_text,
            key_points=key_points,
            action_items=action_items,
            customer_intent=customer_intent,
            resolution_status=resolution_status,
            model_used=model_used,
        )
        session.add(summary)
        call = await self.get_call(session, call_id)
        if call is not None:
            call.post_call_status = "available"
        await session.flush()
        return summary

    async def get_post_call_job(self, session: AsyncSession, call_id: str) -> PostCallJob | None:
        """Get the durable post-call job for a call."""
        result = await session.execute(select(PostCallJob).where(PostCallJob.call_id == call_id))
        return result.scalar_one_or_none()

    async def ensure_post_call_job(self, session: AsyncSession, call: Call) -> PostCallJob:
        """Create or reconcile the durable post-call job for a terminal call."""
        existing = await self.get_post_call_job(session, call.id)
        mode = settings.post_call_mode

        if existing:
            if existing.status == "disabled" and mode != "disabled":
                existing.status = "pending"
                existing.mode = mode
                existing.next_attempt_at = datetime.now(UTC)
                existing.last_error = None
            return existing

        status = "disabled" if mode == "disabled" else "pending"
        job = PostCallJob(
            id=f"pcj_{uuid4().hex[:12]}",
            call_id=call.id,
            status=status,
            mode=mode,
            attempts=0,
            max_attempts=settings.post_call_max_attempts,
            next_attempt_at=None if status == "disabled" else datetime.now(UTC),
        )
        session.add(job)
        if status == "disabled":
            call.post_call_status = "disabled"
        elif call.post_call_status in {"disabled", "failed"}:
            call.post_call_status = "pending"
        await session.flush()
        return job

    async def get_summary(
        self, session: AsyncSession, call_id: str
    ) -> CallSummary | None:
        """Get summary for a call."""
        result = await session.execute(
            select(CallSummary).where(CallSummary.call_id == call_id)
        )
        return result.scalar_one_or_none()


# Singleton instance
call_service = CallService()


async def _validate_existing_call_policy_binding(
    session: AsyncSession,
    call: Call,
    envelope: CallEngineEventEnvelope,
) -> None:
    payload = envelope.payload
    incoming_agent_id = _policy_id(payload["agent_id"])
    incoming_version_id = _policy_id(payload.get("agent_version_id"))
    if _policy_id(call.agent_id) != incoming_agent_id:
        raise CallEngineEventConflictError("call policy binding mismatch")
    if _policy_id(call.agent_version_id) != incoming_version_id:
        raise CallEngineEventConflictError("call policy binding mismatch")
    await _validate_call_policy_binding(
        session,
        establishment_id=str(call.establishment_id),
        agent_id=incoming_agent_id,
        agent_version_id=incoming_version_id,
    )


async def _validate_call_policy_binding(
    session: AsyncSession,
    *,
    establishment_id: str,
    agent_id: str | None,
    agent_version_id: str | None,
) -> None:
    try:
        await resolve_call_policy_version(
            session,
            establishment_id=establishment_id,
            agent_id=agent_id,
            agent_version_id=agent_version_id,
        )
    except CallPolicyBindingError as exc:
        raise CallEngineEventConflictError("call policy binding invalid") from exc


def _policy_id(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _status_for_engine_event(event_type: str, payload: dict[str, Any]) -> str | None:
    """Map contract event types to product projection statuses."""
    if event_type == "call.created":
        return "queued"
    if event_type == "call.ringing":
        return "ringing"
    if event_type in {"call.in_progress", "call.answered"}:
        return "in_progress"
    if event_type == "call.ended":
        return "cancelled" if payload["status"] == "canceled" else "completed"
    if event_type == "call.failed":
        failure_class = payload["failure_class"]
        if failure_class == "busy":
            return "busy"
        if failure_class == "no_answer":
            return "no_answer"
        return "failed"
    return None


def _status_for_engine_acceptance(engine_status: str) -> str | None:
    """Map immediate command result status to the product lifecycle vocabulary."""
    if engine_status in {"created", "dialing"}:
        return "queued"
    if engine_status in {"ringing", "in_progress", "completed", "busy", "failed", "no_answer"}:
        return engine_status
    if engine_status in {"answered", "active"}:
        return "in_progress"
    if engine_status in {"canceled", "cancelled"}:
        return "cancelled"
    return None


def _reconcile_call_status(current_status: str, incoming_status: str | None) -> str:
    """Apply command-result status without overwriting a newer event projection."""
    if incoming_status is None:
        return current_status
    if current_status in TERMINAL_STATUSES:
        if incoming_status in TERMINAL_STATUSES and incoming_status != current_status:
            raise CallEngineEventConflictError(
                f"terminal call cannot transition from {current_status} to {incoming_status}"
            )
        return current_status
    if incoming_status in TERMINAL_STATUSES:
        return incoming_status

    lifecycle_rank = {
        "queued": 0,
        "ringing": 1,
        "in_progress": 2,
        "handoff": 3,
    }
    current_rank = lifecycle_rank.get(current_status)
    incoming_rank = lifecycle_rank.get(incoming_status)
    if current_rank is None or incoming_rank is None:
        return incoming_status
    return incoming_status if incoming_rank > current_rank else current_status


def _ensure_terminal_artifact_states(call: Call) -> None:
    """Ensure terminal calls expose explicit artifact states even without artifacts yet."""
    call.transcript_status = call.transcript_status or "pending"
    call.recording_status = call.recording_status or "pending"
    call.post_call_status = call.post_call_status or "pending"


def _parse_engine_datetime(value: datetime | str | None) -> datetime | None:
    """Normalize Pydantic JSON-mode datetimes before assigning SQLAlchemy DateTime fields."""
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _require_engine_datetime(value: datetime | str) -> datetime:
    """Normalize a required engine datetime."""
    parsed = _parse_engine_datetime(value)
    if parsed is None:
        raise ValueError("required engine datetime is missing")
    return parsed
