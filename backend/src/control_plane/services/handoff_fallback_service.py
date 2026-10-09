"""Durable fallback execution for expired or declined warm handoffs."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import Call, HandoffRequest
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.session import add_post_commit_callback
from control_plane.events.broker import event_broker
from control_plane.services.call_engine import (
    CallEngineClient,
    HandoffCallCommand,
    get_call_engine_client,
)
from control_plane.services.call_service import TERMINAL_STATUSES, call_service
from control_plane.services.crm_adapter import (
    CrmAdapter,
    CrmAdapterError,
    crm_adapter_from_settings,
)

logger = logging.getLogger(__name__)

ACTIVE_HANDOFF_STATUSES = {"queued", "claimed", "bridging"}
FALLBACK_DUE_STATUSES = {"pending", "retry"}
FALLBACK_FINAL_STATUSES = {"succeeded", "failed", "skipped"}


class HandoffFallbackService:
    """Execute handoff fallback with durable state and bounded retries."""

    async def schedule_fallback(
        self,
        session: AsyncSession,
        handoff: HandoffRequest,
        *,
        reason: str,
        due_at: datetime | None = None,
    ) -> HandoffRequest:
        now = datetime.now(UTC)
        await self._lock_control_state(session, handoff)
        if handoff.fallback_status in FALLBACK_FINAL_STATUSES | {"running"}:
            return handoff
        handoff.fallback_status = "pending"
        handoff.fallback_next_attempt_at = due_at or now
        handoff.fallback_last_error = reason[:255]
        await call_service.add_call_event(
            session,
            call_id=handoff.call_id,
            event_type="call.handoff.fallback.scheduled",
            occurred_at=now,
            idempotency_key=f"{handoff.id}:fallback:scheduled:{reason}",
            payload={
                "handoff_id": handoff.id,
                "fallback_mode": handoff.fallback_mode,
                "reason": reason,
                "trace_id": handoff.trace_id,
            },
        )
        _enqueue_fallback_event(
            session,
            establishment_id=handoff.establishment_id,
            event_type="call.handoff.fallback.scheduled",
            data={
                "call_id": handoff.call_id,
                "handoff_id": handoff.id,
                "trace_id": handoff.trace_id,
            },
        )
        return handoff

    async def skip_fallback(
        self,
        session: AsyncSession,
        handoff: HandoffRequest,
        *,
        reason: str,
    ) -> HandoffRequest:
        now = datetime.now(UTC)
        await self._lock_control_state(session, handoff)
        if handoff.fallback_status in FALLBACK_FINAL_STATUSES | {"running"}:
            return handoff
        handoff.fallback_status = "skipped"
        handoff.fallback_completed_at = now
        handoff.fallback_last_error = reason[:255]
        handoff.fallback_result = {"reason": reason}
        await call_service.add_call_event(
            session,
            call_id=handoff.call_id,
            event_type="call.handoff.fallback.skipped",
            occurred_at=now,
            idempotency_key=f"{handoff.id}:fallback:skipped:{reason}",
            payload={"handoff_id": handoff.id, "reason": reason, "trace_id": handoff.trace_id},
        )
        _enqueue_fallback_event(
            session,
            establishment_id=handoff.establishment_id,
            event_type="call.handoff.fallback.skipped",
            data={
                "call_id": handoff.call_id,
                "handoff_id": handoff.id,
                "reason": reason,
                "trace_id": handoff.trace_id,
            },
        )
        return handoff

    async def _lock_control_state(self, session: AsyncSession, handoff: HandoffRequest) -> None:
        # Refresh only fallback state: callers may have pending decline/cancel fields.
        # The no-op UPDATE also serializes this check with a worker claim on SQLite.
        with session.no_autoflush:
            await session.execute(
                update(HandoffRequest)
                .where(HandoffRequest.id == handoff.id)
                .values(fallback_status=HandoffRequest.fallback_status)
                .execution_options(synchronize_session=False)
            )
            await session.refresh(handoff, attribute_names=["fallback_status"])

    async def process_due_fallbacks(
        self,
        session: AsyncSession,
        *,
        worker_id: str,
        limit: int = 10,
        engine_client: CallEngineClient | None = None,
        crm_adapter: CrmAdapter | None = None,
    ) -> int:
        now = datetime.now(UTC)
        max_attempts = _max_attempts()
        result = await session.execute(
            select(HandoffRequest.id)
            .where(
                or_(
                    and_(
                        HandoffRequest.status.in_(
                            ACTIVE_HANDOFF_STATUSES | {"declined", "cancelled", "failed"}
                        ),
                        HandoffRequest.expires_at <= now,
                        HandoffRequest.fallback_status.in_(FALLBACK_DUE_STATUSES),
                        HandoffRequest.fallback_attempts < max_attempts,
                        or_(
                            HandoffRequest.fallback_next_attempt_at.is_(None),
                            HandoffRequest.fallback_next_attempt_at <= now,
                        ),
                    ),
                    and_(
                        HandoffRequest.fallback_status == "running",
                        or_(
                            HandoffRequest.locked_until.is_(None),
                            HandoffRequest.locked_until <= now,
                        ),
                    ),
                ),
            )
            .order_by(HandoffRequest.expires_at, HandoffRequest.created_at)
            .limit(limit)
        )
        processed = 0
        for handoff_id in result.scalars().all():
            processed += await self.process_one(
                session,
                handoff_id=handoff_id,
                worker_id=worker_id,
                engine_client=engine_client,
                crm_adapter=crm_adapter,
            )
        return processed

    async def process_one(
        self,
        session: AsyncSession,
        *,
        handoff_id: str,
        worker_id: str,
        engine_client: CallEngineClient | None = None,
        crm_adapter: CrmAdapter | None = None,
    ) -> int:
        """Own the reservation/outcome transactions; callers must not batch their commit."""
        if await self._recover_abandoned(session, handoff_id=handoff_id):
            return 1
        claimed = await self._claim(session, handoff_id=handoff_id, worker_id=worker_id)
        if claimed is None:
            return 0
        handoff, call = claimed
        attempt, claim_status, lease_until = (
            handoff.fallback_attempts, handoff.status, handoff.locked_until,
        )
        try:
            destination = (
                await self._crm_destination(session, handoff, call)
                if call.channel == "whatsapp" else None
            )
        except CrmAdapterError as exc:
            await self._mark_failure(session, handoff, call, exc)
            await session.commit()
            return 1
        # This immutable audit is the readback identity even if the outcome commit is lost.
        await call_service.add_call_event(
            session,
            call_id=call.id,
            event_type="call.handoff.fallback.started",
            occurred_at=datetime.now(UTC),
            idempotency_key=f"{handoff.id}:fallback:{attempt}:started",
            payload={
                "handoff_id": handoff.id,
                "attempt": attempt,
                "channel": call.channel,
                "product_call_id": call.product_call_id,
                "engine_call_id": call.engine_call_id,
                "handoff_e164": handoff.handoff_e164,
                "customer_phone": call.customer_phone,
                "idempotency_key": self._operation_key(handoff, call),
                "provider": destination[0] if destination else call.provider,
                "external_account_id": destination[1] if destination else None,
                "trace_id": handoff.trace_id,
            },
        )
        await session.commit()
        error: Exception | None = None
        result: dict[str, Any] = {}
        call_status: str | None = None
        try:
            result, call_status = await self._execute(
                session,
                handoff,
                call,
                engine_client=engine_client or get_call_engine_client(),
                crm_adapter=crm_adapter,
                destination=destination,
            )
        except Exception as exc:
            error = exc
        # External cancellation deliberately leaves the durable reservation running.
        # Fence both success and failure, including late errors after recovery/cancel.
        with session.no_autoflush:
            finalized = await session.execute(
                update(HandoffRequest)
                .where(
                    HandoffRequest.id == handoff_id,
                    HandoffRequest.fallback_status == "running",
                    HandoffRequest.fallback_attempts == attempt,
                    HandoffRequest.status == claim_status,
                    HandoffRequest.lease_owner == worker_id,
                    HandoffRequest.locked_until == lease_until,
                )
                .values(fallback_status="running")
                .execution_options(synchronize_session=False)
            )
        if _rowcount(finalized) != 1:
            await session.rollback()
            return 1
        await session.refresh(handoff)
        if error is not None:
            await self._mark_failure(session, handoff, call, error)
        else:
            if call_status is not None:
                await session.execute(
                    update(Call)
                    .where(
                        Call.id == call.id,
                        Call.status.not_in(TERMINAL_STATUSES),
                        Call.final_status.is_(None),
                        Call.ended_at.is_(None),
                    )
                    .values(status=call_status)
                    .execution_options(synchronize_session=False)
                )
                await session.refresh(call)
            await self._mark_success(session, handoff, call, result)
        await session.commit()
        return 1

    async def _recover_abandoned(self, session: AsyncSession, *, handoff_id: str) -> bool:
        # Lease expiry proves worker ownership was lost, not that the external action failed.
        recovered = await session.execute(
            update(HandoffRequest)
            .where(
                HandoffRequest.id == handoff_id,
                HandoffRequest.fallback_status == "running",
                or_(
                    HandoffRequest.locked_until.is_(None),
                    HandoffRequest.locked_until <= datetime.now(UTC),
                ),
            )
            .values(fallback_status="failed")
            .execution_options(synchronize_session=False)
        )
        if _rowcount(recovered) != 1:
            return False
        handoff = await session.scalar(
            select(HandoffRequest).where(HandoffRequest.id == handoff_id)
            .execution_options(populate_existing=True)
        )
        assert handoff is not None
        call = await session.get(Call, handoff.call_id)
        assert call is not None
        await self._mark_failure(
            session, handoff, call,
            CrmAdapterError(
                "handoff_fallback_uncertain",
                "Fallback completion is unknown; reconcile the original operation before retrying",
                uncertain=True,
            ),
            preserve_handoff_status=handoff.status not in ACTIVE_HANDOFF_STATUSES,
        )
        await session.commit()
        return True

    async def _claim(
        self,
        session: AsyncSession,
        *,
        handoff_id: str,
        worker_id: str,
    ) -> tuple[HandoffRequest, Call] | None:
        now = datetime.now(UTC)
        locked_until = now + timedelta(seconds=_lease_seconds())
        max_attempts = _max_attempts()
        result = await session.execute(
            update(HandoffRequest)
            .where(
                HandoffRequest.id == handoff_id,
                HandoffRequest.status.in_(
                    ACTIVE_HANDOFF_STATUSES | {"declined", "cancelled", "failed"}
                ),
                HandoffRequest.expires_at <= now,
                HandoffRequest.fallback_status.in_(FALLBACK_DUE_STATUSES),
                HandoffRequest.fallback_attempts < max_attempts,
                or_(
                    HandoffRequest.fallback_next_attempt_at.is_(None),
                    HandoffRequest.fallback_next_attempt_at <= now,
                ),
                or_(
                    HandoffRequest.locked_until.is_(None),
                    HandoffRequest.locked_until <= now,
                ),
            )
            .values(
                fallback_status="running",
                fallback_attempts=HandoffRequest.fallback_attempts + 1,
                fallback_started_at=now,
                lease_owner=worker_id,
                locked_until=locked_until,
            )
            .execution_options(synchronize_session=False)
        )
        if _rowcount(result) != 1:
            await session.rollback()
            return None
        handoff = await session.scalar(select(HandoffRequest).where(HandoffRequest.id == handoff_id))
        if handoff is None:
            await session.rollback()
            return None
        await session.refresh(handoff)
        call = await session.scalar(select(Call).where(Call.id == handoff.call_id))
        if call is None:
            await session.rollback()
            return None
        await session.flush()
        return handoff, call

    async def _execute(
        self,
        session: AsyncSession,
        handoff: HandoffRequest,
        call: Call,
        *,
        engine_client: CallEngineClient,
        crm_adapter: CrmAdapter | None,
        destination: tuple[str, str] | None,
    ) -> tuple[dict[str, Any], str | None]:
        if call.channel == "whatsapp":
            return await self._create_crm_callback(
                session, handoff, call, crm_adapter=crm_adapter, destination=destination,
            ), None
        if call.channel != "pstn":
            raise RuntimeError(f"unsupported handoff fallback channel: {call.channel}")
        if not handoff.handoff_e164:
            raise RuntimeError("handoff_e164 is required for PSTN fallback")
        if not call.product_call_id or not call.engine_call_id:
            raise RuntimeError("call engine identity is required for PSTN fallback")
        result = await engine_client.handoff_call(
            HandoffCallCommand(
                product_call_id=call.product_call_id,
                engine_call_id=call.engine_call_id,
                tenant_id=handoff.establishment_id,
                handoff_e164=handoff.handoff_e164,
                reason=handoff.reason,
                trace_id=handoff.trace_id,
            ),
            idempotency_key=self._operation_key(handoff, call),
        )
        return {
            "kind": "pstn_cold_transfer",
            "handoff_e164": result.handoff_e164,
            "engine_call_id": result.engine_call_id,
        }, result.status

    @staticmethod
    def _operation_key(handoff: HandoffRequest, call: Call) -> str:
        key = f"handoff-fallback:{handoff.id}"
        return f"{key}:attempt:{handoff.fallback_attempts}" if call.channel == "whatsapp" else key

    async def _crm_destination(
        self, session: AsyncSession, handoff: HandoffRequest, call: Call,
    ) -> tuple[str, str]:
        if call.customer_phone is None:
            raise CrmAdapterError(
                "customer_identifier_required",
                "customer identifier is required when call direction is unknown",
            )
        binding = await session.scalar(
            select(EstablishmentCrmBinding).where(
                EstablishmentCrmBinding.establishment_id == handoff.establishment_id,
                EstablishmentCrmBinding.is_active.is_(True),
            ).execution_options(populate_existing=True)
        )
        if binding is None:
            raise CrmAdapterError("crm_unconfigured", "active CRM binding is not configured")
        return binding.provider, binding.external_account_id

    async def _create_crm_callback(
        self,
        session: AsyncSession,
        handoff: HandoffRequest,
        call: Call,
        *,
        crm_adapter: CrmAdapter | None,
        destination: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        customer_phone = call.customer_phone
        if customer_phone is None:
            raise CrmAdapterError(
                "customer_identifier_required",
                "customer identifier is required when call direction is unknown",
            )
        provider, org_id = destination or await self._crm_destination(session, handoff, call)
        adapter = crm_adapter or crm_adapter_from_settings()
        customer = await adapter.get_customer_by_phone(
            org_id=org_id, phone=customer_phone
        )
        if customer is None:
            customer = await adapter.create_customer(
                org_id=org_id,
                payload={
                    "phone": customer_phone,
                    "name": None,
                    "status": "new",
                    "lead_source": "handoff_fallback",
                },
            )
        customer_id = str(customer.get("id") or "")
        if not customer_id:
            raise CrmAdapterError("crm_invalid_response", "CRM customer response has no id")
        task = await adapter.create_task(
            org_id=org_id,
            customer_id=customer_id,
            payload={
                "title": (
                    "Callback after WhatsApp handoff fallback: "
                    f"call={call.id} handoff={handoff.id}"
                ),
                "idempotency_key": self._operation_key(handoff, call),
            },
        )
        return {
            "kind": "crm_callback_task",
            "provider": provider,
            "external_account_id": org_id,
            "customer_id": customer_id,
            "task_id": task.get("id"),
        }

    async def _mark_success(
        self,
        session: AsyncSession,
        handoff: HandoffRequest,
        call: Call,
        result: dict[str, Any],
    ) -> None:
        now = datetime.now(UTC)
        handoff.fallback_status = "succeeded"
        handoff.fallback_result = result
        handoff.fallback_last_error = None
        handoff.fallback_next_attempt_at = None
        handoff.fallback_completed_at = now
        handoff.lease_owner = None
        handoff.locked_until = None
        if result.get("kind") == "pstn_cold_transfer":
            handoff.status = "completed"
            handoff.completed_at = now
        await call_service.add_call_event(
            session,
            call_id=call.id,
            event_type="call.handoff.fallback.succeeded",
            occurred_at=now,
            idempotency_key=f"{handoff.id}:fallback:succeeded",
            payload={"handoff_id": handoff.id, "result": result, "trace_id": handoff.trace_id},
        )
        _enqueue_fallback_event(
            session,
            establishment_id=handoff.establishment_id,
            event_type="call.handoff.fallback.succeeded",
            data={
                "call_id": call.id,
                "handoff_id": handoff.id,
                "result": result,
                "trace_id": handoff.trace_id,
            },
        )

    async def _mark_failure(
        self,
        session: AsyncSession,
        handoff: HandoffRequest,
        call: Call,
        exc: Exception,
        *,
        preserve_handoff_status: bool = False,
    ) -> None:
        now = datetime.now(UTC)
        attempts = int(handoff.fallback_attempts or 0)
        uncertain = bool(getattr(exc, "uncertain", False))
        exhausted = uncertain or attempts >= _max_attempts()
        code = getattr(exc, "code", exc.__class__.__name__)
        handoff.fallback_status = "failed" if exhausted else "retry"
        if exhausted and not preserve_handoff_status:
            handoff.status = "fallback_failed"
        handoff.fallback_last_error = str(code)[:255]
        handoff.fallback_result = {
            "error": str(code),
            "message": str(exc)[:255],
            "retry": not exhausted,
        }
        if uncertain:
            handoff.fallback_result["uncertain"] = True
        handoff.fallback_next_attempt_at = None if exhausted else now + _retry_delay(attempts)
        handoff.fallback_completed_at = now if exhausted else None
        handoff.lease_owner = None
        handoff.locked_until = None
        await call_service.add_call_event(
            session,
            call_id=call.id,
            event_type="call.handoff.fallback.failed" if exhausted else "call.handoff.fallback.retry",
            occurred_at=now,
            idempotency_key=f"{handoff.id}:fallback:{attempts}:{handoff.fallback_status}",
            payload={
                "handoff_id": handoff.id,
                "attempts": attempts,
                "error": str(code),
                "retry": not exhausted,
                "uncertain": uncertain,
                "next_attempt_at": handoff.fallback_next_attempt_at.isoformat()
                if handoff.fallback_next_attempt_at
                else None,
                "trace_id": handoff.trace_id,
            },
        )
        _enqueue_fallback_event(
            session,
            establishment_id=handoff.establishment_id,
            event_type="call.handoff.fallback.failed" if exhausted else "call.handoff.fallback.retry",
            data={
                "call_id": call.id,
                "handoff_id": handoff.id,
                "attempts": attempts,
                "error": str(code),
                "trace_id": handoff.trace_id,
            },
        )


def _max_attempts() -> int:
    return int(getattr(settings, "handoff_fallback_max_attempts", 3))


def _lease_seconds() -> int:
    return int(getattr(settings, "handoff_fallback_lease_seconds", 60))


def _retry_delay(attempts: int) -> timedelta:
    base = int(getattr(settings, "handoff_fallback_retry_seconds", 60))
    return timedelta(seconds=min(base * max(attempts, 1), 15 * 60))


def _rowcount(result: object) -> int:
    return int(getattr(result, "rowcount", 0) or 0)


def _enqueue_fallback_event(
    session: AsyncSession,
    *,
    establishment_id: str,
    event_type: str,
    data: dict[str, Any],
) -> None:
    event_data = dict(data)

    async def publish_after_commit() -> None:
        await event_broker.publish(establishment_id, "calls", event_type, event_data)

    add_post_commit_callback(session, publish_after_commit)


handoff_fallback_service = HandoffFallbackService()
