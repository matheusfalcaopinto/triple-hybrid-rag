"""Durable per-session agent budget reservations.

The service stores budget state in ``rag_session_state.metadata`` so the
reservation ledger survives process restarts without adding a table. A session
row is locked before each write, which lets callers reserve budget before model
or tool side effects happen.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, TypeVar, cast
from uuid import uuid4

from triple_hybrid_rag.config import RAGConfig, get_settings

BUDGET_METADATA_KEY = "agent_budget"
BUDGET_SCHEMA_VERSION = 1
DEFAULT_MODEL = "unknown"

T = TypeVar("T")


class SessionBudgetError(ValueError):
    """Raised when a durable budget operation is rejected."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class BudgetReservation:
    """Durable budget reservation for one planned model/tool effect."""

    reservation_id: str
    session_id: str
    tenant_id: str
    subject_id: str
    model: str
    max_tokens: int
    max_cost: float | None
    status: str
    created_at: str
    finalized_at: str | None = None
    actual_tokens: int | None = None
    actual_cost: float | None = None
    acquired: bool = False
    replay_result: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reservation_id": self.reservation_id,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "max_cost": self.max_cost,
            "status": self.status,
            "created_at": self.created_at,
            "finalized_at": self.finalized_at,
            "actual_tokens": self.actual_tokens,
            "actual_cost": self.actual_cost,
            "acquired": self.acquired,
        }


@dataclass(frozen=True)
class SessionBudgetStatus:
    """Current durable budget counters for a session."""

    session_id: str
    tenant_id: str
    subject_id: str
    enabled: bool
    max_tokens_per_session: int | None
    max_cost_per_session: float | None
    used_tokens: int
    reserved_tokens: int
    used_cost: float
    reserved_cost: float
    reservations: tuple[BudgetReservation, ...] = field(default_factory=tuple)

    @property
    def remaining_tokens(self) -> int | None:
        if self.max_tokens_per_session is None:
            return None
        return max(0, self.max_tokens_per_session - self.used_tokens - self.reserved_tokens)

    @property
    def remaining_cost(self) -> float | None:
        if self.max_cost_per_session is None:
            return None
        return max(0.0, self.max_cost_per_session - self.used_cost - self.reserved_cost)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "enabled": self.enabled,
            "max_tokens_per_session": self.max_tokens_per_session,
            "max_cost_per_session": self.max_cost_per_session,
            "used_tokens": self.used_tokens,
            "reserved_tokens": self.reserved_tokens,
            "used_cost": self.used_cost,
            "reserved_cost": self.reserved_cost,
            "remaining_tokens": self.remaining_tokens,
            "remaining_cost": self.remaining_cost,
            "reservations": [reservation.to_dict() for reservation in self.reservations],
        }


@dataclass(frozen=True)
class BudgetSessionBinding:
    """Server-resolved opaque budget session binding."""

    budget_session_id: str
    tenant_id: str
    subject_id: str
    expires_at: datetime | None
    metadata: dict[str, Any]

    def service(self, pool: _Pool, config: RAGConfig | None = None) -> SessionBudgetService:
        return SessionBudgetService(pool, config)


class _Connection(Protocol):
    def transaction(self) -> Any: ...

    async def fetchrow(self, query: str, *args: object) -> Mapping[str, Any] | None: ...

    async def execute(self, query: str, *args: object) -> object: ...


class _PoolAcquire(Protocol):
    async def __aenter__(self) -> _Connection: ...

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None: ...


class _Pool(Protocol):
    def acquire(self) -> _PoolAcquire: ...


class SessionBudgetService:
    """Reserve and finalize tenant-scoped session budget in PostgreSQL."""

    def __init__(self, pool: _Pool, config: RAGConfig | None = None) -> None:
        self.pool = pool
        self.config = config or get_settings()
        _validate_limits(self.max_tokens_per_session, self.max_cost_per_session)

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.config, "rag_budget_enforcer_enabled", False))

    @property
    def max_tokens_per_session(self) -> int | None:
        value = getattr(self.config, "rag_budget_max_tokens_per_session", None)
        return cast(int | None, value)

    @property
    def max_cost_per_session(self) -> float | None:
        value = getattr(self.config, "rag_budget_max_cost_per_session", None)
        return cast(float | None, value)

    async def reserve(
        self,
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        reservation_id: str,
        model: str = DEFAULT_MODEL,
        max_tokens: int,
        max_cost: float | None = None,
    ) -> BudgetReservation:
        """Reserve budget before an effectful agent action runs."""

        session_id = _require_text(session_id, "session_id")
        tenant_id = _require_text(tenant_id, "tenant_id")
        subject_id = _require_text(subject_id, "subject_id")
        reservation_id = _require_text(reservation_id, "reservation_id")
        model = _require_text(model, "model")
        max_tokens = _require_nonnegative_int(max_tokens, "max_tokens")
        max_cost = _optional_nonnegative_float(max_cost, "max_cost")
        if self.max_cost_per_session is not None and max_cost is None:
            raise SessionBudgetError(
                "missing_cost_estimate",
                "max_cost is required when rag_budget_max_cost_per_session is configured",
            )
        if not self.enabled:
            now = _now()
            return BudgetReservation(
                reservation_id=reservation_id,
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                model=model,
                max_tokens=max_tokens,
                max_cost=max_cost,
                status="disabled",
                created_at=now,
                acquired=True,
            )

        async with self.pool.acquire() as conn:
            return await self._with_locked_session(
                conn,
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                operation=lambda row: self._reserve_locked(
                    conn,
                    row,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    subject_id=subject_id,
                    reservation_id=reservation_id,
                    model=model,
                    max_tokens=max_tokens,
                    max_cost=max_cost,
                ),
            )

    async def finalize(
        self,
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        reservation_id: str,
        actual_tokens: int,
        actual_cost: float | None = None,
        replay_result: Mapping[str, Any] | None = None,
    ) -> BudgetReservation:
        """Finalize a prior reservation with observed usage."""

        session_id = _require_text(session_id, "session_id")
        tenant_id = _require_text(tenant_id, "tenant_id")
        subject_id = _require_text(subject_id, "subject_id")
        reservation_id = _require_text(reservation_id, "reservation_id")
        actual_tokens = _require_nonnegative_int(actual_tokens, "actual_tokens")
        actual_cost = _optional_nonnegative_float(actual_cost, "actual_cost")
        replay_result = _optional_replay_result(replay_result)
        if self.max_cost_per_session is not None and actual_cost is None:
            raise SessionBudgetError(
                "missing_cost_actual",
                "actual_cost is required when rag_budget_max_cost_per_session is configured",
            )
        if not self.enabled:
            now = _now()
            return BudgetReservation(
                reservation_id=reservation_id,
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                model=DEFAULT_MODEL,
                max_tokens=0,
                max_cost=None,
                status="disabled",
                created_at=now,
                finalized_at=now,
                actual_tokens=actual_tokens,
                actual_cost=actual_cost,
                replay_result=replay_result,
            )

        async with self.pool.acquire() as conn:
            return await self._with_locked_session(
                conn,
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                operation=lambda row: self._finalize_locked(
                    conn,
                    row,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    subject_id=subject_id,
                    reservation_id=reservation_id,
                    actual_tokens=actual_tokens,
                    actual_cost=actual_cost,
                    replay_result=replay_result,
                ),
            )

    async def status(
        self,
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
    ) -> SessionBudgetStatus:
        """Read durable budget counters for a subject-scoped session."""

        session_id = _require_text(session_id, "session_id")
        tenant_id = _require_text(tenant_id, "tenant_id")
        subject_id = _require_text(subject_id, "subject_id")
        if not self.enabled:
            return SessionBudgetStatus(
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                enabled=False,
                max_tokens_per_session=self.max_tokens_per_session,
                max_cost_per_session=self.max_cost_per_session,
                used_tokens=0,
                reserved_tokens=0,
                used_cost=0.0,
                reserved_cost=0.0,
            )
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await _set_runtime_context(conn, tenant_id, session_id)
                row: Mapping[str, Any] | None = await conn.fetchrow(
                    """
                    SELECT session_id, tenant_id, subject_id, metadata
                    FROM rag_session_state
                    WHERE tenant_id = $1 AND session_id = $2 AND subject_id = $3
                    """,
                    tenant_id,
                    session_id,
                    subject_id,
                )
        if row is None:
            raise SessionBudgetError(
                "session_not_found", "session was not found for tenant and subject"
            )
        return self._status_from_metadata(
            session_id, tenant_id, subject_id, _metadata_from_row(row)
        )

    async def reset_admin(
        self,
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        actor: str,
        reason: str | None = None,
    ) -> SessionBudgetStatus:
        """Clear durable budget state for an admin-authorized reset."""

        session_id = _require_text(session_id, "session_id")
        tenant_id = _require_text(tenant_id, "tenant_id")
        subject_id = _require_text(subject_id, "subject_id")
        actor = _require_text(actor, "actor")
        reason = reason.strip() if isinstance(reason, str) and reason.strip() else None
        async with self.pool.acquire() as conn:
            return await self._with_locked_session(
                conn,
                session_id=session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                operation=lambda row: self._reset_locked(
                    conn,
                    row,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    subject_id=subject_id,
                    actor=actor,
                    reason=reason,
                ),
            )

    async def _with_locked_session(
        self,
        conn: _Connection,
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        operation: Callable[[Mapping[str, Any]], Awaitable[T]],
    ) -> T:
        async with conn.transaction():
            await _set_runtime_context(conn, tenant_id, session_id)
            row: Mapping[str, Any] | None = await conn.fetchrow(
                """
                SELECT session_id, tenant_id, subject_id, metadata
                FROM rag_session_state
                WHERE tenant_id = $1 AND session_id = $2 AND subject_id = $3
                FOR UPDATE
                """,
                tenant_id,
                session_id,
                subject_id,
            )
            if row is None:
                raise SessionBudgetError(
                    "session_not_found", "session was not found for tenant and subject"
                )
            return await operation(row)

    async def _reserve_locked(
        self,
        conn: _Connection,
        row: Mapping[str, Any],
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        reservation_id: str,
        model: str,
        max_tokens: int,
        max_cost: float | None,
    ) -> BudgetReservation:
        metadata = _metadata_from_row(row)
        state = _budget_state(metadata)
        reservations = _reservations(state)
        existing = reservations.get(reservation_id)
        if existing is not None:
            reservation = _reservation_from_mapping(existing, session_id, tenant_id, subject_id)
            if (
                reservation.model != model
                or reservation.max_tokens != max_tokens
                or reservation.max_cost != max_cost
            ):
                raise SessionBudgetError(
                    "reservation_conflict",
                    "reservation_id already exists with different reservation parameters",
                )
            return reservation

        used_tokens = _nonnegative_counter(state.get("used_tokens"), "used_tokens")
        reserved_tokens = _nonnegative_counter(state.get("reserved_tokens"), "reserved_tokens")
        used_cost = _nonnegative_float_counter(state.get("used_cost"), "used_cost")
        reserved_cost = _nonnegative_float_counter(state.get("reserved_cost"), "reserved_cost")
        if self.max_tokens_per_session is not None:
            projected = used_tokens + reserved_tokens + max_tokens
            if projected > self.max_tokens_per_session:
                raise SessionBudgetError("budget_exceeded", "token budget would be exceeded")
        if self.max_cost_per_session is not None:
            assert max_cost is not None
            projected_cost = used_cost + reserved_cost + max_cost
            if projected_cost > self.max_cost_per_session:
                raise SessionBudgetError("budget_exceeded", "cost budget would be exceeded")

        now = _now()
        entry: dict[str, Any] = {
            "reservation_id": reservation_id,
            "model": model,
            "max_tokens": max_tokens,
            "max_cost": max_cost,
            "status": "pending",
            "created_at": now,
            "finalized_at": None,
            "actual_tokens": None,
            "actual_cost": None,
        }
        reservations[reservation_id] = entry
        state["reserved_tokens"] = reserved_tokens + max_tokens
        state["reserved_cost"] = reserved_cost + (max_cost or 0.0)
        state["updated_at"] = now
        metadata[BUDGET_METADATA_KEY] = state
        await _write_metadata(conn, tenant_id, session_id, subject_id, metadata)
        return _reservation_from_mapping(entry, session_id, tenant_id, subject_id, acquired=True)

    async def _finalize_locked(
        self,
        conn: _Connection,
        row: Mapping[str, Any],
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        reservation_id: str,
        actual_tokens: int,
        actual_cost: float | None,
        replay_result: Mapping[str, Any] | None = None,
    ) -> BudgetReservation:
        metadata = _metadata_from_row(row)
        state = _budget_state(metadata)
        reservations = _reservations(state)
        existing = reservations.get(reservation_id)
        if existing is None:
            raise SessionBudgetError(
                "reservation_not_found", "cannot finalize usage without a persisted reservation"
            )
        reservation = _reservation_from_mapping(existing, session_id, tenant_id, subject_id)
        if reservation.status == "finalized":
            if reservation.actual_tokens != actual_tokens or reservation.actual_cost != actual_cost:
                raise SessionBudgetError(
                    "reservation_conflict",
                    "reservation_id already finalized with different usage",
                )
            if replay_result is not None and reservation.replay_result != replay_result:
                raise SessionBudgetError(
                    "reservation_conflict",
                    "reservation_id already finalized with different replay result",
                )
            return reservation
        if reservation.status != "pending":
            raise SessionBudgetError("reservation_conflict", "reservation is not pending")
        if actual_tokens > reservation.max_tokens:
            raise SessionBudgetError(
                "unreserved_usage", "actual_tokens exceeds the persisted reservation"
            )
        if reservation.max_cost is not None:
            if actual_cost is None:
                raise SessionBudgetError("missing_cost_actual", "actual_cost is required")
            if actual_cost > reservation.max_cost:
                raise SessionBudgetError(
                    "unreserved_usage", "actual_cost exceeds the persisted reservation"
                )

        used_tokens = _nonnegative_counter(state.get("used_tokens"), "used_tokens")
        reserved_tokens = _nonnegative_counter(state.get("reserved_tokens"), "reserved_tokens")
        used_cost = _nonnegative_float_counter(state.get("used_cost"), "used_cost")
        reserved_cost = _nonnegative_float_counter(state.get("reserved_cost"), "reserved_cost")
        finalized_cost = actual_cost or 0.0
        now = _now()
        existing.update(
            {
                "status": "finalized",
                "finalized_at": now,
                "actual_tokens": actual_tokens,
                "actual_cost": actual_cost,
                "replay_result": dict(replay_result) if replay_result is not None else None,
            }
        )
        state["used_tokens"] = used_tokens + actual_tokens
        state["reserved_tokens"] = max(0, reserved_tokens - reservation.max_tokens)
        state["used_cost"] = used_cost + finalized_cost
        state["reserved_cost"] = max(0.0, reserved_cost - (reservation.max_cost or 0.0))
        state["updated_at"] = now
        metadata[BUDGET_METADATA_KEY] = state
        await _write_metadata(conn, tenant_id, session_id, subject_id, metadata)
        return _reservation_from_mapping(existing, session_id, tenant_id, subject_id)

    async def _reset_locked(
        self,
        conn: _Connection,
        row: Mapping[str, Any],
        *,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        actor: str,
        reason: str | None,
    ) -> SessionBudgetStatus:
        metadata = _metadata_from_row(row)
        previous = copy.deepcopy(metadata.get(BUDGET_METADATA_KEY, {}))
        metadata.pop(BUDGET_METADATA_KEY, None)
        await _write_metadata(conn, tenant_id, session_id, subject_id, metadata)
        await _insert_reset_audit(
            conn,
            tenant_id=tenant_id,
            session_id=session_id,
            subject_id=subject_id,
            actor=actor,
            reason=reason,
            previous=previous,
        )
        return self._status_from_metadata(session_id, tenant_id, subject_id, metadata)

    def _status_from_metadata(
        self,
        session_id: str,
        tenant_id: str,
        subject_id: str,
        metadata: Mapping[str, Any],
    ) -> SessionBudgetStatus:
        state = _budget_state(metadata)
        reservations = tuple(
            _reservation_from_mapping(entry, session_id, tenant_id, subject_id)
            for entry in _reservations(state).values()
        )
        return SessionBudgetStatus(
            session_id=session_id,
            tenant_id=tenant_id,
            subject_id=subject_id,
            enabled=self.enabled,
            max_tokens_per_session=self.max_tokens_per_session,
            max_cost_per_session=self.max_cost_per_session,
            used_tokens=_nonnegative_counter(state.get("used_tokens"), "used_tokens"),
            reserved_tokens=_nonnegative_counter(state.get("reserved_tokens"), "reserved_tokens"),
            used_cost=_nonnegative_float_counter(state.get("used_cost"), "used_cost"),
            reserved_cost=_nonnegative_float_counter(state.get("reserved_cost"), "reserved_cost"),
            reservations=reservations,
        )


async def resolve_budget_session(
    pool: _Pool,
    config: RAGConfig | None = None,
    *,
    tenant_id: str,
    subject_id: str,
    auth_session_id: str,
    authenticated_subject_id: str | None = None,
    max_ttl_seconds: int = 6 * 60 * 60,
) -> BudgetSessionBinding:
    """Create or reuse an opaque tenant/subject budget session.

    The caller must pass values resolved by server authentication and membership
    checks. The original auth session ID is never returned as the budget session
    ID; it is only used as a deterministic hash input.
    """

    del config
    tenant_id = _require_text(tenant_id, "tenant_id")
    subject_id = _require_text(subject_id, "subject_id")
    auth_session_id = _require_text(auth_session_id, "auth_session_id")
    if authenticated_subject_id is not None:
        authenticated_subject_id = _require_text(
            authenticated_subject_id, "authenticated_subject_id"
        )
    max_ttl_seconds = _require_positive_int(max_ttl_seconds, "max_ttl_seconds")
    budget_session_id = derive_budget_session_id(
        tenant_id=tenant_id, subject_id=subject_id, auth_session_id=auth_session_id
    )

    async with pool.acquire() as conn:
        async with conn.transaction():
            await _set_runtime_context(conn, tenant_id, auth_session_id)
            auth_row = await conn.fetchrow(
                """
                SELECT session_id, tenant_id, subject_id, expires_at
                FROM rag_session_state
                WHERE session_id = $1
                """,
                auth_session_id,
            )
            if auth_row is None:
                raise SessionBudgetError(
                    "auth_session_not_found", "authenticated session was not found"
                )
            auth_expiry = _parse_datetime_value(auth_row.get("expires_at"))
            if auth_expiry is not None and auth_expiry <= datetime.now(UTC):
                raise SessionBudgetError(
                    "auth_session_expired", "authenticated session has expired"
                )
            auth_subject = str(auth_row.get("subject_id") or "")
            if authenticated_subject_id is not None and auth_subject != authenticated_subject_id:
                raise SessionBudgetError(
                    "auth_session_owner_conflict",
                    "authenticated session subject does not match the trusted user context",
                )
            expires_at = _bounded_budget_expiry(auth_expiry, max_ttl_seconds)
            metadata = {
                "agent_budget_session": {
                    "schema_version": 1,
                    "tenant_id": tenant_id,
                    "subject_id": subject_id,
                    "auth_session_fingerprint": _fingerprint(auth_session_id),
                    "auth_subject_fingerprint": _fingerprint(auth_subject),
                    "source": "server_authenticated_session",
                }
            }
            await _set_runtime_context(conn, tenant_id, budget_session_id)
            await conn.execute(
                """
                INSERT INTO rag_session_state (
                    session_id, tenant_id, subject_id, state, metadata, expires_at
                ) VALUES ($1, $2, $3, '{}'::jsonb, $4::jsonb, $5)
                ON CONFLICT (session_id, tenant_id) DO NOTHING
                """,
                budget_session_id,
                tenant_id,
                subject_id,
                json.dumps(metadata, sort_keys=True),
                expires_at,
            )
            budget_row = await conn.fetchrow(
                """
                SELECT session_id, tenant_id, subject_id, metadata, expires_at
                FROM rag_session_state
                WHERE tenant_id = $1 AND session_id = $2
                FOR UPDATE
                """,
                tenant_id,
                budget_session_id,
            )
            if budget_row is None:
                raise SessionBudgetError(
                    "budget_session_not_found", "budget session was not created"
                )
            if str(budget_row.get("subject_id") or "") != subject_id:
                raise SessionBudgetError(
                    "budget_session_owner_conflict",
                    "budget session belongs to a different subject",
                )
            budget_expires_at = _parse_datetime_value(budget_row.get("expires_at"))
            if budget_expires_at is not None and budget_expires_at <= datetime.now(UTC):
                raise SessionBudgetError("budget_session_expired", "budget session has expired")
            budget_metadata = _metadata_from_row(budget_row)
            stored_binding = budget_metadata.get("agent_budget_session")
            if not isinstance(stored_binding, Mapping):
                raise SessionBudgetError(
                    "budget_session_owner_conflict",
                    "budget session row is missing its server binding metadata",
                )
            expected_fingerprint = _fingerprint(auth_session_id)
            expected_auth_subject_fingerprint = _fingerprint(auth_subject)
            if (
                stored_binding.get("schema_version") != 1
                or stored_binding.get("tenant_id") != tenant_id
                or stored_binding.get("subject_id") != subject_id
                or stored_binding.get("auth_session_fingerprint") != expected_fingerprint
                or stored_binding.get("auth_subject_fingerprint")
                != expected_auth_subject_fingerprint
                or stored_binding.get("source") != "server_authenticated_session"
            ):
                raise SessionBudgetError(
                    "budget_session_owner_conflict",
                    "budget session binding does not match authenticated context",
                )
            return BudgetSessionBinding(
                budget_session_id=budget_session_id,
                tenant_id=tenant_id,
                subject_id=subject_id,
                expires_at=budget_expires_at,
                metadata=budget_metadata,
            )


def derive_budget_session_id(*, tenant_id: str, subject_id: str, auth_session_id: str) -> str:
    binding = json.dumps(
        [
            _require_text(tenant_id, "tenant_id"),
            _require_text(subject_id, "subject_id"),
            _require_text(auth_session_id, "auth_session_id"),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "budget:" + hashlib.sha256(binding.encode("utf-8")).hexdigest()[:48]


async def _set_runtime_context(conn: _Connection, tenant_id: str, session_id: str) -> None:
    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
    await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", session_id)


async def _write_metadata(
    conn: _Connection,
    tenant_id: str,
    session_id: str,
    subject_id: str,
    metadata: Mapping[str, Any],
) -> None:
    await conn.execute(
        """
        UPDATE rag_session_state
        SET metadata = $4::jsonb, updated_at = CURRENT_TIMESTAMP
        WHERE tenant_id = $1 AND session_id = $2 AND subject_id = $3
        """,
        tenant_id,
        session_id,
        subject_id,
        json.dumps(metadata, sort_keys=True),
    )


async def _insert_reset_audit(
    conn: _Connection,
    *,
    tenant_id: str,
    session_id: str,
    subject_id: str,
    actor: str,
    reason: str | None,
    previous: Mapping[str, Any],
) -> None:
    event_id = f"agent-budget-reset:{session_id}:{uuid4()}"
    payload = {
        "session_id": session_id,
        "subject_id": subject_id,
        "actor": actor,
        "reason": reason,
        "previous": previous,
    }
    await conn.execute(
        """
        INSERT INTO rag_audit_events (
            tenant_id, event_id, action, resource_type, resource_id,
            outcome, actor, metadata, event_type, target_table, payload
        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $3, $4, $8::jsonb)
        """,
        tenant_id,
        event_id,
        "agent_budget.reset",
        "rag_session_state",
        session_id,
        "success",
        actor,
        json.dumps(payload, sort_keys=True),
    )


def _metadata_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    raw = row.get("metadata")
    if raw is None:
        return {}
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise SessionBudgetError("invalid_budget_state", "session metadata must be an object")
        return copy.deepcopy(parsed)
    if isinstance(raw, Mapping):
        return copy.deepcopy(dict(raw))
    raise SessionBudgetError("invalid_budget_state", "session metadata must be an object")


def _budget_state(metadata: Mapping[str, Any]) -> dict[str, Any]:
    raw = metadata.get(BUDGET_METADATA_KEY)
    if raw is None:
        return {
            "schema_version": BUDGET_SCHEMA_VERSION,
            "used_tokens": 0,
            "reserved_tokens": 0,
            "used_cost": 0.0,
            "reserved_cost": 0.0,
            "reservations": {},
        }
    if not isinstance(raw, Mapping):
        raise SessionBudgetError("invalid_budget_state", "agent budget metadata must be an object")
    state = dict(raw)
    state.setdefault("schema_version", BUDGET_SCHEMA_VERSION)
    state.setdefault("used_tokens", 0)
    state.setdefault("reserved_tokens", 0)
    state.setdefault("used_cost", 0.0)
    state.setdefault("reserved_cost", 0.0)
    state.setdefault("reservations", {})
    _reservations(state)
    return state


def _reservations(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = state.get("reservations")
    if not isinstance(raw, dict):
        raise SessionBudgetError("invalid_budget_state", "budget reservations must be an object")
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            raise SessionBudgetError("invalid_budget_state", "budget reservations are malformed")
    return cast(dict[str, dict[str, Any]], raw)


def _reservation_from_mapping(
    entry: Mapping[str, Any],
    session_id: str,
    tenant_id: str,
    subject_id: str,
    *,
    acquired: bool = False,
) -> BudgetReservation:
    return BudgetReservation(
        reservation_id=_require_text(str(entry.get("reservation_id", "")), "reservation_id"),
        session_id=session_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        model=_require_text(str(entry.get("model", DEFAULT_MODEL)), "model"),
        max_tokens=_require_nonnegative_int(entry.get("max_tokens"), "max_tokens"),
        max_cost=_optional_nonnegative_float(entry.get("max_cost"), "max_cost"),
        status=_require_text(str(entry.get("status", "")), "status"),
        created_at=_require_text(str(entry.get("created_at", "")), "created_at"),
        finalized_at=cast(str | None, entry.get("finalized_at")),
        actual_tokens=(
            None
            if entry.get("actual_tokens") is None
            else _require_nonnegative_int(entry.get("actual_tokens"), "actual_tokens")
        ),
        actual_cost=_optional_nonnegative_float(entry.get("actual_cost"), "actual_cost"),
        acquired=acquired,
        replay_result=_optional_replay_result(entry.get("replay_result")),
    )


def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SessionBudgetError("invalid_input", f"{field_name} must be nonempty text")
    return value.strip()


def _require_nonnegative_int(value: object, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise SessionBudgetError("invalid_input", f"{field_name} must be a nonnegative integer")
    return value


def _require_positive_int(value: object, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise SessionBudgetError("invalid_input", f"{field_name} must be a positive integer")
    return value


def _optional_nonnegative_float(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SessionBudgetError("invalid_input", f"{field_name} must be finite and nonnegative")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise SessionBudgetError("invalid_input", f"{field_name} must be finite and nonnegative")
    return numeric


def _nonnegative_counter(value: object, field_name: str) -> int:
    return _require_nonnegative_int(value, field_name)


def _nonnegative_float_counter(value: object, field_name: str) -> float:
    numeric = _optional_nonnegative_float(value, field_name)
    if numeric is None:
        raise SessionBudgetError("invalid_budget_state", f"{field_name} is required")
    return numeric


def _validate_limits(max_tokens: int | None, max_cost: float | None) -> None:
    if max_tokens is not None:
        _require_nonnegative_int(max_tokens, "rag_budget_max_tokens_per_session")
        if max_tokens == 0:
            raise SessionBudgetError(
                "invalid_config", "rag_budget_max_tokens_per_session must be positive"
            )
    if max_cost is not None:
        _optional_nonnegative_float(max_cost, "rag_budget_max_cost_per_session")


def _bounded_budget_expiry(raw_expires_at: object, max_ttl_seconds: int) -> datetime:
    now = datetime.now(UTC)
    max_expiry = now + timedelta(seconds=max_ttl_seconds)
    auth_expiry = _parse_datetime_value(raw_expires_at)
    if auth_expiry is None:
        return max_expiry
    return min(auth_expiry, max_expiry)


def _parse_datetime_value(value: object) -> datetime | None:
    if value in {None, ""}:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _optional_replay_result(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise SessionBudgetError("invalid_input", "replay_result must be an object")
    schema_version = value.get("schema_version")
    if schema_version != 1:
        raise SessionBudgetError("invalid_input", "replay_result schema_version must be 1")
    kind = value.get("kind")
    if kind != "llm_generation":
        raise SessionBudgetError("invalid_input", "replay_result kind is unsupported")
    text = value.get("text")
    if not isinstance(text, str):
        raise SessionBudgetError("invalid_input", "replay_result text must be a string")
    usage = value.get("usage")
    if not isinstance(usage, Mapping):
        raise SessionBudgetError("invalid_input", "replay_result usage must be an object")
    raw_usage = value.get("raw_usage")
    if raw_usage is not None and not isinstance(raw_usage, Mapping):
        raise SessionBudgetError("invalid_input", "replay_result raw_usage must be an object")
    normalized: dict[str, Any] = {
        "schema_version": 1,
        "kind": "llm_generation",
        "text": text,
        "usage": dict(usage),
    }
    if raw_usage is not None:
        normalized["raw_usage"] = dict(raw_usage)
    return normalized


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


__all__ = [
    "BUDGET_METADATA_KEY",
    "BudgetSessionBinding",
    "BudgetReservation",
    "SessionBudgetError",
    "SessionBudgetService",
    "SessionBudgetStatus",
    "derive_budget_session_id",
    "resolve_budget_session",
]
