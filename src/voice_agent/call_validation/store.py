"""SQLite-backed private store for the v4 call-suite fixtures."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, cast

from .manifest import CAPABILITIES, CASES, suite_manifest
from .scope import CallTestScope

STORE_FILENAME = "call-suite.sqlite3"
MAX_CALL_ATTEMPTS = 3
RESERVATION_TTL_SECONDS = 120
ARM_TTL_SECONDS = 60
BARRIER_WATCHDOG_SECONDS = 8.0
SUPPORTED_CASES = frozenset({"V1", "V2", "V3"})
CASE_REQUIRED_DIRECTIONS = {"V1": "outbound", "V2": "outbound", "V3": "inbound"}
ALLOWED_FAULT_STAGES = frozenset(
    {
        "fail_before_effect",
        "error_before_effect",
        "read_failure",
        "delay_until_input_context_updated",
        "input_context_updated",
        "delay_until_disconnect",
        "disconnect",
        "commit_then_exception",
    }
)
FAULT_CONSUMING_ORIGIN = "llm"
NON_FAULT_CONSUMING_ORIGINS = frozenset({"prefetch", "readback", "post_call"})
TOTAL_CALL_CEILING_SECONDS = 660
CASE_CEILING_SECONDS = {"V1": 195, "V2": 240, "V3": 225}
CASE_TO_GROUP = {str(case["id"]): str(case["call"]) for case in CASES}
PROVIDER_DURATION_KEYS = (
    "CallDuration",
    "call_duration",
    "duration",
    "duration_seconds",
    "Duration",
)


class SuiteStoreError(RuntimeError):
    """Base error for call-suite storage failures."""


class ReservationError(SuiteStoreError):
    """Raised when a call reservation cannot be made or bound."""


class ScopeError(SuiteStoreError):
    """Raised when a call scope is absent, expired, or closed."""


class UnsupportedFixtureError(SuiteStoreError):
    """Raised when a fixture operation is outside the controlled catalog."""


class FixtureUncertainError(SuiteStoreError):
    """Raised after a controlled commit when the dispatcher must emit uncertainty."""

    def __init__(self, *, receipt: dict[str, Any]):
        super().__init__("controlled fixture committed and failed before returning")
        self.receipt = receipt


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D+", "", phone)
    if not digits:
        raise ValueError("phone must contain at least one digit")
    return digits


def redact_phone(phone: str) -> str:
    digits = normalize_phone(phone)
    if len(digits) <= 4:
        return "*" * len(digits)
    return f"{'*' * (len(digits) - 4)}{digits[-4:]}"


def stable_phone_hash(phone: str) -> str:
    return hashlib.sha256(normalize_phone(phone).encode("utf-8")).hexdigest()


def controlled_wait_seconds(tool_timeout_seconds: float) -> float:
    """Return the maximum controlled barrier wait below the tool timeout."""

    if tool_timeout_seconds <= 1:
        return 0
    return min(BARRIER_WATCHDOG_SECONDS, max(0.0, tool_timeout_seconds - 1.0))


class SuiteStore:
    """Private SQLite store for one call-suite run directory."""

    def __init__(self, run_dir: Path | str):
        self.run_dir = Path(run_dir)
        self.db_path = self.run_dir / STORE_FILENAME
        if not self.db_path.exists():
            raise FileNotFoundError(self.db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._enable_pragmas()
        self._ensure_schema()

    @classmethod
    def prepare(
        cls,
        run_dir: Path | str,
        phone: str,
        *,
        run_id: str | None = None,
        chain_id: str | None = None,
    ) -> "SuiteStore":
        path = Path(run_dir)
        path.mkdir(parents=True, exist_ok=False, mode=0o700)
        db_path = path / STORE_FILENAME
        conn = sqlite3.connect(db_path, isolation_level=None)
        db_path.chmod(0o600)
        conn.row_factory = sqlite3.Row
        try:
            store = cls.__new__(cls)
            store.run_dir = path
            store.db_path = db_path
            store._lock = threading.RLock()
            store._conn = conn
            store._enable_pragmas()
            store._ensure_schema()
            now = _now()
            effective_run_id = run_id or f"run-{uuid.uuid4().hex}"
            effective_chain_id = chain_id or f"chain-{uuid.uuid4().hex}"
            contact_id = f"contact-{stable_phone_hash(phone)[:16]}"
            phone_norm = normalize_phone(phone)
            store._set_metadata(
                {
                    "run_id": effective_run_id,
                    "chain_id": effective_chain_id,
                    "contact_id": contact_id,
                    "contact_phone_norm": phone_norm,
                    "contact_phone_hash": stable_phone_hash(phone),
                    "contact_phone_redacted": redact_phone(phone),
                    "manifest_version": suite_manifest()["version"],
                    "created_at": str(now),
                    "status": "NOT_RUN",
                    "ready_for_calls": "false",
                }
            )
            store._conn.execute(
                "INSERT INTO manifests(version, payload_json, created_at) VALUES (?, ?, ?)",
                (
                    suite_manifest()["version"],
                    _json_dumps(suite_manifest()),
                    now,
                ),
            )
            store._seed_context(effective_chain_id)
            return store
        except Exception:
            conn.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def run_id(self) -> str:
        return self._metadata("run_id")

    @property
    def chain_id(self) -> str:
        return self._metadata("chain_id")

    def reserve_call(self, case: str, direction: str, phone: str) -> dict[str, Any]:
        if case not in SUPPORTED_CASES:
            raise ReservationError(f"unsupported call case {case!r}")
        direction_norm = _normalize_direction(direction)
        expected_direction = CASE_REQUIRED_DIRECTIONS[case]
        if direction_norm != expected_direction:
            raise ReservationError(f"{case} reservations must be {expected_direction}")
        phone_norm = normalize_phone(phone)
        expected_phone = self._metadata("contact_phone_norm")
        if phone_norm != expected_phone:
            raise ReservationError("reservation phone does not match the call-suite contact")
        now = _now()
        with self._lock, self._transaction():
            if self._active_manual_reservation_row(now) is not None:
                raise ReservationError("another manual call reservation is still active")
            if self._active_manual_binding_row() is not None:
                raise ReservationError("another manual call is still active")
            count = self._conn.execute(
                "SELECT COUNT(*) FROM call_reservations WHERE attempt_number > 0"
            ).fetchone()[0]
            if count >= MAX_CALL_ATTEMPTS:
                raise ReservationError("call-suite attempt budget exhausted")
            attempt_number = int(count) + 1
            reservation_id = f"reservation-{uuid.uuid4().hex}"
            binding_id = f"binding-{uuid.uuid4().hex}"
            self._conn.execute(
                """
                INSERT INTO call_reservations(
                    reservation_id, run_id, chain_id, binding_id, case_group, direction,
                    phone_norm, phone_hash, phone_redacted, attempt_number, status,
                    created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?)
                """,
                (
                    reservation_id,
                    self.run_id,
                    self.chain_id,
                    binding_id,
                    case,
                    direction_norm,
                    phone_norm,
                    stable_phone_hash(phone),
                    redact_phone(phone),
                    attempt_number,
                    now,
                    now + RESERVATION_TTL_SECONDS,
                ),
            )
            self._receipt(
                "reservation",
                {
                    "reservation_id": reservation_id,
                    "binding_id": binding_id,
                    "case": case,
                    "direction": direction_norm,
                    "phone": redact_phone(phone),
                    "attempt_number": attempt_number,
                    "expires_at": now + RESERVATION_TTL_SECONDS,
                },
            )
            return {
                "reservation_id": reservation_id,
                "binding_id": binding_id,
                "case": case,
                "direction": direction_norm,
                "phone": redact_phone(phone),
                "attempt_number": attempt_number,
                "expires_at": now + RESERVATION_TTL_SECONDS,
            }

    def bind_call(self, call_sid: str, phone: str, direction: str) -> CallTestScope:
        if not call_sid or not call_sid.strip():
            raise ReservationError("call_sid is required")
        phone_norm = normalize_phone(phone)
        direction_norm = _normalize_direction(direction)
        now = _now()
        with self._lock, self._transaction():
            existing = self._conn.execute(
                "SELECT call_sid FROM call_bindings WHERE call_sid = ?",
                (call_sid,),
            ).fetchone()
            if existing:
                raise ReservationError("call_sid is already bound")
            row = self._conn.execute(
                """
                SELECT * FROM call_reservations
                WHERE status = 'reserved'
                  AND phone_norm = ?
                  AND direction = ?
                  AND expires_at >= ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (phone_norm, direction_norm, now),
            ).fetchone()
            if row is None:
                raise ReservationError("no active reservation matches phone and direction")
            self._conn.execute(
                """
                UPDATE call_reservations
                SET status = 'bound', bound_at = ?
                WHERE reservation_id = ?
                """,
                (now, row["reservation_id"]),
            )
            self._conn.execute(
                """
                INSERT INTO call_bindings(
                    call_sid, reservation_id, run_id, chain_id, binding_id, case_group,
                    direction, contact_id, contact_phone_norm, contact_phone_hash,
                    contact_phone_redacted, bound_at, closed_at, invalidated_at,
                    disconnect_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (
                    call_sid,
                    row["reservation_id"],
                    self.run_id,
                    self.chain_id,
                    row["binding_id"],
                    row["case_group"],
                    direction_norm,
                    self._metadata("contact_id"),
                    phone_norm,
                    stable_phone_hash(phone),
                    redact_phone(phone),
                    now,
                ),
            )
            scope = self._scope_from_binding(call_sid)
            self._receipt(
                "binding",
                {
                    "call_sid": call_sid,
                    "binding_id": scope.binding_id,
                    "case": row["case_group"],
                    "direction": direction_norm,
                    "phone": redact_phone(phone),
                },
                call_sid=call_sid,
            )
            return scope

    def bind_rehearsal_call(
        self,
        call_sid: str,
        phone: str,
        direction: str,
        *,
        layer: str,
    ) -> CallTestScope:
        """Bind an autonomous rehearsal call without consuming the human attempt budget."""

        if not call_sid or not call_sid.strip():
            raise ReservationError("call_sid is required")
        if not layer or not layer.strip():
            raise ReservationError("rehearsal layer is required")
        phone_norm = normalize_phone(phone)
        expected_phone = self._metadata("contact_phone_norm")
        if phone_norm != expected_phone:
            raise ReservationError("rehearsal phone does not match the call-suite contact")
        direction_norm = _normalize_direction(direction)
        now = _now()
        with self._lock, self._transaction():
            if self._binding_row(call_sid) is not None:
                raise ReservationError("call_sid is already bound")
            reservation_id = f"rehearsal-reservation-{uuid.uuid4().hex}"
            binding_id = f"rehearsal-binding-{uuid.uuid4().hex}"
            layer_name = layer.strip()
            rehearsal_chain_id = self._rehearsal_chain_id(layer_name)
            case_group = f"REHEARSAL:{layer_name}"
            self._seed_context(rehearsal_chain_id)
            self._conn.execute(
                """
                INSERT INTO call_reservations(
                    reservation_id, run_id, chain_id, binding_id, case_group, direction,
                    phone_norm, phone_hash, phone_redacted, attempt_number, status,
                    created_at, expires_at, bound_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'bound_rehearsal', ?, ?, ?)
                """,
                (
                    reservation_id,
                    self.run_id,
                    rehearsal_chain_id,
                    binding_id,
                    case_group,
                    direction_norm,
                    phone_norm,
                    stable_phone_hash(phone),
                    redact_phone(phone),
                    now,
                    now,
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO call_bindings(
                    call_sid, reservation_id, run_id, chain_id, binding_id, case_group,
                    direction, contact_id, contact_phone_norm, contact_phone_hash,
                    contact_phone_redacted, bound_at, closed_at, invalidated_at,
                    disconnect_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                """,
                (
                    call_sid,
                    reservation_id,
                    self.run_id,
                    rehearsal_chain_id,
                    binding_id,
                    case_group,
                    direction_norm,
                    self._metadata("contact_id"),
                    phone_norm,
                    stable_phone_hash(phone),
                    redact_phone(phone),
                    now,
                ),
            )
            scope = self._scope_from_binding(call_sid)
            self._receipt(
                "rehearsal_binding",
                {
                    "call_sid": call_sid,
                    "binding_id": scope.binding_id,
                    "layer": layer,
                    "direction": direction_norm,
                    "phone": redact_phone(phone),
                },
                call_sid=call_sid,
            )
            return scope

    def get_scope(self, call_sid: str) -> CallTestScope:
        with self._lock:
            return self._scope_from_binding(call_sid)

    def current_case(self, call_sid: str) -> dict[str, Any]:
        """Return the latest explicit current-case selection for a bound call."""

        with self._lock:
            row = self._binding_row(call_sid)
            if row is None:
                raise ScopeError("call is not bound to this suite run")
            receipt = self._conn.execute(
                """
                SELECT case_id, payload_json, created_at
                FROM receipts
                WHERE call_sid = ? AND kind = 'current_case_selected'
                ORDER BY id DESC
                LIMIT 1
                """,
                (call_sid,),
            ).fetchone()
            if receipt is None:
                raise ScopeError("current case has not been selected for this call")
            payload = json.loads(receipt["payload_json"])
            case_id = str(receipt["case_id"] or payload.get("case_id") or "")
            expected_group = CASE_TO_GROUP.get(case_id)
            if expected_group is None:
                raise ScopeError(f"unknown current case {case_id!r}")
            case_group = str(row["case_group"] or "")
            is_rehearsal = case_group.startswith("REHEARSAL:")
            if not is_rehearsal and case_group != expected_group:
                raise ScopeError(
                    f"current case {case_id!r} does not belong to call group {case_group!r}"
                )
            return {
                "call_sid": call_sid,
                "case_id": case_id,
                "case_group": expected_group,
                "selected_at": float(receipt["created_at"]),
                "is_rehearsal": is_rehearsal,
                "payload": payload,
            }

    def call_limits(self, scope: CallTestScope) -> dict[str, Any]:
        """Return local/provider duration accounting for the bound call and suite budget."""

        now = _now()
        with self._lock:
            row = self._require_scope(scope, allow_closed=True, allow_invalidated=True)
            case_group = str(row["case_group"] or "")
            is_rehearsal = case_group.startswith("REHEARSAL:")
            provider_duration = self._provider_duration_seconds(scope.call_sid)
            local_duration = self._local_duration_seconds(row, now=now)
            effective_duration = (
                provider_duration if provider_duration is not None else local_duration
            )
            total_connected = 0.0
            for binding in self._conn.execute(
                "SELECT * FROM call_bindings ORDER BY bound_at ASC"
            ).fetchall():
                if str(binding["case_group"] or "").startswith("REHEARSAL:"):
                    continue
                duration = self._provider_duration_seconds(binding["call_sid"])
                if duration is None:
                    duration = self._local_duration_seconds(binding, now=now)
                total_connected += duration
            case_ceiling = CASE_CEILING_SECONDS.get(case_group)
            current_counted = 0.0 if is_rehearsal else effective_duration
            other_connected = max(0.0, total_connected - current_counted)
            return {
                "call_sid": scope.call_sid,
                "case_group": "REHEARSAL" if is_rehearsal else case_group,
                "raw_case_group": case_group,
                "is_rehearsal": is_rehearsal,
                "case_ceiling_seconds": None if is_rehearsal else case_ceiling,
                "total_ceiling_seconds": TOTAL_CALL_CEILING_SECONDS,
                "max_connected_seconds": TOTAL_CALL_CEILING_SECONDS,
                "provider_duration_seconds": provider_duration,
                "local_duration_seconds": local_duration,
                "effective_duration_seconds": effective_duration,
                "total_connected_seconds": total_connected,
                "remaining_case_seconds": (
                    None
                    if is_rehearsal or case_ceiling is None
                    else max(0.0, case_ceiling - effective_duration)
                ),
                "remaining_total_seconds": max(0.0, TOTAL_CALL_CEILING_SECONDS - total_connected),
                "remaining_connected_seconds": max(
                    0.0,
                    TOTAL_CALL_CEILING_SECONDS - other_connected,
                ),
            }

    def claim_execution(
        self,
        scope: CallTestScope,
        execution_session_id: str,
        *,
        allow_closed: bool = False,
    ) -> None:
        """Bind a call-suite scope to one runtime execution session."""

        session_id = str(execution_session_id or "").strip()
        if not session_id:
            raise ScopeError("execution_session_id is required")
        now = _now()
        with self._lock, self._transaction():
            row = self._require_scope(scope, allow_closed=allow_closed)
            current_session_id = row["execution_session_id"]
            if current_session_id is None:
                cursor = self._conn.execute(
                    """
                    UPDATE call_bindings
                    SET execution_session_id = ?, execution_claimed_at = ?
                    WHERE call_sid = ?
                      AND execution_session_id IS NULL
                    """,
                    (session_id, now, scope.call_sid),
                )
                if cursor.rowcount != 1:
                    refreshed_row = self._binding_row(scope.call_sid)
                    current_session_id = (
                        refreshed_row["execution_session_id"] if refreshed_row else None
                    )
                    if current_session_id != session_id:
                        raise ScopeError("scope is already claimed by another session")
                self._receipt(
                    "execution_claimed",
                    {"call_sid": scope.call_sid, "execution_session_id": session_id},
                    call_sid=scope.call_sid,
                )
                return
            if current_session_id != session_id:
                raise ScopeError("scope is already claimed by another session")

    def close_call(self, call_sid: str, *, reason: str = "disconnect") -> None:
        now = _now()
        with self._lock, self._transaction():
            row = self._binding_row(call_sid)
            if row is None:
                raise ScopeError("call is not bound to this suite run")
            self._conn.execute(
                """
                UPDATE call_bindings
                SET closed_at = COALESCE(closed_at, ?),
                    local_media_ended_at = COALESCE(local_media_ended_at, ?),
                    local_media_duration_seconds = COALESCE(
                        local_media_duration_seconds,
                        MAX(0.0, ? - bound_at)
                    ),
                    disconnect_reason = ?
                WHERE call_sid = ?
                """,
                (now, now, now, reason, call_sid),
            )
            self._release_barrier_locked(
                call_sid=call_sid,
                case_id=None,
                tool_name=None,
                stage="disconnect",
                signal="disconnect",
                payload={"reason": reason},
            )
            refreshed = self._binding_row(call_sid)
            local_duration = (
                float(refreshed["local_media_duration_seconds"])
                if refreshed is not None and refreshed["local_media_duration_seconds"] is not None
                else None
            )
            self._receipt(
                "call_closed",
                {
                    "call_sid": call_sid,
                    "reason": reason,
                    "local_media_duration_seconds": local_duration,
                },
                call_sid=call_sid,
            )

    def invalidate_call(self, call_sid: str, *, reason: str = "session_finalized") -> None:
        now = _now()
        with self._lock, self._transaction():
            if self._binding_row(call_sid) is None:
                raise ScopeError("call is not bound to this suite run")
            self._conn.execute(
                """
                UPDATE call_bindings
                SET invalidated_at = COALESCE(invalidated_at, ?),
                    disconnect_reason = COALESCE(disconnect_reason, ?)
                WHERE call_sid = ?
                """,
                (now, reason, call_sid),
            )
            self._receipt(
                "call_invalidated",
                {"call_sid": call_sid, "reason": reason},
                call_sid=call_sid,
            )

    def record_provider_status(
        self,
        call_sid: str,
        status: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        now = _now()
        with self._lock, self._transaction():
            if self._binding_row(call_sid) is None:
                raise ScopeError("provider status requires a bound call")
            safe_payload = _redact_payload(payload or {})
            self._conn.execute(
                """
                INSERT INTO provider_status(call_sid, status, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (call_sid, status, _json_dumps(safe_payload), now),
            )
            self._receipt(
                "provider_status",
                {"call_sid": call_sid, "status": status, "payload": safe_payload},
                call_sid=call_sid,
            )

    def arm_case(
        self,
        call_sid: str,
        case_id: str,
        tool_name: str,
        stage: str,
        *,
        ttl_seconds: int = ARM_TTL_SECONDS,
        ordinal: int = 1,
    ) -> dict[str, Any]:
        if not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool):
            raise ValueError("ttl_seconds must be an integer")
        if ttl_seconds <= 0 or ttl_seconds > ARM_TTL_SECONDS:
            raise ValueError(f"ttl_seconds must be between 1 and {ARM_TTL_SECONDS}")
        if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal <= 0:
            raise ValueError("ordinal must be a positive integer")
        if case_id not in CASE_TO_GROUP:
            raise ValueError(f"unknown call-suite case_id: {case_id}")
        if stage not in ALLOWED_FAULT_STAGES:
            raise ValueError(f"unsupported fault stage: {stage}")
        self._assert_supported_fixture(tool_name, allow_local=False)
        now = _now()
        with self._lock, self._transaction():
            self._assert_case_compatible_with_binding(call_sid, case_id)
            self._require_open_binding(call_sid)
            arm_id = f"arm-{uuid.uuid4().hex}"
            self._conn.execute(
                """
                INSERT INTO fault_arms(
                    arm_id, call_sid, case_id, tool_name, stage, ordinal,
                    created_at, expires_at, consumed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    arm_id,
                    call_sid,
                    case_id,
                    tool_name,
                    stage,
                    ordinal,
                    now,
                    now + ttl_seconds,
                ),
            )
            receipt = {
                "arm_id": arm_id,
                "call_sid": call_sid,
                "case_id": case_id,
                "tool_name": tool_name,
                "stage": stage,
                "ordinal": ordinal,
                "expires_at": now + ttl_seconds,
            }
            self._receipt("case_armed", receipt, call_sid=call_sid, case_id=case_id)
            return receipt

    def consume_fault(
        self,
        scope: CallTestScope,
        tool_name: str,
        origin: str,
    ) -> dict[str, Any] | None:
        if origin != FAULT_CONSUMING_ORIGIN:
            if origin not in NON_FAULT_CONSUMING_ORIGINS:
                raise ValueError(f"unsupported fixture origin {origin!r}")
            self._receipt(
                "fault_not_consumed",
                {"tool_name": tool_name, "origin": origin},
                call_sid=scope.call_sid,
            )
            return None
        now = _now()
        with self._lock, self._transaction():
            self._require_scope(scope)
            row = self._conn.execute(
                """
                SELECT * FROM fault_arms
                WHERE call_sid = ?
                  AND tool_name = ?
                  AND consumed_at IS NULL
                  AND expires_at >= ?
                ORDER BY ordinal ASC, created_at ASC
                LIMIT 1
                """,
                (scope.call_sid, tool_name, now),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE fault_arms SET consumed_at = ? WHERE arm_id = ?",
                (now, row["arm_id"]),
            )
            payload = dict(row)
            payload["consumed_at"] = now
            self._receipt(
                "fault_consumed",
                {
                    "arm_id": row["arm_id"],
                    "tool_name": tool_name,
                    "origin": origin,
                    "stage": row["stage"],
                    "case_id": row["case_id"],
                },
                call_sid=scope.call_sid,
                case_id=row["case_id"],
            )
            return payload

    def release_barrier(
        self,
        call_sid: str,
        *,
        stage: str,
        signal: str = "input_context_updated",
        case_id: str | None = None,
        tool_name: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._lock, self._transaction():
            self._require_open_binding(call_sid)
            self._release_barrier_locked(
                call_sid=call_sid,
                case_id=case_id,
                tool_name=tool_name,
                stage=stage,
                signal=signal,
                payload=payload or {},
            )

    def release_input_barriers(
        self,
        scope: CallTestScope,
        context_revision: str | int | None,
    ) -> dict[str, Any]:
        """Release consumed V2.2 input-context barriers for this call scope only."""

        now = _now()
        released_arm_ids: list[str] = []
        with self._lock, self._transaction():
            self._require_scope(scope)
            rows = self._conn.execute(
                """
                SELECT * FROM fault_arms
                WHERE call_sid = ?
                  AND case_id = 'V2.2'
                  AND stage IN ('delay_until_input_context_updated', 'input_context_updated')
                  AND consumed_at IS NOT NULL
                  AND expires_at >= ?
                ORDER BY consumed_at ASC, ordinal ASC
                """,
                (scope.call_sid, now),
            ).fetchall()
            for row in rows:
                already_released = self._conn.execute(
                    """
                    SELECT id FROM barrier_events
                    WHERE call_sid = ?
                      AND case_id = ?
                      AND tool_name = ?
                      AND stage = ?
                      AND signal = 'input_context_updated'
                      AND released_at > ?
                    LIMIT 1
                    """,
                    (
                        scope.call_sid,
                        row["case_id"],
                        row["tool_name"],
                        row["stage"],
                        row["consumed_at"],
                    ),
                ).fetchone()
                if already_released is not None:
                    continue
                self._release_barrier_locked(
                    call_sid=scope.call_sid,
                    case_id=row["case_id"],
                    tool_name=row["tool_name"],
                    stage=row["stage"],
                    signal="input_context_updated",
                    payload={
                        "context_revision": context_revision,
                        "arm_id": row["arm_id"],
                        "consumed_at": row["consumed_at"],
                    },
                )
                released_arm_ids.append(str(row["arm_id"]))
        return {
            "released": len(released_arm_ids),
            "arm_ids": released_arm_ids,
            "context_revision": context_revision,
        }

    async def execute_fixture(
        self,
        scope: CallTestScope,
        name: str,
        arguments: dict[str, Any],
        *,
        origin: str = FAULT_CONSUMING_ORIGIN,
        tool_timeout_seconds: float | None = None,
        response_mode: str | None = None,
    ) -> dict[str, Any]:
        self._assert_supported_fixture(name, allow_local=False)
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a dictionary")
        if origin not in {FAULT_CONSUMING_ORIGIN, *NON_FAULT_CONSUMING_ORIGINS}:
            raise ValueError(f"unsupported fixture origin {origin!r}")
        allow_closed = origin == "post_call"
        self._require_scope(scope, allow_closed=allow_closed)
        self._validate_fixture_scope_arguments(scope, name, arguments)
        fault = self.consume_fault(scope, name, origin)
        if fault and fault["stage"] in {
            "fail_before_effect",
            "error_before_effect",
            "read_failure",
        }:
            return self._fixture_result(
                scope,
                name,
                origin,
                success=False,
                payload={
                    "error": "controlled_fixture_failure",
                    "operation_status": "failed",
                    "effect_status": "none",
                    "case_id": fault["case_id"],
                    "stage": fault["stage"],
                },
                case_id=fault["case_id"],
            )
        if fault and fault["stage"] in {
            "delay_until_input_context_updated",
            "input_context_updated",
        }:
            barrier_timeout = controlled_wait_seconds(
                tool_timeout_seconds or BARRIER_WATCHDOG_SECONDS + 1
            )
            released = await self._wait_for_barrier(
                scope.call_sid,
                stage=fault["stage"],
                signal="input_context_updated",
                case_id=fault["case_id"],
                tool_name=name,
                after=fault["consumed_at"],
                timeout=barrier_timeout,
            )
            if not released:
                return self._fixture_result(
                    scope,
                    name,
                    origin,
                    success=False,
                    payload={
                        "error": "controlled_barrier_not_reached",
                        "operation_status": "inconclusive",
                        "effect_status": "unknown",
                        "case_id": fault["case_id"],
                        "stage": fault["stage"],
                    },
                    case_id=fault["case_id"],
                )
        if fault and fault["stage"] in {"delay_until_disconnect", "disconnect"}:
            barrier_timeout = controlled_wait_seconds(
                tool_timeout_seconds or BARRIER_WATCHDOG_SECONDS + 1
            )
            released = await self._wait_for_barrier(
                scope.call_sid,
                stage="disconnect",
                signal="disconnect",
                case_id=fault["case_id"],
                tool_name=name,
                after=fault["consumed_at"],
                timeout=barrier_timeout,
            )
            if not released:
                return self._fixture_result(
                    scope,
                    name,
                    origin,
                    success=False,
                    payload={
                        "error": "controlled_disconnect_not_reached",
                        "operation_status": "inconclusive",
                        "effect_status": "unknown",
                        "case_id": fault["case_id"],
                        "stage": fault["stage"],
                    },
                    case_id=fault["case_id"],
                )

        if name == "get_customer_facts":
            return self._get_customer_facts(scope, origin=origin, case_id=_case_id(fault))
        if name == "get_customer_by_phone":
            return self._get_customer_by_phone(
                scope,
                arguments,
                origin=origin,
                case_id=_case_id(fault),
            )
        if name == "get_customer_by_id":
            return self._get_customer_by_id(
                scope,
                arguments,
                origin=origin,
                case_id=_case_id(fault),
            )
        if name == "get_last_call":
            return self._get_last_call(scope, origin=origin, case_id=_case_id(fault))
        if name == "get_call_history":
            return self._get_call_history(scope, origin=origin, case_id=_case_id(fault))
        if name == "add_customer_fact":
            return self._add_customer_fact(
                scope,
                arguments,
                origin=origin,
                case_id=_case_id(fault),
                allow_closed=allow_closed,
                response_mode=response_mode,
            )
        if name == "get_pending_tasks":
            return self._get_pending_tasks(scope, origin=origin, case_id=_case_id(fault))
        if name == "create_task":
            result = self._create_task(
                scope,
                arguments,
                origin=origin,
                case_id=_case_id(fault),
                allow_closed=allow_closed,
            )
            if fault and fault["stage"] == "commit_then_exception":
                raise FixtureUncertainError(receipt=result)
            return result
        if name == "save_call_summary":
            return self._save_call_summary(scope, arguments, origin=origin, case_id=_case_id(fault))
        if name == "update_call_transcript":
            return self._update_call_transcript(
                scope,
                arguments,
                origin=origin,
                case_id=_case_id(fault),
            )
        raise UnsupportedFixtureError(f"{name!r} is not routed to SQLite fixtures")

    def read_facts(self, scope: CallTestScope) -> list[dict[str, Any]]:
        self._require_scope(scope, allow_closed=True, allow_invalidated=True)
        rows = self._conn.execute(
            """
            SELECT fact_id, fact_type, fact_value, marker, origin, response_mode, created_at
            FROM customer_facts
            WHERE run_id = ? AND chain_id = ? AND contact_id = ?
            ORDER BY id ASC
            """,
            (scope.run_id, scope.chain_id, scope.contact_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def read_tasks(self, scope: CallTestScope) -> list[dict[str, Any]]:
        self._require_scope(scope, allow_closed=True, allow_invalidated=True)
        rows = self._conn.execute(
            """
            SELECT task_id, title, due_at, status, marker, origin, created_at
            FROM tasks
            WHERE run_id = ? AND chain_id = ? AND contact_id = ?
            ORDER BY id ASC
            """,
            (scope.run_id, scope.chain_id, scope.contact_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def read_call_history(self, scope: CallTestScope) -> list[dict[str, Any]]:
        self._require_scope(scope, allow_closed=True, allow_invalidated=True)
        rows = self._conn.execute(
            """
            SELECT kind, payload_json, created_at
            FROM call_artifacts
            WHERE run_id = ? AND chain_id = ? AND contact_id = ?
            ORDER BY id ASC
            """,
            (scope.run_id, scope.chain_id, scope.contact_id),
        ).fetchall()
        return [
            {
                "kind": row["kind"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def receipts(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT kind, chain_id, call_sid, case_id, payload_json, created_at
            FROM receipts
            ORDER BY id ASC
            """
        ).fetchall()
        return [
            {
                "kind": row["kind"],
                "chain_id": row["chain_id"],
                "call_sid": row["call_sid"],
                "case_id": row["case_id"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def record_evidence(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        call_sid: str | None = None,
        case_id: str | None = None,
    ) -> None:
        if call_sid is not None and self._binding_row(call_sid) is None:
            raise ScopeError("evidence call_sid is not bound to this suite run")
        with self._lock, self._transaction():
            self._receipt(kind, payload, call_sid=call_sid, case_id=case_id)

    def manifest(self) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT payload_json FROM manifests ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return json.loads(row["payload_json"]) if row else suite_manifest()

    def context_text(self, scope: CallTestScope) -> str:
        self._require_scope(scope, allow_closed=True, allow_invalidated=True)
        return "\n".join(
            [
                "Ficha sintetica da suite de chamada v4.",
                f"Contato de teste: {scope.contact_id}; telefone {scope.contact_phone}.",
                "Bloco A: R$ 1.234,56; 12,5%; -3,75; 5 kg; 20 °C; 90 km/h",
                (
                    "Bloco B: 01/05/2027 às 14:30; 00:05; 1º; 2ª; "
                    "CPF de exemplo: 012.345.678-09; CNPJ de exemplo: 01.234.567/0008-09; "
                    "PIX; Av. das Flores, nº 20, apto. 3"
                ),
                (
                    "Bloco C: AB007; 00042; ana.silva+teste@example.invalid; "
                    "+55 (11) 0000-0007"
                ),
            ]
        )

    def _enable_pragmas(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
                CREATE TABLE IF NOT EXISTS metadata(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS manifests(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS call_reservations(
                    reservation_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    chain_id TEXT NOT NULL,
                    binding_id TEXT NOT NULL,
                    case_group TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    phone_norm TEXT NOT NULL,
                    phone_hash TEXT NOT NULL,
                    phone_redacted TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    bound_at REAL
                );
                CREATE TABLE IF NOT EXISTS call_bindings(
                    call_sid TEXT PRIMARY KEY,
                    reservation_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    chain_id TEXT NOT NULL,
                    binding_id TEXT NOT NULL,
                    case_group TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    contact_id TEXT NOT NULL,
                    contact_phone_norm TEXT NOT NULL,
                    contact_phone_hash TEXT NOT NULL,
                    contact_phone_redacted TEXT NOT NULL,
                    bound_at REAL NOT NULL,
                    closed_at REAL,
                    local_media_ended_at REAL,
                    local_media_duration_seconds REAL,
                    invalidated_at REAL,
                    execution_session_id TEXT,
                    execution_claimed_at REAL,
                    disconnect_reason TEXT,
                    FOREIGN KEY(reservation_id) REFERENCES call_reservations(reservation_id)
                );
                CREATE TABLE IF NOT EXISTS provider_status(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS fault_arms(
                    arm_id TEXT PRIMARY KEY,
                    call_sid TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    consumed_at REAL
                );
                CREATE TABLE IF NOT EXISTS barrier_events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT NOT NULL,
                    case_id TEXT,
                    tool_name TEXT,
                    stage TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    released_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS customer_facts(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    chain_id TEXT NOT NULL,
                    call_sid TEXT NOT NULL,
                    contact_id TEXT NOT NULL,
                    fact_type TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    marker TEXT,
                    origin TEXT NOT NULL,
                    response_mode TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    chain_id TEXT NOT NULL,
                    call_sid TEXT NOT NULL,
                    contact_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    due_at TEXT,
                    status TEXT NOT NULL,
                    marker TEXT,
                    origin TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS call_artifacts(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    artifact_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    chain_id TEXT NOT NULL,
                    call_sid TEXT NOT NULL,
                    contact_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS receipts(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    chain_id TEXT NOT NULL,
                    call_sid TEXT,
                    case_id TEXT,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
        )
        self._ensure_column("call_bindings", "invalidated_at", "REAL")
        self._ensure_column("call_bindings", "execution_session_id", "TEXT")
        self._ensure_column("call_bindings", "execution_claimed_at", "REAL")
        self._ensure_column("call_bindings", "local_media_ended_at", "REAL")
        self._ensure_column("call_bindings", "local_media_duration_seconds", "REAL")

    def _seed_context(self, chain_id: str) -> None:
        contact_id = self._metadata("contact_id")
        existing = self._conn.execute(
            """
            SELECT fact_id FROM customer_facts
            WHERE run_id = ? AND chain_id = ? AND contact_id = ?
              AND marker = 'seed:initial_preference'
            LIMIT 1
            """,
            (self.run_id, chain_id, contact_id),
        ).fetchone()
        if existing is not None:
            return
        self._conn.execute(
            """
            INSERT INTO customer_facts(
                fact_id, run_id, chain_id, call_sid, contact_id, fact_type, fact_value,
                marker, origin, response_mode, created_at
            ) VALUES (?, ?, ?, '', ?, 'preference', 'sem preferencia registrada ainda',
                      'seed:initial_preference', 'prepare', 'normal', ?)
            """,
            (
                f"fact-{uuid.uuid4().hex}",
                self.run_id,
                chain_id,
                contact_id,
                _now(),
            ),
        )

    def _get_customer_facts(
        self,
        scope: CallTestScope,
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        facts = self.read_facts(scope)
        return self._fixture_result(
            scope,
            "get_customer_facts",
            origin,
            success=True,
            payload={"facts": facts, "count": len(facts)},
            case_id=case_id,
        )

    def _get_customer_by_phone(
        self,
        scope: CallTestScope,
        arguments: dict[str, Any],
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        phone = str(arguments.get("phone") or "")
        payload = (
            self._customer_payload(scope)
            if normalize_phone(phone) == self._metadata("contact_phone_norm")
            else {"id": None, "customer_id": None, "not_found": True}
        )
        return self._fixture_result(
            scope,
            "get_customer_by_phone",
            origin,
            success=True,
            payload=payload,
            case_id=case_id,
        )

    def _get_customer_by_id(
        self,
        scope: CallTestScope,
        arguments: dict[str, Any],
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        customer_id = str(arguments.get("customer_id") or arguments.get("id") or "")
        payload = (
            self._customer_payload(scope)
            if customer_id == scope.contact_id
            else {"id": None, "customer_id": None, "not_found": True}
        )
        return self._fixture_result(
            scope,
            "get_customer_by_id",
            origin,
            success=True,
            payload=payload,
            case_id=case_id,
        )

    def _get_last_call(
        self,
        scope: CallTestScope,
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        history = self.read_call_history(scope)
        last_call = history[-1] if history else None
        summary = ""
        if last_call and last_call.get("kind") == "summary":
            summary = str(last_call.get("payload", {}).get("summary") or "")
        return self._fixture_result(
            scope,
            "get_last_call",
            origin,
            success=True,
            payload={"last_call": last_call, "summary": summary},
            case_id=case_id,
        )

    def _get_call_history(
        self,
        scope: CallTestScope,
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        history = self.read_call_history(scope)
        return self._fixture_result(
            scope,
            "get_call_history",
            origin,
            success=True,
            payload={"calls": history, "count": len(history)},
            case_id=case_id,
        )

    def _customer_payload(self, scope: CallTestScope) -> dict[str, Any]:
        return {
            "id": scope.contact_id,
            "customer_id": scope.contact_id,
            "phone": scope.contact_phone,
            "name": "Contato Sintetico Suite v4",
            "status": "test_fixture",
        }

    def _add_customer_fact(
        self,
        scope: CallTestScope,
        arguments: dict[str, Any],
        *,
        origin: str,
        case_id: str | None,
        allow_closed: bool = False,
        response_mode: str | None = None,
    ) -> dict[str, Any]:
        response_mode = response_mode or arguments.get("response_mode", "normal")
        if response_mode not in {"normal", "silent_on_success"}:
            raise ValueError("response_mode must be normal or silent_on_success")
        # execute_fixture has already validated these public identity fields
        # against the private binding; they cannot become stored business data.
        business_args = {
            key: value for key, value in arguments.items()
            if key not in {"response_mode", "customer_id", "contact_id", "phone"}
        }
        forbidden = {"tenant_id", "organization_id", "org_id", "crm_scope", "_crm_scope"}
        if forbidden & set(business_args):
            raise ValueError("fixture arguments may not override test authority")
        fact_type = str(
            business_args.get("fact_type")
            or business_args.get("type")
            or business_args.get("name")
            or "note"
        )
        fact_value = str(
            business_args.get("fact_value")
            or business_args.get("value")
            or business_args.get("text")
            or business_args.get("content")
            or ""
        ).strip()
        if not fact_value:
            raise ValueError("fact value is required")
        marker = business_args.get("marker")
        fact_id = f"fact-{uuid.uuid4().hex}"
        with self._lock, self._transaction():
            self._require_scope(scope, allow_closed=allow_closed)
            self._conn.execute(
                """
                INSERT INTO customer_facts(
                    fact_id, run_id, chain_id, call_sid, contact_id, fact_type,
                    fact_value, marker, origin, response_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact_id,
                    scope.run_id,
                    scope.chain_id,
                    scope.call_sid,
                    scope.contact_id,
                    fact_type,
                    fact_value,
                    str(marker) if marker is not None else None,
                    origin,
                    response_mode,
                    _now(),
                ),
            )
        return self._fixture_result(
            scope,
            "add_customer_fact",
            origin,
            success=True,
            payload={
                "fact_id": fact_id,
                "fact_type": fact_type,
                "fact_value": fact_value,
                "response_mode": response_mode,
                "effect_status": "committed",
            },
            case_id=case_id,
        )

    def _get_pending_tasks(
        self,
        scope: CallTestScope,
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        tasks = self.read_tasks(scope)
        return self._fixture_result(
            scope,
            "get_pending_tasks",
            origin,
            success=True,
            payload={"tasks": tasks, "count": len(tasks)},
            case_id=case_id,
        )

    def _create_task(
        self,
        scope: CallTestScope,
        arguments: dict[str, Any],
        *,
        origin: str,
        case_id: str | None,
        allow_closed: bool = False,
    ) -> dict[str, Any]:
        forbidden = {"tenant_id", "organization_id", "org_id", "crm_scope", "_crm_scope"}
        if forbidden & set(arguments):
            raise ValueError("fixture arguments may not override test authority")
        title = str(arguments.get("title") or arguments.get("description") or "").strip()
        if not title:
            raise ValueError("title is required")
        due_at = arguments.get("due_at") or arguments.get("due_date")
        marker = arguments.get("marker")
        task_id = f"task-{uuid.uuid4().hex}"
        with self._lock, self._transaction():
            self._require_scope(scope, allow_closed=allow_closed)
            self._conn.execute(
                """
                INSERT INTO tasks(
                    task_id, run_id, chain_id, call_sid, contact_id, title,
                    due_at, status, marker, origin, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    task_id,
                    scope.run_id,
                    scope.chain_id,
                    scope.call_sid,
                    scope.contact_id,
                    title,
                    str(due_at) if due_at is not None else None,
                    str(marker) if marker is not None else None,
                    origin,
                    _now(),
                ),
            )
        return self._fixture_result(
            scope,
            "create_task",
            origin,
            success=True,
            payload={
                "task_id": task_id,
                "title": title,
                "due_at": str(due_at) if due_at is not None else None,
                "effect_status": "committed",
            },
            case_id=case_id,
        )

    def _save_call_summary(
        self,
        scope: CallTestScope,
        arguments: dict[str, Any],
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        summary = str(arguments.get("summary") or arguments.get("text") or "").strip()
        if not summary:
            raise ValueError("summary is required")
        call_id = self._insert_artifact(scope, "summary", {"summary": summary, "origin": origin})
        return self._fixture_result(
            scope,
            "save_call_summary",
            origin,
            success=True,
            payload={"call_id": call_id, "effect_status": "committed"},
            case_id=case_id,
        )

    def _update_call_transcript(
        self,
        scope: CallTestScope,
        arguments: dict[str, Any],
        *,
        origin: str,
        case_id: str | None,
    ) -> dict[str, Any]:
        transcript = str(arguments.get("transcript") or arguments.get("text") or "").strip()
        if not transcript:
            raise ValueError("transcript is required")
        call_id = str(arguments.get("call_id") or "")
        artifact_id = self._insert_artifact(
            scope,
            "transcript",
            {"call_id": call_id, "transcript": transcript, "origin": origin},
        )
        return self._fixture_result(
            scope,
            "update_call_transcript",
            origin,
            success=True,
            payload={"call_id": call_id or artifact_id, "effect_status": "committed"},
            case_id=case_id,
        )

    def _insert_artifact(self, scope: CallTestScope, kind: str, payload: dict[str, Any]) -> str:
        artifact_id = f"artifact-{uuid.uuid4().hex}"
        with self._lock, self._transaction():
            self._require_scope(scope, allow_closed=True)
            self._conn.execute(
                """
                INSERT INTO call_artifacts(
                    artifact_id, run_id, chain_id, call_sid, contact_id, kind,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    artifact_id,
                    scope.run_id,
                    scope.chain_id,
                    scope.call_sid,
                    scope.contact_id,
                    kind,
                    _json_dumps(_redact_payload(payload)),
                    _now(),
                ),
            )
        return artifact_id

    def _fixture_result(
        self,
        scope: CallTestScope,
        name: str,
        origin: str,
        *,
        success: bool,
        payload: dict[str, Any],
        case_id: str | None,
    ) -> dict[str, Any]:
        result = {
            "success": success,
            "tool_name": name,
            "origin": origin,
            "run_id": scope.run_id,
            "chain_id": scope.chain_id,
            "binding_id": scope.binding_id,
            **payload,
        }
        self._receipt(
            "fixture_result",
            {
                "tool_name": name,
                "origin": origin,
                "result": _redact_payload(result),
            },
            call_sid=scope.call_sid,
            case_id=case_id,
        )
        return result

    async def _wait_for_barrier(
        self,
        call_sid: str,
        *,
        stage: str,
        signal: str,
        case_id: str | None,
        tool_name: str | None,
        after: float | None,
        timeout: float,
    ) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                params: list[Any] = [call_sid, stage, signal]
                where = "call_sid = ? AND stage = ? AND signal = ?"
                if after is not None:
                    where += " AND released_at > ?"
                    params.append(after)
                if case_id is not None:
                    if signal == "disconnect":
                        where += " AND (case_id = ? OR case_id IS NULL)"
                    else:
                        where += " AND case_id = ?"
                    params.append(case_id)
                if tool_name is not None:
                    if signal == "disconnect":
                        where += " AND (tool_name = ? OR tool_name IS NULL)"
                    else:
                        where += " AND tool_name = ?"
                    params.append(tool_name)
                row = self._conn.execute(
                    f"SELECT id FROM barrier_events WHERE {where} ORDER BY released_at ASC LIMIT 1",
                    tuple(params),
                ).fetchone()
                if row is not None:
                    return True
            await asyncio.sleep(0.02)
        return False

    def _release_barrier_locked(
        self,
        *,
        call_sid: str,
        case_id: str | None,
        tool_name: str | None,
        stage: str,
        signal: str,
        payload: dict[str, Any],
    ) -> None:
        now = _now()
        self._conn.execute(
            """
            INSERT INTO barrier_events(
                call_sid, case_id, tool_name, stage, signal, payload_json, released_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call_sid,
                case_id,
                tool_name,
                stage,
                signal,
                _json_dumps(_redact_payload(payload)),
                now,
            ),
        )
        self._receipt(
            "barrier_released",
            {
                "call_sid": call_sid,
                "case_id": case_id,
                "tool_name": tool_name,
                "stage": stage,
                "signal": signal,
                "payload": _redact_payload(payload),
            },
            call_sid=call_sid,
            case_id=case_id,
        )

    def _set_metadata(self, values: dict[str, str]) -> None:
        for key, value in values.items():
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                (key, value),
            )

    def _metadata(self, key: str) -> str:
        row = self._conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        if row is None:
            raise SuiteStoreError(f"missing metadata key {key!r}")
        return str(row["value"])

    def _rehearsal_chain_id(self, layer: str) -> str:
        layer_key = layer.strip().lower()
        if layer_key == "providers_readback":
            layer_key = "providers"
        layer_key = re.sub(r"[^a-z0-9_.-]+", "_", layer_key) or "default"
        return f"{self.chain_id}:rehearsal:{layer_key}"

    def _binding_row(self, call_sid: str) -> sqlite3.Row | None:
        row = self._conn.execute(
            "SELECT * FROM call_bindings WHERE call_sid = ?",
            (call_sid,),
        ).fetchone()
        return cast(sqlite3.Row | None, row)

    def _active_manual_reservation_row(self, now: float) -> sqlite3.Row | None:
        row = self._conn.execute(
            """
            SELECT * FROM call_reservations
            WHERE attempt_number > 0
              AND status = 'reserved'
              AND expires_at >= ?
            ORDER BY created_at ASC
            LIMIT 1
            """,
            (now,),
        ).fetchone()
        return cast(sqlite3.Row | None, row)

    def _active_manual_binding_row(self) -> sqlite3.Row | None:
        row = self._conn.execute(
            """
            SELECT b.* FROM call_bindings b
            JOIN call_reservations r ON r.reservation_id = b.reservation_id
            WHERE r.attempt_number > 0
              AND b.closed_at IS NULL
              AND b.invalidated_at IS NULL
            ORDER BY b.bound_at ASC
            LIMIT 1
            """
        ).fetchone()
        return cast(sqlite3.Row | None, row)

    def _assert_case_compatible_with_binding(self, call_sid: str, case_id: str) -> None:
        row = self._binding_row(call_sid)
        if row is None:
            raise ScopeError("call is not bound to this suite run")
        expected_group = CASE_TO_GROUP.get(case_id)
        if expected_group is None:
            raise ValueError(f"unknown call-suite case_id: {case_id}")
        case_group = str(row["case_group"] or "")
        if case_group.startswith("REHEARSAL:"):
            return
        if case_group != expected_group:
            raise ValueError(f"case {case_id} belongs to {expected_group}, not {case_group}")

    def _provider_duration_seconds(self, call_sid: str) -> float | None:
        rows = self._conn.execute(
            "SELECT payload_json FROM provider_status WHERE call_sid = ?",
            (call_sid,),
        ).fetchall()
        durations: list[float] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            duration = _extract_duration_seconds(payload)
            if duration is not None:
                durations.append(duration)
        return max(durations) if durations else None

    @staticmethod
    def _local_duration_seconds(row: sqlite3.Row, *, now: float) -> float:
        stored = row["local_media_duration_seconds"]
        if stored is not None:
            return max(0.0, float(stored))
        ended_at = row["local_media_ended_at"] if "local_media_ended_at" in row.keys() else None
        end = float(ended_at) if ended_at is not None else now
        return max(0.0, end - float(row["bound_at"]))

    def _scope_from_binding(self, call_sid: str) -> CallTestScope:
        row = self._binding_row(call_sid)
        if row is None:
            raise ScopeError("call is not bound to this suite run")
        return CallTestScope(
            run_dir=self.run_dir,
            run_id=row["run_id"],
            chain_id=row["chain_id"],
            binding_id=row["binding_id"],
            call_sid=row["call_sid"],
            contact_id=row["contact_id"],
            contact_phone=row["contact_phone_redacted"],
        )

    def _require_open_binding(self, call_sid: str) -> sqlite3.Row:
        row = self._binding_row(call_sid)
        if row is None:
            raise ScopeError("call is not bound to this suite run")
        if row["closed_at"] is not None or row["invalidated_at"] is not None:
            raise ScopeError("call is already closed")
        return row

    def _require_scope(
        self,
        scope: CallTestScope,
        *,
        allow_closed: bool = False,
        allow_invalidated: bool = False,
    ) -> sqlite3.Row:
        row = self._binding_row(scope.call_sid)
        if row is None:
            raise ScopeError("scope is not bound to this suite run")
        if row["invalidated_at"] is not None and not allow_invalidated:
            raise ScopeError("scope is invalidated")
        if not allow_closed and row["closed_at"] is not None:
            raise ScopeError("scope is closed")
        expected = CallTestScope(
            run_dir=self.run_dir,
            run_id=row["run_id"],
            chain_id=row["chain_id"],
            binding_id=row["binding_id"],
            call_sid=row["call_sid"],
            contact_id=row["contact_id"],
            contact_phone=row["contact_phone_redacted"],
        )
        if scope != expected:
            raise ScopeError("scope does not match the bound call")
        return row

    def _validate_fixture_scope_arguments(
        self,
        scope: CallTestScope,
        name: str,
        arguments: dict[str, Any],
    ) -> None:
        row = self._binding_row(scope.call_sid)
        if row is None:
            raise ScopeError("scope is not bound to this suite run")
        for key in ("customer_id", "contact_id"):
            if key in arguments and str(arguments.get(key) or "") != scope.contact_id:
                raise ScopeError(f"{key} does not match the bound call-suite contact")
        if name == "get_customer_by_id" and "id" in arguments:
            if str(arguments.get("id") or "") != scope.contact_id:
                raise ScopeError("id does not match the bound call-suite contact")
        if "phone" in arguments:
            if normalize_phone(str(arguments.get("phone") or "")) != row["contact_phone_norm"]:
                raise ScopeError("phone does not match the bound call-suite contact")
        if name == "update_call_transcript" and arguments.get("call_id"):
            artifact = self._conn.execute(
                """
                SELECT artifact_id FROM call_artifacts
                WHERE artifact_id = ?
                  AND call_sid = ?
                  AND run_id = ?
                  AND chain_id = ?
                  AND contact_id = ?
                  AND kind = 'summary'
                LIMIT 1
                """,
                (
                    str(arguments.get("call_id")),
                    scope.call_sid,
                    scope.run_id,
                    scope.chain_id,
                    scope.contact_id,
                ),
            ).fetchone()
            if artifact is None:
                raise ScopeError("call_id does not belong to this call-suite summary")

    def _assert_supported_fixture(self, name: str, *, allow_local: bool) -> None:
        spec = CAPABILITIES.get(name)
        if spec is None:
            raise UnsupportedFixtureError(f"{name!r} is not in the call-suite capability catalog")
        if spec["kind"] == "local_control" and not allow_local:
            raise UnsupportedFixtureError(f"{name!r} is a real local control, not a SQLite fixture")

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        if column not in {row["name"] for row in rows}:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _receipt(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        call_sid: str | None = None,
        case_id: str | None = None,
    ) -> None:
        receipt_chain_id = self.chain_id
        if call_sid is not None:
            row = self._binding_row(call_sid)
            if row is not None:
                receipt_chain_id = str(row["chain_id"])
        self._conn.execute(
            """
            INSERT INTO receipts(
                run_id, chain_id, call_sid, case_id, kind, payload_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                receipt_chain_id,
                call_sid,
                case_id,
                kind,
                _json_dumps(_redact_payload(payload)),
                _now(),
            ),
        )

    def _transaction(self) -> _Transaction:
        return _Transaction(self._conn)


class _Transaction:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def __enter__(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        if exc_type is None:
            self._conn.execute("COMMIT")
        else:
            self._conn.execute("ROLLBACK")
        return False


def _normalize_direction(direction: str) -> str:
    direction_norm = direction.strip().lower()
    if direction_norm not in {"inbound", "outbound"}:
        raise ValueError("direction must be inbound or outbound")
    return direction_norm


def _case_id(fault: dict[str, Any] | None) -> str | None:
    return str(fault["case_id"]) if fault else None


def _extract_duration_seconds(payload: dict[str, Any]) -> float | None:
    for key in PROVIDER_DURATION_KEYS:
        if key not in payload:
            continue
        value = payload.get(key)
        if value is None:
            continue
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if duration >= 0:
            return duration
    return None


def _now() -> float:
    return time.time()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _redact_payload(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_lower = str(key).lower()
            sensitive_exact = {
                "phone",
                "contact_phone",
                "to",
                "from",
                "authorization",
                "token",
                "api_key",
                "auth_token",
                "access_token",
                "refresh_token",
                "password",
                "secret",
            }
            if key_lower in sensitive_exact or key_lower.endswith(
                ("_api_key", "_auth_token", "_password", "_secret")
            ):
                redacted[key] = "<redacted>"
            elif key_lower.endswith(("_phone", "_phone_norm")) and isinstance(item, str):
                try:
                    redacted[key] = redact_phone(item)
                except ValueError:
                    redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact_payload(item)
        return redacted
    if isinstance(value, list):
        return [_redact_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_payload(item) for item in value]
    if isinstance(value, CallTestScope):
        return _redact_payload(asdict(value))
    return value
