"""Call lifecycle normalization helpers.

This keeps Twilio status and AMD classification rules close to the runtime
without coupling the voice agent to the OpenCall/Postgres lifecycle layer.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NewType

from .transports.playback_ledger import MarkId, SampleRange

IdleOutputId = NewType("IdleOutputId", str)

if TYPE_CHECKING:
    from .processors.runtime_frames import OutputEpoch
else:
    OutputEpoch = NewType("OutputEpoch", int)

TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed", "canceled"})
ACTIVE_STATUSES: frozenset[str] = frozenset({"created", "dialing", "ringing", "in_progress"})

PROVIDER_STATUS_MAP: dict[str, str] = {
    "created": "created",
    "queued": "created",
    "initiated": "dialing",
    "dialing": "dialing",
    "ringing": "ringing",
    "answered": "in_progress",
    "in-progress": "in_progress",
    "in_progress": "in_progress",
    "completed": "completed",
    "busy": "failed",
    "failed": "failed",
    "no-answer": "failed",
    "no_answer": "failed",
    "canceled": "canceled",
    "cancelled": "canceled",
}

AMD_CLASSIFICATION_MAP: dict[str, str] = {
    "human": "human",
    "machine": "machine",
    "machine_start": "machine",
    "machine_end_beep": "machine",
    "machine_end_silence": "machine",
    "machine_end_other": "machine",
    "fax": "fax",
    "unknown": "unknown",
    "timeout": "timeout",
    "amd_timeout": "timeout",
    "error": "error",
    "amd_error": "error",
    "failed": "error",
}

FAILURE_CLASS_MAP: dict[str, str] = {
    "busy": "busy",
    "no-answer": "no_answer",
    "no_answer": "no_answer",
    "failed": "provider_error",
    "canceled": "canceled",
    "cancelled": "canceled",
    "timeout": "provider_timeout",
    "amd_timeout": "provider_timeout",
    "error": "provider_error",
    "amd_error": "provider_error",
}


class UnknownCallStatus(ValueError):
    """Raised when a provider status cannot be mapped to the local lifecycle."""


@dataclass(slots=True)
class CallTerminationRequest:
    success: bool
    status: str
    message: str | None = None
    error: str | None = None

    def as_tool_result(self) -> dict[str, Any]:
        result: dict[str, Any] = {"success": self.success, "status": self.status}
        if self.message is not None:
            result["message"] = self.message
        if self.error is not None:
            result["error"] = self.error
        return result


class IdleDrainStatus(StrEnum):
    ACKNOWLEDGED = "acknowledged"
    TIMEOUT_UNKNOWN = "timeout_unknown"
    SEND_FAILURE = "send_failure"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class IdleOutputDrainOutcome:
    status: IdleDrainStatus
    output_id: IdleOutputId
    epoch: OutputEpoch
    mark_id: MarkId | None = None
    samples: SampleRange | None = None


class CallTerminationHandle:
    """Owned runtime handle for graceful per-call pipeline termination."""

    def __init__(self, *, call_sid: str = "", task: Any = None) -> None:
        self.call_sid = call_sid
        self._task = task
        self._requested = False
        self._dispatched = False
        self.reason: str | None = None
        self.idle_drain_outcome: IdleOutputDrainOutcome | None = None

    def attach_task(self, task: Any) -> None:
        self._task = task

    @property
    def is_ending(self) -> bool:
        """Whether graceful termination was accepted, even before EndFrame arrives."""
        return self._requested

    def request_stop(self, reason: str) -> CallTerminationRequest:
        if self._requested:
            return CallTerminationRequest(
                success=True,
                status="ending_call",
                message="Call termination is already in progress.",
            )
        if self._task is None or not hasattr(self._task, "stop_when_done"):
            return CallTerminationRequest(
                success=False,
                status="termination_unavailable",
                error="Active call task does not support graceful termination",
            )

        self._requested = True
        self.reason = reason
        return CallTerminationRequest(
            success=True,
            status="ending_call",
            message="Call will end after this response.",
        )

    def claim_idle_termination(self, outcome: IdleOutputDrainOutcome) -> bool:
        """Claim the single terminal frame after an identified idle drain."""
        if self._requested or self._dispatched:
            return False
        self._requested = True
        self.reason = "idle_timeout"
        self.idle_drain_outcome = outcome
        return True

    async def stop_if_requested(self) -> None:
        if not self._requested or self._dispatched or self._task is None:
            return

        self._dispatched = True
        await self._task.stop_when_done()


_active_call_termination_handle: ContextVar[CallTerminationHandle | None] = ContextVar(
    "active_call_termination_handle",
    default=None,
)


def activate_call_termination_handle(
    handle: CallTerminationHandle,
) -> Token[CallTerminationHandle | None]:
    return _active_call_termination_handle.set(handle)


def reset_call_termination_handle(token: Token[CallTerminationHandle | None]) -> None:
    _active_call_termination_handle.reset(token)


def request_active_call_termination(reason: str) -> CallTerminationRequest:
    handle = _active_call_termination_handle.get()
    if handle is None:
        return CallTerminationRequest(
            success=False,
            status="no_active_call",
            error="No active call context found",
        )
    return handle.request_stop(reason)


@dataclass(frozen=True, slots=True)
class CallLifecycleSnapshot:
    provider_status: str | None = None
    status: str | None = None
    amd_classification: str | None = None
    outcome_classification: str | None = None
    voicemail_classification: str | None = None
    failure_class: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "provider_status": self.provider_status,
            "status": self.status,
            "amd_classification": self.amd_classification,
            "outcome_classification": self.outcome_classification,
            "voicemail_classification": self.voicemail_classification,
            "failure_class": self.failure_class,
        }


def normalize_call_status(status: str | None) -> str | None:
    normalized = _normalize_bounded_value(status)
    if normalized is None:
        return None
    if normalized in PROVIDER_STATUS_MAP:
        return PROVIDER_STATUS_MAP[normalized]
    if normalized in TERMINAL_STATUSES or normalized in ACTIVE_STATUSES:
        return normalized
    raise UnknownCallStatus(f"unknown call status: {status}")


def is_terminal_status(status: str | None) -> bool:
    normalized = normalize_call_status(status)
    return normalized in TERMINAL_STATUSES if normalized is not None else False


def normalize_amd_classification(value: str | None) -> str | None:
    normalized = _normalize_bounded_value(value)
    if normalized is None:
        return None
    return AMD_CLASSIFICATION_MAP.get(normalized, "unknown")


def classify_call_outcome(
    *,
    provider_status: str | None,
    amd_classification: str | None = None,
) -> str | None:
    amd = normalize_amd_classification(amd_classification)
    if amd == "human":
        return "answered"
    if amd == "machine":
        return "voicemail"
    if amd == "fax":
        return "fax"
    if amd in {"timeout", "error"}:
        return "failed"

    normalized_status = _normalize_bounded_value(provider_status)
    if normalized_status in {"answered", "in_progress", "in-progress", "completed"}:
        return "answered"
    if normalized_status in {"busy", "no_answer", "no-answer", "failed", "canceled", "cancelled"}:
        return "failed"
    if amd == "unknown":
        return "unknown"
    return None


def classify_failure_class(
    *,
    provider_status: str | None,
    amd_classification: str | None = None,
) -> str | None:
    amd = normalize_amd_classification(amd_classification)
    if amd in {"timeout", "error"}:
        return FAILURE_CLASS_MAP[amd]

    normalized_status = _normalize_bounded_value(provider_status)
    if normalized_status is None:
        return None
    return FAILURE_CLASS_MAP.get(normalized_status)


def classify_voicemail(*, amd_classification: str | None) -> str | None:
    amd = normalize_amd_classification(amd_classification)
    if amd == "machine":
        return "voicemail"
    if amd == "fax":
        return "fax"
    return None


def lifecycle_snapshot(
    *,
    provider_status: str | None = None,
    amd_classification: str | None = None,
) -> CallLifecycleSnapshot:
    return CallLifecycleSnapshot(
        provider_status=_normalize_bounded_value(provider_status),
        status=normalize_call_status(provider_status),
        amd_classification=normalize_amd_classification(amd_classification),
        outcome_classification=classify_call_outcome(
            provider_status=provider_status,
            amd_classification=amd_classification,
        ),
        voicemail_classification=classify_voicemail(amd_classification=amd_classification),
        failure_class=classify_failure_class(
            provider_status=provider_status,
            amd_classification=amd_classification,
        ),
    )


def _normalize_bounded_value(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower().replace(" ", "_").replace("-", "_")
    return normalized or None
