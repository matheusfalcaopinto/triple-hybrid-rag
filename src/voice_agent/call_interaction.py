"""Per-call interaction controls shared by local call tools and processors."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

ActivitySource = Literal["voice", "dtmf", "wait_expired", "tool", "manual"]
WaitStatus = Literal[
    "armed",
    "replayed",
    "replayed_completed",
    "replaced",
    "expired",
    "resumed",
    "closed",
]

_ACTIVE_INTERACTION: contextvars.ContextVar["CallInteractionHandle | None"] = (
    contextvars.ContextVar("voice_agent_call_interaction", default=None)
)
_ACTIVE_INVOCATION_ID: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("voice_agent_call_invocation_id", default=None)
)


@dataclass(frozen=True)
class WaitEvent:
    """State transition emitted by an explicit wait control."""

    status: WaitStatus
    invocation_id: str
    deadline: float | None
    source: ActivitySource | None = None


class CallInteractionHandle:
    """Mutable runtime handle for one active voice call."""

    def __init__(
        self,
        *,
        call_id: str,
        clock: Callable[[], float] = time.monotonic,
        on_event: Callable[[WaitEvent], Any] | None = None,
    ) -> None:
        self.call_id = call_id
        self._clock = clock
        self._on_event = on_event
        self._idle: Any | None = None
        self._closed = False
        self._wait_invocation_id: str | None = None
        self._wait_deadline: float | None = None
        self._wait_timer: asyncio.TimerHandle | None = None
        self._completed_wait_invocation_ids: set[str] = set()

    @property
    def is_active(self) -> bool:
        return not self._closed

    @property
    def wait_deadline(self) -> float | None:
        return self._wait_deadline

    def attach_idle(self, idle: Any) -> None:
        self._idle = idle

    @contextlib.contextmanager
    def active(self, *, invocation_id: str | None = None) -> Iterator["CallInteractionHandle"]:
        interaction_token = _ACTIVE_INTERACTION.set(self)
        invocation_token = _ACTIVE_INVOCATION_ID.set(_normalize_invocation_id(invocation_id))
        try:
            yield self
        finally:
            _ACTIVE_INVOCATION_ID.reset(invocation_token)
            _ACTIVE_INTERACTION.reset(interaction_token)

    def wait_for_user(self, duration_seconds: int) -> dict[str, Any]:
        """Arm an explicit wait and return immediately."""

        if self._closed:
            return _media_unavailable()
        if type(duration_seconds) is not int or not 1 <= duration_seconds <= 120:
            return {
                "success": False,
                "operation_status": "failed",
                "error": "invalid_duration_seconds",
                "details": "duration_seconds must be an integer from 1 to 120",
            }

        invocation_id = _ACTIVE_INVOCATION_ID.get()
        if invocation_id is None:
            return {
                "success": False,
                "operation_status": "failed",
                "error": "tool_invocation_id_required",
            }
        if invocation_id in self._completed_wait_invocation_ids:
            self._emit(WaitEvent("replayed_completed", invocation_id, None))
            return self._result("replayed_completed", deadline=None)

        if invocation_id == self._wait_invocation_id and self._wait_deadline is not None:
            self._emit(WaitEvent("replayed", invocation_id, self._wait_deadline))
            return self._result("replayed")

        status: WaitStatus = "replaced" if self._wait_invocation_id else "armed"
        self._cancel_wait_timer()
        self._wait_invocation_id = invocation_id
        self._wait_deadline = self._clock() + duration_seconds
        self._pause_idle_for_wait()
        self._schedule_wait_expiration(duration_seconds)
        self._emit(WaitEvent(status, invocation_id, self._wait_deadline))
        return self._result(status)

    def notify_activity(self, source: ActivitySource) -> None:
        if self._closed:
            return
        if source != "tool":
            self._finish_wait("resumed", source=source)
        idle = self._idle
        if idle is not None and hasattr(idle, "notify_activity"):
            idle.notify_activity(source)

    def silent_completion(self) -> None:
        idle = self._idle
        if not self._closed and idle is not None and hasattr(idle, "silent_completion"):
            idle.silent_completion()

    def deactivate(self) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        invocation_id = self._wait_invocation_id or ""
        self._closed = True
        self._cancel_wait_timer()
        self._wait_invocation_id = None
        self._wait_deadline = None
        if invocation_id:
            self._emit(WaitEvent("closed", invocation_id, None))

    def expire_wait(self) -> bool:
        if (
            self._closed
            or self._wait_invocation_id is None
            or self._wait_deadline is None
            or self._clock() < self._wait_deadline
        ):
            return False
        self._finish_wait("expired", source="wait_expired")
        self.notify_activity("wait_expired")
        return True

    def _result(
        self,
        status: WaitStatus,
        *,
        deadline: float | None | object = ...,
    ) -> dict[str, Any]:
        active_deadline = self._wait_deadline if deadline is ... else deadline
        return {
            "success": True,
            "operation_status": "succeeded",
            "control": "wait_for_user",
            "wait_status": status,
            "call_id": self.call_id,
            "deadline_monotonic": active_deadline,
            "wait_active": active_deadline is not None,
        }

    def _pause_idle_for_wait(self) -> None:
        idle = self._idle
        if idle is not None and hasattr(idle, "explicit_wait_started"):
            idle.explicit_wait_started()

    def _finish_wait(self, status: WaitStatus, *, source: ActivitySource | None) -> None:
        invocation_id = self._wait_invocation_id
        if invocation_id is None:
            return
        deadline = self._wait_deadline
        self._cancel_wait_timer()
        self._wait_invocation_id = None
        self._wait_deadline = None
        self._completed_wait_invocation_ids.add(invocation_id)
        idle = self._idle
        if idle is not None and hasattr(idle, "explicit_wait_finished"):
            idle.explicit_wait_finished()
        self._emit(WaitEvent(status, invocation_id, deadline, source))

    def _schedule_wait_expiration(self, duration_seconds: int) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._wait_timer = loop.call_later(duration_seconds, self.expire_wait)

    def _cancel_wait_timer(self) -> None:
        timer = self._wait_timer
        self._wait_timer = None
        if timer is not None and not timer.cancelled():
            timer.cancel()

    def _emit(self, event: WaitEvent) -> None:
        if self._on_event is None:
            return
        result = self._on_event(event)
        if inspect.isawaitable(result):
            asyncio.create_task(_await_event_callback(result))


def _media_unavailable() -> dict[str, Any]:
    return {
        "success": False,
        "operation_status": "failed",
        "error": "media_unavailable",
    }


def get_active_call_interaction() -> CallInteractionHandle | None:
    return _ACTIVE_INTERACTION.get()


def get_active_invocation_id() -> str | None:
    return _ACTIVE_INVOCATION_ID.get()


def wait_for_user(duration_seconds: int) -> dict[str, Any]:
    handle = get_active_call_interaction()
    if handle is None or not handle.is_active:
        return _media_unavailable()
    return handle.wait_for_user(duration_seconds)


def _normalize_invocation_id(invocation_id: str | None) -> str | None:
    normalized = str(invocation_id or "").strip()
    return normalized or None


async def _await_event_callback(awaitable: Awaitable[Any]) -> None:
    await awaitable
