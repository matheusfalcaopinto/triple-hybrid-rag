"""Monotonic watchdogs for bounded manual validation calls."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

CallSuiteName = Literal["V1", "V2", "V3"]
StopReason = Literal["connected_limit", "no_useful_audio"]

CALL_CONNECTED_LIMIT_SECONDS: dict[CallSuiteName, int] = {
    "V1": 195,
    "V2": 240,
    "V3": 225,
}
MAX_TOTAL_CONNECTED_SECONDS = 660
NO_USEFUL_AUDIO_SECONDS = 20.0


@dataclass(frozen=True, slots=True)
class WatchdogStop:
    """A single terminal request to stop a validation call."""

    call_name: CallSuiteName
    reason: StopReason
    monotonic_s: float
    connected_elapsed_s: float
    connected_limit_s: float
    no_useful_audio_elapsed_s: float | None = None


StopCallback = Callable[[WatchdogStop], Awaitable[None] | None]
Clock = Callable[[], float]
WaitDeadlineProvider = Callable[[], float | None]


class CallSuiteWatchdog:
    """Enforce validation-call ceilings and normal-step no-audio guardrails.

    The connected ceiling always advances on the monotonic clock. The no-useful-audio
    guard is paused while the caller is speaking or while an explicit wait is active.
    """

    def __init__(
        self,
        *,
        call_name: CallSuiteName,
        remaining_total_seconds: float,
        on_stop: StopCallback,
        clock: Clock = time.monotonic,
        wait_deadline_provider: WaitDeadlineProvider | None = None,
        interaction: Any | None = None,
        no_useful_audio_seconds: float = NO_USEFUL_AUDIO_SECONDS,
    ) -> None:
        if call_name not in CALL_CONNECTED_LIMIT_SECONDS:
            raise ValueError(f"unsupported call_name: {call_name!r}")
        if remaining_total_seconds < 0:
            raise ValueError("remaining_total_seconds must be non-negative")
        if no_useful_audio_seconds <= 0:
            raise ValueError("no_useful_audio_seconds must be positive")

        self.call_name = call_name
        self._clock = clock
        self._on_stop = on_stop
        self._wait_deadline_provider = wait_deadline_provider
        self._interaction = interaction
        self._no_useful_audio_seconds = float(no_useful_audio_seconds)
        self._connected_limit_s = min(
            float(CALL_CONNECTED_LIMIT_SECONDS[call_name]),
            float(remaining_total_seconds),
            float(MAX_TOTAL_CONNECTED_SECONDS),
        )
        self._started_at: float | None = None
        self._last_useful_audio_at: float | None = None
        self._pause_started_at: float | None = None
        self._user_speaking = False
        self._closed = False
        self._stop: WatchdogStop | None = None

    @property
    def connected_limit_s(self) -> float:
        return self._connected_limit_s

    @property
    def stopped(self) -> WatchdogStop | None:
        return self._stop

    def start(self, *, connected_elapsed_seconds: float = 0.0) -> None:
        """Start both ceilings from the current monotonic instant."""

        if self._started_at is not None or self._closed:
            return
        if connected_elapsed_seconds < 0:
            raise ValueError("connected_elapsed_seconds must be non-negative")
        now = self._clock()
        self._started_at = now - connected_elapsed_seconds
        self._last_useful_audio_at = self._started_at
        if self._is_paused(now):
            self._pause_started_at = now

    def observe_audio(self, *, useful: bool = True) -> None:
        """Refresh the normal-step no-audio guard after useful bot audio."""

        if self._closed or self._stop is not None or not useful:
            return
        self._ensure_started()
        self._last_useful_audio_at = self._clock()

    def observe_user_speech(self, speaking: bool) -> None:
        """Pause or resume the no-useful-audio guard while the caller speaks."""

        if self._closed or self._stop is not None:
            return
        self._ensure_started()
        now = self._clock()
        was_paused = self._is_paused(now)
        self._user_speaking = speaking
        self._sync_pause(now, was_paused=was_paused)

    async def tick(self) -> WatchdogStop | None:
        """Evaluate limits and call the stop callback at most once."""

        if self._closed or self._stop is not None:
            return self._stop
        self._ensure_started()
        now = self._clock()
        was_paused = self._pause_started_at is not None
        self._sync_pause(now, was_paused=was_paused)

        connected_elapsed = now - self._started_at_or_now(now)
        if connected_elapsed >= self._connected_limit_s:
            return await self._stop_once(
                reason="connected_limit",
                now=now,
                connected_elapsed=connected_elapsed,
                no_useful_audio_elapsed=None,
            )

        if not self._is_paused(now):
            no_audio_elapsed = now - self._last_audio_or_now(now)
            if no_audio_elapsed >= self._no_useful_audio_seconds:
                return await self._stop_once(
                    reason="no_useful_audio",
                    now=now,
                    connected_elapsed=connected_elapsed,
                    no_useful_audio_elapsed=no_audio_elapsed,
                )
        return None

    def close(self) -> None:
        """Disable the watchdog without emitting a stop request."""

        self._closed = True

    def _ensure_started(self) -> None:
        if self._started_at is None:
            self.start()

    def _started_at_or_now(self, now: float) -> float:
        return self._started_at if self._started_at is not None else now

    def _last_audio_or_now(self, now: float) -> float:
        return self._last_useful_audio_at if self._last_useful_audio_at is not None else now

    def _wait_deadline(self) -> float | None:
        if self._wait_deadline_provider is not None:
            return self._wait_deadline_provider()
        if self._interaction is None:
            return None
        return getattr(self._interaction, "wait_deadline", None)

    def _is_paused(self, now: float) -> bool:
        deadline = self._wait_deadline()
        return self._user_speaking or (deadline is not None and now < deadline)

    def _sync_pause(self, now: float, *, was_paused: bool) -> None:
        paused = self._is_paused(now)
        if paused and not was_paused:
            self._pause_started_at = now
            return
        if not paused and was_paused:
            self._last_useful_audio_at = now
            self._pause_started_at = None

    async def _stop_once(
        self,
        *,
        reason: StopReason,
        now: float,
        connected_elapsed: float,
        no_useful_audio_elapsed: float | None,
    ) -> WatchdogStop:
        if self._stop is None:
            self._stop = WatchdogStop(
                call_name=self.call_name,
                reason=reason,
                monotonic_s=now,
                connected_elapsed_s=connected_elapsed,
                connected_limit_s=self._connected_limit_s,
                no_useful_audio_elapsed_s=no_useful_audio_elapsed,
            )
            result = self._on_stop(self._stop)
            if inspect.isawaitable(result):
                await result
        return self._stop
