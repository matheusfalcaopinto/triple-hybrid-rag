from __future__ import annotations

from dataclasses import dataclass

import pytest

from voice_agent.call_interaction import CallInteractionHandle
from voice_agent.call_validation.watchdog import (
    CALL_CONNECTED_LIMIT_SECONDS,
    MAX_TOTAL_CONNECTED_SECONDS,
    CallSuiteWatchdog,
    WatchdogStop,
)


@dataclass
class FakeClock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize(
    ("call_name", "limit"),
    [("V1", 195), ("V2", 240), ("V3", 225)],
)
@pytest.mark.asyncio
async def test_connected_limit_uses_call_specific_ceiling(call_name: str, limit: int) -> None:
    clock = FakeClock()
    stops: list[WatchdogStop] = []
    watchdog = CallSuiteWatchdog(
        call_name=call_name,  # type: ignore[arg-type]
        remaining_total_seconds=MAX_TOTAL_CONNECTED_SECONDS,
        clock=clock,
        on_stop=stops.append,
        no_useful_audio_seconds=999,
    )

    watchdog.start()
    clock.advance(limit - 0.1)
    assert await watchdog.tick() is None
    clock.advance(0.1)

    stop = await watchdog.tick()

    assert stop is not None
    assert stop.reason == "connected_limit"
    assert stop.connected_limit_s == CALL_CONNECTED_LIMIT_SECONDS[call_name]  # type: ignore[index]
    assert stops == [stop]


@pytest.mark.asyncio
async def test_connected_limit_is_capped_by_remaining_total_seconds() -> None:
    clock = FakeClock()
    stops: list[WatchdogStop] = []
    watchdog = CallSuiteWatchdog(
        call_name="V2",
        remaining_total_seconds=30,
        clock=clock,
        on_stop=stops.append,
        no_useful_audio_seconds=999,
    )

    watchdog.start()
    clock.advance(30)
    stop = await watchdog.tick()

    assert stop is not None
    assert stop.reason == "connected_limit"
    assert stop.connected_limit_s == 30


@pytest.mark.asyncio
async def test_no_useful_audio_stops_after_twenty_seconds_and_audio_refreshes() -> None:
    clock = FakeClock()
    stops: list[WatchdogStop] = []
    watchdog = CallSuiteWatchdog(
        call_name="V1",
        remaining_total_seconds=MAX_TOTAL_CONNECTED_SECONDS,
        clock=clock,
        on_stop=stops.append,
    )

    watchdog.start()
    clock.advance(19.9)
    assert await watchdog.tick() is None
    watchdog.observe_audio(useful=False)
    clock.advance(0.1)
    stop = await watchdog.tick()
    assert stop is not None
    assert stop.reason == "no_useful_audio"

    clock = FakeClock()
    stops = []
    watchdog = CallSuiteWatchdog(
        call_name="V1",
        remaining_total_seconds=MAX_TOTAL_CONNECTED_SECONDS,
        clock=clock,
        on_stop=stops.append,
    )
    watchdog.start()
    clock.advance(15)
    watchdog.observe_audio(useful=True)
    clock.advance(19.9)
    assert await watchdog.tick() is None
    clock.advance(0.1)
    assert (await watchdog.tick()).reason == "no_useful_audio"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_no_audio_guard_pauses_during_user_speech_but_connected_limit_continues() -> None:
    clock = FakeClock()
    stops: list[WatchdogStop] = []
    watchdog = CallSuiteWatchdog(
        call_name="V1",
        remaining_total_seconds=25,
        clock=clock,
        on_stop=stops.append,
    )

    watchdog.start()
    clock.advance(10)
    watchdog.observe_user_speech(True)
    clock.advance(14)
    assert await watchdog.tick() is None
    watchdog.observe_user_speech(False)
    clock.advance(1)

    stop = await watchdog.tick()

    assert stop is not None
    assert stop.reason == "connected_limit"


@pytest.mark.asyncio
async def test_no_audio_guard_pauses_during_explicit_wait_deadline() -> None:
    clock = FakeClock()
    stops: list[WatchdogStop] = []
    interaction = CallInteractionHandle(call_id="CA-WD", clock=clock)
    watchdog = CallSuiteWatchdog(
        call_name="V1",
        remaining_total_seconds=MAX_TOTAL_CONNECTED_SECONDS,
        clock=clock,
        interaction=interaction,
        on_stop=stops.append,
    )

    watchdog.start()
    with interaction.active(invocation_id="wait"):
        interaction.wait_for_user(30)
    clock.advance(29)
    assert await watchdog.tick() is None
    clock.advance(1)
    interaction.expire_wait()
    assert await watchdog.tick() is None
    clock.advance(19.9)
    assert await watchdog.tick() is None
    clock.advance(0.1)

    stop = await watchdog.tick()

    assert stop is not None
    assert stop.reason == "no_useful_audio"


@pytest.mark.asyncio
async def test_async_stop_callback_runs_once_and_close_blocks_late_stops() -> None:
    clock = FakeClock()
    stops: list[WatchdogStop] = []

    async def on_stop(stop: WatchdogStop) -> None:
        stops.append(stop)

    watchdog = CallSuiteWatchdog(
        call_name="V1",
        remaining_total_seconds=MAX_TOTAL_CONNECTED_SECONDS,
        clock=clock,
        on_stop=on_stop,
    )

    watchdog.start()
    clock.advance(20)
    first = await watchdog.tick()
    second = await watchdog.tick()
    watchdog.close()
    clock.advance(300)
    third = await watchdog.tick()

    assert first is not None
    assert second == first
    assert third == first
    assert stops == [first]

    stops.clear()
    another = CallSuiteWatchdog(
        call_name="V1",
        remaining_total_seconds=MAX_TOTAL_CONNECTED_SECONDS,
        clock=clock,
        on_stop=on_stop,
    )
    another.start()
    another.close()
    clock.advance(999)
    assert await another.tick() is None
    assert stops == []
