from __future__ import annotations

from dataclasses import dataclass, field

from voice_agent.call_interaction import (
    CallInteractionHandle,
    WaitEvent,
    get_active_call_interaction,
    wait_for_user,
)


@dataclass
class FakeClock:
    value: float = 100.0

    def __call__(self) -> float:
        return self.value


@dataclass
class FakeIdle:
    calls: list[str] = field(default_factory=list)

    def explicit_wait_started(self) -> None:
        self.calls.append("wait_started")

    def explicit_wait_finished(self) -> None:
        self.calls.append("wait_finished")

    def notify_activity(self, source: str) -> None:
        self.calls.append(f"activity:{source}")

    def silent_completion(self) -> None:
        self.calls.append("silent_completion")


def test_active_context_routes_wait_tool_and_resets_after_exit() -> None:
    clock = FakeClock()
    handle = CallInteractionHandle(call_id="CA1", clock=clock)

    assert get_active_call_interaction() is None
    assert wait_for_user(5)["error"] == "media_unavailable"

    with handle.active(invocation_id="wait-1"):
        result = wait_for_user(5)

    assert result["success"] is True
    assert result["operation_status"] == "succeeded"
    assert result["wait_status"] == "armed"
    assert result["deadline_monotonic"] == 105.0
    assert result["wait_active"] is True
    assert get_active_call_interaction() is None


def test_wait_validation_rejects_bool_float_and_out_of_range_values() -> None:
    handle = CallInteractionHandle(call_id="CA1")

    for value in [True, 1.0, 0, 121]:
        with handle.active(invocation_id="wait-1"):
            result = handle.wait_for_user(value)  # type: ignore[arg-type]
        assert result["success"] is False
        assert result["error"] == "invalid_duration_seconds"


def test_wait_replay_does_not_renew_deadline_and_new_invocation_replaces() -> None:
    events: list[WaitEvent] = []
    clock = FakeClock()
    idle = FakeIdle()
    handle = CallInteractionHandle(call_id="CA1", clock=clock, on_event=events.append)
    handle.attach_idle(idle)

    with handle.active(invocation_id="wait-1"):
        first = handle.wait_for_user(10)
    clock.value = 105.0
    with handle.active(invocation_id="wait-1"):
        replay = handle.wait_for_user(10)
    with handle.active(invocation_id="wait-2"):
        replaced = handle.wait_for_user(10)

    assert first["deadline_monotonic"] == 110.0
    assert replay["wait_status"] == "replayed"
    assert replay["deadline_monotonic"] == 110.0
    assert replaced["wait_status"] == "replaced"
    assert replaced["deadline_monotonic"] == 115.0
    assert [event.status for event in events] == ["armed", "replayed", "replaced"]
    assert idle.calls == ["wait_started", "wait_started"]


def test_expired_wait_and_dtmf_activity_resume_idle() -> None:
    events: list[WaitEvent] = []
    clock = FakeClock()
    idle = FakeIdle()
    handle = CallInteractionHandle(call_id="CA1", clock=clock, on_event=events.append)
    handle.attach_idle(idle)

    with handle.active(invocation_id="wait-1"):
        handle.wait_for_user(3)
    clock.value = 103.0

    assert handle.expire_wait() is True
    assert handle.wait_deadline is None
    assert [event.status for event in events] == ["armed", "expired"]
    assert idle.calls == ["wait_started", "wait_finished", "activity:wait_expired"]

    with handle.active(invocation_id="wait-2"):
        handle.wait_for_user(3)
    handle.notify_activity("dtmf")

    assert handle.wait_deadline is None
    assert events[-1].status == "resumed"
    assert events[-1].source == "dtmf"
    assert idle.calls[-2:] == ["wait_finished", "activity:dtmf"]


def test_completed_wait_replay_does_not_rearm_after_expiry_or_voice() -> None:
    events: list[WaitEvent] = []
    clock = FakeClock()
    handle = CallInteractionHandle(call_id="CA1", clock=clock, on_event=events.append)

    with handle.active(invocation_id="wait-1"):
        handle.wait_for_user(3)
    clock.value = 103.0
    assert handle.expire_wait() is True
    with handle.active(invocation_id="wait-1"):
        expired_replay = handle.wait_for_user(3)

    assert expired_replay["wait_status"] == "replayed_completed"
    assert expired_replay["wait_active"] is False
    assert expired_replay["deadline_monotonic"] is None

    with handle.active(invocation_id="wait-2"):
        handle.wait_for_user(3)
    handle.notify_activity("voice")
    with handle.active(invocation_id="wait-2"):
        voice_replay = handle.wait_for_user(3)

    assert voice_replay["wait_status"] == "replayed_completed"
    assert voice_replay["wait_active"] is False
    assert events[-1].status == "replayed_completed"


def test_close_cancels_wait_and_returns_media_unavailable() -> None:
    events: list[WaitEvent] = []
    handle = CallInteractionHandle(call_id="CA1", on_event=events.append)

    with handle.active(invocation_id="wait-1"):
        handle.wait_for_user(10)
    handle.close()

    with handle.active(invocation_id="wait-2"):
        assert handle.wait_for_user(10)["error"] == "media_unavailable"
    assert events[-1].status == "closed"


def test_handles_are_isolated_per_call() -> None:
    first = CallInteractionHandle(call_id="CA1", clock=FakeClock(10.0))
    second = CallInteractionHandle(call_id="CA2", clock=FakeClock(20.0))

    with first.active(invocation_id="one"):
        assert first.wait_for_user(5)["deadline_monotonic"] == 15.0
    with second.active(invocation_id="two"):
        assert second.wait_for_user(5)["deadline_monotonic"] == 25.0
    assert first.wait_deadline == 15.0
    assert second.wait_deadline == 25.0


def test_wait_tool_schema_does_not_expose_invocation_id() -> None:
    from voice_agent.tools.call_controls import TOOL_DEFINITION

    assert TOOL_DEFINITION["required"] == ["duration_seconds"]
    assert set(TOOL_DEFINITION["parameters"]) == {"duration_seconds"}
