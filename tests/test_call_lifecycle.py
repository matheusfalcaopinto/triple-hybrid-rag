from __future__ import annotations

import pytest
from starlette.datastructures import FormData


def test_normalizes_twilio_provider_statuses() -> None:
    from voice_agent.call_lifecycle import is_terminal_status, normalize_call_status

    assert normalize_call_status("queued") == "created"
    assert normalize_call_status("in-progress") == "in_progress"
    assert normalize_call_status("no-answer") == "failed"
    assert is_terminal_status("completed") is True
    assert is_terminal_status("ringing") is False


def test_classifies_amd_machine_as_voicemail() -> None:
    from voice_agent.call_lifecycle import lifecycle_snapshot

    snapshot = lifecycle_snapshot(amd_classification="machine_end_beep")

    assert snapshot.amd_classification == "machine"
    assert snapshot.outcome_classification == "voicemail"
    assert snapshot.voicemail_classification == "voicemail"
    assert snapshot.failure_class is None


def test_classifies_hyphenated_amd_machine_as_voicemail() -> None:
    from voice_agent.call_lifecycle import lifecycle_snapshot

    snapshot = lifecycle_snapshot(amd_classification="machine-end-beep")

    assert snapshot.amd_classification == "machine"
    assert snapshot.outcome_classification == "voicemail"
    assert snapshot.voicemail_classification == "voicemail"


def test_classifies_provider_failures() -> None:
    from voice_agent.call_lifecycle import lifecycle_snapshot

    snapshot = lifecycle_snapshot(provider_status="no-answer")

    assert snapshot.status == "failed"
    assert snapshot.outcome_classification == "failed"
    assert snapshot.failure_class == "no_answer"


def test_unknown_status_raises() -> None:
    from voice_agent.call_lifecycle import UnknownCallStatus, normalize_call_status

    with pytest.raises(UnknownCallStatus):
        normalize_call_status("provider-made-this-up")


def test_end_call_without_active_runtime_handle_does_not_report_success() -> None:
    from voice_agent.tools.crm_call_management import end_call

    result = end_call(reason="task_completed")

    assert result["success"] is False
    assert result["status"] == "no_active_call"


@pytest.mark.asyncio
async def test_end_call_tool_wrapper_stops_after_result_callback() -> None:
    from voice_agent.bot import _wrap_tool_handlers_for_call_termination
    from voice_agent.call_lifecycle import CallTerminationHandle
    from voice_agent.tools._execution import ToolExecutionSession, bind_handler_provenance
    from voice_agent.tools.crm_call_management import end_call
    from voice_agent.tools.policy import ToolRuntimeContext

    order: list[str] = []

    class FakeTask:
        async def stop_when_done(self) -> None:
            order.append("stop_when_done")

    class FakeParams:
        arguments = {}

        async def result_callback(self, result: dict[str, object]) -> None:
            order.append("result_callback")
            assert result["success"] is True
            assert result["status"] == "ending_call"

    async def handler(params: FakeParams) -> None:
        result = end_call(reason="task_completed")
        await params.result_callback(result)

    handle = CallTerminationHandle(call_sid="CA123")
    handle.attach_task(FakeTask())
    context = ToolRuntimeContext()
    execution_session = ToolExecutionSession.from_runtime_context(context, call_sid="CA123")
    bind_handler_provenance(handler, execution_session)
    wrapped_handlers = _wrap_tool_handlers_for_call_termination(
        {"end_call": handler},
        handle,
        execution_session,
    )

    await wrapped_handlers["end_call"](FakeParams())

    assert order == ["result_callback", "stop_when_done"]


@pytest.mark.asyncio
async def test_end_call_context_reaches_sync_tool_running_in_to_thread() -> None:
    import asyncio

    from voice_agent.bot import _wrap_tool_handlers_for_call_termination
    from voice_agent.call_lifecycle import CallTerminationHandle
    from voice_agent.tools._execution import ToolExecutionSession, bind_handler_provenance
    from voice_agent.tools.crm_call_management import end_call
    from voice_agent.tools.policy import ToolRuntimeContext

    stop_called = False

    class FakeTask:
        async def stop_when_done(self) -> None:
            nonlocal stop_called
            stop_called = True

    class FakeParams:
        arguments = {}

        async def result_callback(self, result: dict[str, object]) -> None:
            assert result["success"] is True

    async def handler(params: FakeParams) -> None:
        result = await asyncio.to_thread(end_call, "threaded_sync_tool")
        await params.result_callback(result)

    handle = CallTerminationHandle(call_sid="CA123", task=FakeTask())
    context = ToolRuntimeContext()
    execution_session = ToolExecutionSession.from_runtime_context(context, call_sid="CA123")
    bind_handler_provenance(handler, execution_session)
    wrapped_handlers = _wrap_tool_handlers_for_call_termination(
        {"end_call": handler},
        handle,
        execution_session,
    )

    await wrapped_handlers["end_call"](FakeParams())

    assert stop_called is True


@pytest.mark.asyncio
async def test_run_bot_saves_audio_captured_before_terminal_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.bot as bot_module
    import voice_agent.services.recording as recording_module

    saved_captures: list[recording_module.CapturedAudio | None] = []

    class FakeTask:
        async def queue_frames(self, frames: list[object]) -> None:
            return None

        async def cancel(self) -> None:
            return None

    class FakeContext:
        messages: list[dict[str, str]] = []

    class FakeBuffer:
        _recording = False
        stop_called = False

        async def stop_recording(self) -> None:
            self.stop_called = True

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        async def run(self, task: FakeTask) -> None:
            return None

    class FakeTransport:
        def event_handler(self, name: str):
            def decorate(handler):
                return handler

            return decorate

    class FakeRecordingService:
        async def save_captured_recording(
            self,
            captured: recording_module.CapturedAudio | None,
            call_sid: str,
            caller_phone: str = "",
        ) -> str | None:
            saved_captures.append(captured)
            return "/tmp/call.wav"

    captured_audio = recording_module.CapturedAudio(
        audio_data=b"\x01\x00" * 1600,
        sample_rate=16000,
        num_channels=1,
    )
    final_audio_capture = recording_module.FinalAudioCapture()
    final_audio_capture._captured = captured_audio
    fake_buffer = FakeBuffer()
    setattr(fake_buffer, bot_module.FINAL_AUDIO_CAPTURE_ATTR, final_audio_capture)

    async def fake_create_bot_pipeline(*args: object, **kwargs: object):
        return FakeTask(), fake_buffer, FakeContext()

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(recording_module, "get_recording_service", lambda: FakeRecordingService())
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", True)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)

    await bot_module.run_bot(
        FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA123",
        tools=[],
        tool_handlers={},
        skip_greeting=True,
    )

    assert saved_captures == [captured_audio]
    assert fake_buffer.stop_called is False


@pytest.mark.asyncio
async def test_amd_callback_returns_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    import voice_agent.app as app_module

    class RequestStub:
        headers: dict[str, str] = {}

        class Url:
            path = "/amd-callback"
            query = ""

            def __str__(self) -> str:
                return "http://test/amd-callback"

        url = Url()

        async def form(self) -> FormData:
            return FormData(
                {
                    "CallSid": "CA123",
                    "AnsweredBy": "machine_end_beep",
                    "MachineDetectionDuration": "1200",
                }
            )

    monkeypatch.setattr(app_module.SETTINGS, "app_env", "test")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", True)
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    app_module.AppState._instance = app_module.AppState()
    state = app_module.AppState.get()
    await state.add_session("CA123", "+15550001001", "trace-1")

    response = await app_module.amd_callback(RequestStub())
    payload = response.body.decode()

    assert response.status_code == 200
    assert '"outcome_classification":"voicemail"' in payload
    assert state.get_session("CA123").voicemail_classification == "voicemail"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_call_status_webhook_updates_session_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.app as app_module

    class RequestStub:
        headers: dict[str, str] = {}

        class Url:
            path = "/call-status"
            query = ""

            def __str__(self) -> str:
                return "http://test/call-status"

        url = Url()

        async def form(self) -> FormData:
            return FormData(
                {
                    "CallSid": "CA456",
                    "CallStatus": "completed",
                    "CallDuration": "31",
                }
            )

    monkeypatch.setattr(app_module.SETTINGS, "app_env", "test")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", True)
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    app_module.AppState._instance = app_module.AppState()
    state = app_module.AppState.get()
    await state.add_session("CA456", "+15550001001", "trace-2")

    response = await app_module.call_status_webhook(RequestStub())
    session = state.get_session("CA456")

    assert response.status_code == 200
    assert session is not None
    assert session.status == "completed"
    assert session.provider_status == "completed"
    assert session.outcome_classification == "answered"


@pytest.mark.asyncio
async def test_unknown_call_status_returns_bounded_classification_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import voice_agent.app as app_module

    class RequestStub:
        headers: dict[str, str] = {}

        class Url:
            path = "/call-status"
            query = ""

            def __str__(self) -> str:
                return "http://test/call-status"

        url = Url()

        async def form(self) -> FormData:
            return FormData(
                {
                    "CallSid": "CA789",
                    "CallStatus": "provider-made-this-up",
                    "CallDuration": "0",
                }
            )

    monkeypatch.setattr(app_module.SETTINGS, "app_env", "test")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_signature_bypass", True)
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    response = await app_module.call_status_webhook(RequestStub())
    payload = json.loads(response.body)

    assert response.status_code == 200
    assert payload["classification_error"] == "unknown_call_status"
    assert payload["classification"]["status"] is None
