from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, final

import anyio
import pytest
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    OutputAudioRawFrame,
    TextFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from runtime_mvp_lifecycle_support import (
    _TwilioEvent,
    acknowledge_twilio_mark,
    build_idle_pipeline,
    cleanup_idle_pipeline,
    idle_handler_for,
    receive_tts_request,
    receive_twilio_event,
)
from runtime_turn_pipeline_support import start_pipeline
from runtime_turn_pipeline_twilio import InertInputObservedOutputTransport

from voice_agent.call_lifecycle import CallTerminationHandle, IdleDrainStatus
from voice_agent.processors.call_continuation import (
    OUTPUT_LEASE_METADATA_KEY,
    CallContinuationCoordinator,
)
from voice_agent.processors.fixed_speech import (
    FIXED_UTTERANCE_ID_METADATA_KEY,
    FixedSpeechDispatcher,
    FixedSpeechOutcome,
    FixedSpeechReceipt,
)
from voice_agent.processors.fixed_speech_emitter import FixedSpeechEmitter, FixedSpeechPreparedFrame
from voice_agent.processors.output_lease import OutputLease
from voice_agent.processors.runtime_frames import CallScope, OutputEpoch, TurnState
from voice_agent.services.fixed_audio import (
    FixedAudioCache,
    FixedAudioEntry,
    FixedAudioManifest,
    FixedVoiceIdentity,
)
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES, FixedUtteranceId

SYNTHETIC_AUDIO = b"\x90" * 160 + b"\xff" * 3
VOICE = FixedVoiceIdentity("selected-voice", "selected-model", "a" * 64)


@final
class _FixedAudioFixture:
    def __init__(self, root: Path, audio: bytes = SYNTHETIC_AUDIO) -> None:
        self.root = root
        self.asset_dir = root / "audio_assets" / "runtime-mvp"
        self.audio = audio
        self.padding = 3

    def write(self) -> None:
        self.asset_dir.mkdir(parents=True, exist_ok=True)
        audio = self.audio
        content_samples = len(audio) - self.padding
        entries = tuple(
            FixedAudioEntry(
                id=item.id,
                text_sha256=sha256(item.text.encode("utf-8")).hexdigest(),
                locale="pt-BR",
                voice_id=VOICE.voice_id,
                model_id=VOICE.model_id,
                config_sha256=VOICE.config_sha256,
                codec="mulaw",
                sample_rate=8000,
                channels=1,
                samples=len(audio),
                content_samples=content_samples,
                padding_samples=self.padding,
                file=f"{item.id}.raw",
                sha256=sha256(audio).hexdigest(),
            )
            for item in FIXED_UTTERANCES
        )
        manifest = FixedAudioManifest.model_construct(schema_version=1, entries=entries)
        _ = (self.asset_dir / "manifest.json").write_text(
            manifest.model_dump_json(), encoding="utf-8"
        )
        for entry in entries:
            _ = (self.asset_dir / entry.file).write_bytes(audio)

    def cache(self) -> FixedAudioCache:
        return FixedAudioCache(self.root, "audio_assets/runtime-mvp/manifest.json")


def _patch_fixed_speech(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    audio: bytes = SYNTHETIC_AUDIO,
) -> _FixedAudioFixture:
    fixture = _FixedAudioFixture(tmp_path, audio)
    fixture.write()

    from voice_agent import runtime_mvp_pipeline

    monkeypatch.setattr(runtime_mvp_pipeline, "_build_fixed_audio_cache", fixture.cache)
    monkeypatch.setattr(runtime_mvp_pipeline, "_build_fixed_voice_identity", lambda: VOICE)
    return fixture


def _make_dispatcher(
    coordinator: CallContinuationCoordinator,
    cache: FixedAudioCache,
    identity: FixedVoiceIdentity,
    *,
    on_receipt: Callable[[FixedSpeechReceipt], None] | None = None,
) -> FixedSpeechDispatcher:
    emitter = FixedSpeechEmitter(coordinator)
    return FixedSpeechDispatcher(coordinator, emitter, cache, identity, on_receipt=on_receipt)


def _bind_coordinator_to_lease(
    coordinator: CallContinuationCoordinator,
    lease: OutputLease,
    *,
    kind: Any = None,
) -> None:
    """Put *coordinator* into a state where it owns *lease* without monkeypatching."""
    from voice_agent.processors.output_lease import IdleEpisodeId, IdleOutputAdmission

    coordinator._turn_state = TurnState(  # noqa: SLF001
        scope=CallScope(run="R", call="C", stream="S"),
        turn=lease.turn or 0,
        cycle=lease.cycle or 0,
        revision=lease.revision or 0,
    )
    coordinator._output_epoch = lease.output_epoch  # noqa: SLF001
    coordinator._context_revision = lease.context_revision  # noqa: SLF001
    coordinator._active_output_lease = lease  # noqa: SLF001
    coordinator._generation = lease.generation  # noqa: SLF001
    if lease.idle_output_id is not None:
        admission = IdleOutputAdmission(
            episode_id=IdleEpisodeId("episode-1"),
            output_id=lease.idle_output_id,
            kind=kind or "warning",
            text="",
            lease=lease,
        )
        coordinator._idle_output_admission = admission  # noqa: SLF001


def _revoke_lease_in_coordinator(
    coordinator: CallContinuationCoordinator,
    lease: OutputLease,
) -> None:
    """Advance *coordinator*'s output epoch so *lease* is no longer owned."""
    coordinator._output_epoch = OutputEpoch(int(lease.output_epoch) + 1)  # noqa: SLF001


def _find_fixed_speech(harness: Any) -> Any:
    for processor in harness.pipeline.processors:
        if getattr(processor, "name", None) == "fixed-speech-dispatcher":
            return processor
    raise AssertionError("fixed-speech-dispatcher not in pipeline")


@pytest.mark.asyncio
async def test_prepared_and_same_text_fallback_follow_normal_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-HAPPY")
    harness, tts = await build_idle_pipeline(
        monkeypatch,
        tmp_path,
        termination,
    )
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    idle = idle_handler_for(harness)

    fixed_speech = _find_fixed_speech(harness)
    receipts: list[FixedSpeechReceipt] = []
    fixed_speech._on_receipt = lambda receipt: receipts.append(receipt)

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 2
        idle._bot_has_spoken = True
        idle.notify_activity()

        event = await receive_twilio_event(peer, "media")
        assert event.media is not None
        assert len(event.media.payload) > 0

        assert len(receipts) == 1
        assert receipts[0].utterance_id == FixedUtteranceId.IDLE_WARNING
        assert receipts[0].text == idle._warning_message
        assert receipts[0].used_prepared is True

        fixed_speech._identity = FixedVoiceIdentity("other-voice", "other-model", "b" * 64)

        _warning_context, warning_text = await receive_tts_request(tts)
        assert warning_text == idle._goodbye_message

        assert len(receipts) == 2
        assert receipts[1].utterance_id == FixedUtteranceId.IDLE_GOODBYE
        assert receipts[1].text == idle._goodbye_message
        assert receipts[1].used_prepared is False

    await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
async def test_deactivated_dispatcher_abstains_with_denied_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_fixed_speech(monkeypatch, tmp_path)
    receipts: list[FixedSpeechReceipt] = []
    dispatcher = _make_dispatcher(
        CallContinuationCoordinator(call_id="CA-FIXED-NO-LEAK"),
        _FixedAudioFixture(tmp_path).cache(),
        VOICE,
        on_receipt=lambda receipt: receipts.append(receipt),
    )
    dispatcher.deactivate()

    lease = OutputLease(
        generation=0,
        context_revision=0,
        output_epoch=OutputEpoch(1),
        turn=None,
        cycle=None,
        revision=None,
        idle_output_id=None,
    )
    frame = TextFrame(text="warning")
    frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_WARNING
    frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease

    pushed: list[object] = []

    def _capture(_service: object, pushed_frame: object, _direction: object = None) -> None:
        pushed.append(pushed_frame)

    dispatcher.add_event_handler("on_after_push_frame", _capture)

    await dispatcher.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert pushed == []
    assert len(receipts) == 1
    assert receipts[0].utterance_id == FixedUtteranceId.IDLE_WARNING
    assert receipts[0].used_prepared is False
    assert receipts[0].source == "dispatcher_deactivated"


@pytest.mark.asyncio
async def test_prepared_goodbye_idle_mark_reaches_wire(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prepared goodbye must emit its idle mark on the wire (D1 regression)."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-PREPARED-DRAIN")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    session = harness.session
    assert session is not None
    idle = idle_handler_for(harness)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    async with anyio.create_task_group() as task_group:
        with anyio.fail_after(10):
            await start_pipeline(harness, task_group)
            idle._warning_seconds = 0
            idle._max_warnings = 2
            idle._bot_has_spoken = True
            idle.notify_activity()

            _warning_media = await receive_twilio_event(peer, "media")
            assert _warning_media.media is not None

            goodbye_media = await receive_twilio_event(peer, "media")
            assert goodbye_media.media is not None
            goodbye_mark = await receive_twilio_event(peer, "mark")
            assert goodbye_mark.mark is not None

            reference = session.observer.resolve_mark(goodbye_mark.mark.name)
            assert reference is not None

        await harness.task.queue_frames([EndFrame()])
        with anyio.fail_after(5):
            await finished.wait()

    await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
async def test_prepared_goodbye_acknowledged_drains_to_end_frame(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prepared goodbye must ACK its mark and drain the call to a natural EndFrame."""
    from tests._fixed_speech_g1 import run_prepared_goodbye_ack_test

    await run_prepared_goodbye_ack_test(monkeypatch, tmp_path)


@pytest.mark.asyncio
async def test_prepared_goodbye_acknowledged_with_periodic_marks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Long prepared goodbye must ACK its terminal mark despite generic periodic marks."""
    from tests._fixed_speech_g1 import run_prepared_goodbye_ack_test

    long_audio = b"\x90" * 6397 + b"\xff" * 3
    await run_prepared_goodbye_ack_test(monkeypatch, tmp_path, audio=long_audio)


@pytest.mark.asyncio
async def test_goodbye_admission_retained_until_ack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Goodbye admission remains active through BotStoppedSpeaking until the drain resolves."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-GOODBYE-RETAIN")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    session = harness.session
    assert session is not None
    idle = idle_handler_for(harness)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 1
        idle._bot_has_spoken = True
        idle.notify_activity()

        goodbye_mark = await receive_twilio_event(peer, "mark")
        assert goodbye_mark.mark is not None
        assert session.idle_output_drain.current_admission is not None
        await acknowledge_twilio_mark(session, goodbye_mark.mark.name)

        with anyio.fail_after(5):
            await finished.wait()

    assert termination.idle_drain_outcome is not None
    assert termination.idle_drain_outcome.status is IdleDrainStatus.ACKNOWLEDGED
    assert session.idle_output_drain.current_admission is None

    await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
async def test_send_failure_revokes_goodbye_admission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A socket-level media failure revokes the goodbye admission as SEND_FAILURE."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-GOODBYE-FAILURE")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    session = harness.session
    assert session is not None
    idle = idle_handler_for(harness)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    peer.fail_media = True

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 1
        idle._bot_has_spoken = True
        idle.notify_activity()

        with anyio.fail_after(5):
            await finished.wait()

    assert termination.idle_drain_outcome is not None
    assert termination.idle_drain_outcome.status is IdleDrainStatus.SEND_FAILURE
    assert session.idle_output_drain.current_admission is None

    await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
async def test_silent_pass_through_when_no_fixed_utterance_id(
    tmp_path: Path,
) -> None:
    """Frames without a fixed utterance id pass through untouched."""
    receipts: list[FixedSpeechReceipt] = []
    dispatcher = _make_dispatcher(
        CallContinuationCoordinator(call_id="CA-FIXED-PASS-THROUGH"),
        _FixedAudioFixture(tmp_path).cache(),
        VOICE,
        on_receipt=lambda receipt: receipts.append(receipt),
    )
    frame = TextFrame(text="plain text")
    dispatcher._FrameProcessor__started = True  # type: ignore[attr-defined]
    await dispatcher.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert len(receipts) == 0


@pytest.mark.asyncio
async def test_stale_lease_emits_revoked_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fixed utterance with an unowned lease is reported as revoked."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    coordinator = CallContinuationCoordinator(call_id="CA-FIXED-STALE")
    receipts: list[FixedSpeechReceipt] = []
    dispatcher = _make_dispatcher(
        coordinator,
        _FixedAudioFixture(tmp_path).cache(),
        VOICE,
        on_receipt=lambda receipt: receipts.append(receipt),
    )
    lease = OutputLease(
        generation=0,
        context_revision=0,
        output_epoch=OutputEpoch(1),
        turn=None,
        cycle=None,
        revision=None,
        idle_output_id=None,
    )
    _bind_coordinator_to_lease(coordinator, lease)
    _revoke_lease_in_coordinator(coordinator, lease)

    frame = TextFrame(text="warning")
    frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_WARNING
    frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease

    dispatcher._FrameProcessor__started = True  # type: ignore[attr-defined]
    await dispatcher.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert len(receipts) == 1
    assert receipts[0].outcome == FixedSpeechOutcome.REVOKED


async def _run_prepared_pipeline_test(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    utterance_id: FixedUtteranceId,
    text: str,
    source: str | None = None,
    kind: str | None = None,
) -> None:
    """Feed a fixed utterance through dispatcher -> emitter and collect outputs."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    coordinator = CallContinuationCoordinator(call_id=f"CA-FIXED-{utterance_id.value}")
    receipts: list[FixedSpeechReceipt] = []
    dispatcher = _make_dispatcher(
        coordinator,
        _FixedAudioFixture(tmp_path).cache(),
        VOICE,
        on_receipt=lambda receipt: receipts.append(receipt),
    )
    emitter = dispatcher._emitter
    assert isinstance(emitter, FixedSpeechEmitter)

    lease = OutputLease(
        generation=0,
        context_revision=0,
        output_epoch=OutputEpoch(1),
        turn=None,
        cycle=None,
        revision=None,
        idle_output_id=None,
    )
    _bind_coordinator_to_lease(coordinator, lease)

    frame = TextFrame(text=text)
    frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = utterance_id
    frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
    if source is not None:
        frame.metadata["source"] = source
    if kind is not None:
        frame.metadata["kind"] = kind

    pushed: list[Frame] = []
    emitter.add_event_handler("on_after_push_frame", lambda _p, f, _d=None: pushed.append(f))

    dispatcher._FrameProcessor__started = True  # type: ignore[attr-defined]
    emitter._FrameProcessor__started = True  # type: ignore[attr-defined]
    await dispatcher.process_frame(frame, FrameDirection.DOWNSTREAM)
    await emitter.process_frame(FixedSpeechPreparedFrame(lease), FrameDirection.DOWNSTREAM)

    assert any(isinstance(f, OutputAudioRawFrame) for f in pushed)
    assert any(isinstance(f, TTSStoppedFrame) for f in pushed)
    assert len(receipts) == 1
    assert receipts[0].utterance_id == utterance_id
    assert receipts[0].outcome == FixedSpeechOutcome.PREPARED


@pytest.mark.asyncio
async def test_empty_response_fixed_utterance_pipeline_emits_prepared_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """EMPTY_RESPONSE fixed utterance is played from cache through the emitter."""
    await _run_prepared_pipeline_test(
        monkeypatch,
        tmp_path,
        FixedUtteranceId.EMPTY_RESPONSE,
        "empty response",
        source="empty_response_recovery",
        kind="llm_empty_response",
    )


@pytest.mark.asyncio
async def test_clarification_fixed_utterance_pipeline_emits_prepared_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLARIFICATION fixed utterance is played from cache through the emitter."""
    await _run_prepared_pipeline_test(
        monkeypatch,
        tmp_path,
        FixedUtteranceId.CLARIFICATION,
        "clarification",
    )


@pytest.mark.asyncio
async def test_empty_end_silent_success_stale_queue_and_tts_failure_do_not_leak_speech(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Composed aggregation: silent tool, empty LLM response, fallback TTS failure,
    and stale leases do not leak speech."""
    from test_fixed_speech_composed import (
        run_empty_response_scenario,
        run_fallback_tts_failure_scenario,
        run_silent_tool_scenario,
        run_stale_queue_scenario,
    )

    await run_silent_tool_scenario(monkeypatch, tmp_path)
    await run_empty_response_scenario(monkeypatch, tmp_path)
    await run_fallback_tts_failure_scenario(monkeypatch, tmp_path)
    await run_stale_queue_scenario(monkeypatch, tmp_path)


@pytest.mark.asyncio
async def test_text_fallback_tts_error_emits_unavailable_and_cancels_idle_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When the TTS fallback fails, the idle output is cancelled as unavailable."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    receipts: list[FixedSpeechReceipt] = []
    coordinator = CallContinuationCoordinator(call_id="CA-FIXED-UNAVAILABLE")
    dispatcher = _make_dispatcher(
        coordinator,
        _FixedAudioFixture(tmp_path).cache(),
        FixedVoiceIdentity("other-voice", "other-model", "b" * 64),
        on_receipt=lambda receipt: receipts.append(receipt),
    )

    lease = OutputLease(
        generation=0,
        context_revision=0,
        output_epoch=OutputEpoch(1),
        turn=None,
        cycle=None,
        revision=None,
        idle_output_id="idle-goodbye",
    )
    _bind_coordinator_to_lease(coordinator, lease)

    frame = TextFrame(text="goodbye")
    frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_GOODBYE
    frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease

    dispatcher._FrameProcessor__started = True  # type: ignore[attr-defined]
    await dispatcher.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert len(receipts) == 1
    assert receipts[0].outcome == FixedSpeechOutcome.TEXT_FALLBACK

    dispatcher.on_tts_request(None, "ctx-1", frame.text)
    await dispatcher.on_tts_output(None, ErrorFrame("TTS unavailable"))

    assert len(receipts) == 2
    assert receipts[1].outcome == FixedSpeechOutcome.UNAVAILABLE


@pytest.mark.asyncio
async def test_fallback_tts_failure_in_pipeline_cancels_idle_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fallback TTS failure cancels the idle output and no audio leaks."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-FALLBACK-FAILURE")
    harness, tts = await build_idle_pipeline(
        monkeypatch,
        tmp_path,
        termination,
        hold_before_audio=True,
    )
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    idle = idle_handler_for(harness)

    fixed_speech = _find_fixed_speech(harness)
    fixed_speech._identity = FixedVoiceIdentity("other-voice", "other-model", "b" * 64)
    receipts: list[FixedSpeechReceipt] = []
    fixed_speech._on_receipt = lambda receipt: receipts.append(receipt)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 2
        idle._bot_has_spoken = True
        idle.notify_activity()

        _context_id, warning_text = await receive_tts_request(tts)
        assert "Você" in warning_text or "ajudar" in warning_text
        await fixed_speech.on_tts_output(None, ErrorFrame("TTS unavailable"))

        await harness.task.queue_frames([EndFrame()])
        with anyio.fail_after(5):
            await finished.wait()

    for raw in peer.messages:
        message = _TwilioEvent.model_validate_json(raw)
        assert message.event != "media"
        assert message.event != "mark"

    assert any(r.outcome == FixedSpeechOutcome.UNAVAILABLE for r in receipts)
    await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
async def test_deactivated_fixed_speech_denied_in_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Deactivating the dispatcher denies all fixed utterances in the real pipeline."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-DENIED-PIPE")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    idle = idle_handler_for(harness)
    fixed_speech = _find_fixed_speech(harness)
    fixed_speech.deactivate()
    receipts: list[FixedSpeechReceipt] = []
    fixed_speech._on_receipt = lambda receipt: receipts.append(receipt)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)
        idle._warning_seconds = 0
        idle._max_warnings = 1
        idle._bot_has_spoken = True
        idle.notify_activity()

        await anyio.sleep(0.3)
        await harness.task.queue_frames([EndFrame()])
        with anyio.fail_after(5):
            await finished.wait()

    for raw in peer.messages:
        message = _TwilioEvent.model_validate_json(raw)
        assert message.event != "media"
        assert message.event != "mark"

    assert any(r.outcome == FixedSpeechOutcome.DENIED for r in receipts)
    await cleanup_idle_pipeline(harness)


@pytest.mark.asyncio
async def test_revoked_fixed_speech_drops_speech_in_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fixed utterance whose lease was revoked is reported and does not emit audio."""
    _patch_fixed_speech(monkeypatch, tmp_path)
    termination = CallTerminationHandle(call_sid="CA-FIXED-REVOKED-PIPE")
    harness, _tts = await build_idle_pipeline(monkeypatch, tmp_path, termination)
    assert isinstance(harness.transport, InertInputObservedOutputTransport)
    peer = harness.twilio_peer
    assert peer is not None
    fixed_speech = _find_fixed_speech(harness)
    receipts: list[FixedSpeechReceipt] = []
    fixed_speech._on_receipt = lambda receipt: receipts.append(receipt)
    finished = anyio.Event()

    @harness.task.event_handler("on_pipeline_finished")
    async def _observe_finished(_task: object, _frame: Frame) -> None:
        finished.set()

    async with anyio.create_task_group() as task_group:
        await start_pipeline(harness, task_group)

        lease = OutputLease(
            generation=0,
            context_revision=0,
            output_epoch=OutputEpoch(1),
            turn=None,
            cycle=None,
            revision=None,
            idle_output_id="revoked",
        )
        _bind_coordinator_to_lease(harness.coordinator, lease)
        harness.coordinator._idle_output_admission = None  # noqa: SLF001

        frame = TextFrame(text="warning")
        frame.metadata[FIXED_UTTERANCE_ID_METADATA_KEY] = FixedUtteranceId.IDLE_WARNING
        frame.metadata[OUTPUT_LEASE_METADATA_KEY] = lease
        fixed_speech._FrameProcessor__started = True  # type: ignore[attr-defined]
        await fixed_speech.process_frame(frame, FrameDirection.DOWNSTREAM)

        await harness.task.queue_frames([EndFrame()])
        with anyio.fail_after(5):
            await finished.wait()

    assert any(r.outcome == FixedSpeechOutcome.REVOKED for r in receipts)

    for raw in peer.messages:
        message = _TwilioEvent.model_validate_json(raw)
        assert message.event != "media"
        assert message.event != "mark"

    await cleanup_idle_pipeline(harness)
