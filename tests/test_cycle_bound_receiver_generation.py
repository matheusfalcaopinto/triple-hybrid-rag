from __future__ import annotations

import json
from typing import final

import anyio
import pytest
from anyio import EndOfStream
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from pipecat.frames.frames import Frame, TranscriptionFrame, VADUserStartedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia.stt import CartesiaSTTSettings
from pipecat.services.stt_service import WebsocketSTTService
from websockets.protocol import State

from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.processors.runtime_frames import (
    SOURCE_CYCLE_METADATA_KEY,
    AcousticCycleSource,
    CallId,
    CallScope,
    RunId,
    StreamId,
    SttConnectionId,
)
from voice_agent.processors.source_cycle_owner import SourceCycleOwner
from voice_agent.services.cycle_bound_cartesia_stt import (
    CycleBoundCartesiaSTTConfig,
    CycleBoundCartesiaSTTService,
)


@final
class _ReceiverSocket:
    def __init__(self) -> None:
        self.state: State = State.OPEN
        self._incoming_send: MemoryObjectSendStream[str]
        self._incoming_receive: MemoryObjectReceiveStream[str]
        self._incoming_send, self._incoming_receive = anyio.create_memory_object_stream[str](4)
        self.started: anyio.Event = anyio.Event()

    def __aiter__(self) -> _ReceiverSocket:
        return self

    async def __anext__(self) -> str:
        self.started.set()
        try:
            return await self._incoming_receive.receive()
        except EndOfStream:
            raise StopAsyncIteration from None

    async def submit(self, message: dict[str, str | bool]) -> None:
        await self._incoming_send.send(json.dumps(message))

    async def close(self) -> None:
        await self._incoming_send.aclose()


@pytest.mark.asyncio
async def test_late_native_final_keeps_its_receive_generation_after_rebind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = CallScope(RunId("offline"), CallId("CA-RECEIVER"), StreamId("MZ-RECEIVER"))
    monkeypatch.setattr(FrameProcessor, "_check_started", lambda _processor, _frame: True)
    coordinator = CallContinuationCoordinator()
    coordinator.bind_call_scope(scope, SttConnectionId(1), connection_generation=0)
    owner = SourceCycleOwner(scope, coordinator)
    service = CycleBoundCartesiaSTTService(
        owner,
        CycleBoundCartesiaSTTConfig(
            api_key="offline-only",
            settings=CartesiaSTTSettings(model="ink-whisper", language="pt"),
            sample_rate=8000,
            ttfs_p99_latency=0.0,
        ),
    )
    first_socket = _ReceiverSocket()
    service._receipts.connected()
    service._websocket = first_socket
    first_edge = await coordinator.stamp_vad_edge(
        started=True,
        connection=SttConnectionId(1),
    )
    assert first_edge.cycle is not None
    first_source = AcousticCycleSource(scope, SttConnectionId(1), first_edge.cycle)
    assert owner.activate_source(first_source)
    first_start = VADUserStartedSpeakingFrame()
    first_start.metadata[SOURCE_CYCLE_METADATA_KEY] = first_source
    await service.process_frame(first_start, FrameDirection.DOWNSTREAM)
    first_binding = service.receiver_binding
    assert first_binding is not None

    native_transcript = service._on_transcript
    response_waiting = anyio.Event()
    release_response = anyio.Event()
    response_finished = anyio.Event()
    forwarded: list[Frame] = []

    async def delay_native_final(data: dict[str, str | bool]) -> None:
        response_waiting.set()
        await release_response.wait()
        await native_transcript(data)
        response_finished.set()

    async def capture_push(
        processor: FrameProcessor,
        frame: Frame,
        _direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        if processor is service:
            forwarded.append(frame)

    async def ignore_service_frame(
        _service: WebsocketSTTService,
        _frame: Frame,
        _direction: FrameDirection,
    ) -> None:
        return None

    monkeypatch.setattr(service, "_on_transcript", delay_native_final)
    monkeypatch.setattr(FrameProcessor, "push_frame", capture_push)
    monkeypatch.setattr(WebsocketSTTService, "process_frame", ignore_service_frame)

    async def receive_old_connection() -> None:
        await service._receive_messages()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(receive_old_connection)
        await first_socket.started.wait()
        await first_socket.submit({"type": "transcript", "text": "old result", "is_final": True})
        await response_waiting.wait()

        assert owner.retire_receiver(first_binding)
        _ = await coordinator.stamp_vad_edge(started=False)
        next_edge = await coordinator.stamp_vad_edge(
            started=True,
            connection=SttConnectionId(2),
        )
        assert next_edge.cycle is not None
        next_source = AcousticCycleSource(scope, SttConnectionId(2), next_edge.cycle)
        assert owner.activate_source(next_source)
        next_socket = _ReceiverSocket()
        service._receipts.connected()
        service._websocket = next_socket
        next_start = VADUserStartedSpeakingFrame()
        next_start.metadata[SOURCE_CYCLE_METADATA_KEY] = next_source
        await service.process_frame(next_start, FrameDirection.DOWNSTREAM)
        next_binding = service.receiver_binding
        assert next_binding is not None
        assert next_binding != first_binding

        release_response.set()
        await response_finished.wait()
        assert not any(isinstance(frame, TranscriptionFrame) for frame in forwarded)
        assert first_binding.connection_generation in service._receiver_bindings

        await first_socket.close()
        task_group.cancel_scope.cancel()

    assert first_binding.connection_generation not in service._receiver_bindings
