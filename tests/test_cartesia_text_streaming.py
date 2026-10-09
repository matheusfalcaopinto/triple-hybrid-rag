"""Exercise Cartesia's real Pipecat streaming path with an offline WebSocket."""

import asyncio
import base64
import json
import struct
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.transcriptions.language import Language
from pipecat.workers.runner import WorkerRunner
from websockets.protocol import State


class OfflineSocket:
    def __init__(self) -> None:
        self.state = State.OPEN
        self.sent: list[dict[str, Any]] = []
        self.responses: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def emit(self, context_id: str, kind: str, **fields: Any) -> None:
        await self.responses.put(json.dumps({"context_id": context_id, "type": kind, **fields}))

    async def audio(self, context_id: str, pcm: bytes) -> None:
        await self.emit(context_id, "chunk", data=base64.b64encode(pcm).decode())

    async def close(self) -> None:
        self.state = State.CLOSED
        await self.responses.put(None)

    def __aiter__(self) -> AsyncIterator[str]:
        return self

    async def __anext__(self) -> str:
        message = await self.responses.get()
        if message is None:
            raise StopAsyncIteration
        return message


class OfflineCartesia(CartesiaTTSService):
    def __init__(self, socket: OfflineSocket, **kwargs: Any) -> None:
        self.socket = socket
        self.processed: set[int] = set()
        self.changed = asyncio.Condition()
        super().__init__(
            api_key="offline-test-no-credentials",
            sample_rate=8000,
            settings=CartesiaTTSService.Settings(
                model="sonic-3", voice="offline-test-voice", language=Language.PT
            ),
            reconnect_on_error=False,
            **kwargs,
        )

    async def _websocket_connect(self, uri: str, **kwargs: Any) -> OfflineSocket:
        return self.socket

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        async with self.changed:
            self.processed.add(frame.id)
            self.changed.notify_all()

    async def wait_processed(self, frame: Frame) -> None:
        async with self.changed:
            await asyncio.wait_for(
                self.changed.wait_for(lambda: frame.id in self.processed), timeout=2
            )


class OutputRecorder(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.frames: list[Frame] = []
        self.changed = asyncio.Condition()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            async with self.changed:
                self.frames.append(frame)
                self.changed.notify_all()
        await self.push_frame(frame, direction)

    async def wait_for(self, predicate: Callable[[Frame], bool]) -> None:
        async with self.changed:
            await asyncio.wait_for(
                self.changed.wait_for(lambda: any(predicate(frame) for frame in self.frames)),
                timeout=2,
            )


@asynccontextmanager
async def running_tts(
    mode: TextAggregationMode, buffer_ms: int
) -> AsyncIterator[tuple[OfflineSocket, OutputRecorder, Callable[[Frame], Awaitable[None]]]]:
    socket = OfflineSocket()
    service = OfflineCartesia(socket, text_aggregation_mode=mode, max_buffer_delay_ms=buffer_ms)
    output = OutputRecorder()
    worker = PipelineWorker(
        Pipeline([service, output]),
        params=PipelineParams(audio_out_sample_rate=8000, send_initial_empty_metrics=False),
        enable_rtvi=False,
        enable_turn_tracking=False,
        idle_timeout_secs=None,
    )
    ready = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def started(*args: object) -> None:
        ready.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())

    async def send(frame: Frame) -> None:
        await worker.queue_frame(frame)
        await service.wait_processed(frame)

    try:
        await asyncio.wait_for(ready.wait(), timeout=2)
        yield socket, output, send
    finally:
        for context_id in {message["context_id"] for message in socket.sent}:
            await socket.emit(context_id, "done")
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(running, timeout=3)


@pytest.mark.parametrize(
    ("mode", "buffer_ms"),
    [(TextAggregationMode.SENTENCE, 0), (TextAggregationMode.TOKEN, 100)],
)
@pytest.mark.asyncio
async def test_fragmented_text_keeps_spacing_and_one_complete_context(
    mode: TextAggregationMode, buffer_ms: int
) -> None:
    fragments = ["Pos", "so", " ", "ajudar", " você", " a", " encon", "trar", "."]
    async with running_tts(mode, buffer_ms) as (socket, output, send):
        await send(LLMFullResponseStartFrame())
        for index, fragment in enumerate(fragments[:-1]):
            await send(LLMTextFrame(fragment))
            submitted = "".join(message.get("transcript", "") for message in socket.sent)
            if mode == TextAggregationMode.TOKEN:
                assert submitted == "".join(fragments[: index + 1])
            else:
                assert submitted == ""

        await send(LLMTextFrame(fragments[-1]))
        await send(LLMFullResponseEndFrame())
        assert "".join(message["transcript"] for message in socket.sent) == "".join(fragments)
        assert len({message["context_id"] for message in socket.sent}) == 1
        assert all(message["max_buffer_delay_ms"] == buffer_ms for message in socket.sent)
        assert all(message["continue"] for message in socket.sent[:-1])
        assert socket.sent[-1]["continue"] is False
        assert socket.sent[-1]["transcript"] == ""

        context_id = socket.sent[0]["context_id"]
        pcm = struct.pack("<h", 1000) * 160
        await socket.audio(context_id, pcm)
        await socket.emit(context_id, "done")
        await output.wait_for(lambda frame: isinstance(frame, TTSStoppedFrame))
        assert (
            b"".join(frame.audio for frame in output.frames if isinstance(frame, TTSAudioRawFrame))
            == pcm
        )


@pytest.mark.asyncio
async def test_token_interruption_cancels_old_context_and_drops_late_audio() -> None:
    async with running_tts(TextAggregationMode.TOKEN, 100) as (socket, output, send):
        await send(LLMFullResponseStartFrame())
        await send(LLMTextFrame("Uma resposta incompleta"))
        old_context = socket.sent[0]["context_id"]
        initial_audio = struct.pack("<h", 1000) * 160
        await socket.audio(old_context, initial_audio)
        await output.wait_for(lambda frame: isinstance(frame, TTSAudioRawFrame))

        interruption = InterruptionFrame()
        await send(interruption)
        await output.wait_for(lambda frame: frame is interruption)
        after_interruption = len(output.frames)
        assert [message for message in socket.sent if message.get("cancel")] == [
            {"context_id": old_context, "cancel": True}
        ]

        await send(LLMFullResponseStartFrame())
        for fragment in ["Corr", "igido", "."]:
            await send(LLMTextFrame(fragment))
        await send(LLMFullResponseEndFrame())
        new_context = socket.sent[-1]["context_id"]
        assert new_context != old_context
        assert (
            "".join(
                message.get("transcript", "")
                for message in socket.sent
                if message["context_id"] == new_context
            )
            == "Corrigido."
        )

        await socket.audio(old_context, struct.pack("<h", 2000) * 160)
        fresh_audio = struct.pack("<h", 3000) * 160
        await socket.audio(new_context, fresh_audio)
        await socket.emit(new_context, "done")
        await output.wait_for(
            lambda frame: isinstance(frame, TTSStoppedFrame) and frame.context_id == new_context
        )
        audio_after_interruption = [
            frame
            for frame in output.frames[after_interruption:]
            if isinstance(frame, TTSAudioRawFrame)
        ]
        assert b"".join(frame.audio for frame in audio_after_interruption) == fresh_audio
        assert {frame.context_id for frame in audio_after_interruption} == {new_context}
