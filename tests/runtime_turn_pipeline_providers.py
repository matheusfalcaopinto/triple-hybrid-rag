from __future__ import annotations

import base64
import json
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import ParamSpec, TypeVar, final

import anyio
from anyio import EndOfStream
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.frames.frames import Frame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.websocket_service import WebsocketService
from websockets.protocol import State

_EventParameters = ParamSpec("_EventParameters")
_EventResult = TypeVar("_EventResult")


@final
class OfflineCartesiaSocket:
    def __init__(
        self,
        mode: str,
        text: str,
        acknowledge: bool,
        tts_chunk_hook: Callable[[str, str, int], Awaitable[None]] | None = None,
        *,
        fail_tts: bool = False,
    ) -> None:
        self.mode: str = mode
        self.text: str = text
        self.acknowledge: bool = acknowledge
        self.fail_tts = fail_tts
        self.state: State = State.OPEN
        self.audio_bytes: int = 0
        self.transcript_count: int = 0
        self.tts_texts: list[str] = []
        self._tts_chunk_hook = tts_chunk_hook
        self._send_stream: MemoryObjectSendStream[str]
        self._receive_stream: MemoryObjectReceiveStream[str]
        self._send_stream, self._receive_stream = anyio.create_memory_object_stream[str](64)
        self.closed: anyio.Event = anyio.Event()

    def __aiter__(self) -> AsyncIterator[str]:
        return self

    async def __anext__(self) -> str:
        try:
            return await self._receive_stream.receive()
        except EndOfStream:
            raise StopAsyncIteration from None

    async def send(self, data: str | bytes) -> None:
        if isinstance(data, bytes):
            self.audio_bytes += len(data)
            return
        if self.mode == "tts" and self.fail_tts:
            raise ConnectionError("simulated TTS socket failure")
        if self.mode == "stt":
            if data == "finalize":
                self.transcript_count += 1
                await self._respond({
                    "type": "transcript",
                    "text": self.text,
                    "is_final": True,
                })
                if self.acknowledge:
                    await self._respond({"type": "flush_done"})
            elif data == "close":
                await self._respond({"type": "done"})
            return
        request = json.loads(data)
        if request.get("transcript"):
            self.tts_texts.append(request["transcript"])
            context_id = request["context_id"]
            for chunk_index in range(2 if self._tts_chunk_hook is not None else 1):
                if self._tts_chunk_hook is not None:
                    await self._tts_chunk_hook(context_id, request["transcript"], chunk_index)
                await self._respond({
                    "type": "chunk",
                    "context_id": context_id,
                    "data": base64.b64encode(pcm_chunk()).decode("ascii"),
                })
            await self._respond({"type": "done", "context_id": context_id})

    async def close(self) -> None:
        self.state = State.CLOSED
        await self._send_stream.aclose()
        self.closed.set()

    async def _respond(self, payload: dict[str, str | bool]) -> None:
        await self._send_stream.send(json.dumps(payload))


@final
class OfflineSocketFactory:
    def __init__(
        self,
        texts: tuple[str, ...],
        acknowledgements: tuple[bool, ...],
        *,
        tts_chunk_hook: Callable[[str, str, int], Awaitable[None]] | None = None,
        fail_tts: bool = False,
    ) -> None:
        self._texts = texts
        self._acknowledgements = acknowledgements
        self._tts_chunk_hook = tts_chunk_hook
        self._fail_tts = fail_tts
        self.stt_sockets: list[OfflineCartesiaSocket] = []
        self.tts_sockets: list[OfflineCartesiaSocket] = []
        self._stt_connected_send: MemoryObjectSendStream[int]
        self.stt_connected: MemoryObjectReceiveStream[int]
        self._stt_connected_send, self.stt_connected = anyio.create_memory_object_stream[int](16)

    async def connect(
        self,
        service: WebsocketService,
        uri: str,
        **kwargs: str | float | Mapping[str, str],
    ) -> OfflineCartesiaSocket:
        del service, kwargs
        if "/stt/" in uri:
            index = len(self.stt_sockets)
            socket = OfflineCartesiaSocket(
                "stt",
                self._texts[min(index, len(self._texts) - 1)],
                self._acknowledgements[min(index, len(self._acknowledgements) - 1)],
            )
            self.stt_sockets.append(socket)
            await self._stt_connected_send.send(index)
            return socket
        socket = OfflineCartesiaSocket(
            "tts", "", True, tts_chunk_hook=self._tts_chunk_hook, fail_tts=self._fail_tts,
        )
        self.tts_sockets.append(socket)
        return socket


class PassThrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@final
class AudioOutput(PassThrough):
    def __init__(self) -> None:
        super().__init__(name="inert-transport-output")
        self.audio_frames: list[TTSAudioRawFrame] = []
        self.audio_send: MemoryObjectSendStream[TTSAudioRawFrame]
        self.audio_receive: MemoryObjectReceiveStream[TTSAudioRawFrame]
        self.audio_send, self.audio_receive = anyio.create_memory_object_stream[
            TTSAudioRawFrame
        ](32)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            self.audio_frames.append(frame)
            await self.audio_send.send(frame)


@final
class InertTransport:
    def __init__(self) -> None:
        self._input = PassThrough(name="inert-transport-input")
        self._output = AudioOutput()

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> AudioOutput:
        return self._output

    def event_handler(
        self,
        _name: str,
    ) -> Callable[
        [Callable[_EventParameters, _EventResult]],
        Callable[_EventParameters, _EventResult],
    ]:
        def register(
            handler: Callable[_EventParameters, _EventResult],
        ) -> Callable[_EventParameters, _EventResult]:
            return handler

        return register


@final
class ChatStream:
    def __init__(self, content: str | Sequence[str]) -> None:
        contents = (content,) if isinstance(content, str) else tuple(content)
        self._chunks: deque[ChatCompletionChunk] = deque(
            content_chunk(text) for text in contents
        )

    def __aiter__(self) -> ChatStream:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.popleft()

    async def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


def content_chunk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="offline-task-16",
        choices=[Choice(delta=ChoiceDelta(content=content), finish_reason=None, index=0)],
        created=0,
        model="offline-task-16",
        object="chat.completion.chunk",
    )


def pcm_chunk() -> bytes:
    return b"\xe8\x03" * 256
