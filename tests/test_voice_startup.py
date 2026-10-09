"""Offline lifecycle tests for overlapping Cartesia startup handshakes."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.websocket_service import WebsocketService
from pipecat.utils.asyncio.task_manager import TaskManager
from websockets.protocol import State

from voice_agent.services.voice_startup import StartupCartesiaTTSService, VoiceStartupOverlap


class Socket:
    def __init__(self):
        self.state = State.OPEN
        self.closed = asyncio.Event()
        self.close_count = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.closed.wait()
        raise StopAsyncIteration

    async def send(self, _message):
        pass

    async def close(self):
        self.close_count += 1
        self.state = State.CLOSED
        self.closed.set()


def service(**kwargs):
    return StartupCartesiaTTSService(
        api_key="offline-only", settings=StartupCartesiaTTSService.Settings(voice="offline"),
        **kwargs,
    )


@asynccontextmanager
async def prepared_service(**kwargs):
    sut = service(**kwargs)
    manager = TaskManager()
    clock = SystemClock()
    worker = PipelineTask(Pipeline([]), task_manager=manager, enable_rtvi=False)
    await sut.setup(FrameProcessorSetup(clock=clock, task_manager=manager, pipeline_worker=worker))
    try:
        yield sut
    finally:
        await sut.cleanup()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_rejects_unbounded_or_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        service(startup_connect_timeout_secs=timeout)


def test_preparation_requires_pipecat_setup():
    with pytest.raises(Exception, match="TaskManager is not initialized"):
        service().prepare_connection()


@pytest.mark.asyncio
async def test_preparation_has_no_receiver_frames_or_events_and_reuses_one_socket(monkeypatch):
    socket = Socket()
    connect = AsyncMock(return_value=socket)
    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as sut:
        connected = AsyncMock()
        sut.add_event_handler("on_connected", connected)
        sut.prepare_connection()
        sut.prepare_connection()
        await sut._prepared_connection
        assert sut._websocket is None
        assert sut._receive_task is None
        connected.assert_not_awaited()
        adopted = await sut._websocket_connect(sut._startup_uri)
        assert adopted is socket
        connect.assert_awaited_once_with(sut._startup_uri, open_timeout=5.0)
        await sut.discard_prepared_connection()
        assert socket.close_count == 0  # TTS now owns the socket.
        await socket.close()


@pytest.mark.asyncio
async def test_unadopted_socket_is_closed_exactly_once(monkeypatch):
    socket = Socket()
    monkeypatch.setattr(WebsocketService, "_websocket_connect", AsyncMock(return_value=socket))
    async with prepared_service() as sut:
        sut.prepare_connection()
        await sut._prepared_connection
        await sut.discard_prepared_connection()
        await sut.discard_prepared_connection()
    assert socket.close_count == 1


@pytest.mark.asyncio
async def test_failure_is_preserved_for_normal_adapter_error_reporting(monkeypatch):
    error = ConnectionRefusedError("offline failure")
    connect = AsyncMock(side_effect=error)
    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as sut:
        sut.prepare_connection()
        await sut._prepared_connection
        with pytest.raises(ConnectionRefusedError) as raised:
            await sut._websocket_connect(sut._startup_uri)
        assert raised.value is error
        assert connect.await_count == 1


@pytest.mark.asyncio
async def test_normal_adapter_emits_prepared_failure_only_when_it_connects(monkeypatch):
    error = ConnectionRefusedError("offline failure")
    monkeypatch.setattr(WebsocketService, "_websocket_connect", AsyncMock(side_effect=error))
    async with prepared_service() as sut:
        reported = AsyncMock()
        monkeypatch.setattr(sut, "push_error", reported)
        sut.prepare_connection()
        await sut._prepared_connection
        reported.assert_not_awaited()
        await sut._connect_websocket()
        reported.assert_awaited_once()
        assert reported.await_args.kwargs["exception"] is error
        assert sut._websocket is None


@pytest.mark.asyncio
async def test_cancel_pending_handshake_and_no_retry_after_discard(monkeypatch):
    entered = asyncio.Event()
    exited = asyncio.Event()

    async def connect(*_args, **_kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            exited.set()

    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as sut:
        sut.prepare_connection()
        pending = sut._prepared_connection
        await entered.wait()
        await sut.discard_prepared_connection()
        sut.prepare_connection()
        assert pending.cancelled()
        assert exited.is_set()
        assert sut._prepared_connection is None


@pytest.mark.asyncio
async def test_cleanup_cancels_handshake_before_it_can_start(monkeypatch):
    connect = AsyncMock(return_value=Socket())
    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as sut:
        sut.prepare_connection()
        pending = sut._prepared_connection
        await sut.discard_prepared_connection()
        assert pending.cancelled()
        connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_prepared_connections_are_isolated_between_calls(monkeypatch):
    first_socket, second_socket = Socket(), Socket()
    connect = AsyncMock(side_effect=[first_socket, second_socket])
    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as first, prepared_service() as second:
        first.prepare_connection()
        second.prepare_connection()
        await asyncio.gather(first._prepared_connection, second._prepared_connection)
        await first.discard_prepared_connection()
        assert first_socket.state is State.CLOSED
        assert second_socket.state is State.OPEN
        assert await second._websocket_connect(second._startup_uri) is second_socket
        await second_socket.close()


@pytest.mark.asyncio
async def test_cancel_adoption_also_cancels_its_handshake(monkeypatch):
    entered = asyncio.Event()

    async def connect(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as sut:
        sut.prepare_connection()
        pending = sut._prepared_connection
        adoption = asyncio.create_task(sut._websocket_connect(sut._startup_uri))
        await entered.wait()
        adoption.cancel()
        with pytest.raises(asyncio.CancelledError):
            await adoption
        assert pending.cancelled()
        assert sut._prepared_connection is None


@pytest.mark.asyncio
async def test_reconnect_uses_a_new_socket_instead_of_reusing_prepared_connection(monkeypatch):
    first, second = Socket(), Socket()
    connect = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    async with prepared_service() as sut:
        sut.prepare_connection()
        assert await sut._websocket_connect(sut._startup_uri) is first
        assert await sut._websocket_connect(sut._startup_uri) is second
        assert connect.await_count == 2
        await first.close()
        await second.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [True, False])
async def test_real_pipeline_preserves_start_order_and_overlaps_only_when_enabled(
    monkeypatch, parallel,
):
    entered = {"stt": asyncio.Event(), "tts": asyncio.Event()}
    sockets = {"stt": Socket(), "tts": Socket()}
    counts = {"stt": 0, "tts": 0}
    order = []
    stt = CartesiaSTTService(api_key="offline-only")
    tts = service()

    async def connect(_service, uri, **_kwargs):
        name = "stt" if "/stt/" in uri else "tts"
        counts[name] += 1
        order.append(f"{name}:begin")
        entered[name].set()
        # Both connections have to be in flight for either to finish. This
        # proves concurrency without a flaky wall-clock speed assertion.
        if parallel:
            await asyncio.wait_for(entered["tts" if name == "stt" else "stt"].wait(), 2)
        assert tts._receive_task is None
        order.append(f"{name}:ready")
        return sockets[name]

    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    processors = [VoiceStartupOverlap(tts), stt, tts] if parallel else [stt, tts]
    task = PipelineTask(
        Pipeline(processors), enable_rtvi=False, idle_timeout_secs=None,
        params=PipelineParams(audio_in_sample_rate=8000, audio_out_sample_rate=8000),
    )
    started = asyncio.Event()

    @task.event_handler("on_pipeline_started")
    async def on_started(_task, _frame):
        started.set()

    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert counts == {"stt": 1, "tts": 1}
        assert stt.sample_rate == tts.sample_rate == 8000
        assert stt._receive_task is not None
        assert tts._receive_task is not None
        if parallel:
            assert max(order.index("stt:begin"), order.index("tts:begin")) < min(
                order.index("stt:ready"), order.index("tts:ready"),
            )
        else:
            assert order == ["stt:begin", "stt:ready", "tts:begin", "tts:ready"]
    finally:
        await task.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 3)
    assert all(socket.close_count == 1 for socket in sockets.values())


@pytest.mark.asyncio
async def test_pipeline_cancel_during_stt_start_closes_unadopted_tts(monkeypatch):
    socket = Socket()
    stt_entered = asyncio.Event()
    stt_exited = asyncio.Event()
    tts_prepared = asyncio.Event()

    async def connect(_service, uri, **_kwargs):
        if "/tts/" in uri:
            tts_prepared.set()
            return socket
        stt_entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stt_exited.set()

    monkeypatch.setattr(WebsocketService, "_websocket_connect", connect)
    stt = CartesiaSTTService(api_key="offline-only")
    tts = service()
    task = PipelineTask(
        Pipeline([VoiceStartupOverlap(tts), stt, tts]),
        enable_rtvi=False, idle_timeout_secs=None, cancel_timeout_secs=0.1,
    )
    runner = asyncio.create_task(PipelineRunner(handle_sigint=False).run(task))
    try:
        await asyncio.wait_for(stt_entered.wait(), 2)
        await asyncio.wait_for(tts_prepared.wait(), 2)
        assert tts._receive_task is None
        await task.cancel()
        await asyncio.wait_for(runner, 3)
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
    assert stt_exited.is_set()
    assert socket.close_count == 1
