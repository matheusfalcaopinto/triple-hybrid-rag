"""Regression coverage for bounded Cartesia connection and finalization handling."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import pytest
from pipecat.frames.frames import EndFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTService as UpstreamCartesia
from pipecat.services.stt_service import WebsocketSTTService
from websockets.exceptions import InvalidStatus
from websockets.protocol import State

from voice_agent.processors.runtime_frames import (
    AcousticCycleId,
    EdgeSequence,
    FinalizeSequence,
    FinalizeTicket,
    SampleIndex,
    SegmentSequence,
    SttConnectionId,
)
from voice_agent.services.cartesia_stt import (
    FINALIZE_CONTEXT_METADATA_KEY,
    CartesiaSTTService,
    FinalizeContext,
)


def service(**kwargs):
    return CartesiaSTTService(api_key="offline-only", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"connect_max_attempts": 0},
        {"connect_max_attempts": 4},
        {"connect_timeout_secs": 0},
        {"connect_timeout_secs": float("inf")},
        {"connect_retry_delay_secs": -1},
        {"close_ack_timeout_secs": float("nan")},
        {"connect_retry_delay_secs": float("nan")},
        {"close_ack_timeout_secs": 0},
    ],
)
def test_invalid_bounds_rejected(kwargs):
    with pytest.raises(ValueError):
        service(**kwargs)


@pytest.mark.asyncio
async def test_transient_connection_retries_are_bounded_and_preserve_headers(monkeypatch):
    socket = object()
    connect = AsyncMock(side_effect=[ConnectionResetError(), TimeoutError(), socket])
    monkeypatch.setattr(UpstreamCartesia, "_websocket_connect", connect)
    sut = service(connect_max_attempts=3, connect_retry_delay_secs=0)
    attempts = []

    @sut.event_handler("on_connection_attempt")
    async def record(_service, number):
        attempts.append(number)

    headers = {"X-API-Key": "offline-only"}
    uri = "wss://example.invalid?model=ink-whisper&language=pt&sample_rate=8000"
    actual = await sut._websocket_connect(uri, additional_headers=headers)
    assert actual is socket
    assert attempts == [1, 2, 3]
    assert connect.await_count == 3
    assert all(call.kwargs["additional_headers"] == headers for call in connect.await_args_list)
    assert all(call.args == (uri,) for call in connect.await_args_list)
    assert all(call.kwargs["open_timeout"] == 5 for call in connect.await_args_list)


@pytest.mark.asyncio
async def test_exhausted_connection_retries_propagate(monkeypatch):
    connect = AsyncMock(side_effect=ConnectionResetError("offline"))
    monkeypatch.setattr(UpstreamCartesia, "_websocket_connect", connect)
    with pytest.raises(ConnectionResetError):
        await service(connect_retry_delay_secs=0)._websocket_connect("wss://example.invalid")
    assert connect.await_count == 2


@pytest.mark.asyncio
async def test_auth_failure_and_cancellation_are_not_retried(monkeypatch):
    unauthorized = InvalidStatus(SimpleNamespace(status_code=401, reason_phrase="Unauthorized"))
    for error in [unauthorized, asyncio.CancelledError()]:
        connect = AsyncMock(side_effect=error)
        monkeypatch.setattr(UpstreamCartesia, "_websocket_connect", connect)
        with pytest.raises(type(error)):
            await service(connect_retry_delay_secs=0)._websocket_connect("wss://example.invalid")
        assert connect.await_count == 1


@pytest.mark.asyncio
async def test_flush_ack_is_fifo_and_timeout_does_not_cancel_late_ack(monkeypatch):
    monkeypatch.setattr(UpstreamCartesia, "process_frame", AsyncMock())
    sut = service()
    assert not await sut.wait_for_flush(timeout=0.01)
    await sut.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert not await sut.wait_for_flush(timeout=0.001)
    first = sut._last_flush
    await sut.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    second = sut._last_flush
    sut._receiving_connection_generation = sut._connection_generation
    await sut._process_response({"type": "flush_done"})
    assert first.result() is True
    assert not second.done()
    await sut._process_response({"type": "flush_done"})
    assert await sut.wait_for_flush(timeout=0.01)


@pytest.mark.asyncio
async def test_connected_vad_stop_records_finalize_and_flush_boundaries(monkeypatch):
    upstream = AsyncMock()
    monkeypatch.setattr(UpstreamCartesia, "process_frame", upstream)
    sut = service()
    sut._websocket = SimpleNamespace(state=State.OPEN)
    observed = []

    @sut.event_handler("on_finalize_submitted")
    async def on_finalize(_service):
        observed.append("finalize")

    @sut.event_handler("on_flush_done")
    async def on_flush(_service, _data):
        observed.append("flush_done")

    await sut.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    sut._receiving_connection_generation = sut._connection_generation
    await sut._process_response({"type": "flush_done"})

    upstream.assert_awaited_once()
    assert observed == ["finalize", "flush_done"]


@pytest.mark.asyncio
async def test_flush_overflow_never_attributes_old_ack_to_a_new_request(monkeypatch):
    monkeypatch.setattr(UpstreamCartesia, "process_frame", AsyncMock())
    sut = service()
    for _ in range(65):
        await sut.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert len(sut._pending_flushes) == 0
    sut._receiving_connection_generation = sut._connection_generation
    await sut._process_response({"type": "flush_done"})
    assert not await sut.wait_for_flush(timeout=0.01)


@pytest.mark.asyncio
async def test_new_connection_invalidates_pending_flush_and_resets_tracking(monkeypatch):
    monkeypatch.setattr(UpstreamCartesia, "process_frame", AsyncMock())
    monkeypatch.setattr(UpstreamCartesia, "_websocket_connect", AsyncMock(return_value=object()))
    sut = service()
    await sut.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    old = sut._last_flush
    await sut._websocket_connect("wss://example.invalid")
    assert old.result() is False
    assert not await sut.wait_for_flush(timeout=0.01)


@pytest.mark.asyncio
async def test_transcript_and_unknown_payloads_are_forwarded_unchanged(monkeypatch):
    original = AsyncMock()
    monkeypatch.setattr(UpstreamCartesia, "_process_response", original)
    sut = service()
    payload = {"type": "transcript", "text": " 1.234", "is_final": True}
    unknown = {"type": "unknown", "value": "unchanged"}
    await sut._process_response(payload)
    await sut._process_response(unknown)
    assert [item.args[0] for item in original.await_args_list] == [payload, unknown]


@pytest.mark.asyncio
async def test_late_old_segment_does_not_advance_reconnected_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    forwarded: list[dict[str, str | bool]] = []
    response_started = anyio.Event()
    release_response = anyio.Event()

    async def delay_response(
        _service: UpstreamCartesia,
        data: dict[str, str | bool],
    ) -> None:
        forwarded.append(data)
        response_started.set()
        await release_response.wait()

    monkeypatch.setattr(UpstreamCartesia, "_process_response", delay_response)
    sut = service()
    old_socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    sut._websocket = old_socket
    old_frame = VADUserStoppedSpeakingFrame()
    old_context = FinalizeContext(
        FinalizeTicket(SttConnectionId(1), AcousticCycleId(1), FinalizeSequence(1)),
        EdgeSequence(1),
        SampleIndex(160),
    )
    old_frame.metadata[FINALIZE_CONTEXT_METADATA_KEY] = old_context
    await sut.process_frame(old_frame, FrameDirection.DOWNSTREAM)
    sut._receiving_connection_generation = sut._connection_generation
    old_segment = {"type": "transcript", "text": "late", "is_final": True}
    next_socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    current_frame = VADUserStoppedSpeakingFrame()
    current_context = FinalizeContext(
        FinalizeTicket(SttConnectionId(2), AcousticCycleId(2), FinalizeSequence(2)),
        EdgeSequence(2),
        SampleIndex(320),
    )
    current_frame.metadata[FINALIZE_CONTEXT_METADATA_KEY] = current_context

    async with anyio.create_task_group() as task_group:
        _ = task_group.start_soon(sut._process_response, old_segment)
        await response_started.wait()

        monkeypatch.setattr(
            UpstreamCartesia,
            "_websocket_connect",
            AsyncMock(return_value=next_socket),
        )
        await sut._websocket_connect("wss://example.invalid")
        sut._websocket = next_socket
        await sut.process_frame(current_frame, FrameDirection.DOWNSTREAM)
        release_response.set()

    sut._receiving_connection_generation = sut._connection_generation
    await sut._process_response({"type": "flush_done"})
    receipt = await sut.wait_for_finalize_receipt(current_context.ticket, timeout=0.01)

    assert forwarded == [old_segment]
    assert receipt is not None
    assert receipt.ready
    assert receipt.covered_segment_sequence == SegmentSequence(0)


@pytest.mark.asyncio
async def test_stop_keeps_receiver_alive_for_tail_then_done(monkeypatch):
    sut = service()
    receiver = object()
    sut._receive_task = receiver
    received = []

    async def upstream_response(data):
        received.append(data["text"])

    monkeypatch.setattr(
        UpstreamCartesia, "_process_response", AsyncMock(side_effect=upstream_response)
    )

    async def send(command):
        assert command == "close"
        assert sut._receive_task is receiver
        await sut._process_response({"type": "transcript", "text": " último dado"})
        await sut._process_response({"type": "done"})

    sut._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock(side_effect=send))
    parent_stop = AsyncMock()
    monkeypatch.setattr(UpstreamCartesia, "stop", parent_stop)
    end = EndFrame()
    await sut.stop(end)
    assert received == [" último dado"]
    assert sut._close_ack.is_set()
    assert sut._disconnecting
    parent_stop.assert_awaited_once_with(end)


@pytest.mark.asyncio
async def test_missing_close_ack_has_bounded_wait_and_still_stops(monkeypatch):
    sut = service(close_ack_timeout_secs=0.001)
    sut._receive_task = object()
    sut._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    parent_stop = AsyncMock()
    monkeypatch.setattr(UpstreamCartesia, "stop", parent_stop)
    await asyncio.wait_for(sut.stop(EndFrame()), 0.2)
    parent_stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_disconnect_closes_without_legacy_done_command():
    sut = service()
    socket = SimpleNamespace(state=State.OPEN, send=AsyncMock(), close=AsyncMock())
    sut._websocket = socket
    await sut._disconnect_websocket()
    socket.send.assert_not_awaited()
    socket.close.assert_awaited_once()
    assert sut._websocket is None
