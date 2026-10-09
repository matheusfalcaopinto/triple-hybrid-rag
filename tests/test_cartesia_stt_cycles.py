from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTService as UpstreamCartesia
from pipecat.services.stt_service import WebsocketSTTService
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
    AudioSendFailure,
    CartesiaSTTService,
    FinalizeContext,
    FinalizeFailure,
    FinalizeReceipt,
)


def _service() -> CartesiaSTTService:
    return CartesiaSTTService(api_key="offline-only")


def _stop_frame(
    *,
    edge: int,
    connection: int = 1,
    cycle: int,
    sequence: int,
    sample: int,
) -> tuple[VADUserStoppedSpeakingFrame, FinalizeContext]:
    frame = VADUserStoppedSpeakingFrame()
    context = FinalizeContext(
        FinalizeTicket(
            SttConnectionId(connection),
            AcousticCycleId(cycle),
            FinalizeSequence(sequence),
        ),
        EdgeSequence(edge),
        SampleIndex(sample),
    )
    frame.metadata[FINALIZE_CONTEXT_METADATA_KEY] = context
    return frame, context


@pytest.mark.asyncio
async def test_upstream_finalize_receipt_follows_covered_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    response = AsyncMock()
    order: list[str] = []

    async def record_response(data: dict[str, str | bool]) -> None:
        text = data["text"]
        if isinstance(text, str):
            order.append(text)

    response.side_effect = record_response
    monkeypatch.setattr(UpstreamCartesia, "_process_response", response)
    sut = _service()
    socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    sut._websocket = socket
    frame, context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)
    ticket = context.ticket

    async def on_receipt(_service: CartesiaSTTService, receipt: FinalizeReceipt) -> None:
        order.append(f"receipt:{receipt.covered_segment_sequence}")

    sut.add_event_handler("on_finalize_receipt", on_receipt)

    await sut.process_frame(frame, FrameDirection.DOWNSTREAM)
    sut._receiving_connection_generation = sut._connection_generation
    await sut._process_response({"type": "transcript", "text": " Olá", "is_final": True})
    await sut._process_response({"type": "transcript", "text": " mundo", "is_final": False})
    await sut._process_response({"type": "transcript", "text": " Olá", "is_final": True})
    await sut._process_response({"type": "flush_done"})

    receipt = await sut.wait_for_finalize_receipt(ticket, timeout=0.01)

    socket.send.assert_awaited_once_with("finalize")
    assert response.await_args_list[0].args[0]["text"] == " Olá"
    assert response.await_args_list[1].args[0]["text"] == " mundo"
    assert response.await_args_list[2].args[0]["text"] == " Olá"
    assert order == [" Olá", " mundo", " Olá", "receipt:2"]
    assert receipt is not None
    assert receipt.ready
    assert receipt.ticket == ticket
    assert receipt.sample_watermark == SampleIndex(160)
    assert receipt.covered_segment_sequence == SegmentSequence(2)


@pytest.mark.asyncio
async def test_receipt_wait_timeout_preserves_late_fifo_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    sut = _service()
    sut._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    frame, context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)
    await sut.process_frame(frame, FrameDirection.DOWNSTREAM)
    sut._receiving_connection_generation = sut._connection_generation

    assert await sut.wait_for_finalize_receipt(context.ticket, timeout=0.001) is None

    await sut._process_response({"type": "flush_done"})
    receipt = await sut.wait_for_finalize_receipt(context.ticket, timeout=0.01)

    assert receipt is not None
    assert receipt.ready
    assert receipt.ticket == context.ticket


@pytest.mark.asyncio
async def test_ack_without_receiver_generation_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    sut = _service()
    sut._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    frame, context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)
    await sut.process_frame(frame, FrameDirection.DOWNSTREAM)

    await sut._process_response({"type": "flush_done"})
    receipt = await sut.wait_for_finalize_receipt(context.ticket, timeout=0.01)

    assert receipt is not None
    assert not receipt.ready
    assert receipt.failure is FinalizeFailure.UNATTRIBUTABLE_ACK


@pytest.mark.asyncio
async def test_duplicate_edges_reconnect_late_ack_and_send_failure_are_fenced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    sut = _service()
    socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    sut._websocket = socket
    first, first_context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)
    first_ticket = first_context.ticket
    duplicate, duplicate_context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)

    await sut.process_frame(first, FrameDirection.DOWNSTREAM)
    assert duplicate_context == first_context
    await sut.process_frame(duplicate, FrameDirection.DOWNSTREAM)
    socket.send.assert_awaited_once_with("finalize")

    old_generation = sut._connection_generation
    next_socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    monkeypatch.setattr(UpstreamCartesia, "_websocket_connect", AsyncMock(return_value=next_socket))
    await sut._websocket_connect("wss://example.invalid")
    sut._websocket = next_socket
    old_receipt = await sut.wait_for_finalize_receipt(first_ticket, timeout=0.01)
    assert old_receipt is not None
    assert old_receipt.failure is FinalizeFailure.CONNECTION_CHANGED
    assert not old_receipt.ready

    current, current_context = _stop_frame(
        edge=2,
        connection=2,
        cycle=2,
        sequence=2,
        sample=320,
    )
    current_ticket = current_context.ticket
    await sut.process_frame(current, FrameDirection.DOWNSTREAM)

    sut._receiving_connection_generation = old_generation
    await sut._process_response({"type": "flush_done"})
    assert await sut.wait_for_finalize_receipt(current_ticket, timeout=0.001) is None
    sut._receiving_connection_generation = sut._connection_generation
    await sut._process_response({"type": "flush_done"})
    current_receipt = await sut.wait_for_finalize_receipt(current_ticket, timeout=0.01)
    assert current_receipt is not None
    assert current_receipt.ready
    assert current_receipt.ticket == current_ticket
    await sut._process_response({"type": "flush_done"})
    invalidated_receipt = await sut.wait_for_finalize_receipt(current_ticket, timeout=0.01)
    assert invalidated_receipt is not None
    assert invalidated_receipt.failure is FinalizeFailure.UNATTRIBUTABLE_ACK
    assert not invalidated_receipt.ready

    failing = _service()
    failing_socket = SimpleNamespace(
        state=State.OPEN,
        send=AsyncMock(side_effect=OSError("offline")),
    )
    failing._websocket = failing_socket
    failed_frame, failed_context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)
    failed_ticket = failed_context.ticket
    with pytest.raises(OSError):
        await failing.process_frame(failed_frame, FrameDirection.DOWNSTREAM)
    failed_receipt = await failing.wait_for_finalize_receipt(failed_ticket, timeout=0.01)
    assert failed_receipt is not None
    assert failed_receipt.failure is FinalizeFailure.SEND_FAILED
    assert not failed_receipt.ready
    assert not await failing.wait_for_flush(timeout=0.01)


@pytest.mark.asyncio
async def test_flush_overflow_disables_correlated_receipts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    sut = _service()
    sut._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())

    last_context: FinalizeContext | None = None
    for sequence in range(1, 66):
        frame, last_context = _stop_frame(
            edge=sequence,
            cycle=sequence,
            sequence=sequence,
            sample=sequence * 160,
        )
        await sut.process_frame(frame, FrameDirection.DOWNSTREAM)

    assert last_context is not None
    receipt = await sut.wait_for_finalize_receipt(last_context.ticket, timeout=0.01)
    assert receipt is not None
    assert receipt.failure is FinalizeFailure.OVERFLOW
    assert not receipt.ready
    assert len(sut._pending_flushes) == 0


@pytest.mark.asyncio
async def test_audio_send_failure_emits_explicit_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    sut = _service()
    socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    sut._websocket = socket
    frame, context = _stop_frame(edge=1, cycle=1, sequence=1, sample=160)
    await sut.process_frame(frame, FrameDirection.DOWNSTREAM)
    socket.send.side_effect = OSError("offline")
    failures: list[AudioSendFailure] = []

    async def on_audio_failure(
        _service: CartesiaSTTService,
        failure: AudioSendFailure,
    ) -> None:
        failures.append(failure)

    sut.add_event_handler("on_audio_send_failed", on_audio_failure)

    async for _ in sut.run_stt(b"audio"):
        pass

    assert failures == [
        AudioSendFailure(
            connection=SttConnectionId(1),
            sample_watermark=SampleIndex(160),
            connection_generation=sut._connection_generation,
            attempted_bytes=5,
        ),
    ]
    receipt = await sut.wait_for_finalize_receipt(context.ticket, timeout=0.01)
    assert receipt is not None
    assert receipt.failure is FinalizeFailure.AUDIO_SEND_FAILED
    assert not receipt.ready


@pytest.mark.asyncio
async def test_audio_bytes_are_forwarded_unchanged() -> None:
    sut = _service()
    socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    sut._websocket = socket
    audio = b"\x00\x01\xfe\xff"

    async for _frame in sut.run_stt(audio):
        pass

    socket.send.assert_awaited_once_with(audio)
