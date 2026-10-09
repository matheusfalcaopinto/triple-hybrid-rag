"""Baseline ACK fences reuse the existing FIFO without inventing provider IDs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.cartesia.stt import CartesiaSTTService as UpstreamCartesia
from pipecat.services.stt_service import WebsocketSTTService
from websockets.protocol import State

from voice_agent.services.cartesia_stt import CartesiaSTTService
from voice_agent.services.cartesia_stt_receipts import LATENCY_SEGMENT_KEY


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(WebsocketSTTService, "process_frame", AsyncMock())
    monkeypatch.setattr(UpstreamCartesia, "_process_response", AsyncMock())
    service = CartesiaSTTService(api_key="offline-only")
    service._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    service._receiving_connection_generation = service._connection_generation
    service.enable_latency_correlation()
    return service


async def cycle(service):
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.UPSTREAM)
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.UPSTREAM)


@pytest.mark.asyncio
async def test_single_cycle_receipt_covers_every_final_segment(service):
    await cycle(service)
    original = {"type": "transcript", "text": "primeira parte", "is_final": True}
    await service._process_response(original)
    first = UpstreamCartesia._process_response.await_args.args[0]
    assert first[LATENCY_SEGMENT_KEY] == (0, 1, 1)
    assert LATENCY_SEGMENT_KEY not in original
    await service._process_response({"type": "transcript", "text": " e a última", "is_final": True})
    await service._process_response({"type": "flush_done"})
    snapshot = service.latency_snapshot()
    assert snapshot.reliable and snapshot.acknowledged and not snapshot.speaking
    assert snapshot.covered_segment_sequence == snapshot.segment_sequence == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["audio", "disconnect", "provider", "unknown_ack"])
async def test_failure_after_ack_invalidates_readiness(service, failure):
    await cycle(service)
    await service._process_response({"type": "flush_done"})
    assert service.latency_snapshot().reliable
    if failure == "audio":
        service._websocket.send.side_effect = OSError("offline send failure")
        assert [frame async for frame in service.run_stt(b"\0\0")] == [None]
    elif failure == "disconnect":
        service._receipts.disconnected()
    elif failure == "provider":
        await service._process_response({"type": "error", "message": "offline error"})
    else:
        await service._process_response({"type": "flush_done"})
    assert not service.latency_snapshot().reliable


@pytest.mark.asyncio
async def test_overlap_remains_conservative_until_reconnect(service):
    await cycle(service)
    await cycle(service)
    await service._process_response({"type": "flush_done"})
    assert not service.latency_snapshot().acknowledged
    await service._process_response({"type": "flush_done"})
    assert not service.latency_snapshot().reliable
    await cycle(service)
    assert not service.latency_snapshot().reliable
    service._receipts.connected()
    service._receiving_connection_generation = service._connection_generation
    await cycle(service)
    await service._process_response({"type": "flush_done"})
    assert service.latency_snapshot().reliable
    assert service.latency_snapshot().acknowledged


@pytest.mark.asyncio
async def test_old_receiver_never_tags_text_for_new_connection(service):
    await cycle(service)
    old_generation = service._receiving_connection_generation
    service._receipts.connected()
    await cycle(service)
    assert service._receiving_connection_generation == old_generation
    await service._process_response({"type": "transcript", "text": "velho", "is_final": True})
    data = UpstreamCartesia._process_response.await_args.args[0]
    assert LATENCY_SEGMENT_KEY not in data
    await service._process_response({"type": "flush_done"})
    assert not service.latency_snapshot().acknowledged
    assert service.latency_snapshot().segment_sequence == 0


@pytest.mark.asyncio
async def test_interim_after_ack_invalidates_existing_coverage(service):
    await cycle(service)
    await service._process_response({"type": "flush_done"})
    await service._process_response({"type": "transcript", "text": "correção", "is_final": False})
    assert not service.latency_snapshot().reliable
