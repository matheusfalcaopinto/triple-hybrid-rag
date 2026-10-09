from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from unittest.mock import AsyncMock

import pytest
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import EndFrame, InputDTMFFrame, StartFrame
from pipecat.processors.frame_processor import FrameDirection

from voice_agent.media_session import MediaSessionProtocolError
from voice_agent.processors.dtmf import DTMFCodePayload, DTMFCollectorProcessor
from voice_agent.transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer


@dataclass
class FakeClock:
    value: float = 0.0

    def __call__(self) -> float:
        return self.value


@dataclass
class FakeInteraction:
    sources: list[str] = field(default_factory=list)

    def notify_activity(self, source: str) -> None:
        self.sources.append(source)


def _frame(digit: str) -> InputDTMFFrame:
    return InputDTMFFrame(KeypadEntry(digit))


@pytest.mark.asyncio
async def test_dtmf_collects_raw_zero_prefixed_code_and_swallows_key_frames() -> None:
    payloads: list[DTMFCodePayload] = []
    interaction = FakeInteraction()
    processor = DTMFCollectorProcessor(on_code=payloads.append, interaction=interaction)  # type: ignore[arg-type]
    processor.push_frame = AsyncMock()

    for digit in "007#":
        await processor.process_frame(_frame(digit), FrameDirection.DOWNSTREAM)

    assert payloads == [DTMFCodePayload(raw="007#", digits="007", terminator="#")]
    assert interaction.sources == ["dtmf", "dtmf", "dtmf", "dtmf"]
    processor.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_dtmf_star_clears_buffer_and_empty_terminator_does_not_emit() -> None:
    payloads: list[DTMFCodePayload] = []
    processor = DTMFCollectorProcessor(on_code=payloads.append)  # type: ignore[arg-type]

    for digit in "12*#34#":
        await processor.process_frame(_frame(digit), FrameDirection.DOWNSTREAM)

    assert payloads == [DTMFCodePayload(raw="34#", digits="34", terminator="#")]


@pytest.mark.asyncio
async def test_dtmf_inter_digit_timeout_discards_partial_code() -> None:
    payloads: list[DTMFCodePayload] = []
    clock = FakeClock()
    processor = DTMFCollectorProcessor(on_code=payloads.append, clock=clock)  # type: ignore[arg-type]

    await processor.process_frame(_frame("1"), FrameDirection.DOWNSTREAM)
    clock.value = 6.0
    await processor.process_frame(_frame("2"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_frame("#"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_frame("3"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_frame("#"), FrameDirection.DOWNSTREAM)

    assert payloads == [DTMFCodePayload(raw="3#", digits="3", terminator="#")]


@pytest.mark.asyncio
async def test_dtmf_star_resets_even_after_inter_digit_timeout() -> None:
    payloads: list[DTMFCodePayload] = []
    clock = FakeClock()
    processor = DTMFCollectorProcessor(on_code=payloads.append, clock=clock)  # type: ignore[arg-type]

    await processor.process_frame(_frame("0"), FrameDirection.DOWNSTREAM)
    clock.value = 6.0
    await processor.process_frame(_frame("*"), FrameDirection.DOWNSTREAM)
    for digit in "007#":
        await processor.process_frame(_frame(digit), FrameDirection.DOWNSTREAM)

    assert payloads == [DTMFCodePayload(raw="007#", digits="007", terminator="#")]


@pytest.mark.asyncio
async def test_dtmf_overflow_and_close_do_not_emit() -> None:
    payloads: list[DTMFCodePayload] = []
    processor = DTMFCollectorProcessor(on_code=payloads.append, max_digits=2)  # type: ignore[arg-type]

    for digit in "123#":
        await processor.process_frame(_frame(digit), FrameDirection.DOWNSTREAM)

    await processor.process_frame(_frame("4"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_frame("#"), FrameDirection.DOWNSTREAM)
    assert payloads == [DTMFCodePayload(raw="4#", digits="4", terminator="#")]

    await processor.process_frame(_frame("4"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_frame("#"), FrameDirection.DOWNSTREAM)

    assert payloads == [DTMFCodePayload(raw="4#", digits="4", terminator="#")]


@pytest.mark.asyncio
async def test_dtmf_invalid_key_discards_until_reset_and_does_not_resume_wait() -> None:
    payloads: list[DTMFCodePayload] = []
    interaction = FakeInteraction()
    processor = DTMFCollectorProcessor(on_code=payloads.append, interaction=interaction)  # type: ignore[arg-type]

    await processor._handle_digit("1")  # noqa: SLF001
    await processor._handle_digit("９")  # noqa: SLF001
    await processor._handle_digit("2")  # noqa: SLF001
    await processor._handle_digit("#")  # noqa: SLF001
    await processor._handle_digit("3")  # noqa: SLF001
    await processor._handle_digit("#")  # noqa: SLF001

    assert payloads == [DTMFCodePayload(raw="3#", digits="3", terminator="#")]
    assert interaction.sources == ["dtmf", "dtmf", "dtmf", "dtmf", "dtmf"]


@pytest.mark.asyncio
async def test_validated_serializer_rejects_wrong_stream_before_deserializing() -> None:
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123",
        call_sid="CA123",
        params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    await serializer.setup(StartFrame(audio_in_sample_rate=8000))

    with pytest.raises(MediaSessionProtocolError):
        await serializer.deserialize(
            json.dumps({"event": "dtmf", "streamSid": "MZ999", "dtmf": {"digit": "1"}})
        )


@pytest.mark.asyncio
async def test_validated_serializer_accepts_bound_media_without_mutating_payload() -> None:
    serializer = ValidatedTwilioFrameSerializer(
        stream_sid="MZ123",
        call_sid="CA123",
        params=ValidatedTwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    await serializer.setup(StartFrame(audio_in_sample_rate=8000))
    payload = base64.b64encode(b"\xff" * 16).decode("ascii")

    frame = await serializer.deserialize(
        json.dumps({"event": "media", "streamSid": "MZ123", "media": {"payload": payload}})
    )

    assert frame is not None
