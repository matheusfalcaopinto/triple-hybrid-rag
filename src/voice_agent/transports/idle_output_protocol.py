from __future__ import annotations

from typing import Protocol

from voice_agent.call_lifecycle import IdleOutputId
from voice_agent.transports.playback_ledger import SampleRange
from voice_agent.transports.validated_twilio_serializer import PlaybackMarkReference


class IdleOutputDrainHandler(Protocol):
    def idle_mark_prepared(
        self,
        output_id: IdleOutputId,
        reference: PlaybackMarkReference,
    ) -> None: ...

    def idle_mark_written(
        self,
        output_id: IdleOutputId,
        reference: PlaybackMarkReference,
    ) -> None: ...

    def idle_mark_missing(self, output_id: IdleOutputId) -> None: ...

    def idle_media_write_finished(
        self,
        samples: tuple[SampleRange, ...],
        succeeded: bool | None,
    ) -> None: ...
