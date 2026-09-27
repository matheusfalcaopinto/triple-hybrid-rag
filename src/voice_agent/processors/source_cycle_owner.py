from __future__ import annotations

from dataclasses import dataclass, replace
from typing import final

import anyio
from anyio import Event

from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.processors.runtime_frames import (
    AcousticCycleSource,
    CallScope,
    FinalSegment,
    SegmentSequence,
    SttConnectionId,
    SttReceiverBinding,
)
from voice_agent.services.cartesia_stt_receipts import FinalizeReceipt


@dataclass(frozen=True, slots=True)
class _CycleFinals:
    local_count: int
    last_call_sequence: SegmentSequence


@final
class SourceCycleOwner:
    """Mutable per-call authority for one acoustic cycle per STT receiver."""

    def __init__(self, scope: CallScope, coordinator: CallContinuationCoordinator) -> None:
        self.scope: CallScope = scope
        self.coordinator: CallContinuationCoordinator = coordinator
        self._connection_sequence: SttConnectionId = SttConnectionId(0)
        self._segment_sequence: SegmentSequence = SegmentSequence(0)
        self._active_source: AcousticCycleSource | None = None
        self._active_binding: SttReceiverBinding | None = None
        self._cycle_finals: dict[SttConnectionId, _CycleFinals] = {}
        self._receiver_retired: Event = anyio.Event()
        self._receiver_retired.set()

    async def wait_for_receiver_retirement(self) -> None:
        await self._receiver_retired.wait()

    def next_connection(self) -> SttConnectionId:
        self._connection_sequence = SttConnectionId(self._connection_sequence + 1)
        return self._connection_sequence

    def activate_source(self, source: AcousticCycleSource) -> bool:
        if self._active_source is not None or source.scope != self.scope:
            return False
        self._active_source = source
        self._cycle_finals[source.connection] = _CycleFinals(0, self._segment_sequence)
        return True

    def bind_receiver(
        self,
        source: AcousticCycleSource,
        connection_generation: int,
    ) -> SttReceiverBinding | None:
        if (
            self._active_source != source
            or self._active_binding is not None
            or connection_generation < 1
        ):
            return None
        binding = SttReceiverBinding(source, connection_generation)
        self._active_binding = binding
        self._receiver_retired = anyio.Event()
        return binding

    def binding_for_source(self, source: AcousticCycleSource) -> SttReceiverBinding | None:
        binding = self._active_binding
        return binding if binding is not None and binding.source == source else None

    def record_final(self, binding: SttReceiverBinding, text: str) -> FinalSegment | None:
        if binding != self._active_binding:
            return None
        current = self._cycle_finals[binding.source.connection]
        self._segment_sequence = SegmentSequence(self._segment_sequence + 1)
        self._cycle_finals[binding.source.connection] = _CycleFinals(
            current.local_count + 1,
            self._segment_sequence,
        )
        return FinalSegment(
            binding.source.connection,
            binding.source.cycle,
            self._segment_sequence,
            text,
        )

    def normalize_receipt(
        self,
        receipt: FinalizeReceipt,
        binding: SttReceiverBinding,
    ) -> FinalizeReceipt | None:
        if (
            binding != self._active_binding
            or receipt.ticket.connection != binding.source.connection
            or receipt.ticket.cycle != binding.source.cycle
            or receipt.connection_generation != binding.connection_generation
        ):
            return None
        finals = self._cycle_finals[binding.source.connection]
        if receipt.covered_segment_sequence != SegmentSequence(finals.local_count):
            return replace(receipt, ready=False)
        return replace(receipt, covered_segment_sequence=finals.last_call_sequence)

    def retire_receiver(self, binding: SttReceiverBinding) -> bool:
        if binding != self._active_binding:
            return False
        del self._cycle_finals[binding.source.connection]
        self._active_source = None
        self._active_binding = None
        self._receiver_retired.set()
        return True
