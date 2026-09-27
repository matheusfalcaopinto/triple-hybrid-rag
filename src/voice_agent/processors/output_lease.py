from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import NewType

from voice_agent.call_lifecycle import IdleOutputId

from .runtime_frames import AcousticCycleId, ContextRevision, LogicalTurnId, OutputEpoch

IdleEpisodeId = NewType("IdleEpisodeId", str)
IDLE_OUTPUT_ID_METADATA_KEY = "voice_runtime_idle_output_id"


class IdleOutputKind(StrEnum):
    WARNING = "warning"
    GOODBYE = "goodbye"
    EMPTY_RESPONSE = "empty_response"
    CLARIFICATION = "clarification"


@dataclass(frozen=True, slots=True)
class OutputLease:
    generation: int
    context_revision: int
    output_epoch: OutputEpoch
    turn: LogicalTurnId | None
    cycle: AcousticCycleId | None
    revision: ContextRevision | None
    idle_output_id: IdleOutputId | None = None


@dataclass(frozen=True, slots=True)
class IdleOutputAdmission:
    episode_id: IdleEpisodeId
    output_id: IdleOutputId
    kind: IdleOutputKind
    text: str
    lease: OutputLease
