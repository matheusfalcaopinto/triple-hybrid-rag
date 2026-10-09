from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import SENSITIVE
from .schedule import ReplayError

PRIMARY_IDS: Final = frozenset({"P01", "P02", "P03", "P04"})


class CadenceEvent(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["vad_stop", "complete", "final_text", "stt_ack"]
    at_ms: int = Field(ge=0)


class LatencyCase(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: Literal["P01", "P02", "P03", "P04"]
    stimulus: str = Field(min_length=1)
    content_criterion: str = Field(min_length=1)
    input_end_ms: Literal[1000]
    anchor_origin: Literal["fixture"]
    schedule: tuple[CadenceEvent, ...]


class LatencyCorpus(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol: Literal["voice-runtime-mvp/1"]
    seed: Literal[20260923]
    cases: tuple[LatencyCase, ...]


def load_latency_corpus(path: Path) -> LatencyCorpus:
    try:
        corpus = LatencyCorpus.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ReplayError("missing or invalid latency corpus") from exc
    if tuple(case.id for case in corpus.cases) != tuple(sorted(PRIMARY_IDS)):
        raise ReplayError("missing, repeated or reordered primary case")
    if len({case.stimulus for case in corpus.cases}) != len(corpus.cases):
        raise ReplayError("overlapping primary stimuli")
    for case in corpus.cases:
        if SENSITIVE.search(case.stimulus) or SENSITIVE.search(case.content_criterion):
            raise ReplayError("personal or sensitive primary input")
        if tuple((event.kind, event.at_ms) for event in case.schedule) != (
            ("vad_stop", 1300), ("complete", 1360),
            ("final_text", 1500), ("stt_ack", 1550),
        ):
            raise ReplayError("primary cadence changed")
    return corpus
