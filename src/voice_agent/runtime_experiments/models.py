from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, ClassVar, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SafeName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
SENSITIVE = re.compile(r"(?i)(authorization|bearer\s|api[_-]?key|auth[_-]?token|access[_-]?token|password|secret|credential|https?://[^\s]*[?][^\s]*|(?<!\d)(?:\+?\d[\s().-]*){9,15}(?!\d))")


class RunPurpose(StrEnum):
    OFFLINE = "offline"
    ASSETS = "assets"
    TTS = "tts"
    BENCHMARK = "benchmark"
    TOOL_SMOKE = "tool-smoke"


class EvidenceOrigin(StrEnum):
    SYNTHETIC = "synthetic"
    RECORDED_PERMITTED = "recorded-permitted"
    COMPOSED_FAKE_BOUNDARIES = "composed-fake-boundaries"
    REAL_PROVIDER = "real-provider"


class RunStatus(StrEnum):
    NOT_RUN = "NOT_RUN"
    BLOCKED = "BLOCKED"
    INCONCLUSIVE = "INCONCLUSIVE"
    FAIL = "FAIL"
    PASS = "PASS"


class RunStage(StrEnum):
    IMPLEMENTATION = "implementation"
    REPLAY = "replay"
    PROVIDER_COMPARISON = "provider_comparison"
    TEN_PERCENT = "ten_percent_goal"


class InputDigest(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: SafeName
    sha256: Digest


class RunManifest(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol: Literal["voice-runtime-mvp/1"] = "voice-runtime-mvp/1"
    run_id: UUID
    purpose: RunPurpose
    reference_sha256: Digest
    source_sha256: Digest
    baseline_profile_sha256: Digest
    candidate_profile_sha256: Digest
    corpus_sha256: Digest
    seed: int = Field(ge=0)
    llm_model: str = Field(min_length=1, max_length=128)
    stt_model: str = Field(min_length=1, max_length=128)
    tts_model: str = Field(min_length=1, max_length=128)
    voice_sha256: Digest
    inputs: tuple[InputDigest, ...] = ()

    @field_validator("llm_model", "stt_model", "tts_model")
    @classmethod
    def safe_model_name(cls, value: str) -> str:
        if SENSITIVE.search(value) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*", value):
            raise ValueError("model name must be a non-sensitive identifier")
        return value

    @model_validator(mode="after")
    def unique_inputs(self) -> RunManifest:
        if len({entry.name for entry in self.inputs}) != len(self.inputs):
            raise ValueError("input names must be unique")
        return self


class ArtifactReceipt(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: UUID
    manifest_sha256: Digest
    sequence: int = Field(ge=1)
    previous_sha256: Digest
    path: str = Field(pattern=r"^artifacts/[0-9a-f]{32}\.bin$")
    sha256: Digest
    size: int = Field(gt=0)
    origin: EvidenceOrigin
    kind: SafeName


class PreparationReceipt(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: UUID
    manifest_sha256: Digest
    sequence: Literal[0] = 0
    previous_sha256: Digest = "0" * 64


class AssessmentReceipt(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: UUID
    manifest_sha256: Digest
    sequence: int = Field(ge=1)
    previous_sha256: Digest
    stage: RunStage
    status: RunStatus
    artifact_sequence: int = Field(ge=1)
    origin: EvidenceOrigin


class RunReport(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: UUID
    manifest_sha256: Digest
    implementation: RunStatus = RunStatus.NOT_RUN
    replay: RunStatus = RunStatus.NOT_RUN
    provider_comparison: RunStatus = RunStatus.NOT_RUN
    ten_percent_goal: RunStatus = RunStatus.NOT_RUN
    phone_qualification: RunStatus = RunStatus.NOT_RUN
    technical_accepted: Literal[False] = False
