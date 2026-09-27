from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from voice_agent.services.fixed_utterances import FIXED_UTTERANCES, FixedUtteranceId


class FixedAudioMissReason(StrEnum):
    MANIFEST = "manifest"
    IDENTITY = "identity"
    PATH = "path"
    UNAVAILABLE = "unavailable"
    EMPTY = "empty"
    CORRUPT = "corrupt"


@dataclass(frozen=True, slots=True)
class FixedAudioMiss:
    reason: FixedAudioMissReason


@dataclass(frozen=True, slots=True)
class FixedAudioHit:
    id: FixedUtteranceId
    text: str
    audio: bytes
    sample_rate: Literal[8000]
    channels: Literal[1]
    content_samples: int
    padding_samples: int


@dataclass(frozen=True, slots=True)
class FixedVoiceIdentity:
    voice_id: str
    model_id: str
    config_sha256: str


class FixedAudioEntry(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: FixedUtteranceId
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    locale: Literal["pt-BR"]
    voice_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    codec: Literal["mulaw"]
    sample_rate: Literal[8000]
    channels: Literal[1]
    samples: int = Field(gt=0)
    content_samples: int = Field(gt=0)
    padding_samples: int = Field(ge=0)
    file: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_length(self) -> FixedAudioEntry:
        if self.content_samples + self.padding_samples != self.samples:
            raise PydanticCustomError("sample_count_mismatch", "sample counts differ")
        return self


class FixedAudioManifest(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1]
    entries: tuple[FixedAudioEntry, FixedAudioEntry, FixedAudioEntry, FixedAudioEntry]

    @model_validator(mode="after")
    def validate_catalog(self) -> FixedAudioManifest:
        if tuple(entry.id for entry in self.entries) != tuple(item.id for item in FIXED_UTTERANCES):
            raise PydanticCustomError(
                "catalog_mismatch", "manifest IDs differ from approved catalog"
            )
        return self


def _confined_path(root: Path, relative: str) -> Path | None:
    path = Path(relative)
    if path.is_absolute() or not path.parts or any(part in ("..", "") for part in path.parts):
        return None
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            return None
    return current


class FixedAudioCache:
    """Cache verified immutable bytes; misses never authorize prepared speech."""

    def __init__(
        self,
        root: Path,
        manifest_file: str,
        *,
        read_asset: Callable[[Path], bytes] = Path.read_bytes,
    ) -> None:
        self._root: Path = root.resolve()
        self._read_asset: Callable[[Path], bytes] = read_asset
        self._manifest_file: str = manifest_file
        self._hits: dict[tuple[FixedAudioEntry, FixedVoiceIdentity], FixedAudioHit] = {}
        manifest_path = _confined_path(self._root, manifest_file)
        self._manifest: FixedAudioManifest | FixedAudioMiss
        if manifest_path is None:
            self._manifest = FixedAudioMiss(FixedAudioMissReason.PATH)
            return
        try:
            self._manifest = FixedAudioManifest.model_validate_json(manifest_path.read_bytes())
        except (OSError, ValidationError, ValueError):
            self._manifest = FixedAudioMiss(FixedAudioMissReason.MANIFEST)

    def lookup(
        self, utterance_id: FixedUtteranceId, identity: FixedVoiceIdentity
    ) -> FixedAudioHit | FixedAudioMiss:
        manifest = self._manifest
        if isinstance(manifest, FixedAudioMiss):
            return manifest
        for item, entry in zip(FIXED_UTTERANCES, manifest.entries, strict=True):
            if item.id != utterance_id:
                continue
            if (
                entry.text_sha256 != sha256(item.text.encode("utf-8")).hexdigest()
                or entry.voice_id != identity.voice_id
                or entry.model_id != identity.model_id
                or entry.config_sha256 != identity.config_sha256
            ):
                return FixedAudioMiss(FixedAudioMissReason.IDENTITY)
            relative = Path(entry.file)
            if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                return FixedAudioMiss(FixedAudioMissReason.PATH)
            path = _confined_path(self._root, str(Path("audio_assets/runtime-mvp") / relative))
            if path is None:
                return FixedAudioMiss(FixedAudioMissReason.PATH)
            key = (entry, identity)
            if key in self._hits:
                return self._hits[key]
            try:
                audio = self._read_asset(path)
            except OSError:
                return FixedAudioMiss(FixedAudioMissReason.UNAVAILABLE)
            if not audio:
                return FixedAudioMiss(FixedAudioMissReason.EMPTY)
            if (
                len(audio) != entry.samples
                or sha256(audio).hexdigest() != entry.sha256
                or (
                    entry.padding_samples
                    and audio[-entry.padding_samples:] != b"\xff" * entry.padding_samples
                )
            ):
                return FixedAudioMiss(FixedAudioMissReason.CORRUPT)
            hit = FixedAudioHit(
                entry.id, item.text, audio, entry.sample_rate, entry.channels,
                entry.content_samples, entry.padding_samples,
            )
            self._hits[key] = hit
            return hit
        return FixedAudioMiss(FixedAudioMissReason.IDENTITY)
