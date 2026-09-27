"""Offline-safe configuration helpers for the ai-local TTS gateway."""

from __future__ import annotations

import base64
import math
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from voice_agent.config import Settings


MAX_REFERENCE_AUDIO_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class LocalTTSModelSpec:
    slot: str
    model_id: str
    aliases: tuple[str, ...]
    sample_rate: int
    voice_modes: frozenset[str]
    requires_ref_text: bool = False
    design_tags: frozenset[str] | None = None


OMNIVOICE_DESIGN_TAGS = frozenset(
    {
        "male",
        "female",
        "child",
        "teenager",
        "young adult",
        "middle-aged",
        "elderly",
        "very low pitch",
        "low pitch",
        "moderate pitch",
        "high pitch",
        "very high pitch",
        "whisper",
        "american accent",
        "british accent",
        "australian accent",
        "canadian accent",
        "indian accent",
        "chinese accent",
        "japanese accent",
        "korean accent",
        "portuguese accent",
        "russian accent",
        "男",
        "女",
        "儿童",
        "少年",
        "青年",
        "中年",
        "老年",
        "极低音调",
        "低音调",
        "中音调",
        "高音调",
        "极高音调",
        "耳语",
        "河南话",
        "陕西话",
        "四川话",
        "贵州话",
        "云南话",
        "桂林话",
        "济南话",
        "石家庄话",
        "甘肃话",
        "宁夏话",
        "青岛话",
        "东北话",
    }
)


LOCAL_TTS_MODEL_SPECS: tuple[LocalTTSModelSpec, ...] = (
    LocalTTSModelSpec(
        slot="tts_omnivoice",
        model_id="k2-fsa/OmniVoice",
        aliases=("tts_omnivoice", "omnivoice", "tts-omnivoice", "k2-fsa/OmniVoice"),
        sample_rate=24000,
        voice_modes=frozenset({"auto", "clone", "design"}),
        design_tags=OMNIVOICE_DESIGN_TAGS,
    ),
    LocalTTSModelSpec(
        slot="tts_fish_s2_pro",
        model_id="fishaudio/s2-pro",
        aliases=("tts_fish_s2_pro", "fish-s2-pro", "fish_s2_pro", "fishaudio/s2-pro"),
        sample_rate=44100,
        voice_modes=frozenset({"clone"}),
        requires_ref_text=True,
    ),
    LocalTTSModelSpec(
        slot="tts_voxcpm2",
        model_id="openbmb/VoxCPM2",
        aliases=("tts_voxcpm2", "voxcpm2", "openbmb/VoxCPM2"),
        sample_rate=48000,
        voice_modes=frozenset({"auto", "clone", "design"}),
    ),
    LocalTTSModelSpec(
        slot="tts_qwen3_06b_base",
        model_id="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        aliases=(
            "tts_qwen3_06b_base",
            "qwen3-tts",
            "qwen3-tts-0.6b-base",
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        ),
        sample_rate=24000,
        voice_modes=frozenset({"clone"}),
    ),
)

@dataclass(frozen=True, slots=True)
class LocalTTSConfig:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    voice_mode: str = "auto"
    language: str = "pt"
    reference_audio: str = field(default="", repr=False)
    reference_text: str = field(default="", repr=False)
    instruct: str = field(default="", repr=False)
    timeout_seconds: float = 120.0

    @property
    def spec(self) -> LocalTTSModelSpec | None:
        return resolve_local_tts_model(self.model)

    @property
    def sample_rate(self) -> int:
        spec = self.spec
        if spec is None:
            raise ValueError("LOCAL_TTS_MODEL")
        return spec.sample_rate

    def validate(self) -> list[str]:
        issues: list[str] = []
        if not _valid_http_url(self.base_url):
            issues.append("LOCAL_TTS_BASE_URL")
        spec = self.spec
        if spec is None:
            issues.append("LOCAL_TTS_MODEL")
            return issues
        mode = self.voice_mode.strip().lower()
        if mode not in spec.voice_modes:
            issues.append("LOCAL_TTS_VOICE_MODE")
            return issues
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 600:
            issues.append("LOCAL_TTS_TIMEOUT_SECONDS")
        if mode == "auto":
            if self.reference_audio.strip():
                issues.append("LOCAL_TTS_REFERENCE_AUDIO")
            if self.reference_text.strip():
                issues.append("LOCAL_TTS_REFERENCE_TEXT")
            if self.instruct.strip():
                issues.append("LOCAL_TTS_INSTRUCT")
            return issues
        if mode == "clone":
            if not self.reference_audio or _reference_audio_issue(self.reference_audio):
                issues.append("LOCAL_TTS_REFERENCE_AUDIO")
            if spec.requires_ref_text and not self.reference_text.strip():
                issues.append("LOCAL_TTS_REFERENCE_TEXT")
            if self.instruct.strip() and spec.slot != "tts_voxcpm2":
                issues.append("LOCAL_TTS_INSTRUCT")
            return issues
        if mode == "design":
            if not self.instruct.strip():
                issues.append("LOCAL_TTS_INSTRUCT")
            elif spec.design_tags is not None:
                tags = [
                    item.strip().lower()
                    for item in self.instruct.replace("，", ",").split(",")
                    if item.strip()
                ]
                if not tags or any(tag not in spec.design_tags for tag in tags):
                    issues.append("LOCAL_TTS_INSTRUCT")
            if self.reference_audio.strip():
                issues.append("LOCAL_TTS_REFERENCE_AUDIO")
            if self.reference_text.strip():
                issues.append("LOCAL_TTS_REFERENCE_TEXT")
        return issues

    def reference_audio_data_uri(self) -> str:
        if not self.reference_audio:
            return ""
        data = _read_reference_audio(self.reference_audio)
        mime = _detect_reference_audio_mime(data[:12])
        if mime is None:
            raise ValueError("LOCAL_TTS_REFERENCE_AUDIO")
        encoded = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def request_payload(self, text: str) -> dict[str, object]:
        spec = self.spec
        if spec is None:
            raise ValueError("LOCAL_TTS_MODEL")
        voice: dict[str, object] = {"mode": self.voice_mode.strip().lower()}
        if self.language.strip():
            voice["language"] = self.language.strip()
        ref_audio = self.reference_audio_data_uri()
        if ref_audio:
            voice["ref_audio"] = ref_audio
        if self.reference_text.strip():
            voice["ref_text"] = self.reference_text.strip()
        if self.instruct.strip():
            voice["instruct"] = self.instruct.strip()
        return {
            "model": spec.model_id,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "speed": 1.0,
            "stream": True,
            "stream_format": "sse",
            "stream_version": 2,
        }


def resolve_local_tts_model(model: str) -> LocalTTSModelSpec | None:
    needle = model.strip().lower()
    if not needle:
        return None
    for spec in LOCAL_TTS_MODEL_SPECS:
        if needle == spec.slot.lower() or needle == spec.model_id.lower():
            return spec
        if any(needle == alias.lower() for alias in spec.aliases):
            return spec
    return None


def supported_local_tts_models() -> tuple[str, ...]:
    return tuple(spec.slot for spec in LOCAL_TTS_MODEL_SPECS)


def local_tts_config_from_settings(settings: "Settings") -> LocalTTSConfig:
    return LocalTTSConfig(
        base_url=settings.local_tts_base_url,
        model=settings.local_tts_model,
        api_key=settings.local_tts_api_key,
        voice_mode=settings.local_tts_voice_mode,
        language=settings.local_tts_language,
        reference_audio=settings.local_tts_reference_audio,
        reference_text=settings.local_tts_reference_text,
        instruct=settings.local_tts_instruct,
        timeout_seconds=settings.local_tts_timeout_seconds,
    )


def validate_local_tts_settings(settings: "Settings") -> list[str]:
    return local_tts_config_from_settings(settings).validate()


def _valid_http_url(value: str) -> bool:
    if any(character.isspace() or ord(character) < 32 for character in value):
        return False
    try:
        parsed = urlparse(value)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    try:
        if parsed.port == 0:
            return False
    except ValueError:
        return False
    return True


def _reference_audio_issue(path_value: str) -> str | None:
    try:
        head = _read_reference_audio(path_value, header_only=True)
    except ValueError:
        return "LOCAL_TTS_REFERENCE_AUDIO"
    if not _detect_reference_audio_mime(head):
        return "LOCAL_TTS_REFERENCE_AUDIO"
    return None


def _read_reference_audio(path_value: str, *, header_only: bool = False) -> bytes:
    """Read only a bounded regular local file, including after configuration validation."""
    try:
        path = Path(path_value).expanduser()
        # Nonblocking open prevents a replaced path/FIFO from hanging startup.
        with open(path, "rb", opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK)) as f:
            metadata = os.fstat(f.fileno())
            if (
                not stat.S_ISREG(metadata.st_mode)
                or not 0 < metadata.st_size <= MAX_REFERENCE_AUDIO_BYTES
            ):
                raise ValueError("LOCAL_TTS_REFERENCE_AUDIO")
            data = f.read(12 if header_only else MAX_REFERENCE_AUDIO_BYTES + 1)
        if not data or len(data) > MAX_REFERENCE_AUDIO_BYTES:
            raise ValueError("LOCAL_TTS_REFERENCE_AUDIO")
        return data
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError("LOCAL_TTS_REFERENCE_AUDIO") from exc


def _detect_reference_audio_mime(head: bytes) -> str | None:
    if len(head) >= 12 and head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return "audio/wav"
    if head.startswith(b"fLaC"):
        return "audio/flac"
    if head.startswith(b"OggS"):
        return "audio/ogg"
    if head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    return None
