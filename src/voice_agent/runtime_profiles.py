from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal, override

from pydantic import BaseModel, ConfigDict, model_validator

PROFILE_IDS: Final = ("baseline", "mvp-core")
MVP_CORE_TOOL_NAMES: Final = (
    "calculate",
    "get_current_time",
    "get_customer_by_phone",
    "get_customer_by_id",
    "get_customer_facts",
    "get_last_call",
    "get_call_history",
    "add_customer_fact",
    "get_pending_tasks",
    "create_task",
    "wait_for_user",
    "end_call",
)


@dataclass(frozen=True, slots=True)
class ProfilePreparationError(Exception):
    profile_id: str
    reason: str

    @override
    def __str__(self) -> str:
        return f"runtime profile {self.profile_id!r}: {self.reason}"


class _ValidatedPreset(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    id: Literal["mvp-core"]
    prompt_file: str
    ambiguity_observation_ms: int
    tts_aggregation: Literal["token", "sentence"]
    tts_buffer_ms: int
    fixed_audio_manifest: str

    @model_validator(mode="after")
    def sentence_requires_zero_buffer(self) -> _ValidatedPreset:
        if self.tts_aggregation == "sentence" and self.tts_buffer_ms != 0:
            raise ValueError("sentence aggregation requires a zero TTS buffer")
        return self


@dataclass(frozen=True, slots=True)
class _ProfilePreset:
    schema_version: Literal[1]
    id: Literal["mvp-core"]
    prompt_file: str
    ambiguity_observation_ms: int
    tts_aggregation: Literal["token", "sentence"]
    tts_buffer_ms: int
    fixed_audio_manifest: str


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    profile_id: str
    tool_names: tuple[str, ...]
    preset: _ProfilePreset | None


BASELINE_PROFILE: Final = RuntimeProfile("baseline", (), None)
DEFAULT_PROFILE_ID: Final = "baseline"
DEFAULT_PRESET_PATH: Final = Path("profiles/voice-runtime/mvp-core.json")


def load_runtime_profile(
    profile_id: str = DEFAULT_PROFILE_ID,
    preset_path: Path | None = None,
    *,
    required_tool_names: tuple[str, ...] = MVP_CORE_TOOL_NAMES,
) -> RuntimeProfile:
    if profile_id == "baseline":
        return BASELINE_PROFILE
    if profile_id != "mvp-core":
        raise ProfilePreparationError(profile_id, "unknown profile ID")

    path = preset_path if preset_path is not None else DEFAULT_PRESET_PATH
    try:
        validated = _ValidatedPreset.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ProfilePreparationError(profile_id, f"invalid or unavailable preset: {exc}") from exc

    if not required_tool_names:
        raise ProfilePreparationError(profile_id, "required tool catalog is missing")
    if len(required_tool_names) != len(set(required_tool_names)):
        raise ProfilePreparationError(profile_id, "required tool catalog contains duplicates")
    unknown_tools = set(required_tool_names).difference(MVP_CORE_TOOL_NAMES)
    if unknown_tools:
        unknown_name = sorted(unknown_tools)[0]
        raise ProfilePreparationError(profile_id, f"unknown required tool: {unknown_name}")
    missing_tools = set(MVP_CORE_TOOL_NAMES).difference(required_tool_names)
    if missing_tools:
        missing_name = sorted(missing_tools)[0]
        raise ProfilePreparationError(profile_id, f"required tool is missing: {missing_name}")

    preset = _ProfilePreset(
        schema_version=validated.schema_version,
        id=validated.id,
        prompt_file=validated.prompt_file,
        ambiguity_observation_ms=validated.ambiguity_observation_ms,
        tts_aggregation=validated.tts_aggregation,
        tts_buffer_ms=validated.tts_buffer_ms,
        fixed_audio_manifest=validated.fixed_audio_manifest,
    )
    return RuntimeProfile(profile_id, MVP_CORE_TOOL_NAMES, preset)
