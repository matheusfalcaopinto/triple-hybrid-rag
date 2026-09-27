from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_agent.runtime_mvp_pipeline import _build_fixed_audio_cache
from voice_agent.runtime_profiles import (
    BASELINE_PROFILE,
    MVP_CORE_TOOL_NAMES,
    ProfilePreparationError,
    load_runtime_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRESET = Path("profiles/voice-runtime/mvp-core.json")


def test_mvp_core_is_complete_ordered_and_immutable(tmp_path: Path) -> None:
    preset_path = tmp_path / "mvp-core.json"
    _ = preset_path.write_text(PRESET.read_text(encoding="utf-8"), encoding="utf-8")
    profile = load_runtime_profile("mvp-core", preset_path)
    assert profile.tool_names == (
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
    assert profile.tool_names == MVP_CORE_TOOL_NAMES
    default_profile = load_runtime_profile()
    assert default_profile is BASELINE_PROFILE
    assert BASELINE_PROFILE.preset is None

    mutated = json.dumps(
        {
            "schema_version": 1,
            "id": "mvp-core",
            "prompt_file": "p",
            "ambiguity_observation_ms": 300,
            "tts_aggregation": "token",
            "tts_buffer_ms": 999,
            "fixed_audio_manifest": "a",
        }
    )
    _ = preset_path.write_text(mutated, encoding="utf-8")
    assert profile.preset is not None
    assert profile.preset.tts_buffer_ms == 100


def test_unknown_or_invalid_profile_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ProfilePreparationError, match="unknown profile ID"):
        _ = load_runtime_profile("unknown")

    valid = {
        "schema_version": 1,
        "id": "mvp-core",
        "prompt_file": "prompts/PROMPT.md",
        "ambiguity_observation_ms": 300,
        "tts_aggregation": "token",
        "tts_buffer_ms": 100,
        "fixed_audio_manifest": "audio_assets/runtime-mvp/manifest.json",
    }
    invalid_cases = (
        {**valid, "unexpected": True},
        {**valid, "tts_aggregation": "sentence", "tts_buffer_ms": 1},
    )
    for index, payload in enumerate(invalid_cases):
        path = tmp_path / f"invalid-{index}.json"
        _ = path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ProfilePreparationError):
            _ = load_runtime_profile("mvp-core", path)

    with pytest.raises(ProfilePreparationError, match="duplicates"):
        _ = load_runtime_profile("mvp-core", PRESET, required_tool_names=("end_call", "end_call"))
    with pytest.raises(ProfilePreparationError, match="missing"):
        _ = load_runtime_profile("mvp-core", PRESET, required_tool_names=("end_call",))


def test_availability_inventory_cannot_expand_or_reorder_catalog() -> None:
    availability = (*reversed(MVP_CORE_TOOL_NAMES), "extra_tool")
    with pytest.raises(ProfilePreparationError, match="unknown required tool"):
        _ = load_runtime_profile("mvp-core", PRESET, required_tool_names=availability)

    profile = load_runtime_profile(
        "mvp-core", PRESET, required_tool_names=tuple(reversed(MVP_CORE_TOOL_NAMES))
    )
    assert profile.tool_names == MVP_CORE_TOOL_NAMES


def test_availability_inventory_rejects_unknown_capability() -> None:
    with pytest.raises(ProfilePreparationError, match="unknown required tool"):
        _ = load_runtime_profile(
            "mvp-core", PRESET, required_tool_names=(*MVP_CORE_TOOL_NAMES, "unknown_tool")
        )


def test_fixed_audio_cache_manifest_is_anchored_to_repo_root() -> None:
    # The effective manifest path must be invariant under cwd.
    cache = _build_fixed_audio_cache()
    expected = REPO_ROOT / "audio_assets" / "runtime-mvp" / "manifest.json"
    assert cache._root == REPO_ROOT
    assert (cache._root / cache._manifest_file) == expected
