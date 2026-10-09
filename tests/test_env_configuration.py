"""Configuration migrations must preserve selected models and source precedence."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice_agent.config import Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "environ", {})


def test_existing_provider_configuration_is_preserved(tmp_path: Path) -> None:
    path = tmp_path / "test.env"
    path.write_text(
        "OPENAI_MODEL=deepseek-test\nOPENAI_API_KEY=fixture-key\n"
        "OPENAI_BASE_URL=https://llm.example/v1\nOPENAI_MAX_OUTPUT_TOKENS=4096\n"
        "DEEPSEEK_THINKING_ENABLED=false\nCARTESIA_TTS_MODEL=sonic-3\n"
        "CARTESIA_STT_MODEL=ink-whisper\nCARTESIA_STT_LANGUAGE=pt\n"
        "CARTESIA_SAMPLE_RATE=8000\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=path)
    assert settings.openai_model == "deepseek-test"
    assert settings.openai_api_key == "fixture-key"
    assert settings.openai_base_url == "https://llm.example/v1"
    assert settings.openai_max_output_tokens == 4096
    assert settings.deepseek_thinking_enabled is False
    assert settings.cartesia_tts_model == "sonic-3"
    assert settings.cartesia_stt_model == "ink-whisper"
    assert settings.cartesia_stt_language == "pt"
    assert settings.cartesia_sample_rate == 8000


def test_existing_python_consumers_can_still_configure_settings() -> None:
    settings = Settings(
        _env_file=None,
        openai_model="python-selected",
        openai_max_output_tokens=1024,
        deepseek_thinking_enabled=True,
    )
    assert settings.openai_model == "python-selected"
    assert settings.openai_max_output_tokens == 1024
    assert settings.deepseek_thinking_enabled is True


@pytest.mark.parametrize("tier", ["auto", "default", "fast"])
def test_llm_service_tier_loads_from_dotenv_and_preserves_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tier: str,
) -> None:
    path = tmp_path / "llm.env"
    path.write_text(f"LLM_SERVICE_TIER={tier}\n", encoding="utf-8")
    assert Settings(_env_file=path).llm_service_tier == tier
    monkeypatch.setenv("LLM_SERVICE_TIER", "default")
    assert Settings(_env_file=path).llm_service_tier == "default"
    assert Settings(_env_file=path, llm_service_tier="fast").llm_service_tier == "fast"


def test_llm_service_tier_defaults_to_auto_and_rejects_invalid_values() -> None:
    from pydantic import ValidationError

    assert Settings(_env_file=None).llm_service_tier == "auto"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, LLM_SERVICE_TIER="fats")


def test_greeting_defaults_preserve_current_call_start() -> None:
    settings = Settings(_env_file=None)
    assert settings.greeting_audio_enabled is True
    assert settings.greeting_audio_clip == "greetings"
    assert settings.tts_provider == "cartesia"
    assert settings.vad_min_volume == 0.005


def test_cartesia_final_transcript_wait_is_configurable_and_bounded() -> None:
    from pydantic import ValidationError

    assert Settings(_env_file=None).cartesia_stt_ttfs_p99_latency == 1.5
    assert Settings(
        _env_file=None, CARTESIA_STT_TTFS_P99_LATENCY=2.0
    ).cartesia_stt_ttfs_p99_latency == 2.0
    for value in (0, -1, 6, float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, CARTESIA_STT_TTFS_P99_LATENCY=value)


RENAMED = [
    ("LLM_MODEL", "OPENAI_MODEL", "openai_model", "selected-model"),
    ("LLM_API_KEY", "OPENAI_API_KEY", "openai_api_key", "fixture-key"),
    ("LLM_BASE_URL", "OPENAI_BASE_URL", "openai_base_url", "https://llm.example/v1"),
    ("LLM_MAX_OUTPUT_TOKENS", "OPENAI_MAX_OUTPUT_TOKENS", "openai_max_output_tokens", "4096"),
    (
        "LLM_THINKING_ENABLED", "DEEPSEEK_THINKING_ENABLED",
        "llm_thinking_enabled", "true",
    ),
    (
        "LLM_THINKING_ENABLED", "LLM_DEEPSEEK_THINKING_ENABLED",
        "llm_thinking_enabled", "true",
    ),
    ("CARTESIA_TTS_SAMPLE_RATE", "CARTESIA_SAMPLE_RATE", "cartesia_sample_rate", "16000"),
    ("TWILIO_MEDIA_SAMPLE_RATE_HZ", "TWILIO_SAMPLE_RATE_HZ", "twilio_sample_rate", "8000"),
]


@pytest.mark.parametrize("canonical,legacy,field,value", RENAMED)
def test_new_names_preserve_legacy_values(
    tmp_path: Path, canonical: str, legacy: str, field: str, value: str,
) -> None:
    old, new = tmp_path / "old.env", tmp_path / "new.env"
    old.write_text(f"{legacy}={value}\n", encoding="utf-8")
    new.write_text(f"{canonical}={value}\n", encoding="utf-8")
    assert getattr(Settings(_env_file=new), field) == getattr(Settings(_env_file=old), field)


@pytest.mark.parametrize("model", ["deepseek-v4-flash", "gpt-4o-mini", "local-model"])
@pytest.mark.parametrize("enabled", [False, True])
def test_thinking_setting_is_independent_of_model(model: str, enabled: bool) -> None:
    settings = Settings(_env_file=None, LLM_MODEL=model, LLM_THINKING_ENABLED=enabled)
    assert settings.llm_thinking_enabled is enabled
    assert settings.deepseek_thinking_enabled is enabled
    assert settings.openai_model == model
    assert "LLM_THINKING_ENABLED" in settings.model_dump(by_alias=True)
    assert "LLM_DEEPSEEK_THINKING_ENABLED" not in settings.model_dump(by_alias=True)


def test_thinking_python_aliases_share_one_value() -> None:
    settings = Settings(_env_file=None, deepseek_thinking_enabled=True)
    assert settings.llm_thinking_enabled is True
    settings.deepseek_thinking_enabled = False
    assert settings.llm_thinking_enabled is False
    settings.llm_thinking_enabled = True
    assert settings.deepseek_thinking_enabled is True


@pytest.mark.parametrize("canonical_first", [False, True])
def test_canonical_thinking_false_wins_both_legacy_names(
    tmp_path: Path, canonical_first: bool,
) -> None:
    lines = [
        "LLM_THINKING_ENABLED=false", "LLM_DEEPSEEK_THINKING_ENABLED=true",
        "DEEPSEEK_THINKING_ENABLED=true",
    ]
    path = tmp_path / "both.env"
    path.write_text("\n".join(lines if canonical_first else reversed(lines)), encoding="utf-8")
    assert Settings(_env_file=path).llm_thinking_enabled is False


@pytest.mark.parametrize("legacy", ["DEEPSEEK_THINKING_ENABLED", "LLM_DEEPSEEK_THINKING_ENABLED"])
def test_thinking_alias_keeps_source_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: str,
) -> None:
    path = tmp_path / "test.env"
    path.write_text("LLM_THINKING_ENABLED=false\n", encoding="utf-8")
    monkeypatch.setenv(legacy.lower(), "true")
    assert Settings(_env_file=path).llm_thinking_enabled is True
    assert Settings(_env_file=path, llm_thinking_enabled=False).llm_thinking_enabled is False


@pytest.mark.parametrize("canonical_first", [False, True])
def test_canonical_name_wins_conflict_within_one_file(
    tmp_path: Path, canonical_first: bool,
) -> None:
    lines = ["LLM_MODEL=selected", "OPENAI_MODEL=obsolete"]
    path = tmp_path / "both.env"
    path.write_text("\n".join(lines if canonical_first else reversed(lines)), encoding="utf-8")
    assert Settings(_env_file=path).openai_model == "selected"


@pytest.mark.parametrize("process_key,file_key", [
    ("OPENAI_MODEL", "LLM_MODEL"), ("LLM_MODEL", "OPENAI_MODEL"),
])
def test_normal_settings_keep_process_over_file_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, process_key: str, file_key: str,
) -> None:
    path = tmp_path / "test.env"
    path.write_text(f"{file_key}=file-model\n", encoding="utf-8")
    monkeypatch.setenv(process_key, "process-model")
    assert Settings(_env_file=path).openai_model == "process-model"
    assert Settings(_env_file=path, openai_model="python-model").openai_model == "python-model"


def test_explicit_empty_new_key_does_not_fall_back_to_old_key() -> None:
    settings = Settings(_env_file=None, LLM_MODEL="", OPENAI_MODEL="stale")
    assert settings.openai_model == ""


def test_missing_prompt_fails_instead_of_substituting_generic_prompt(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, CUSTOM_PROMPT_FILE=str(tmp_path / "missing.md"))
    with pytest.raises(FileNotFoundError, match="System prompt"):
        settings.get_system_prompt()


def test_empty_prompt_fails_instead_of_starting_uninstructed(tmp_path: Path) -> None:
    prompt = tmp_path / "empty.md"
    prompt.write_text("  \n", encoding="utf-8")
    settings = Settings(_env_file=None, CUSTOM_PROMPT_FILE=str(prompt))
    with pytest.raises(ValueError, match="empty"):
        settings.get_system_prompt()


def test_project_prompt_resolves_outside_repository_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None, CUSTOM_PROMPT_FILE="PROMPT_v4.md")
    expected = Path(__file__).resolve().parents[1] / "prompts/PROMPT_v4.md"
    assert settings.system_prompt_path == expected
    assert settings.get_system_prompt() == expected.read_text(encoding="utf-8")


def test_chat_loader_uses_project_model_over_inherited_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import pipecat_chat

    (tmp_path / ".env").write_text("LLM_MODEL=project-model\n", encoding="utf-8")
    monkeypatch.setattr(pipecat_chat, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("OPENAI_MODEL", "unrelated-shell-model")
    pipecat_chat._load_env()
    assert Settings(_env_file=None).openai_model == "project-model"
    assert "OPENAI_MODEL" not in os.environ


def test_suspicious_unused_keys_are_reported_without_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    Settings(_env_file=None, LLM_MAX_OUTPUT_TOKENZ="secret-canary")
    assert "LLM_MAX_OUTPUT_TOKENZ" in caplog.text
    assert "secret-canary" not in caplog.text


def test_reserved_unconsumed_settings_are_reported_without_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    Settings(_env_file=None, WEBRTC_STUN_SERVER="private-unused-canary")
    assert "WEBRTC_STUN_SERVER" in caplog.text
    assert "private-unused-canary" not in caplog.text


def test_model_listing_uses_configured_endpoint_and_never_prints_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import openai

    from scripts import check_openai_models

    (tmp_path / ".env").write_text(
        "LLM_API_KEY=private-key-canary\nLLM_BASE_URL=https://llm.example/v1\n"
        "LLM_MODEL=deepseek-test\n", encoding="utf-8",
    )
    captured = {}

    class Client:
        def __init__(self, **kwargs: str) -> None:
            captured.update(kwargs)
            self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id="deepseek-test")])

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

    monkeypatch.setattr(check_openai_models, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(openai, "OpenAI", Client)
    assert check_openai_models.main() == 0
    output = capsys.readouterr().out
    assert captured == {
        "api_key": "private-key-canary", "base_url": "https://llm.example/v1",
    }
    assert "deepseek-test (selecionado em LLM_MODEL)" in output
    assert "private-key-canary" not in output
