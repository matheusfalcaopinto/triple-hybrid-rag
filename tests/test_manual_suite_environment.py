from __future__ import annotations

import json
import os
import sys
from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import call_validation_suite  # noqa: E402
import make_call  # noqa: E402
import manual_call_config  # noqa: E402
import run_local  # noqa: E402

from voice_agent.call_validation.runner import expected_llm_model_for_run  # noqa: E402
from voice_agent.config import Settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    original = os.environ.copy()
    try:
        os.environ.clear()
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "prompts").mkdir(parents=True)
    (repo / ".env").write_text(
        "\n".join(
            [
                "LLM_API_KEY=root-llm-secret",
                "CARTESIA_API_KEY=root-cartesia-secret",
                "TWILIO_ACCOUNT_SID=ACroot",
                "TWILIO_AUTH_TOKEN=root-twilio-secret",
                "TWILIO_PHONE_NUMBER=+12025550123",
                "CUSTOM_PROMPT_FILE=PROMPT_DEMO.md",
                "LLM_MODEL=demo-root-model",
                "LLM_BASE_URL=https://demo.invalid/v1",
                "VOICE_AGENT_TOOL_ALLOWLIST=get_current_time,calculate,format_date,end_call",
                "LEGACY_TWILIO_RUNTIME_ENABLED=false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (repo / "prompts" / "PROMPT_v4.md").write_text("suite prompt\n", encoding="utf-8")
    (repo / "prompts" / "PROMPT_DEMO.md").write_text("demo prompt\n", encoding="utf-8")
    return repo


def _suite_env(path: Path, *, model_key: str = "LLM_MODEL") -> Path:
    path.write_text(
        "\n".join(
            [
                "CUSTOM_PROMPT_FILE=PROMPT_v4.md",
                f"{model_key}=gpt-6-luna",
                "LLM_BASE_URL=https://suite-llm.invalid/v1",
                "CARTESIA_TTS_MODEL=sonic-3",
                "CARTESIA_STT_MODEL=ink-whisper",
                "VOICE_AGENT_TOOL_ALLOWLIST=",
                "LEGACY_TWILIO_RUNTIME_ENABLED=true",
                "APP_PUBLIC_DOMAIN=voice-suite.example",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_suite_env_overlays_non_demo_profile_without_copying_secrets(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")

    result = manual_call_config.load_suite_env(repo, selected)

    assert result == selected
    assert os.environ["VOICE_AGENT_SETTINGS_ENV_FILE"] == (
        manual_call_config.demo_settings_env_disabled_marker()
    )
    assert os.environ["VOICE_AGENT_SUITE_ENV_FILE"] == str(selected)
    assert "VOICE_AGENT_DEMO_ENV_FILE" not in os.environ
    assert os.environ["LLM_API_KEY"] == "root-llm-secret"
    assert os.environ["CARTESIA_API_KEY"] == "root-cartesia-secret"
    assert os.environ["VOICE_AGENT_TOOL_ALLOWLIST"] == ""
    settings = Settings(_env_file=None)
    assert settings.custom_prompt_file == "PROMPT_v4.md"
    assert settings.openai_model == "gpt-6-luna"
    assert settings.openai_base_url == "https://suite-llm.invalid/v1"
    assert settings.cartesia_tts_model == "sonic-3"
    assert settings.cartesia_stt_model == "ink-whisper"
    assert settings.legacy_twilio_runtime_enabled is True


def test_suite_env_aliases_win_over_root_aliases(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env", model_key="OPENAI_MODEL")

    manual_call_config.load_suite_env(repo, selected)

    assert os.environ["LLM_MODEL"] == "gpt-6-luna"
    assert "OPENAI_MODEL" not in os.environ
    assert Settings(_env_file=None).openai_model == "gpt-6-luna"


def test_suite_env_rejects_secret_overlay_keys(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    selected = tmp_path / "suite.env"
    selected.write_text("LLM_API_KEY=must-not-copy\n", encoding="utf-8")

    with pytest.raises(manual_call_config.ManualCallConfigError, match="secret keys"):
        manual_call_config.load_suite_env(repo, selected)


def test_call_validation_suite_prepare_uses_suite_loader_and_expected_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")
    captured: dict[str, Any] = {}

    class FakeSuite:
        run_id = "run-1"
        run_dir = tmp_path / "run"
        db_path = tmp_path / "run" / "call-suite.sqlite3"

    def prepare_run(*args: Any, **kwargs: Any) -> FakeSuite:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeSuite()

    monkeypatch.setattr(call_validation_suite, "REPO_ROOT", repo)
    monkeypatch.setattr(call_validation_suite, "prepare_run", prepare_run)

    assert call_validation_suite.main(
        [
            "--env-file",
            str(selected),
            "prepare",
            "--run-dir",
            str(tmp_path / "run"),
            "--phone",
            "+12025550199",
            "--expected-llm-model",
            "gpt-6-luna",
        ]
    ) == 0

    assert captured["args"] == (repo, tmp_path / "run", "+12025550199")
    assert captured["kwargs"] == {"expected_llm_model": "gpt-6-luna"}
    assert os.environ["CUSTOM_PROMPT_FILE"] == "PROMPT_v4.md"
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == "run-1"


def test_call_validation_suite_prepare_without_expected_model_pins_env_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")
    captured: dict[str, Any] = {}

    class FakeSuite:
        run_id = "run-1"
        run_dir = tmp_path / "run"
        db_path = tmp_path / "run" / "call-suite.sqlite3"

    def fake_prepare_run(*args: Any, **kwargs: Any) -> FakeSuite:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeSuite()

    monkeypatch.setattr(call_validation_suite, "REPO_ROOT", repo)
    monkeypatch.setattr(call_validation_suite, "prepare_run", fake_prepare_run)

    assert call_validation_suite.main(
        [
            "--env-file",
            str(selected),
            "prepare",
            "--run-dir",
            str(tmp_path / "run"),
            "--phone",
            "+12025550199",
        ]
    ) == 0

    assert captured["kwargs"] == {"expected_llm_model": "gpt-6-luna"}


def test_call_validation_suite_explicit_expected_model_is_user_chosen_until_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")
    run_dir = tmp_path / "run"
    monkeypatch.setattr(call_validation_suite, "REPO_ROOT", repo)

    assert call_validation_suite.main(
        [
            "--env-file",
            str(selected),
            "prepare",
            "--run-dir",
            str(run_dir),
            "--phone",
            "+12025550199",
            "--expected-llm-model",
            "explicit-wrong-model",
        ]
    ) == 0
    assert call_validation_suite.main(
        ["--env-file", str(selected), "preflight", "--run-dir", str(run_dir)]
    ) == 0

    assert expected_llm_model_for_run(run_dir) == "explicit-wrong-model"
    preflight = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert "effective LLM model is not explicit-wrong-model" in preflight["issues"]


@pytest.mark.parametrize(
    ("command", "stub_name"),
    [
        ("preflight", "preflight_run"),
        ("rehearse", "rehearse_run"),
        ("status", "build_report"),
    ],
)
def test_call_validation_suite_existing_commands_use_same_suite_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    stub_name: str,
) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")

    monkeypatch.setattr(call_validation_suite, "REPO_ROOT", repo)
    monkeypatch.setattr(call_validation_suite, "open_run", lambda *_: object())
    monkeypatch.setattr(call_validation_suite, stub_name, lambda *_, **__: {"ok": command})

    assert call_validation_suite.main(
        ["--env-file", str(selected), command, "--run-dir", str(tmp_path / "run")]
    ) == 0
    assert os.environ["CUSTOM_PROMPT_FILE"] == "PROMPT_v4.md"
    assert os.environ["LLM_MODEL"] == "gpt-6-luna"


def test_run_local_suite_run_requires_suite_env_before_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_local, "_prepare_environment", lambda *_: pytest.fail("io started"))

    with pytest.raises(SystemExit) as exc:
        run_local.main(["--suite-run", str(tmp_path / "run"), "--manual-twilio"])

    assert exc.value.code == 2


def test_run_local_suite_run_rejects_prompt_override_before_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_local, "_prepare_environment", lambda *_: pytest.fail("io started"))

    with pytest.raises(SystemExit) as exc:
        run_local.main(
            [
                "--suite-run",
                str(tmp_path / "run"),
                "--suite-env",
                str(tmp_path / "suite.env"),
                "--manual-twilio",
                "--prompt",
                "PROMPT_v3.md",
            ]
        )

    assert exc.value.code == 2


def test_run_local_suite_environment_uses_shared_loader(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")
    args = Namespace(
        demo_env=None,
        suite_env=selected,
        v1_stt_diagnostic=False,
        latency_viz=None,
        twilio_env=None,
        prompt=None,
        latency_profile=None,
        correlated_turns=None,
        parallel_startup=None,
        vad_stop_ms=None,
        tts_buffer_ms=None,
    )

    run_local._prepare_environment(repo, args)

    assert os.environ["CUSTOM_PROMPT_FILE"] == "PROMPT_v4.md"
    assert os.environ["VOICE_AGENT_TOOL_ALLOWLIST"] == ""


def test_suite_manual_twilio_bootstrap_rejects_prompt_fallback(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    os.environ.update(
        {
            "CUSTOM_PROMPT_FILE": "missing-suite-prompt.md",
            "TWILIO_ACCOUNT_SID": "ACroot",
            "TWILIO_AUTH_TOKEN": "root-token",
            "TWILIO_PHONE_NUMBER": "+12025550123",
        }
    )

    with pytest.raises(
        manual_call_config.ManualCallConfigError,
        match="refusing implicit fallback",
    ):
        run_local._prepare_manual_twilio(
            repo,
            twilio_env=None,
            prompt=None,
            allow_prompt_fallback=False,
        )

    assert os.environ["CUSTOM_PROMPT_FILE"] == "missing-suite-prompt.md"


def test_make_call_suite_env_requires_suite_run_before_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(make_call, "load_suite_env", lambda *_: pytest.fail("loader called"))

    with pytest.raises(SystemExit) as exc:
        make_call.main_cli(
            ["--suite-env", str(tmp_path / "suite.env"), "--dry-run", "+12025550199"]
        )

    assert exc.value.code == 1


def test_make_call_dry_run_validates_suite_without_reserving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _repo(tmp_path)
    selected = _suite_env(tmp_path / "suite.env")
    calls: list[str] = []

    import voice_agent.call_validation.runner as runner

    monkeypatch.setattr(make_call, "REPO_ROOT", repo)
    monkeypatch.setattr(make_call, "_check_public_runtime", lambda *_: calls.append("runtime"))
    monkeypatch.setattr(make_call, "_check_twilio", lambda *_: calls.append("twilio"))
    monkeypatch.setattr(runner, "open_run", lambda *_: "suite")
    monkeypatch.setattr(runner, "validate_run_current", lambda *_: calls.append("validate"))
    monkeypatch.setattr(runner, "build_report", lambda *_: {"ready_for_calls": True})
    monkeypatch.setattr(runner, "reserve_call", lambda *_args, **_kwargs: pytest.fail("reserved"))

    make_call.main_cli(
        [
            "--suite-run",
            str(tmp_path / "run"),
            "--suite-env",
            str(selected),
            "--suite-call",
            "V1",
            "--dry-run",
            "--skip-preflight",
            "+12025550199",
        ]
    )

    assert calls == ["validate"]
    output = capsys.readouterr().out
    assert "Suite profile/readiness validated" in output
    assert "Nenhuma chamada foi criada" in output
