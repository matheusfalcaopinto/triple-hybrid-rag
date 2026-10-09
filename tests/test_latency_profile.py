"""Latency experiments preserve provider selection and existing launch contracts."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
run_local = importlib.import_module("run_local")


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())


@pytest.mark.parametrize("profile,enabled,buffer_ms", [
    ("baseline", False, 100), ("optimized", True, 50),
])
def test_profile_applies_after_dotenv_without_rewriting_or_changing_capabilities(
    tmp_path, profile, enabled, buffer_ms,
):
    from voice_agent.config import Settings

    source = (
        "LATENCY_CORRELATED_TURNS=false\nLATENCY_PARALLEL_STARTUP=false\n"
        "VAD_SILERO_MIN_SILENCE_MS=250\nCARTESIA_MAX_BUFFER_DELAY_MS=100\n"
        "LLM_MODEL=my-selected-model\nCUSTOM_PROMPT_FILE=my-prompt.md\n"
        "VOICE_AGENT_TOOL_ALLOWLIST=calculate,end_call\n"
    )
    (tmp_path / ".env").write_text(source)
    args = run_local._parser().parse_args(["--latency-profile", profile])
    run_local._prepare_environment(tmp_path, args)
    settings = Settings(_env_file=None)

    assert settings.latency_correlated_turns is enabled
    assert settings.latency_parallel_startup is enabled
    assert settings.latency_playback_telemetry is True
    assert settings.vad_min_silence_ms == 300
    assert settings.cartesia_max_buffer_delay_ms == buffer_ms
    assert settings.openai_model == "my-selected-model"
    assert settings.custom_prompt_file == "my-prompt.md"
    assert os.environ["VOICE_AGENT_TOOL_ALLOWLIST"] == "calculate,end_call"
    assert (tmp_path / ".env").read_text() == source


def test_no_flags_preserves_environment_and_explicit_overrides_win():
    os.environ["LATENCY_CORRELATED_TURNS"] = "unchanged"
    run_local._apply_latency_options(run_local._parser().parse_args([]))
    assert os.environ["LATENCY_CORRELATED_TURNS"] == "unchanged"
    args = run_local._parser().parse_args([
        "--latency-profile", "optimized", "--no-correlated-turns",
        "--no-parallel-startup", "--vad-stop-ms", "250", "--tts-buffer-ms", "0",
    ])
    run_local._apply_latency_options(args)
    assert os.environ["LATENCY_CORRELATED_TURNS"] == "false"
    assert os.environ["LATENCY_PARALLEL_STARTUP"] == "false"
    assert os.environ["VAD_SILERO_MIN_SILENCE_MS"] == "250"
    assert os.environ["CARTESIA_MAX_BUFFER_DELAY_MS"] == "0"


@pytest.mark.parametrize("flags", [
    ["--text-suite"], ["--suite-run", "unused"], ["--demo-env", "unused"],
    ["--runtime-profile", "mvp-core"], ["--check-runtime-profile"],
])
def test_latency_cannot_rewrite_versioned_experiments(monkeypatch, flags):
    def must_not_load(*args):
        pytest.fail("must reject incompatible modes before loading environment")

    monkeypatch.setattr(run_local, "_prepare_environment", must_not_load)
    with pytest.raises(SystemExit) as exc:
        run_local.main(["--latency-profile", "optimized", *flags])
    assert exc.value.code == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_aggregator_wires_real_strategy_only_when_enabled(monkeypatch, enabled):
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

    from voice_agent import bot
    from voice_agent.processors.latency_turn_stop import CorrelatedTurnStopStrategy
    from voice_agent.services.cartesia_stt import CartesiaSTTService

    monkeypatch.setattr(bot.SETTINGS, "latency_correlated_turns", enabled)
    stt = CartesiaSTTService(api_key="test-offline")
    context = bot.OpenAILLMContext(messages=[{"role": "system", "content": "test"}], tools=[])
    pair = bot._create_context_aggregator(context, object(), stt=stt)
    stop = pair.user()._params.user_turn_strategies.stop
    assert len(stop) == 1
    expected = CorrelatedTurnStopStrategy if enabled else TurnAnalyzerUserTurnStopStrategy
    assert type(stop[0]) is expected


def test_info_exposes_effective_latency_without_secrets(monkeypatch):
    from voice_agent import app

    monkeypatch.setattr(app.SETTINGS, "latency_correlated_turns", True)
    monkeypatch.setattr(app.SETTINGS, "latency_parallel_startup", True)
    monkeypatch.setattr(app.SETTINGS, "tts_provider", "ai-local")
    config = app.info()["config"]["latency"]
    assert config["correlated_turns"] is True
    assert config["parallel_startup"] is False
    assert config["tts_buffer_ms"] is None


def test_explicit_baseline_overrides_profile_from_environment(monkeypatch):
    class ReachedBaseline(Exception):
        pass

    monkeypatch.setenv("VOICE_AGENT_RUNTIME_PROFILE", "mvp-core")
    monkeypatch.setattr(run_local, "_prepare_environment", lambda *_: None)

    def prepare_profile(_root, args):
        assert args.runtime_profile == "baseline"
        raise ReachedBaseline

    monkeypatch.setattr(run_local, "_prepare_runtime_profile", prepare_profile)
    with pytest.raises(ReachedBaseline):
        run_local.main(["--runtime-profile", "baseline", "--latency-profile", "optimized"])
