"""Provider selection must retain the isolated demo and default launch contracts."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError
from test_demo_config import (  # pyright: ignore[reportImplicitRelativeImport]
    REPO_ROOT,
    _checker_audit_pythonpath,
    _mini_runtime_repo,
    _tree_snapshot,
    _valid_demo_env,
)

from voice_agent.config import Settings


def test_default_tts_provider_remains_cartesia() -> None:
    # Pydantic's generated alias signature omits BaseSettings' runtime _env_file option.
    settings_factory = cast(Any, Settings)
    assert settings_factory(_env_file=None).tts_provider == "cartesia"


def test_unsupported_tts_provider_fails_settings_validation() -> None:
    settings_factory = cast(Any, Settings)
    with pytest.raises(ValidationError, match="TTS_PROVIDER"):
        settings_factory(TTS_PROVIDER="typo", _env_file=None)


def test_pure_tts_config_import_does_not_load_application_settings(tmp_path: Path) -> None:
    code = """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name in {'voice_agent.config', 'voice_agent.services.evolution_client'}:
        raise RuntimeError('unrelated settings/provider import')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import voice_agent.services.local_tts_config
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO_ROOT / "src")},
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("model", "extra", "expected_code", "expected_text"),
    [
        ("omnivoice", "", 0, "offline configuration valid; live services unverified."),
        ("voxcpm2", "", 0, "offline configuration valid; live services unverified."),
        ("", "", 2, "LOCAL_TTS_MODEL"),
        ("fish-s2-pro", "LOCAL_TTS_VOICE_MODE=clone", 2, "LOCAL_TTS_REFERENCE_AUDIO"),
        ("qwen3-tts-0.6b-base", "LOCAL_TTS_VOICE_MODE=clone", 2, "LOCAL_TTS_REFERENCE_AUDIO"),
        ("omnivoice", "LOCAL_TTS_BASE_URL=ftp://localhost", 2, "LOCAL_TTS_BASE_URL"),
        ("omnivoice", "CARTESIA_API_KEY=", 2, "CARTESIA_API_KEY"),
        ("omnivoice", "CARTESIA_STT_MODEL=", 2, "CARTESIA_STT_MODEL"),
    ],
)
def test_local_demo_checker_is_offline_redacted_and_provider_specific(
    tmp_path: Path, model: str, extra: str, expected_code: int, expected_text: str,
) -> None:
    repo = _mini_runtime_repo(tmp_path)
    services = repo / "src/voice_agent/services"
    services.mkdir()
    source = REPO_ROOT / "src/voice_agent/services/local_tts_config.py"
    if source.exists():
        shutil.copy2(source, services / source.name)
    (services / "__init__.py").touch()
    profile = _valid_demo_env(
        tmp_path / "demo.env.local",
        extra="\n".join([
            "TTS_PROVIDER=ai-local", f"LOCAL_TTS_MODEL={model}",
            "LOCAL_TTS_BASE_URL=http://127.0.0.1:8000/v1",
            "LOCAL_TTS_API_KEY=secret-local-token-do-not-log",
            "CARTESIA_VOICE_ID=", "CARTESIA_TTS_MODEL=", extra,
        ]),
    )
    pythonpath = _checker_audit_pythonpath(tmp_path, repo)
    before = _tree_snapshot(repo)
    profile_before = profile.read_bytes()
    result = subprocess.run(
        [sys.executable, str(repo / "scripts/run_local.py"), "--demo-env", str(profile),
         "--check-config"],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": pythonpath},
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    assert result.returncode == expected_code, result.stdout
    assert expected_text in result.stdout
    assert "secret-local-token-do-not-log" not in result.stdout
    assert "root-canary" not in result.stdout
    assert "checker import blocked" not in result.stdout
    assert "checker network blocked" not in result.stdout
    assert "CARTESIA_VOICE_ID" not in result.stdout
    assert "CARTESIA_TTS_MODEL" not in result.stdout
    assert _tree_snapshot(repo) == before
    assert profile.read_bytes() == profile_before


@pytest.mark.asyncio
async def test_pipeline_selects_local_tts_without_constructing_cartesia_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_demo_audio import (  # pyright: ignore[reportImplicitRelativeImport]
        _FakeTransport,
        _install_inert_pipeline_dependencies,
    )

    import voice_agent.bot as bot
    from voice_agent.services.local_tts import LocalTTSService
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline_dependencies(monkeypatch, bot)
    monkeypatch.setattr(bot.SETTINGS, "tts_provider", "ai-local")
    monkeypatch.setattr(bot.SETTINGS, "local_tts_model", "omnivoice")

    def forbidden_cartesia(**kwargs: Any) -> None:
        pytest.fail("Local TTS path constructed Cartesia TTS")

    monkeypatch.setattr(bot, "CartesiaTTSService", forbidden_cartesia)
    session = ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(),
        call_sid="CA-LOCAL-TTS",
    )
    task, _, _ = await bot.create_bot_pipeline(
        _FakeTransport(), caller_phone="", call_sid="CA-LOCAL-TTS", tools=[],
        tool_handlers={}, enable_prefetch=False,
        execution_session=session,
    )
    def flatten(processor: Any) -> list[Any]:
        children = getattr(processor, "processors", None)
        if not children:
            return [processor]
        flattened: list[Any] = []
        for child in children:
            flattened.extend(flatten(child))
        return flattened

    processors = flatten(task._pipeline)
    local_services = [
        processor for processor in processors if isinstance(processor, LocalTTSService)
    ]
    assert len(local_services) == 1
    await task.cleanup()
    await local_services[0].cleanup()
    session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "rate", "mode"),
    [
        ("omnivoice", 24000, "auto"),
        ("fish-s2-pro", 44100, "clone"),
        ("voxcpm2", 48000, "auto"),
        ("qwen3-tts-0.6b-base", 24000, "clone"),
    ],
)
async def test_local_tts_in_assembled_pipeline_reaches_twilio_and_two_sided_recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str, rate: int, mode: str,
) -> None:
    import base64
    import json
    import wave

    import httpx
    from pipecat.audio.utils import create_stream_resampler, pcm_to_ulaw
    from pipecat.frames.frames import (
        EndFrame,
        Frame,
        InputAudioRawFrame,
        TTSAudioRawFrame,
        TTSSpeakFrame,
    )
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.serializers.twilio import TwilioFrameSerializer
    from test_demo_audio import (  # pyright: ignore[reportImplicitRelativeImport]
        _FakeTransport,
        _install_inert_pipeline_dependencies,
        _pcm_tone,
    )

    import voice_agent.bot as bot
    import voice_agent.services.local_tts as local_tts
    from voice_agent.services.local_tts_config import resolve_local_tts_model
    from voice_agent.services.recording import RecordingService
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    _install_inert_pipeline_dependencies(monkeypatch, bot)
    reference = tmp_path / "synthetic-reference.wav"
    with wave.open(str(reference), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(_pcm_tone(16000, frequency=330, frames=1600))
    for key, value in {
        "tts_provider": "ai-local", "local_tts_model": model,
        "local_tts_base_url": "http://gateway.invalid/v1",
        "local_tts_voice_mode": mode,
        "local_tts_reference_audio": str(reference) if mode == "clone" else "",
        "local_tts_reference_text": "synthetic reference" if mode == "clone" else "",
        "recording_sample_rate": 16000, "recording_path": str(tmp_path),
        "recording_format": "wav", "recording_include_bot_audio": True,
    }.items():
        monkeypatch.setattr(bot.SETTINGS, key, value)
    spec = resolve_local_tts_model(model)
    assert spec is not None
    native_audio = _pcm_tone(rate, frequency=880, frames=rate // 5)
    payloads = [
        {"type": "audio.speech.start", "stream_version": 2, "model": spec.model_id,
         "sample_rate": rate, "channels": 1, "encoding": "pcm_s16le",
         "streaming_mode": "sentence" if model == "omnivoice" else "native"},
        {"type": "audio.speech.chunk", "stream_version": 2, "sequence": 0,
         "sample_offset": 0, "sample_count": len(native_audio) // 2,
         "byte_count": len(native_audio),
         "audio_base64": base64.b64encode(native_audio).decode()},
        {"type": "audio.speech.done", "stream_version": 2, "chunks": 1,
         "sample_count": len(native_audio) // 2},
    ]
    body = "".join(f"event: {p['type']}\ndata: {json.dumps(p)}\n\n" for p in payloads)
    serializer = TwilioFrameSerializer(
        stream_sid="MS-LOCAL-TTS", params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
    )
    media: list[bytes] = []

    class SerializedOutput(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                assert frame.sample_rate == rate
                wire = await serializer.serialize(frame)
                if wire is not None:  # Initial chunks may fill the resampler's filter buffer.
                    message = json.loads(wire)
                    assert message["event"] == "media"
                    media.append(base64.b64decode(message["media"]["payload"]))
            await self.push_frame(frame, direction)

    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=body,
        ),
    )) as client:
        service_type = local_tts.LocalTTSService
        def build_service(
            cls: type[local_tts.LocalTTSService], settings: Settings,
        ) -> local_tts.LocalTTSService:
            return cls(local_tts.local_tts_config_from_settings(settings), http_client=client)

        monkeypatch.setattr(
            service_type, "from_settings",
            classmethod(build_service),
        )
        session = ToolExecutionSession.from_runtime_context(
            ToolRuntimeContext(), call_sid="CA-LOCAL-ASSEMBLED",
        )
        try:
            task, buffer, _ = await bot.create_bot_pipeline(
                _FakeTransport(output_processor=SerializedOutput()),
                caller_phone="", call_sid="CA-LOCAL-ASSEMBLED", tools=[], tool_handlers={},
                execution_session=session, enable_prefetch=False,
            )
            assert buffer is not None
            caller = _pcm_tone(16000, frequency=440, frames=3200)
            await task.queue_frames([
                InputAudioRawFrame(caller, 16000, 1), TTSSpeakFrame("Synthetic test."), EndFrame(),
            ])
            await PipelineRunner(handle_sigint=False).run(task)
            capture = getattr(buffer, bot.FINAL_AUDIO_CAPTURE_ATTR).captured_audio
            assert capture is not None
            assert capture.user_audio_data[:len(caller)] == caller
            assert any(capture.bot_audio_data)
            assert capture.audio_data != capture.user_audio_data
            saved = await RecordingService().save_captured_recording(
                capture, "CA-LOCAL-ASSEMBLED",
            )
        finally:
            session.close()
        assert not client.is_closed
    # The upstream stream resampler retains a filter tail; compare its real wire
    # contract, not a whole-file resampler's ideal 200 ms length. End-of-utterance
    # audio quality and tail handling still need live transport qualification.
    expected_wire = await pcm_to_ulaw(native_audio, rate, 8000, create_stream_resampler())
    assert expected_wire and any(byte != 255 for byte in expected_wire)
    assert b"".join(media) == expected_wire
    assert saved is not None
    with wave.open(saved, "rb") as saved_wav:
        assert (
            saved_wav.getframerate(), saved_wav.getnchannels(), saved_wav.getsampwidth(),
        ) == (16000, 1, 2)
        assert saved_wav.readframes(saved_wav.getnframes()) == capture.audio_data


@pytest.mark.parametrize("valid", [True, False])
def test_runtime_readiness_selects_local_voice_requirements(
    monkeypatch: pytest.MonkeyPatch, valid: bool,
) -> None:
    import json

    import voice_agent.app as app

    for key, value in {
        "tts_provider": "ai-local", "local_tts_model": "omnivoice" if valid else "",
        "legacy_twilio_runtime_enabled": True, "app_public_domain": "voice.example",
        "twilio_account_sid": "ACfixture", "twilio_auth_token": "token-secret",
        "twilio_phone_number": "+12025550123", "openai_api_key": "llm-secret",
        "cartesia_api_key": "stt-secret", "cartesia_voice_id": "", "cartesia_tts_model": "",
        "local_tts_api_key": "local-secret", "supabase_url": "https://fixture.invalid",
        "supabase_service_role_key": "db-secret",
    }.items():
        monkeypatch.setattr(app.SETTINGS, key, value)
    info = app.info()
    assert info["config"]["manual_twilio_ready"] is valid
    assert info["config"]["tts_provider"] == "ai-local"
    assert info["config"]["tts_model"] == ("omnivoice" if valid else "")
    assert "secret" not in json.dumps(info)
    ready = app.ready()
    assert ready.status_code == (200 if valid else 503)
    assert "cartesia_voice_id_missing" not in bytes(ready.body).decode()
    assert "secret" not in bytes(ready.body).decode()
