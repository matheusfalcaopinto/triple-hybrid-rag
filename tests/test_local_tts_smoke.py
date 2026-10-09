"""Offline tests for the local TTS smoke-check CLI."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts/check_local_tts.py"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("check_local_tts", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pcm_sine(*, sample_rate: int = 24000, seconds: float = 0.08) -> bytes:
    samples = int(sample_rate * seconds)
    values = []
    for index in range(samples):
        value = int(12000 * math.sin(2 * math.pi * 440 * index / sample_rate))
        values.append(struct.pack("<h", value))
    return b"".join(values)


def _sse_response(audio: bytes, *, sample_rate: int = 24000) -> httpx.Response:
    encoded = base64.b64encode(audio).decode("ascii")
    sample_count = len(audio) // 2
    body = "\n".join(
        [
            "event: audio.speech.start",
            (
                'data: {"type": "audio.speech.start", '
                '"stream_version": 2, "model": "k2-fsa/OmniVoice", '
                f'"sample_rate": {sample_rate}, "channels": 1, '
                '"encoding": "pcm_s16le", "streaming_mode": "sentence"}'
            ),
            "",
            "event: audio.speech.chunk",
            (
                'data: {"type": "audio.speech.chunk", "sequence": 0, '
                f'"stream_version": 2, "sample_offset": 0, "sample_count": {sample_count}, '
                f'"byte_count": {len(audio)}, "audio_base64": "{encoded}"}}'
            ),
            "",
            "event: audio.speech.done",
            (
                'data: {"type": "audio.speech.done", "stream_version": 2, '
                f'"chunks": 1, "sample_count": {sample_count}}}'
            ),
            "",
            "",
        ]
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=body.encode("utf-8"),
    )


def test_help_is_offline_and_does_not_import_pipecat() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0, result.stdout
    assert "no Twilio, STT, LLM, or provider selection is used" in result.stdout
    assert "ᓚᘏᗢ" not in result.stdout


def test_cli_rejects_existing_output_before_adapter_import(tmp_path: Path) -> None:
    output = tmp_path / "existing.wav"
    output.write_bytes(b"keep-me")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--model", "omnivoice", "--output", str(output)],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "already exists" in result.stdout
    assert output.read_bytes() == b"keep-me"
    assert "ᓚᘏᗢ" not in result.stdout


def test_cli_rejects_nonfinite_timeout_before_adapter_import(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model",
            "omnivoice",
            "--output",
            str(tmp_path / "out.wav"),
            "--timeout",
            "nan",
        ],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "--timeout must be a finite number greater than zero" in result.stdout
    assert "Traceback" not in result.stdout
    assert "ᓚᘏᗢ" not in result.stdout


def test_cli_failure_hides_utterance_text_and_keeps_error_visible(tmp_path: Path) -> None:
    output = tmp_path / "quiet.wav"
    secret_text = "SECRET_UTTERANCE_MARKER_SHOULD_NOT_APPEAR"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model",
            "omnivoice",
            "--output",
            str(output),
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--text",
            secret_text,
            "--timeout",
            "1",
        ],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "local TTS smoke failed" in result.stdout
    assert secret_text not in result.stdout
    assert "Generating TTS" not in result.stdout
    assert "Traceback" not in result.stdout
    assert not output.exists()


@pytest.mark.asyncio
async def test_smoke_runs_actual_local_tts_service_pipeline_and_writes_wav(
    tmp_path: Path,
) -> None:
    module = _load_script_module()
    output = tmp_path / "omnivoice.wav"
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _sse_response(_pcm_sine())

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://local.test/v1",
    ) as client:
        result = await module.run_smoke(
            module.SmokeConfig(
                base_url="http://local.test/v1",
                model="omnivoice",
                output=output,
                text="Teste local.",
                timeout_seconds=5.0,
            ),
            injected_client=client,
        )

    assert output.is_file()
    assert result.model == "k2-fsa/OmniVoice"
    assert result.audio_bytes > 0
    assert result.first_audio_ms is not None
    assert requests and requests[0].url.path == "/v1/audio/speech"
    payload = json.loads(requests[0].read())
    assert payload["model"] == "k2-fsa/OmniVoice"
    assert payload["input"] == "Teste local."
    assert payload["voice"] == {"mode": "auto", "language": "pt"}
    assert "twilio" not in json.dumps(payload).lower()

    with wave.open(str(output), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 24000
        assert wav.getnframes() > 0


@pytest.mark.asyncio
async def test_smoke_failure_returns_nonzero_and_leaves_no_wav(tmp_path: Path) -> None:
    module = _load_script_module()
    output = tmp_path / "failed.wav"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, content=b"not ready")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://local.test/v1",
    ) as client:
        with pytest.raises(module.SmokeError, match="ai-local TTS stream failed"):
            await module.run_smoke(
                module.SmokeConfig(
                    base_url="http://local.test/v1",
                    model="omnivoice",
                    output=output,
                    text="Teste local.",
                    timeout_seconds=5.0,
                ),
                injected_client=client,
            )

    assert not output.exists()


@pytest.mark.asyncio
async def test_immediate_http_failure_does_not_wait_for_synthesis_deadline(tmp_path: Path) -> None:
    # Warm imports before measuring lifecycle completion, not interpreter startup.
    from pipecat.pipeline.runner import PipelineRunner

    assert PipelineRunner is not None
    module = _load_script_module()
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(503, content=b"not ready"),
    )) as client:
        started = asyncio.get_running_loop().time()
        with pytest.raises(module.SmokeError, match="ai-local TTS stream failed"):
            await module.run_smoke(
                module.SmokeConfig(
                    base_url="http://gateway.test/v1", model="omnivoice",
                    output=tmp_path / "failed.wav", timeout_seconds=3.0,
                ),
                injected_client=client,
            )
        assert asyncio.get_running_loop().time() - started < 1.5
    assert not (tmp_path / "failed.wav").exists()


@pytest.mark.asyncio
async def test_output_write_failure_is_reported_without_traceback(tmp_path: Path) -> None:
    module = _load_script_module()
    output = tmp_path / "parent-is-file" / "out.wav"
    output.parent.write_text("not a directory", encoding="utf-8")

    async def handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(_pcm_sine())

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://local.test/v1",
    ) as client:
        with pytest.raises(module.SmokeError, match="could not write output WAV"):
            await module.run_smoke(
                module.SmokeConfig(
                    base_url="http://local.test/v1",
                    model="omnivoice",
                    output=output,
                    text="Teste local.",
                    timeout_seconds=5.0,
                ),
                injected_client=client,
            )

    assert not output.exists()


@pytest.mark.asyncio
async def test_partial_audio_then_error_is_not_written(tmp_path: Path) -> None:
    module = _load_script_module()
    output = tmp_path / "partial.wav"
    audio = _pcm_sine()
    encoded = base64.b64encode(audio).decode("ascii")
    sample_count = len(audio) // 2
    body = "\n".join(
        [
            "event: audio.speech.start",
            (
                'data: {"type": "audio.speech.start", "stream_version": 2, '
                '"model": "k2-fsa/OmniVoice", "sample_rate": 24000, "channels": 1, '
                '"encoding": "pcm_s16le", "streaming_mode": "sentence"}'
            ),
            "",
            "event: audio.speech.chunk",
            (
                'data: {"type": "audio.speech.chunk", "stream_version": 2, "sequence": 0, '
                f'"sample_offset": 0, "sample_count": {sample_count}, '
                f'"byte_count": {len(audio)}, "audio_base64": "{encoded}"}}'
            ),
            "",
            "event: audio.speech.error",
            'data: {"type": "audio.speech.error", "stream_version": 2}',
            "",
            "",
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body.encode("utf-8"),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://local.test/v1",
    ) as client:
        with pytest.raises(module.SmokeError, match="ai-local TTS stream failed"):
            await module.run_smoke(
                module.SmokeConfig(
                    base_url="http://local.test/v1",
                    model="omnivoice",
                    output=output,
                    text="Teste local.",
                    timeout_seconds=5.0,
                ),
                injected_client=client,
            )

    assert not output.exists()
