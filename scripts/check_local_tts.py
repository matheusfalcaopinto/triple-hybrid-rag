#!/usr/bin/env python3
"""Run a local ai-local TTS adapter smoke check and write captured PCM as WAV.

This script exercises only the local TTS adapter path. It does not use Twilio,
STT, LLMs, tunnels, provider selection, or application settings files.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import os
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_TEXT = "Ola, este e um teste local de voz para a demonstracao."


class SmokeError(RuntimeError):
    """Raised when the smoke check fails before producing valid audio."""


@dataclass(frozen=True, slots=True)
class SmokeConfig:
    base_url: str
    model: str
    output: Path
    text: str = DEFAULT_TEXT
    api_key: str = field(default="", repr=False)
    voice_mode: str = "auto"
    language: str = "pt"
    reference_audio: str = field(default="", repr=False)
    reference_text: str = field(default="", repr=False)
    instruct: str = field(default="", repr=False)
    timeout_seconds: float = 120.0

    def validate_static(self) -> list[str]:
        issues: list[str] = []
        if not self.base_url.strip():
            issues.append("--base-url is required")
        if not self.model.strip():
            issues.append("--model is required")
        if not self.text.strip():
            issues.append("--text must not be empty")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 600:
            issues.append("--timeout must be a finite number greater than zero and at most 600")
        if self.output.exists():
            issues.append(f"--output already exists: {self.output}")
        if self.reference_audio:
            path = Path(self.reference_audio).expanduser()
            if not path.is_file():
                issues.append(f"--reference-audio does not exist: {self.reference_audio}")
        return issues


@dataclass(frozen=True, slots=True)
class SmokeResult:
    model: str
    output: Path
    audio_bytes: int
    duration_seconds: float
    first_audio_ms: float | None
    sample_rate: int


def _collector_class() -> type[Any]:
    from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    class AudioCollector(FrameProcessor):
        def __init__(self) -> None:
            super().__init__(name="local-tts-smoke-collector")
            self.audio = bytearray()
            self.sample_rate: int | None = None
            self.num_channels: int | None = None
            self.mixed_rates: set[int] = set()
            self.errors: list[str] = []
            self.first_audio_time: float | None = None

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, ErrorFrame):
                self.errors.append(frame.error)
            elif isinstance(frame, TTSAudioRawFrame):
                if self.first_audio_time is None:
                    self.first_audio_time = time.monotonic()
                if self.sample_rate is not None and self.sample_rate != frame.sample_rate:
                    self.mixed_rates.add(frame.sample_rate)
                self.sample_rate = frame.sample_rate
                self.num_channels = frame.num_channels
                self.audio.extend(frame.audio)
            await self.push_frame(frame, direction)

    return AudioCollector


def _add_repo_src_to_path() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    src_text = str(src)
    with contextlib.suppress(ValueError):
        sys.path.remove(src_text)
    sys.path.insert(0, src_text)


def _build_service(config: SmokeConfig, injected_client: Any | None) -> Any:
    _add_repo_src_to_path()
    from voice_agent.services.local_tts import LocalTTSService
    from voice_agent.services.local_tts_config import LocalTTSConfig, resolve_local_tts_model

    spec = resolve_local_tts_model(config.model)
    adapter_config = LocalTTSConfig(
        base_url=config.base_url,
        model=spec.model_id if spec is not None else config.model,
        api_key=config.api_key,
        voice_mode=config.voice_mode,
        language=config.language,
        reference_audio=config.reference_audio,
        reference_text=config.reference_text,
        instruct=config.instruct,
        timeout_seconds=config.timeout_seconds,
    )
    issues = adapter_config.validate()
    if issues:
        raise SmokeError("; ".join(issues))
    kwargs: dict[str, Any] = {"config": adapter_config}
    if injected_client is not None:
        kwargs["http_client"] = injected_client
    return LocalTTSService(**kwargs)


async def run_smoke(config: SmokeConfig, *, injected_client: Any | None = None) -> SmokeResult:
    """Run synthesis through a minimal Pipecat pipeline and write a WAV on success."""
    issues = config.validate_static()
    if issues:
        raise SmokeError("; ".join(issues))

    from pipecat.frames.frames import EndFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    service = _build_service(config, injected_client)
    expected_sample_rate = int(service.config.sample_rate)
    service_errors: list[str] = []
    push_error_frame = service.push_error_frame

    async def record_service_error(error: Any) -> None:
        service_errors.append(str(getattr(error, "error", error)))
        await push_error_frame(error)

    service.push_error_frame = record_service_error
    collector = _collector_class()()
    task = PipelineTask(
        Pipeline([service, collector]),
        params=PipelineParams(audio_out_sample_rate=expected_sample_rate),
    )

    started = time.monotonic()
    try:
        await task.queue_frames([TTSSpeakFrame(config.text, append_to_context=False), EndFrame()])
        await asyncio.wait_for(
            PipelineRunner(handle_sigint=False).run(task),
            timeout=config.timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise SmokeError(f"local TTS smoke timed out after {config.timeout_seconds:.1f}s") from exc
    finally:
        with contextlib.suppress(Exception):
            await task.cleanup()
        with contextlib.suppress(Exception):
            await service.cleanup()

    errors = [*collector.errors, *service_errors]
    if errors:
        raise SmokeError("; ".join(errors))
    if not collector.audio:
        raise SmokeError("local TTS produced zero audio")
    if collector.sample_rate is None or collector.num_channels is None:
        raise SmokeError("local TTS audio frame metadata was missing")
    if collector.num_channels != 1:
        raise SmokeError(f"local TTS expected mono audio, got {collector.num_channels} channels")
    if collector.mixed_rates:
        rates = ", ".join(
            str(rate) for rate in sorted({collector.sample_rate, *collector.mixed_rates})
        )
        raise SmokeError(f"local TTS produced mixed sample rates: {rates}")
    if collector.sample_rate != expected_sample_rate:
        raise SmokeError(
            f"local TTS expected {expected_sample_rate} Hz audio, got {collector.sample_rate} Hz"
        )
    if len(collector.audio) % 2:
        raise SmokeError("local TTS produced truncated 16-bit PCM audio")

    try:
        config.output.parent.mkdir(parents=True, exist_ok=True)
        with config.output.open("xb") as handle:
            with wave.open(handle, "wb") as wav:
                wav.setnchannels(collector.num_channels)
                wav.setsampwidth(2)
                wav.setframerate(collector.sample_rate)
                wav.writeframes(bytes(collector.audio))
    except OSError as exc:
        raise SmokeError(f"could not write output WAV: {exc.strerror or exc}") from exc

    first_audio_ms = None
    if collector.first_audio_time is not None:
        first_audio_ms = round((collector.first_audio_time - started) * 1000, 1)
    duration_seconds = len(collector.audio) / (collector.sample_rate * collector.num_channels * 2)
    service_config = getattr(service, "config", None)
    service_spec = getattr(service_config, "spec", None)
    return SmokeResult(
        model=getattr(service_spec, "model_id", getattr(service, "model_id", config.model)),
        output=config.output,
        audio_bytes=len(collector.audio),
        duration_seconds=duration_seconds,
        first_audio_ms=first_audio_ms,
        sample_rate=collector.sample_rate,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Smoke-test a local ai-local TTS model through the Pipecat adapter; "
            "no Twilio, STT, LLM, or provider selection is used."
        ),
        epilog="No root .env is read; no Twilio, STT, LLM, or provider selection is used.",
    )
    parser.add_argument("--model", required=True, help="Local TTS model alias or model id.")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination WAV path. The file must not already exist.",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="ai-local /v1 base URL.")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Text to synthesize.")
    parser.add_argument(
        "--voice-mode",
        default="auto",
        choices=("auto", "clone", "design"),
        help="Voice mode sent to ai-local.",
    )
    parser.add_argument("--reference-audio", default="", help="Local reference-audio file.")
    parser.add_argument("--reference-text", default="", help="Reference transcript text.")
    parser.add_argument("--instruct", default="", help="Voice design instruction.")
    parser.add_argument("--language", default="pt", help="Voice language hint.")
    parser.add_argument(
        "--api-key-env",
        default="LOCAL_TTS_API_KEY",
        help="Environment variable containing an optional local ai-local bearer token.",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="End-to-end timeout seconds.")
    return parser


def _configure_cli_logging() -> None:
    import logging

    logging.basicConfig(level=logging.WARNING)
    with contextlib.suppress(Exception):
        from loguru import logger as loguru_logger

        loguru_logger.remove()
        loguru_logger.add(sys.stderr, level="WARNING")


async def _async_main(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    config = SmokeConfig(
        base_url=args.base_url,
        model=args.model,
        output=args.output,
        text=args.text,
        api_key=os.environ.get(args.api_key_env, ""),
        voice_mode=args.voice_mode,
        language=args.language,
        reference_audio=args.reference_audio,
        reference_text=args.reference_text,
        instruct=args.instruct,
        timeout_seconds=args.timeout,
    )
    issues = config.validate_static()
    if issues:
        print(f"local TTS smoke failed: {'; '.join(issues)}", file=sys.stderr)
        return 2
    _configure_cli_logging()
    try:
        result = await run_smoke(config)
    except SmokeError as exc:
        print(f"local TTS smoke failed: {exc}", file=sys.stderr)
        return 2

    first_audio = "unavailable" if result.first_audio_ms is None else f"{result.first_audio_ms}ms"
    print("local TTS smoke passed")
    print(f"model={result.model}")
    print(f"output={result.output}")
    print(f"sample_rate={result.sample_rate}")
    print(f"duration_seconds={result.duration_seconds:.3f}")
    print(f"first_audio={first_audio}")
    print(f"audio_bytes={result.audio_bytes}")
    print("scope=no Twilio, STT, LLM, or provider selection was used")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_async_main(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
