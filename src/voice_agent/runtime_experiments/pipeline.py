"""Composed MVP pipeline factory with an explicit boundary-doubles registry.

This module builds the real candidate graph (FixedSpeechDispatcher/Emitter,
recovery/admission, idle drain/ACK, epoch-clear sentinel, 12-tool allowlist,
``prompts/runtime_mvp_core.md`` preset) while substituting only the declared
boundaries: STT/LLM/TTS providers and data/network destinations are replaced
by inert doubles.  No real provider, phone, CRM, or backend call is made.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.services.openai.llm import OpenAILLMService

# The doubles themselves are defined in the existing test harness.  They are
# imported here so the factory can expose them in its registry.  At test time
# ``PYTHONPATH`` includes ``tests/``; these imports fail outside that context,
# which is intentional because the composed pipeline is a test artifact.
from runtime_turn_pipeline_providers import (
    ChatStream,
    InertTransport,
    OfflineSocketFactory,
)
from runtime_turn_pipeline_support import RuntimePipelineHarness, build_runtime_pipeline
from runtime_turn_pipeline_twilio import InertInputObservedOutputTransport, InertTwilioPeer

from voice_agent.call_lifecycle import CallTerminationHandle
from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.runtime_mvp_session import RuntimeMvpSession
from voice_agent.services.fixed_audio import (
    FixedAudioCache,
    FixedAudioEntry,
    FixedAudioManifest,
    FixedVoiceIdentity,
)
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES
from voice_agent.tools._execution import ToolExecutionSession


@dataclass(frozen=True, slots=True)
class BoundaryDoubles:
    """Declared substitutes for provider and network boundaries."""

    stt_socket_factory: OfflineSocketFactory
    tts_socket_factory: OfflineSocketFactory
    llm_completion_factory: Callable[[Any], Awaitable[Any]]
    twilio_peer: InertTwilioPeer | None
    fixed_audio_cache: FixedAudioCache | None
    fixed_voice_identity: FixedVoiceIdentity | None


@dataclass(frozen=True, slots=True)
class ComposedPipelineHarness:
    """Result of building the composed graph."""

    task: PipelineTask
    transport: InertTransport | InertInputObservedOutputTransport
    execution: ToolExecutionSession
    session: RuntimeMvpSession | None
    coordinator: CallContinuationCoordinator
    pipeline: Pipeline
    llm_contexts: list[str]
    twilio_peer: InertTwilioPeer | None
    boundary_doubles: BoundaryDoubles
    inner: RuntimePipelineHarness

    @property
    def is_candidate(self) -> bool:
        return self.session is not None

    def close(self) -> None:
        self.inner.close()


@dataclass(frozen=True, slots=True)
class _FixedAudioFixture:
    """Synthetic fixed-utterance cache fixture for composed runs."""

    root: Path
    audio: bytes = b"\x90" * 160 + b"\xff" * 3

    def cache(self) -> FixedAudioCache:
        self._write()
        return FixedAudioCache(self.root, "audio_assets/runtime-mvp/manifest.json")

    def identity(self) -> FixedVoiceIdentity:
        return FixedVoiceIdentity("selected-voice", "selected-model", "a" * 64)

    def _write(self) -> None:
        asset_dir = self.root / "audio_assets" / "runtime-mvp"
        asset_dir.mkdir(parents=True, exist_ok=True)
        audio = self.audio
        padding = 3
        content_samples = len(audio) - padding
        entries = tuple(
            FixedAudioEntry(
                id=item.id,
                text_sha256=sha256(item.text.encode("utf-8")).hexdigest(),
                locale="pt-BR",
                voice_id="selected-voice",
                model_id="selected-model",
                config_sha256="a" * 64,
                codec="mulaw",
                sample_rate=8000,
                channels=1,
                samples=len(audio),
                content_samples=content_samples,
                padding_samples=padding,
                file=f"{item.id}.raw",
                sha256=sha256(audio).hexdigest(),
            )
            for item in FIXED_UTTERANCES
        )
        manifest = FixedAudioManifest(schema_version=1, entries=entries)
        (asset_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        for entry in entries:
            (asset_dir / entry.file).write_bytes(audio)


async def _default_llm_completion_factory(context: Any) -> Any:
    """Default inert LLM completion that just echoes a deterministic phrase."""
    return ChatStream("Resposta padrão do teste composto.")


async def build_composed_mvp_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    profile: str,
    tmp_path: Path,
    transcript_texts: Sequence[str] = (),
    acknowledgements: Sequence[bool] = (),
    tts_chunk_hook: Callable[[str, str, int], Awaitable[None]] | None = None,
    tts_fail: bool = False,
    termination_handle: CallTerminationHandle | None = None,
    llm_completion_factory: Callable[[Any], Awaitable[Any]] | None = None,
) -> ComposedPipelineHarness:
    """Build the real composed graph with all declared boundaries doubled.

    ``profile`` must be ``"baseline"`` or ``"mvp-core"``.  The same factory
    produces both graphs; candidate selection is performed by passing
    ``profile="mvp-core"`` and is reflected in the actual pipeline components,
    not a flag echo.
    """
    if profile not in {"baseline", "mvp-core"}:
        raise ValueError(f"unsupported profile: {profile}")

    from voice_agent import runtime_mvp_pipeline as runtime_mvp_pipeline_module

    fixed_audio_fixture: _FixedAudioFixture | None = None
    if profile == "mvp-core":
        fixed_audio_fixture = _FixedAudioFixture(tmp_path)
        monkeypatch.setattr(
            runtime_mvp_pipeline_module,
            "_build_fixed_audio_cache",
            fixed_audio_fixture.cache,
        )
        monkeypatch.setattr(
            runtime_mvp_pipeline_module,
            "_build_fixed_voice_identity",
            fixed_audio_fixture.identity,
        )

    harness = await build_runtime_pipeline(
        monkeypatch,
        profile=profile,
        transcript_texts=transcript_texts,
        acknowledgements=acknowledgements,
        call_events_dir=tmp_path / "call_events",
        termination_handle=termination_handle,
        tts_chunk_hook=tts_chunk_hook,
        tts_fail=tts_fail,
    )

    if llm_completion_factory is not None:
        monkeypatch.setattr(OpenAILLMService, "get_chat_completions", llm_completion_factory)

    boundary_doubles = BoundaryDoubles(
        stt_socket_factory=harness.sockets,
        tts_socket_factory=harness.sockets,
        llm_completion_factory=llm_completion_factory or _default_llm_completion_factory,
        twilio_peer=harness.twilio_peer,
        fixed_audio_cache=fixed_audio_fixture.cache() if fixed_audio_fixture else None,
        fixed_voice_identity=fixed_audio_fixture.identity() if fixed_audio_fixture else None,
    )

    return ComposedPipelineHarness(
        task=harness.task,
        transport=harness.transport,
        execution=harness.execution,
        session=harness.session,
        coordinator=harness.coordinator,
        pipeline=harness.pipeline,
        llm_contexts=harness.llm_contexts,
        twilio_peer=harness.twilio_peer,
        boundary_doubles=boundary_doubles,
        inner=harness,
    )
