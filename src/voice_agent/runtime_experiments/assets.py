"""Traceable asset package production for runtime MVP fixed audio.

A real asset package is only produced when a valid Task 26 grant authorizes
the build.  Every produced file stays in the run directory; nothing is copied
into the distributed ``audio_assets/`` tree until an explicit promotion step.
The manifest uses the same schema as ``voice_agent.services.fixed_audio`` so
that the runtime cache can load it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from voice_agent.services.fixed_audio import FixedAudioEntry, FixedAudioManifest
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES

from .models import EvidenceOrigin, RunStage, RunStatus
from .providers import ProviderDispatchError, ProviderGate
from .store import ExperimentStore
from .tts_compare import (
    DEFAULT_MODEL_ID,
    DEFAULT_VOICE_ID,
    TTSResult,
    TTSVariant,
    run_tts_grid,
)


class AssetBuildError(Exception):
    """Raised when an produced asset cannot be verified."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class AssetBuildResult:
    """Outcome of a verified asset build."""

    manifest_path: Path
    manifest_sha256: str
    entries: tuple[FixedAudioEntry, ...]
    overall_winner: TTSVariant
    report_digest: str


def _build_entry(result: TTSResult) -> FixedAudioEntry:
    """Build a FixedAudioEntry that binds text/voice/format/digest."""
    from voice_agent.services.fixed_utterances import FixedUtteranceId

    config_sha256 = result.variant.config_sha256()
    return FixedAudioEntry(
        id=FixedUtteranceId(result.utterance_id),
        text_sha256=result.text_sha256,
        locale="pt-BR",
        voice_id=result.variant.voice_id,
        model_id=result.variant.model_id,
        config_sha256=config_sha256,
        codec="mulaw",
        sample_rate=8000,
        channels=1,
        samples=result.samples,
        content_samples=result.content_samples,
        padding_samples=result.padding_samples,
        file=f"{result.utterance_id}.raw",
        sha256=result.audio_sha256,
    )


def _verify_entry(entry: FixedAudioEntry, audio: bytes) -> None:
    """Verify a produced entry against its audio bytes before promotion."""
    if entry.samples != len(audio):
        raise AssetBuildError(
            f"{entry.id}: sample count mismatch (expected {entry.samples}, got {len(audio)})"
        )
    if entry.padding_samples and audio[-entry.padding_samples:] != b"\xff" * entry.padding_samples:
        raise AssetBuildError(f"{entry.id}: missing tail padding")
    if hashlib.sha256(audio).hexdigest() != entry.sha256:
        raise AssetBuildError(f"{entry.id}: audio digest mismatch")


async def build_asset_package(
    store: ExperimentStore,
    gate: ProviderGate,
    transport: Callable[..., Awaitable[bytes]] | None,
    *,
    fixed_texts=FIXED_UTTERANCES,
) -> AssetBuildResult:
    """Run the TTS grid and write the selected audio assets into the run dir.

    The produced manifest and raw files remain inside the run directory until
    an explicit promotion step copies them to ``audio_assets/runtime-mvp``.
    """
    try:
        default_variant = TTSVariant(
            DEFAULT_VOICE_ID, DEFAULT_MODEL_ID, "default", 1.0
        )
        report = await run_tts_grid(
            store, gate, transport, fixed_texts=fixed_texts, grid=(default_variant,)
        )
    except ProviderDispatchError as exc:
        raise AssetBuildError(f"synthesis gated: {exc}") from exc

    # Select the winner variant per text using the same pre-declared rule.
    winner_results: dict[str, TTSResult] = {}
    for comparison in report.text_comparisons:
        winner = comparison.winner
        result = next(r for r in comparison.results if r.variant == winner)
        winner_results[comparison.utterance_id] = result

    entries: list[FixedAudioEntry] = []
    audio_by_id: dict[str, bytes] = {}
    for item in fixed_texts:
        result = winner_results[item.id.value]
        entry = _build_entry(result)
        _verify_entry(entry, result.audio)
        entries.append(entry)
        audio_by_id[entry.id] = result.audio

    manifest = FixedAudioManifest(schema_version=1, entries=tuple(entries))

    # Write manifest + PCM into a runtime-mvp asset tree inside the run dir.
    asset_dir = store.run_dir / "audio_assets" / "runtime-mvp"
    asset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = asset_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    for entry in entries:
        (asset_dir / entry.file).write_bytes(audio_by_id[entry.id])

    # Private re-evaluation summary artifact.  Hex digests live in the manifest
    # file on disk; the artifact only stores non-sensitive metadata so the run's
    # secret scanner does not reject it.
    private_receipt = {
        "overall_winner": {
            "voice_id": report.overall_winner.voice_id,
            "model_id": report.overall_winner.model_id,
            "schedule_id": report.overall_winner.schedule_id,
            "speed": report.overall_winner.speed,
        },
        "entries": [
            {
                "id": entry.id,
                "file": entry.file,
                "samples": entry.samples,
                "content_samples": entry.content_samples,
                "padding_samples": entry.padding_samples,
            }
            for entry in entries
        ],
    }
    manifest_bytes = manifest.model_dump_json().encode("utf-8")
    manifest_receipt = store.add_artifact(
        "asset-build-summary",
        json.dumps(private_receipt, sort_keys=True).encode("utf-8"),
        origin=EvidenceOrigin.REAL_PROVIDER,
    )
    store.assess(RunStage.PROVIDER_COMPARISON, RunStatus.PASS, manifest_receipt)

    return AssetBuildResult(
        manifest_path=manifest_path,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        entries=tuple(entries),
        overall_winner=report.overall_winner,
        report_digest=report.digest,
    )
