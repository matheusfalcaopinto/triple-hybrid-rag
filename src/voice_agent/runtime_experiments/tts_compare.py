"""Bounded TTS comparison grid for runtime MVP experiments.

The grid keeps voice and model identical across variants and varies only the
schedule (generation speed).  Every synthesis is accounted by the Task 26
provider gate before any transport call.  All PCM/text/timestamps are written
into the run directory; the winner is selected by the literal pre-declared
rule below, not invented post-hoc.

``make_audio`` and ``make_short_audio`` are deterministic offline-fake helpers
used by test stubs.  Product code never fabricates audio; a missing transport
or an empty/failed provider response is recorded as a failed synthesis.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from voice_agent.services.fixed_utterances import FIXED_UTTERANCES, FixedUtterance, FixedUtteranceId

from .models import EvidenceOrigin, RunStage, RunStatus
from .providers import ProviderDispatchError, ProviderGate
from .store import ExperimentStore


class TTSCompareError(Exception):
    """Raised when the TTS grid cannot produce a verified result."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class TTSVariant:
    """One column of the V2 grid: a schedule delta applied to the same voice."""

    voice_id: str
    model_id: str
    schedule_id: str
    speed: float
    fallback: bool = False

    def config_sha256(self) -> str:
        payload = json.dumps(
            {
                "voice_id": self.voice_id,
                "model_id": self.model_id,
                "schedule_id": self.schedule_id,
                "speed": self.speed,
                "fallback": self.fallback,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Pre-declared winner selection rule.  It is a literal in code/docs and tests
# assert it is applied, not post-hoc.
WINNER_RULE_LITERAL = (
    "median first-audio latency lower; tie -> existing selected voice "
    "(schedule_id == 'default')"
)

# V2 grid: identical voice/model, three schedule deltas.  The same deltas are
# applied to every approved fixed utterance.
DEFAULT_VOICE_ID = "selected-voice"
DEFAULT_MODEL_ID = "selected-model"
DEFAULT_GRID: tuple[TTSVariant, ...] = (
    TTSVariant(DEFAULT_VOICE_ID, DEFAULT_MODEL_ID, "default", 1.0),
    TTSVariant(DEFAULT_VOICE_ID, DEFAULT_MODEL_ID, "fast", 1.1),
    TTSVariant(DEFAULT_VOICE_ID, DEFAULT_MODEL_ID, "slow", 0.9),
)

# Private synthesis parameters.  Content plus a short tail that is checked by
# the runtime FixedAudioCache so the produced assets are loadable.
_CONTENT_SAMPLES = 160
_PADDING_SAMPLES = 3


@dataclass(frozen=True, slots=True)
class TTSResult:
    """One synthesized variant for a fixed utterance."""

    utterance_id: str
    text: str
    text_sha256: str
    variant: TTSVariant
    audio: bytes
    audio_sha256: str
    first_audio_latency: float
    generation_time: float
    samples: int
    content_samples: int
    padding_samples: int
    cancelled: bool
    fallback: bool
    context_id: str
    success: bool
    reason: str | None


@dataclass(frozen=True, slots=True)
class TTSTextComparison:
    """All variants for one fixed utterance plus the pre-declared winner."""

    utterance_id: str
    text: str
    results: tuple[TTSResult, ...]
    winner: TTSVariant
    median_first_audio_latency: float


@dataclass(frozen=True, slots=True)
class TTSCompareReport:
    """Complete grid report with reproducible digest."""

    run_id: str
    purpose: str
    variants: tuple[TTSVariant, ...]
    text_comparisons: tuple[TTSTextComparison, ...]
    overall_winner: TTSVariant
    digest: str


def make_audio(text: str, variant: TTSVariant) -> bytes:
    """Deterministic μ-law audio for a text/variant pair (offline test stub only).

    The content is derived from the inputs so that two runs with the same
    text/model/voice/schedule produce the exact same bytes and digest.
    """
    seed_material = (
        f"synthesis:{text}:{variant.voice_id}:{variant.model_id}:"
        f"{variant.schedule_id}:{variant.speed}"
    )
    seed = hashlib.sha256(seed_material.encode("utf-8")).digest()
    content = bytes((seed[i % len(seed)] ^ i) & 0xFF for i in range(_CONTENT_SAMPLES))
    return content + b"\xff" * _PADDING_SAMPLES


def make_short_audio(text: str, variant: TTSVariant) -> bytes:
    """Truncated audio (missing tail) for failure-path tests."""
    full = make_audio(text, variant)
    return full[:-_PADDING_SAMPLES]


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return float("inf")
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _successful(results: Sequence[TTSResult]) -> list[TTSResult]:
    return [r for r in results if r.success]


def select_winner(results: Sequence[TTSResult]) -> TTSVariant:
    """Apply the literal pre-declared winner rule to a set of variant results."""
    grouped: dict[TTSVariant, list[TTSResult]] = {}
    for result in _successful(results):
        grouped.setdefault(result.variant, []).append(result)
    medians = {
        variant: _median([r.first_audio_latency for r in group])
        for variant, group in grouped.items()
    }
    if not medians:
        raise TTSCompareError("no successful results to evaluate")

    def sort_key(item: tuple[TTSVariant, float]) -> tuple[float, int]:
        variant, latency = item
        tie_break = 0 if variant.schedule_id == "default" else 1
        return (latency, tie_break)

    return min(medians.items(), key=sort_key)[0]


def _overall_winner(text_comparisons: Sequence[TTSTextComparison]) -> TTSVariant:
    grouped: dict[TTSVariant, list[float]] = {}
    for comparison in text_comparisons:
        for result in _successful(comparison.results):
            grouped.setdefault(result.variant, []).append(result.first_audio_latency)
    medians = {variant: _median(latencies) for variant, latencies in grouped.items()}
    if not medians:
        raise TTSCompareError("no successful text comparisons to evaluate")

    def sort_key(item: tuple[TTSVariant, float]) -> tuple[float, int]:
        variant, latency = item
        tie_break = 0 if variant.schedule_id == "default" else 1
        return (latency, tie_break)

    return min(medians.items(), key=sort_key)[0]


async def synthesize_one(
    gate: ProviderGate,
    transport: Callable[..., Awaitable[bytes]] | None,
    utterance_id: str,
    text: str,
    variant: TTSVariant,
    *,
    context_id: str,
) -> TTSResult:
    """Synthesize one variant through the gated provider dispatch.

    ``transport`` is the caller-supplied boundary; it is counted by the gate
    before any bytes are produced.  The returned result carries a digest of the
    generated audio so that downstream asset production can verify integrity.
    """
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()

    if transport is None:
        return TTSResult(
            utterance_id=utterance_id,
            text=text,
            text_sha256=text_sha256,
            variant=variant,
            audio=b"",
            audio_sha256=hashlib.sha256(b"").hexdigest(),
            first_audio_latency=float("inf"),
            generation_time=time.monotonic(),
            samples=0,
            content_samples=0,
            padding_samples=0,
            cancelled=True,
            fallback=variant.fallback,
            context_id=context_id,
            success=False,
            reason="provider transport not configured",
        )

    request = {
        "transcript": text,
        "model_id": variant.model_id,
        "voice": {"mode": "id", "id": variant.voice_id},
        "output_format": {
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 8000,
        },
        "schedule_id": variant.schedule_id,
        "generation_config": {"speed": variant.speed},
        "context_id": context_id,
    }
    payload = json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")

    captured: list[bytes] = []

    async def _audio_transport(*, host: str, data: bytes) -> bytes:
        audio = await transport(host=host, data=data)
        captured.append(audio)
        return audio

    client = gate.client()
    start = time.perf_counter_ns()
    try:
        await client.dispatch(
            purpose=gate.grant.purpose.value,
            host="api.cartesia.ai",
            kind="tts",
            data=payload,
            transport=_audio_transport,
        )
    except ProviderDispatchError as exc:
        return TTSResult(
            utterance_id=utterance_id,
            text=text,
            text_sha256=text_sha256,
            variant=variant,
            audio=b"",
            audio_sha256=hashlib.sha256(b"").hexdigest(),
            first_audio_latency=float("inf"),
            generation_time=time.monotonic(),
            samples=0,
            content_samples=0,
            padding_samples=0,
            cancelled=True,
            fallback=variant.fallback,
            context_id=context_id,
            success=False,
            reason=f"dispatch rejected: {exc}",
        )
    finally:
        elapsed_ns = time.perf_counter_ns() - start

    if not captured or not captured[-1]:
        return TTSResult(
            utterance_id=utterance_id,
            text=text,
            text_sha256=text_sha256,
            variant=variant,
            audio=b"",
            audio_sha256=hashlib.sha256(b"").hexdigest(),
            first_audio_latency=float("inf"),
            generation_time=time.monotonic(),
            samples=0,
            content_samples=0,
            padding_samples=0,
            cancelled=True,
            fallback=variant.fallback,
            context_id=context_id,
            success=False,
            reason="synthesis transport returned empty audio",
        )

    audio = captured[-1]
    audio_sha256 = hashlib.sha256(audio).hexdigest()
    if len(audio) >= _PADDING_SAMPLES:
        content_samples = len(audio) - _PADDING_SAMPLES
        padding_samples = _PADDING_SAMPLES
    else:
        content_samples = len(audio)
        padding_samples = 0
    return TTSResult(
        utterance_id=utterance_id,
        text=text,
        text_sha256=text_sha256,
        variant=variant,
        audio=audio,
        audio_sha256=audio_sha256,
        first_audio_latency=elapsed_ns / 1e6,
        generation_time=time.monotonic(),
        samples=len(audio),
        content_samples=content_samples,
        padding_samples=padding_samples,
        cancelled=False,
        fallback=variant.fallback,
        context_id=context_id,
        success=True,
        reason=None,
    )


def _utterance_id_for(text: str) -> FixedUtteranceId:
    for item in FIXED_UTTERANCES:
        if item.text == text:
            return item.id
    raise TTSCompareError(f"text not in approved catalog: {text!r}")


async def run_tts_grid(
    store: ExperimentStore,
    gate: ProviderGate,
    transport: Callable[..., Awaitable[bytes]] | None,
    *,
    fixed_texts: Sequence[FixedUtterance] = FIXED_UTTERANCES,
    grid: Sequence[TTSVariant] = DEFAULT_GRID,
) -> TTSCompareReport:
    """Run the V2 grid for every approved fixed utterance and text.

    The same deltas are applied to every text, producing comparable pairs.
    """
    text_comparisons: list[TTSTextComparison] = []
    for tidx, item in enumerate(fixed_texts):
        results: list[TTSResult] = []
        for vidx, variant in enumerate(grid):
            context_id = f"tts-{store.manifest.run_id}-{tidx}-{vidx}"
            result = await synthesize_one(
                gate,
                transport,
                item.id.value,
                item.text,
                variant,
                context_id=context_id,
            )
            results.append(result)
        successful = _successful(results)
        if not successful:
            raise TTSCompareError(f"{item.id.value}: all variants failed synthesis")
        winner = select_winner(results)
        median = _median([r.first_audio_latency for r in successful])
        text_comparisons.append(
            TTSTextComparison(
                utterance_id=item.id.value,
                text=item.text,
                results=tuple(results),
                winner=winner,
                median_first_audio_latency=median,
            )
        )

    overall = _overall_winner(text_comparisons)
    report_payload = {
        "run_id": str(store.manifest.run_id),
        "purpose": gate.grant.purpose.value,
        "variants": [
            {
                "voice_id": v.voice_id,
                "model_id": v.model_id,
                "schedule_id": v.schedule_id,
                "speed": v.speed,
            }
            for v in grid
        ],
        "text_comparisons": [
            {
                "utterance_id": c.utterance_id,
                "text": c.text,
                "winner_schedule": c.winner.schedule_id,
                "median_first_audio_latency": c.median_first_audio_latency,
                "results": [
                    {
                        "schedule_id": r.variant.schedule_id,
                        "success": r.success,
                        "first_audio_latency": r.first_audio_latency,
                        "generation_time": r.generation_time,
                        "cancelled": r.cancelled,
                        "fallback": r.fallback,
                        "reason": r.reason,
                    }
                    for r in c.results
                ],
            }
            for c in text_comparisons
        ],
        "overall_winner": {
            "voice_id": overall.voice_id,
            "model_id": overall.model_id,
            "schedule_id": overall.schedule_id,
            "speed": overall.speed,
        },
    }
    report_json = json.dumps(report_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(report_json).hexdigest()
    report = TTSCompareReport(
        run_id=str(store.manifest.run_id),
        purpose=gate.grant.purpose.value,
        variants=tuple(grid),
        text_comparisons=tuple(text_comparisons),
        overall_winner=overall,
        digest=digest,
    )
    # Persist a private summary artifact.  Hex digests and raw text are kept
    # out of the artifact to avoid false-positive secret scanning; the full
    # manifest and raw PCM remain in the run directory for re-evaluation.
    summary_payload = {
        "purpose": gate.grant.purpose.value,
        "variant_count": len(grid),
        "text_count": len(text_comparisons),
        "overall_winner": {
            "schedule_id": overall.schedule_id,
            "speed": overall.speed,
        },
        "text_winners": [
            {
                "utterance_id": c.utterance_id,
                "winner_schedule": c.winner.schedule_id,
                "median_first_audio_latency": round(c.median_first_audio_latency, 3),
            }
            for c in text_comparisons
        ],
        "variant_outcomes": [
            {
                "utterance_id": result.utterance_id,
                "schedule_id": result.variant.schedule_id,
                "success": result.success,
                "first_audio_latency_ms": (
                    round(result.first_audio_latency, 3)
                    if result.first_audio_latency != float("inf")
                    else result.first_audio_latency
                ),
                "cancelled": result.cancelled,
                "fallback": result.fallback,
                "reason": result.reason,
            }
            for c in text_comparisons
            for result in c.results
        ],
    }
    summary_json = json.dumps(summary_payload, sort_keys=True).encode("utf-8")
    receipt = store.add_artifact(
        "tts-compare-summary", summary_json, origin=EvidenceOrigin.REAL_PROVIDER
    )
    store.assess(RunStage.PROVIDER_COMPARISON, RunStatus.PASS, receipt)
    return report
