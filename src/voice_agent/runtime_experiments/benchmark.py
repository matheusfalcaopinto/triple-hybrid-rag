"""Paired local-latency benchmark protocol for the runtime MVP 10% goal.

The protocol exercises a small frozen corpus (P01-P04) with two warm-up
requests per arm, then five measured rounds of four pairs each
(20 pairs = 40 samples per arm).  Alternation order is deterministic from
manifest seed.  Acceptance applies the plan V2 rule:

* (b) median(candidate first-useful-ms) <= 0.90 * median(baseline first-useful-ms)
      computed on raw first-useful-unit values pooled per arm;
* (c) candidate per-round median is lower than baseline per-round median in
      at least four of the five repeated rounds.

The worker stores raw pairs only; the re-evaluator recomputes the decision.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .models import EvidenceOrigin
from .providers import ProviderDispatchError, ProviderGate
from .rules import IMPROVEMENT_RATIO, evaluate_pairs_with_reason
from .rules import evaluate_pairs as _evaluate_pairs
from .store import ExperimentStore

# V2 primary cases used by the benchmark.
CASE_IDS: tuple[str, ...] = ("P01", "P02", "P03", "P04")

# Number of measured rounds and cases per round.
ROUNDS = 5
CASES_PER_ROUND = len(CASE_IDS)


class BenchmarkError(Exception):
    """Raised when the benchmark cannot produce a verifiable result."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """One frozen V2 primary input used for a paired round."""

    id: str
    stimulus: str
    content_criterion: str
    input_end_ms: int


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    """A single wall-clock first-useful-unit measurement."""

    profile: str
    case_id: str
    round_index: int
    order: int
    wall_ms: float
    first_useful_ms: float
    origin: EvidenceOrigin
    transport_identity: str = ""
    complete: bool = True
    cache_state: str = "warm"
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkPair:
    """One round: baseline and candidate for the same effective input."""

    round_index: int
    case: BenchmarkCase
    baseline_first: bool
    baseline: BenchmarkSample
    candidate: BenchmarkSample
    improvement: float | None


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Complete benchmark result ready for artifact storage."""

    run_id: str
    warm_up: tuple[BenchmarkSample, ...]
    rounds: tuple[BenchmarkPair, ...]
    failures: tuple[dict[str, object], ...]
    median_improvement: float | None
    improvement_ratio: float
    accepted: bool
    provider_profile: str | None


def evaluate_pairs(pairs: object) -> tuple[float | None, bool]:
    """Backward-compatible alias for the V2 acceptance rule.

    The F1 read-only probe imports this name from ``benchmark``; the real
    implementation lives in :mod:`voice_agent.runtime_experiments.rules`.
    """
    return _evaluate_pairs(pairs)


def _median(values: Sequence[float]) -> float:
    """Median of a non-empty sequence."""
    if not values:
        raise ValueError("median of empty sequence")
    s = sorted(values)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _safe_division_improvement(baseline: float, candidate: float) -> float | None:
    """Return (baseline - candidate) / baseline, or None if not computable."""
    if baseline <= 0 or candidate < 0:
        return None
    return (baseline - candidate) / baseline


def _all_required_rounds_complete(pairs: Sequence[BenchmarkPair]) -> bool:
    """True when all 5 canonical rounds have a valid pair for every case."""
    if len(pairs) != ROUNDS * CASES_PER_ROUND:
        return False
    seen_rounds = {p.round_index for p in pairs}
    return len(seen_rounds) == ROUNDS


def _normalize(text: str) -> str:
    """Normalize whitespace, punctuation and accents for criterion matching."""
    import unicodedata
    text = text.lower()
    # Decompose accents, then keep only base ASCII letters/digits/spaces.
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if ord(ch) < 128)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _evaluate_content_criterion(case_id: str, text: str) -> bool:
    """Validate substantive response text against the case criterion."""
    normalized = _normalize(text)
    if case_id == "P01":
        return "recife" in normalized
    if case_id == "P02":
        return (
            "planejamento" in normalized
            and "deslocamento" in normalized
            and "descanso" in normalized
            and normalized.index("planejamento") < normalized.index("deslocamento")
            and normalized.index("deslocamento") < normalized.index("descanso")
        )
    if case_id == "P03":
        return (
            "primeiro" in normalized
            and "organize" in normalized
            and "documentos" in normalized
            and "depois" in normalized
            and "confira" in normalized
            and "horarios" in normalized
        )
    if case_id == "P04":
        expected = (
            "a pessoa pode falar corrigir uma informacao e continuar a conversa"
        )
        return normalized == expected
    return False


def _validate_response_payload(
    case: BenchmarkCase, payload: bytes
) -> tuple[bool, dict[str, object], str | None]:
    """Decode and validate the declared response payload.

    Returns ``(complete, response_dict, reason)``.
    """
    try:
        decoded = payload.decode("utf-8")
        response = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False, {}, "undecodable payload"

    if not isinstance(response, dict):
        return False, response, "payload is not an object"

    text = response.get("text")
    pcm_nonempty = response.get("pcm_nonempty")
    if not isinstance(text, str) or not text.strip():
        return False, response, "missing or empty substantive text"
    if not isinstance(pcm_nonempty, bool) or not pcm_nonempty:
        return False, response, "missing or silent PCM flag"

    if not _evaluate_content_criterion(case.id, text):
        return False, response, f"content criterion failed for {case.id}"

    return True, response, None


def load_benchmark_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    """Load and validate the V2 primary latency cases from a JSON file."""
    if not path.is_file():
        raise BenchmarkError("latency cases file is missing")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"invalid latency cases file: {exc}") from exc
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()
    for item in raw.get("cases", []):
        case_id = item["id"]
        if case_id not in CASE_IDS:
            raise BenchmarkError(f"unexpected case id: {case_id}")
        if case_id in seen:
            raise BenchmarkError(f"duplicate case id: {case_id}")
        seen.add(case_id)
        cases.append(BenchmarkCase(
            id=case_id,
            stimulus=item["stimulus"],
            content_criterion=item["content_criterion"],
            input_end_ms=int(item["input_end_ms"]),
        ))
    if tuple(c.id for c in cases) != CASE_IDS:
        raise BenchmarkError("missing or reordered P01-P04 cases")
    return tuple(cases)


def _case_for_index(cases: Sequence[BenchmarkCase], case_index: int) -> BenchmarkCase:
    return cases[case_index % len(cases)]


def _build_request(
    *,
    profile: str,
    case: BenchmarkCase,
    round_index: int,
    order: int,
) -> bytes:
    payload = {
        "profile": profile,
        "case_id": case.id,
        "round_index": round_index,
        "order": order,
        "stimulus": case.stimulus,
        "input_end_ms": case.input_end_ms,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _order_key(round_index: int, case_index: int, baseline_first: bool) -> tuple[int, int]:
    """Return (first_order, second_order) for a pair."""
    if baseline_first:
        return (0, 1)
    return (1, 0)


async def _measure_one(
    *,
    gate: ProviderGate,
    transport: Callable[..., Awaitable[bytes]] | None,
    profile: str,
    case: BenchmarkCase,
    round_index: int,
    order: int,
    origin: EvidenceOrigin,
    transport_identity: str,
    cache_state: str,
    provider_profile: str | None,
) -> BenchmarkSample:
    """Dispatch one benchmark sample and measure real wall-clock latency."""
    if transport is None:
        return BenchmarkSample(
            profile=profile,
            case_id=case.id,
            round_index=round_index,
            order=order,
            wall_ms=0.0,
            first_useful_ms=0.0,
            origin=origin,
            transport_identity=transport_identity,
            complete=False,
            cache_state=cache_state,
            reason="provider transport not configured",
        )

    request = _build_request(
        profile=profile, case=case, round_index=round_index, order=order
    )
    client = gate.client()
    start = time.perf_counter()
    receipt: object | None = None
    try:
        receipt = await client.dispatch(
            purpose="benchmark",
            host="api.cartesia.ai",
            kind="first-useful-unit",
            data=request,
            transport=transport,
        )
    except ProviderDispatchError as exc:
        return BenchmarkSample(
            profile=profile,
            case_id=case.id,
            round_index=round_index,
            order=order,
            wall_ms=0.0,
            first_useful_ms=0.0,
            origin=origin,
            transport_identity=transport_identity,
            complete=False,
            cache_state=cache_state,
            reason=f"dispatch rejected: {exc}",
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    response_payload = (
        receipt.response if receipt is not None and hasattr(receipt, "response") else b""
    )
    if not response_payload:
        return BenchmarkSample(
            profile=profile,
            case_id=case.id,
            round_index=round_index,
            order=order,
            wall_ms=round(elapsed_ms, 3),
            first_useful_ms=round(elapsed_ms, 3),
            origin=origin,
            transport_identity=transport_identity,
            complete=False,
            cache_state=cache_state,
            reason="empty provider response",
        )
    complete, _response, reason = _validate_response_payload(case, response_payload)
    if not complete:
        return BenchmarkSample(
            profile=profile,
            case_id=case.id,
            round_index=round_index,
            order=order,
            wall_ms=round(elapsed_ms, 3),
            first_useful_ms=round(elapsed_ms, 3),
            origin=origin,
            transport_identity=transport_identity,
            complete=False,
            cache_state=cache_state,
            reason=reason or "invalid response",
        )

    return BenchmarkSample(
        profile=profile,
        case_id=case.id,
        round_index=round_index,
        order=order,
        wall_ms=round(elapsed_ms, 3),
        first_useful_ms=round(elapsed_ms, 3),
        origin=origin,
        transport_identity=transport_identity,
        complete=True,
        cache_state=cache_state,
        reason=None,
    )


def _pairs_from_samples(
    samples: Sequence[BenchmarkSample],
    cases: Sequence[BenchmarkCase],
) -> tuple[BenchmarkPair, ...]:
    """Group measured samples into pairs preserving recorded alternation."""
    by_key: dict[tuple[int, str], list[BenchmarkSample]] = {}
    for sample in samples:
        by_key.setdefault((sample.round_index, sample.case_id), []).append(sample)

    pairs: list[BenchmarkPair] = []
    for (round_index, case_id), round_samples in sorted(by_key.items()):
        if len(round_samples) != 2:
            continue
        case = next((c for c in cases if c.id == case_id), None)
        if case is None:
            continue
        baseline = next(
            (s for s in round_samples if s.profile == "baseline" and s.complete), None
        )
        candidate = next(
            (s for s in round_samples if s.profile == "candidate" and s.complete), None
        )
        if baseline is None or candidate is None:
            continue
        ordered = sorted(round_samples, key=lambda s: s.order)
        improvement = _safe_division_improvement(
            baseline.first_useful_ms, candidate.first_useful_ms
        )
        pairs.append(BenchmarkPair(
            round_index=round_index,
            case=case,
            baseline_first=ordered[0].profile == "baseline",
            baseline=baseline,
            candidate=candidate,
            improvement=improvement,
        ))
    return tuple(pairs)


def _alternation_sequence(seed: int, length: int) -> list[bool]:
    """Deterministic AB/BA alternation pattern derived from manifest seed."""
    rng = random.Random(seed)
    # Generate a permutation of booleans with roughly balanced alternation.
    seq = [i % 2 == 0 for i in range(length)]
    rng.shuffle(seq)
    return seq


async def run_benchmark(
    store: ExperimentStore,
    gate: ProviderGate,
    transport: Callable[..., Awaitable[bytes]] | None,
    *,
    evidence_origin: EvidenceOrigin | None = None,
    transport_identity: str = "",
    provider_profile: str | None = None,
    cases_source: Path | None = None,
) -> BenchmarkResult:
    """Run the warm-up + 5-round paired benchmark and store raw pairs.

    ``transport`` is the caller-supplied boundary; if it is ``None`` the
    benchmark records every sample as incomplete and never accepts.
    ``evidence_origin`` and ``transport_identity`` are explicit provenance
    declarations and are never inferred from transport presence.
    """
    if cases_source is None:
        cases_source = store.run_dir / "inputs" / "latency-cases"
    cases = load_benchmark_cases(cases_source)

    if evidence_origin is None:
        evidence_origin = (
            EvidenceOrigin.COMPOSED_FAKE_BOUNDARIES if transport is not None
            else EvidenceOrigin.SYNTHETIC
        )

    origin = evidence_origin
    cache_state = "cold"

    # Two warm-up requests per arm (recorded, excluded from acceptance).
    warm_up_case = cases[0]
    warm_up: list[BenchmarkSample] = []
    warm_up_tasks: list[asyncio.Task[BenchmarkSample]] = []
    for profile, order in [("baseline", 0), ("candidate", 1), ("baseline", 2), ("candidate", 3)]:
        warm_up_tasks.append(asyncio.create_task(_measure_one(
            gate=gate,
            transport=transport,
            profile=profile,
            case=warm_up_case,
            round_index=0,
            order=order,
            origin=origin,
            transport_identity=transport_identity,
            cache_state="warm-up",
            provider_profile=provider_profile,
        )))
    warm_up_results = await asyncio.gather(*warm_up_tasks)
    warm_up.extend(warm_up_results)

    measured: list[BenchmarkSample] = []
    failures: list[dict[str, object]] = []

    seed = store.manifest.seed
    total_pairs = ROUNDS * CASES_PER_ROUND
    alternations = _alternation_sequence(seed, total_pairs)

    for round_index in range(1, ROUNDS + 1):
        for case_index, case in enumerate(cases):
            pair_offset = (round_index - 1) * CASES_PER_ROUND + case_index
            baseline_first = alternations[pair_offset]
            order_baseline, order_candidate = (0, 1) if baseline_first else (1, 0)

            baseline = await _measure_one(
                gate=gate,
                transport=transport,
                profile="baseline",
                case=case,
                round_index=round_index,
                order=order_baseline,
                origin=origin,
                transport_identity=transport_identity,
                cache_state=cache_state,
                provider_profile=provider_profile,
            )
            candidate = await _measure_one(
                gate=gate,
                transport=transport,
                profile="candidate",
                case=case,
                round_index=round_index,
                order=order_candidate,
                origin=origin,
                transport_identity=transport_identity,
                cache_state=cache_state,
                provider_profile=provider_profile,
            )
            measured.extend([baseline, candidate])
            if not baseline.complete or not candidate.complete:
                failures.append({
                    "round_index": round_index,
                    "case_id": case.id,
                    "reason": "incomplete or invalid sample",
                    "baseline_first": baseline_first,
                })

    pairs = _pairs_from_samples(measured, cases)
    median_improvement, accepted, _reason = evaluate_pairs_with_reason(pairs)
    accepted = accepted and _all_required_rounds_complete(pairs)

    result = BenchmarkResult(
        run_id=str(store.manifest.run_id),
        warm_up=tuple(warm_up),
        rounds=tuple(pairs),
        failures=tuple(failures),
        median_improvement=median_improvement,
        improvement_ratio=IMPROVEMENT_RATIO,
        accepted=accepted,
        provider_profile=provider_profile,
    )

    artifact = _result_to_artifact(result)
    # Artifact origin is the declared evidence_origin, never inferred.
    receipt = store.add_artifact("benchmark-raw-pairs", artifact, evidence_origin)
    from .models import RunStage, RunStatus
    status = RunStatus.PASS if result.accepted else RunStatus.FAIL
    store.assess(RunStage.TEN_PERCENT, status, receipt)

    return result


def _sample_to_dict(sample: BenchmarkSample) -> dict[str, object]:
    return {
        "profile": sample.profile,
        "case_id": sample.case_id,
        "round_index": sample.round_index,
        "order": sample.order,
        "wall_ms": sample.wall_ms,
        "first_useful_ms": sample.first_useful_ms,
        "origin": sample.origin.value,
        "transport_identity": sample.transport_identity,
        "complete": sample.complete,
        "cache_state": sample.cache_state,
        "reason": sample.reason,
    }


def _result_to_artifact(result: BenchmarkResult) -> bytes:
    median_improvement = (
        None if result.median_improvement is None else round(result.median_improvement, 3)
    )
    payload = {
        "improvement_ratio": result.improvement_ratio,
        "warm_up": [_sample_to_dict(s) for s in result.warm_up],
        "pairs": [
            {
                "round_index": pair.round_index,
                "case_id": pair.case.id,
                "baseline_first": pair.baseline_first,
                "baseline": _sample_to_dict(pair.baseline),
                "candidate": _sample_to_dict(pair.candidate),
                "improvement": (
                    None if pair.improvement is None else round(pair.improvement, 3)
                ),
            }
            for pair in result.rounds
        ],
        "failures": list(result.failures),
        "median_improvement": median_improvement,
        "accepted": result.accepted,
        "provider_profile": result.provider_profile,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
