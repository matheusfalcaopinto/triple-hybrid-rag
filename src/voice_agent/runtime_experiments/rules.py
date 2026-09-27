"""Shared V2 acceptance rule for paired benchmark evidence.

The single source of truth for the 0.90 median-latency ratio and the
four-of-five per-round median rule.  Both ``benchmark.evaluate_pairs`` and
``acceptance.reevaluate`` import from here so the same arithmetic is applied
at collection time and at re-evaluation time.
"""

from __future__ import annotations

from statistics import median

IMPROVEMENT_RATIO: float = 0.90
"""Plan V2(b): median(candidate) must be at most 90% of median(baseline)."""


class _BenchmarkPairLike:
    """Small adapter that accepts either BenchmarkPair or plain dicts."""

    def __init__(self, pair: object) -> None:
        self.pair = pair

    @property
    def _baseline(self) -> object:
        if isinstance(self.pair, dict):
            return self.pair.get("baseline")
        return self.pair.baseline

    @property
    def _candidate(self) -> object:
        if isinstance(self.pair, dict):
            return self.pair.get("candidate")
        return self.pair.candidate

    def _origin(self, sample: object) -> str | None:
        if sample is None:
            return None
        if isinstance(sample, dict):
            return sample.get("origin")  # type: ignore[return-value]
        return sample.origin.value  # type: ignore[union-attr]

    def _complete(self, sample: object) -> bool:
        if sample is None:
            return False
        if isinstance(sample, dict):
            return bool(sample.get("complete"))
        return bool(sample.complete)  # type: ignore[union-attr]

    def _latency(self, sample: object) -> float | None:
        if sample is None:
            return None
        if isinstance(sample, dict):
            return sample.get("first_useful_ms")  # type: ignore[return-value]
        return sample.first_useful_ms  # type: ignore[union-attr]

    def is_real_provider_complete(self) -> bool:
        from .models import EvidenceOrigin
        return (
            self._complete(self._baseline)
            and self._complete(self._candidate)
            and self._origin(self._baseline) == EvidenceOrigin.REAL_PROVIDER.value
            and self._origin(self._candidate) == EvidenceOrigin.REAL_PROVIDER.value
        )

    def latencies(self) -> tuple[float, float] | None:
        baseline_ms = self._latency(self._baseline)
        candidate_ms = self._latency(self._candidate)
        if baseline_ms is None or candidate_ms is None:
            return None
        return float(baseline_ms), float(candidate_ms)


def evaluate_pairs_with_reason(pairs: object) -> tuple[float | None, bool, str]:
    """Apply the plan V2(b)/V2(c) acceptance rule and return a reason string."""
    if not pairs:
        return None, False, "no pairs"

    pair_objects = [_BenchmarkPairLike(p) for p in pairs]
    complete_pairs = [p for p in pair_objects if p.is_real_provider_complete()]
    if not complete_pairs:
        return None, False, "no complete real-provider pairs"

    # V2(b): pooled raw medians across all complete real-provider pairs.
    baseline_latencies: list[float] = []
    candidate_latencies: list[float] = []
    for p in complete_pairs:
        latencies = p.latencies()
        if latencies is not None:
            baseline_latencies.append(latencies[0])
            candidate_latencies.append(latencies[1])

    if not baseline_latencies or not candidate_latencies:
        return None, False, "no usable latencies"

    baseline_median = median(baseline_latencies)
    candidate_median = median(candidate_latencies)
    if baseline_median <= 0:
        return None, False, "non-positive baseline median"

    ratio = candidate_median / baseline_median
    ratio_ok = ratio <= IMPROVEMENT_RATIO

    # V2(c): per-round medians.  A "round" is a group of pairs that share the
    # same ``round_index``.  For each round we compare the round's median
    # candidate latency against its median baseline latency.
    rounds: dict[int, list[tuple[float, float]]] = {}
    for p, raw in zip(pair_objects, pairs, strict=True):
        if not p.is_real_provider_complete():
            continue
        round_index = raw.get("round_index") if isinstance(raw, dict) else raw.round_index
        latencies = p.latencies()
        if latencies is not None:
            rounds.setdefault(round_index, []).append(latencies)

    rounds_won = 0
    rounds_total = len(rounds)
    for round_pairs in rounds.values():
        b_median = median([b for b, _ in round_pairs])
        c_median = median([c for _, c in round_pairs])
        if c_median < b_median:
            rounds_won += 1

    # If there is only one round, require that single round to satisfy the
    # per-round rule.  For the canonical 5-round protocol we need >=4.
    rounds_ok = rounds_won >= 4 if rounds_total >= 5 else (rounds_won >= max(1, rounds_total))

    ratio_msg = (
        f"ratio={ratio:.4f} (<= {IMPROVEMENT_RATIO}: {ratio_ok}); "
        f"rounds={rounds_won}/{rounds_total}"
    )
    if ratio_ok and rounds_ok:
        return ratio, True, ratio_msg
    return ratio, False, ratio_msg


def evaluate_pairs(pairs: object) -> tuple[float | None, bool]:
    """Apply the plan V2(b)/V2(c) acceptance rule.

    Returns ``(ratio, accepted)``.  This compatibility signature is used by
    the read-only F1 probe; new code should use ``evaluate_pairs_with_reason``
    when a diagnostic reason is required.
    """
    ratio, accepted, _ = evaluate_pairs_with_reason(pairs)
    return ratio, accepted
