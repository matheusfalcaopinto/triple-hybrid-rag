"""Re-evaluate benchmark evidence from stored raw receipts and manifest hashes.

The acceptance decision is never read from a bool written by the worker; it is
recomputed from the raw-pairs artifact and the run manifest each time ``accept``
is invoked.  Phone qualification remains separate and is never inferred from local
structural evidence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .models import ArtifactReceipt, EvidenceOrigin, RunManifest
from .rules import IMPROVEMENT_RATIO, evaluate_pairs_with_reason
from .store import ExperimentStore, ExperimentStoreError


class AcceptanceError(Exception):
    """Raised when the run cannot be accepted from its artifacts."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _safe_improvement(baseline: float, candidate: float) -> float | None:
    if baseline <= 0 or candidate < 0:
        return None
    return (baseline - candidate) / baseline


class AcceptanceResult:
    """Outcome of the artifact-based acceptance re-evaluation."""

    def __init__(
        self,
        *,
        accepted: bool,
        median_improvement: float | None,
        improvement_ratio: float,
        replay_status: str,
        benchmark_status: str,
        phone_qualification: str,
        raw_pairs: int,
        reasons: list[str],
    ) -> None:
        self.accepted = accepted
        self.median_improvement = median_improvement
        self.improvement_ratio = improvement_ratio
        self.threshold = improvement_ratio  # backward compatibility for F2 repro
        self.replay_status = replay_status
        self.benchmark_status = benchmark_status
        self.phone_qualification = phone_qualification
        self.raw_pairs = raw_pairs
        self.reasons = reasons


def reevaluate(store: ExperimentStore) -> AcceptanceResult:
    """Recompute the V2 acceptance decision from the run's sealed artifacts."""
    # The store already validates receipt-chain and artifact hashes on open.
    report = store.report()

    # Recompute from the raw-pairs artifact, not from any stored bool.
    try:
        with store._locked() as handle:
            receipts, _ = store._verified(handle)
    except ExperimentStoreError as exc:
        raise AcceptanceError(f"store revalidation failed: {exc.reason}") from exc

    pairs_artifact: ArtifactReceipt | None = None
    for receipt in receipts:
        if isinstance(receipt, ArtifactReceipt) and receipt.kind == "benchmark-raw-pairs":
            pairs_artifact = receipt
            break

    if pairs_artifact is None:
        return AcceptanceResult(
            accepted=False,
            median_improvement=None,
            improvement_ratio=IMPROVEMENT_RATIO,
            replay_status=report.replay.value,
            benchmark_status=report.ten_percent_goal.value,
            phone_qualification=report.phone_qualification.value,
            raw_pairs=0,
            reasons=["benchmark raw-pairs artifact is missing"],
        )

    artifact_path = store.run_dir / pairs_artifact.path
    artifact_bytes = artifact_path.read_bytes()
    if hashlib.sha256(artifact_bytes).hexdigest() != pairs_artifact.sha256:
        raise AcceptanceError("benchmark raw-pairs artifact digest mismatch")

    try:
        payload = json.loads(artifact_bytes.decode("utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise AcceptanceError(f"invalid raw-pairs artifact: {exc}") from exc

    # Refuse any stored threshold that contradicts the pre-declared constant.
    stored_threshold = payload.get("improvement_ratio")
    if stored_threshold is not None and stored_threshold != IMPROVEMENT_RATIO:
        return AcceptanceResult(
            accepted=False,
            median_improvement=None,
            improvement_ratio=IMPROVEMENT_RATIO,
            replay_status=report.replay.value,
            benchmark_status=report.ten_percent_goal.value,
            phone_qualification=report.phone_qualification.value,
            raw_pairs=0,
            reasons=["stored improvement_ratio contradicts pre-declared constant"],
        )

    pairs = payload.get("pairs", [])
    if not isinstance(pairs, list):
        raise AcceptanceError("raw-pairs artifact is not a list")

    # (a) every primary case must have a valid complete real-provider pair.
    required_cases = {"P01", "P02", "P03", "P04"}
    rounds: dict[int, set[str]] = {}
    for pair in pairs:
        baseline = pair.get("baseline")
        candidate = pair.get("candidate")
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            continue
        if not baseline.get("complete") or not candidate.get("complete"):
            continue
        if baseline.get("origin") != EvidenceOrigin.REAL_PROVIDER.value:
            continue
        if candidate.get("origin") != EvidenceOrigin.REAL_PROVIDER.value:
            continue
        rounds.setdefault(pair.get("round_index", 0), set()).add(pair.get("case_id"))

    complete_protocol = len(rounds) == 5 and all(
        rounds.get(r) == required_cases for r in range(1, 6)
    )

    # Use the shared V2 rule; it ignores any stored threshold.
    ratio, accepted, rule_reason = evaluate_pairs_with_reason(pairs)
    threshold = IMPROVEMENT_RATIO

    reasons: list[str] = []
    if not accepted:
        reasons.append(rule_reason)
    if not complete_protocol:
        reasons.append("incomplete benchmark: not every primary case has a valid complete pair")
        accepted = False

    # Check that the stored artifact did not pre-bake a PASS bool over bad data:
    # if the stored payload claims accepted but the recomputed value does not,
    # the re-evaluation refuses.
    stored_accepted = payload.get("accepted")
    if stored_accepted is True and not accepted:
        return AcceptanceResult(
            accepted=False,
            median_improvement=ratio,
            improvement_ratio=threshold,
            replay_status=report.replay.value,
            benchmark_status=report.ten_percent_goal.value,
            phone_qualification=report.phone_qualification.value,
            raw_pairs=len(pairs),
            reasons=["stored PASS bool contradicts recomputed pairs"],
        )

    if not accepted:
        if not reasons:
            reasons.append(
                f"median improvement {ratio} did not satisfy rule {IMPROVEMENT_RATIO}"
            )
        return AcceptanceResult(
            accepted=False,
            median_improvement=ratio,
            improvement_ratio=threshold,
            replay_status=report.replay.value,
            benchmark_status=report.ten_percent_goal.value,
            phone_qualification=report.phone_qualification.value,
            raw_pairs=len(pairs),
            reasons=reasons,
        )

    return AcceptanceResult(
        accepted=True,
        median_improvement=ratio,
        improvement_ratio=threshold,
        replay_status=report.replay.value,
        benchmark_status=report.ten_percent_goal.value,
        phone_qualification=report.phone_qualification.value,
        raw_pairs=len(pairs),
        reasons=[],
    )


def reevaluate_from_directory(run_dir: Path) -> AcceptanceResult:
    """Open the run and re-evaluate acceptance from its artifacts."""
    try:
        store = ExperimentStore.open(run_dir)
    except ExperimentStoreError as exc:
        raise AcceptanceError(f"artifact validation failed: {exc.reason}") from exc
    return reevaluate(store)


def check_manifest_allows_acceptance(manifest: RunManifest) -> None:
    """Ensure the run purpose authorizes benchmark acceptance.

    Only BENCHMARK-purpose runs may be accepted through this module.  Tool-smoke
    and other purposes are intentionally kept separate.
    """
    if manifest.purpose.value != "benchmark":
        raise AcceptanceError(
            f"acceptance is for benchmark runs, got purpose={manifest.purpose.value}"
        )
