"""Command-line interface for bounded runtime experiments.

The CLI is intentionally thin: it marshals arguments, drives the existing
protocol modules, and prints structured JSON. It never initiates telephone
calls or provider connections on its own; provider-facing subcommands are
registered for later authorization by ``runtime_experiments.providers``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import acceptance
from .authorization import ExperimentGrant, GrantError
from .models import (
    ArtifactReceipt,
    EvidenceOrigin,
    InputDigest,
    RunManifest,
    RunPurpose,
    RunStage,
    RunStatus,
)
from .provider_transport import (
    AsyncTransport,
    ProviderTransportCapError,
    ProviderTransportError,
    build_real_transport,
    plan_dry_run,
)
from .providers import ProviderGate
from .replay import load_corpus, replay
from .rules import IMPROVEMENT_RATIO
from .store import ExperimentStore, ExperimentStoreError


class CLIError(Exception):
    """A structural/user error that should be reported as JSON with a non-zero exit."""

    def __init__(self, message: str, *, boundary: str = "local", status: str = "fail"):
        self.message = message
        self.boundary = boundary
        self.status = status
        super().__init__(message)


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"


class _References:
    """Paths that the prepare command stores/copies into a run."""

    MANIFEST = "manifest.json"
    REFERENCE = "reference.json"
    INPUTS = "inputs"


def _json_out(data: object) -> None:
    print(json.dumps(data, indent=2, default=str))


def _load_reference_manifest(reference_file: Path) -> tuple[RunManifest, dict[str, bytes]]:
    """Load a reference manifest and the input bytes it names."""
    if not reference_file.is_file():
        raise CLIError("reference manifest is missing", status="fail")
    try:
        raw = json.loads(reference_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CLIError(f"invalid reference manifest: {exc}") from exc

    required = {
        "reference_sha256",
        "source_sha256",
        "baseline_profile_sha256",
        "candidate_profile_sha256",
        "corpus_sha256",
        "voice_sha256",
        "llm_model",
        "stt_model",
        "tts_model",
        "corpus",
        "inputs",
    }
    missing = required - set(raw.keys())
    if missing:
        raise CLIError(f"reference manifest missing fields: {sorted(missing)}")

    inputs_dir = reference_file.parent / _References.INPUTS
    input_digests: list[InputDigest] = []
    input_bytes: dict[str, bytes] = {}
    for item in raw["inputs"]:
        name = item["name"]
        expected = item["sha256"]
        path = inputs_dir / name
        if not path.is_file():
            raise CLIError(f"reference input is missing: {name}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise CLIError(f"reference input digest mismatch: {name}")
        input_digests.append(InputDigest(name=name, sha256=expected))
        input_bytes[name] = data

    try:
        manifest = RunManifest(
            run_id=uuid4(),
            purpose=RunPurpose(raw.get("purpose", "offline")),
            reference_sha256=raw["reference_sha256"],
            source_sha256=raw["source_sha256"],
            baseline_profile_sha256=raw["baseline_profile_sha256"],
            candidate_profile_sha256=raw["candidate_profile_sha256"],
            corpus_sha256=raw["corpus_sha256"],
            seed=raw.get("seed", 20260923),
            llm_model=raw["llm_model"],
            stt_model=raw["stt_model"],
            tts_model=raw["tts_model"],
            voice_sha256=raw["voice_sha256"],
            inputs=tuple(input_digests),
        )
    except (TypeError, ValueError) as exc:
        raise CLIError(f"invalid reference manifest values: {exc}") from exc
    return manifest, input_bytes


def _copy_reference_into_run(run_dir: Path, reference_file: Path) -> None:
    """Keep a verbatim copy of the reference manifest inside the run for replay."""
    run_reference = run_dir / _References.REFERENCE
    run_reference.write_text(reference_file.read_text(encoding="utf-8"), encoding="utf-8")


def _load_run_reference(run_dir: Path) -> dict[str, object]:
    reference_file = run_dir / _References.REFERENCE
    if not reference_file.is_file():
        raise CLIError("run was not prepared from a reference manifest", status="fail")
    return json.loads(reference_file.read_text(encoding="utf-8"))


def _corpus_path(run_dir: Path, reference: dict[str, object]) -> Path:
    corpus_name = str(reference.get("corpus", "cases"))
    return run_dir / _References.INPUTS / corpus_name


def _reciprocity_fields() -> tuple[str, ...]:
    return (
        "reference_sha256",
        "source_sha256",
        "baseline_profile_sha256",
        "candidate_profile_sha256",
        "corpus_sha256",
        "voice_sha256",
        "seed",
        "llm_model",
        "stt_model",
        "tts_model",
    )


_EXPECTED_PURPOSE_FOR_LABEL: dict[str, str] = {
    "offline": "offline",
    "tts": "tts",
    "asset": "assets",
    "tool": "tool-smoke",
}


def _manifest_matches(label: str, primary: RunManifest, other: RunManifest) -> tuple[bool, str]:
    for field in _reciprocity_fields():
        if getattr(primary, field) != getattr(other, field):
            return False, f"reciprocity mismatch: {field}"
    expected = _EXPECTED_PURPOSE_FOR_LABEL.get(label, label)
    if other.purpose.value != expected:
        return False, f"reciprocity mismatch: {label} purpose is {other.purpose.value}"
    return True, ""


def do_prepare(
    run_dir: Path,
    reference_file: Path,
    purpose: RunPurpose,
    *,
    grant_file: Path | None = None,
) -> dict[str, object]:
    """Create a new isolated experiment run from a frozen reference manifest."""
    if run_dir.exists():
        raise CLIError(
            "run directory already exists; prepare requires a new directory",
            status="fail",
        )
    manifest, input_bytes = _load_reference_manifest(reference_file)
    if purpose is not RunPurpose.OFFLINE:
        if grant_file is None:
            raise CLIError(
                "provider purpose requires a grant file",
                status="blocked",
                boundary="structural",
            )
        grant = _load_grant(grant_file)
        if grant.purpose != purpose:
            raise CLIError(
                "grant purpose does not match requested run purpose",
                status="blocked",
                boundary="structural",
            )
        manifest = manifest.model_copy(update={"purpose": purpose})
        try:
            grant.verify(purpose=grant.purpose, manifest=manifest)
        except GrantError as exc:
            raise CLIError(
                f"grant validation failed: {exc}",
                status="blocked",
                boundary="structural",
            ) from exc
    store = ExperimentStore.prepare(run_dir, manifest, input_bytes)
    _copy_reference_into_run(run_dir, reference_file)
    result: dict[str, object] = {
        "boundary": "local",
        "status": "prepared",
        "run_id": str(store.manifest.run_id),
        "run_dir": str(run_dir),
        "reference_sha256": manifest.reference_sha256,
        "ready_for_calls": False,
    }
    if purpose is not RunPurpose.OFFLINE:
        result["purpose"] = purpose.value
        result["grant_id"] = grant.grant_id
    return result


def _expected_actions(case: object, variant: str) -> tuple[str, ...]:
    from .schedule import Step
    if isinstance(case, dict):
        schedule = case.get(variant, ())
    else:
        schedule = getattr(case, variant, ())
    parsed: list[Step] = []
    for item in schedule:
        if isinstance(item, Step):
            parsed.append(item)
        else:
            parsed.append(Step.model_validate(item))
    return tuple(step.expected for step in parsed)


def do_replay(
    run_dir: Path,
    profile: str,
    partition: str,
    *,
    providers: bool = False,
) -> dict[str, object]:
    """Replay a partition of the corpus and record the result as a local artifact."""
    if providers:
        raise CLIError("--providers is not accepted for local replay", status="fail")
    if partition not in {"calibration", "holdout"}:
        raise CLIError("partition must be calibration or holdout", status="fail")
    if profile not in {"baseline", "mvp-core"}:
        raise CLIError("profile must be baseline or mvp-core", status="fail")
    if not run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")

    store = ExperimentStore.open(run_dir)
    reference = _load_run_reference(run_dir)
    corpus_path = _corpus_path(run_dir, reference)
    if not corpus_path.is_file():
        raise CLIError(f"corpus input is missing from run: {corpus_path.name}", status="fail")
    corpus = load_corpus(corpus_path)

    results: list[dict[str, object]] = []
    failures = 0
    for case in corpus.scenarios:
        if case.partition != partition:
            continue
        family_contracts = corpus.contracts.get(case.family, ("", ""))
        for variant in ("positive", "contrast"):
            contract = family_contracts[0 if variant == "positive" else 1]
            try:
                result = replay(case, variant, contract=contract)  # type: ignore[arg-type]
                results.append({
                    "case_id": result.case_id,
                    "variant": result.variant,
                    "actions": list(result.actions),
                    "accepted_text": result.accepted_text,
                    "transport_confirmed": result.transport_confirmed,
                    "contract": result.contract,
                    "matches_reference_behavior": result.matches_reference_behavior,
                    "meets_mvp_contract": result.meets_mvp_contract,
                })
            except Exception as exc:
                failures += 1
                results.append({
                    "case_id": case.id,
                    "variant": variant,
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "contract": contract,
                    "matches_reference_behavior": False,
                    "meets_mvp_contract": False,
                })

    payload = json.dumps({
        "profile": profile,
        "partition": partition,
        "boundary": "behavioral-composed-fake-boundaries",
        "results": results,
        "failures": failures,
    }, ensure_ascii=False, indent=2).encode("utf-8")

    artifact_kind = f"profile-{profile}"
    artifact = store.add_artifact(artifact_kind, payload, EvidenceOrigin.COMPOSED_FAKE_BOUNDARIES)
    # Baseline exit 0 == reference conformity; mvp-core requires contract.
    matches_reference = all(r.get("matches_reference_behavior", False) for r in results)
    meets_mvp = all(r.get("meets_mvp_contract", False) for r in results)
    if profile == "baseline":
        ok = failures == 0 and results and matches_reference
        status = RunStatus.PASS if ok else RunStatus.FAIL
        status_label = "pass" if status == RunStatus.PASS else "fail"
    else:
        # mvp-core contract failure is a blocked evidence class (exit 3), not a
        # structural input error (exit 2); reference conformity is still reported.
        if failures != 0 or not results:
            status = RunStatus.FAIL
            status_label = "fail"
        elif not meets_mvp:
            status = RunStatus.BLOCKED
            status_label = "blocked"
        else:
            status = RunStatus.PASS
            status_label = "pass"
    assessment = store.assess(RunStage.REPLAY, status, artifact)
    return {
        "boundary": "local",
        "status": status_label,
        "run_id": str(store.manifest.run_id),
        "stage": RunStage.REPLAY.value,
        "assessment": {
            "sequence": assessment.sequence,
            "status": assessment.status.value,
        },
        "failures": failures,
        "results": len(results),
        "matches_reference_behavior": matches_reference,
        "meets_mvp_contract": meets_mvp,
        "ready_for_calls": False,
    }


def do_report(run_dir: Path) -> dict[str, object]:
    """Re-validate artifacts and emit the current run report as JSON."""
    if not run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")
    try:
        store = ExperimentStore.open(run_dir)
        report = store.report()
    except ExperimentStoreError as exc:
        return {
            "boundary": "local",
            "status": "blocked",
            "reason": exc.reason,
            "ready_for_calls": False,
        }

    summary = _write_run_summary(store)
    return {
        "boundary": "local",
        "status": "reported",
        "run_id": str(report.run_id),
        "report": {
            "implementation": report.implementation.value,
            "replay": report.replay.value,
            "provider_comparison": report.provider_comparison.value,
            "ten_percent_goal": report.ten_percent_goal.value,
            "phone_qualification": report.phone_qualification.value,
            "technical_accepted": report.technical_accepted,
        },
        "run_summary_path": str(summary),
        "ready_for_calls": False,
    }


def _find_artifact(store: ExperimentStore, kind: str) -> ArtifactReceipt | None:
    with store._locked() as handle:
        receipts, _ = store._verified(handle)
    for receipt in receipts:
        if isinstance(receipt, ArtifactReceipt) and receipt.kind == kind:
            return receipt
    return None


def _write_run_summary(store: ExperimentStore) -> Path:
    """Map sealed artifact kinds to V3 report names and write run-summary.json."""
    mapping: dict[str, str] = {}
    with store._locked() as handle:
        receipts, _ = store._verified(handle)
    for receipt in receipts:
        if not isinstance(receipt, ArtifactReceipt):
            continue
        kind = receipt.kind
        if kind == "benchmark-raw-pairs":
            mapping["latency-pairs.json"] = receipt.path
        elif kind == "tts-compare-summary":
            mapping["tts-comparison.json"] = receipt.path
        elif kind == "asset-build-summary":
            mapping["asset-comparison.json"] = receipt.path
        elif kind == "profile-baseline":
            mapping["profile-baseline.json"] = receipt.path
            mapping["cases.jsonl"] = receipt.path
        elif kind == "profile-candidate":
            mapping["profile-candidate.json"] = receipt.path
            mapping["cases.jsonl"] = receipt.path
        elif kind == "authorization-use":
            mapping["authorization-use.json"] = receipt.path

    summary = {
        "run_id": str(store.manifest.run_id),
        "manifest_sha256": store.manifest_sha256,
        "artifact_files": mapping,
    }
    path = store.run_dir / "run-summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    path.chmod(0o600)
    return path


def _write_technical_acceptance(
    store: ExperimentStore,
    result: acceptance.AcceptanceResult,
    sources: dict[str, object],
    *,
    acceptance_kind: str = "benchmark",
) -> Path:
    """Write the private technical-acceptance.json decision into the run dir."""
    digest = hashlib.sha256(store.manifest_sha256.encode("ascii")).hexdigest()
    payload = {
        "run_id": str(store.manifest.run_id),
        "manifest_sha256": store.manifest_sha256,
        "decision_digest": digest,
        "technical_accepted": result.accepted,
        "acceptance_kind": acceptance_kind,
        "improvement_ratio": result.improvement_ratio,
        "median_improvement": result.median_improvement,
        "per_source_status": sources,
    }
    path = store.run_dir / "technical-acceptance.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    path.chmod(0o600)
    return path


def _validate_evidence_directory(path: Path, label: str) -> dict[str, object]:
    """Open an evidence run directory and return a validation result."""
    if not path.is_dir():
        return {"status": "blocked", "reason": f"{label} directory does not exist"}
    try:
        store = ExperimentStore.open(path)
    except ExperimentStoreError as exc:
        return {"status": "blocked", "reason": f"{label}: {exc.reason}"}
    return {"status": "validated", "store": store}


def _offline_source_status(store: ExperimentStore) -> dict[str, object]:
    report = store.report()
    if report.replay != RunStatus.PASS:
        return {"status": "blocked", "reason": "offline replay stage is not PASS"}
    return {
        "status": "validated",
        "replay": report.replay.value,
        "provider_comparison": report.provider_comparison.value,
        "ten_percent_goal": report.ten_percent_goal.value,
        "phone_qualification": report.phone_qualification.value,
    }


def _tts_source_status(store: ExperimentStore) -> dict[str, object]:
    receipt = _find_artifact(store, "tts-compare-summary")
    if receipt is None:
        return {"status": "blocked", "reason": "tts-compare-summary artifact is missing"}
    report = store.report()
    return {
        "status": "validated",
        "provider_comparison": report.provider_comparison.value,
        "artifact_sequence": receipt.sequence,
    }


def _asset_source_status(store: ExperimentStore) -> dict[str, object]:
    receipt = _find_artifact(store, "asset-build-summary")
    if receipt is None:
        return {"status": "blocked", "reason": "asset-build-summary artifact is missing"}
    return {"status": "validated", "artifact_sequence": receipt.sequence}


def _tool_source_status(store: ExperimentStore) -> dict[str, object]:
    # No dedicated tool-smoke artifact kind is emitted yet.
    if _find_artifact(store, "tool-smoke-summary") is None:
        return {"status": "no_tool_evidence_artifact"}
    return {"status": "validated"}


def _evaluate_sources(
    primary: ExperimentStore,
    provided: list[tuple[str, Path | None]],
) -> tuple[dict[str, object], bool]:
    """Validate provided evidence packages against the primary run."""
    sources: dict[str, object] = {}
    overall_blocked = False
    for label, path in provided:
        if path is None:
            sources[label] = {"status": "not_provided"}
            continue
        validated = _validate_evidence_directory(path, label)
        if validated["status"] != "validated":
            sources[label] = validated
            overall_blocked = True
            continue
        store_result = validated.pop("store")
        ok, reason = _manifest_matches(label, primary.manifest, store_result.manifest)
        if not ok:
            sources[label] = {"status": "blocked", "reason": reason}
            overall_blocked = True
            continue
        if label == "offline":
            sources[label] = _offline_source_status(store_result)
        elif label == "tts":
            sources[label] = _tts_source_status(store_result)
        elif label == "asset":
            sources[label] = _asset_source_status(store_result)
        elif label == "tool":
            sources[label] = _tool_source_status(store_result)
        if sources[label].get("status") != "validated":
            overall_blocked = True
    return sources, overall_blocked


def do_accept(
    run_dir: Path,
    offline_evidence: Path | None = None,
    tts_evidence: Path | None = None,
    asset_evidence: Path | None = None,
    tool_evidence: Path | None = None,
) -> dict[str, object]:
    """Re-validate artifacts and compute acceptance from raw receipts."""
    if not run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")
    try:
        store = ExperimentStore.open(run_dir)
        report = store.report()
    except ExperimentStoreError as exc:
        return {
            "boundary": "structural",
            "status": "blocked",
            "reason": exc.reason,
            "ready_for_calls": False,
        }
    if report.replay != RunStatus.PASS and store.manifest.purpose != RunPurpose.BENCHMARK:
        return {
            "boundary": "structural",
            "status": "blocked",
            "reason": "replay stage is not PASS",
            "ready_for_calls": False,
        }

    provided: list[tuple[str, Path | None]] = [
        ("offline", offline_evidence),
        ("tts", tts_evidence),
        ("asset", asset_evidence),
        ("tool", tool_evidence),
    ]

    if store.manifest.purpose == RunPurpose.BENCHMARK:
        result = acceptance.reevaluate(store)
        sources, overall_blocked = _evaluate_sources(store, provided)
        _write_technical_acceptance(store, result, sources)
        status = "accepted" if (result.accepted and not overall_blocked) else "blocked"
        return {
            "boundary": "structural",
            "status": status,
            "run_id": str(report.run_id),
            "technical_accepted": result.accepted and not overall_blocked,
            "phone_qualification": RunStatus.NOT_RUN.value,
            "median_improvement": result.median_improvement,
            "improvement_ratio": result.improvement_ratio,
            "raw_pairs": result.raw_pairs,
            "reasons": result.reasons,
            "sources": sources,
            "ready_for_calls": False,
        }

    sources, overall_blocked = _evaluate_sources(store, provided)
    # Non-benchmark purposes are structural-only; technical acceptance semantics
    # (technical_accepted=true) come only from a real benchmark evaluation.
    fake_result = acceptance.AcceptanceResult(
        accepted=False,
        median_improvement=None,
        improvement_ratio=IMPROVEMENT_RATIO,
        replay_status=report.replay.value,
        benchmark_status=report.ten_percent_goal.value,
        phone_qualification=report.phone_qualification.value,
        raw_pairs=0,
        reasons=[],
    )
    _write_technical_acceptance(store, fake_result, sources, acceptance_kind="structural_only")

    if overall_blocked:
        return {
            "boundary": "structural",
            "status": "blocked",
            "run_id": str(report.run_id),
            "technical_accepted": False,
            "phone_qualification": RunStatus.NOT_RUN.value,
            "sources": sources,
            "ready_for_calls": False,
        }

    # Multi-source acceptance still does not claim technical acceptance.
    return {
        "boundary": "structural",
        "status": "accepted",
        "run_id": str(report.run_id),
        "technical_accepted": False,
        "phone_qualification": RunStatus.NOT_RUN.value,
        "sources": sources,
        "ready_for_calls": False,
    }


def _load_grant(grant_file: Path) -> ExperimentGrant:
    """Load a JSON grant file into an immutable ExperimentGrant."""
    if not grant_file.is_file():
        raise CLIError("grant file is missing", status="blocked", boundary="provider")
    try:
        raw = json.loads(grant_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CLIError(
            f"invalid grant file: {exc}", status="blocked", boundary="provider"
        ) from exc

    try:
        purpose = RunPurpose(raw.get("purpose"))
        created_at = datetime.fromisoformat(raw["created_at"])
        expires_at = datetime.fromisoformat(raw["expires_at"])
        hosts = frozenset(raw.get("hosts", []))
        grant = ExperimentGrant(
            grant_id=raw["grant_id"],
            purpose=purpose,
            created_at=created_at,
            expires_at=expires_at,
            reference_sha256=raw["reference_sha256"],
            source_sha256=raw["source_sha256"],
            baseline_profile_sha256=raw["baseline_profile_sha256"],
            candidate_profile_sha256=raw["candidate_profile_sha256"],
            corpus_sha256=raw["corpus_sha256"],
            voice_sha256=raw["voice_sha256"],
            llm_model=raw["llm_model"],
            stt_model=raw["stt_model"],
            tts_model=raw["tts_model"],
            hosts=hosts,
            max_requests=raw["max_requests"],
            max_seconds=raw["max_seconds"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CLIError(
            f"invalid grant values: {exc}", status="blocked", boundary="structural"
        ) from exc

    if purpose not in {RunPurpose.ASSETS, RunPurpose.TTS, RunPurpose.BENCHMARK}:
        raise CLIError(
            "grant purpose is not authorized for this command",
            status="blocked",
            boundary="structural",
        )
    if expires_at <= datetime.now(timezone.utc):
        raise CLIError("grant is expired", status="blocked", boundary="structural")
    return grant


def _provider_not_implemented(command: str) -> dict[str, object]:
    return {
        "boundary": "provider",
        "status": "blocked",
        "command": command,
        "reason": "provider_experiment_requires_grant",
        "ready_for_calls": False,
    }


async def _async_build_assets(
    store: ExperimentStore,
    gate: ProviderGate,
    transport: "Callable[..., Awaitable[bytes]] | None",
) -> dict[str, object]:
    from . import assets, tts_compare

    try:
        result = await assets.build_asset_package(store, gate, transport)
    except tts_compare.TTSCompareError as exc:
        raise CLIError(
            f"TTS comparison failed: {exc}", status="blocked", boundary="provider"
        ) from exc
    return {
        "boundary": "provider",
        "status": "pass",
        "stage": RunStage.PROVIDER_COMPARISON.value,
        "run_id": str(store.manifest.run_id),
        "manifest_path": str(result.manifest_path),
        "manifest_sha256": result.manifest_sha256,
        "overall_winner": {
            "voice_id": result.overall_winner.voice_id,
            "model_id": result.overall_winner.model_id,
            "schedule_id": result.overall_winner.schedule_id,
            "speed": result.overall_winner.speed,
        },
        "report_digest": result.report_digest,
        "ready_for_calls": False,
    }


async def _async_tts_compare(
    store: ExperimentStore,
    gate: ProviderGate,
    transport: "Callable[..., Awaitable[bytes]] | None",
) -> dict[str, object]:
    from . import tts_compare

    try:
        report = await tts_compare.run_tts_grid(store, gate, transport)
    except tts_compare.TTSCompareError as exc:
        raise CLIError(
            f"TTS comparison failed: {exc}", status="blocked", boundary="provider"
        ) from exc
    return {
        "boundary": "provider",
        "status": "pass",
        "stage": RunStage.PROVIDER_COMPARISON.value,
        "run_id": str(store.manifest.run_id),
        "overall_winner": {
            "voice_id": report.overall_winner.voice_id,
            "model_id": report.overall_winner.model_id,
            "schedule_id": report.overall_winner.schedule_id,
            "speed": report.overall_winner.speed,
        },
        "report_digest": report.digest,
        "ready_for_calls": False,
    }


async def _async_benchmark(
    store: ExperimentStore,
    gate: ProviderGate,
    transport: "Callable[..., Awaitable[bytes]] | None",
) -> dict[str, object]:
    from . import benchmark

    identity = getattr(transport, "transport_identity", None)
    real = (
        isinstance(identity, str)
        and identity != ""
        and identity != "stub.transport.unverified"
    )
    evidence_origin = (
        EvidenceOrigin.REAL_PROVIDER if real else EvidenceOrigin.COMPOSED_FAKE_BOUNDARIES
    )
    transport_identity = identity if real else "stub.transport.unverified"
    result = await benchmark.run_benchmark(
        store,
        gate,
        transport,
        evidence_origin=evidence_origin,
        transport_identity=transport_identity,
        provider_profile=None,
    )
    return {
        "boundary": "provider",
        "status": "pass" if result.accepted else "fail",
        "run_id": result.run_id,
        "stage": RunStage.TEN_PERCENT.value,
        "median_improvement": result.median_improvement,
        "improvement_ratio": result.improvement_ratio,
        "raw_pairs": len(result.rounds),
        "ready_for_calls": False,
    }


def do_build_assets(
    run_dir: Path,
    grant_file: Path | None,
    transport: "Callable[..., Awaitable[bytes]] | None" = None,
) -> dict[str, object]:
    """Build verified fixed-audio assets under the run directory."""
    if not run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")
    if grant_file is None:
        raise CLIError(
            "build-assets requires a grant file", status="blocked", boundary="provider"
        )
    if transport is None:
        raise CLIError(
            "provider transport not configured", status="blocked", boundary="provider"
        )
    store = ExperimentStore.open(run_dir)
    grant = _load_grant(grant_file)
    if grant.purpose is not RunPurpose.ASSETS:
        raise CLIError("grant purpose is not assets", status="fail", boundary="provider")
    gate = ProviderGate(grant, store.manifest)
    return asyncio.run(_async_build_assets(store, gate, transport))


def do_tts_compare(
    run_dir: Path,
    grant_file: Path | None,
    transport: "Callable[..., Awaitable[bytes]] | None" = None,
) -> dict[str, object]:
    """Run the TTS comparison grid and record the report in the run."""
    if not run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")
    if grant_file is None:
        raise CLIError(
            "tts-compare requires a grant file", status="blocked", boundary="provider"
        )
    if transport is None:
        raise CLIError(
            "provider transport not configured", status="blocked", boundary="provider"
        )
    store = ExperimentStore.open(run_dir)
    grant = _load_grant(grant_file)
    if grant.purpose is not RunPurpose.TTS:
        raise CLIError("grant purpose is not tts", status="fail", boundary="provider")
    gate = ProviderGate(grant, store.manifest)
    return asyncio.run(_async_tts_compare(store, gate, transport))


def do_benchmark(
    run_dir: Path,
    grant_file: Path | None,
    transport: "Callable[..., Awaitable[bytes]] | None" = None,
) -> dict[str, object]:
    """Run the paired baseline/candidate benchmark and record raw pairs."""
    if not run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")
    if grant_file is None:
        raise CLIError(
            "benchmark requires a grant file", status="blocked", boundary="provider"
        )
    if transport is None:
        raise CLIError(
            "provider transport not configured", status="blocked", boundary="provider"
        )
    store = ExperimentStore.open(run_dir)
    grant = _load_grant(grant_file)
    if grant.purpose is not RunPurpose.BENCHMARK:
        raise CLIError("grant purpose is not benchmark", status="fail", boundary="provider")
    gate = ProviderGate(grant, store.manifest)
    return asyncio.run(_async_benchmark(store, gate, transport))


def _command_purpose(command: str) -> RunPurpose:
    return {
        "build-assets": RunPurpose.ASSETS,
        "tts-compare": RunPurpose.TTS,
        "benchmark": RunPurpose.BENCHMARK,
    }[command]


def _grid_spec_for(command: str) -> dict[str, int]:
    """Grid dimensions used by plan_dry_run for the supported commands."""
    from voice_agent.services.fixed_utterances import FIXED_UTTERANCES

    from .tts_compare import DEFAULT_GRID

    if command == "build-assets":
        return {"fixed_texts": len(FIXED_UTTERANCES)}
    if command == "tts-compare":
        return {
            "fixed_texts": len(FIXED_UTTERANCES),
            "grid_variants": len(DEFAULT_GRID),
        }
    if command == "benchmark":
        return {}
    return {}


def _handle_provider_command(
    command: str,
    args: argparse.Namespace,
    do_func: "Callable[[Path, Path | None, AsyncTransport | None], dict[str, object]]",
) -> dict[str, object]:
    """Implement the --execute/--run ladder for provider-facing commands.

    Without ``--execute`` the command preserves its existing fail-closed
    behavior.  With ``--execute`` a valid grant is required; the dry-run plan
    is returned unless ``--run`` is also present, in which case the real
    provider transport is built and the command is executed.
    """
    if not args.execute:
        # Exact current behavior: blocked exit 4 if grant/transport missing.
        return do_func(args.run_dir, args.grant)

    if args.grant is None:
        return {
            "boundary": "provider",
            "status": "blocked",
            "command": command,
            "reason": "provider_experiment_requires_grant",
            "ready_for_calls": False,
        }

    grant = _load_grant(args.grant)
    if not args.run_dir.is_dir():
        raise CLIError("run directory does not exist", status="fail")
    store = ExperimentStore.open(args.run_dir)
    purpose = _command_purpose(command)
    grid_spec = _grid_spec_for(command)
    plan = plan_dry_run(grant, store.manifest, purpose, grid_spec)

    if not args.run:
        return {
            "boundary": "provider",
            "status": "planned",
            "mode": "dry-run",
            "command": command,
            "purpose": purpose.value,
            "ready_for_calls": False,
            "plan": plan,
        }

    try:
        transport = build_real_transport(grant, purpose, store.manifest)
    except (ProviderTransportError, ProviderTransportCapError) as exc:
        raise CLIError(str(exc), status="blocked", boundary="provider") from exc
    result = do_func(args.run_dir, args.grant, transport=transport)
    result["plan"] = plan
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_runtime_experiment.py",
        description="Prepare, replay, report and accept bounded runtime experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Create a new isolated experiment run")
    prepare.add_argument("--run-dir", type=Path, required=True)
    prepare.add_argument("--reference", type=Path, required=True)
    prepare.add_argument("--purpose", choices=[p.value for p in RunPurpose], default="offline")
    prepare.add_argument("--grant", type=Path, help="Grant file authorizing a provider purpose")

    replay = subparsers.add_parser("replay", help="Replay a corpus partition without network")
    replay.add_argument("--run-dir", type=Path, required=True)
    replay.add_argument("--profile", required=True)
    replay.add_argument("--partition", required=True)

    report = subparsers.add_parser("report", help="Re-validate run artifacts and print report")
    report.add_argument("--run-dir", type=Path, required=True)

    accept = subparsers.add_parser("accept", help="Accept structural evidence (offline only)")
    accept.add_argument("--run-dir", type=Path, required=True)
    accept.add_argument("--offline-evidence", type=Path, help="Offline run directory evidence")
    accept.add_argument("--tts-evidence", type=Path, help="TTS comparison run directory evidence")
    accept.add_argument("--asset-evidence", type=Path, help="Asset build run directory evidence")
    accept.add_argument("--tool-evidence", type=Path, help="Tool smoke run directory evidence")

    for name in ("build-assets", "tts-compare", "benchmark"):
        cmd = subparsers.add_parser(name, help=f"Provider experiment: {name} (requires grant)")
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument(
            "--grant", type=Path, help="Grant file authorizing this provider experiment"
        )
        cmd.add_argument("--providers", action="store_true", help="Reserved for future opt-in")
        cmd.add_argument(
            "--execute",
            action="store_true",
            help="Dry-run the provider plan before committing any paid dispatch",
        )
        cmd.add_argument(
            "--run",
            action="store_true",
            help="After dry-run, build the real transport and execute the command",
        )

    return parser


def _exit_code(result: dict[str, object]) -> int:
    """Map CLI JSON result to S6 exit taxonomy."""
    status = result.get("status")
    if status in {"prepared", "pass", "reported", "accepted", "planned"}:
        return 0
    # Status 'fail' from argparse/validation errors.
    if status == "fail":
        return 2
    if status == "blocked":
        boundary = result.get("boundary", "local")
        reason = str(result.get("reason", "")).lower()
        # Provider authorization/resource failures.
        if boundary == "provider" or any(
            term in reason for term in ("grant", "transport", "provider")
        ):
            return 4
        return 3
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = do_prepare(
                args.run_dir,
                args.reference,
                RunPurpose(args.purpose),
                grant_file=args.grant,
            )
        elif args.command == "replay":
            result = do_replay(args.run_dir, args.profile, args.partition)
        elif args.command == "report":
            result = do_report(args.run_dir)
        elif args.command == "accept":
            result = do_accept(
                args.run_dir,
                offline_evidence=args.offline_evidence,
                tts_evidence=args.tts_evidence,
                asset_evidence=args.asset_evidence,
                tool_evidence=args.tool_evidence,
            )
        elif args.command == "build-assets":
            result = _handle_provider_command("build-assets", args, do_build_assets)
        elif args.command == "tts-compare":
            result = _handle_provider_command("tts-compare", args, do_tts_compare)
        elif args.command == "benchmark":
            result = _handle_provider_command("benchmark", args, do_benchmark)
        else:  # pragma: no cover - argparse prevents this
            raise CLIError(f"unknown command: {args.command}")
    except CLIError as exc:
        _json_out({
            "boundary": exc.boundary,
            "status": exc.status,
            "reason": exc.message,
            "ready_for_calls": False,
        })
        if exc.status == "fail":
            return 2
        if exc.status == "blocked":
            return 4 if exc.boundary == "provider" else 3
        return 1
    except ExperimentStoreError as exc:
        _json_out({
            "boundary": "local",
            "status": "blocked",
            "reason": exc.reason,
            "ready_for_calls": False,
        })
        return 3
    except Exception as exc:
        _json_out({
            "boundary": "local",
            "status": "blocked",
            "reason": type(exc).__name__,
            "ready_for_calls": False,
        })
        return 3

    _json_out(result)
    return _exit_code(result)


if __name__ == "__main__":  # pragma: no cover - covered by subprocess tests
    raise SystemExit(main())
