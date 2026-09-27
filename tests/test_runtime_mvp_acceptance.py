from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from voice_agent.runtime_experiments.acceptance import AcceptanceError, reevaluate_from_directory
from voice_agent.runtime_experiments.benchmark import run_benchmark as run_benchmark_direct
from voice_agent.runtime_experiments.cli import (
    CLIError,
    _load_grant,
    do_accept,
    do_benchmark,
    do_prepare,
)
from voice_agent.runtime_experiments.models import EvidenceOrigin, RunPurpose
from voice_agent.runtime_experiments.providers import ProviderGate
from voice_agent.runtime_experiments.store import ExperimentStore

REPO_ROOT = Path(__file__).resolve().parents[1]


_BASELINE_MS = 1000.0
_CANDIDATE_PASS_MS = 895.0
_CANDIDATE_99_MS = 901.0


def _valid_response(text: str) -> bytes:
    return json.dumps({"text": text, "pcm_nonempty": True}).encode("utf-8")


class BenchmarkStub:
    """Caller-supplied stub that returns a valid payload per case."""

    def __init__(self, candidate_ms: float = _CANDIDATE_PASS_MS) -> None:
        self.candidate_ms = candidate_ms
        self.calls: list[dict[str, object]] = []

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        request = json.loads(data)
        sleep_ms = _BASELINE_MS if request["profile"] == "baseline" else self.candidate_ms
        await asyncio.sleep(sleep_ms / 1000.0)
        case_id = request["case_id"]
        if case_id == "P01":
            text = "Recife"
        elif case_id == "P02":
            text = "A viagem terá planejamento, deslocamento e descanso."
        elif case_id == "P03":
            text = "Primeiro, organize os documentos. Depois, confira os horários."
        elif case_id == "P04":
            text = "A pessoa pode falar, corrigir uma informação e continuar a conversa."
        else:
            text = "warm-up"
        return _valid_response(text)


class FailingRoundStub:
    """Stub that fails one specific round to exercise missing-pair rejection."""

    def __init__(self, fail_round: int) -> None:
        self.fail_round = fail_round
        self.calls: list[dict[str, object]] = []

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        request = json.loads(data)
        if request["round_index"] == self.fail_round:
            raise ConnectionError("simulated benchmark socket failure")
        sleep_ms = _BASELINE_MS if request["profile"] == "baseline" else _CANDIDATE_PASS_MS
        await asyncio.sleep(sleep_ms / 1000.0)
        case_id = request["case_id"]
        if case_id == "P01":
            text = "Recife"
        elif case_id == "P02":
            text = "A viagem terá planejamento, deslocamento e descanso."
        elif case_id == "P03":
            text = "Primeiro, organize os documentos. Depois, confira os horários."
        elif case_id == "P04":
            text = "A pessoa pode falar, corrigir uma informação e continuar a conversa."
        else:
            text = "warm-up"
        return _valid_response(text)


class WrongTextStub:
    """Stub returning a valid payload with wrong text -> pair invalid."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        request = json.loads(data)
        sleep_ms = _BASELINE_MS if request["profile"] == "baseline" else _CANDIDATE_PASS_MS
        await asyncio.sleep(sleep_ms / 1000.0)
        return _valid_response("resposta totalmente errada")


def _write_reference(reference_dir: Path, *, purpose: str = "offline") -> None:
    reference_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = reference_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cases_source = REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "cases.json"
    cases_data = cases_source.read_bytes()
    (inputs_dir / "cases").write_bytes(cases_data)
    latency_source = REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "latency_cases.json"
    latency_data = latency_source.read_bytes()
    (inputs_dir / "latency-cases").write_bytes(latency_data)
    corpus_sha256 = hashlib.sha256(cases_data).hexdigest()
    latency_sha256 = hashlib.sha256(latency_data).hexdigest()
    manifest = {
        "reference_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "baseline_profile_sha256": "c" * 64,
        "candidate_profile_sha256": "d" * 64,
        "corpus_sha256": corpus_sha256,
        "voice_sha256": "e" * 64,
        "llm_model": "test-llm",
        "stt_model": "test-stt",
        "tts_model": "test-tts",
        "corpus": "cases",
        "purpose": purpose,
        "inputs": [
            {"name": "cases", "sha256": corpus_sha256},
            {"name": "latency-cases", "sha256": latency_sha256},
        ],
    }
    (reference_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _reference_dir(run_dir: Path) -> Path:
    return run_dir.parent / "reference"


def _make_grant_file(reference_dir: Path, tmp_path: Path, *, purpose: str) -> Path:
    ref = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    grant = {
        "grant_id": f"grant-{purpose}",
        "purpose": purpose,
        "created_at": now.isoformat(),
        "expires_at": (now + timedelta(hours=1)).isoformat(),
        "reference_sha256": ref["reference_sha256"],
        "source_sha256": ref["source_sha256"],
        "baseline_profile_sha256": ref["baseline_profile_sha256"],
        "candidate_profile_sha256": ref["candidate_profile_sha256"],
        "corpus_sha256": ref["corpus_sha256"],
        "voice_sha256": ref["voice_sha256"],
        "llm_model": ref["llm_model"],
        "stt_model": ref["stt_model"],
        "tts_model": ref["tts_model"],
        "hosts": ["api.cartesia.ai"],
        "max_requests": 100,
        "max_seconds": 3600.0,
    }
    path = tmp_path / f"grant-{purpose}.json"
    path.write_text(json.dumps(grant), encoding="utf-8")
    return path


def _prepare_benchmark_run(run_dir: Path, tmp_path: Path) -> Path:
    reference = _reference_dir(run_dir)
    _write_reference(reference, purpose="benchmark")
    grant_path = _make_grant_file(reference, tmp_path, purpose="benchmark")
    do_prepare(run_dir, reference / "manifest.json", RunPurpose.BENCHMARK, grant_file=grant_path)
    return grant_path


def _make_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts' }"
    env["OPENAI_API_KEY"] = "offline-test-only"
    env["TWILIO_ACCOUNT_SID"] = "AC00000000000000000000000000000000"
    env["TWILIO_AUTH_TOKEN"] = "inert-auth-token"
    return env


def _sample_dict(
    profile: str,
    case_id: str,
    round_index: int,
    order: int,
    ms: float,
    origin: EvidenceOrigin = EvidenceOrigin.REAL_PROVIDER,
) -> dict[str, object]:
    return {
        "profile": profile,
        "case_id": case_id,
        "round_index": round_index,
        "order": order,
        "wall_ms": round(ms, 3),
        "first_useful_ms": round(ms, 3),
        "origin": origin.value,
        "transport_identity": "test-fixture",
        "complete": True,
        "cache_state": "warm",
        "reason": None,
    }


def _pair_dict(
    round_index: int,
    case_id: str,
    baseline_ms: float,
    candidate_ms: float,
) -> dict[str, object]:
    return {
        "round_index": round_index,
        "case_id": case_id,
        "baseline_first": True,
        "baseline": _sample_dict("baseline", case_id, round_index, 0, baseline_ms),
        "candidate": _sample_dict("candidate", case_id, round_index, 1, candidate_ms),
        "improvement": round((baseline_ms - candidate_ms) / baseline_ms, 3),
    }


def _forge_real_provider_run(tmp_path: Path, *, pass_accept: bool = True) -> Path:
    """Forge a sealed benchmark run with real-provider samples.

    This is a test fixture, not a real benchmark.  It validates the acceptance
    re-evaluator with declared real-provider provenance and plausible transport
    identity, exercising the threshold logic end-to-end.
    """
    run_dir = tmp_path / f"forged-run-{'pass' if pass_accept else 'fail'}"
    reference = tmp_path / "forged-reference"
    _write_reference(reference, purpose="benchmark")
    latency_path = reference / "inputs" / "latency-cases"
    latency_data = latency_path.read_bytes()
    latency_sha256 = hashlib.sha256(latency_data).hexdigest()
    manifest_obj = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    manifest_obj["purpose"] = "benchmark"
    manifest_obj["inputs"] = [
        {"name": "cases", "sha256": manifest_obj["inputs"][0]["sha256"]},
        {"name": "latency-cases", "sha256": latency_sha256},
    ]
    (reference / "manifest.json").write_text(json.dumps(manifest_obj), encoding="utf-8")
    grant_path = _make_grant_file(reference, tmp_path, purpose="benchmark")
    do_prepare(run_dir, reference / "manifest.json", RunPurpose.BENCHMARK, grant_file=grant_path)

    baseline_ms = 1000.0
    candidate_ms = 800.0 if pass_accept else 950.0
    pairs: list[dict[str, object]] = []
    for round_index in range(1, 6):
        for case_index, case_id in enumerate(("P01", "P02", "P03", "P04")):
            # Deterministic alternation from seed 20260923.
            baseline_first = (round_index + case_index) % 2 == 1
            b_order, c_order = (0, 1) if baseline_first else (1, 0)
            pair = {
                "round_index": round_index,
                "case_id": case_id,
                "baseline_first": baseline_first,
                "baseline": _sample_dict(
                    "baseline", case_id, round_index, b_order, baseline_ms
                ),
                "candidate": _sample_dict(
                    "candidate", case_id, round_index, c_order, candidate_ms
                ),
                "improvement": round(
                    (baseline_ms - candidate_ms) / baseline_ms, 3
                ),
            }
            pairs.append(pair)

    store = ExperimentStore.open(run_dir)
    payload = {
        "improvement_ratio": 0.90,
        "warm_up": [],
        "pairs": pairs,
        "failures": [],
        "median_improvement": round((baseline_ms - candidate_ms) / baseline_ms, 3),
        "accepted": False,
        "provider_profile": "fixture-profile",
    }
    store.add_artifact(
        "benchmark-raw-pairs",
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        EvidenceOrigin.REAL_PROVIDER,
    )
    return run_dir


def test_complete_paired_real_evidence_meets_exact_threshold(tmp_path: Path) -> None:
    # A stub transport without real-provider declaration is not countable.
    run_dir = tmp_path / "run"
    grant_path = _prepare_benchmark_run(run_dir, tmp_path)
    stub = BenchmarkStub(candidate_ms=_CANDIDATE_PASS_MS)

    result = do_benchmark(run_dir, grant_path, transport=stub)
    # The worker records all pairs, but origin is composed-fake-boundaries.
    assert result["status"] == "fail"
    assert result["raw_pairs"] == 20
    # 2 warm-up per arm + 5 rounds * 4 cases * 2 samples = 44 total samples.
    assert len(stub.calls) == 44

    # do_accept refuses because the declared origin is not real-provider.
    accepted = do_accept(run_dir)
    assert accepted["status"] == "blocked"
    assert accepted["technical_accepted"] is False
    assert any("real-provider" in r.lower() for r in accepted["reasons"])

    # Fixture-forged sealed run with real-provider provenance exercises threshold.
    forged = _forge_real_provider_run(tmp_path, pass_accept=True)
    forged_accepted = do_accept(forged)
    assert forged_accepted["status"] == "accepted"
    assert forged_accepted["technical_accepted"] is True
    assert forged_accepted["phone_qualification"] == "NOT_RUN"
    assert forged_accepted["ready_for_calls"] is False
    assert forged_accepted["improvement_ratio"] == 0.90
    assert forged_accepted["raw_pairs"] == 20

    # Below-threshold fixture is refused.
    forged_fail = _forge_real_provider_run(tmp_path, pass_accept=False)
    fail_accepted = do_accept(forged_fail)
    assert fail_accepted["status"] == "blocked"
    assert fail_accepted["technical_accepted"] is False


def test_below_threshold_missing_pair_filler_fake_or_drift_is_not_accepted(
    tmp_path: Path,
) -> None:
    # Below-threshold fixture: rejected.
    run_dir = _forge_real_provider_run(tmp_path, pass_accept=False)
    accepted = do_accept(run_dir)
    assert accepted["status"] == "blocked"
    assert accepted["technical_accepted"] is False

    # Missing pair: round 3 fails, incomplete benchmark is rejected and visible.
    run_dir2 = tmp_path / "run2"
    grant_path2 = _prepare_benchmark_run(run_dir2, tmp_path)
    missing_stub = FailingRoundStub(fail_round=3)
    result2 = do_benchmark(run_dir2, grant_path2, transport=missing_stub)
    assert result2["status"] == "fail"
    assert result2["raw_pairs"] < 20
    accepted2 = do_accept(run_dir2)
    assert accepted2["status"] == "blocked"
    assert any("incomplete" in r.lower() for r in accepted2["reasons"])

    # Fake origin: synthetic artifact cannot satisfy provider-evidence rule.
    run_dir3 = tmp_path / "run3"
    grant_path3 = _prepare_benchmark_run(run_dir3, tmp_path)
    store3 = ExperimentStore.open(run_dir3)
    gate3 = ProviderGate(_load_grant(grant_path3), store3.manifest)
    asyncio.run(run_benchmark_direct(
        store3,
        gate3,
        None,
        evidence_origin=EvidenceOrigin.SYNTHETIC,
        transport_identity="none",
    ))
    accepted3 = do_accept(run_dir3)
    assert accepted3["status"] == "blocked"
    assert any(
        "real-provider" in r.lower() or "incomplete" in r.lower()
        for r in accepted3["reasons"]
    )

    # Tampered/drifted control: corrupt artifact hash is refused by the store.
    run_dir4 = tmp_path / "run4"
    grant_path4 = _prepare_benchmark_run(run_dir4, tmp_path)
    do_benchmark(run_dir4, grant_path4, transport=BenchmarkStub())
    artifact_path4 = next(run_dir4.glob("artifacts/*.bin"))
    artifact_path4.write_bytes(b"tampered")
    with pytest.raises(AcceptanceError):
        reevaluate_from_directory(run_dir4)


def test_red_first_invalid_text_payload_refuses_pair(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_benchmark_run(run_dir, tmp_path)
    result = do_benchmark(run_dir, grant_path, transport=WrongTextStub())
    assert result["status"] == "fail"
    assert result["raw_pairs"] < 20
    accepted = do_accept(run_dir)
    assert accepted["status"] == "blocked"
    assert any("incomplete" in r.lower() for r in accepted["reasons"])


def test_benchmark_cli_without_transport_is_blocked(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_benchmark_run(run_dir, tmp_path)
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "benchmark",
        "--run-dir",
        str(run_dir),
        "--grant",
        str(grant_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_make_env(),
    )
    assert completed.returncode == 4
    out = json.loads(completed.stdout)
    assert out["status"] == "blocked"
    assert "transport" in out["reason"].lower()


def test_tool_smoke_is_separate_run_purpose(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _prepare_benchmark_run(run_dir, tmp_path)
    reference_dir = _reference_dir(run_dir)
    tool_smoke_grant_path = _make_grant_file(reference_dir, tmp_path, purpose="tool-smoke")
    with pytest.raises(CLIError, match="grant purpose is not authorized"):
        do_benchmark(run_dir, tool_smoke_grant_path, transport=BenchmarkStub())
