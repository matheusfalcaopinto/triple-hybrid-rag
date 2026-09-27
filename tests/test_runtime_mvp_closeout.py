"""Task 29 closeout: offline gates, rollback, and honest provider-blocked acceptance.

This module proves the final checkout's default-baseline/opt-in/rollback behavior,
produces fresh CLI receipts under ``/tmp/opencode/task-29-run/``, verifies the
preset and asset paths the runtime loads, and refuses to claim provider
comparison or phone qualification without a valid grant.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from voice_agent.runtime_experiments.cli import (
    do_accept,
    do_build_assets,
    do_prepare,
    do_tts_compare,
)
from voice_agent.runtime_experiments.models import EvidenceOrigin, RunPurpose
from voice_agent.runtime_experiments.store import ExperimentStore
from voice_agent.runtime_experiments.tts_compare import TTSVariant, make_audio
from voice_agent.runtime_profiles import (
    BASELINE_PROFILE,
    DEFAULT_PROFILE_ID,
    load_runtime_profile,
)
from voice_agent.services.fixed_audio import (
    FixedAudioCache,
    FixedAudioMiss,
    FixedAudioMissReason,
    FixedVoiceIdentity,
)
from voice_agent.services.fixed_utterances import FixedUtteranceId

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "voice_runtime_experiment.py"
CASES_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "cases.json"
PRESET_PATH = REPO_ROOT / "profiles" / "voice-runtime" / "mvp-core.json"
TASK_RUN_ROOT = Path("/tmp/opencode/task-29-run")


class _CLIError(Exception):
    pass


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts'}"
    env["OPENAI_API_KEY"] = "offline-test-only"
    env["TWILIO_ACCOUNT_SID"] = "AC00000000000000000000000000000000"
    env["TWILIO_AUTH_TOKEN"] = "inert-auth-token"
    return env


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_env(),
    )
    return completed


def _parse_json(stdout: str) -> dict[str, object]:
    text = stdout.strip()
    try:
        return json.loads(text)  # type: ignore[return-value]
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])  # type: ignore[return-value]
    raise _CLIError("no JSON output from CLI")


def _write_reference(reference_dir: Path) -> None:
    reference_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = reference_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cases_data = CASES_FIXTURE.read_bytes()
    (inputs_dir / "cases").write_bytes(cases_data)
    corpus_sha256 = hashlib.sha256(cases_data).hexdigest()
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
        "purpose": "offline",
        "inputs": [{"name": "cases", "sha256": corpus_sha256}],
    }
    (reference_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _run_local_check(args: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_local.py"), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_env(),
    )
    assert completed.returncode == 0, completed.stderr
    return _parse_json(completed.stdout)


def _experiment_help() -> dict[str, set[str]]:
    top = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=_env(),
    )
    assert top.returncode == 0, top.stderr
    subs = re.search(r"\{([a-z0-9,\-]+)\}", top.stdout)
    assert subs, "no subcommand list found in top-level help"
    commands = subs.group(1).split(",")
    flags: dict[str, set[str]] = {}
    for command in commands:
        out = subprocess.run(
            [sys.executable, str(SCRIPT), command, "--help"],
            capture_output=True, text=True, cwd=str(REPO_ROOT), env=_env(),
        )
        assert out.returncode == 0, out.stderr
        flags[command] = set(re.findall(r"--[a-z][a-z0-9-]*", out.stdout)) | {"--help"}
    return flags


def test_final_paths_default_and_opt_in_rollback(tmp_path: Path) -> None:
    # Default profile is baseline: no preset, no candidate evidence dir.
    default = _run_local_check(["--check-runtime-profile"])
    assert default["profile_id"] == "baseline"
    assert default["structural_status"] == "valid"
    assert default["ready_for_calls"] is False

    # Opt-in to mvp-core requires explicit flag and a fresh evidence dir.
    evidence = tmp_path / "candidate-run"
    candidate = _run_local_check([
        "--check-runtime-profile",
        "--runtime-profile", "mvp-core",
        "--runtime-evidence-dir", str(evidence),
    ])
    assert candidate["profile_id"] == "mvp-core"
    assert candidate["structural_status"] == "valid"
    assert candidate["ready_for_calls"] is False
    assert not evidence.exists()

    # Rollback re-selects baseline; identity must be the module singleton.
    rollback = _run_local_check(["--check-runtime-profile"])
    assert rollback["profile_id"] == "baseline"

    preset_before = PRESET_PATH.read_bytes()
    profile = load_runtime_profile("mvp-core", PRESET_PATH)
    assert profile.profile_id == "mvp-core"
    assert profile.preset is not None
    preset_json = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    assert preset_json["id"] == "mvp-core"
    assert preset_json["schema_version"] == 1
    assert profile.tool_names == (
        "calculate", "get_current_time", "get_customer_by_phone",
        "get_customer_by_id", "get_customer_facts", "get_last_call",
        "get_call_history", "add_customer_fact", "get_pending_tasks",
        "create_task", "wait_for_user", "end_call",
    )
    assert PRESET_PATH.read_bytes() == preset_before

    # The runtime loads fixed audio from audio_assets/runtime-mvp/manifest.json.
    # No real provider grant exists, so the distributed path is currently empty.
    cache = FixedAudioCache(REPO_ROOT / "audio_assets", "runtime-mvp/manifest.json")
    miss = cache.lookup(
        FixedUtteranceId.IDLE_WARNING,
        FixedVoiceIdentity("selected-voice", "selected-model", "a" * 64),
    )
    assert isinstance(miss, FixedAudioMiss)
    assert miss.reason == FixedAudioMissReason.MANIFEST

    # Fresh offline CLI receipts under the mandated closeout directory.
    run_root = TASK_RUN_ROOT
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    reference_dir = run_root / "reference"
    _write_reference(reference_dir)
    run_dir = run_root / "offline"

    prepared = _run_cli([
        "prepare",
        "--run-dir", str(run_dir),
        "--reference", str(reference_dir / "manifest.json"),
        "--purpose", "offline",
    ])
    assert prepared.returncode == 0, prepared.stderr
    prep_out = _parse_json(prepared.stdout)
    assert prep_out["status"] == "prepared"
    assert prep_out["ready_for_calls"] is False

    # Replay all four profile/partition combinations.
    for profile in ("baseline", "mvp-core"):
        for partition in ("calibration", "holdout"):
            replayed = _run_cli([
                "replay",
                "--run-dir", str(run_dir),
                "--profile", profile,
                "--partition", partition,
            ])
            assert replayed.returncode == 0, replayed.stderr
            out = _parse_json(replayed.stdout)
            assert out["status"] == "pass"
            assert out["failures"] == 0
            assert out["ready_for_calls"] is False

    reported = _run_cli(["report", "--run-dir", str(run_dir)])
    assert reported.returncode == 0, reported.stderr
    report = _parse_json(reported.stdout)
    assert report["status"] == "reported"
    assert report["report"]["replay"] == "PASS"
    # Provider comparison and benchmark were never run; phone remains NOT_RUN.
    assert report["report"]["provider_comparison"] == "NOT_RUN"
    assert report["report"]["ten_percent_goal"] == "NOT_RUN"
    assert report["report"]["phone_qualification"] == "NOT_RUN"
    assert report["report"]["technical_accepted"] is False

    accepted = _run_cli(["accept", "--run-dir", str(run_dir)])
    assert accepted.returncode == 0, accepted.stderr
    accept_out = _parse_json(accepted.stdout)
    assert accept_out["boundary"] == "structural"
    assert accept_out["status"] == "accepted"
    assert accept_out["technical_accepted"] is False
    assert accept_out["phone_qualification"] == "NOT_RUN"
    assert accept_out["ready_for_calls"] is False

    # Non-benchmark acceptance must never write a true technical_accepted file.
    tech_path = run_dir / "technical-acceptance.json"
    tech_doc = json.loads(tech_path.read_text(encoding="utf-8"))
    assert tech_doc["technical_accepted"] is False
    assert tech_doc["acceptance_kind"] == "structural_only"

    # Effective input hashes must match what the receipt chain recorded.
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["inputs"]:
        actual = hashlib.sha256((run_dir / "inputs" / item["name"]).read_bytes()).hexdigest()
        assert actual == item["sha256"], item["name"]

    # Record the honest provider-blocked comparison shape for a future operator.
    benchmark_cmd = (
        "prepare --run-dir $E/acceptance-run --reference $E/reference/manifest.json "
        "--purpose benchmark --grant $E/authorizations/benchmark.json"
    )
    benchmark_provider = (
        "benchmark --run-dir $E/acceptance-run --grant $E/authorizations/benchmark.json"
    )
    assets_cmd = (
        "prepare --run-dir $E/assets-run --reference $E/reference/manifest.json "
        "--purpose assets --grant $E/authorizations/assets.json"
    )
    build_assets = (
        "build-assets --run-dir $E/assets-run --grant $E/authorizations/assets.json"
    )
    tts_cmd = (
        "prepare --run-dir $E/tts-run --reference $E/reference/manifest.json "
        "--purpose tts --grant $E/authorizations/tts.json"
    )
    tts_compare = (
        "tts-compare --run-dir $E/tts-run --grant $E/authorizations/tts.json"
    )
    not_run_doc = {
        "status": "NOT_RUN",
        "reason": "no_valid_grant_in_environment",
        "exact_cli_invocations": [
            benchmark_cmd, benchmark_provider, assets_cmd, build_assets, tts_cmd, tts_compare,
        ],
        "required_grant_shape": {
            "grant_id": "string",
            "purpose": "assets | tts | benchmark",
            "created_at": "ISO-8601 datetime with timezone",
            "expires_at": "ISO-8601 datetime with timezone",
            "reference_sha256": "64 hex chars",
            "source_sha256": "64 hex chars",
            "baseline_profile_sha256": "64 hex chars",
            "candidate_profile_sha256": "64 hex chars",
            "corpus_sha256": "64 hex chars",
            "voice_sha256": "64 hex chars",
            "llm_model": "string",
            "stt_model": "string",
            "tts_model": "string",
            "hosts": ["approved.host.example"],
            "max_requests": "int >= 0",
            "max_seconds": "float > 0",
        },
        "selected_preset": str(PRESET_PATH),
        "selected_preset_digest": hashlib.sha256(PRESET_PATH.read_bytes()).hexdigest(),
        "distributed_asset_manifest": "audio_assets/runtime-mvp/manifest.json",
        "asset_manifest_state": "missing_pending_provider_grant",
        "transport_requirement": (
            "Provider commands additionally require a caller-supplied transport; "
            "no local test constructs one, so a valid grant alone remains blocked "
            "(see tests/test_runtime_tts_experiments.py::"
            "test_cli_build_assets_without_transport_is_blocked and "
            "tests/test_runtime_mvp_acceptance.py::"
            "test_benchmark_cli_without_transport_is_blocked)."
        ),
    }
    not_run_path = run_root / "provider-comparison-NOT_RUN.json"
    not_run_path.write_text(json.dumps(not_run_doc, indent=2), encoding="utf-8")

    real_flags = _experiment_help()
    for command_line in not_run_doc["exact_cli_invocations"]:
        tokens = command_line.split()
        sub = tokens[0]
        used = {t for t in tokens if t.startswith("--")}
        unknown = used - real_flags[sub]
        assert not unknown, f"{sub}: recorded flags absent from --help: {unknown}"

    # Prove the default profile singleton is unchanged after candidate inspection.
    assert load_runtime_profile() is BASELINE_PROFILE
    assert DEFAULT_PROFILE_ID == "baseline"


def test_unqualified_or_modified_run_cannot_be_closed_as_accepted(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir)

    # A benchmark-purpose run cannot be prepared without an authorized grant.
    unqualified = tmp_path / "unqualified"
    missing_grant = _run_cli([
        "prepare",
        "--run-dir", str(unqualified),
        "--reference", str(reference_dir / "manifest.json"),
        "--purpose", "benchmark",
    ])
    assert missing_grant.returncode != 0
    out = _parse_json(missing_grant.stdout)
    assert out["status"] == "blocked"
    assert "grant" in out["reason"].lower()
    assert not unqualified.exists()

    # Provider commands are blocked without grant/transport (exit 4).
    for command in ("build-assets", "tts-compare", "benchmark"):
        run_dir = tmp_path / f"blocked-{command}"
        _write_reference(reference_dir)
        prep = _run_cli([
            "prepare",
            "--run-dir", str(run_dir),
            "--reference", str(reference_dir / "manifest.json"),
            "--purpose", "offline",
        ])
        assert prep.returncode == 0
        blocked = _run_cli([command, "--run-dir", str(run_dir)])
        assert blocked.returncode == 4
        blocked_out = _parse_json(blocked.stdout)
        assert blocked_out["status"] == "blocked"
        assert "grant" in blocked_out["reason"].lower()

    # Prepare a valid offline run, then copy it and tamper with an artifact.
    pristine = tmp_path / "pristine"
    prepared = _run_cli([
        "prepare",
        "--run-dir", str(pristine),
        "--reference", str(reference_dir / "manifest.json"),
        "--purpose", "offline",
    ])
    assert prepared.returncode == 0

    replayed = _run_cli([
        "replay", "--run-dir", str(pristine),
        "--profile", "baseline", "--partition", "calibration",
    ])
    assert replayed.returncode == 0

    tampered = tmp_path / "tampered"
    shutil.copytree(pristine, tampered)
    artifact = next(tampered.glob("artifacts/*.bin"))
    artifact.write_bytes(b"tampered")

    reported = _run_cli(["report", "--run-dir", str(tampered)])
    assert reported.returncode != 0
    report_out = _parse_json(reported.stdout)
    assert report_out["status"] == "blocked"
    assert "artifact content changed" in report_out["reason"]

    accepted = _run_cli(["accept", "--run-dir", str(tampered)])
    assert accepted.returncode != 0
    accept_out = _parse_json(accepted.stdout)
    assert accept_out["status"] == "blocked"
    assert "artifact content changed" in accept_out["reason"]

    # A directory with no receipts cannot be accepted.
    empty = tmp_path / "empty"
    empty.mkdir()
    empty_accept = _run_cli(["accept", "--run-dir", str(empty)])
    assert empty_accept.returncode != 0
    empty_out = _parse_json(empty_accept.stdout)
    assert empty_out["status"] == "blocked"


def test_multi_source_accept_aggregates_evidence_honestly(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir)

    def prepare_and_replay(run_dir: Path) -> None:
        _write_reference(reference_dir)
        prep = _run_cli([
            "prepare",
            "--run-dir", str(run_dir),
            "--reference", str(reference_dir / "manifest.json"),
            "--purpose", "offline",
        ])
        assert prep.returncode == 0
        replayed = _run_cli([
            "replay", "--run-dir", str(run_dir),
            "--profile", "baseline", "--partition", "calibration",
        ])
        assert replayed.returncode == 0

    offline_run = tmp_path / "offline"
    prepare_and_replay(offline_run)
    happy = _run_cli(["accept", "--run-dir", str(offline_run)])
    assert happy.returncode == 0
    happy_out = _parse_json(happy.stdout)
    assert happy_out["status"] == "accepted"
    assert happy_out["technical_accepted"] is False
    assert happy_out["phone_qualification"] == "NOT_RUN"
    sources = happy_out["sources"]
    assert sources["offline"]["status"] == "not_provided"
    assert sources["tts"]["status"] == "not_provided"
    assert sources["asset"]["status"] == "not_provided"
    assert sources["tool"]["status"] == "not_provided"

    tts_run = tmp_path / "tts"
    prepare_and_replay(tts_run)
    tampered_tts = tmp_path / "tts-tampered"
    shutil.copytree(tts_run, tampered_tts)
    next(tampered_tts.glob("artifacts/*.bin")).write_bytes(b"tampered")
    blocked = _run_cli([
        "accept", "--run-dir", str(offline_run),
        "--tts-evidence", str(tampered_tts),
    ])
    assert blocked.returncode != 0
    blocked_out = _parse_json(blocked.stdout)
    assert blocked_out["status"] == "blocked"
    assert blocked_out["sources"]["tts"]["status"] == "blocked"

    not_a_run = tmp_path / "not-a-run"
    not_a_run.mkdir()
    not_run = _run_cli([
        "accept", "--run-dir", str(offline_run),
        "--asset-evidence", str(not_a_run),
    ])
    assert not_run.returncode != 0
    not_run_out = _parse_json(not_run.stdout)
    assert not_run_out["status"] == "blocked"
    assert not_run_out["sources"]["asset"]["status"] == "blocked"

    tampered_offline = tmp_path / "offline-tampered"
    shutil.copytree(offline_run, tampered_offline)
    next(tampered_offline.glob("artifacts/*.bin")).write_bytes(b"tampered")
    red = _run_cli([
        "accept", "--run-dir", str(offline_run),
        "--offline-evidence", str(tampered_offline),
    ])
    assert red.returncode != 0
    red_out = _parse_json(red.stdout)
    assert red_out["status"] == "blocked"
    assert red_out["sources"]["offline"]["status"] == "blocked"


class _StubTransport:
    """Caller-supplied TTS stub that returns deterministic mu-law audio."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        request = json.loads(data)
        variant = TTSVariant(
            voice_id=request["voice"]["id"],
            model_id=request["model_id"],
            schedule_id=request["schedule_id"],
            speed=request["generation_config"]["speed"],
        )
        return make_audio(request["transcript"], variant)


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


def _prepare_provider_run(run_dir: Path, purpose: str, tmp_path: Path) -> Path:
    reference = run_dir.parent / "reference"
    _write_reference(reference)
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    manifest["purpose"] = purpose
    (reference / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    grant_path = _make_grant_file(reference, tmp_path, purpose=purpose)
    do_prepare(run_dir, reference / "manifest.json", RunPurpose(purpose), grant_file=grant_path)
    return grant_path


def _prepare_passing_benchmark_run(tmp_path: Path) -> Path:
    """Build a sealed benchmark run with real-provider provenance that passes."""
    run_dir = tmp_path / "benchmark-primary"
    reference = tmp_path / "benchmark-reference"
    _write_reference(reference)
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    manifest["purpose"] = "benchmark"
    (reference / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    grant_path = _make_grant_file(reference, tmp_path, purpose="benchmark")
    do_prepare(run_dir, reference / "manifest.json", RunPurpose.BENCHMARK, grant_file=grant_path)

    baseline_ms = 1000.0
    candidate_ms = 800.0
    pairs: list[dict[str, object]] = []
    for round_index in range(1, 6):
        for case_index, case_id in enumerate(("P01", "P02", "P03", "P04")):
            baseline_first = (round_index + case_index) % 2 == 1
            b_order, c_order = (0, 1) if baseline_first else (1, 0)
            pair = {
                "round_index": round_index,
                "case_id": case_id,
                "baseline_first": baseline_first,
                "baseline": _sample_dict("baseline", case_id, round_index, b_order, baseline_ms),
                "candidate": _sample_dict("candidate", case_id, round_index, c_order, candidate_ms),
                "improvement": round((baseline_ms - candidate_ms) / baseline_ms, 3),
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


def _sample_dict(
    profile: str,
    case_id: str,
    round_index: int,
    order: int,
    ms: float,
) -> dict[str, object]:
    return {
        "profile": profile,
        "case_id": case_id,
        "round_index": round_index,
        "order": order,
        "wall_ms": round(ms, 3),
        "first_useful_ms": round(ms, 3),
        "origin": EvidenceOrigin.REAL_PROVIDER.value,
        "transport_identity": "test-fixture",
        "complete": True,
        "cache_state": "warm",
        "reason": None,
    }


def test_accept_aggregates_real_asset_and_tts_evidence(tmp_path: Path) -> None:
    """Real asset and TTS evidence runs directories are validated, not rejected by label."""
    benchmark_run = _prepare_passing_benchmark_run(tmp_path)

    asset_run = tmp_path / "asset"
    asset_grant = _prepare_provider_run(asset_run, "assets", tmp_path)
    do_build_assets(asset_run, asset_grant, transport=_StubTransport())

    tts_run = tmp_path / "tts"
    tts_grant = _prepare_provider_run(tts_run, "tts", tmp_path)
    do_tts_compare(tts_run, tts_grant, transport=_StubTransport())

    result = do_accept(benchmark_run, asset_evidence=asset_run, tts_evidence=tts_run)
    assert result["status"] == "accepted"
    assert result["technical_accepted"] is True
    sources = result["sources"]
    assert sources["asset"]["status"] == "validated"
    assert sources["tts"]["status"] == "validated"
    assert not any(
        "reciprocity mismatch: asset" in str(source.get("reason", ""))
        for source in sources.values()
        if isinstance(source, dict)
    )
    assert not any(
        "reciprocity mismatch: asset" in str(reason)
        for reason in result.get("reasons", [])
    )

    bad_reference = tmp_path / "bad-reference"
    _write_reference(bad_reference)
    bad_manifest = json.loads((bad_reference / "manifest.json").read_text(encoding="utf-8"))
    bad_manifest["reference_sha256"] = "0" * 64
    bad_manifest["purpose"] = "assets"
    (bad_reference / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    bad_grant = _make_grant_file(bad_reference, tmp_path, purpose="assets")
    bad_asset_run = tmp_path / "bad-asset"
    do_prepare(
        bad_asset_run,
        bad_reference / "manifest.json",
        RunPurpose.ASSETS,
        grant_file=bad_grant,
    )
    do_build_assets(bad_asset_run, bad_grant, transport=_StubTransport())

    bad_result = do_accept(benchmark_run, asset_evidence=bad_asset_run)
    assert bad_result["status"] == "blocked"
    assert bad_result["sources"]["asset"]["status"] == "blocked"
    assert "reciprocity mismatch" in bad_result["sources"]["asset"]["reason"]
