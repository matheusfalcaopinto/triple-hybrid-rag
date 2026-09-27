from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from voice_agent.runtime_experiments.authorization import GrantError
from voice_agent.runtime_experiments.cli import (
    CLIError,
    _load_grant,
    do_build_assets,
    do_prepare,
    do_tts_compare,
)
from voice_agent.runtime_experiments.models import RunManifest, RunPurpose
from voice_agent.runtime_experiments.providers import ProviderGate
from voice_agent.runtime_experiments.store import ExperimentStore
from voice_agent.runtime_experiments.tts_compare import (
    DEFAULT_GRID,
    TTSVariant,
    make_audio,
    make_short_audio,
    run_tts_grid,
)
from voice_agent.services.fixed_audio import (
    FixedAudioCache,
    FixedAudioHit,
    FixedAudioManifest,
    FixedVoiceIdentity,
)
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_reference(reference_dir: Path, *, purpose: str = "offline") -> None:
    reference_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = reference_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cases_source = REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "cases.json"
    cases_data = cases_source.read_bytes()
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
        "purpose": purpose,
        "inputs": [{"name": "cases", "sha256": corpus_sha256}],
    }
    (reference_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _reference_dir(run_dir: Path) -> Path:
    return run_dir.parent / "reference"


def _prepare_run(
    run_dir: Path,
    *,
    purpose: RunPurpose = RunPurpose.OFFLINE,
    grant_path: Path | None = None,
) -> RunManifest:
    reference = _reference_dir(run_dir)
    if not (reference / "manifest.json").is_file():
        _write_reference(reference, purpose=purpose.value)
    do_prepare(run_dir, reference / "manifest.json", purpose, grant_file=grant_path)
    store = ExperimentStore.open(run_dir)
    return store.manifest


def _prepare_provider_run(run_dir: Path, purpose: RunPurpose, tmp_path: Path) -> Path:
    reference = _reference_dir(run_dir)
    _write_reference(reference, purpose=purpose.value)
    grant_path = _make_grant_file(tmp_path, reference, purpose=purpose)
    _prepare_run(run_dir, purpose=purpose, grant_path=grant_path)
    return grant_path


def _make_grant_file(tmp_path: Path, reference_dir: Path, *, purpose: RunPurpose) -> Path:
    ref = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    grant = {
        "grant_id": f"grant-{purpose.value}",
        "purpose": purpose.value,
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
    path = tmp_path / f"grant-{purpose.value}.json"
    path.write_text(json.dumps(grant), encoding="utf-8")
    return path


def _make_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts'}"
    env["OPENAI_API_KEY"] = "offline-test-only"
    env["TWILIO_ACCOUNT_SID"] = "AC00000000000000000000000000000000"
    env["TWILIO_AUTH_TOKEN"] = "inert-auth-token"
    return env


class StubTransport:
    """Caller-supplied offline transport that returns deterministic μ-law audio."""

    def __init__(self, *, short: bool = False) -> None:
        self.calls: list[dict[str, object]] = []
        self.short = short

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        request = json.loads(data)
        variant = TTSVariant(
            voice_id=request["voice"]["id"],
            model_id=request["model_id"],
            schedule_id=request["schedule_id"],
            speed=request["generation_config"]["speed"],
        )
        text = request["transcript"]
        if self.short:
            return make_short_audio(text, variant)
        return make_audio(text, variant)


class TimingStubTransport:
    """Stub that makes the 'fast' schedule deterministically slowest.

    The schedule_id names are labels; measured wall-clock latency decides the
    winner.  Per-schedule sleeps are bounded and keyed on ``schedule_id`` with
    at least a 20 ms margin so the measured ranking is stable under battery
    load.
    """

    _SLEEP_MAP: dict[str, float] = {"default": 0.0, "slow": 0.025, "fast": 0.050}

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
        await asyncio.sleep(self._SLEEP_MAP[variant.schedule_id])
        return make_audio(request["transcript"], variant)


class DeterministicTransport:
    """Deterministic stub where bounded per-schedule sleeps fix the winner.

    ``default`` is fastest and ``slow`` is slowest, with at least a 20 ms margin
    between each schedule so the measured median ranking is stable under full
    battery load.
    """

    _SLEEP_MAP: dict[str, float] = {"default": 0.0, "fast": 0.025, "slow": 0.050}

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
        await asyncio.sleep(self._SLEEP_MAP[variant.schedule_id])
        return make_audio(request["transcript"], variant)


class PartialFailTransport:
    """Stub that fails for one specific (text, schedule) pair.

    On successes the 'fast' schedule is deterministically the slowest, with
    at least a 20 ms margin, so the surviving winner is stable under full
    battery load.
    """

    _SLEEP_MAP: dict[str, float] = {"default": 0.0, "slow": 0.025, "fast": 0.050}

    def __init__(self, *, fail_text: str, fail_schedule: str) -> None:
        self.fail_text = fail_text
        self.fail_schedule = fail_schedule

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        request = json.loads(data)
        schedule_id = request["schedule_id"]
        if request["transcript"] == self.fail_text and schedule_id == self.fail_schedule:
            raise ConnectionError("simulated TTS socket failure")
        variant = TTSVariant(
            voice_id=request["voice"]["id"],
            model_id=request["model_id"],
            schedule_id=schedule_id,
            speed=request["generation_config"]["speed"],
        )
        await asyncio.sleep(self._SLEEP_MAP[variant.schedule_id])
        return make_audio(request["transcript"], variant)


class AllFailTransport:
    """Stub that fails every synthesis for a specific text."""

    def __init__(self, *, fail_text: str) -> None:
        self.fail_text = fail_text

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        request = json.loads(data)
        if request["transcript"] == self.fail_text:
            raise ConnectionError("simulated TTS socket failure")
        variant = TTSVariant(
            voice_id=request["voice"]["id"],
            model_id=request["model_id"],
            schedule_id=request["schedule_id"],
            speed=request["generation_config"]["speed"],
        )
        return make_audio(request["transcript"], variant)


def _tripwire(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail the test if any real socket connect is attempted."""
    triggered: list[str] = []

    def fake_connect(self: socket.socket, *args: object) -> None:
        triggered.append(f"connect({args})")
        raise AssertionError("real socket connect attempted")

    def fake_connect_ex(self: socket.socket, *args: object) -> int:
        triggered.append(f"connect_ex({args})")
        raise AssertionError("real socket connect_ex attempted")

    monkeypatch.setattr(socket.socket, "connect", fake_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", fake_connect_ex)
    return triggered


def test_fixed_grid_pairs_and_asset_manifest_are_reproducible(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)
    stub = DeterministicTransport()

    result = do_build_assets(run_dir, grant_path, transport=stub)
    assert result["status"] == "pass"
    assert result["boundary"] == "provider"
    assert result["overall_winner"]["schedule_id"] == "default"
    manifest_path = Path(result["manifest_path"])
    assert manifest_path.exists()

    parsed = FixedAudioManifest.model_validate_json(manifest_path.read_bytes())
    assert len(parsed.entries) == len(FIXED_UTTERANCES)
    for item, entry in zip(FIXED_UTTERANCES, parsed.entries, strict=True):
        assert entry.id == item.id.value
        expected_text_sha256 = hashlib.sha256(item.text.encode("utf-8")).hexdigest()
        assert entry.text_sha256 == expected_text_sha256
        assert entry.voice_id == "selected-voice"
        assert entry.model_id == "selected-model"
        assert entry.codec == "mulaw"
        assert (entry.sample_rate, entry.channels) == (8000, 1)
        assert entry.samples == entry.content_samples + entry.padding_samples
        audio_path = manifest_path.parent / entry.file
        assert audio_path.exists()
        audio = audio_path.read_bytes()
        assert hashlib.sha256(audio).hexdigest() == entry.sha256

    run_dir2 = tmp_path / "run2"
    grant_path2 = _prepare_provider_run(run_dir2, RunPurpose.ASSETS, tmp_path)
    stub2 = DeterministicTransport()
    result2 = do_build_assets(run_dir2, grant_path2, transport=stub2)
    assert result2["status"] == "pass"
    assert result2["overall_winner"]["schedule_id"] == "default"

    parsed2 = FixedAudioManifest.model_validate_json(
        (Path(result2["manifest_path"])).read_bytes()
    )
    for e1, e2 in zip(parsed.entries, parsed2.entries, strict=True):
        assert e1.sha256 == e2.sha256
        assert e1.text_sha256 == e2.text_sha256

    cache = FixedAudioCache(
        Path(result["manifest_path"]).parent.parent.parent,
        "audio_assets/runtime-mvp/manifest.json",
    )
    for entry in parsed.entries:
        identity = FixedVoiceIdentity(
            entry.voice_id, entry.model_id, entry.config_sha256
        )
        hit = cache.lookup(entry.id, identity)
        assert isinstance(hit, FixedAudioHit)


def test_measured_latency_winner_follows_measurement_not_speed_label(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)
    result = do_build_assets(run_dir, grant_path, transport=TimingStubTransport())
    assert result["status"] == "pass"
    assert result["overall_winner"]["schedule_id"] != "fast"


def test_partial_variant_failure_records_cancelled_and_picks_survivor(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.TTS, tmp_path)
    store = ExperimentStore.open(run_dir)
    gate = ProviderGate(_load_grant(grant_path), store.manifest)
    fail_text = FIXED_UTTERANCES[0].text
    transport = PartialFailTransport(fail_text=fail_text, fail_schedule="fast")
    report = asyncio.run(run_tts_grid(store, gate, transport))
    first = next(c for c in report.text_comparisons if c.text == fail_text)
    assert first.winner.schedule_id != "fast"
    assert report.overall_winner.schedule_id != "fast"


def test_all_variants_failing_for_one_text_blocks_manifest_and_pass_assessment(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)
    fail_text = FIXED_UTTERANCES[0].text
    with pytest.raises(CLIError):
        do_build_assets(run_dir, grant_path, transport=AllFailTransport(fail_text=fail_text))
    promoted = run_dir / "audio_assets" / "runtime-mvp" / "manifest.json"
    assert not promoted.exists()
    store = ExperimentStore.open(run_dir)
    assert store.report().provider_comparison.value == "NOT_RUN"


def test_voice_drift_incomplete_audio_or_unauthorized_synthesis_cannot_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    triggered = _tripwire(monkeypatch)

    run_dir = tmp_path / "run"
    _prepare_run(run_dir)

    stub = StubTransport()
    with pytest.raises(CLIError, match="grant"):
        do_build_assets(run_dir, None, transport=stub)
    assert len(stub.calls) == 0
    assert not triggered

    run_dir2 = tmp_path / "run2"
    reference2 = _reference_dir(run_dir2)
    _write_reference(reference2, purpose="assets")
    drift_path = _make_grant_file(tmp_path, reference2, purpose=RunPurpose.ASSETS)
    _prepare_run(run_dir2, purpose=RunPurpose.ASSETS, grant_path=drift_path)
    drift_data = json.loads(drift_path.read_text(encoding="utf-8"))
    drift_data["voice_sha256"] = "0" * 64
    drift_path.write_text(json.dumps(drift_data), encoding="utf-8")
    stub = StubTransport()
    with pytest.raises(GrantError, match="voice hash mismatch"):
        do_build_assets(run_dir2, drift_path, transport=stub)
    assert len(stub.calls) == 0
    assert not triggered

    run_dir3 = tmp_path / "run3"
    reference3 = _reference_dir(run_dir3)
    _write_reference(reference3, purpose="assets")
    short_grant = _make_grant_file(tmp_path, reference3, purpose=RunPurpose.ASSETS)
    _prepare_run(run_dir3, purpose=RunPurpose.ASSETS, grant_path=short_grant)
    short_stub = StubTransport(short=True)
    with pytest.raises(Exception) as excinfo:
        do_build_assets(run_dir3, short_grant, transport=short_stub)
    assert "tail" in str(excinfo.value).lower() or "sample" in str(excinfo.value).lower()
    assert len(short_stub.calls) > 0
    promoted = run_dir3 / "audio_assets" / "runtime-mvp" / "manifest.json"
    assert not promoted.exists()


def test_offline_manifest_with_assets_grant_is_blocked_at_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    triggered = _tripwire(monkeypatch)
    run_dir = tmp_path / "run"
    _prepare_run(run_dir)
    grant_path = _make_grant_file(tmp_path, _reference_dir(run_dir), purpose=RunPurpose.ASSETS)
    stub = StubTransport()
    with pytest.raises(GrantError, match="grant purpose does not match run manifest purpose"):
        do_build_assets(run_dir, grant_path, transport=stub)
    assert len(stub.calls) == 0
    assert not triggered


def test_tts_compare_command_records_report_and_selects_winner(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.TTS, tmp_path)
    stub = DeterministicTransport()

    result = do_tts_compare(run_dir, grant_path, transport=stub)
    assert result["status"] == "pass"
    assert result["overall_winner"]["schedule_id"] == "default"
    assert len(stub.calls) == len(FIXED_UTTERANCES) * len(DEFAULT_GRID)


def test_fallback_flag_is_preserved_in_grid_results(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.TTS, tmp_path)
    store = ExperimentStore.open(run_dir)
    gate = ProviderGate(_load_grant(grant_path), store.manifest)
    grid = (
        TTSVariant("selected-voice", "selected-model", "default", 1.0),
        TTSVariant("selected-voice", "selected-model", "fallback", 1.0, fallback=True),
    )
    report = asyncio.run(run_tts_grid(store, gate, StubTransport(), grid=grid))
    comparison = report.text_comparisons[0]
    fallback_result = next(r for r in comparison.results if r.variant.schedule_id == "fallback")
    assert fallback_result.fallback is True


def test_cli_build_assets_without_transport_is_blocked(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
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
    assert not (run_dir / "audio_assets" / "runtime-mvp" / "manifest.json").exists()
