from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from voice_agent.runtime_experiments.authorization import ExperimentGrant, GrantError
from voice_agent.runtime_experiments.cli import (
    _load_grant,
    do_benchmark,
    do_build_assets,
    do_prepare,
)
from voice_agent.runtime_experiments.models import EvidenceOrigin, RunManifest, RunPurpose
from voice_agent.runtime_experiments.provider_transport import (
    CARTESIA_API_VERSION,
    ProviderTransportCapError,
    ProviderTransportError,
    _pcm_s16le_to_mulaw,
    build_real_transport,
    plan_dry_run,
)
from voice_agent.runtime_experiments.store import ExperimentStore
from voice_agent.runtime_experiments.tts_compare import TTSVariant, make_audio
from voice_agent.services.fixed_utterances import FIXED_UTTERANCES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _manifest(**overrides: object) -> RunManifest:
    defaults: dict[str, object] = {
        "run_id": uuid4(),
        "purpose": RunPurpose.OFFLINE,
        "reference_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "baseline_profile_sha256": "c" * 64,
        "candidate_profile_sha256": "d" * 64,
        "corpus_sha256": "e" * 64,
        "seed": 20260923,
        "llm_model": "test-llm",
        "stt_model": "test-stt",
        "tts_model": "test-tts",
        "voice_sha256": "f" * 64,
        "inputs": (),
    }
    defaults.update(overrides)
    return RunManifest(**defaults)


def _grant(**overrides: object) -> ExperimentGrant:
    now = datetime.now(timezone.utc)
    defaults: dict[str, object] = {
        "grant_id": "grant-test",
        "purpose": RunPurpose.ASSETS,
        "created_at": now,
        "expires_at": now + timedelta(hours=1),
        "reference_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "baseline_profile_sha256": "c" * 64,
        "candidate_profile_sha256": "d" * 64,
        "corpus_sha256": "e" * 64,
        "voice_sha256": "f" * 64,
        "llm_model": "test-llm",
        "stt_model": "test-stt",
        "tts_model": "test-tts",
        "hosts": frozenset({"api.cartesia.ai"}),
        "max_requests": 8,
        "max_seconds": 600.0,
    }
    return ExperimentGrant(**{**defaults, **overrides})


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


class _FakeResponse:
    def __init__(self, content: bytes = b"", *, json_data: object | None = None) -> None:
        self.content = content
        self._json = json_data
        self.calls: list[dict[str, object]] = []

    def raise_for_status(self) -> None:
        pass

    def json(self) -> object:
        if self._json is None:
            raise ValueError("no json data")
        return self._json


def _fake_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide configured provider credentials for build_real_transport."""
    from voice_agent.config import Settings

    settings = Settings(
        cartesia_api_key="cartesia-test-key",
        cartesia_voice_id="test-voice",
        cartesia_tts_model="test-tts-model",
        cartesia_sample_rate=8000,
        openai_api_key="openai-test-key",
        openai_model="test-llm-model",
        openai_base_url="https://api.openai.example/v1",
    )
    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._load_settings",
        lambda: settings,
    )


def _write_reference(reference_dir: Path, *, purpose: str = "assets") -> None:
    reference_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = reference_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cases_source = REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "cases.json"
    cases_data = cases_source.read_bytes()
    (inputs_dir / "cases").write_bytes(cases_data)
    corpus_sha256 = __import__("hashlib").sha256(cases_data).hexdigest()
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


def _make_grant_file(
    reference_dir: Path,
    tmp_path: Path,
    *,
    purpose: str,
    max_requests: int = 8,
) -> Path:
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
        "max_requests": max_requests,
        "max_seconds": 600.0,
    }
    path = tmp_path / f"grant-{purpose}.json"
    path.write_text(json.dumps(grant), encoding="utf-8")
    return path


def _prepare_provider_run(
    run_dir: Path,
    purpose: RunPurpose,
    tmp_path: Path,
    *,
    max_requests: int = 8,
) -> Path:
    reference = run_dir.parent / "reference"
    _write_reference(reference, purpose=purpose.value)
    grant_path = _make_grant_file(
        reference, tmp_path, purpose=purpose.value, max_requests=max_requests
    )
    do_prepare(run_dir, reference / "manifest.json", purpose, grant_file=grant_path)
    return grant_path


def _write_benchmark_reference(reference_dir: Path) -> None:
    reference_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = reference_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cases_source = REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "cases.json"
    cases_data = cases_source.read_bytes()
    (inputs_dir / "cases").write_bytes(cases_data)
    latency_source = (
        REPO_ROOT / "tests" / "fixtures" / "voice_runtime_mvp" / "latency_cases.json"
    )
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
        "purpose": "benchmark",
        "inputs": [
            {"name": "cases", "sha256": corpus_sha256},
            {"name": "latency-cases", "sha256": latency_sha256},
        ],
    }
    (reference_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _prepare_benchmark_run(run_dir: Path, tmp_path: Path) -> Path:
    reference = run_dir.parent / "reference"
    _write_benchmark_reference(reference)
    grant_path = _make_grant_file(reference, tmp_path, purpose="benchmark", max_requests=100)
    do_prepare(run_dir, reference / "manifest.json", RunPurpose.BENCHMARK, grant_file=grant_path)
    return grant_path


def _make_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts'}"
    env["OPENAI_API_KEY"] = "offline-test-only"
    env["CARTESIA_API_KEY"] = "offline-test-only"
    env["TWILIO_ACCOUNT_SID"] = "AC00000000000000000000000000000000"
    env["TWILIO_AUTH_TOKEN"] = "inert-auth-token"
    return env


def test_plan_dry_run_returns_expected_counts_and_grant_budget() -> None:
    grant = _grant(purpose=RunPurpose.BENCHMARK, max_requests=96)
    manifest = _manifest(purpose=RunPurpose.BENCHMARK)
    plan = plan_dry_run(grant, manifest, RunPurpose.BENCHMARK)

    assert plan["mode"] == "dry-run"
    assert plan["purpose"] == "benchmark"
    assert plan["dispatch_counts"]["warm_up"] == 4
    assert plan["dispatch_counts"]["measured"] == 40
    assert plan["dispatch_counts"]["total_dispatches"] == 44
    assert plan["caps"]["benchmark_llm"] == 48
    assert plan["caps"]["benchmark_tts"] == 48
    assert plan["grant"]["max_requests"] == 96
    assert plan["grant"]["max_seconds"] == 600.0


def test_plan_dry_run_uses_grid_spec_for_assets_and_tts() -> None:
    grant = _grant(purpose=RunPurpose.ASSETS)
    manifest = _manifest(purpose=RunPurpose.ASSETS)

    plan = plan_dry_run(grant, manifest, RunPurpose.ASSETS)
    assert plan["dispatch_counts"]["synthesis_contexts"] == len(FIXED_UTTERANCES)

    grant_tts = _grant(purpose=RunPurpose.TTS, max_requests=32)
    manifest_tts = _manifest(purpose=RunPurpose.TTS)
    plan_tts = plan_dry_run(grant_tts, manifest_tts, RunPurpose.TTS)
    assert plan_tts["dispatch_counts"]["fixed_texts"] == len(FIXED_UTTERANCES)
    assert plan_tts["dispatch_counts"]["variants_per_text"] == 3
    assert plan_tts["dispatch_counts"]["total_dispatches"] == len(FIXED_UTTERANCES) * 3


def test_plan_dry_run_refuses_exhausted_or_mismatched_grant() -> None:
    manifest = _manifest(purpose=RunPurpose.ASSETS)

    expired = _grant(
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        created_at=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    with pytest.raises(GrantError, match="expired"):
        plan_dry_run(expired, manifest, RunPurpose.ASSETS)

    bad_purpose = _grant(purpose=RunPurpose.TTS)
    with pytest.raises(GrantError, match="purpose"):
        plan_dry_run(bad_purpose, manifest, RunPurpose.ASSETS)

    bad_hash = _grant(reference_sha256="0" * 64)
    with pytest.raises(GrantError, match="reference hash mismatch"):
        plan_dry_run(bad_hash, manifest, RunPurpose.ASSETS)


def test_plan_dry_run_refuses_grant_exceeding_cap() -> None:
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    too_big = _grant(max_requests=100)
    with pytest.raises(ProviderTransportCapError, match="exceeds.*assets cap"):
        plan_dry_run(too_big, manifest, RunPurpose.ASSETS)

    too_long = _grant(max_seconds=700.0)
    with pytest.raises(ProviderTransportCapError, match="exceeds.*600"):
        plan_dry_run(too_long, manifest, RunPurpose.ASSETS)


def test_build_real_transport_refuses_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_agent.config import Settings

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._load_settings",
        lambda: Settings(cartesia_api_key="", openai_api_key=""),
    )
    grant = _grant(purpose=RunPurpose.ASSETS)
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    with pytest.raises(ProviderTransportError, match="provider credentials not configured"):
        build_real_transport(grant, RunPurpose.ASSETS, manifest)


def test_build_real_transport_refuses_bad_host_expired_and_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)

    expired = _grant(
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        created_at=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    with pytest.raises(GrantError, match="expired"):
        build_real_transport(expired, RunPurpose.ASSETS, manifest)

    bad_host = _grant(hosts=frozenset({"other.example"}))
    with pytest.raises(GrantError, match="host not approved"):
        build_real_transport(bad_host, RunPurpose.ASSETS, manifest)

    bad_purpose = _grant(purpose=RunPurpose.TTS)
    with pytest.raises(GrantError, match="purpose"):
        build_real_transport(bad_purpose, RunPurpose.ASSETS, manifest)


def test_build_real_transport_constructs_after_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)

    grant = _grant(purpose=RunPurpose.BENCHMARK, max_requests=96)
    manifest = _manifest(purpose=RunPurpose.BENCHMARK)
    transport = build_real_transport(grant, RunPurpose.BENCHMARK, manifest)

    assert callable(transport)


@pytest.mark.asyncio
async def test_real_transport_counts_dispatches_through_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)

    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(content=b"\x00\x00" * 50)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.ASSETS, max_requests=3)
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    transport = build_real_transport(grant, RunPurpose.ASSETS, manifest)

    payload = json.dumps({"transcript": "hello", "voice": {"mode": "id", "id": "v1"}}).encode()
    response = await transport(host="api.cartesia.ai", data=payload)
    assert response[-3:] == b"\xff" * 3
    with pytest.raises(UnicodeDecodeError):
        json.loads(response)

    # Budget reserved exactly once per dispatch; gate is reachable.
    gate = transport.gate
    assert gate.budget.reserved == 1

    assert len(calls) == 1
    assert calls[0]["url"] == "https://api.cartesia.ai/tts/bytes"
    assert "Authorization" in calls[0]["headers"]
    assert calls[0]["headers"]["Authorization"].startswith("Bearer cartesia-test-key")
    assert calls[0]["timeout"] <= 600.0


@pytest.mark.asyncio
async def test_real_transport_rejects_unapproved_host_before_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)
    grant = _grant(purpose=RunPurpose.ASSETS)
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    transport = build_real_transport(grant, RunPurpose.ASSETS, manifest)

    payload = json.dumps({"transcript": "hello", "voice": {"mode": "id", "id": "v1"}}).encode()
    with pytest.raises(GrantError, match="host not approved"):
        await transport(host="real.provider.example", data=payload)


@pytest.mark.asyncio
async def test_real_transport_no_retry_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_settings(monkeypatch)
    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        raise ConnectionError("simulated provider failure")

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.ASSETS, max_requests=3)
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    transport = build_real_transport(grant, RunPurpose.ASSETS, manifest)

    from voice_agent.runtime_experiments.providers import ProviderDispatchError

    payload = json.dumps({"transcript": "hello", "voice": {"mode": "id", "id": "v1"}}).encode()
    with pytest.raises(ProviderDispatchError):
        await transport(host="api.cartesia.ai", data=payload)

    # Single attempt, no retries.
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_benchmark_envelope_reflects_real_provider_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)
    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(content=b"\xff" * 200)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.BENCHMARK, max_requests=96)
    manifest = _manifest(purpose=RunPurpose.BENCHMARK)
    transport = build_real_transport(grant, RunPurpose.BENCHMARK, manifest)

    payload = json.dumps(
        {"profile": "candidate", "case_id": "P01", "stimulus": "Recife"}
    ).encode("utf-8")
    response = await transport(host="api.cartesia.ai", data=payload)
    envelope = json.loads(response)
    assert envelope["text"] == "Recife"
    assert envelope["pcm_nonempty"] is True

    # Empty audio should still produce a valid envelope but pcm_nonempty false.
    async def fake_http_post_empty(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        return _FakeResponse(content=b"")

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post",
        fake_http_post_empty,
    )
    response = await transport(host="api.cartesia.ai", data=payload)
    envelope = json.loads(response)
    assert envelope["pcm_nonempty"] is False


@pytest.mark.asyncio
async def test_real_transport_sends_cartesia_version_header_and_pcm_output_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)
    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(content=b"\x00" * 200)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.ASSETS, max_requests=3)
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    transport = build_real_transport(grant, RunPurpose.ASSETS, manifest)

    # Caller supplies no output_format: the default must apply.
    payload = json.dumps({"transcript": "hello", "voice": {"mode": "id", "id": "v1"}}).encode()
    await transport(host="api.cartesia.ai", data=payload)

    assert len(calls) == 1
    assert calls[0]["headers"]["Cartesia-Version"] == CARTESIA_API_VERSION
    body = calls[0]["json"]
    assert isinstance(body, dict)
    output_format = body["output_format"]
    assert isinstance(output_format, dict)
    assert output_format["container"] == "raw"
    assert output_format["encoding"] == "pcm_s16le"


@pytest.mark.asyncio
async def test_real_transport_maps_symbolic_ids_and_forwards_generation_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symbolic voice/model sentinels are mapped; generation_config is forwarded."""
    _fake_settings(monkeypatch)
    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(content=b"\x00" * 200)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.TTS, max_requests=32)
    manifest = _manifest(purpose=RunPurpose.TTS)
    transport = build_real_transport(grant, RunPurpose.TTS, manifest)

    payload = json.dumps(
        {
            "transcript": "hello",
            "model_id": "selected-model",
            "voice": {"mode": "id", "id": "selected-voice"},
        }
    ).encode()
    await transport(host="api.cartesia.ai", data=payload)
    body = calls[-1]["json"]
    assert body["model_id"] == "test-tts-model"
    assert body["voice"] == {"mode": "id", "id": "test-voice"}

    payload = json.dumps(
        {
            "transcript": "hello",
            "voice": {"mode": "id", "id": "custom-voice"},
            "generation_config": {"speed": 1.1},
        }
    ).encode()
    await transport(host="api.cartesia.ai", data=payload)
    body = calls[-1]["json"]
    assert body["generation_config"] == {"speed": 1.1}

    payload = json.dumps(
        {
            "transcript": "hello",
            "model_id": "custom-model",
            "voice": {"mode": "id", "id": "custom-voice"},
        }
    ).encode()
    await transport(host="api.cartesia.ai", data=payload)
    body = calls[-1]["json"]
    assert body["model_id"] == "custom-model"
    assert body["voice"] == {"mode": "id", "id": "custom-voice"}


def test_cli_without_execute_preserves_blocked_exit_4(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
        "--run-dir",
        str(run_dir),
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
    assert out["boundary"] == "provider"


def test_cli_execute_without_grant_is_blocked_exit_4(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
        "--run-dir",
        str(run_dir),
        "--execute",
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
    assert out["boundary"] == "provider"
    assert "grant" in out["reason"].lower()


def test_cli_execute_with_valid_grant_returns_dry_run_plan_and_no_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    triggered = _tripwire(monkeypatch)
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)

    before_report = ExperimentStore.open(run_dir).report()
    before_receipts = (run_dir / "receipts.jsonl").read_text(encoding="utf-8")

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
        "--run-dir",
        str(run_dir),
        "--grant",
        str(grant_path),
        "--execute",
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=_make_env(),
    )
    assert completed.returncode == 0, completed.stderr
    out = json.loads(completed.stdout)
    assert out["status"] == "planned"
    assert out["mode"] == "dry-run"
    assert out["boundary"] == "provider"
    assert out["ready_for_calls"] is False
    assert out["plan"]["dispatch_counts"]["synthesis_contexts"] == len(FIXED_UTTERANCES)
    assert out["plan"]["grant"]["max_requests"] == 8

    # No audio assets were produced and the receipt chain is unchanged.
    assert not (run_dir / "audio_assets" / "runtime-mvp" / "manifest.json").exists()
    after_report = ExperimentStore.open(run_dir).report()
    assert after_report == before_report
    assert (run_dir / "receipts.jsonl").read_text(encoding="utf-8") == before_receipts
    assert not triggered


def test_cli_execute_run_without_grant_is_blocked_exit_4(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
        "--run-dir",
        str(run_dir),
        "--execute",
        "--run",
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
    assert out["boundary"] == "provider"


def test_execute_run_with_grant_can_be_covered_by_stub_transport_seam(
    tmp_path: Path,
) -> None:
    """--execute --run path must not hit real endpoints; inject at the do_* seam."""
    from voice_agent.runtime_experiments.tts_compare import TTSVariant, make_audio

    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path, max_requests=100)

    class StubTransport:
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

    result = do_build_assets(run_dir, grant_path, transport=StubTransport())

    assert result["status"] == "pass"
    assert result["boundary"] == "provider"
    assert (run_dir / "audio_assets" / "runtime-mvp" / "manifest.json").exists()


def test_cli_execute_with_nonexistent_grant_file_is_blocked_exit_4(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
        "--run-dir",
        str(run_dir),
        "--execute",
        "--grant",
        str(tmp_path / "does-not-exist.json"),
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
    assert out["boundary"] == "provider"


def test_cli_execute_run_with_valid_grant_missing_credentials_is_blocked_exit_4(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path)

    monkeypatch.setenv("CARTESIA_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    env = _make_env()
    env["CARTESIA_API_KEY"] = ""
    env["OPENAI_API_KEY"] = ""

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"),
        "build-assets",
        "--run-dir",
        str(run_dir),
        "--execute",
        "--run",
        "--grant",
        str(grant_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
    )
    assert completed.returncode == 4, completed.stderr
    out = json.loads(completed.stdout)
    assert out["status"] == "blocked"
    assert out["boundary"] == "provider"


@pytest.mark.asyncio
async def test_benchmark_readback_strips_leia_exatamente_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)
    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(content=b"\xff" * 200)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.BENCHMARK, max_requests=96)
    manifest = _manifest(purpose=RunPurpose.BENCHMARK)
    transport = build_real_transport(grant, RunPurpose.BENCHMARK, manifest)

    expected_text = (
        "a pessoa pode falar corrigir uma informacao e continuar a conversa"
    )
    payload = json.dumps(
        {
            "profile": "candidate",
            "case_id": "P04",
            "stimulus": f"Leia exatamente: {expected_text}",
        }
    ).encode("utf-8")
    response = await transport(host="api.cartesia.ai", data=payload)
    envelope = json.loads(response)
    expected = "a pessoa pode falar corrigir uma informacao e continuar a conversa"
    assert envelope["text"] == expected
    assert len(calls) == 1
    assert calls[0]["json"]["transcript"] == expected


@pytest.mark.asyncio
async def test_benchmark_readback_leaves_unprefixed_stimulus_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_settings(monkeypatch)
    calls: list[dict[str, object]] = []

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResponse(content=b"\xff" * 200)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    grant = _grant(purpose=RunPurpose.BENCHMARK, max_requests=96)
    manifest = _manifest(purpose=RunPurpose.BENCHMARK)
    transport = build_real_transport(grant, RunPurpose.BENCHMARK, manifest)

    payload = json.dumps(
        {"profile": "candidate", "case_id": "P02", "stimulus": "Recife"}
    ).encode("utf-8")
    response = await transport(host="api.cartesia.ai", data=payload)
    envelope = json.loads(response)
    assert envelope["text"] == "Recife"
    assert len(calls) == 1
    assert calls[0]["json"]["transcript"] == "Recife"


def test_pcm_s16le_to_mulaw_zero_and_known_vectors() -> None:
    assert _pcm_s16le_to_mulaw(b"\x00\x00") == b"\xff"
    sample_8031 = 8031 .to_bytes(2, "little", signed=True)
    assert _pcm_s16le_to_mulaw(sample_8031) == b"\xa0", "ITU +8031 -> 0xA0"


class _StubTransport:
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


def test_assets_build_completes_within_budget_and_produces_mulaw_tail(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    grant_path = _prepare_provider_run(run_dir, RunPurpose.ASSETS, tmp_path, max_requests=8)
    result = do_build_assets(run_dir, grant_path, transport=_StubTransport())
    assert result["status"] == "pass"
    assert result["boundary"] == "provider"
    assert result["overall_winner"]["schedule_id"] == "default"

    manifest_path = Path(result["manifest_path"])
    assert manifest_path.exists()
    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(parsed["entries"]) == len(FIXED_UTTERANCES)
    for entry in parsed["entries"]:
        assert entry["codec"] == "mulaw"
        assert entry["padding_samples"] == 3
    audio_path = manifest_path.parent / entry["file"]
    audio = audio_path.read_bytes()
    assert audio[-3:] == b"\xff" * 3


class _BenchmarkStub:
    """Caller-supplied stub with no transport_identity; used to guard fake path."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        request = json.loads(data)
        case_id = request.get("case_id", "")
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
        return json.dumps({"text": text, "pcm_nonempty": True}).encode("utf-8")


def _load_benchmark_artifact(run_dir: Path) -> dict[str, object]:
    paths = list(run_dir.glob("artifacts/*.bin"))
    assert len(paths) == 1
    return json.loads(paths[0].read_bytes().decode("utf-8"))


def test_real_transport_benchmark_stamps_real_provider_origin_and_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A real transport from build_real_transport marks every sample as real-provider."""
    _fake_settings(monkeypatch)

    async def fake_http_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> _FakeResponse:
        return _FakeResponse(content=b"\x00\x01" * 100)

    monkeypatch.setattr(
        "voice_agent.runtime_experiments.provider_transport._http_post", fake_http_post
    )

    run_dir = tmp_path / "run"
    grant_path = _prepare_benchmark_run(run_dir, tmp_path)
    transport = build_real_transport(
        _load_grant(grant_path), RunPurpose.BENCHMARK, ExperimentStore.open(run_dir).manifest
    )

    result = do_benchmark(run_dir, grant_path, transport=transport)
    assert result["raw_pairs"] == 20

    expected_identity = f"cartesia.tts-bytes.{CARTESIA_API_VERSION}"
    assert transport.transport_identity == expected_identity

    payload = _load_benchmark_artifact(run_dir)
    for sample in payload["warm_up"]:
        assert sample["origin"] == EvidenceOrigin.REAL_PROVIDER.value
        assert sample["transport_identity"] == expected_identity
    for pair in payload["pairs"]:
        for sample in (pair["baseline"], pair["candidate"]):
            assert sample["origin"] == EvidenceOrigin.REAL_PROVIDER.value
            assert sample["transport_identity"] == expected_identity


def test_stub_transport_benchmark_stays_composed_fake_and_unverified(
    tmp_path: Path,
) -> None:
    """A plain stub transport without the sanctioned identity stays composed-fake."""
    run_dir = tmp_path / "run"
    grant_path = _prepare_benchmark_run(run_dir, tmp_path)
    stub = _BenchmarkStub()

    result = do_benchmark(run_dir, grant_path, transport=stub)
    assert result["raw_pairs"] == 20

    payload = _load_benchmark_artifact(run_dir)
    for sample in payload["warm_up"]:
        assert sample["origin"] == EvidenceOrigin.COMPOSED_FAKE_BOUNDARIES.value
        assert sample["transport_identity"] == "stub.transport.unverified"
    for pair in payload["pairs"]:
        for sample in (pair["baseline"], pair["candidate"]):
            assert sample["origin"] == EvidenceOrigin.COMPOSED_FAKE_BOUNDARIES.value
            assert sample["transport_identity"] == "stub.transport.unverified"


