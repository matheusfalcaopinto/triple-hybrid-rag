from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'scripts'}"
    env["OPENAI_API_KEY"] = "offline-test-only"
    env["TWILIO_ACCOUNT_SID"] = "AC00000000000000000000000000000000"
    env["TWILIO_AUTH_TOKEN"] = "inert-auth-token"
    return env


def _run(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(REPO_ROOT / "scripts" / "voice_runtime_experiment.py"), *args]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(cwd or REPO_ROOT),
        env=_make_env(),
    )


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


def _make_grant_file(reference_dir: Path, tmp_path: Path, *, purpose: str) -> Path:
    from datetime import datetime, timedelta, timezone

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


def test_prepare_replay_report_roundtrip_without_network(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir)
    run_dir = tmp_path / "run"

    prepared = _run(
        ["prepare", "--run-dir", str(run_dir), "--reference", str(reference_dir / "manifest.json")]
    )
    assert prepared.returncode == 0, prepared.stderr
    out = json.loads(prepared.stdout)
    assert out["boundary"] == "local"
    assert out["status"] == "prepared"
    assert out["ready_for_calls"] is False

    replayed = _run(
        ["replay", "--run-dir", str(run_dir), "--profile", "mvp-core", "--partition", "holdout"]
    )
    assert replayed.returncode == 0, replayed.stderr
    out = json.loads(replayed.stdout)
    assert out["boundary"] == "local"
    assert out["status"] == "pass"
    assert out["failures"] == 0
    assert out["ready_for_calls"] is False

    reported = _run(["report", "--run-dir", str(run_dir)])
    assert reported.returncode == 0, reported.stderr
    out = json.loads(reported.stdout)
    assert out["boundary"] == "local"
    assert out["status"] == "reported"
    assert out["report"]["replay"] == "PASS"
    assert out["report"]["technical_accepted"] is False
    assert out["ready_for_calls"] is False

    accepted = _run(["accept", "--run-dir", str(run_dir)])
    assert accepted.returncode == 0, accepted.stdout
    out = json.loads(accepted.stdout)
    assert out["boundary"] == "structural"
    assert out["status"] == "accepted"
    assert out["technical_accepted"] is False
    assert out["ready_for_calls"] is False


def test_bad_flags_existing_run_and_modified_artifact_fail(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir)
    run_dir = tmp_path / "run"
    _run(
        ["prepare", "--run-dir", str(run_dir), "--reference", str(reference_dir / "manifest.json")]
    )

    unknown = _run(["not-a-command", "--run-dir", str(run_dir)])
    assert unknown.returncode != 0
    assert "unrecognized arguments" in unknown.stderr or "invalid choice" in unknown.stderr

    existing = _run(
        ["prepare", "--run-dir", str(run_dir), "--reference", str(reference_dir / "manifest.json")]
    )
    assert existing.returncode != 0
    assert "already exists" in existing.stdout

    replayed = _run(
        ["replay", "--run-dir", str(run_dir), "--profile", "baseline", "--partition", "calibration"]
    )
    assert replayed.returncode == 0, replayed.stderr

    _run(["report", "--run-dir", str(run_dir)])
    artifact_path = next(run_dir.glob("artifacts/*.bin"))
    original = artifact_path.read_bytes()
    artifact_path.write_bytes(b"tampered")

    reported = _run(["report", "--run-dir", str(run_dir)])
    assert reported.returncode != 0
    out = json.loads(reported.stdout)
    assert out["status"] == "blocked"
    assert "artifact content changed" in out["reason"]
    assert out["ready_for_calls"] is False

    accepted = _run(["accept", "--run-dir", str(run_dir)])
    assert accepted.returncode != 0
    out = json.loads(accepted.stdout)
    assert out["status"] == "blocked"
    assert "artifact content changed" in out["reason"]

    artifact_path.write_bytes(original)
    reported = _run(["report", "--run-dir", str(run_dir)])
    assert reported.returncode == 0, reported.stderr


def test_replay_rejects_providers_flag_and_unknown_profile(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir)
    run_dir = tmp_path / "run"
    _run(
        ["prepare", "--run-dir", str(run_dir), "--reference", str(reference_dir / "manifest.json")]
    )

    flagged = _run(
        ["replay", "--run-dir", str(run_dir), "--profile", "mvp-core",
         "--partition", "holdout", "--providers"]
    )
    assert flagged.returncode != 0
    assert "--providers" in (flagged.stdout + flagged.stderr)

    bad_profile = _run(
        ["replay", "--run-dir", str(run_dir), "--profile", "unknown", "--partition", "holdout"]
    )
    assert bad_profile.returncode != 0
    assert "profile" in bad_profile.stdout.lower()


def test_prepare_provider_purpose_requires_and_validates_grant(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir, purpose="assets")
    run_dir = tmp_path / "run"
    grant_path = _make_grant_file(reference_dir, tmp_path, purpose="assets")

    prepared = _run(
        [
            "prepare",
            "--run-dir",
            str(run_dir),
            "--reference",
            str(reference_dir / "manifest.json"),
            "--purpose",
            "assets",
            "--grant",
            str(grant_path),
        ]
    )
    assert prepared.returncode == 0, prepared.stderr
    out = json.loads(prepared.stdout)
    assert out["boundary"] == "local"
    assert out["status"] == "prepared"
    assert out["purpose"] == "assets"
    assert out["grant_id"] == "grant-assets"
    assert out["ready_for_calls"] is False


def test_prepare_provider_purpose_blocks_on_missing_or_invalid_grant(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    _write_reference(reference_dir, purpose="assets")
    run_dir = tmp_path / "run"

    missing = _run(
        [
            "prepare",
            "--run-dir",
            str(run_dir),
            "--reference",
            str(reference_dir / "manifest.json"),
            "--purpose",
            "assets",
        ]
    )
    assert missing.returncode != 0
    out = json.loads(missing.stdout)
    assert out["status"] == "blocked"
    assert "grant" in out["reason"].lower()

    mismatched_grant = _make_grant_file(reference_dir, tmp_path, purpose="tts")
    mismatched = _run(
        [
            "prepare",
            "--run-dir",
            str(tmp_path / "run2"),
            "--reference",
            str(reference_dir / "manifest.json"),
            "--purpose",
            "assets",
            "--grant",
            str(mismatched_grant),
        ]
    )
    assert mismatched.returncode != 0
    out = json.loads(mismatched.stdout)
    assert out["status"] == "blocked"
    assert "purpose" in out["reason"].lower()

    expired_grant = _make_grant_file(reference_dir, tmp_path, purpose="assets")
    expired_data = json.loads(expired_grant.read_text(encoding="utf-8"))
    expired_data["expires_at"] = "2020-01-01T00:00:00+00:00"
    expired_grant.write_text(json.dumps(expired_data), encoding="utf-8")
    expired = _run(
        [
            "prepare",
            "--run-dir",
            str(tmp_path / "run3"),
            "--reference",
            str(reference_dir / "manifest.json"),
            "--purpose",
            "assets",
            "--grant",
            str(expired_grant),
        ]
    )
    assert expired.returncode != 0
    out = json.loads(expired.stdout)
    assert out["status"] == "blocked"
