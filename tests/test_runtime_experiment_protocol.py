from __future__ import annotations

import hashlib
import stat
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from voice_agent.runtime_experiments import (
    ArtifactReceipt,
    EvidenceOrigin,
    ExperimentStore,
    ExperimentStoreError,
    InputDigest,
    RunManifest,
    RunPurpose,
    RunStage,
    RunStatus,
)


def manifest(*, source: str = "a" * 64) -> RunManifest:
    return RunManifest(
        run_id=uuid4(), purpose=RunPurpose.OFFLINE, reference_sha256="b" * 64,
        source_sha256=source, baseline_profile_sha256="c" * 64,
        candidate_profile_sha256="d" * 64, corpus_sha256="e" * 64,
        seed=20260923, llm_model="test-model", stt_model="test-stt",
        tts_model="test-tts", voice_sha256="f" * 64,
        inputs=(InputDigest(name="fixture", sha256=hashlib.sha256(b"sample").hexdigest()),),
    )


def test_private_run_roundtrip_and_hash_binding(tmp_path: Path) -> None:
    # Given a new local run and an explicitly captured input.
    identity = manifest()
    run_dir = tmp_path / "runtime"
    store = ExperimentStore.prepare(run_dir, identity, {"fixture": b"sample"})

    # When evidence is added, then status remains derived from assessment, not presence.
    evidence = store.add_artifact("replay", b'{"case":"I01","valid":true}',
                                  EvidenceOrigin.SYNTHETIC)
    assert store.report().replay == RunStatus.NOT_RUN
    _ = store.assess(RunStage.REPLAY, RunStatus.PASS, evidence)
    report = ExperimentStore.open(run_dir, expected=identity).report()

    # Then the run is private and only the evidenced stage is passed.
    assert report.replay == RunStatus.PASS
    assert report.technical_accepted is False
    assert report.provider_comparison == RunStatus.NOT_RUN
    assert report.phone_qualification == RunStatus.NOT_RUN
    assert stat.S_IMODE(run_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((run_dir / "manifest.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((run_dir / evidence.path).stat().st_mode) == 0o600


def test_tamper_existing_directory_and_secret_payload_are_rejected(tmp_path: Path) -> None:
    # Given an existing control run.
    identity = manifest()
    run_dir = tmp_path / "runtime"
    store = ExperimentStore.prepare(run_dir, identity, {"fixture": b"sample"})
    control = (run_dir / "manifest.json").read_bytes()

    # When preparation repeats or sensitive evidence arrives, neither changes the control.
    with pytest.raises(FileExistsError):
        _ = ExperimentStore.prepare(run_dir, manifest(), {"fixture": b"sample"})
    with pytest.raises(ExperimentStoreError, match="sensitive"):
        _ = store.add_artifact("event", b'{"authorization":"Bearer testing"}',
                               EvidenceOrigin.SYNTHETIC)
    assert (run_dir / "manifest.json").read_bytes() == control

    # When the artifact changes, then reopening refuses the receipt-backed read.
    evidence = store.add_artifact("event", b'{"valid":true}', EvidenceOrigin.SYNTHETIC)
    _ = (run_dir / evidence.path).write_bytes(b'{"valid":false}')
    with pytest.raises(ExperimentStoreError, match="artifact content changed"):
        _ = ExperimentStore.open(run_dir)


def test_input_and_manifest_drift_invalidate_reads(tmp_path: Path) -> None:
    # Given two separate runs with distinct original identities.
    first = manifest()
    second = manifest()
    input_run = ExperimentStore.prepare(tmp_path / "inputs", first, {"fixture": b"sample"})
    manifest_run = ExperimentStore.prepare(tmp_path / "manifest", second, {"fixture": b"sample"})

    # When a captured input or the frozen manifest changes, then reads fail.
    _ = (input_run.run_dir / "inputs" / "fixture").write_bytes(b"changed")
    with pytest.raises(ExperimentStoreError, match="input content changed"):
        _ = input_run.report()
    changed = second.model_copy(update={"source_sha256": "0" * 64})
    _ = (manifest_run.run_dir / "manifest.json").write_text(changed.model_dump_json())
    with pytest.raises(ExperimentStoreError, match="manifest content changed"):
        _ = manifest_run.report()


def test_changed_identity_and_receipt_chain_are_rejected(tmp_path: Path) -> None:
    # Given a run with a recorded artifact.
    identity = manifest()
    store = ExperimentStore.prepare(tmp_path / "runtime", identity, {"fixture": b"sample"})
    _ = store.add_artifact("replay", b"safe evidence", EvidenceOrigin.SYNTHETIC)

    # When another identity is supplied or a receipt is changed, reopening fails.
    with pytest.raises(ExperimentStoreError, match="identity changed"):
        _ = ExperimentStore.open(store.run_dir, expected=manifest())
    path = store.run_dir / "receipts.jsonl"
    lines = path.read_text().splitlines()
    changed_receipt = ArtifactReceipt.model_validate_json(lines[1])
    changed = changed_receipt.model_copy(update={"origin": EvidenceOrigin.REAL_PROVIDER})
    _ = path.write_text("\n".join([lines[0], changed.model_dump_json()]) + "\n")
    with pytest.raises(ExperimentStoreError, match="receipt seal changed"):
        _ = ExperimentStore.open(store.run_dir)


def test_synthetic_cannot_substitute_for_provider_evidence(tmp_path: Path) -> None:
    # Given separate synthetic and provider-origin artifacts.
    store = ExperimentStore.prepare(tmp_path / "runtime", manifest(), {"fixture": b"sample"})
    synthetic = store.add_artifact("comparison", b"controlled result", EvidenceOrigin.SYNTHETIC)
    provider = store.add_artifact("comparison", b"provider result", EvidenceOrigin.REAL_PROVIDER)

    # When a provider assessment cites synthetic or altered provenance, it is rejected.
    with pytest.raises(ExperimentStoreError, match="provider PASS"):
        _ = store.assess(RunStage.PROVIDER_COMPARISON, RunStatus.PASS, synthetic)
    with pytest.raises(ExperimentStoreError, match="another run"):
        _ = store.assess(RunStage.PROVIDER_COMPARISON, RunStatus.PASS,
                         synthetic.model_copy(update={"origin": EvidenceOrigin.REAL_PROVIDER}))
    assert store.report().provider_comparison == RunStatus.NOT_RUN

    # Then a genuine origin remains identifiable but is not technical acceptance.
    _ = store.assess(RunStage.PROVIDER_COMPARISON, RunStatus.INCONCLUSIVE, provider)
    assert ExperimentStore.open(store.run_dir).report().technical_accepted is False


def test_schema_and_secret_input_fail_before_run_creation(tmp_path: Path) -> None:
    # Given an invalid version/extra field or a secret-bearing input.
    identity = manifest()
    with pytest.raises(ValidationError):
        _ = RunManifest.model_validate({**identity.model_dump(), "protocol": "suite-v4"})
    with pytest.raises(ValidationError):
        _ = RunManifest.model_validate({**identity.model_dump(), "credential": "unexpected"})
    with pytest.raises(ValidationError):
        _ = RunManifest.model_validate({**identity.model_dump(), "llm_model": "api_key"})

    # When preparation receives sensitive content, it creates no run.
    with pytest.raises(ExperimentStoreError, match="sensitive"):
        _ = ExperimentStore.prepare(tmp_path / "runtime", identity,
                                    {"fixture": b"api_key=example"})
    assert not (tmp_path / "runtime").exists()
