from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.feature_acceptance_import import (
    import_acceptance_manifest,
    publish_acceptance_manifest,
)
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding

_BINDING = EvalGateBinding(
    tenant_id="tenant-a",
    config_fingerprint="config-v1",
    model_fingerprint="model-v1",
    corpus_fingerprint="corpus-v1",
    schema_revision="schema-v1",
    code_revision="code-v1",
)


def _feature(*, metrics: bool = False) -> dict[str, Any]:
    feature: dict[str, Any] = {
        "feature_id": 9001,
        "capability_id": "acceptance_import_test",
        "ledger_capability_id": "acceptance_import_test",
        "declared_interfaces": ["library", "CLI"],
        "missing_interfaces": [],
        "config_flag": "rag_acceptance_import_enabled",
        "dependencies": ["optional_backend"],
        "storage_impact": {"yes": True, "tables": ["rag_acceptance_test"]},
        "validation_state": "pending",
    }
    if metrics:
        feature.update(
            {
                "required_metrics": ["evidence_confidence"],
                "threshold_version": "acceptance-test/v1",
                "metric_thresholds": {"evidence_confidence": {"min": 0.95}},
                "evaluation_gate": {"gate_id": "eval.acceptance_import_test.required"},
            }
        )
    else:
        feature.update({"required_metrics": [], "threshold_version": "", "metric_thresholds": {}})
    return feature


def _loader(feature: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return [feature or _feature()]


def _patch_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.build_eval_gate_binding",
        lambda **_kwargs: _BINDING,
    )


def _runner_artifact(
    root: Path,
    *,
    interface: str,
    case: str,
    binding: EvalGateBinding = _BINDING,
    capability_id: str = "acceptance_import_test",
    command: str | None = None,
) -> dict[str, Any]:
    command = (
        command or f"uv run --no-sync pytest tests/feature_acceptance/test_acceptance.py -k {case}"
    )
    testcase = f"tests.feature_acceptance.test_acceptance::{interface}::{case}"
    relative = f"{interface}/{case}.json"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "feature-acceptance/v1",
        "testcase": testcase,
        "command": command,
        "result": "pass",
        "execution_returncode": 0,
        "checks": ["assertion-observed"],
        "context": {
            "capability_id": capability_id,
            "command": command,
            "eval_gate_binding": binding.to_dict(),
        },
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return {
        "case": case,
        "command": command,
        "result": "pass",
        "testcase": testcase,
        "capability_id": capability_id,
        "eval_gate_binding": binding.to_dict(),
        "artifact_path": relative,
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _manifest(root: Path, feature: dict[str, Any] | None = None) -> Path:
    active_feature = feature or _feature()
    cases = [
        "valid_input",
        "invalid_input",
        "tenant_a_b",
        "flag_off",
        "dependency_unavailable",
        "durable_restart",
    ]
    coverage = {
        interface: [_runner_artifact(root, interface=interface, case=case) for case in cases]
        for interface in active_feature["declared_interfaces"]
    }
    metrics: dict[str, Any] = {"pass": True}
    if active_feature.get("required_metrics"):
        metrics["evidence_confidence"] = 0.99
    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "version": "feature-acceptance-manifest/v1",
                "feature_id": active_feature["feature_id"],
                "capability_id": active_feature["capability_id"],
                "tenant_id": "tenant-a",
                "corpus": {"id": "corpus-a", "revision": "1"},
                "metrics": metrics,
                "coverage": coverage,
                "completed_at": "2026-09-08T00:00:00+00:00",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return path


def test_import_acceptance_manifest_accepts_full_evidence_without_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)

    result = import_acceptance_manifest(
        manifest,
        artifact_root=tmp_path,
        tenant_id="tenant-a",
        config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
        feature_records_loader=_loader,
    )

    assert result.acceptance.accepted is True
    assert result.run_id is None
    assert result.record.gate_id == "feature-acceptance.acceptance_import_test"
    assert result.persisted_payload["required_for"] == ["acceptance_import_test"]
    assert result.record.metadata["eval_gate_binding"] == _BINDING.to_dict()


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        ("missing_case", "missing_case:library:durable_restart"),
        ("hash", "artifact_hash_mismatch:library:valid_input"),
        ("tenant", "case_binding_mismatch:tenant_id:library:valid_input"),
        ("code", "case_binding_mismatch:code_revision:library:valid_input"),
    ],
)
def test_import_acceptance_manifest_rejects_wrong_or_malformed_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate: str,
    expected: str,
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    first = payload["coverage"]["library"][0]
    if mutate == "missing_case":
        payload["coverage"]["library"] = [
            check for check in payload["coverage"]["library"] if check["case"] != "durable_restart"
        ]
    elif mutate == "hash":
        first["artifact_sha256"] = "0" * 64
    elif mutate == "tenant":
        first["eval_gate_binding"]["tenant_id"] = "tenant-b"
    elif mutate == "code":
        first["eval_gate_binding"]["code_revision"] = "code-stale"
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        import_acceptance_manifest(
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=_loader,
        )

    assert expected in str(exc.value)


def test_import_acceptance_manifest_preserves_metric_requirements_and_blocks_missing_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    feature = _feature(metrics=True)
    manifest = _manifest(tmp_path, feature)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["metrics"] = {"pass": True}
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        import_acceptance_manifest(
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=lambda: _loader(feature),
        )

    assert "gate_required_metric_invalid:evidence_confidence" in str(exc.value)


def test_import_acceptance_manifest_rejects_manifest_metric_contract_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    feature = _feature(metrics=True)
    manifest = _manifest(tmp_path, feature)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["metadata"] = {
        "metric_requirements": {
            "required_metrics": ["foreign_metric"],
            "threshold_version": "foreign/v1",
            "metric_thresholds": {"foreign_metric": {"min": 1.0}},
        }
    }
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="metric contract must match registry"):
        import_acceptance_manifest(
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=lambda: _loader(feature),
        )


@pytest.mark.asyncio
async def test_publish_acceptance_manifest_does_not_persist_invalid_metric_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    feature = _feature(metrics=True)
    manifest = _manifest(tmp_path, feature)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["metadata"] = {
        "metric_requirements": {
            "required_metrics": ["foreign_metric"],
            "threshold_version": "foreign/v1",
            "metric_thresholds": {"foreign_metric": {"min": 1.0}},
        }
    }
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    persisted: list[Any] = []

    async def fake_persist(*args: Any, **kwargs: Any) -> str:
        persisted.append((args, kwargs))
        return "run-id"

    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.persist_eval_gate_record",
        fake_persist,
    )

    with pytest.raises(ValueError, match="metric contract must match registry"):
        await publish_acceptance_manifest(
            object(),
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=lambda: _loader(feature),
        )

    assert persisted == []


@pytest.mark.asyncio
async def test_publish_acceptance_manifest_requires_matching_readback_gate_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)

    async def fake_persist(_connection: Any, _record: Any, **_kwargs: Any) -> str:
        return "run-accepted"

    async def fake_load(_connection: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "gate_id": "feature-acceptance.other",
            "status": "passing",
            "required_for": ["acceptance_import_test"],
            "latest_run_id": "run-accepted",
            "metrics": {"pass": True},
            "metadata": {},
            "last_run": {"run_id": "run-accepted", "status": "passing", "metadata": {}},
        }

    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.persist_eval_gate_record",
        fake_persist,
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.load_feature_acceptance_payload",
        fake_load,
    )

    with pytest.raises(ValueError, match="different gate_id"):
        await publish_acceptance_manifest(
            "conn",
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=_loader,
        )


@pytest.mark.asyncio
async def test_publish_acceptance_manifest_requires_matching_readback_latest_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)

    async def fake_persist(_connection: Any, _record: Any, **_kwargs: Any) -> str:
        return "run-accepted"

    async def fake_load(_connection: Any, **_kwargs: Any) -> dict[str, Any]:
        result = import_acceptance_manifest(
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=_loader,
        )
        payload = dict(result.persisted_payload)
        payload["latest_run_id"] = "run-other"
        payload["last_run"] = dict(payload["last_run"], run_id="run-other")
        return payload

    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.persist_eval_gate_record",
        fake_persist,
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.load_feature_acceptance_payload",
        fake_load,
    )

    with pytest.raises(ValueError, match="different latest_run_id"):
        await publish_acceptance_manifest(
            "conn",
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=_loader,
        )


@pytest.mark.asyncio
async def test_publish_acceptance_manifest_does_not_persist_invalid_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["coverage"]["library"][0]["artifact_sha256"] = "0" * 64
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    persisted: list[Any] = []

    async def fake_persist(*args: Any, **kwargs: Any) -> str:
        persisted.append((args, kwargs))
        return "run-id"

    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.persist_eval_gate_record",
        fake_persist,
    )

    with pytest.raises(ValueError, match="artifact_hash_mismatch"):
        await publish_acceptance_manifest(
            object(),
            manifest,
            artifact_root=tmp_path,
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=_loader,
        )

    assert persisted == []


@pytest.mark.asyncio
async def test_publish_acceptance_manifest_uses_injected_connection_and_readback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)
    calls: list[tuple[Any, ...]] = []

    async def fake_persist(connection: Any, record: Any, **kwargs: Any) -> str:
        calls.append((connection, record, kwargs))
        return "run-accepted"

    async def fake_load(connection: Any, **kwargs: Any) -> dict[str, Any]:
        assert connection == "conn"
        assert kwargs == {"tenant_id": "tenant-a", "capability_id": "acceptance_import_test"}
        record = calls[0][1]
        return {
            "gate_id": record.gate_id,
            "name": record.gate_id,
            "status": record.status,
            "required_for": ["acceptance_import_test"],
            "latest_run_id": "run-accepted",
            "metrics": dict(record.metrics),
            "metadata": dict(record.metadata),
            "last_run": {
                "run_id": "run-accepted",
                "suite": record.suite,
                "status": record.status,
                "metrics": dict(record.metrics),
                "metadata": dict(record.metadata),
            },
        }

    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.persist_eval_gate_record",
        fake_persist,
    )
    monkeypatch.setattr(
        "triple_hybrid_rag.evaluation.feature_acceptance_import.load_feature_acceptance_payload",
        fake_load,
    )

    result = await publish_acceptance_manifest(
        "conn",
        manifest,
        artifact_root=tmp_path,
        tenant_id="tenant-a",
        config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
        feature_records_loader=_loader,
    )

    assert result.run_id == "run-accepted"
    assert result.acceptance.accepted is True
    assert calls[0][0] == "conn"
    assert calls[0][1].gate_id == "feature-acceptance.acceptance_import_test"
    assert calls[0][2] == {
        "tenant_id": "tenant-a",
        "required_for": ("acceptance_import_test",),
    }


@pytest.mark.parametrize(
    "runtime_root",
    [
        Path("src/triple_hybrid_rag"),
        Path("database"),
        Path("dashboard/backend"),
        Path("skills/triple-hybrid-rag"),
    ],
)
def test_import_acceptance_manifest_rejects_packaged_runtime_resource_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_root: Path
) -> None:
    _patch_binding(monkeypatch)
    manifest = _manifest(tmp_path)

    with pytest.raises(ValueError, match="artifact root must not be inside packaged runtime"):
        import_acceptance_manifest(
            manifest,
            artifact_root=runtime_root.resolve(),
            tenant_id="tenant-a",
            config=RAGConfig(_env_file=None),  # type: ignore[call-arg]
            feature_records_loader=_loader,
        )
