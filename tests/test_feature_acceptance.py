from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest

from triple_hybrid_rag.evaluation.feature_acceptance import (
    load_feature_acceptance_payload,
    validate_feature_acceptance,
)
from triple_hybrid_rag.evaluation.gate_binding import (
    EvalGateBinding,
    build_eval_gate_binding,
    corpus_fingerprint,
)
from triple_hybrid_rag.evaluation.harness import EvalGateRecord, persist_eval_gate_record

_BINDING = EvalGateBinding(
    tenant_id="tenant-a",
    config_fingerprint="config-v1",
    model_fingerprint="model-v1",
    corpus_fingerprint="corpus-v1",
    schema_revision="schema-v1",
    code_revision="code-v1",
)
_RUNNER_VERSION = "feature-acceptance/v1"


def _feature() -> dict[str, Any]:
    return {
        "feature_id": 143,
        "capability_id": "redaction_api",
        "ledger_capability_id": "redaction_api",
        "declared_interfaces": ["/v1/redaction", "RedactionPolicy"],
        "missing_interfaces": [],
        "flag": "rag_redaction_enabled",
        "dependencies": ["redactor_engine"],
        "persistent": True,
        "storage_impact": {"yes": True, "tables": ["rag_audit_events"]},
        "validation_state": "pending",
        "required_metrics": ["evidence_confidence"],
        "threshold_version": "redaction-api/v1",
        "metric_thresholds": {"evidence_confidence": {"min": 0.95, "max": 1.0}},
    }


def _nodeid(interface: str, case: str) -> str:
    return f"tests/feature_acceptance/test_redaction.py::{interface}::{case}"


def _write_runner_artifact(
    root: Path,
    relative_path: str,
    *,
    command: str,
    testcase: str,
    payload_overrides: dict[str, Any] | None = None,
) -> dict[str, str]:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": _RUNNER_VERSION,
        "testcase": testcase,
        "command": command,
        "result": "pass",
        "execution_returncode": 0,
        "checks": ["assertion-observed"],
        "context": {},
    }
    payload.update(payload_overrides or {})
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return {
        "artifact_path": relative_path,
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _write_junit_artifact(root: Path, relative_path: str, xml: str) -> dict[str, str]:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = xml.encode("utf-8")
    path.write_bytes(raw)
    return {
        "artifact_path": relative_path,
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _acceptance_metadata(root: Path, binding: EvalGateBinding = _BINDING) -> dict[str, Any]:
    coverage: dict[str, list[dict[str, Any]]] = {}
    for interface in _feature()["declared_interfaces"]:
        coverage[interface] = []
        for case in (
            "valid_input",
            "invalid_input",
            "tenant_a_b",
            "flag_off",
            "dependency_unavailable",
            "durable_restart",
        ):
            command = f"uv run pytest tests/feature_acceptance/test_redaction.py -k {case}"
            testcase = _nodeid(interface, case)
            context = {
                "capability_id": "redaction_api",
                "command": command,
                "eval_gate_binding": binding.to_dict(),
            }
            artifact = _write_runner_artifact(
                root,
                f"{interface.replace('/', '_')}/{case}.json",
                command=command,
                testcase=testcase,
                payload_overrides={"context": context},
            )
            coverage[interface].append(
                {
                    "case": case,
                    "command": command,
                    "result": "pass",
                    "testcase": testcase,
                    "capability_id": "redaction_api",
                    "eval_gate_binding": binding.to_dict(),
                    **artifact,
                }
            )
    return {
        "tenant_id": binding.tenant_id,
        "capability_id": "redaction_api",
        "eval_gate_binding": binding.to_dict(),
        "required_metrics": ["evidence_confidence"],
        "threshold_version": "redaction-api/v1",
        "metric_thresholds": {"evidence_confidence": {"min": 0.95, "max": 1.0}},
        "feature_acceptance": {
            "capability_id": "redaction_api",
            "coverage": coverage,
        },
    }


def _gate_payload(root: Path, *, binding: EvalGateBinding = _BINDING) -> dict[str, Any]:
    metadata = _acceptance_metadata(root, binding)
    return {
        "gate_id": "eval.redaction_api.acceptance",
        "status": "passing",
        "required_for": ["redaction_api"],
        "latest_run_id": "run-1",
        "metrics": {"pass": True, "recall@10": 1.0, "evidence_confidence": 1.0},
        "metadata": metadata,
        "last_run": {
            "run_id": "run-1",
            "suite": "feature_acceptance",
            "status": "passing",
            "metrics": {"pass": True, "evidence_confidence": 1.0},
            "metadata": metadata,
        },
    }


def _contract_only_feature() -> dict[str, Any]:
    feature = _feature()
    feature.pop("flag")
    feature.pop("dependencies")
    feature.pop("persistent")
    feature["storage_impact"] = {"yes": False, "tables": []}
    feature.pop("required_metrics")
    feature.pop("threshold_version")
    feature.pop("metric_thresholds")
    return feature


def _contract_only_flagged_dependency_feature() -> dict[str, Any]:
    feature = _contract_only_feature()
    feature["flag"] = "rag_contract_only_feature_enabled"
    feature["dependencies"] = ["optional_contract_only_backend"]
    return feature


def _contract_only_durable_feature() -> dict[str, Any]:
    feature = _contract_only_feature()
    feature["persistent"] = True
    feature["storage_impact"] = {"yes": True, "tables": ["rag_agent_checkpoints"]}
    return feature


def _contract_only_gate_payload(root: Path) -> dict[str, Any]:
    payload = _gate_payload(root)
    payload["metrics"] = {"pass": True}
    payload["last_run"]["metrics"] = {"pass": True}
    for metadata in (payload["metadata"], payload["last_run"]["metadata"]):
        metadata.pop("required_metrics", None)
        metadata.pop("threshold_version", None)
        metadata.pop("metric_thresholds", None)
    return payload


def test_feature_acceptance_defaults_pending_without_persisted_gate(tmp_path: Path) -> None:
    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=None,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert result.accepted is False
    assert "missing_persisted_eval_gate" in result.blockers


def test_feature_acceptance_accepts_complete_bound_evidence(tmp_path: Path) -> None:
    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "accepted"
    assert result.accepted is True
    assert result.blockers == ()
    assert result.evidence["capability_id"] == "redaction_api"
    assert result.evidence["binding"] == _BINDING.to_dict()


def test_feature_acceptance_distinguishes_gated_activation_from_acceptance(tmp_path: Path) -> None:
    feature = _feature()
    feature["runtime_selectable"] = False
    feature["implementation_state"] = "gated"

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "accepted"
    assert result.accepted is True


def test_feature_acceptance_rejects_empty_binding(tmp_path: Path) -> None:
    result = validate_feature_acceptance(
        feature=_feature(),
        binding={},
        persisted_payload=_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "invalid_eval_gate_binding_fields" in result.blockers
    assert "missing_eval_gate_binding:tenant_id" in result.blockers


def test_feature_acceptance_rejects_stale_gate_binding_even_when_run_is_current(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    payload["metadata"] = _acceptance_metadata(
        tmp_path,
        EvalGateBinding(
            tenant_id="tenant-a",
            config_fingerprint="old-config",
            model_fingerprint="model-v1",
            corpus_fingerprint="corpus-v1",
            schema_revision="schema-v1",
            code_revision="code-v1",
        ),
    )

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_binding_mismatch:config_fingerprint" in result.blockers
    assert "run_binding_mismatch:config_fingerprint" not in result.blockers


def test_feature_acceptance_rejects_wrong_required_for(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    payload["required_for"] = ["different_capability"]

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_not_required_for_capability" in result.blockers


def test_feature_acceptance_accepts_contract_only_ungated_evidence(tmp_path: Path) -> None:
    result = validate_feature_acceptance(
        feature=_contract_only_feature(),
        binding=_BINDING,
        persisted_payload=_contract_only_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "accepted"
    assert result.accepted is True
    assert result.blockers == ()


def test_feature_acceptance_accepts_contract_only_flagged_dependency_evidence(
    tmp_path: Path,
) -> None:
    result = validate_feature_acceptance(
        feature=_contract_only_flagged_dependency_feature(),
        binding=_BINDING,
        persisted_payload=_contract_only_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "accepted"
    assert result.accepted is True
    assert result.blockers == ()


def test_feature_acceptance_rejects_contract_only_flagged_dependency_missing_cases(
    tmp_path: Path,
) -> None:
    payload = _contract_only_gate_payload(tmp_path)
    for checks in payload["last_run"]["metadata"]["feature_acceptance"]["coverage"].values():
        checks[:] = [
            check
            for check in checks
            if check.get("case") not in {"flag_off", "dependency_unavailable"}
        ]

    result = validate_feature_acceptance(
        feature=_contract_only_flagged_dependency_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_case:/v1/redaction:flag_off" in result.blockers
    assert "missing_case:/v1/redaction:dependency_unavailable" in result.blockers
    assert "missing_case:RedactionPolicy:flag_off" in result.blockers
    assert "missing_case:RedactionPolicy:dependency_unavailable" in result.blockers


def _remove_dependency_case(payload: dict[str, Any]) -> None:
    for metadata in (payload["metadata"], payload["last_run"]["metadata"]):
        for checks in metadata["feature_acceptance"]["coverage"].values():
            checks[:] = [check for check in checks if check.get("case") != "dependency_unavailable"]


def test_feature_acceptance_explicitly_skips_catalog_only_dependency_case(
    tmp_path: Path,
) -> None:
    feature = _contract_only_feature()
    feature["dependencies"] = ["ledger.feature.154"]
    feature["ledger_dependencies"] = ["ledger.feature.154"]
    feature["runtime_dependencies"] = []
    feature["acceptance_requirements"] = {"dependencies": []}
    feature["requires_dependency_unavailable_case"] = False
    payload = _contract_only_gate_payload(tmp_path)
    _remove_dependency_case(payload)

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "accepted"
    assert result.accepted is True
    assert result.blockers == ()


def test_feature_acceptance_legacy_dependency_dicts_remain_conservative(
    tmp_path: Path,
) -> None:
    feature = _contract_only_feature()
    feature["dependencies"] = ["ledger.feature.154"]
    payload = _contract_only_gate_payload(tmp_path)
    _remove_dependency_case(payload)

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_case:/v1/redaction:dependency_unavailable" in result.blockers
    assert "missing_case:RedactionPolicy:dependency_unavailable" in result.blockers


def test_feature_acceptance_false_override_cannot_skip_named_dependency(
    tmp_path: Path,
) -> None:
    feature = _contract_only_feature()
    feature["dependencies"] = ["ledger.feature.154", "runtime_backend"]
    feature["runtime_dependencies"] = []
    feature["acceptance_requirements"] = {"dependencies": []}
    feature["requires_dependency_unavailable_case"] = False
    payload = _contract_only_gate_payload(tmp_path)
    _remove_dependency_case(payload)

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_case:/v1/redaction:dependency_unavailable" in result.blockers
    assert "missing_case:RedactionPolicy:dependency_unavailable" in result.blockers


@pytest.mark.parametrize("dependency_location", ["runtime", "acceptance"])
def test_feature_acceptance_false_override_cannot_skip_runtime_dependency(
    tmp_path: Path,
    dependency_location: str,
) -> None:
    feature = _contract_only_feature()
    feature["dependencies"] = ["ledger.feature.154"]
    feature["runtime_dependencies"] = (
        ["runtime_backend"] if dependency_location == "runtime" else []
    )
    feature["acceptance_requirements"] = {
        "dependencies": ["runtime_backend"] if dependency_location == "acceptance" else []
    }
    feature["requires_dependency_unavailable_case"] = False
    payload = _contract_only_gate_payload(tmp_path)
    _remove_dependency_case(payload)

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_case:/v1/redaction:dependency_unavailable" in result.blockers
    assert "missing_case:RedactionPolicy:dependency_unavailable" in result.blockers


def test_feature_acceptance_accepts_contract_only_ungated_durable_evidence(
    tmp_path: Path,
) -> None:
    result = validate_feature_acceptance(
        feature=_contract_only_durable_feature(),
        binding=_BINDING,
        persisted_payload=_contract_only_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "accepted"
    assert result.accepted is True
    assert result.blockers == ()


def test_feature_acceptance_rejects_contract_only_durable_missing_restart_case(
    tmp_path: Path,
) -> None:
    payload = _contract_only_gate_payload(tmp_path)
    for checks in payload["last_run"]["metadata"]["feature_acceptance"]["coverage"].values():
        checks[:] = [check for check in checks if check.get("case") != "durable_restart"]

    result = validate_feature_acceptance(
        feature=_contract_only_durable_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_case:/v1/redaction:durable_restart" in result.blockers
    assert "missing_case:RedactionPolicy:durable_restart" in result.blockers


def test_feature_acceptance_rejects_contract_only_missing_pass_metric(tmp_path: Path) -> None:
    payload = _contract_only_gate_payload(tmp_path)
    payload["last_run"]["metrics"] = {}

    result = validate_feature_acceptance(
        feature=_contract_only_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_metrics_not_passing" in result.blockers


def test_feature_acceptance_rejects_contract_only_foreign_metric_metadata(tmp_path: Path) -> None:
    payload = _contract_only_gate_payload(tmp_path)
    payload["metadata"]["required_metrics"] = ["foreign_metric"]
    payload["metadata"]["threshold_version"] = "foreign/v1"
    payload["metadata"]["metric_thresholds"] = {"foreign_metric": {"min": 1.0}}

    result = validate_feature_acceptance(
        feature=_contract_only_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_unexpected_metric_contract" in result.blockers


def test_feature_acceptance_rejects_gated_feature_missing_metric_contract(tmp_path: Path) -> None:
    feature = _contract_only_feature()
    feature["evaluation_gate"] = {}

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=_contract_only_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_required_metrics" in result.blockers
    assert "missing_metric_threshold_version" in result.blockers
    assert "missing_metric_thresholds" in result.blockers


def test_feature_acceptance_rejects_partial_metric_contract_on_ungated_feature(
    tmp_path: Path,
) -> None:
    feature = _contract_only_feature()
    feature["threshold_version"] = "partial/v1"

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=_contract_only_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_required_metrics" in result.blockers
    assert "missing_metric_thresholds" in result.blockers
    assert "gate_threshold_version_mismatch" in result.blockers


def test_feature_acceptance_rejects_foreign_metric_contract_when_feature_has_none(
    tmp_path: Path,
) -> None:
    feature = _feature()
    feature.pop("required_metrics")
    feature.pop("threshold_version")
    feature.pop("metric_thresholds")

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_unexpected_metric_contract" in result.blockers
    assert "run_unexpected_metric_contract" in result.blockers


def test_feature_acceptance_rejects_gate_run_metric_requirement_metadata_mismatch(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    payload["metadata"]["required_metrics"] = ["other_metric"]
    payload["last_run"]["metadata"]["threshold_version"] = "old"
    payload["last_run"]["metadata"]["metric_thresholds"] = {
        "evidence_confidence": {"min": 0.90, "max": 1.0}
    }

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_required_metrics_mismatch" in result.blockers
    assert "run_threshold_version_mismatch" in result.blockers
    assert "run_metric_thresholds_mismatch" in result.blockers


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), 10**400, "1.0", True])
def test_feature_acceptance_rejects_invalid_required_metric_values(
    tmp_path: Path, bad_value: object
) -> None:
    payload = _gate_payload(tmp_path)
    payload["metrics"]["evidence_confidence"] = bad_value

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_required_metric_invalid:evidence_confidence" in result.blockers


@pytest.mark.parametrize(
    "override,blocker",
    [
        (
            {"required_metrics": ["evidence_confidence", "evidence_confidence"]},
            "missing_required_metrics",
        ),
        (
            {"metric_thresholds": {"evidence_confidence": {"min": 0.95, "typo_max": 1}}},
            "missing_metric_thresholds",
        ),
        (
            {"metric_thresholds": {"evidence_confidence": {"min": 0.95}, "unmeasured": {"max": 1}}},
            "metric_threshold_names_mismatch",
        ),
    ],
)
def test_feature_acceptance_rejects_malformed_trusted_metric_contract(tmp_path, override, blocker):
    feature = {**_feature(), **override}
    payload = _gate_payload(tmp_path)
    payload["metadata"].update(override)
    payload["last_run"]["metadata"].update(override)
    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )
    assert result.validation_state == "pending"
    assert blocker in result.blockers


def test_feature_acceptance_rejects_missing_run_required_metric_value(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    payload["last_run"]["metrics"].pop("evidence_confidence")

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "run_required_metric_invalid:evidence_confidence" in result.blockers


def test_feature_acceptance_normalizes_existing_evaluator_threshold_metadata(tmp_path: Path):
    payload = _gate_payload(tmp_path)
    legacy_thresholds = {"min_evidence_confidence": 0.95, "max_evidence_confidence": 1.0}
    payload["metadata"]["metric_thresholds"] = legacy_thresholds
    payload["last_run"]["metadata"]["metric_thresholds"] = legacy_thresholds
    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )
    assert result.validation_state == "accepted"


def test_feature_acceptance_rejects_gate_run_required_metric_value_mismatch(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    payload["last_run"]["metrics"]["evidence_confidence"] = 0.99

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "gate_run_metric_mismatch:evidence_confidence" in result.blockers


def test_feature_acceptance_rejects_required_metric_outside_thresholds(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    payload["metrics"]["evidence_confidence"] = 0.94
    payload["last_run"]["metrics"]["evidence_confidence"] = 0.94

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "required_metric_below_min:evidence_confidence" in result.blockers


def test_feature_acceptance_rejects_required_metric_above_max_threshold(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    payload["metrics"]["evidence_confidence"] = 1.01
    payload["last_run"]["metrics"]["evidence_confidence"] = 1.01

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "required_metric_above_max:evidence_confidence" in result.blockers


def test_feature_acceptance_rejects_excluded_feature(tmp_path: Path) -> None:
    feature = _feature()
    feature["excluded"] = {"value": True, "reason": "out of scope"}

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "feature_excluded" in result.blockers


def test_feature_acceptance_rejects_missing_declared_interface_coverage(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    run_metadata = payload["last_run"]["metadata"]
    del run_metadata["feature_acceptance"]["coverage"]["RedactionPolicy"]

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_case:RedactionPolicy:valid_input" in result.blockers
    assert "missing_case:RedactionPolicy:tenant_a_b" in result.blockers


def test_feature_acceptance_requires_storage_impact_restart_case(tmp_path: Path) -> None:
    feature = _feature()
    feature.pop("persistent")
    payload = _gate_payload(tmp_path)
    first_interface = feature["declared_interfaces"][0]
    coverage = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"]
    coverage[first_interface] = [
        check for check in coverage[first_interface] if check["case"] != "durable_restart"
    ]

    result = validate_feature_acceptance(
        feature=feature,
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert f"missing_case:{first_interface}:durable_restart" in result.blockers


def test_feature_acceptance_rejects_required_conditional_cases(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_interface = _feature()["declared_interfaces"][0]
    coverage = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"]
    coverage[first_interface] = [
        check
        for check in coverage[first_interface]
        if check["case"] not in {"flag_off", "dependency_unavailable", "durable_restart"}
    ]

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert f"missing_case:{first_interface}:flag_off" in result.blockers
    assert f"missing_case:{first_interface}:dependency_unavailable" in result.blockers
    assert f"missing_case:{first_interface}:durable_restart" in result.blockers


def test_feature_acceptance_rejects_tampered_artifact(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    (tmp_path / first_check["artifact_path"]).write_text("tampered", encoding="utf-8")

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "artifact_hash_mismatch:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_artifact_escape(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    first_check["artifact_path"] = "../outside.json"
    first_check["artifact_sha256"] = hashlib.sha256(b"outside").hexdigest()

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "artifact_outside_allowlist:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_empty_artifact(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    artifact_path = tmp_path / first_check["artifact_path"]
    artifact_path.write_bytes(b"")
    first_check["artifact_sha256"] = hashlib.sha256(b"").hexdigest()

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "artifact_empty:/v1/redaction:valid_input" in result.blockers


@pytest.mark.parametrize(
    "command",
    [
        "echo pass",
        "uv run true",
        "uv run --no-sync true",
        "uv run --no-build true",
        "uv run --no-build-isolation true",
        "uv --directory . run --no-sync true",
        "uv run",
        "/usr/bin/uv run true",
        "/usr/bin/true",
        "uv run /usr/bin/true",
        "uv run bash -c 'true'",
        "uv run /bin/bash -c 'true'",
        "uv run python -c 'print(1)'",
    ],
)
def test_feature_acceptance_rejects_non_verifying_command(tmp_path: Path, command: str) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    testcase = first_check["testcase"]
    first_check["command"] = command
    context = {
        "capability_id": "redaction_api",
        "command": command,
        "eval_gate_binding": _BINDING.to_dict(),
    }
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=command,
        testcase=testcase,
        payload_overrides={"context": context},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "non_verifying_command:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_status_only_runner_artifact(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={"checks": []},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "runner_artifact_missing_checks:/v1/redaction:valid_input" in result.blockers


@pytest.mark.parametrize(
    ("payload_overrides", "expected_blocker"),
    [
        (
            {"checks": 1, "check_details": {"critical_assertion": False}},
            "runner_artifact_check_failed:/v1/redaction:valid_input:critical_assertion",
        ),
        (
            {"checks": 1, "check_details": ["critical_assertion"]},
            "runner_artifact_check_details_malformed:/v1/redaction:valid_input",
        ),
        (
            {"checks": 1, "check_details": {}},
            "runner_artifact_missing_checks:/v1/redaction:valid_input",
        ),
    ],
)
def test_feature_acceptance_rejects_failed_or_malformed_check_details(
    tmp_path: Path, payload_overrides: dict[str, Any], expected_blocker: str
) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    context = {
        "capability_id": "redaction_api",
        "command": first_check["command"],
        "eval_gate_binding": _BINDING.to_dict(),
    }
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={**payload_overrides, "context": context},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert expected_blocker in result.blockers


@pytest.mark.parametrize(
    "payload_overrides",
    [
        {"checks": [None]},
        {"checks": [""]},
        {"checks": ["   "]},
    ],
)
def test_feature_acceptance_rejects_empty_runner_check_entries(
    tmp_path: Path, payload_overrides: dict[str, Any]
) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    context = {
        "capability_id": "redaction_api",
        "command": first_check["command"],
        "eval_gate_binding": _BINDING.to_dict(),
    }
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={**payload_overrides, "context": context},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "runner_artifact_missing_checks:/v1/redaction:valid_input" in result.blockers


@pytest.mark.parametrize(
    "payload_overrides",
    [
        {"skipped": True},
        {"skip_reason": "dependency unavailable"},
        {"skipped": True, "skip_reason": "dependency unavailable"},
    ],
)
def test_feature_acceptance_rejects_runner_json_marked_skipped(
    tmp_path: Path, payload_overrides: dict[str, Any]
) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    context = {
        "capability_id": "redaction_api",
        "command": first_check["command"],
        "eval_gate_binding": _BINDING.to_dict(),
    }
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={**payload_overrides, "context": context},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "runner_artifact_skipped:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_bool_runner_returncode(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={"execution_returncode": False},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "runner_artifact_returncode_nonzero:/v1/redaction:valid_input" in result.blockers


@pytest.mark.parametrize(
    "execution_metadata",
    [
        {"executes_tests": False},
        {"execution_state": "not_run"},
        {"execution_state": "skipped"},
        {"execution_state": "pending"},
        {"execution_state": "running"},
        {"execution_state": None},
        {"executes_tests": "false"},
    ],
)
def test_feature_acceptance_rejects_explicit_nonexecution(
    tmp_path: Path, execution_metadata: dict[str, Any]
) -> None:
    payload = _gate_payload(tmp_path)
    check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"]["/v1/redaction"][0]
    path = tmp_path / check["artifact_path"]
    artifact = json.loads(path.read_text())
    artifact.update(execution_metadata)
    raw = json.dumps(artifact).encode()
    path.write_bytes(raw)
    check["artifact_sha256"] = hashlib.sha256(raw).hexdigest()

    result = validate_feature_acceptance(
        feature=_feature(), binding=_BINDING, persisted_payload=payload, artifact_root=tmp_path
    )

    assert result.accepted is False
    assert "runner_artifact_not_executed:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_allows_explicit_completed_execution(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"]["/v1/redaction"][0]
    path = tmp_path / check["artifact_path"]
    artifact = json.loads(path.read_text())
    artifact.update(executes_tests=True, execution_state="completed")
    raw = json.dumps(artifact).encode()
    path.write_bytes(raw)
    check["artifact_sha256"] = hashlib.sha256(raw).hexdigest()

    result = validate_feature_acceptance(
        feature=_feature(), binding=_BINDING, persisted_payload=payload, artifact_root=tmp_path
    )

    assert result.accepted is True


def test_feature_acceptance_rejects_all_skipped_junit_artifact(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    first_check["testcase"] = "tests.feature_acceptance::test_valid_input"
    artifact = _write_junit_artifact(
        tmp_path,
        first_check["artifact_path"].replace(".json", ".xml"),
        '<testsuite tests="1" skipped="1"><testcase classname="tests.feature_acceptance" '
        'name="test_valid_input"><skipped /></testcase></testsuite>',
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "junit_artifact_skipped:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_noop_status_only_case(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    first_check.pop("command")
    first_check.pop("artifact_sha256")

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_command:/v1/redaction:valid_input" in result.blockers
    assert "missing_artifact_hash:/v1/redaction:valid_input" in result.blockers


class _NoTransactionConnection:
    async def execute(self, *_args: object) -> None:
        raise AssertionError("set_config must not run without a real transaction")


@pytest.mark.asyncio
async def test_feature_acceptance_loader_fails_closed_without_transaction() -> None:
    assert (
        await load_feature_acceptance_payload(
            _NoTransactionConnection(),
            tenant_id="tenant-a",
            capability_id="redaction_api",
        )
        is None
    )


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_feature_acceptance_loads_tenant_scoped_eval_gate_from_synthetic_postgres(
    tmp_path: Path,
) -> None:
    if os.environ.get("THR_RUN_LIVE_FEATURE_ACCEPTANCE") != "1":
        pytest.skip("set THR_RUN_LIVE_FEATURE_ACCEPTANCE=1 for live feature acceptance DB check")
    dsn = os.environ["THR_COMPLETION_DATABASE_URL"]
    import asyncpg

    conn = await asyncpg.connect(dsn, timeout=5)
    tenants = ("feature-acceptance-tenant-a", "feature-acceptance-tenant-b")
    run_ids: list[tuple[str, str]] = []
    gate_id = "eval.redaction_api.acceptance.live"
    try:
        missing = [
            table
            for table in ("rag_eval_runs", "rag_eval_gates")
            if await conn.fetchval("SELECT to_regclass($1)", table) is None
        ]
        if missing:
            pytest.skip(f"live database lacks eval gate tables: {', '.join(missing)}")

        for tenant in tenants:
            tenant_binding = EvalGateBinding(
                tenant_id=tenant,
                config_fingerprint="config-live",
                model_fingerprint="model-live",
                corpus_fingerprint="corpus-live",
                schema_revision="schema-live",
                code_revision="code-live",
            )
            metadata = _acceptance_metadata(tmp_path / tenant, tenant_binding)
            record = EvalGateRecord(
                gate_id=gate_id,
                status="passing",
                suite="feature_acceptance_live",
                completed_at="2026-09-08T00:00:00+00:00",
                metrics={"pass": True, "recall@10": 1.0, "evidence_confidence": 1.0},
                metadata=metadata,
            )
            run_id = await persist_eval_gate_record(
                conn,
                record,
                tenant_id=tenant,
                required_for=("redaction_api",),
            )
            run_ids.append((tenant, run_id))

        tenant_a_binding = EvalGateBinding(
            tenant_id=tenants[0],
            config_fingerprint="config-live",
            model_fingerprint="model-live",
            corpus_fingerprint="corpus-live",
            schema_revision="schema-live",
            code_revision="code-live",
        )
        tenant_b_binding = EvalGateBinding(
            tenant_id=tenants[1],
            config_fingerprint="config-live",
            model_fingerprint="model-live",
            corpus_fingerprint="corpus-live",
            schema_revision="schema-live",
            code_revision="code-live",
        )
        payload_a = await load_feature_acceptance_payload(
            conn,
            tenant_id=tenants[0],
            capability_id="redaction_api",
        )
        payload_b = await load_feature_acceptance_payload(
            conn,
            tenant_id=tenants[1],
            capability_id="redaction_api",
        )
        tenant_context_after_load = await conn.fetchval(
            "SELECT current_setting('app.tenant_id', true)"
        )

        assert tenant_context_after_load in (None, "")
        assert payload_a is not None
        assert payload_b is not None
        assert payload_a["latest_run_id"] == run_ids[0][1]
        assert payload_b["latest_run_id"] == run_ids[1][1]
        assert validate_feature_acceptance(
            feature=_feature(),
            binding=tenant_a_binding,
            persisted_payload=payload_a,
            artifact_root=tmp_path / tenants[0],
        ).accepted
        assert validate_feature_acceptance(
            feature=_feature(),
            binding=tenant_b_binding,
            persisted_payload=payload_b,
            artifact_root=tmp_path / tenants[1],
        ).accepted
        cross_tenant_result = validate_feature_acceptance(
            feature=_feature(),
            binding=tenant_a_binding,
            persisted_payload=payload_b,
            artifact_root=tmp_path / tenants[1],
        )
        assert not cross_tenant_result.accepted
        assert "gate_binding_mismatch:tenant_id" in cross_tenant_result.blockers
    finally:
        for tenant in tenants:
            await conn.execute("SELECT set_config('app.tenant_id', $1, false)", tenant)
            await conn.execute(
                "DELETE FROM rag_eval_gates WHERE tenant_id = $1 AND gate_id = $2",
                tenant,
                gate_id,
            )
            await conn.execute(
                "DELETE FROM rag_eval_runs WHERE tenant_id = $1 AND suite_name = $2",
                tenant,
                "feature_acceptance_live",
            )
        await conn.close()


def _xml_attr(value: str) -> str:
    return (
        value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )


def _junit_properties(
    *, binding: EvalGateBinding = _BINDING, command: str, capability_id: str = "redaction_api"
) -> str:
    return (
        "<properties>"
        f'<property name="capability_id" value="{_xml_attr(capability_id)}" />'
        f'<property name="command" value="{_xml_attr(command)}" />'
        f'<property name="eval_gate_binding" value="{_xml_attr(json.dumps(binding.to_dict(), sort_keys=True))}" />'
        "</properties>"
    )


def test_feature_acceptance_rejects_gate_metadata_acceptance_without_latest_run_coverage(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    payload["last_run"]["metadata"] = {
        "tenant_id": _BINDING.tenant_id,
        "capability_id": "redaction_api",
        "eval_gate_binding": _BINDING.to_dict(),
    }

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_latest_run_feature_acceptance_metadata" in result.blockers


def test_feature_acceptance_rejects_runner_json_context_without_exact_binding(
    tmp_path: Path,
) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={"context": {"tenant_a": "tenant-a"}},
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "runner_artifact_missing_context:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_runner_json_wrong_binding_field(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    wrong_binding = dict(_BINDING.to_dict())
    wrong_binding["corpus_fingerprint"] = "other-corpus"
    artifact = _write_runner_artifact(
        tmp_path,
        first_check["artifact_path"],
        command=first_check["command"],
        testcase=first_check["testcase"],
        payload_overrides={
            "context": {
                "capability_id": "redaction_api",
                "command": first_check["command"],
                "eval_gate_binding": wrong_binding,
            }
        },
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert (
        "runner_artifact_context_mismatch:corpus_fingerprint:/v1/redaction:valid_input"
        in result.blockers
    )


def test_feature_acceptance_accepts_bound_junit_testcase_properties(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    first_check["testcase"] = "tests.feature_acceptance::test_valid_input"
    artifact = _write_junit_artifact(
        tmp_path,
        first_check["artifact_path"].replace(".json", ".xml"),
        '<testsuite tests="1"><testcase classname="tests.feature_acceptance" '
        f'name="test_valid_input">{_junit_properties(command=first_check["command"])}</testcase></testsuite>',
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.accepted is True


def test_feature_acceptance_rejects_junit_binding_from_sibling_testcase(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    first_check["testcase"] = "tests.feature_acceptance::test_valid_input"
    artifact = _write_junit_artifact(
        tmp_path,
        first_check["artifact_path"].replace(".json", ".xml"),
        '<testsuite tests="2">'
        '<testcase classname="tests.feature_acceptance" name="test_valid_input" />'
        '<testcase classname="tests.feature_acceptance" name="test_sibling">'
        f"{_junit_properties(command=first_check['command'])}</testcase>"
        "</testsuite>",
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "junit_artifact_missing_binding:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_junit_wrong_command(tmp_path: Path) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    first_check["testcase"] = "tests.feature_acceptance::test_valid_input"
    artifact = _write_junit_artifact(
        tmp_path,
        first_check["artifact_path"].replace(".json", ".xml"),
        '<testsuite tests="1"><testcase classname="tests.feature_acceptance" '
        f'name="test_valid_input">{_junit_properties(command="uv run pytest other")}</testcase></testsuite>',
    )
    first_check.update(artifact)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "junit_artifact_binding_mismatch:command:/v1/redaction:valid_input" in result.blockers


def test_feature_acceptance_rejects_binding_sentinel_values(tmp_path: Path) -> None:
    bad_binding = {
        "tenant_id": "None",
        "config_fingerprint": "null",
        "model_fingerprint": "undefined",
        "corpus_fingerprint": " ",
        "schema_revision": 123,
        "code_revision": "code-v1",
    }

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=cast(Any, bad_binding),
        persisted_payload=_gate_payload(tmp_path),
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "missing_eval_gate_binding:tenant_id" in result.blockers
    assert "missing_eval_gate_binding:config_fingerprint" in result.blockers
    assert "missing_eval_gate_binding:model_fingerprint" in result.blockers
    assert "missing_eval_gate_binding:corpus_fingerprint" in result.blockers
    assert "invalid_eval_gate_binding:schema_revision" in result.blockers


def test_gate_binding_rejects_invalid_tenant_and_corpus_inputs() -> None:
    with pytest.raises(ValueError):
        build_eval_gate_binding(config={}, tenant_id="None", corpus_id="corpus")
    with pytest.raises(ValueError):
        build_eval_gate_binding(config={}, tenant_id=123, corpus_id="corpus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        corpus_fingerprint(corpus_id="undefined")


def test_corpus_fingerprint_rejects_bool_revision_but_accepts_int_revision() -> None:
    assert corpus_fingerprint(corpus_id="corpus", corpus_revision=1)
    with pytest.raises(ValueError):
        corpus_fingerprint(corpus_id="corpus", corpus_revision=True)


def test_corpus_fingerprint_includes_nested_relative_files_and_fails_closed(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    nested = corpus / "nested"
    nested.mkdir(parents=True)
    (corpus / "root.txt").write_text("root", encoding="utf-8")
    child = nested / "child.txt"
    child.write_text("child", encoding="utf-8")

    before = corpus_fingerprint(corpus_id="corpus", corpus_dir=corpus)
    child.write_text("changed", encoding="utf-8")
    after = corpus_fingerprint(corpus_id="corpus", corpus_dir=corpus)

    assert before != after
    with pytest.raises(FileNotFoundError):
        corpus_fingerprint(corpus_id="corpus", corpus_dir=tmp_path / "missing")


def test_corpus_fingerprint_rejects_symlink_escape(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (corpus / "escape.txt").symlink_to(outside)

    with pytest.raises(FileNotFoundError):
        corpus_fingerprint(corpus_id="corpus", corpus_dir=corpus)


def test_corpus_fingerprint_rejects_symlink_directory_escape(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (corpus / "external-dir").symlink_to(outside, target_is_directory=True)

    with pytest.raises(FileNotFoundError):
        corpus_fingerprint(corpus_id="corpus", corpus_dir=corpus)


def test_corpus_fingerprint_rejects_broken_symlink(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "broken.txt").symlink_to(tmp_path / "missing.txt")

    with pytest.raises(FileNotFoundError):
        corpus_fingerprint(corpus_id="corpus", corpus_dir=corpus)


def test_feature_acceptance_rejects_oversized_artifact_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _gate_payload(tmp_path)
    first_check = payload["last_run"]["metadata"]["feature_acceptance"]["coverage"][
        "/v1/redaction"
    ][0]
    artifact_path = tmp_path / first_check["artifact_path"]
    artifact_path.write_bytes(b"x" * 1_000_001)
    first_check["artifact_sha256"] = hashlib.sha256(b"x" * 1_000_001).hexdigest()

    original_read_bytes = Path.read_bytes

    def fail_read_bytes(self: Path) -> bytes:
        if self == artifact_path.resolve():
            raise AssertionError("oversized artifact should be rejected before read_bytes")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

    result = validate_feature_acceptance(
        feature=_feature(),
        binding=_BINDING,
        persisted_payload=payload,
        artifact_root=tmp_path,
    )

    assert result.validation_state == "pending"
    assert "artifact_too_large:/v1/redaction:valid_input" in result.blockers
