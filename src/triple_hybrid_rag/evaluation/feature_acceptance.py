"""Validate native feature acceptance evidence without promoting features by status text."""

from __future__ import annotations

import hashlib
import json
import math
import shlex
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding

AcceptanceState = Literal["accepted", "pending"]

_BINDING_FIELDS: tuple[str, ...] = (
    "tenant_id",
    "config_fingerprint",
    "model_fingerprint",
    "corpus_fingerprint",
    "schema_revision",
    "code_revision",
)
_BASE_REQUIRED_CASES: tuple[str, ...] = (
    "valid_input",
    "invalid_input",
    "tenant_a_b",
)
_MAX_ARTIFACT_BYTES = 1_000_000
_NON_VERIFYING_COMMANDS = {"", ":", "echo", "printf", "true", "false", "test"}
_RUNNER_JSON_VERSION = "feature-acceptance/v1"


@dataclass(frozen=True)
class FeatureAcceptanceResult:
    """Pure validation result for one ledger feature acceptance candidate."""

    validation_state: AcceptanceState
    accepted: bool
    blockers: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "validation_state": self.validation_state,
            "accepted": self.accepted,
            "blockers": list(self.blockers),
            "evidence": dict(self.evidence),
        }


def validate_feature_acceptance(
    *,
    feature: Mapping[str, Any],
    binding: EvalGateBinding | Mapping[str, str],
    persisted_payload: Mapping[str, Any] | None,
    artifact_root: Path | str,
) -> FeatureAcceptanceResult:
    """Validate persisted eval evidence for one feature.

    This is a fail-closed attestation validator. It verifies that a supported
    runner artifact agrees with gate/run metadata and artifact hashes. It does
    not provide cryptographic proof that the recorded command really executed;
    callers must only pass artifacts from trusted local validation runners.
    """

    blockers: list[str] = []
    artifact_root_path = Path(artifact_root).resolve()
    binding_values, binding_blockers = _binding_dict(binding)
    blockers.extend(binding_blockers)
    capability_id = _non_empty_str(feature.get("capability_id"))
    declared_interfaces = _string_sequence(feature.get("declared_interfaces"))

    if _is_excluded(feature):
        blockers.append("feature_excluded")
    if not capability_id:
        blockers.append("missing_feature_capability_id")
    if not declared_interfaces:
        blockers.append("missing_declared_interfaces")
    if feature.get("missing_interfaces"):
        blockers.append("declared_interfaces_not_implemented")
    if persisted_payload is None:
        blockers.append("missing_persisted_eval_gate")
        return _pending(blockers)
    if not artifact_root_path.is_dir():
        blockers.append("artifact_root_missing")

    gate = _mapping_value(persisted_payload)
    last_run = _mapping_value(gate.get("last_run"))
    latest_run_id = _non_empty_str(gate.get("latest_run_id"))
    run_id = _non_empty_str(last_run.get("run_id"))

    if _normalized_status(gate.get("status")) != "passing":
        blockers.append("gate_not_passing")
    if not latest_run_id:
        blockers.append("gate_missing_latest_run_id")
    if not last_run:
        blockers.append("gate_missing_latest_run")
    elif run_id != latest_run_id:
        blockers.append("gate_latest_run_mismatch")
    if last_run and _normalized_status(last_run.get("status")) != "passing":
        blockers.append("latest_run_not_passing")
    required_for = set(_string_sequence(gate.get("required_for")))
    if capability_id and capability_id not in required_for:
        blockers.append("gate_not_required_for_capability")

    gate_metadata = _mapping_value(gate.get("metadata"))
    run_metadata = _mapping_value(last_run.get("metadata"))
    blockers.extend(
        _metrics_blockers(
            feature=feature,
            gate_metrics=_mapping_value(gate.get("metrics")),
            run_metrics=_mapping_value(last_run.get("metrics")),
            gate_metadata=gate_metadata,
            run_metadata=run_metadata,
        )
    )
    for label, metadata in (("gate", gate_metadata), ("run", run_metadata)):
        if _non_empty_str(metadata.get("capability_id")) != capability_id:
            blockers.append(f"{label}_metadata_capability_mismatch")
        blockers.extend(_binding_blockers(binding_values, metadata, label=label))

    acceptance = _acceptance_payload(run_metadata)
    if not acceptance:
        blockers.append("missing_latest_run_feature_acceptance_metadata")
    else:
        if _non_empty_str(acceptance.get("capability_id")) != capability_id:
            blockers.append("acceptance_capability_mismatch")
        blockers.extend(
            _coverage_blockers(
                feature=feature,
                declared_interfaces=declared_interfaces,
                acceptance=acceptance,
                artifact_root=artifact_root_path,
                binding=binding_values,
                capability_id=capability_id,
            )
        )

    if blockers:
        return _pending(blockers)
    evidence = {
        "gate_id": _non_empty_str(gate.get("gate_id")),
        "latest_run_id": latest_run_id,
        "required_for": sorted(required_for),
        "capability_id": capability_id,
        "binding": binding_values,
        "interfaces": declared_interfaces,
    }
    return FeatureAcceptanceResult(
        validation_state="accepted",
        accepted=True,
        blockers=(),
        evidence=evidence,
    )


async def load_feature_acceptance_payload(
    connection: Any,
    *,
    tenant_id: str,
    capability_id: str,
) -> dict[str, Any] | None:
    """Load the latest persisted eval gate payload for one tenant/capability."""

    transaction_factory = getattr(connection, "transaction", None)
    if not callable(transaction_factory):
        return None
    async with transaction_factory():
        await connection.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
        row = await connection.fetchrow(
            """
            SELECT
              g.gate_id, g.name, g.status, g.required_for, g.latest_run_id,
              g.metrics, g.metadata, g.updated_at,
              r.run_id, r.suite_name AS suite, r.status AS run_status,
              r.metrics AS run_metrics, r.metadata AS run_metadata,
              r.created_at AS started_at, r.created_at AS completed_at,
              r.evidence_path AS evidence_path
            FROM rag_eval_gates g
            LEFT JOIN rag_eval_runs r ON r.run_id = g.latest_run_id AND r.tenant_id = g.tenant_id
            WHERE g.tenant_id = $1 AND $2 = ANY(g.required_for)
            ORDER BY g.updated_at DESC, g.gate_id
            LIMIT 1
            """,
            tenant_id,
            capability_id,
        )
    if row is None:
        return None
    return _row_payload(row)


def _pending(blockers: Sequence[str]) -> FeatureAcceptanceResult:
    return FeatureAcceptanceResult(
        validation_state="pending",
        accepted=False,
        blockers=tuple(dict.fromkeys(blockers)),
    )


def _binding_dict(binding: EvalGateBinding | Mapping[str, Any]) -> tuple[dict[str, str], list[str]]:
    values = binding.to_dict() if isinstance(binding, EvalGateBinding) else dict(binding)
    blockers: list[str] = []
    if set(values) != set(_BINDING_FIELDS):
        blockers.append("invalid_eval_gate_binding_fields")
    normalized: dict[str, str] = {}
    for field_name in _BINDING_FIELDS:
        value, value_blockers = _validated_binding_value(values.get(field_name), field_name)
        blockers.extend(value_blockers)
        normalized[field_name] = value
    return normalized, blockers


def _binding_blockers(
    binding: Mapping[str, str], metadata: Mapping[str, Any], *, label: str
) -> list[str]:
    blockers: list[str] = []
    metadata_binding = _mapping_value(metadata.get("eval_gate_binding") or metadata.get("binding"))
    if set(metadata_binding) != set(_BINDING_FIELDS):
        blockers.append(f"{label}_binding_fields_mismatch")
    for key, expected in binding.items():
        actual, actual_blockers = _validated_binding_value(
            metadata_binding.get(key, metadata.get(key)), key
        )
        if actual_blockers or actual != expected:
            blockers.append(f"{label}_binding_mismatch:{key}")
    return blockers


def _coverage_blockers(
    *,
    feature: Mapping[str, Any],
    declared_interfaces: Sequence[str],
    acceptance: Mapping[str, Any],
    artifact_root: Path,
    binding: Mapping[str, str],
    capability_id: str,
) -> list[str]:
    blockers: list[str] = []
    coverage = _mapping_value(acceptance.get("coverage") or acceptance.get("interface_coverage"))
    required_cases = set(_required_cases(feature))
    for interface in declared_interfaces:
        checks = _case_mappings(coverage.get(interface))
        cases_by_name = {_case_name(check): check for check in checks if _case_name(check)}
        missing = sorted(required_cases - set(cases_by_name))
        for case_name in missing:
            blockers.append(f"missing_case:{interface}:{case_name}")
        for case_name in sorted(required_cases & set(cases_by_name)):
            blockers.extend(
                _artifact_check_blockers(
                    interface=interface,
                    case_name=case_name,
                    check=cases_by_name[case_name],
                    artifact_root=artifact_root,
                    binding=binding,
                    capability_id=capability_id,
                )
            )
    return blockers


def _artifact_check_blockers(
    *,
    interface: str,
    case_name: str,
    check: Mapping[str, Any],
    artifact_root: Path,
    binding: Mapping[str, str],
    capability_id: str,
) -> list[str]:
    prefix = f"{interface}:{case_name}"
    blockers: list[str] = []
    command = _non_empty_str(check.get("command"))
    if not command:
        blockers.append(f"missing_command:{prefix}")
    elif _is_non_verifying_command(command):
        blockers.append(f"non_verifying_command:{prefix}")
    if _normalized_status(check.get("result")) not in {"pass", "passed", "passing"}:
        blockers.append(f"case_not_passing:{prefix}")
    artifact_path = _non_empty_str(check.get("artifact_path") or check.get("artifact"))
    expected_hash = _non_empty_str(check.get("artifact_sha256") or check.get("sha256"))
    expected_testcase = _non_empty_str(check.get("testcase") or check.get("nodeid"))
    if _non_empty_str(check.get("capability_id")) != capability_id:
        blockers.append(f"case_capability_mismatch:{prefix}")
    blockers.extend(_case_binding_blockers(binding, check, prefix=prefix))
    if not expected_testcase:
        blockers.append(f"missing_testcase:{prefix}")
    if not artifact_path:
        blockers.append(f"missing_artifact:{prefix}")
        return blockers
    if not expected_hash:
        blockers.append(f"missing_artifact_hash:{prefix}")
        return blockers
    try:
        resolved = _resolve_artifact(artifact_root, artifact_path)
        artifact_size = resolved.stat().st_size
        if artifact_size <= 0:
            blockers.append(f"artifact_empty:{prefix}")
            return blockers
        if artifact_size > _MAX_ARTIFACT_BYTES:
            blockers.append(f"artifact_too_large:{prefix}")
            return blockers
        artifact_bytes = resolved.read_bytes()
    except ValueError:
        blockers.append(f"artifact_outside_allowlist:{prefix}")
        return blockers
    except OSError:
        blockers.append(f"artifact_unreadable:{prefix}")
        return blockers
    actual_hash = hashlib.sha256(artifact_bytes).hexdigest()
    if actual_hash != expected_hash:
        blockers.append(f"artifact_hash_mismatch:{prefix}")
        return blockers
    if expected_testcase:
        blockers.extend(
            _artifact_content_blockers(
                prefix=prefix,
                artifact_path=resolved,
                artifact_bytes=artifact_bytes,
                expected_testcase=expected_testcase,
                command=command,
                binding=binding,
                capability_id=capability_id,
            )
        )
    return blockers


def _case_binding_blockers(
    binding: Mapping[str, str], check: Mapping[str, Any], *, prefix: str
) -> list[str]:
    check_binding = _mapping_value(check.get("eval_gate_binding") or check.get("binding"))
    if set(check_binding) != set(_BINDING_FIELDS):
        return [f"case_binding_missing:{prefix}"]
    blockers: list[str] = []
    for key, expected in binding.items():
        actual, actual_blockers = _validated_binding_value(check_binding.get(key), key)
        if actual_blockers or actual != expected:
            blockers.append(f"case_binding_mismatch:{key}:{prefix}")
    return blockers


def _artifact_content_blockers(
    *,
    prefix: str,
    artifact_path: Path,
    artifact_bytes: bytes,
    expected_testcase: str,
    command: str,
    binding: Mapping[str, Any],
    capability_id: str,
) -> list[str]:
    if artifact_path.suffix.lower() == ".xml":
        return _junit_artifact_blockers(
            prefix,
            artifact_bytes,
            expected_testcase,
            command=command,
            binding=binding,
            capability_id=capability_id,
        )
    return _runner_json_artifact_blockers(
        prefix,
        artifact_bytes,
        expected_testcase,
        command,
        binding=binding,
        capability_id=capability_id,
    )


def _runner_json_artifact_blockers(
    prefix: str,
    artifact_bytes: bytes,
    expected_testcase: str,
    command: str,
    *,
    binding: Mapping[str, Any],
    capability_id: str,
) -> list[str]:
    try:
        payload = json.loads(artifact_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return [f"unsupported_artifact_format:{prefix}"]
    if not isinstance(payload, Mapping):
        return [f"unsupported_artifact_format:{prefix}"]
    blockers: list[str] = []
    if payload.get("version") != _RUNNER_JSON_VERSION:
        blockers.append(f"runner_artifact_version_mismatch:{prefix}")
    if _non_empty_str(payload.get("testcase") or payload.get("nodeid")) != expected_testcase:
        blockers.append(f"runner_artifact_testcase_mismatch:{prefix}")
    if _non_empty_str(payload.get("command")) != command:
        blockers.append(f"runner_artifact_command_mismatch:{prefix}")
    if _normalized_status(payload.get("result")) not in {"pass", "passed", "passing"}:
        blockers.append(f"runner_artifact_not_passing:{prefix}")
    if ("executes_tests" in payload and payload["executes_tests"] is not True) or (
        "execution_state" in payload
        and _normalized_status(payload["execution_state"]) != "completed"
    ):
        blockers.append(f"runner_artifact_not_executed:{prefix}")
    returncode = payload.get("execution_returncode")
    if type(returncode) is not int or returncode != 0:
        blockers.append(f"runner_artifact_returncode_nonzero:{prefix}")
    if payload.get("skipped") is True or _non_empty_str(payload.get("skip_reason")):
        blockers.append(f"runner_artifact_skipped:{prefix}")
    if not _positive_check_count(payload.get("checks")):
        blockers.append(f"runner_artifact_missing_checks:{prefix}")
    blockers.extend(_check_details_blockers(payload.get("check_details"), prefix=prefix))
    context = _mapping_value(payload.get("context"))
    blockers.extend(
        _artifact_binding_blockers(
            prefix,
            context,
            binding=binding,
            capability_id=capability_id,
            command=command,
            missing_prefix="runner_artifact_missing_context",
            mismatch_prefix="runner_artifact_context_mismatch",
        )
    )
    return blockers


def _junit_artifact_blockers(
    prefix: str,
    artifact_bytes: bytes,
    expected_testcase: str,
    *,
    command: str,
    binding: Mapping[str, Any],
    capability_id: str,
) -> list[str]:
    try:
        root = ET.fromstring(artifact_bytes)
    except ET.ParseError:
        return [f"junit_artifact_parse_error:{prefix}"]
    matches = [
        testcase
        for testcase in root.iter("testcase")
        if _junit_testcase_id(testcase) == expected_testcase
    ]
    if not matches:
        return [f"junit_artifact_missing_testcase:{prefix}"]
    blockers: list[str] = []
    for testcase in matches:
        if testcase.find("failure") is not None or testcase.find("error") is not None:
            blockers.append(f"junit_artifact_failed:{prefix}")
        if testcase.find("skipped") is not None:
            blockers.append(f"junit_artifact_skipped:{prefix}")
        blockers.extend(
            _artifact_binding_blockers(
                prefix,
                _junit_testcase_properties(testcase),
                binding=binding,
                capability_id=capability_id,
                command=command,
                missing_prefix="junit_artifact_missing_binding",
                mismatch_prefix="junit_artifact_binding_mismatch",
            )
        )
    return blockers


def _artifact_binding_blockers(
    prefix: str,
    context: Mapping[str, Any],
    *,
    binding: Mapping[str, Any],
    capability_id: str,
    command: str,
    missing_prefix: str,
    mismatch_prefix: str,
) -> list[str]:
    blockers: list[str] = []
    if not context:
        return [f"{missing_prefix}:{prefix}"]
    if _non_empty_str(context.get("capability_id")) != capability_id:
        blockers.append(f"{mismatch_prefix}:capability_id:{prefix}")
    if _non_empty_str(context.get("command")) != command:
        blockers.append(f"{mismatch_prefix}:command:{prefix}")
    context_binding = _mapping_value(context.get("eval_gate_binding") or context.get("binding"))
    if not context_binding:
        context_binding = {key: context.get(key) for key in _BINDING_FIELDS if key in context}
    if set(context_binding) != set(_BINDING_FIELDS):
        blockers.append(f"{missing_prefix}:{prefix}")
        return blockers
    for key in _BINDING_FIELDS:
        expected, expected_blockers = _validated_binding_value(binding.get(key), key)
        actual, actual_blockers = _validated_binding_value(context_binding.get(key), key)
        if expected_blockers or actual_blockers or actual != expected:
            blockers.append(f"{mismatch_prefix}:{key}:{prefix}")
    return blockers


def _junit_testcase_properties(testcase: ET.Element) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    properties_node = testcase.find("properties")
    if properties_node is None:
        return properties
    for item in properties_node.findall("property"):
        name = item.attrib.get("name")
        if not name:
            continue
        properties[name] = item.attrib.get("value", "")
    raw_binding = properties.get("eval_gate_binding") or properties.get("binding")
    if isinstance(raw_binding, str):
        parsed_binding = _mapping_value(raw_binding)
        if parsed_binding:
            properties["eval_gate_binding"] = parsed_binding
    return properties


def _junit_testcase_id(testcase: ET.Element) -> str:
    classname = testcase.attrib.get("classname", "")
    name = testcase.attrib.get("name", "")
    if classname and name:
        return f"{classname}::{name}"
    return name


def _positive_check_count(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_non_empty_str(item) for item in value)
    return False


def _check_details_blockers(value: Any, *, prefix: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, Mapping):
        return [f"runner_artifact_check_details_malformed:{prefix}"]
    if not value:
        return [f"runner_artifact_missing_checks:{prefix}"]
    blockers: list[str] = []
    malformed = False
    for name, passed in value.items():
        check_name = _non_empty_str(name)
        if not check_name:
            malformed = True
            continue
        if passed is not True:
            blockers.append(f"runner_artifact_check_failed:{prefix}:{check_name}")
    if malformed:
        blockers.append(f"runner_artifact_check_details_malformed:{prefix}")
    return blockers


def _is_non_verifying_command(command: str) -> bool:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return True
    executable = _effective_command_token(tokens)
    if not executable:
        return True
    if executable in _NON_VERIFYING_COMMANDS:
        return True
    return _uses_ambiguous_inline_shell(tokens)


def _effective_command_token(tokens: Sequence[str]) -> str:
    if not tokens:
        return ""
    command = _command_basename(tokens[0])
    if command != "uv":
        return command
    try:
        run_index = tokens.index("run", 1)
    except ValueError:
        return command
    index = run_index + 1
    options_with_values = {
        "--allow-insecure-host",
        "--cache-dir",
        "--color",
        "--config-file",
        "--config-setting",
        "--config-settings-package",
        "--default-index",
        "--directory",
        "--env-file",
        "--exclude-newer",
        "--extra",
        "--extra-index-url",
        "--find-links",
        "--fork-strategy",
        "--group",
        "--index",
        "--index-strategy",
        "--index-url",
        "--keyring-provider",
        "--link-mode",
        "--no-binary-package",
        "--no-build-isolation-package",
        "--no-build-package",
        "--no-extra",
        "--no-group",
        "--only-group",
        "--package",
        "--prerelease",
        "--project",
        "--python",
        "--python-platform",
        "--refresh-package",
        "--reinstall-package",
        "--resolution",
        "--upgrade-package",
        "--with",
        "--with-editable",
        "--with-requirements",
        "--without",
    }
    short_options_with_values = {"-C", "-f", "-i", "-p", "-P", "-w"}
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            index += 1
            break
        if not token.startswith("-"):
            break
        option = token.split("=", 1)[0]
        index += 1
        if "=" not in token and (
            option in options_with_values or option in short_options_with_values
        ):
            index += 1
    return _command_basename(tokens[index]) if index < len(tokens) else ""


def _uses_ambiguous_inline_shell(tokens: Sequence[str]) -> bool:
    executable = _effective_command_token(tokens)
    shell_commands = {"bash", "dash", "fish", "pwsh", "powershell", "sh", "zsh"}
    if executable in shell_commands:
        return any(token in {"-c", "/c"} for token in tokens)
    if executable.startswith("python"):
        return "-c" in tokens
    return False


def _command_basename(token: str) -> str:
    return Path(token).name


def _resolve_artifact(artifact_root: Path, artifact_path: str) -> Path:
    candidate = Path(artifact_path)
    if candidate.is_absolute():
        raise ValueError("absolute artifact paths are not allowed")
    resolved = (artifact_root / candidate).resolve()
    if resolved != artifact_root and not resolved.is_relative_to(artifact_root):
        raise ValueError("artifact path escapes allowlisted root")
    return resolved


def _requires_dependency_unavailable_case(feature: Mapping[str, Any]) -> bool:
    dependencies = _string_sequence(feature.get("dependencies"))
    runtime_dependencies = _string_sequence(feature.get("runtime_dependencies"))
    acceptance_requirements = _mapping_value(feature.get("acceptance_requirements"))
    acceptance_dependencies = _string_sequence(acceptance_requirements.get("dependencies"))
    has_named_or_runtime_dependency = bool(runtime_dependencies or acceptance_dependencies) or any(
        not dependency.startswith("ledger.feature.") for dependency in dependencies
    )
    if has_named_or_runtime_dependency:
        return True
    explicit_requirement = feature.get("requires_dependency_unavailable_case")
    if isinstance(explicit_requirement, bool):
        return explicit_requirement
    return bool(dependencies)


def _required_cases(feature: Mapping[str, Any]) -> tuple[str, ...]:
    cases = list(_BASE_REQUIRED_CASES)
    if _non_empty_str(feature.get("flag")) or _non_empty_str(feature.get("config_flag")):
        cases.append("flag_off")
    if _requires_dependency_unavailable_case(feature):
        cases.append("dependency_unavailable")
    if _feature_is_persistent(feature):
        cases.append("durable_restart")
    return tuple(cases)


def _feature_is_persistent(feature: Mapping[str, Any]) -> bool:
    if feature.get("persistent") is True or feature.get("requires_durable_restart") is True:
        return True
    metadata = _mapping_value(feature.get("metadata"))
    if metadata.get("persistent") is True or metadata.get("requires_durable_restart") is True:
        return True
    storage_impact = _mapping_value(feature.get("storage_impact"))
    if storage_impact.get("yes") is True or _string_sequence(storage_impact.get("tables")):
        return True
    tags = {item.lower() for item in _string_sequence(feature.get("tags"))}
    return bool(tags.intersection({"persistent", "durable", "stateful"}))


def _is_excluded(feature: Mapping[str, Any]) -> bool:
    excluded = feature.get("excluded")
    if excluded is True:
        return True
    if isinstance(excluded, Mapping):
        return excluded.get("value") is True
    return False


def _acceptance_payload(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    return _mapping_value(
        metadata.get("feature_acceptance")
        or metadata.get("acceptance")
        or metadata.get("acceptance_evidence")
    )


def _metrics_blockers(
    *,
    feature: Mapping[str, Any],
    gate_metrics: Mapping[str, Any],
    run_metrics: Mapping[str, Any],
    gate_metadata: Mapping[str, Any],
    run_metadata: Mapping[str, Any],
) -> list[str]:
    blockers: list[str] = []
    if gate_metrics.get("pass") is not True or run_metrics.get("pass") is not True:
        blockers.append("gate_metrics_not_passing")

    if _allows_contract_only_acceptance(feature):
        for label, metadata in (("gate", gate_metadata), ("run", run_metadata)):
            if _declares_metric_contract(metadata):
                blockers.append(f"{label}_unexpected_metric_contract")
        return blockers

    required_metrics = _required_metric_names(feature.get("required_metrics"))
    if not required_metrics:
        blockers.append("missing_required_metrics")
    threshold_version = _non_empty_str(feature.get("threshold_version"))
    if not threshold_version:
        blockers.append("missing_metric_threshold_version")
    thresholds = _metric_thresholds(feature.get("metric_thresholds"))
    if not thresholds:
        blockers.append("missing_metric_thresholds")

    for label, metadata in (("gate", gate_metadata), ("run", run_metadata)):
        if _required_metric_names(metadata.get("required_metrics")) != required_metrics:
            blockers.append(f"{label}_required_metrics_mismatch")
        if _non_empty_str(metadata.get("threshold_version")) != threshold_version:
            blockers.append(f"{label}_threshold_version_mismatch")
        if _metric_thresholds(metadata.get("metric_thresholds")) != thresholds:
            blockers.append(f"{label}_metric_thresholds_mismatch")

    if not required_metrics or not threshold_version or not thresholds:
        return blockers
    if set(thresholds) != set(required_metrics):
        blockers.append("metric_threshold_names_mismatch")

    for metric_name in required_metrics:
        threshold = thresholds.get(metric_name)
        if threshold is None:
            blockers.append(f"missing_metric_threshold:{metric_name}")
            continue
        gate_value = _metric_number(gate_metrics.get(metric_name))
        run_value = _metric_number(run_metrics.get(metric_name))
        if gate_value is None:
            blockers.append(f"gate_required_metric_invalid:{metric_name}")
            continue
        if run_value is None:
            blockers.append(f"run_required_metric_invalid:{metric_name}")
            continue
        if gate_value != run_value:
            blockers.append(f"gate_run_metric_mismatch:{metric_name}")
        minimum = threshold.get("min")
        maximum = threshold.get("max")
        if minimum is not None and gate_value < minimum:
            blockers.append(f"required_metric_below_min:{metric_name}")
        if maximum is not None and gate_value > maximum:
            blockers.append(f"required_metric_above_max:{metric_name}")
    return blockers


def _allows_contract_only_acceptance(feature: Mapping[str, Any]) -> bool:
    if "evaluation_gate" in feature and feature.get("evaluation_gate") is not None:
        return False
    return all(
        _metric_contract_field_is_empty(feature.get(field_name))
        for field_name in ("required_metrics", "threshold_version", "metric_thresholds")
    )


def _declares_metric_contract(metadata: Mapping[str, Any]) -> bool:
    return any(
        not _metric_contract_field_is_empty(metadata.get(field_name))
        for field_name in ("required_metrics", "threshold_version", "metric_thresholds")
    )


def _metric_contract_field_is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, Mapping):
        return len(value) == 0
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return len(value) == 0
    return False


def _required_metric_names(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return ()
    names: list[str] = []
    for item in value:
        if not isinstance(item, str):
            return ()
        name = item.strip()
        if not name or name.lower() in {"none", "null", "undefined"} or name in names:
            return ()
        names.append(name)
    return tuple(names)


def _metric_thresholds(value: Any) -> dict[str, dict[str, float]]:
    raw = _mapping_value(value)
    # Existing evaluator records expose min_ndcg/min_mrr/min_recall. Normalize
    # that public contract before comparing it with capability requirements;
    # mixed or unknown shapes still fail closed below.
    if raw and all(isinstance(key, str) and key.startswith(("min_", "max_")) for key in raw):
        legacy: dict[str, dict[str, Any]] = {}
        for key, threshold_value in raw.items():
            bound, metric = key.split("_", 1)
            if not metric or metric != metric.strip():
                return {}
            legacy.setdefault(metric, {})[bound] = threshold_value
        raw = legacy
    thresholds: dict[str, dict[str, float]] = {}
    for metric_name, threshold_value in raw.items():
        metric = _non_empty_str(metric_name)
        if not metric:
            return {}
        threshold_map = _mapping_value(threshold_value)
        if set(threshold_map) - {"min", "max"} or metric in thresholds:
            return {}
        normalized: dict[str, float] = {}
        for bound in ("min", "max"):
            if bound not in threshold_map:
                continue
            number = _metric_number(threshold_map[bound])
            if number is None:
                return {}
            normalized[bound] = number
        if not normalized:
            return {}
        if "min" in normalized and "max" in normalized and normalized["min"] > normalized["max"]:
            return {}
        thresholds[metric] = normalized
    return thresholds


def _metric_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _case_mappings(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return [_mapping_value(item) for item in value.values()]
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_mapping_value(item) for item in value]
    return []


def _case_name(check: Mapping[str, Any]) -> str:
    return _non_empty_str(check.get("case") or check.get("case_name") or check.get("name"))


def _mapping_value(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return {}


def _string_sequence(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return ()
    return tuple(str(item) for item in value if str(item))


def _non_empty_str(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _validated_binding_value(value: Any, field_name: str) -> tuple[str, list[str]]:
    if value is None:
        return "", [f"missing_eval_gate_binding:{field_name}"]
    if not isinstance(value, str):
        return "", [f"invalid_eval_gate_binding:{field_name}"]
    text = value.strip()
    if text.lower() in {"", "none", "null", "undefined"}:
        return "", [f"missing_eval_gate_binding:{field_name}"]
    return text, []


def _normalized_status(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _row_payload(row: Any) -> dict[str, Any]:
    latest_run_id = _row_value(row, "latest_run_id")
    run_id = _row_value(row, "run_id")
    return {
        "gate_id": str(_row_value(row, "gate_id", "")),
        "name": str(_row_value(row, "name", "")),
        "status": str(_row_value(row, "status", "")),
        "required_for": list(_row_value(row, "required_for", []) or []),
        "latest_run_id": str(latest_run_id) if latest_run_id is not None else None,
        "metrics": _mapping_value(_row_value(row, "metrics", {})),
        "metadata": _mapping_value(_row_value(row, "metadata", {})),
        "last_run": {
            "run_id": str(run_id) if run_id is not None else None,
            "suite": str(_row_value(row, "suite", "")),
            "status": str(_row_value(row, "run_status", "")),
            "metrics": _mapping_value(_row_value(row, "run_metrics", {})),
            "metadata": _mapping_value(_row_value(row, "run_metadata", {})),
            "evidence_path": _row_value(row, "evidence_path"),
        }
        if run_id is not None
        else None,
    }


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


__all__ = [
    "FeatureAcceptanceResult",
    "load_feature_acceptance_payload",
    "validate_feature_acceptance",
]
