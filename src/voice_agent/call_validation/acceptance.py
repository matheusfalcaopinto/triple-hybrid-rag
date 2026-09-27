"""Acceptance assessment for suite-v4 autonomous rehearsal evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from xml.etree import ElementTree

GATE_IDS = tuple(f"A4.{index}" for index in range(1, 8))

PROVIDER_BASELINE_CASES = frozenset(
    {
        "providers_baseline",
        "injected_stt_failure",
        "next_turn_after_stt_failure",
        "injected_llm_failure",
        "next_turn_after_llm_failure",
        "injected_tts_failure",
        "next_turn_after_tts_failure",
    }
)

GATE_PROVIDER_CASES: dict[str, frozenset[str]] = {
    "A4.1": frozenset({"provider_read", "provider_normal_write", "provider_new_session_readback"}),
    "A4.2": frozenset(
        {
            "provider_normal_write",
            "provider_silent_write",
            "provider_silent_readback",
            "provider_uncertain_commit",
            "provider_uncertain_reconciliation",
        }
    ),
    "A4.3": frozenset({"provider_wait_resume"}),
    "A4.4": frozenset({"provider_dtmf"}),
    "A4.5": frozenset(
        {
            "provider_pending_read_correction",
            "provider_uncertain_commit",
            "provider_uncertain_reconciliation",
            "provider_new_session_readback",
        }
    ),
    "A4.6": PROVIDER_BASELINE_CASES,
    "A4.7": frozenset({"providers_baseline", "provider_new_session_readback"}),
}

GATE_JUNIT_PATTERNS: dict[str, dict[str, tuple[str, ...]]] = {
    "A4.1": {
        "deterministic": (
            "test_execute_fixture_persists_duplicate_facts",
            "test_dispatcher_uses_real_suite_store",
        ),
        "composed_contracts": ("test_composed_read_pending",),
    },
    "A4.2": {
        "deterministic": (
            "test_call_test_async_dispatch_uses_fixture",
            "test_mixed_batch_continues_once",
        ),
        "composed_contracts": (
            "test_real_assistant_aggregator_mixed_silent_batch",
            "test_real_assistant_aggregator_all_silent",
        ),
    },
    "A4.3": {
        "deterministic": (
            "test_delay_barrier_can_be_released",
            "test_no_audio_guard_pauses_during_explicit_wait_deadline",
        ),
        "composed_contracts": ("test_wait_tool_schema",),
    },
    "A4.4": {
        "deterministic": ("test_dtmf_collects_raw_zero_prefixed_code",),
        "composed_contracts": ("test_composed_dtmf_resumes_wait",),
    },
    "A4.5": {
        "deterministic": (
            "test_commit_then_exception_persists_once",
            "test_fresh_session_does_not_deduplicate_prior_mutation_success",
        ),
        "composed_contracts": ("test_composed_read_pending",),
    },
    "A4.6": {
        "deterministic": (
            "test_transient_connection_retries_are_bounded",
            "test_empty_completion_requests_one_notice",
        ),
        "composed_contracts": ("test_created_pipeline_uses_call_aware_llm",),
    },
    "A4.7": {
        "deterministic": (
            "test_outbound_twilio_direction_binds_to_outbound_reservation",
            "test_terminal_status_callback_persists_after_app_state_removal",
        ),
        "composed_contracts": ("test_suite_watchdog_attaches_for_v1",),
    },
}

GATE_ARTIFACT_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "A4.1": (
        "rehearsal/result.json",
        "rehearsal/deterministic.xml",
        "rehearsal/composed-contracts.xml",
    ),
    "A4.2": ("rehearsal/result.json", "rehearsal/composed-contracts.xml"),
    "A4.3": ("rehearsal/result.json", "rehearsal/composed-contracts.xml"),
    "A4.4": ("rehearsal/result.json", "rehearsal/composed-contracts.xml"),
    "A4.5": ("rehearsal/result.json", "rehearsal/composed-contracts.xml"),
    "A4.6": (
        "rehearsal/result.json",
        "rehearsal/providers/result.json",
        "rehearsal/providers/events.jsonl",
        "rehearsal/providers/final-context.json",
        "rehearsal/providers/tool-receipts.json",
        "rehearsal/providers/output.wav",
        "rehearsal/providers/tts-text.json",
        "rehearsal/providers/profile.json",
        "rehearsal/providers/serialized-audio.json",
    ),
    "A4.7": (
        "rehearsal/result.json",
        "rehearsal/plan.json",
        "rehearsal/composed-contracts.xml",
        "rehearsal/providers/result.json",
        "rehearsal/providers/events.jsonl",
        "rehearsal/providers/final-context.json",
        "rehearsal/providers/tool-receipts.json",
        "rehearsal/providers/profile.json",
    ),
}

REQUIRED_OBSERVATIONS: dict[str, Mapping[str, Any]] = {
    "provider_silent_write": {"no_continuation": True, "no_tts": True},
    "provider_uncertain_reconciliation": {
        "selected_read_tool": "get_pending_tasks",
        "selection_saw_uncertainty": True,
        "actual_context_readback": True,
        "one_effect": True,
        "no_repeat_write": True,
    },
}


@dataclass(frozen=True, slots=True)
class GateAssessment:
    gate_id: str
    status: str
    evidence: dict[str, Any]


def assess_rehearsal_gates(suite: Any, result: Mapping[str, Any]) -> list[GateAssessment]:
    """Assess gates A4.1-A4.7 from concrete rehearsal artifacts and cases."""

    run_dir = Path(suite.run_dir)
    cases = _provider_cases(run_dir, result)
    provider_real = _providers_are_real(run_dir, result)
    runtime_ready_blockers = _runtime_ready_blockers(suite)
    assessments: list[GateAssessment] = []
    for gate_id in GATE_IDS:
        status = "PASS"
        reasons: list[str] = []
        artifacts = _artifact_records(run_dir, GATE_ARTIFACT_REQUIREMENTS[gate_id])
        missing_artifacts = [item["artifact_path"] for item in artifacts if not item["exists"]]
        empty_artifacts = [
            item["artifact_path"]
            for item in artifacts
            if item["exists"] and item.get("bytes", 0) <= 0
        ]
        if missing_artifacts:
            status = "INCONCLUSIVE"
            reasons.append("required_artifacts_missing")
        if empty_artifacts:
            status = "INCONCLUSIVE"
            reasons.append("required_artifacts_empty")

        junit_status = _junit_statuses(run_dir, result, gate_id)
        for name in ("deterministic", "composed_contracts"):
            observed = junit_status.get(name, {})
            observed_status = observed.get("status") if isinstance(observed, Mapping) else None
            if observed_status == "FAIL":
                status = "FAIL"
                reasons.append(f"{name}_failed")
            elif observed_status != "PASS" and status != "FAIL":
                status = "INCONCLUSIVE"
                reasons.append(f"{name}_not_passed")

        required_cases = GATE_PROVIDER_CASES[gate_id]
        case_status = {case_id: cases.get(case_id, {}).get("status") for case_id in required_cases}
        missing_cases = sorted(case_id for case_id, value in case_status.items() if value is None)
        not_passed_cases = sorted(
            case_id
            for case_id, value in case_status.items()
            if value is not None and value != "PASS"
        )
        assertion_missing = sorted(
            case_id
            for case_id in required_cases
            if not _case_assertions_satisfied(cases.get(case_id))
        )
        if gate_id == "A4.7" and runtime_ready_blockers:
            status = "INCONCLUSIVE" if status != "FAIL" else status
            reasons.append("runtime_contract_not_ready")
        if required_cases and not provider_real:
            status = "INCONCLUSIVE" if status != "FAIL" else status
            reasons.append("real_provider_inference_missing")
        if missing_cases and status != "FAIL":
            status = "INCONCLUSIVE"
            reasons.append("provider_cases_missing")
        if assertion_missing and status != "FAIL":
            status = "INCONCLUSIVE"
            reasons.append("provider_case_assertions_missing")
        if not_passed_cases:
            if any(case_status[case_id] == "FAIL" for case_id in not_passed_cases):
                status = "FAIL"
            elif status != "FAIL":
                status = "INCONCLUSIVE"
            reasons.append("provider_cases_not_passed")

        provider_layer = _layer(result, "providers")
        if (
            provider_layer.get("status") in {"NOT_RUN", "BLOCKED"}
            and required_cases
            and status == "PASS"
        ):
            status = "INCONCLUSIVE"
            reasons.append("providers_layer_not_run")
        elif provider_layer.get("status") == "FAIL" and gate_id == "A4.6":
            status = "FAIL"
            reasons.append("providers_recovery_layer_failed")

        assessments.append(
            GateAssessment(
                gate_id=gate_id,
                status=status,
                evidence={
                    "source": "autonomous_rehearsal_assessment",
                    "rehearsal_result": "rehearsal/result.json",
                    "required_artifacts": artifacts,
                    "junit_status": junit_status,
                    "provider_real": provider_real,
                    "runtime_ready_blockers": runtime_ready_blockers if gate_id == "A4.7" else [],
                    "required_provider_cases": sorted(required_cases),
                    "provider_case_status": case_status,
                    "missing_provider_cases": missing_cases,
                    "not_passed_provider_cases": not_passed_cases,
                    "assertion_missing_provider_cases": assertion_missing,
                    "missing_artifacts": missing_artifacts,
                    "empty_artifacts": empty_artifacts,
                    "reasons": sorted(set(reasons)),
                    "manual_phone_cases_affected": False,
                },
            )
        )
    return assessments


def _provider_cases(run_dir: Path, result: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if not _providers_are_real(run_dir, result):
        return {}
    layer = _layer(result, "providers")
    cases: dict[str, Mapping[str, Any]] = {}
    for item in layer.get("cases", []) or []:
        if isinstance(item, Mapping) and item.get("id"):
            cases[str(item["id"])] = item
    new_session = layer.get("new_session")
    if isinstance(new_session, Mapping):
        for item in new_session.get("cases", []) or []:
            if isinstance(item, Mapping) and item.get("id"):
                cases[str(item["id"])] = item
    return cases


def _providers_are_real(run_dir: Path, result: Mapping[str, Any]) -> bool:
    layer = _layer(result, "providers")
    try:
        requests = int(layer.get("actual_llm_requests") or 0)
    except (TypeError, ValueError):
        requests = 0
    profile = _json_file(run_dir / "rehearsal/providers/profile.json")
    return requests > 0 and profile.get("real_provider_inference") is True


def _case_assertions_satisfied(case: Mapping[str, Any] | None) -> bool:
    if not case or case.get("status") != "PASS":
        return False
    observations = case.get("observations")
    observations = observations if isinstance(observations, Mapping) else {}
    case_id = str(case.get("id") or "")
    if case_id == "provider_uncertain_commit":
        return (
            observations.get("spoken_uncertainty") is True
            or observations.get("evidence_based_confirmation") is True
        )
    for key, expected in REQUIRED_OBSERVATIONS.get(case_id, {}).items():
        if observations.get(key) != expected:
            return False
    return True


def _junit_statuses(
    run_dir: Path, result: Mapping[str, Any], gate_id: str
) -> dict[str, dict[str, Any]]:
    patterns = GATE_JUNIT_PATTERNS[gate_id]
    return {
        "deterministic": _junit_proof(
            run_dir / "rehearsal/deterministic.xml",
            _layer_status(result, "deterministic"),
            patterns["deterministic"],
        ),
        "composed_flow": {"status": _layer_status(result, "composed")},
        "composed_contracts": _junit_proof(
            run_dir / "rehearsal/composed-contracts.xml",
            _composed_proof_status(result),
            patterns["composed_contracts"],
        ),
    }


def _junit_proof(path: Path, layer_status: str, patterns: tuple[str, ...]) -> dict[str, Any]:
    if layer_status == "FAIL":
        return {"status": "FAIL", "reason": "layer_failed", "path": str(path)}
    if layer_status != "PASS":
        return {"status": "INCONCLUSIVE", "reason": "layer_not_passed", "path": str(path)}
    if not path.is_file():
        return {"status": "INCONCLUSIVE", "reason": "junit_missing", "path": str(path)}
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError:
        return {"status": "FAIL", "reason": "junit_parse_error", "path": str(path)}
    testcases = root.findall(".//testcase")
    names = [str(item.get("name") or "") for item in testcases]
    failed = [
        name
        for name, item in zip(names, testcases, strict=True)
        if item.find("failure") is not None
    ]
    errored = [
        name
        for name, item in zip(names, testcases, strict=True)
        if item.find("error") is not None
    ]
    skipped = [
        name
        for name, item in zip(names, testcases, strict=True)
        if item.find("skipped") is not None
    ]
    if failed or errored:
        return {
            "status": "FAIL",
            "reason": "junit_failures",
            "path": str(path),
            "failed": failed,
            "errors": errored,
        }
    matched = {pattern: any(pattern in name for name in names) for pattern in patterns}
    missing = sorted(pattern for pattern, present in matched.items() if not present)
    if skipped or missing:
        return {
            "status": "INCONCLUSIVE",
            "reason": "junit_required_testcases_missing_or_skipped",
            "path": str(path),
            "missing_patterns": missing,
            "skipped": skipped,
            "testcase_count": len(names),
        }
    return {
        "status": "PASS",
        "path": str(path),
        "matched_patterns": sorted(matched),
        "testcase_count": len(names),
    }


def _layer_status(result: Mapping[str, Any], layer_name: str) -> str:
    layer = _layer(result, layer_name)
    return str(layer.get("status") or "NOT_RUN")


def _contracts_status(result: Mapping[str, Any]) -> str:
    composed = _layer(result, "composed")
    raw_contracts = composed.get("contracts")
    contracts: Mapping[str, Any] = raw_contracts if isinstance(raw_contracts, Mapping) else {}
    return str(contracts.get("status") or "NOT_RUN")


def _composed_proof_status(result: Mapping[str, Any]) -> str:
    flow_status = _layer_status(result, "composed")
    contracts_status = _contracts_status(result)
    if flow_status == "FAIL" or contracts_status == "FAIL":
        return "FAIL"
    if flow_status != "PASS" or contracts_status != "PASS":
        return "INCONCLUSIVE"
    return "PASS"


def _runtime_ready_blockers(suite: Any) -> list[str]:
    from .runner import _metadata_json, _ready_for_calls_contract_blockers

    profile = _metadata_json(suite, "profile_json")
    return _ready_for_calls_contract_blockers(profile) if profile else ["prepared_profile_missing"]


def _layer(result: Mapping[str, Any], layer_name: str) -> Mapping[str, Any]:
    layers = result.get("layers") if isinstance(result.get("layers"), Mapping) else {}
    layer = layers.get(layer_name) if isinstance(layers, Mapping) else None
    return layer if isinstance(layer, Mapping) else {}


def _artifact_records(run_dir: Path, paths: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for rel in paths:
        path = run_dir / rel
        exists = path.is_file()
        record: dict[str, Any] = {"artifact_path": rel, "exists": exists}
        if exists:
            record["sha256"] = _sha256_file(path)
            record["bytes"] = path.stat().st_size
        records.append(record)
    return records


def _json_file(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
