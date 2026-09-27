from __future__ import annotations

from pathlib import Path
from typing import Any

import voice_agent.call_validation.acceptance as acceptance
from voice_agent.call_validation.acceptance import GATE_PROVIDER_CASES, assess_rehearsal_gates
from voice_agent.call_validation.runner import (
    build_report,
    prepare_run,
    record_receipt,
    record_rehearsal_gate_receipts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PHONE = "+551100000007"


def _write_rehearsal_files(run_dir: Path, *, include_provider_audio: bool = True) -> None:
    root = run_dir / "rehearsal"
    (root / "providers").mkdir(parents=True)
    (root / "composed").mkdir(parents=True)
    for rel in (
        "plan.json",
        "result.json",
        "providers/result.json",
        "providers/events.jsonl",
        "providers/final-context.json",
        "providers/tool-receipts.json",
        "providers/tts-text.json",
        "providers/serialized-audio.json",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"ok": true}\n', encoding="utf-8")
    (root / "providers" / "profile.json").write_text(
        '{"real_provider_inference": true}\n', encoding="utf-8"
    )
    _write_junit(
        root / "deterministic.xml",
        [
            "test_execute_fixture_persists_duplicate_facts",
            "test_dispatcher_uses_real_suite_store",
            "test_call_test_async_dispatch_uses_fixture",
            "test_mixed_batch_continues_once",
            "test_delay_barrier_can_be_released",
            "test_no_audio_guard_pauses_during_explicit_wait_deadline",
            "test_dtmf_collects_raw_zero_prefixed_code",
            "test_commit_then_exception_persists_once",
            "test_fresh_session_does_not_deduplicate_prior_mutation_success",
            "test_transient_connection_retries_are_bounded",
            "test_empty_completion_requests_one_notice",
            "test_outbound_twilio_direction_binds_to_outbound_reservation",
            "test_terminal_status_callback_persists_after_app_state_removal",
        ],
    )
    _write_junit(
        root / "composed-contracts.xml",
        [
            "test_composed_read_pending",
            "test_real_assistant_aggregator_mixed_silent_batch",
            "test_real_assistant_aggregator_all_silent",
            "test_wait_tool_schema",
            "test_composed_dtmf_resumes_wait",
            "test_created_pipeline_uses_call_aware_llm",
            "test_suite_watchdog_attaches_for_v1",
        ],
    )
    if include_provider_audio:
        (root / "providers" / "output.wav").write_bytes(b"RIFFsynthetic")


def _write_junit(path: Path, names: list[str]) -> None:
    cases = "".join(f'<testcase classname="tests" name="{name}" />' for name in names)
    path.write_text(
        f'<testsuite tests="{len(names)}" failures="0" errors="0" skipped="0">'
        f'{cases}</testsuite>\n',
        encoding="utf-8",
    )


def _rehearsal_result(
    *, providers_status: str = "PASS", failed_cases: set[str] | None = None
) -> dict[str, Any]:
    provider_cases = sorted({case for cases in GATE_PROVIDER_CASES.values() for case in cases})
    failed_cases = failed_cases or set()
    return {
        "status": "PASS" if providers_status == "PASS" else "INCONCLUSIVE",
        "executed": True,
        "layers": {
            "deterministic": {"status": "PASS", "junit": "rehearsal/deterministic.xml"},
            "composed": {
                "status": "PASS",
                "contracts": {"status": "PASS", "junit": "rehearsal/composed-contracts.xml"},
                "cases": [],
            },
            "providers": {
                "status": providers_status,
                "artifacts": "rehearsal/providers",
                "actual_llm_requests": 1,
                "cases": [
                    {
                        "id": case_id,
                        "status": "FAIL" if case_id in failed_cases else "PASS",
                        "observations": _observations_for(case_id),
                    }
                    for case_id in provider_cases
                ]
                if providers_status != "NOT_RUN"
                else [],
            },
        },
        "phone_calls": 0,
        "phone_acceptance": "NOT_RUN",
    }


def _observations_for(case_id: str) -> dict[str, Any]:
    base: dict[str, Any] = {"asserted": True}
    if case_id == "provider_silent_write":
        base.update({"no_continuation": True, "no_tts": True})
    if case_id == "provider_uncertain_commit":
        base.update({"spoken_uncertainty": True})
    if case_id == "provider_uncertain_reconciliation":
        base.update(
            {
                "selected_read_tool": "get_pending_tasks",
                "selection_saw_uncertainty": True,
                "actual_context_readback": True,
                "one_effect": True,
                "no_repeat_write": True,
            }
        )
    return base


def _record_a40_pass(suite: Any) -> None:
    record_receipt(
        suite,
        {
            "gate_id": "A4.0",
            "kind": "test_preflight_pass",
            "status": "PASS",
            "evidence": {"source": "unit-test-profile"},
        },
    )


def test_acceptance_keeps_provider_dependent_gates_inconclusive_without_providers(
    tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir)
    result = _rehearsal_result(providers_status="NOT_RUN")

    assessments = assess_rehearsal_gates(suite, result)

    assert {item.gate_id for item in assessments} == {f"A4.{idx}" for idx in range(1, 8)}
    assert {item.status for item in assessments} == {"INCONCLUSIVE"}
    assert all(item.evidence["manual_phone_cases_affected"] is False for item in assessments)


def test_rehearsal_gate_receipts_pass_ready_without_marking_manual_cases(
    monkeypatch, tmp_path: Path
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir)
    result = _rehearsal_result(providers_status="PASS")
    monkeypatch.setattr(acceptance, "_runtime_ready_blockers", lambda _suite: [])

    _record_a40_pass(suite)
    receipt_ids = record_rehearsal_gate_receipts(suite, result)
    report = build_report(suite)

    assert len(receipt_ids) == 7
    assert report["ready_for_calls"] is True
    assert report["complete"] is False
    assert {case["status"] for case in report["phone_cases"]} == {"NOT_RUN"}
    assert all(gate["status"] == "PASS" for gate in report["gates"])


def test_missing_provider_artifact_blocks_gate_pass_and_ready(monkeypatch, tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir, include_provider_audio=False)
    result = _rehearsal_result(providers_status="PASS")
    monkeypatch.setattr(acceptance, "_runtime_ready_blockers", lambda _suite: [])

    _record_a40_pass(suite)
    record_rehearsal_gate_receipts(suite, result)
    report = build_report(suite)

    a46 = next(gate for gate in report["gates"] if gate["id"] == "A4.6")
    assert a46["status"] == "INCONCLUSIVE"
    assert report["ready_for_calls"] is False


def test_missing_case_pass_artifact_blocks_complete(monkeypatch, tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir)
    monkeypatch.setattr(acceptance, "_runtime_ready_blockers", lambda _suite: [])
    _record_a40_pass(suite)
    record_rehearsal_gate_receipts(suite, _rehearsal_result(providers_status="PASS"))
    for index in range(1, 23):
        case_id = f"manual-{index}"
        if index == 1:
            case_id = "V1.1"
        elif index == 2:
            case_id = "V1.2"
        record_receipt(
            suite,
            {
                "case_id": case_id,
                "kind": "manual_case_receipt",
                "status": "PASS",
                "evidence": {"artifact_path": "missing/manual-case.json"}
                if case_id == "V1.1"
                else {"source": "unit-test"},
            },
        )

    report = build_report(suite)

    assert report["artifact_checks"]["missing_pass_artifacts"]
    assert report["ready_for_calls"] is False
    assert report["complete"] is False


def test_runtime_blocker_keeps_a47_inconclusive(monkeypatch, tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir)
    result = _rehearsal_result(providers_status="PASS")
    monkeypatch.setattr(
        acceptance,
        "_runtime_ready_blockers",
        lambda _suite: ["legacy_twilio_runtime_disabled"],
    )

    assessments = assess_rehearsal_gates(suite, result)
    a47 = next(item for item in assessments if item.gate_id == "A4.7")

    assert a47.status == "INCONCLUSIVE"
    assert "runtime_contract_not_ready" in a47.evidence["reasons"]
    assert a47.evidence["runtime_ready_blockers"]


def test_provider_layer_failure_preserves_unrelated_gate_passes(
    monkeypatch, tmp_path: Path
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir)
    monkeypatch.setattr(acceptance, "_runtime_ready_blockers", lambda _suite: [])
    result = _rehearsal_result(
        providers_status="FAIL", failed_cases={"injected_tts_failure"}
    )

    assessments = {item.gate_id: item for item in assess_rehearsal_gates(suite, result)}

    assert assessments["A4.1"].status == "PASS"
    assert assessments["A4.2"].status == "PASS"
    assert assessments["A4.6"].status == "FAIL"


def test_composed_flow_must_pass_even_when_contract_junit_passes(
    monkeypatch, tmp_path: Path
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    _write_rehearsal_files(suite.run_dir)
    monkeypatch.setattr(acceptance, "_runtime_ready_blockers", lambda _suite: [])
    result = _rehearsal_result(providers_status="PASS")
    result["layers"]["composed"]["status"] = "INCONCLUSIVE"

    assessments = assess_rehearsal_gates(suite, result)

    assert {item.status for item in assessments} == {"INCONCLUSIVE"}
    assert all("composed_contracts_not_passed" in item.evidence["reasons"] for item in assessments)
