from __future__ import annotations

import importlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

from voice_agent.call_validation.runner import build_report, prepare_run
from voice_agent.call_validation.store import SuiteStore

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

record_manual_call_case = importlib.import_module("record_manual_call_case")

PHONE = "+551100000007"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("VOICE_AGENT_SETTINGS_ENV_FILE", "__voice_agent_no_implicit_env_file__")
    monkeypatch.setenv("CUSTOM_PROMPT_FILE", "PROMPT_v4.md")
    monkeypatch.setenv("LLM_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("LEGACY_TWILIO_RUNTIME_ENABLED", "true")
    monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "true")
    monkeypatch.setenv("TWILIO_SIGNATURE_BYPASS", "false")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "calculate,get_current_time,format_date,end_call",
    )


def _suite_with_closed_call(tmp_path: Path, group: str = "V1", call_sid: str = "CA-MANUAL"):
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    store = SuiteStore(suite.run_dir)
    try:
        direction = "inbound" if group == "V3" else "outbound"
        store.reserve_call(group, direction, PHONE)
        store.bind_call(call_sid, PHONE, direction)
        store.close_call(call_sid, reason="manual_review_ready")
    finally:
        store.close()
    return suite


def _receipt_count(suite) -> int:
    with sqlite3.connect(suite.db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "case_id": "V1.1",
        "status": "PASS",
        "call_sid": "CA-MANUAL",
        "participant_observed": True,
        "operator_notes": "Reviewed call audio and transcript for this case.",
        "artifact_paths": ["reviews/V1.1.txt"],
    }
    payload.update(overrides)
    return payload


def test_record_manual_case_records_trusted_review_and_hashes_artifacts(tmp_path: Path) -> None:
    suite = _suite_with_closed_call(tmp_path)
    artifact = suite.run_dir / "reviews" / "V1.1.txt"
    artifact.parent.mkdir()
    artifact.write_text("operator reviewed transcript and audio\n", encoding="utf-8")

    result = record_manual_call_case.record_manual_case(suite, _payload())

    assert result["case"] == "V1.1"
    assert result["status"] == "PASS"
    assert result["receiptid"]
    report = build_report(suite)
    case = next(item for item in report["phone_cases"] if item["id"] == "V1.1")
    assert case["status"] == "PASS"
    receipt = [
        item for item in report["receipts"] if item["kind"] == "manual_phone_case_review"
    ][-1]
    evidence = receipt["payload"]["evidence"]
    assert evidence["source"] == "trusted_local_operator"
    assert evidence["auto_approval"] is False
    assert evidence["required_artifacts"][0]["artifact_path"] == "reviews/V1.1.txt"
    assert len(evidence["required_artifacts"][0]["sha256"]) == 64


def test_record_manual_case_accepts_finalized_closed_call_binding(tmp_path: Path) -> None:
    suite = _suite_with_closed_call(tmp_path)
    artifact = suite.run_dir / "reviews" / "V1.1.txt"
    artifact.parent.mkdir()
    artifact.write_text("operator reviewed finalized call artifact\n", encoding="utf-8")
    store = SuiteStore(suite.run_dir)
    try:
        store.invalidate_call("CA-MANUAL", reason="session_finalized")
    finally:
        store.close()

    result = record_manual_call_case.record_manual_case(suite, _payload())

    assert result["case"] == "V1.1"
    assert result["status"] == "PASS"
    report = build_report(suite)
    case = next(item for item in report["phone_cases"] if item["id"] == "V1.1")
    assert case["status"] == "PASS"


def test_record_manual_case_hash_drift_invalidates_report_after_success(tmp_path: Path) -> None:
    suite = _suite_with_closed_call(tmp_path)
    artifact = suite.run_dir / "reviews" / "V1.1.txt"
    artifact.parent.mkdir()
    artifact.write_text("original reviewed artifact\n", encoding="utf-8")
    record_manual_call_case.record_manual_case(suite, _payload())

    artifact.write_text("changed after receipt\n", encoding="utf-8")
    report = build_report(suite)

    assert report["artifact_checks"]["ok"] is False
    assert {
        "target_id": "V1.1",
        "artifact": "reviews/V1.1.txt",
        "reason": "hash_changed",
    } in [
        {
            "target_id": item["target_id"],
            "artifact": item["artifact"],
            "reason": item["reason"],
        }
        for item in report["artifact_checks"]["missing_pass_artifacts"]
    ]


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("unknown case", {"case_id": "V9.1"}),
        ("bad status", {"status": "READY"}),
        ("unbound call", {"call_sid": "CA-MISSING"}),
        ("wrong group", {"case_id": "V2.1"}),
        ("gate payload", {"gate_id": "A4.1"}),
        ("pass without observed participant", {"participant_observed": False}),
        ("pass without artifacts", {"artifact_paths": []}),
    ],
)
def test_record_manual_case_rejects_invalid_payloads_without_writing_receipts(
    tmp_path: Path, name: str, overrides: dict[str, object],
) -> None:
    suite = _suite_with_closed_call(tmp_path)
    artifact = suite.run_dir / "reviews" / "V1.1.txt"
    artifact.parent.mkdir()
    artifact.write_text("operator reviewed artifact\n", encoding="utf-8")
    before = _receipt_count(suite)

    with pytest.raises(ValueError):
        record_manual_call_case.record_manual_case(suite, _payload(**overrides))

    assert _receipt_count(suite) == before, name


def test_record_manual_case_rejects_open_rehearsal_and_escaping_artifacts_without_write(
    tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", PHONE)
    outside = tmp_path / "outside.txt"
    outside.write_text("escape\n", encoding="utf-8")
    store = SuiteStore(suite.run_dir)
    try:
        store.reserve_call("V1", "outbound", PHONE)
        store.bind_call("CA-OPEN", PHONE, "outbound")
        store.bind_rehearsal_call("CA-REHEARSAL", PHONE, "outbound", layer="unit")
        store.close_call("CA-REHEARSAL", reason="rehearsal_done")
    finally:
        store.close()
    artifact = suite.run_dir / "reviews" / "V1.1.txt"
    artifact.parent.mkdir()
    artifact.write_text("operator reviewed artifact\n", encoding="utf-8")
    before = _receipt_count(suite)

    with pytest.raises(ValueError, match="closed manual binding"):
        record_manual_call_case.record_manual_case(suite, _payload(call_sid="CA-OPEN"))
    with pytest.raises(ValueError, match="rehearsal"):
        record_manual_call_case.record_manual_case(suite, _payload(call_sid="CA-REHEARSAL"))
    assert _receipt_count(suite) == before
    store = SuiteStore(suite.run_dir)
    try:
        store.close_call("CA-OPEN", reason="manual_review_ready")
    finally:
        store.close()
    before_escape_rejection = _receipt_count(suite)
    with pytest.raises(ValueError, match="inside run_dir"):
        record_manual_call_case.record_manual_case(
            suite,
            _payload(call_sid="CA-OPEN", artifact_paths=[str(outside)]),
        )

    assert _receipt_count(suite) == before_escape_rejection


def test_record_manual_case_allows_failure_without_artifacts_but_requires_notes_and_binding(
    tmp_path: Path,
) -> None:
    suite = _suite_with_closed_call(tmp_path)

    result = record_manual_call_case.record_manual_case(
        suite,
        _payload(status="FAIL", participant_observed=False, artifact_paths=[]),
    )

    assert result["case"] == "V1.1"
    assert result["status"] == "FAIL"
    report = build_report(suite)
    case = next(item for item in report["phone_cases"] if item["id"] == "V1.1")
    assert case["status"] == "FAIL"


def test_cli_loads_suite_env_lazily_and_outputs_minimal_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    suite = _suite_with_closed_call(tmp_path)
    artifact = suite.run_dir / "reviews" / "V1.1.txt"
    artifact.parent.mkdir()
    artifact.write_text("operator reviewed artifact\n", encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(_payload()), encoding="utf-8")
    suite_env = tmp_path / "suite.env"
    suite_env.write_text("CUSTOM_PROMPT_FILE=PROMPT_v4.md\n", encoding="utf-8")
    loaded: list[tuple[Path, Path]] = []

    def load_suite_env(repo_root: Path, path: Path) -> Path:
        loaded.append((repo_root, path))
        return path

    manual_call_config = type(sys)("manual_call_config")
    manual_call_config.load_suite_env = load_suite_env
    monkeypatch.setitem(sys.modules, "manual_call_config", manual_call_config)

    assert record_manual_call_case.main(
        [
            "--run-dir",
            str(suite.run_dir),
            "--suite-env",
            str(suite_env),
            "--receipt",
            str(receipt),
        ]
    ) == 0

    assert loaded == [(REPO_ROOT, suite_env)]
    output = json.loads(capsys.readouterr().out)
    assert set(output) == {"case", "receiptid", "status"}
    assert output["case"] == "V1.1"
    assert output["status"] == "PASS"
