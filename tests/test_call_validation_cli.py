from __future__ import annotations

import importlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

call_validation_suite = importlib.import_module("call_validation_suite")
run_local = importlib.import_module("run_local")
make_call = importlib.import_module("make_call")

from voice_agent.call_validation.runner import (  # noqa: E402
    ARM_TTL_SECONDS,
    build_report,
    call_limits,
    open_run,
    prepare_run,
    record_provider_status,
    record_receipt,
)
from voice_agent.call_validation.store import SuiteStore  # noqa: E402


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


def test_prepare_creates_isolated_store_with_conservative_statuses(tmp_path: Path) -> None:
    run_dir = tmp_path / "suite"

    suite = prepare_run(REPO_ROOT, run_dir, "+551100000007")
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert suite.db_path.name == "call-suite.sqlite3"
    assert suite.db_path.is_file()
    assert manifest["run_id"] == suite.run_id
    assert report["ready_for_calls"] is False
    assert report["complete"] is False
    assert {gate["status"] for gate in report["gates"]} == {"NOT_RUN", "INCONCLUSIVE"}
    assert len(report["phone_cases"]) == 22
    assert {case["status"] for case in report["phone_cases"]} == {"NOT_RUN"}
    assert manifest["limits"]["arming_ttl_seconds"] == ARM_TTL_SECONDS


def test_cli_prepare_preflight_rehearse_status_and_report_do_not_false_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(call_validation_suite, "load_project_env", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        call_validation_suite,
        "rehearse_run",
        lambda suite, *, enable_providers=False: {
            **build_report(suite),
            "ready_for_calls": False,
        },
    )
    run_dir = tmp_path / "suite"

    assert call_validation_suite.main([
        "prepare",
        "--run-dir",
        str(run_dir),
        "--phone",
        "+551100000007",
    ]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["ready_for_calls"] is False

    assert call_validation_suite.main(["preflight", "--run-dir", str(run_dir)]) == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["ready_for_calls"] is False
    assert any(gate["id"] == "A4.0" for gate in preflight["gates"])

    assert call_validation_suite.main(["rehearse", "--run-dir", str(run_dir)]) == 0
    rehearsal = json.loads(capsys.readouterr().out)
    assert rehearsal["ready_for_calls"] is False

    assert call_validation_suite.main(["status", "--run-dir", str(run_dir)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["summary"]["phone_cases_total"] == 22

    assert call_validation_suite.main(["report", "--run-dir", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "report.json" in out
    assert "report.md" in out


def test_arm_uses_store_bound_call_and_fault_table(tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    store = SuiteStore(suite.run_dir)
    try:
        reservation = store.reserve_call("V2", "outbound", "+551100000007")
        assert reservation["attempt_number"] == 1
        store.bind_call("CA123", "+551100000007", "outbound")
    finally:
        store.close()

    args = [
        "arm",
        "--run-dir",
        str(suite.run_dir),
        "--call-sid",
        "CA123",
        "--case-id",
        "V2.3",
        "--tool",
        "get_pending_tasks",
        "--stage",
        "read_failure",
    ]

    assert call_validation_suite.main(args) == 0

    with sqlite3.connect(suite.db_path) as conn:
        row = conn.execute("SELECT stage, consumed_at FROM fault_arms").fetchone()
    assert row[0] == "read_failure"
    assert row[1] is None


def test_arm_can_select_current_case_without_fault(tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    store = SuiteStore(suite.run_dir)
    try:
        store.reserve_call("V1", "outbound", "+551100000007")
        store.bind_call("CA124", "+551100000007", "outbound")
    finally:
        store.close()

    assert call_validation_suite.main([
        "arm",
        "--run-dir",
        str(suite.run_dir),
        "--call-sid",
        "CA124",
        "--case-id",
        "V1.2",
    ]) == 0

    report = build_report(suite)
    assert report["current_cases"][0]["case_id"] == "V1.2"
    assert report["current_cases"][0]["payload"]["selection"] == "current_case"
    with sqlite3.connect(suite.db_path) as conn:
        fault_count = conn.execute("SELECT COUNT(*) FROM fault_arms").fetchone()[0]
    assert fault_count == 0


def test_arm_rejects_case_from_other_call_group(tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    store = SuiteStore(suite.run_dir)
    try:
        store.reserve_call("V1", "outbound", "+551100000007")
        store.bind_call("CA125", "+551100000007", "outbound")
    finally:
        store.close()

    assert call_validation_suite.main([
        "arm",
        "--run-dir",
        str(suite.run_dir),
        "--call-sid",
        "CA125",
        "--case-id",
        "V2.1",
    ]) == 2


def test_call_limits_use_max_duration_per_call_and_exclude_current(tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    store = SuiteStore(suite.run_dir)
    try:
        store.reserve_call("V1", "outbound", "+551100000007")
        store.bind_call("CA126", "+551100000007", "outbound")
        store.close_call("CA126", reason="unit_test_finished")
        store.reserve_call("V2", "outbound", "+551100000007")
        store.bind_call("CA127", "+551100000007", "outbound")
    finally:
        store.close()
    record_provider_status(
        suite, call_sid="CA126", status="ringing", payload={"duration_seconds": "10"}
    )
    record_provider_status(
        suite, call_sid="CA126", status="completed", payload={"duration_seconds": "42"}
    )
    record_provider_status(
        suite, call_sid="CA127", status="completed", payload={"duration_seconds": "7"}
    )

    limits = call_limits(suite, call_sid="CA127")

    assert limits["case_group"] == "V2"
    assert limits["max_connected_seconds"] == 240
    assert limits["previous_connected_seconds"] == 42
    assert limits["current_connected_seconds"] == 7
    assert limits["remaining_connected_seconds"] == 660 - 42


def test_receipt_is_required_for_pass_and_controls_ready_state(tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")

    report = build_report(suite)
    assert report["ready_for_calls"] is False

    for gate_id in [f"A4.{idx}" for idx in range(8)]:
        record_receipt(
            suite,
            {
                "gate_id": gate_id,
                "kind": "test_receipt",
                "status": "PASS",
                "evidence": {"source": "unit-test"},
            },
        )

    report = build_report(suite)
    assert report["ready_for_calls"] is True
    assert report["complete"] is False
    assert any(case["status"] == "NOT_RUN" for case in report["phone_cases"])


def test_run_local_suite_run_sets_environment_without_starting_demo_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    suite_env = _suite_env(tmp_path)
    events: list[object] = []

    monkeypatch.setattr(run_local, "_prepare_environment", lambda root, args: events.append("env"))
    monkeypatch.setattr(
        run_local, "_prepare_manual_twilio", lambda *args, **kwargs: events.append("twilio")
    )
    import voice_agent.call_validation.runner as runner

    monkeypatch.setattr(runner, "validate_run_current", lambda suite: {"ok": True})
    monkeypatch.setitem(
        sys.modules,
        "voice_agent.config",
        SimpleNamespace(SETTINGS=SimpleNamespace(enable_latency_viz=False)),
    )
    monkeypatch.setitem(
        sys.modules,
        "voice_agent.logging_config",
        SimpleNamespace(configure_logging=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "uvicorn",
        SimpleNamespace(run=lambda *args, **kwargs: events.append(("run", kwargs))),
    )

    run_local.main([
        "--suite-run",
        str(suite.run_dir),
        "--suite-env",
        str(suite_env),
        "--manual-twilio",
        "--port",
        "5051",
    ])

    assert os.environ["VOICE_AGENT_SUITE_RUN"] == str(suite.run_dir)
    assert events[0] == "env"
    assert "twilio" in events
    assert any(isinstance(item, tuple) and item[0] == "run" for item in events)


def test_make_call_counts_suite_attempt_before_post_without_network_preflight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    suite_env = _suite_env(tmp_path)
    _mark_ready(suite)
    events: list[str] = []

    monkeypatch.setattr(make_call, "load_project_env", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        make_call,
        "load_suite_env",
        lambda _repo_root, path: events.append(f"suite-env:{Path(path).name}"),
    )
    monkeypatch.setattr(
        make_call,
        "twilio_credentials_from_env",
        lambda: make_call.TwilioCredentials("ACtest", "token", "+12025550123"),
    )

    def fake_place_call(*_args: object, **_kwargs: object) -> dict[str, str]:
        events.append("post")
        report = build_report(open_run(REPO_ROOT, suite.run_dir))
        assert report["call_reservations"][0]["status"] == "reserved"
        return {"sid": "CA123", "status": "queued"}

    monkeypatch.setattr(make_call, "_place_call", fake_place_call)

    make_call.main_cli([
        "--suite-run",
        str(suite.run_dir),
        "--suite-env",
        str(suite_env),
        "--suite-call",
        "V1",
        "--public-domain",
        "voice.example",
        "--skip-preflight",
        "+551100000007",
    ])

    assert events == [f"suite-env:{suite_env.name}", "post"]
    report = build_report(open_run(REPO_ROOT, suite.run_dir))
    assert len(report["call_reservations"]) == 1
    assert report["call_reservations"][0]["attempt_number"] == 1
    assert any(receipt["kind"] == "dial_attempt_response" for receipt in report["receipts"])


def test_make_call_suite_run_blocks_phone_call_until_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    events: list[str] = []
    monkeypatch.setattr(make_call, "load_project_env", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        make_call,
        "twilio_credentials_from_env",
        lambda: make_call.TwilioCredentials("ACtest", "token", "+12025550123"),
    )

    def fake_place_call(*_args: object, **_kwargs: object) -> dict[str, str]:
        events.append("post")
        return {"sid": "CAblocked", "status": "queued"}

    monkeypatch.setattr(make_call, "_place_call", fake_place_call)

    with pytest.raises(SystemExit) as exc:
        make_call.main_cli([
            "--suite-run",
            str(suite.run_dir),
            "--suite-call",
            "V1",
            "--public-domain",
            "voice.example",
            "--skip-preflight",
            "+551100000007",
        ])

    assert exc.value.code == 1
    assert events == []
    report = build_report(open_run(REPO_ROOT, suite.run_dir))
    assert report["call_reservations"] == []


def test_make_call_status_persists_provider_status_without_calling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    suite_env = _suite_env(tmp_path)
    store = SuiteStore(suite.run_dir)
    try:
        store.reserve_call("V1", "outbound", "+551100000007")
        store.bind_call("CA128", "+551100000007", "outbound")
    finally:
        store.close()
    monkeypatch.setattr(make_call, "load_project_env", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(make_call, "load_suite_env", lambda _repo_root, _path: None)
    monkeypatch.setattr(
        make_call,
        "twilio_credentials_from_env",
        lambda: make_call.TwilioCredentials("ACtest", "token", "+12025550123"),
    )
    monkeypatch.setattr(
        make_call,
        "fetch_call_status",
        lambda _credentials, call_sid: {
            "sid": call_sid,
            "status": "completed",
            "duration_seconds": "31",
            "provider": "twilio",
        },
    )

    make_call.main_cli([
        "--suite-run",
        str(suite.run_dir),
        "--suite-env",
        str(suite_env),
        "--status",
        "CA128",
    ])

    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "completed"
    report = build_report(open_run(REPO_ROOT, suite.run_dir))
    assert report["provider_status"][0]["status"] == "completed"


def test_cli_status_provider_status_refresh_uses_bound_call_sid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(call_validation_suite, "load_project_env", lambda *_args, **_kwargs: None)
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    store = SuiteStore(suite.run_dir)
    try:
        store.reserve_call("V1", "outbound", "+551100000007")
        store.bind_call("CA129", "+551100000007", "outbound")
    finally:
        store.close()
    monkeypatch.setattr(
        make_call,
        "twilio_credentials_from_env",
        lambda: make_call.TwilioCredentials("ACtest", "token", "+12025550123"),
    )
    seen: list[str] = []

    def fake_fetch(_credentials: object, call_sid: str) -> dict[str, str]:
        seen.append(call_sid)
        return {"sid": call_sid, "status": "completed", "duration_seconds": "12"}

    monkeypatch.setattr(make_call, "fetch_call_status", fake_fetch)

    assert call_validation_suite.main([
        "status",
        "--run-dir",
        str(suite.run_dir),
        "--provider-status",
    ]) == 0

    report = json.loads(capsys.readouterr().out)
    assert seen == ["CA129"]
    assert report["provider_status"][0]["status"] == "completed"


def _mark_ready(suite) -> None:
    for gate_id in [f"A4.{idx}" for idx in range(8)]:
        record_receipt(
            suite,
            {
                "gate_id": gate_id,
                "kind": "test_receipt",
                "status": "PASS",
                "evidence": {"source": "unit-test"},
            },
        )


def _suite_env(tmp_path: Path) -> Path:
    path = tmp_path / "suite.env"
    path.write_text(
        "\n".join([
            "CUSTOM_PROMPT_FILE=PROMPT_v4.md",
            "LLM_MODEL=deepseek-v4-flash",
            "LLM_BASE_URL=https://api.deepseek.com/v1",
            "TTS_PROVIDER=cartesia",
            "CARTESIA_TTS_MODEL=sonic-3",
            "CARTESIA_STT_MODEL=ink-whisper",
            "GREETING_AUDIO_ENABLED=true",
            "GREETING_AUDIO_CLIP=greetings",
            "TIMEZONE=America/Sao_Paulo",
            "LEGACY_TWILIO_RUNTIME_ENABLED=true",
            "TWILIO_VALIDATE_SIGNATURE=true",
            "TWILIO_SIGNATURE_BYPASS=false",
            "VOICE_AGENT_TOOL_ALLOWLIST=calculate,get_current_time,format_date,end_call",
        ])
        + "\n",
        encoding="utf-8",
    )
    return path


def test_preflight_tracks_llm_catalog_without_requiring_transport_or_post_call(
    tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")

    profile = json.loads((suite.run_dir / "profile.json").read_text(encoding="utf-8"))
    catalog = profile["call_test_tool_catalog"]

    assert "llm" in catalog["expected_by_origin"]
    assert "transport" in catalog["expected_by_origin"]
    assert "post_call" in catalog["expected_by_origin"]
    assert "dtmf_input" in catalog["expected_by_origin"]["transport"]
    assert "save_call_summary" in catalog["expected_by_origin"]["post_call"]
    assert "update_call_transcript" in catalog["expected_by_origin"]["post_call"]
    assert "dtmf_input" not in catalog["missing_llm_capabilities"]
    assert "save_call_summary" not in catalog["missing_llm_capabilities"]
    assert "update_call_transcript" not in catalog["missing_llm_capabilities"]


def test_preflight_does_not_overwrite_prepared_profile_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    with sqlite3.connect(suite.db_path) as conn:
        original_profile = conn.execute(
            "SELECT value FROM metadata WHERE key = 'profile_json'"
        ).fetchone()[0]

    import voice_agent.call_validation.runner as runner

    drifted_profile = json.loads(original_profile)
    drifted_profile["settings"]["openai_model"]["value"] = "github:copilot"
    drifted_profile["settings"]["openai_model"]["source"] = "env:OPENAI_MODEL"
    monkeypatch.setattr(runner, "capture_profile", lambda *_args, **_kwargs: drifted_profile)

    assert call_validation_suite.main(["preflight", "--run-dir", str(suite.run_dir)]) == 0

    with sqlite3.connect(suite.db_path) as conn:
        current_profile = conn.execute(
            "SELECT value FROM metadata WHERE key = 'profile_json'"
        ).fetchone()[0]
        last_preflight_profile = conn.execute(
            "SELECT value FROM metadata WHERE key = 'last_preflight_profile_json'"
        ).fetchone()[0]

    assert current_profile == original_profile
    assert (
        json.loads(last_preflight_profile)["settings"]["openai_model"]["value"]
        == "github:copilot"
    )


def test_missing_artifact_referenced_by_pass_receipt_blocks_ready(tmp_path: Path) -> None:
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")
    for gate_id in [f"A4.{idx}" for idx in range(8)]:
        evidence = {"source": "unit-test"}
        if gate_id == "A4.6":
            evidence = {"artifact_path": "missing/rehearsal.json"}
        record_receipt(
            suite,
            {
                "gate_id": gate_id,
                "kind": "test_receipt",
                "status": "PASS",
                "evidence": evidence,
            },
        )

    report = build_report(suite)

    assert report["ready_for_calls"] is False
    assert report["artifact_checks"]["missing_pass_artifacts"] == [
        {
            "artifact": "missing/rehearsal.json",
            "receipt_id": report["artifact_checks"]["missing_pass_artifacts"][0]["receipt_id"],
            "target_id": "A4.6",
            "reason": "missing",
        }
    ]


def test_cli_reserve_requires_ready_for_calls_and_supports_inbound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(call_validation_suite, "load_project_env", lambda *_args, **_kwargs: None)
    suite = prepare_run(REPO_ROOT, tmp_path / "suite", "+551100000007")

    assert call_validation_suite.main([
        "reserve",
        "--run-dir",
        str(suite.run_dir),
        "--call",
        "V3",
        "--direction",
        "inbound",
        "--phone",
        "+551100000007",
    ]) == 2
    capsys.readouterr()

    _mark_ready(suite)
    assert call_validation_suite.main([
        "reserve",
        "--run-dir",
        str(suite.run_dir),
        "--call",
        "V3",
        "--direction",
        "inbound",
        "--phone",
        "+551100000007",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["case"] == "V3"
    assert payload["direction"] == "inbound"
