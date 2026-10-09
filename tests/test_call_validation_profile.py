from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import voice_agent.call_validation.runner as runner
import voice_agent.call_validation.store as store_module
from voice_agent.call_validation.runner import SuiteRun, call_limits, preflight_run
from voice_agent.call_validation.store import SuiteStore

PHONE = "+55 (11) 0000-0007"


@pytest.mark.parametrize(
    ("field", "before", "after"),
    [
        ("stt_ambiguous_ack_guard", False, True),
        ("cartesia_stt_ttfs_p99_latency", 1.5, 0.8),
        ("latency_correlated_turns", False, True),
        ("latency_parallel_startup", False, True),
        ("latency_playback_telemetry", False, True),
        ("cartesia_sample_rate", 8000, 16000),
        ("cartesia_text_aggregation_mode", "token", "sentence"),
        ("cartesia_max_buffer_delay_ms", 100, 50),
        ("tts_trim_leading_silence", True, False),
        ("greeting_audio_enabled", True, False),
        ("greeting_audio_clip", "greetings", "silent"),
        ("timezone", "America/Sao_Paulo", "UTC"),
        ("runtime_profile_id", "baseline", "mvp-core"),
        ("runtime_profile_file", None, Path("profiles/synthetic.json")),
    ],
)
def test_runtime_option_change_invalidates_prepared_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    field: str, before: object, after: object,
) -> None:
    from voice_agent.config import Settings

    settings = Settings(_env_file=None, **{field: before})
    monkeypatch.setattr(runner, "capture_profile", lambda *_args, **_kwargs: {
        "settings": runner._settings_snapshot(settings),
    })
    suite = runner.prepare_run(tmp_path, tmp_path / "run", PHONE)
    assert runner.validate_run_current(suite)["ok"] is True

    setattr(settings, field, after)

    with pytest.raises(ValueError, match="profile_signature_changed"):
        runner.validate_run_current(suite)


def test_prepare_run_persists_explicit_expected_llm_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(runner, "capture_profile", lambda *_args, **kwargs: {
        "configuration_contract": {
            "expected_llm_model": runner.expected_llm_model_for_run(kwargs["suite"])
        },
        "settings": {"openai_model": {"value": "gpt-6-luna"}},
    })

    suite = runner.prepare_run(
        tmp_path,
        tmp_path / "run",
        PHONE,
        expected_llm_model="gpt-6-luna",
    )

    assert runner.expected_llm_model_for_run(suite) == "gpt-6-luna"
    manifest = json.loads((suite.run_dir / "manifest.json").read_text())
    profile = json.loads((suite.run_dir / "profile.json").read_text())
    assert manifest["configuration_contract"]["expected_llm_model"] == "gpt-6-luna"
    assert profile["configuration_contract"]["expected_llm_model"] == "gpt-6-luna"


def test_prepare_run_rejects_empty_expected_llm_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected_llm_model"):
        runner.prepare_run(tmp_path, tmp_path / "run", PHONE, expected_llm_model=" ")


def test_expected_llm_model_legacy_fallback_for_old_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "old-run"
    run_dir.mkdir()
    assert runner.expected_llm_model_for_run(run_dir) == runner.EXPECTED_LLM_MODEL


@pytest.mark.parametrize("artifact", ["profile.json", "manifest.json"])
@pytest.mark.parametrize("change", ["empty", "invalid_json", "modified", "missing"])
def test_prepared_artifact_damage_blocks_current_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, artifact: str, change: str,
) -> None:
    monkeypatch.setattr(runner, "capture_profile", lambda *_args, **_kwargs: {
        "prompt": {"sha256": "synthetic-prompt"},
    })
    suite = runner.prepare_run(tmp_path, tmp_path / "run", PHONE)
    assert runner.validate_run_current(suite)["ok"] is True
    path = suite.run_dir / artifact
    if change == "missing":
        path.unlink()
    elif change == "empty":
        path.write_text("")
    elif change == "invalid_json":
        path.write_text("{")
    else:
        value = json.loads(path.read_text())
        value["unexpected_replacement"] = True
        path.write_text(json.dumps(value))

    with pytest.raises(ValueError, match="artifacts/profile are stale or incomplete"):
        runner.validate_run_current(suite)
    assert runner.build_report(suite)["ready_for_calls"] is False


def test_runtime_profile_file_content_change_invalidates_prepared_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from voice_agent.config import Settings

    preset = tmp_path / "profile.json"
    preset.write_text('{"revision": "before"}')
    settings = Settings(_env_file=None, runtime_profile_file=preset)
    monkeypatch.setattr(runner, "capture_profile", lambda *_args, **_kwargs: {
        "settings": runner._settings_snapshot(settings),
    })
    suite = runner.prepare_run(tmp_path, tmp_path / "run", PHONE)
    assert runner.validate_run_current(suite)["ok"] is True
    preset.write_text('{"revision": "after"}')
    with pytest.raises(ValueError, match="profile_signature_changed"):
        runner.validate_run_current(suite)


def test_relative_preset_drift_uses_repo_root_when_called_from_another_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from voice_agent import config

    repo_root = tmp_path / "repo"
    preset = repo_root / "profiles" / "synthetic.json"
    preset.parent.mkdir(parents=True)
    preset.write_text('{"revision": "before"}')
    settings = config.Settings(_env_file=None, runtime_profile_file=Path("profiles/synthetic.json"))
    monkeypatch.setattr(config, "Settings", lambda: settings)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    suite = runner.prepare_run(repo_root, tmp_path / "run", PHONE)
    assert runner.validate_run_current(suite)["ok"] is True

    preset.write_text('{"revision": "after"}')

    with pytest.raises(ValueError, match="profile_signature_changed"):
        runner.validate_run_current(suite)


def test_settings_snapshot_records_requested_llm_tier() -> None:
    from voice_agent.config import Settings

    normal = runner._settings_snapshot(Settings(_env_file=None, llm_service_tier="default"))
    fast = runner._settings_snapshot(Settings(_env_file=None, llm_service_tier="fast"))
    assert normal["llm_service_tier"]["value"] == "default"
    assert fast["llm_service_tier"]["value"] == "fast"


def test_policy_snapshot_uses_effective_dispatcher_deadlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "3")
    policy = runner._policy_snapshot({
        "user_idle_warning_seconds": {"value": 8},
        "user_idle_max_warnings": {"value": 2},
        "user_idle_timeout_seconds": {"value": 15},
    })
    timeouts = policy["dispatcher_timeouts"]["effective_seconds_by_tool"]
    assert timeouts["get_customer_facts"] == 3
    assert timeouts["get_current_time"] == 2
    assert policy["wait_duration_seconds"]["maximum"] == 120
    assert policy["idle_policy"]["legacy_timeout_effective"] is False


def _suite(repo_root: Path, store: SuiteStore) -> SuiteRun:
    return SuiteRun(
        repo_root=repo_root,
        run_dir=store.run_dir,
        db_path=store.db_path,
        run_id=store.run_id,
        chain_id=store.chain_id,
    )


def test_profile_redaction_masks_phone_fields_without_corrupting_dates_paths_or_hashes() -> None:
    payload = {
        "created_at": "2026-09-22T10:20:30Z",
        "artifact_path": "/tmp/calls/2026-09-22/profile-abcdef1234567890.json",
        "sha256": "a" * 64,
        "synthetic_note": "Bloco C: AB007; 00042; 1º teste às 10h",
        "phone": PHONE,
        "contact_phone": PHONE,
        "contact_phone_norm": "551100000007",
        "call_sid": "CA00001234567890",
        "phone_calls": 0,
        "phone_acceptance": "NOT_RUN",
        "api_key_configured": True,
        "twilio_account_sid": "AC-sensitive-account",
        "authorization": "Bearer secret",
    }

    redacted = runner._redact(payload)  # noqa: SLF001

    assert redacted["created_at"] == payload["created_at"]
    assert redacted["artifact_path"] == payload["artifact_path"]
    assert redacted["sha256"] == payload["sha256"]
    assert redacted["synthetic_note"] == payload["synthetic_note"]
    assert redacted["phone"] == "<phone:*0007>"
    assert redacted["contact_phone"] == "<phone:*0007>"
    assert redacted["contact_phone_norm"] == "<phone:*0007>"
    assert redacted["call_sid"] == payload["call_sid"]
    assert redacted["phone_calls"] == 0
    assert redacted["phone_acceptance"] == "NOT_RUN"
    assert redacted["api_key_configured"] is True
    assert redacted["twilio_account_sid"] == "<redacted>"
    assert redacted["authorization"] == "<redacted>"


def test_participant_card_uses_only_measured_passing_provider_windows(tmp_path: Path) -> None:
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    suite = _suite(tmp_path, store)
    store.close()
    provider_dir = suite.run_dir / "rehearsal/providers"
    provider_dir.mkdir(parents=True)
    (provider_dir / "profile.json").write_text(json.dumps({"real_provider_inference": True}))
    (provider_dir / "result.json").write_text(json.dumps({"cases": [
        {"id": "provider_silent_write", "status": "PASS",
         "observations": {"observation_seconds": 5.1234}},
        {"id": "provider_pending_read_correction", "status": "FAIL",
         "observations": {"pending_to_correction_seconds": 1.1, "barrier_limit_seconds": 8}},
        {"id": "provider_wait_resume", "status": "PASS", "observations": {}},
    ]}))
    card = runner._participant_card(suite)
    timings = {
        item["case_id"]: item for window in card["windows"] for item in window["timing_checks"]
    }
    assert timings["V2.S"]["measured_seconds"] == {"observation_seconds": 5.123}
    assert timings["V2.2"]["status"] == "FAIL"
    assert timings["V2.2"]["measured_seconds"] == {}
    assert timings["V3.W"]["status"] == "INCONCLUSIVE"
    assert timings["V3.D"]["status"] == "NOT_RUN"
    (provider_dir / "profile.json").write_text(json.dumps({"real_provider_inference": False}))
    assert all(
        item["status"] == "NOT_RUN"
        for window in runner._participant_card(suite)["windows"]
        for item in window["timing_checks"]
    )


def test_pass_artifact_cannot_be_truncated_or_changed(tmp_path: Path) -> None:
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    suite = _suite(tmp_path, store)
    store.close()
    artifact = suite.run_dir / "evidence.json"
    artifact.write_bytes(b'{"verified": true}')
    runner.record_receipt(suite, {
        "gate_id": "A4.1", "kind": "test-proof", "status": "PASS",
        "evidence": {"required_artifacts": [{
            "artifact_path": artifact.name,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }]},
    })
    assert runner._missing_pass_artifacts(suite) == []
    artifact.write_bytes(b"")
    assert runner._missing_pass_artifacts(suite)[0]["reason"] == "empty"
    artifact.write_bytes(b'{"verified": false}')
    assert runner._missing_pass_artifacts(suite)[0]["reason"] == "hash_changed"


def test_status_reconciliation_ignores_rehearsal_and_requires_terminal_status(
    tmp_path: Path,
) -> None:
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    suite = _suite(tmp_path, store)
    store.bind_rehearsal_call("CA-offline", PHONE, "outbound", layer="composed")
    store.reserve_call("V1", "outbound", PHONE)
    store.bind_call("CA-phone", PHONE, "outbound")
    store.record_provider_status("CA-phone", "ringing")
    store.close_call("CA-phone")
    assert runner.calls_missing_provider_status(suite) == ["CA-phone"]
    store.record_provider_status("CA-phone", "unknown")
    assert runner.calls_missing_provider_status(suite) == ["CA-phone"]
    store.record_provider_status("CA-phone", "completed")
    assert runner.calls_missing_provider_status(suite) == []
    store.close()


def test_settings_snapshot_redacts_credentials_but_keeps_url_drift_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_SETTINGS_ENV_FILE", "__voice_agent_no_implicit_env_file__")
    monkeypatch.setenv("LLM_API_KEY", "llm-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("CARTESIA_API_KEY", "cartesia-secret")
    monkeypatch.setenv("CARTESIA_VOICE_ID", "voice-id")
    monkeypatch.setenv("CARTESIA_TTS_MODEL", "sonic-3")
    monkeypatch.setenv("CARTESIA_STT_MODEL", "ink-whisper")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC123")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "twilio-secret")
    monkeypatch.setenv("TWILIO_PHONE_NUMBER", PHONE)

    from voice_agent.config import Settings

    snapshot = runner._settings_snapshot(Settings())  # noqa: SLF001

    assert snapshot["openai_api_key"]["value"] == "<configured>"
    assert snapshot["cartesia_api_key"]["value"] == "<configured>"
    assert snapshot["twilio_auth_token"]["value"] == "<configured>"
    assert snapshot["twilio_phone_number"]["value"] == "<phone:*0007>"
    base_url = snapshot["openai_base_url"]["value"]
    assert base_url["host"] == "api.deepseek.com"
    assert base_url["path"] == "/v1"
    assert len(base_url["fingerprint_sha256"]) == 64


def test_preflight_reports_runtime_ready_blockers_without_failing_profile_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    suite = _suite(tmp_path, store)
    profile = {
        "captured_at": "2026-09-23T00:00:00Z",
        "prompt": {"exists": True, "sha256": "prompt-sha"},
        "settings": {
            "custom_prompt_file": {"value": "PROMPT_v4.md"},
            "openai_model": {"value": "deepseek-v4-flash", "source": "env:LLM_MODEL"},
            "tts_provider": {"value": "cartesia"},
            "cartesia_stt_model": {"value": "ink-whisper"},
            "cartesia_tts_model": {"value": "sonic-3"},
            "cartesia_voice_id": {"configured": True, "value": "<configured>"},
            "twilio_signature_bypass": {"value": False},
            "twilio_validate_signature": {"value": True},
        },
        "tool_catalog": {"tools": []},
        "call_test_tool_catalog": {
            "scope_accepted": True,
            "tools": [{"name": "wait_for_user"}],
            "llm_tools": [{"name": "wait_for_user"}],
            "missing_llm_capabilities": [],
            "internal_by_origin": {},
        },
        "runtime": {
            "legacy_twilio_runtime_enabled": False,
            "credentials": {
                "twilio_account_sid_configured": False,
                "twilio_auth_token_configured": False,
                "twilio_phone_number_configured": False,
            },
            "routes": {"public_domain": ""},
            "recording": {"enabled": False},
        },
    }
    monkeypatch.setattr(runner, "capture_profile", lambda *_args, **_kwargs: profile)
    runner._set_metadata(suite, {"expected_llm_model": "gpt-6-luna"})  # noqa: SLF001
    profile["settings"]["openai_model"]["value"] = "gpt-6-luna"

    try:
        preflight_run(suite)
        preflight = json.loads((suite.run_dir / "preflight.json").read_text(encoding="utf-8"))
        assert preflight["ok"] is True
        assert "legacy_twilio_runtime_disabled" in preflight["ready_blockers"]
        receipts = store.receipts()
        profile_receipt = [r for r in receipts if r["kind"] == "preflight_profile"][-1]
        assert profile_receipt["payload"]["status"] == "PASS"
        evidence = profile_receipt["payload"]["evidence"]
        assert evidence["expected_model"] == "gpt-6-luna"
        assert evidence["effective_model"] == "gpt-6-luna"
        blockers = evidence["runtime_ready_blockers"]
        assert "legacy_twilio_runtime_disabled" in blockers
    finally:
        store.close()


def test_runner_call_limits_use_local_fallback_and_ignore_rehearsals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr(store_module, "_now", lambda: clock["now"])
    store = SuiteStore.prepare(tmp_path / "run", PHONE)
    suite = _suite(tmp_path, store)
    try:
        store.reserve_call("V1", "outbound", PHONE)
        scope = store.bind_call("CA-V1", PHONE, "outbound")
        clock["now"] = 1030.0
        store.close_call(scope.call_sid, reason="done")
        rehearsal = store.bind_rehearsal_call("CA-REHEARSAL", PHONE, "outbound", layer="providers")
        store.record_provider_status(rehearsal.call_sid, "completed", {"CallDuration": "400"})

        limits = call_limits(suite, call_sid=scope.call_sid)
        assert limits["current_connected_seconds"] == 30.0
        assert limits["connected_seconds_used_total"] == 30.0
        assert limits["remaining_connected_seconds"] == 660.0

        store.record_provider_status(scope.call_sid, "completed", {"CallDuration": "45"})
        limits = call_limits(suite, call_sid=scope.call_sid)
        assert limits["current_connected_seconds"] == 45.0
        assert limits["connected_seconds_used_total"] == 45.0
    finally:
        store.close()
