"""Runner/reporting layer for the v4 voice-agent call validation suite."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .manifest import CAPABILITIES, CASES, GATES, suite_manifest
from .scope import CallTestScope
from .store import (
    ARM_TTL_SECONDS,
    MAX_CALL_ATTEMPTS,
    RESERVATION_TTL_SECONDS,
    SuiteStore,
)

PROVIDER_REHEARSAL_MAX_LLM_REQUESTS = 60
PROVIDER_REHEARSAL_MAX_SECONDS = 600
STORE_FILENAME = "call-suite.sqlite3"
TERMINAL_STATUSES = {"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"}
EXPECTED_LLM_MODEL = "deepseek-v4-flash"
EXPECTED_PROMPT_FILE = "PROMPT_v4.md"
CALL_CONNECTED_LIMITS_SECONDS = {"V1": 195, "V2": 240, "V3": 225}
TOTAL_CONNECTED_LIMIT_SECONDS = 660
SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api_?key|auth_?token|access_?token|refresh_?token|token|password|"
    r"secret|authorization|bearer|account_?sid)$",
    re.IGNORECASE,
)
PHONE_EXACT_RE = re.compile(r"^\+?[0-9][0-9\s().-]{6,}[0-9]$")
PROVIDER_DURATION_KEYS = (
    "CallDuration",
    "call_duration",
    "duration",
    "duration_seconds",
    "Duration",
)


@dataclass(frozen=True, slots=True)
class SuiteRun:
    repo_root: Path
    run_dir: Path
    db_path: Path
    run_id: str
    chain_id: str


def prepare_run(
    repo_root: Path,
    run_dir: Path | None,
    phone: str,
    *,
    expected_llm_model: str = EXPECTED_LLM_MODEL,
) -> SuiteRun:
    """Create one SuiteStore-backed run and capture profile evidence."""

    expected_llm_model = _validate_expected_llm_model(expected_llm_model)
    repo_root = repo_root.resolve()
    run_dir = (run_dir or _default_run_dir(repo_root)).expanduser().resolve()
    store = SuiteStore.prepare(run_dir, phone)
    try:
        suite = _suite_from_store(repo_root, store)
        _set_metadata(suite, {"expected_llm_model": expected_llm_model})
        profile = capture_profile(repo_root, suite=_suite_from_store(repo_root, store))
        manifest = {
            "suite_id": "agent-validation-suite-v4",
            "run_id": suite.run_id,
            "chain_id": suite.chain_id,
            "created_at": _now_iso(),
            "created_before_calls": True,
            "created_before_provider_requests": True,
            "store_filename": STORE_FILENAME,
            "controlled_contact": store._metadata("contact_phone_redacted"),
            "status_contract": {
                "pass_requires_receipt": True,
                "manual_cases_initial_status": "NOT_RUN",
                "ready_for_calls_requires": "A4.0-A4.7 PASS",
                "complete_requires": "A4.0-A4.7 PASS and 22 phone cases PASS",
            },
            "limits": {
                "arming_ttl_seconds": ARM_TTL_SECONDS,
                "call_reservation_ttl_seconds": RESERVATION_TTL_SECONDS,
                "max_call_attempts": MAX_CALL_ATTEMPTS,
                "provider_rehearsal_max_llm_requests": PROVIDER_REHEARSAL_MAX_LLM_REQUESTS,
                "provider_rehearsal_max_seconds": PROVIDER_REHEARSAL_MAX_SECONDS,
            },
            "suite_manifest": suite_manifest(),
            "configuration_contract": {
                "expected_prompt_file": EXPECTED_PROMPT_FILE,
                "expected_llm_model": expected_llm_model,
                "expected_model_source": "prepare_run",
                "expected_stt_model": "ink-whisper",
                "expected_tts_provider": "cartesia",
                "expected_tts_model": "sonic-3",
            },
            "profile": profile,
        }
        _write_json(run_dir / "manifest.json", manifest)
        _write_json(run_dir / "profile.json", profile)
        _write_text(run_dir / "README.md", _run_readme(manifest))
        _set_metadata(
            suite,
            {
                "profile_json": _json_dumps(profile),
                "runner_manifest_json": _json_dumps(manifest),
            },
        )
        _record_status_receipt(
            suite,
            target_type="gate",
            target_id="A4.0",
            status="INCONCLUSIVE",
            kind="profile_captured",
            payload={
                "prompt_sha256": profile.get("prompt", {}).get("sha256"),
                "source_count": len(profile.get("sources", [])),
                "catalog_count": len(profile.get("tool_catalog", {}).get("tools", [])),
                "reason": "profile captured; preflight still needs current validation",
            },
        )
        build_report(suite)
        return suite
    finally:
        store.close()


def open_run(repo_root: Path, run_dir: Path) -> SuiteRun:
    store = SuiteStore(run_dir)
    try:
        return _suite_from_store(repo_root.resolve(), store)
    finally:
        store.close()


def preflight_run(suite: SuiteRun) -> dict[str, Any]:
    """Validate local profile without using demo config checks."""

    profile = capture_profile(suite.repo_root, suite=suite)
    expected_llm_model = expected_llm_model_for_run(suite)
    issues: list[str] = []
    warnings: list[str] = []
    settings = profile.get("settings", {})
    prompt = profile.get("prompt", {})
    catalog = profile.get("tool_catalog", {})
    scoped_catalog = profile.get("call_test_tool_catalog", {})
    if not prompt.get("exists"):
        issues.append("canonical prompt file is missing")
    if settings.get("custom_prompt_file", {}).get("value") != EXPECTED_PROMPT_FILE:
        issues.append(f"effective prompt is not {EXPECTED_PROMPT_FILE}")
    if settings.get("openai_model", {}).get("value") != expected_llm_model:
        issues.append(f"effective LLM model is not {expected_llm_model}")
    if settings.get("tts_provider", {}).get("value") != "cartesia":
        issues.append("selected TTS provider is not cartesia")
    if settings.get("cartesia_stt_model", {}).get("value") != "ink-whisper":
        issues.append("selected STT model is not ink-whisper")
    if settings.get("cartesia_tts_model", {}).get("value") != "sonic-3":
        issues.append("selected TTS model is not sonic-3")
    if settings.get("cartesia_voice_id", {}).get("configured") is not True:
        issues.append("Cartesia voice is not configured")
    if settings.get("twilio_signature_bypass", {}).get("value") is True:
        issues.append("TWILIO_SIGNATURE_BYPASS is true")
    if settings.get("twilio_validate_signature", {}).get("value") is not True:
        issues.append("TWILIO_VALIDATE_SIGNATURE is not true")
    if catalog.get("tools"):
        warnings.append("normal runtime catalog captured as inventory; it does not approve A4.0")
    if not scoped_catalog.get("scope_accepted"):
        issues.append("call-test scope was not accepted by the effective tool policy")
    if not scoped_catalog.get("tools"):
        issues.append("call-test scoped tool catalog is empty or unavailable")
    missing_llm_capabilities = set(scoped_catalog.get("missing_llm_capabilities", []))
    if missing_llm_capabilities:
        issues.append(
            "call-test scoped LLM catalog is missing capabilities: "
            + ", ".join(sorted(missing_llm_capabilities))
        )
    ready_blockers = _ready_for_calls_contract_blockers(profile)

    _write_json(
        suite.run_dir / "preflight.json",
        {
            "ok": not issues,
            "issues": issues,
            "warnings": warnings,
            "ready_blockers": ready_blockers,
            "profile": profile,
            "ready_for_calls": False,
            "ready_reason": "all gates require receipt-backed PASS before READY_FOR_CALLS",
        },
    )
    _set_metadata(
        suite,
        {
            "last_preflight_json": _json_dumps(
                {
                    "ok": not issues,
                    "issues": issues,
                    "warnings": warnings,
                    "ready_blockers": ready_blockers,
                    "created_at": _now_iso(),
                }
            ),
            "last_preflight_profile_json": _json_dumps(profile),
        },
    )
    _record_status_receipt(
        suite,
        target_type="gate",
        target_id="A4.0",
        status="PASS" if not issues else "FAIL",
        kind="preflight_profile",
        payload={
            "issues": issues,
            "warnings": warnings,
            "prompt_sha256": prompt.get("sha256"),
            "expected_prompt": EXPECTED_PROMPT_FILE,
            "effective_prompt": settings.get("custom_prompt_file", {}).get("value"),
            "expected_model": expected_llm_model,
            "effective_model": settings.get("openai_model", {}).get("value"),
            "model_source": settings.get("openai_model", {}).get("source"),
            "catalog_count": len(catalog.get("tools", [])),
            "call_test_catalog_count": len(scoped_catalog.get("llm_tools", [])),
            "call_test_internal_by_origin": scoped_catalog.get("internal_by_origin", {}),
            "scope_accepted": scoped_catalog.get("scope_accepted") is True,
            "runtime_ready_blockers": ready_blockers,
        },
    )
    return build_report(suite)


def rehearse_run(suite: SuiteRun, *, enable_providers: bool = False) -> dict[str, Any]:
    """Run the autonomous rehearsal once; providers require explicit opt-in."""

    if enable_providers:
        validate_run_current(suite)
    try:
        from .rehearsal import execute_rehearsal

        result = execute_rehearsal(suite, enable_providers=enable_providers)
        result.setdefault("executed", True)
    except FileExistsError:
        result = {
            "status": "INCONCLUSIVE",
            "executed": False,
            "reason": "rehearsal_already_exists",
            "rerun_policy": "no automatic retry for approval",
        }
    if str(result.get("status", "INCONCLUSIVE")).upper() == "PASS" and (
        result.get("executed") is not True
    ):
        result = {
            **result,
            "status": "INCONCLUSIVE",
            "pass_rejected_reason": "PASS requires executed=true evidence",
        }
    _record_status_receipt(
        suite,
        target_type="gate",
        target_id="A4.6",
        status=str(result.get("status", "INCONCLUSIVE")),
        kind="autonomous_rehearsal",
        payload={
            **result,
            "providers_enabled": enable_providers,
            "contract_for_provider_lane": provider_rehearsal_contract(),
        },
    )
    record_rehearsal_gate_receipts(suite, result)
    return build_report(suite)


def record_rehearsal_gate_receipts(suite: SuiteRun, result: Mapping[str, Any]) -> list[str]:
    """Record A4.1-A4.7 receipts from concrete rehearsal assessment."""

    from .acceptance import assess_rehearsal_gates

    receipt_ids: list[str] = []
    for assessment in assess_rehearsal_gates(suite, result):
        receipt_ids.append(
            _record_status_receipt(
                suite,
                target_type="gate",
                target_id=assessment.gate_id,
                status=assessment.status,
                kind="rehearsal_gate_assessment",
                payload=assessment.evidence,
            )
        )
    return receipt_ids


def provider_rehearsal_contract() -> dict[str, Any]:
    """Describe the handoff expected from the provider/pipeline rehearsal lane."""

    return {
        "runner_function": "record_receipt",
        "budget": {
            "max_llm_requests": PROVIDER_REHEARSAL_MAX_LLM_REQUESTS,
            "max_seconds": PROVIDER_REHEARSAL_MAX_SECONDS,
            "auto_retry_for_pass": False,
        },
        "must_record": [
            "selected STT/LLM/TTS profile",
            "fault recovery after controlled STT failure",
            "fault recovery after controlled LLM failure",
            "fault recovery after controlled TTS failure",
            "next turn works after each fault",
            "audio or synthesized-audio artifact references",
        ],
        "pass_rule": "A4.6 may PASS only with receipt-backed executed=true evidence.",
    }


def expected_llm_model_for_run(suite_or_run_dir: SuiteRun | Path | str) -> str:
    """Return the immutable LLM model expectation prepared for this suite run.

    Older runs did not persist this field; they retain the legacy DeepSeek
    expectation so historical artifacts keep their original contract.
    """

    if isinstance(suite_or_run_dir, SuiteRun):
        suite = suite_or_run_dir
        value = _metadata_value(suite, "expected_llm_model")
        if value:
            return value
        run_dir = suite.run_dir
    else:
        run_dir = Path(suite_or_run_dir)
        db_path = run_dir / STORE_FILENAME
        if db_path.is_file():
            value = _metadata_value_from_db(db_path, "expected_llm_model")
            if value:
                return value
    manifest_value = _expected_llm_model_from_json(run_dir / "manifest.json")
    if manifest_value:
        return manifest_value
    profile_value = _expected_llm_model_from_json(run_dir / "profile.json")
    if profile_value:
        return profile_value
    return EXPECTED_LLM_MODEL


def arm_case(
    suite: SuiteRun,
    *,
    call_sid: str,
    case_id: str,
    tool_name: str | None = None,
    stage: str | None = None,
    ttl_seconds: int = ARM_TTL_SECONDS,
    ordinal: int = 1,
) -> dict[str, Any]:
    if not _known_case_id(case_id):
        raise ValueError(f"unknown call-suite case_id: {case_id}")
    _validate_call_case_compatibility(suite, call_sid, case_id)
    if not tool_name and not stage:
        return select_case(suite, call_sid=call_sid, case_id=case_id)
    if not tool_name or not stage:
        raise ValueError("--tool and --stage must be provided together")
    store = SuiteStore(suite.run_dir)
    try:
        return store.arm_case(
            call_sid,
            case_id,
            tool_name,
            stage,
            ttl_seconds=ttl_seconds,
            ordinal=ordinal,
        )
    finally:
        store.close()


def select_case(suite: SuiteRun, *, call_sid: str, case_id: str) -> dict[str, Any]:
    """Record the current case for a bound call without arming a fault."""

    if not _known_case_id(case_id):
        raise ValueError(f"unknown call-suite case_id: {case_id}")
    _validate_call_case_compatibility(suite, call_sid, case_id)
    store = SuiteStore(suite.run_dir)
    try:
        store.get_scope(call_sid)
        payload = {
            "call_sid": call_sid,
            "case_id": case_id,
            "selection": "current_case",
            "consumer_contract": (
                "runtime must use SuiteStore.current_case(call_sid) when available"
            ),
        }
        store.record_evidence("current_case_selected", payload, call_sid=call_sid, case_id=case_id)
        return payload
    finally:
        store.close()


def reserve_call(
    suite: SuiteRun,
    *,
    call_label: str,
    direction: str,
    expected_contact: str,
) -> dict[str, Any]:
    store = SuiteStore(suite.run_dir)
    try:
        return store.reserve_call(call_label, direction, expected_contact)
    finally:
        store.close()


def record_provider_status(
    suite: SuiteRun,
    *,
    call_sid: str,
    status: str,
    payload: Mapping[str, Any] | None = None,
) -> None:
    store = SuiteStore(suite.run_dir)
    try:
        store.record_provider_status(call_sid, status, dict(payload or {}))
    finally:
        store.close()


def call_limits(suite: SuiteRun, *, call_sid: str) -> dict[str, Any]:
    bindings = _raw_table_rows(suite, "call_bindings")
    row = next((item for item in bindings if item.get("call_sid") == call_sid), None)
    if row is None:
        raise ValueError("call_sid is not bound to this suite run")
    case_group = str(row.get("case_group") or "")
    previous_used = _connected_seconds_used(suite, exclude_call_sid=call_sid)
    current_used = _connected_seconds_used(suite, only_call_sid=call_sid)
    max_connected = CALL_CONNECTED_LIMITS_SECONDS.get(case_group, 0)
    return {
        "call_sid": call_sid,
        "case_group": case_group,
        "max_connected_seconds": max_connected,
        "total_connected_limit_seconds": TOTAL_CONNECTED_LIMIT_SECONDS,
        "previous_connected_seconds": previous_used,
        "current_connected_seconds": current_used,
        "connected_seconds_used_total": round(previous_used + current_used, 3),
        "remaining_connected_seconds": max(0.0, TOTAL_CONNECTED_LIMIT_SECONDS - previous_used),
    }


def calls_missing_provider_status(suite: SuiteRun) -> list[str]:
    from voice_agent.call_lifecycle import UnknownCallStatus, is_terminal_status

    known: set[str] = set()
    for row in _raw_table_rows(suite, "provider_status"):
        try:
            if row.get("call_sid") and is_terminal_status(row.get("status")):
                known.add(str(row["call_sid"]))
        except UnknownCallStatus:
            continue
    return [
        str(row["call_sid"])
        for row in _raw_table_rows(suite, "call_bindings")
        if row.get("call_sid") and str(row["call_sid"]) not in known
        and not str(row.get("case_group") or "").startswith("REHEARSAL:")
    ]


def validate_run_current(suite: SuiteRun) -> dict[str, Any]:
    checks = _artifact_checks(suite)
    if not checks["ok"]:
        missing_artifacts = [
            str(item.get("artifact")) for item in checks.get("missing_pass_artifacts", [])
        ]
        raise ValueError(
            "suite run artifacts/profile are stale or incomplete: "
            + ", ".join([*checks.get("missing", []), *checks.get("drift", []), *missing_artifacts])
        )
    return checks


def record_dial_attempt_response(
    suite: SuiteRun,
    *,
    reservation_id: str,
    outcome: str,
    provider: str = "twilio",
    payload: Mapping[str, Any] | None = None,
) -> str:
    """Record the provider POST outcome without binding a call before callback validation."""

    return _record_status_receipt(
        suite,
        target_type="attempt",
        target_id=reservation_id,
        status="INCONCLUSIVE",
        kind="dial_attempt_response",
        payload={
            "reservation_id": reservation_id,
            "provider": provider,
            "outcome": outcome,
            "provider_payload": dict(payload or {}),
            "callback_binding_required": True,
            "auto_retry_allowed": False,
        },
    )


def record_provider_attempt(
    suite: SuiteRun,
    *,
    reservation_id: str,
    provider: str,
    request_id: str | None,
    response_status: str,
    call_sid: str | None = None,
) -> dict[str, Any]:
    """Compatibility shim: SuiteStore counts attempts at reservation time."""

    _record_status_receipt(
        suite,
        target_type="gate",
        target_id="A4.7",
        status="INCONCLUSIVE",
        kind="provider_attempt_note",
        payload={
            "reservation_id": reservation_id,
            "provider": provider,
            "request_id": request_id or "",
            "response_status": response_status,
            "call_sid": _mask_phone(call_sid or ""),
            "counted_by": "SuiteStore.reserve_call",
            "auto_retry_allowed": False,
        },
    )
    return {
        "attempt_id": reservation_id,
        "attempt_number": None,
        "max_attempts": MAX_CALL_ATTEMPTS,
        "response_status": response_status,
        "auto_retry_allowed": False,
    }


def record_receipt(suite: SuiteRun, receipt: Mapping[str, Any]) -> str:
    target_type = str(
        receipt.get("target_type") or ("gate" if receipt.get("gate_id") else "case")
    )
    target_id = str(
        receipt.get("target_id") or receipt.get("gate_id") or receipt.get("case_id") or ""
    )
    status = str(receipt.get("status") or "INCONCLUSIVE").upper()
    kind = str(receipt.get("kind") or "external_receipt")
    if not target_id:
        raise ValueError("receipt requires gate_id, case_id or target_id")
    return _record_status_receipt(
        suite,
        target_type=target_type,
        target_id=target_id,
        status=status,
        kind=kind,
        payload=dict(receipt.get("evidence") or receipt.get("payload") or {}),
        call_sid=str(receipt.get("call_sid") or "") or None,
    )


def build_report(suite: SuiteRun) -> dict[str, Any]:
    store = SuiteStore(suite.run_dir)
    try:
        manifest = store.manifest()
        receipts = store.receipts()
    finally:
        store.close()
    statuses = _status_from_receipts(receipts)
    gates = []
    for gate in manifest.get("gates", GATES):
        gate_id = str(gate["id"])
        gates.append({**gate, "status": statuses.get(("gate", gate_id), "NOT_RUN")})
    cases = []
    for case in manifest.get("cases", CASES):
        case_id = str(case["id"])
        cases.append({**case, "status": statuses.get(("case", case_id), "NOT_RUN")})
    artifact_checks = _artifact_checks(suite)
    participant_card = _participant_card(suite)
    ready_for_calls = all(gate["status"] == "PASS" for gate in gates) and artifact_checks["ok"]
    complete = ready_for_calls and all(case["status"] == "PASS" for case in cases)
    current_cases = _current_case_rows(receipts)
    report = {
        "suite_id": "agent-validation-suite-v4",
        "run_id": suite.run_id,
        "chain_id": suite.chain_id,
        "generated_at": _now_iso(),
        "ready_for_calls": ready_for_calls,
        "complete": complete,
        "gates": gates,
        "phone_cases": cases,
        "receipts": receipts,
        "call_reservations": _table_rows(suite, "call_reservations"),
        "call_bindings": _table_rows(suite, "call_bindings"),
        "current_cases": current_cases,
        "fault_arms": _table_rows(suite, "fault_arms"),
        "provider_status": _table_rows(suite, "provider_status"),
        "artifact_checks": artifact_checks,
        "participant_card": participant_card,
        "summary": {
            "gates_passed": sum(1 for gate in gates if gate["status"] == "PASS"),
            "cases_passed": sum(1 for case in cases if case["status"] == "PASS"),
            "phone_cases_total": len(cases),
        },
    }
    _write_json(suite.run_dir / "report.json", report)
    _write_text(suite.run_dir / "report.md", _markdown_report(report))
    _write_text(suite.run_dir / "participant-card.md", _participant_card_markdown(report))
    return report


def capture_profile(repo_root: Path, *, suite: SuiteRun | None = None) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    expected_llm_model = (
        expected_llm_model_for_run(suite) if suite is not None else EXPECTED_LLM_MODEL
    )
    try:
        from voice_agent.config import Settings

        settings = Settings()
        settings_snapshot = _settings_snapshot(settings, repo_root=repo_root)
        prompt_path = settings.system_prompt_path
        prompt_snapshot = _file_digest(prompt_path, repo_root=repo_root)
        if prompt_snapshot.get("exists"):
            prompt_snapshot["configured"] = settings.custom_prompt_file
            prompt_snapshot["characters"] = len(prompt_path.read_text(encoding="utf-8"))
    except BaseException as exc:  # noqa: BLE001
        settings_snapshot = {"error": type(exc).__name__}
        prompt_snapshot = {"exists": False, "error": type(exc).__name__}
    try:
        from voice_agent.tools import get_mcp_server
        from voice_agent.tools.policy import build_runtime_context

        server = get_mcp_server()
        tools = server.list_tools(build_runtime_context())
        catalog_snapshot = {
            "count": len(tools),
            "tools": [
                {
                    "name": tool.get("name"),
                    "schema_sha256": _sha256_json(tool.get("parameters", {})),
                    "required": tool.get("parameters", {}).get("required", []),
                }
                for tool in tools
            ],
        }
    except BaseException as exc:  # noqa: BLE001
        catalog_snapshot = {"count": 0, "tools": [], "error": type(exc).__name__}
    scoped_catalog_snapshot = _call_test_catalog_snapshot(repo_root, suite)
    return {
        "captured_at": _now_iso(),
        "repo_root": str(repo_root),
        "git": _git_snapshot(repo_root),
        "sources": _source_fingerprints(repo_root),
        "prompt": prompt_snapshot,
        "settings": settings_snapshot,
        "configuration_contract": {
            "expected_prompt_file": EXPECTED_PROMPT_FILE,
            "expected_llm_model": expected_llm_model,
            "expected_stt_model": "ink-whisper",
            "expected_tts_provider": "cartesia",
            "expected_tts_model": "sonic-3",
            "model_source": settings_snapshot.get("openai_model", {}).get("source"),
            "no_suite_run_fallback": True,
        },
        "runtime": _runtime_snapshot(settings_snapshot),
        "tool_catalog": catalog_snapshot,
        "call_test_tool_catalog": scoped_catalog_snapshot,
        "policies": _policy_snapshot(settings_snapshot),
    }


def _suite_from_store(repo_root: Path, store: SuiteStore) -> SuiteRun:
    return SuiteRun(
        repo_root=repo_root.resolve(),
        run_dir=store.run_dir.resolve(),
        db_path=store.db_path.resolve(),
        run_id=store.run_id,
        chain_id=store.chain_id,
    )


def _record_status_receipt(
    suite: SuiteRun,
    *,
    target_type: str,
    target_id: str,
    status: str,
    kind: str,
    payload: Mapping[str, Any],
    call_sid: str | None = None,
) -> str:
    status = status.upper()
    if status not in {"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED", "NOT_RUN"}:
        raise ValueError(f"invalid status: {status}")
    if status == "PASS" and not payload:
        raise ValueError("PASS requires evidence payload")
    receipt_id = f"runner-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    store = SuiteStore(suite.run_dir)
    try:
        store._receipt(
            kind,
            {
                "receipt_id": receipt_id,
                "target_type": target_type,
                "target_id": target_id,
                "status": status,
                "evidence": _redact(payload),
            },
            call_sid=call_sid,
            case_id=target_id if target_type == "case" else None,
        )
    finally:
        store.close()
    return receipt_id


def _status_from_receipts(receipts: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    statuses: dict[tuple[str, str], str] = {}
    for receipt in receipts:
        payload = receipt.get("payload") or {}
        target_type = payload.get("target_type")
        target_id = payload.get("target_id")
        status = payload.get("status")
        if target_type in {"gate", "case"} and target_id and status in TERMINAL_STATUSES:
            statuses[(str(target_type), str(target_id))] = str(status)
    return statuses


def _current_case_rows(receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for receipt in receipts:
        if receipt.get("kind") != "current_case_selected":
            continue
        payload = dict(receipt.get("payload") or {})
        rows.append(
            {
                "call_sid": receipt.get("call_sid"),
                "case_id": receipt.get("case_id") or payload.get("case_id"),
                "selected_at": receipt.get("created_at"),
                "payload": payload,
            }
        )
    return rows


def _artifact_checks(suite: SuiteRun) -> dict[str, Any]:
    required = {"manifest.json": "runner_manifest_json", "profile.json": "profile_json"}
    missing = [name for name in required if not (suite.run_dir / name).is_file()]
    stored = _metadata_json(suite, "profile_json")
    current = capture_profile(suite.repo_root, suite=suite)
    drift: list[str] = []
    for name, metadata_key in required.items():
        if name in missing:
            continue
        try:
            artifact = json.loads((suite.run_dir / name).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            drift.append(f"{name}:unreadable_or_invalid")
            continue
        baseline = _metadata_json(suite, metadata_key)
        if not baseline or artifact != baseline:
            drift.append(f"{name}:baseline_mismatch")
    if stored:
        if _profile_signature(stored) != _profile_signature(current):
            drift.append("profile_signature_changed")
    else:
        drift.append("stored_profile_missing")
    missing_pass_artifacts = _missing_pass_artifacts(suite)
    return {
        "ok": not missing and not drift and not missing_pass_artifacts,
        "missing": missing,
        "drift": drift,
        "missing_pass_artifacts": missing_pass_artifacts,
        "profile_checked_at": current.get("captured_at"),
    }


def _profile_signature(profile: Mapping[str, Any]) -> dict[str, Any]:
    sources = {
        item.get("path"): item.get("sha256")
        for item in profile.get("sources", [])
        if item.get("path") and item.get("sha256")
    }
    settings = profile.get("settings", {})
    setting_values = {
        key: value.get("value")
        for key, value in settings.items()
        if isinstance(value, Mapping)
    }
    catalog = profile.get("call_test_tool_catalog", {})
    return {
        "prompt": profile.get("prompt", {}).get("sha256"),
        "settings": setting_values,
        "sources": sources,
        "configuration_contract": profile.get("configuration_contract", {}),
        "runtime": profile.get("runtime", {}),
        "policies": profile.get("policies", {}),
        "tool_catalog": [
            (tool.get("name"), tool.get("schema_sha256"))
            for tool in profile.get("tool_catalog", {}).get("tools", [])
        ],
        "call_test_llm_catalog": [
            (tool.get("name"), tool.get("schema_sha256"))
            for tool in catalog.get("llm_tools", catalog.get("tools", []))
        ],
        "call_test_internal_by_origin": catalog.get("internal_by_origin", {}),
        "call_test_expected_by_origin": catalog.get("expected_by_origin", {}),
    }


def _missing_pass_artifacts(suite: SuiteRun) -> list[dict[str, str]]:
    store = SuiteStore(suite.run_dir)
    try:
        receipts = store.receipts()
    finally:
        store.close()
    missing: list[dict[str, str]] = []
    hashes: dict[Path, str] = {}
    for receipt in receipts:
        payload = receipt.get("payload") or {}
        if payload.get("target_type") not in {"gate", "case"} or payload.get("status") != "PASS":
            continue
        evidence = payload.get("evidence") or {}
        fingerprints = {
            item["artifact_path"]: item.get("sha256")
            for item in evidence.get("required_artifacts", [])
            if isinstance(item, Mapping) and item.get("artifact_path")
        }
        for reference in sorted(_artifact_references(evidence)):
            resolved = _resolve_artifact_path(suite, reference)
            reason = ""
            if resolved is None or not resolved.is_file():
                reason = "missing"
            elif resolved.stat().st_size == 0:
                reason = "empty"
            elif fingerprints.get(reference):
                if resolved not in hashes:
                    hashes[resolved] = hashlib.sha256(resolved.read_bytes()).hexdigest()
                if hashes[resolved] != fingerprints[reference]:
                    reason = "hash_changed"
            if reason:
                missing.append(
                    {
                        "receipt_id": str(payload.get("receipt_id") or receipt.get("id") or ""),
                        "target_id": str(payload.get("target_id") or ""),
                        "artifact": reference,
                        "reason": reason,
                    }
                )
    return missing


def _artifact_references(value: Any, *, key: str = "") -> set[str]:
    artifact_keys = {
        "artifact",
        "artifact_path",
        "audio",
        "audio_path",
        "evidence_file",
        "file",
        "junit",
        "log",
        "path",
        "receipt_file",
        "report",
        "report_json",
        "transcript",
        "transcript_path",
    }
    artifact_list_keys = {"artifacts", "artifact_paths", "files"}
    if isinstance(value, Mapping):
        refs: set[str] = set()
        for child_key, child_value in value.items():
            refs.update(_artifact_references(child_value, key=str(child_key)))
        return refs
    if isinstance(value, list | tuple):
        refs = set()
        if key in artifact_list_keys:
            for item in value:
                if isinstance(item, str) and item.strip():
                    refs.add(item.strip())
                else:
                    refs.update(_artifact_references(item, key=key))
            return refs
        for item in value:
            refs.update(_artifact_references(item, key=key))
        return refs
    if key in artifact_keys and isinstance(value, str) and value.strip():
        return {value.strip()}
    return set()


def _resolve_artifact_path(suite: SuiteRun, reference: str) -> Path | None:
    candidate = Path(reference)
    candidates = (
        [candidate]
        if candidate.is_absolute()
        else [suite.run_dir / candidate, suite.repo_root / candidate]
    )
    for item in candidates:
        try:
            resolved = item.resolve()
        except OSError:
            continue
        try:
            resolved.relative_to(suite.run_dir.resolve())
            return resolved
        except ValueError:
            pass
        try:
            resolved.relative_to(suite.repo_root.resolve())
            return resolved
        except ValueError:
            continue
    return None


def _metadata_json(suite: SuiteRun, key: str) -> dict[str, Any]:
    with sqlite3.connect(suite.db_path) as conn:
        row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
    if row is None:
        return {}
    try:
        value = json.loads(row[0])
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _participant_card(suite: SuiteRun) -> dict[str, Any]:
    reservations = _table_rows(suite, "call_reservations")
    bindings = _table_rows(suite, "call_bindings")
    try:
        provider_result = json.loads(
            (suite.run_dir / "rehearsal/providers/result.json").read_text()
        )
        provider_profile = json.loads(
            (suite.run_dir / "rehearsal/providers/profile.json").read_text()
        )
    except (OSError, ValueError):
        provider_result, provider_profile = {}, {}
    provider_cases = {
        item["id"]: item
        for item in provider_result.get("cases", [])
        if isinstance(item, dict) and item.get("id")
    } if provider_profile.get("real_provider_inference") is True else {}
    timing_specs = (
        (
            "V2.S", "provider_silent_write", ("observation_seconds",),
            "Após a anotação concluir, observar a janela medida sem falar; "
            "o assistente sinaliza a conclusão pelo recibo.",
        ),
        (
            "V2.2", "provider_pending_read_correction",
            ("pending_to_correction_seconds", "barrier_limit_seconds"),
            "Corrigir após o assistente confirmar que a consulta está pendente, "
            "usando o intervalo medido e antes do limite da barreira.",
        ),
        (
            "V3.W", "provider_wait_resume",
            ("duration_seconds", "confirmation_seconds", "silence_seconds",
             "margin_to_deadline_seconds"),
            "Pedir a duração ensaiada; contar o silêncio depois da confirmação e "
            "dizer 'Voltei' antes do prazo. A confirmação não renova a espera.",
        ),
        (
            "V3.D", "provider_dtmf", (),
            "Digitar 007# sem falar; aguardar a resposta. Não interrompe a fala em curso.",
        ),
    )
    timings = []
    for case_id, provider_id, required, instruction in timing_specs:
        case = provider_cases.get(provider_id, {})
        observed = case.get("observations", {})
        observed = observed if isinstance(observed, dict) else {}
        status = case.get("status", "NOT_RUN")
        if status == "PASS" and any(
            not isinstance(observed.get(key), (int, float)) for key in required
        ):
            status = "INCONCLUSIVE"
        timings.append({
            "case_id": case_id,
            "status": status,
            "source": f"rehearsal/providers/result.json#{provider_id}",
            "measured_seconds": {key: round(observed[key], 3) for key in required}
            if status == "PASS" else {},
            "instruction": instruction,
        })
    windows = []
    for group in ("V1", "V2", "V3"):
        group_bindings = [row for row in bindings if row.get("case_group") == group]
        windows.append(
            {
                "call": group,
                "max_connected_seconds": CALL_CONNECTED_LIMITS_SECONDS[group],
                "reservations": [row for row in reservations if row.get("case_group") == group],
                "bound_call_sids": [row.get("call_sid") for row in group_bindings],
                "timing_checks": [item for item in timings if item["case_id"].startswith(group)],
            }
        )
    return {
        "total_connected_limit_seconds": TOTAL_CONNECTED_LIMIT_SECONDS,
        "connected_seconds_used_total": _connected_seconds_used(suite),
        "phone_acceptance": "separate from autonomous timing evidence",
        "pending_disconnect_instruction": (
            "V2.5: desligar somente depois do recibo de consulta pendente e antes de 8 s; "
            "a barreira permanece fechada até a desconexão. Prova local: "
            "rehearsal/composed-contracts.xml; percepção no celular ainda necessária."
        ),
        "idle_instruction": (
            "Primeiro aviso comum em 8 s; responder logo depois, antes do segundo vencimento. "
            "O campo legado de 15 s não participa deste timer."
        ),
        "windows": windows,
    }


def _connected_seconds_used(
    suite: SuiteRun,
    *,
    exclude_call_sid: str | None = None,
    only_call_sid: str | None = None,
) -> float:
    provider_durations = _provider_durations_by_call(suite)
    per_call: dict[str, float] = {}
    for row in _raw_table_rows(suite, "call_bindings"):
        call_sid = str(row.get("call_sid") or "")
        if not call_sid:
            continue
        if str(row.get("case_group") or "").startswith("REHEARSAL:"):
            continue
        if exclude_call_sid is not None and call_sid == exclude_call_sid:
            continue
        if only_call_sid is not None and call_sid != only_call_sid:
            continue
        provider_duration = provider_durations.get(call_sid)
        per_call[call_sid] = (
            provider_duration
            if provider_duration is not None
            else _local_binding_duration_seconds(row)
        )
    return round(sum(per_call.values()), 3)


def _provider_durations_by_call(suite: SuiteRun) -> dict[str, float]:
    per_call: dict[str, float] = {}
    for row in _raw_table_rows(suite, "provider_status"):
        call_sid = str(row.get("call_sid") or "")
        if not call_sid:
            continue
        payload = row.get("payload_json")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        if not isinstance(payload, Mapping):
            payload = {}
        seconds = _extract_duration_seconds(payload)
        if seconds is not None:
            per_call[call_sid] = max(per_call.get(call_sid, 0.0), seconds)
    return per_call


def _extract_duration_seconds(payload: Mapping[str, Any]) -> float | None:
    for key in PROVIDER_DURATION_KEYS:
        if key not in payload:
            continue
        try:
            duration = float(payload[key])
        except (TypeError, ValueError):
            continue
        if duration >= 0:
            return duration
    return None


def _local_binding_duration_seconds(row: Mapping[str, Any]) -> float:
    stored = row.get("local_media_duration_seconds")
    if stored is not None:
        try:
            return max(0.0, float(stored))
        except (TypeError, ValueError):
            return 0.0
    end = row.get("local_media_ended_at")
    if end is None:
        end = row.get("closed_at")
    if end is None:
        return 0.0
    try:
        return max(0.0, float(end) - float(row.get("bound_at") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _validate_call_case_compatibility(suite: SuiteRun, call_sid: str, case_id: str) -> None:
    group = _case_group_for_case(case_id)
    if group is None:
        raise ValueError(f"unknown call-suite case_id: {case_id}")
    with sqlite3.connect(suite.db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT case_group FROM call_bindings WHERE call_sid = ?",
            (call_sid,),
        ).fetchone()
    if row is None:
        raise ValueError("call_sid is not bound to this suite run")
    if row["case_group"] != group:
        raise ValueError(f"case {case_id} belongs to {group}, not {row['case_group']}")


def _case_group_for_case(case_id: str) -> str | None:
    for case in CASES:
        if str(case["id"]) == case_id:
            return str(case["call"])
    return None


def _table_rows(suite: SuiteRun, table: str) -> list[dict[str, Any]]:
    with sqlite3.connect(suite.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [_redact(dict(row)) for row in conn.execute(f"SELECT * FROM {table}")]


def _raw_table_rows(suite: SuiteRun, table: str) -> list[dict[str, Any]]:
    with sqlite3.connect(suite.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(f"SELECT * FROM {table}")]


def _set_metadata(suite: SuiteRun, values: Mapping[str, str]) -> None:
    with sqlite3.connect(suite.db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            [(key, value) for key, value in values.items()],
        )


def _metadata_value(suite: SuiteRun, key: str) -> str | None:
    return _metadata_value_from_db(suite.db_path, key)


def _metadata_value_from_db(db_path: Path, key: str) -> str | None:
    try:
        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    value = str(row[0]).strip()
    return value or None


def _expected_llm_model_from_json(path: Path) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    contract = payload.get("configuration_contract")
    if not isinstance(contract, Mapping):
        return None
    value = contract.get("expected_llm_model")
    return _validate_expected_llm_model(value) if isinstance(value, str) and value.strip() else None


def _validate_expected_llm_model(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected_llm_model must be a nonempty string")
    return value.strip()


def _source_fingerprints(repo_root: Path) -> list[dict[str, Any]]:
    tracked = _git_lines(repo_root, "ls-files")
    modified = set(_git_lines(repo_root, "ls-files", "-m"))
    untracked = set(_git_lines(repo_root, "ls-files", "--others", "--exclude-standard"))
    interesting_prefixes = (
        "scripts/run_local.py",
        "scripts/make_call.py",
        "scripts/call_validation_suite.py",
        "scripts/manual_call_config.py",
        "scripts/record_manual_call_case.py",
        "src/voice_agent/",
        "tests/",
        "pyproject.toml",
        "uv.lock",
        "prompts/PROMPT_v4.md",
        "docs/testing/agent-validation-suite-v4.yaml",
    )
    selected = sorted(
        path
        for path in set(tracked) | untracked
        if path.startswith(interesting_prefixes)
        and "__pycache__" not in path
        and not path.endswith(".pyc")
    )
    results: list[dict[str, Any]] = []
    for rel in selected:
        path = repo_root / rel
        if path.is_file():
            item = _file_digest(path, repo_root=repo_root)
            item["git_state"] = (
                "untracked" if rel in untracked else "modified" if rel in modified else "tracked"
            )
            results.append(item)
    return results


def _call_test_catalog_snapshot(repo_root: Path, suite: SuiteRun | None) -> dict[str, Any]:
    expected_by_origin = _expected_capabilities_by_origin()
    expected_llm = set(expected_by_origin.get("llm", []))
    if suite is None:
        return {
            "scope_accepted": False,
            "tools": [],
            "llm_tools": [],
            "expected_by_origin": expected_by_origin,
            "internal_by_origin": {},
            "missing_llm_capabilities": sorted(expected_llm),
            "missing_capabilities": sorted(expected_llm),
            "error": "suite_run_required",
        }
    try:
        from voice_agent.tools import MCPToolsServer
        from voice_agent.tools.policy import build_runtime_context

        scope = CallTestScope(
            run_dir=suite.run_dir,
            run_id=suite.run_id,
            chain_id=suite.chain_id,
            binding_id="profile-binding",
            call_sid="profile-call",
            contact_id="profile-contact",
            contact_phone="<profile>",
        )
        context = build_runtime_context(call_test_scope=scope)
        server = MCPToolsServer(context=context)
        tools = server.list_tools(context)
        names = {str(tool.get("name")) for tool in tools}
        tool_snapshots = [
            {
                "name": tool.get("name"),
                "schema_sha256": _sha256_json(tool.get("parameters", {})),
                "required": tool.get("parameters", {}).get("required", []),
                "tier": tool.get("tier"),
            }
            for tool in tools
        ]
        return {
            "scope_accepted": True,
            "count": len(tools),
            "tools": tool_snapshots,
            "llm_tools": [tool for tool in tool_snapshots if str(tool.get("name")) in expected_llm],
            "expected_by_origin": expected_by_origin,
            "expected_capabilities": sorted(expected_llm),
            "internal_by_origin": {
                origin: sorted(names & set(expected))
                for origin, expected in expected_by_origin.items()
            },
            "missing_llm_capabilities": sorted(expected_llm - names),
            "missing_capabilities": sorted(expected_llm - names),
            "extra_tools": sorted(names - expected_llm),
        }
    except BaseException as exc:  # noqa: BLE001
        return {
            "scope_accepted": False,
            "count": 0,
            "tools": [],
            "llm_tools": [],
            "expected_by_origin": expected_by_origin,
            "internal_by_origin": {},
            "missing_llm_capabilities": sorted(expected_llm),
            "missing_capabilities": sorted(expected_llm),
            "error": type(exc).__name__,
        }


def _expected_capabilities_by_origin() -> dict[str, list[str]]:
    origins = {
        origin
        for spec in CAPABILITIES.values()
        for origin in spec.get("origins", [])
    }
    return {
        origin: sorted(
            name
            for name, spec in CAPABILITIES.items()
            if origin in spec.get("origins", [])
        )
        for origin in sorted(origins)
    }


def _settings_snapshot(settings: Any, *, repo_root: Path | None = None) -> dict[str, Any]:
    repo_root = (repo_root or Path.cwd()).resolve()
    preset_path = settings.runtime_profile_file
    if preset_path is not None and not preset_path.is_absolute():
        preset_path = repo_root / preset_path
    fields = {
        "custom_prompt_file": settings.custom_prompt_file,
        "openai_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "openai_api_key": settings.openai_api_key,
        "openai_max_output_tokens": settings.openai_max_output_tokens,
        "llm_thinking_enabled": settings.llm_thinking_enabled,
        "llm_service_tier": settings.llm_service_tier,
        "tts_provider": settings.tts_provider,
        "cartesia_api_key": settings.cartesia_api_key,
        "cartesia_voice_id": settings.cartesia_voice_id,
        "cartesia_tts_model": settings.cartesia_tts_model,
        "cartesia_stt_model": settings.cartesia_stt_model,
        "cartesia_stt_language": settings.cartesia_stt_language,
        "stt_ambiguous_ack_guard": settings.stt_ambiguous_ack_guard,
        "cartesia_stt_ttfs_p99_latency": settings.cartesia_stt_ttfs_p99_latency,
        "latency_correlated_turns": settings.latency_correlated_turns,
        "latency_parallel_startup": settings.latency_parallel_startup,
        "latency_playback_telemetry": settings.latency_playback_telemetry,
        "cartesia_sample_rate": settings.cartesia_sample_rate,
        "cartesia_text_aggregation_mode": settings.cartesia_text_aggregation_mode,
        "cartesia_max_buffer_delay_ms": settings.cartesia_max_buffer_delay_ms,
        "tts_trim_leading_silence": settings.tts_trim_leading_silence,
        "greeting_audio_enabled": settings.greeting_audio_enabled,
        "greeting_audio_clip": settings.greeting_audio_clip,
        "timezone": settings.timezone,
        "runtime_profile_id": settings.runtime_profile_id,
        "runtime_profile_file": (
            _file_digest(preset_path, repo_root=repo_root) if preset_path is not None else None
        ),
        "vad_threshold": settings.vad_threshold,
        "vad_min_silence_ms": settings.vad_min_silence_ms,
        "vad_min_volume": settings.vad_min_volume,
        "user_idle_timeout_seconds": settings.user_idle_timeout_seconds,
        "user_idle_warning_seconds": settings.user_idle_warning_seconds,
        "user_idle_max_warnings": settings.user_idle_max_warnings,
        "legacy_twilio_runtime_enabled": settings.legacy_twilio_runtime_enabled,
        "twilio_validate_signature": settings.twilio_validate_signature,
        "twilio_signature_bypass": settings.twilio_signature_bypass,
        "twilio_account_sid": settings.twilio_account_sid,
        "twilio_auth_token": settings.twilio_auth_token,
        "twilio_phone_number": settings.twilio_phone_number,
        "twilio_ws_path": settings.twilio_ws_path,
        "app_public_domain": settings.app_public_domain,
        "app_scheme_override": settings.app_scheme_override,
        "recording_enabled": settings.recording_enabled,
        "recording_path": settings.recording_path,
        "recording_format": settings.recording_format,
        "recording_sample_rate": settings.recording_sample_rate,
        "recording_include_bot_audio": settings.recording_include_bot_audio,
        "call_events_dir": settings.call_events_dir,
        "enable_latency_viz": settings.enable_latency_viz,
        "latency_metrics_jsonl": settings.latency_metrics_jsonl,
        "prefetch_timeout": settings.prefetch_timeout,
        "parallel_context_prefetch": settings.parallel_context_prefetch,
        "auto_save_call_summary": settings.auto_save_call_summary,
    }
    return {
        key: {
            "value": _safe_setting_value(key, value),
            "configured": bool(str(value).strip()) if isinstance(value, str) else value is not None,
            **({"source": _env_source_for("LLM_MODEL")} if key == "openai_model" else {}),
        }
        for key, value in fields.items()
    }


def _env_source_for(canonical_name: str) -> str:
    names = {
        "LLM_MODEL": ("LLM_MODEL", "OPENAI_MODEL"),
    }.get(canonical_name, (canonical_name,))
    for name in names:
        value = os.getenv(name)
        if value is not None:
            return f"env:{name}"
    return "default_or_dotenv"


def _safe_setting_value(key: str, value: Any) -> Any:
    if key.endswith("base_url") or key.endswith("_url"):
        return _safe_url_value(str(value or ""))
    if _is_phone_key(key):
        return _mask_phone(str(value or ""))
    if SECRET_KEY_RE.search(key):
        return "<configured>" if str(value or "").strip() else "<missing>"
    return value


def _safe_url_value(value: str) -> dict[str, Any]:
    if not value.strip():
        return {"configured": False}
    parsed = urlsplit(value)
    return {
        "configured": True,
        "scheme": parsed.scheme,
        "host": parsed.hostname or "",
        "port": parsed.port,
        "path": parsed.path or "",
        "fingerprint_sha256": hashlib.sha256(value.encode()).hexdigest(),
    }


def _runtime_snapshot(settings_snapshot: Mapping[str, Any]) -> dict[str, Any]:
    try:
        pipecat_version = importlib.metadata.version("pipecat-ai")
    except importlib.metadata.PackageNotFoundError:
        pipecat_version = "not-installed"
    return {
        "python_version": sys.version.split()[0],
        "pipecat_ai_version": pipecat_version,
        "legacy_twilio_runtime_enabled": settings_snapshot.get(
            "legacy_twilio_runtime_enabled", {}
        ).get("value"),
        "credentials": {
            "llm_api_key_configured": settings_snapshot.get("openai_api_key", {}).get("configured"),
            "cartesia_api_key_configured": settings_snapshot.get("cartesia_api_key", {}).get(
                "configured"
            ),
            "twilio_account_sid_configured": settings_snapshot.get(
                "twilio_account_sid", {}
            ).get("configured"),
            "twilio_auth_token_configured": settings_snapshot.get(
                "twilio_auth_token", {}
            ).get("configured"),
            "twilio_phone_number_configured": settings_snapshot.get(
                "twilio_phone_number", {}
            ).get("configured"),
        },
        "routes": {
            "public_domain": settings_snapshot.get("app_public_domain", {}).get("value"),
            "scheme_override": settings_snapshot.get("app_scheme_override", {}).get("value"),
            "twilio_ws_path": settings_snapshot.get("twilio_ws_path", {}).get("value"),
        },
        "recording": {
            "enabled": settings_snapshot.get("recording_enabled", {}).get("value"),
            "format": settings_snapshot.get("recording_format", {}).get("value"),
            "sample_rate": settings_snapshot.get("recording_sample_rate", {}).get("value"),
            "include_bot_audio": settings_snapshot.get("recording_include_bot_audio", {}).get(
                "value"
            ),
        },
    }


def _policy_snapshot(settings: Mapping[str, Any]) -> dict[str, Any]:
    from voice_agent.tools._execution import normalize_timeout_seconds

    raw_timeout = os.getenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "12")
    effective_timeouts = {
        name: normalize_timeout_seconds(raw_timeout, tool_name=name)
        for name in sorted(CAPABILITIES)
    }
    return {
        "crm_scope_exclusive_with_call_test_scope": True,
        "pass_requires_receipt": True,
        "demo_config_validator_used": False,
        "normal_catalog_approves_A4_0": False,
        "tool_results_preserve_role_tool": True,
        "cancel_on_interruption_false_tools": ["get_customer_facts", "get_pending_tasks"],
        "async_pipecat_tool_cancellation_disabled": True,
        "wait_duration_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
        "idle_policy": {
            "warning_seconds": settings.get("user_idle_warning_seconds", {}).get("value"),
            "max_warnings": settings.get("user_idle_max_warnings", {}).get("value"),
            "legacy_timeout_seconds": settings.get("user_idle_timeout_seconds", {}).get("value"),
            "legacy_timeout_effective": False,
        },
        "dispatcher_timeouts": {
            "default_seconds": 12,
            "control_tool_cap_seconds": 2,
            "effective_seconds_by_tool": effective_timeouts,
        },
    }


def _ready_for_calls_contract_blockers(profile: Mapping[str, Any]) -> list[str]:
    runtime = profile.get("runtime", {})
    credentials = runtime.get("credentials", {}) if isinstance(runtime, Mapping) else {}
    routes = runtime.get("routes", {}) if isinstance(runtime, Mapping) else {}
    recording = runtime.get("recording", {}) if isinstance(runtime, Mapping) else {}
    blockers: list[str] = []
    if runtime.get("legacy_twilio_runtime_enabled") is not True:
        blockers.append("legacy_twilio_runtime_disabled")
    for key in (
        "twilio_account_sid_configured",
        "twilio_auth_token_configured",
        "twilio_phone_number_configured",
    ):
        if credentials.get(key) is not True:
            blockers.append(key.replace("_configured", "_missing"))
    if not str(routes.get("public_domain") or "").strip():
        blockers.append("public_domain_missing")
    if recording.get("enabled") is not True:
        blockers.append("recording_disabled")
    return blockers


def _git_snapshot(repo_root: Path) -> dict[str, Any]:
    return {
        "head": _git_one(repo_root, "rev-parse", "--short", "HEAD"),
        "branch": _git_one(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git_lines(repo_root, "status", "--short")),
    }


def _git_one(repo_root: Path, *args: str) -> str:
    lines = _git_lines(repo_root, *args)
    return lines[0] if lines else ""


def _git_lines(repo_root: Path, *args: str) -> list[str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _file_digest(path: Path, *, repo_root: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    data = path.read_bytes()
    try:
        rel = str(path.resolve().relative_to(repo_root))
    except ValueError:
        rel = str(path)
    return {
        "path": rel,
        "exists": True,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_phone_key(key_str):
                redacted[key_str] = _mask_phone(str(item or ""))
            elif SECRET_KEY_RE.search(key_str):
                redacted[key_str] = "<redacted>"
            else:
                redacted[key_str] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return [_redact(item) for item in value]
    return value


def _is_phone_key(key: str) -> bool:
    normalized = key.lower()
    return normalized in {
        "phone",
        "phone_norm",
        "phone_e164",
        "to",
        "from",
        "caller",
        "callee",
        "contact_phone",
        "contact_phone_redacted",
        "expected_contact",
        "from_number",
        "to_number",
        "twilio_phone_number",
    } or normalized.endswith(("_phone", "_phone_number", "_phone_norm", "_phone_e164"))


def _mask_phone(value: str) -> str:
    if not value or not PHONE_EXACT_RE.fullmatch(value.strip()):
        return value
    digits = re.sub(r"\D", "", value)
    if len(digits) < 4:
        return "<phone>"
    return f"<phone:*{digits[-4:]}>"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        f"# Suite v4 report - {report['run_id']}",
        "",
        f"- READY_FOR_CALLS: {report['ready_for_calls']}",
        f"- COMPLETE: {report['complete']}",
        f"- Gates PASS: {report['summary']['gates_passed']}/8",
        f"- Phone cases PASS: {report['summary']['cases_passed']}/22",
        "",
        "## Gates",
        "",
    ]
    for gate in report["gates"]:
        lines.append(f"- {gate['id']}: {gate['status']}")
    lines.extend(["", "## Phone Cases", ""])
    for case in report["phone_cases"]:
        lines.append(f"- {case['id']}: {case['status']}")
    lines.extend(["", "## Evidence Rule", ""])
    lines.append("PASS is accepted only from stored receipts. Missing evidence remains NOT_RUN.")
    return "\n".join(lines) + "\n"


def _participant_card_markdown(report: Mapping[str, Any]) -> str:
    card = report["participant_card"]
    lines = [
        f"# Cartão da rodada {report['run_id']}",
        "",
        f"READY_FOR_CALLS: **{report['ready_for_calls']}**. "
        "Só iniciar depois de todos os gates aprovados e com o participante disponível.",
        "",
        "Três tentativas; alvo total 8min30s; teto conectado 11min. "
        "V1: alvo 2min30s/teto 3min15s; V2: 3min/4min; V3: 3min/3min45s.",
        "",
        "Roteiro: `docs/guides/LIVE_CALL_TEST_CARD.md`. "
        "As janelas abaixo só são preenchidas quando medidas em caso aprovado "
        "com os provedores selecionados. Não aprovam percepção no celular.",
        "",
        "| Caso | Ensaio | Medidas (segundos) | Orientação |",
        "| --- | --- | --- | --- |",
    ]
    for window in card["windows"]:
        for item in window["timing_checks"]:
            measured = "; ".join(
                f"{key}={value}" for key, value in item["measured_seconds"].items()
            ) or "Sem janela medida"
            lines.append(
                f"| {item['case_id']} | {item['status']} | {measured} | {item['instruction']} |"
            )
    lines.extend([
        "", card["pending_disconnect_instruction"], "", card["idle_instruction"], "",
        "Vinte segundos sem áudio útil encerram uma etapa normal; respeitar as esperas "
        "intencionais e o teto da chamada. Não repetir a criação após retorno incerto.",
        "", "## Casos e aceite telefônico", "",
    ])
    for case in report["phone_cases"]:
        lines.append(f"- {case['id']} — {case['status']}: {case['title']}.")
    return "\n".join(lines) + "\n"


def _run_readme(manifest: Mapping[str, Any]) -> str:
    return (
        f"# Suite v4 run {manifest['run_id']}\n\n"
        "This directory is an isolated call-validation run. "
        "`call-suite.sqlite3` is the authority for reservations, bindings, arms and receipts.\n\n"
        "Initial phone cases are NOT_RUN. READY_FOR_CALLS is true only when A4.0-A4.7 "
        "all have receipt-backed PASS statuses.\n"
    )


def _default_run_dir(repo_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("suite-v4-%Y%m%dT%H%M%S%fZ")
    return repo_root / "logs" / "call-validation" / stamp


def _known_case_id(case_id: str) -> bool:
    return case_id in {str(case["id"]) for case in CASES}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
