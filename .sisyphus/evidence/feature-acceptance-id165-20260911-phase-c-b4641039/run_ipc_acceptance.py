#!/usr/bin/env python3
"""Phase B public-API acceptance runner for feature 165 filesystem IPC.

This runner intentionally exercises public IPCWorker APIs only for acceptance
claims: send_command, run_loop, read_response_receipts, ack_response, and the
legacy poll_responses compatibility surface. Unit-level crash hooks cover exact
internal fault-injection windows; this acceptance runner covers real subprocess
crashes at public process boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from triple_hybrid_rag.infrastructure.ipc import IPCWorker

CAPABILITY_ID = "file_based_ipc_for_workers"
VERSION = "feature-acceptance/v1"
DEFAULT_TENANT_A = "resume-a-resume-51d768ac8845"
DEFAULT_TENANT_B = "resume-b-resume-51d768ac8845"
TENANT_A = os.environ.get("THR_ACCEPTANCE_TENANT_A", DEFAULT_TENANT_A)
TENANT_B = os.environ.get("THR_ACCEPTANCE_TENANT_B", DEFAULT_TENANT_B)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return data


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _response_for(cmd: dict[str, Any], expected_tenant: str) -> dict[str, Any]:
    if cmd.get("tenant_id") != expected_tenant:
        return {
            "status": "error",
            "error": "tenant_mismatch",
            "tenant_id": cmd.get("tenant_id"),
            "request_id": cmd.get("request_id"),
        }
    if cmd.get("action") != "echo":
        return {
            "status": "error",
            "error": "unsupported_action",
            "tenant_id": expected_tenant,
            "request_id": cmd.get("request_id"),
        }
    return {
        "status": "ok",
        "tenant_id": expected_tenant,
        "request_id": cmd.get("request_id"),
        "payload": cmd.get("payload"),
        "payload_hash": _sha256(cmd.get("payload")),
    }


def _assert_all_pass(testcase: str, checks: list[dict[str, Any]]) -> None:
    failed = [check for check in checks if check.get("pass") is not True]
    if failed:
        raise AssertionError(f"Acceptance case {testcase} has failing checks: {failed}")


def _write_artifact(
    *,
    output: Path,
    testcase: str,
    command: str,
    binding: dict[str, Any],
    checks: list[dict[str, Any]],
    observations: dict[str, Any],
) -> None:
    _assert_all_pass(testcase, checks)
    _write_json(
        output,
        {
            "version": VERSION,
            "testcase": testcase,
            "command": command,
            "result": "pass",
            "execution_returncode": 0,
            "checks": checks,
            "context": {
                "capability_id": CAPABILITY_ID,
                "command": command,
                "eval_gate_binding": binding,
                "publication_status": "draft_not_published_pending_root_freeze",
            },
            "observations": observations,
        },
    )


def worker_child_main(
    commands: Path,
    responses: Path,
    processed: Path,
    expected_tenant: str,
    expected_count: int,
    *,
    max_runtime: float,
) -> int:
    import threading

    worker = IPCWorker()
    seen: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    stop_event = threading.Event()
    if max_runtime > 0:
        timer = threading.Timer(max_runtime, stop_event.set)
        timer.daemon = True
        timer.start()

    def handler(cmd: dict[str, Any]) -> dict[str, Any]:
        seen.append(cmd)
        response = _response_for(cmd, expected_tenant)
        if len(seen) >= expected_count:
            events.append(
                {
                    "event": "handler_set_stop_event_before_return",
                    "seen_count": len(seen),
                    "request_id": cmd.get("request_id"),
                    "monotonic_ns": time.monotonic_ns(),
                }
            )
            stop_event.set()
        return response

    observations: dict[str, Any] = {
        "used_public_run_loop": True,
        "expected_count": expected_count,
        "max_runtime": max_runtime,
        "seen": seen,
        "events": events,
    }
    try:
        worker.run_loop(commands, responses, handler, poll_interval=0.02, stop_event=stop_event)
        response_files = sorted(responses.glob("resp_*.json"))
        observations.update(
            {
                "run_loop_returned": True,
                "stop_event_is_set_after_return": stop_event.is_set(),
                "response_files_after_run_loop_return": [path.name for path in response_files],
                "response_payloads_after_run_loop_return": [
                    json.loads(path.read_text(encoding="utf-8")) for path in response_files
                ],
                "remaining_command_files_after_run_loop_return": [
                    path.name for path in commands.glob("cmd_*.json")
                ],
                "tmp_files_after_run_loop_return": [
                    path.name for path in commands.parent.glob("**/*.tmp")
                ],
            }
        )
    finally:
        _write_json(processed, observations)
    return 0 if len(seen) == expected_count else 3


def crash_after_handler_entry_child_main(
    commands: Path, responses: Path, processed: Path, expected_tenant: str
) -> int:
    worker = IPCWorker()

    def handler(cmd: dict[str, Any]) -> dict[str, Any]:
        _write_json(
            processed,
            {
                "used_public_run_loop": True,
                "forced_exit_before_response_persistence": True,
                "events": [
                    {
                        "event": "handler_entered_before_forced_process_exit",
                        "tenant_id": cmd.get("tenant_id"),
                        "request_id": cmd.get("request_id"),
                        "expected_tenant": expected_tenant,
                        "monotonic_ns": time.monotonic_ns(),
                    }
                ],
                "seen": [cmd],
                "response_files_at_handler_entry": [
                    path.name for path in responses.glob("resp_*.json")
                ],
            },
        )
        os._exit(97)

    worker.run_loop(commands, responses, handler, poll_interval=0.02)
    return 4


def consumer_read_then_die_child_main(responses: Path, processed: Path) -> int:
    worker = IPCWorker()
    receipts = worker.read_response_receipts(responses, timeout=2.0)
    _write_json(
        processed,
        {
            "used_public_read_response_receipts": True,
            "receipts": receipts,
            "forced_exit_before_ack": True,
            "monotonic_ns": time.monotonic_ns(),
        },
    )
    os._exit(98)


def _run_child(
    commands: Path,
    responses: Path,
    processed: Path,
    tenant: str,
    *,
    expected_count: int = 1,
    max_runtime: float = 0.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-child",
            "--commands",
            str(commands),
            "--responses",
            str(responses),
            "--processed-log",
            str(processed),
            "--expected-tenant",
            tenant,
            "--expected-count",
            str(expected_count),
            "--max-runtime",
            str(max_runtime),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=max(10, max_runtime + 3),
    )


def _run_crash_child(
    commands: Path, responses: Path, processed: Path, tenant: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--crash-after-handler-entry-child",
            "--commands",
            str(commands),
            "--responses",
            str(responses),
            "--processed-log",
            str(processed),
            "--expected-tenant",
            tenant,
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
    )


def _run_consumer_crash_child(
    responses: Path, processed: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--consumer-read-then-die-child",
            "--responses",
            str(responses),
            "--processed-log",
            str(processed),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
    )


def _valid_input() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    request = {
        "tenant_id": TENANT_A,
        "request_id": "valid-001",
        "action": "echo",
        "payload": {"message": "hello", "sequence": [1, 2, 3]},
    }
    with tempfile.TemporaryDirectory(prefix="thr-ipc-valid-") as temp:
        root = Path(temp)
        commands = root / TENANT_A / "commands"
        responses = root / TENANT_A / "responses"
        processed = root / TENANT_A / "processed.json"
        worker = IPCWorker()
        command_path = worker.send_command(commands, request)
        complete_command_before_worker = json.loads(command_path.read_text(encoding="utf-8"))
        tmp_files_before_worker = sorted(path.name for path in commands.glob("*.tmp"))
        child = _run_child(commands, responses, processed, TENANT_A)
        child_log = _load_json(processed)
        receipts = worker.read_response_receipts(responses, timeout=2.0)
        ack_path = worker.ack_response(responses, receipts[0]["receipt_id"]) if receipts else None
        after_ack = worker.read_response_receipts(responses, timeout=0.2)
        response = receipts[0]["response"] if receipts else {}
        checks = [
            {
                "name": "complete_json_command_and_no_temp_residue_observed",
                "pass": complete_command_before_worker == request and tmp_files_before_worker == [],
            },
            {"name": "fresh_worker_process_completed", "pass": child.returncode == 0},
            {"name": "child_used_public_run_loop", "pass": child_log.get("used_public_run_loop") is True},
            {
                "name": "handler_stop_event_set_before_return",
                "pass": any(
                    event.get("event") == "handler_set_stop_event_before_return"
                    for event in child_log.get("events", [])
                ),
            },
            {
                "name": "response_written_before_run_loop_exit",
                "pass": len(child_log.get("response_files_after_run_loop_return", [])) == 1
                and child_log["response_payloads_after_run_loop_return"][0].get("request_id")
                == request["request_id"]
                and child_log.get("stop_event_is_set_after_return") is True,
            },
            {"name": "single_durable_receipt_read", "pass": len(receipts) == 1},
            {
                "name": "response_payload_matches_request",
                "pass": response.get("payload_hash") == _sha256(request["payload"])
                and response.get("request_id") == request["request_id"],
            },
            {"name": "ack_marker_persisted", "pass": ack_path is not None and ack_path.exists()},
            {"name": "no_receipt_redelivery_after_ack", "pass": after_ack == []},
        ]
        return checks, {
            "worker_process_returncode": child.returncode,
            "worker_stderr_tail": child.stderr[-500:],
            "command_file_consumed_by_run_loop": not command_path.exists(),
            "child_log": child_log,
            "receipt_count": len(receipts),
            "receipt": receipts[0] if receipts else {},
            "ack_path_name": ack_path.name if ack_path else None,
            "after_ack_receipts": after_ack,
        }


def _invalid_input() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    worker = IPCWorker()
    with tempfile.TemporaryDirectory(prefix="thr-ipc-invalid-") as temp:
        root = Path(temp)
        commands = root / "malformed" / "commands"
        responses = root / "malformed" / "responses"
        commands.mkdir(parents=True, exist_ok=True)
        responses.mkdir(parents=True, exist_ok=True)
        malformed = commands / "cmd_malformed.json"
        malformed.write_text("{not json", encoding="utf-8")
        child = _run_child(commands, responses, root / "malformed" / "processed.json", TENANT_A, expected_count=0, max_runtime=0.4)
        malformed_receipts = worker.read_response_receipts(responses, timeout=1.0)
        malformed_response = malformed_receipts[0]["response"] if malformed_receipts else {}
        if malformed_receipts:
            worker.ack_response(responses, malformed_receipts[0]["receipt_id"])

        traversal_like_request_id = "../../escape/dup"
        duplicate_payload = {
            "tenant_id": TENANT_A,
            "request_id": traversal_like_request_id,
            "action": "echo",
        }
        first_path = worker.send_command(commands, duplicate_payload)
        second_path = worker.send_command(commands, duplicate_payload)

        unsupported_commands = root / "unsupported" / "commands"
        unsupported_responses = root / "unsupported" / "responses"
        unsupported_processed = root / "unsupported" / "processed.json"
        worker.send_command(
            unsupported_commands,
            {"tenant_id": TENANT_A, "request_id": "unsupported", "action": "unknown"},
        )
        unsupported_child = _run_child(unsupported_commands, unsupported_responses, unsupported_processed, TENANT_A)
        unsupported_log = _load_json(unsupported_processed)
        unsupported_receipts = worker.read_response_receipts(unsupported_responses, timeout=2.0)
        unsupported_response = unsupported_receipts[0]["response"] if unsupported_receipts else {}
        if unsupported_receipts:
            worker.ack_response(unsupported_responses, unsupported_receipts[0]["receipt_id"])

        unsafe_response = responses / "resp_bad.name.json"
        unsafe_response.write_text(json.dumps({"status": "unsafe"}), encoding="utf-8")
        unsafe_receipts = worker.read_response_receipts(responses, timeout=0.2)

        unknown_ack_error = ""
        try:
            worker.ack_response(responses, "missing")
        except FileNotFoundError as exc:
            unknown_ack_error = type(exc).__name__

        unsafe_ack_errors = []
        for receipt_id in ("", "../x", "a.b", "with/slash"):
            try:
                worker.ack_response(responses, receipt_id)
            except ValueError as exc:
                unsafe_ack_errors.append(type(exc).__name__)

        checks = [
            {
                "name": "malformed_command_generates_error_response",
                "pass": len(malformed_receipts) == 1
                and malformed_response.get("status") == "error"
                and malformed_response.get("error") == "invalid_command_json"
                and malformed_response.get("outcome") == "failed",
            },
            {"name": "malformed_command_did_not_call_handler", "pass": child.returncode == 0},
            {
                "name": "duplicate_payload_gets_distinct_files",
                "pass": first_path.name != second_path.name and first_path.exists() and second_path.exists(),
            },
            {
                "name": "generated_filenames_do_not_accept_request_path",
                "pass": "escape" not in first_path.name
                and "dup" not in first_path.name
                and "escape" not in second_path.name
                and "dup" not in second_path.name
                and first_path.parent == commands
                and second_path.parent == commands,
            },
            {
                "name": "unsupported_action_response_is_durable_receipt",
                "pass": unsupported_child.returncode == 0
                and unsupported_log.get("used_public_run_loop") is True
                and unsupported_response.get("status") == "error"
                and unsupported_response.get("error") == "unsupported_action",
            },
            {"name": "unknown_safe_ack_rejected", "pass": unknown_ack_error == "FileNotFoundError"},
            {"name": "unsafe_ack_ids_rejected", "pass": unsafe_ack_errors == ["ValueError"] * 4},
            {"name": "unsafe_response_filename_not_receipted", "pass": unsafe_receipts == []},
        ]
        return checks, {
            "malformed_response": malformed_response,
            "duplicate_command_files": sorted([first_path.name, second_path.name]),
            "public_path_surface": "send_command generates UUID filenames; caller request_id is payload only and is not used as a filesystem path",
            "traversal_like_request_id": traversal_like_request_id,
            "unsupported_child_log": unsupported_log,
            "unsupported_response": unsupported_response,
            "unknown_ack_error": unknown_ack_error,
            "unsafe_ack_errors": unsafe_ack_errors,
            "unsafe_receipts": unsafe_receipts,
        }


def _tenant_a_b() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-tenant-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        dirs = {
            TENANT_A: (root / TENANT_A / "commands", root / TENANT_A / "responses", root / TENANT_A / "processed.json"),
            TENANT_B: (root / TENANT_B / "commands", root / TENANT_B / "responses", root / TENANT_B / "processed.json"),
        }
        payload_a = {"tenant_id": TENANT_A, "request_id": "tenant-a", "action": "echo", "payload": {"tenant": "A"}}
        payload_b = {"tenant_id": TENANT_B, "request_id": "tenant-b", "action": "echo", "payload": {"tenant": "B"}}
        path_a = worker.send_command(dirs[TENANT_A][0], payload_a)
        path_b = worker.send_command(dirs[TENANT_B][0], payload_b)
        child_a = _run_child(*dirs[TENANT_A], TENANT_A)
        child_b = _run_child(*dirs[TENANT_B], TENANT_B)
        log_a = _load_json(dirs[TENANT_A][2])
        log_b = _load_json(dirs[TENANT_B][2])
        receipts_a = worker.read_response_receipts(dirs[TENANT_A][1], timeout=2.0)
        receipts_b = worker.read_response_receipts(dirs[TENANT_B][1], timeout=2.0)
        response_a = receipts_a[0]["response"] if receipts_a else {}
        response_b = receipts_b[0]["response"] if receipts_b else {}
        if receipts_a:
            worker.ack_response(dirs[TENANT_A][1], receipts_a[0]["receipt_id"])
        if receipts_b:
            worker.ack_response(dirs[TENANT_B][1], receipts_b[0]["receipt_id"])
        cross_reads = {
            "tenant_a_response_dir_after_ack": worker.read_response_receipts(dirs[TENANT_A][1], timeout=0.2),
            "tenant_b_response_dir_after_ack": worker.read_response_receipts(dirs[TENANT_B][1], timeout=0.2),
        }
        checks = [
            {"name": "tenant_a_command_in_tenant_a_dir", "pass": path_a.parent == dirs[TENANT_A][0] and TENANT_A in path_a.parts},
            {"name": "tenant_b_command_in_tenant_b_dir", "pass": path_b.parent == dirs[TENANT_B][0] and TENANT_B in path_b.parts},
            {"name": "fresh_worker_processes_completed", "pass": child_a.returncode == 0 and child_b.returncode == 0},
            {"name": "tenant_a_child_used_public_run_loop", "pass": log_a.get("used_public_run_loop") is True},
            {"name": "tenant_b_child_used_public_run_loop", "pass": log_b.get("used_public_run_loop") is True},
            {"name": "tenant_a_response_isolated", "pass": response_a.get("tenant_id") == TENANT_A and response_a.get("payload", {}).get("tenant") == "A"},
            {"name": "tenant_b_response_isolated", "pass": response_b.get("tenant_id") == TENANT_B and response_b.get("payload", {}).get("tenant") == "B"},
            {"name": "no_cross_tenant_response_mix", "pass": response_a.get("request_id") != response_b.get("request_id") and response_a.get("payload") != response_b.get("payload")},
            {"name": "both_tenant_receipts_acknowledged", "pass": cross_reads["tenant_a_response_dir_after_ack"] == [] and cross_reads["tenant_b_response_dir_after_ack"] == []},
        ]
        return checks, {
            "tenant_a_response": response_a,
            "tenant_b_response": response_b,
            "tenant_a_worker_returncode": child_a.returncode,
            "tenant_b_worker_returncode": child_b.returncode,
            "tenant_a_child_log": log_a,
            "tenant_b_child_log": log_b,
            "post_ack_reads": cross_reads,
            "isolation_model": "caller supplies separate tenant-scoped command/response directories; this is not tenant membership authorization or database RLS coverage",
        }


def _durable_restart() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-restart-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / "commands"
        responses = root / "responses"
        processed = root / "processed.json"
        request = {"tenant_id": TENANT_A, "request_id": "durable-restart-001", "action": "echo", "payload": {"restart": True}}
        command_path = worker.send_command(commands, request)
        child = _run_child(commands, responses, processed, TENANT_A)
        child_log = _load_json(processed)
        receipts = worker.read_response_receipts(responses, timeout=2.0)
        ack_path = worker.ack_response(responses, receipts[0]["receipt_id"]) if receipts else None
        restart_processed = root / "restart-processed.json"
        restart_child = _run_child(commands, responses, restart_processed, TENANT_A, expected_count=0, max_runtime=0.4)
        restart_log = _load_json(restart_processed)
        after_restart_receipts = worker.read_response_receipts(responses, timeout=0.2)
        checks = [
            {"name": "initial_worker_completed", "pass": child.returncode == 0},
            {"name": "initial_worker_used_public_run_loop", "pass": child_log.get("used_public_run_loop") is True},
            {"name": "durable_receipt_returned", "pass": len(receipts) == 1 and receipts[0]["response"].get("request_id") == request["request_id"]},
            {"name": "receipt_acknowledged_before_restart", "pass": ack_path is not None and ack_path.exists()},
            {"name": "restart_worker_used_public_run_loop", "pass": restart_child.returncode == 0 and restart_log.get("used_public_run_loop") is True},
            {"name": "restart_did_not_reinvoke_handler", "pass": restart_log.get("seen") == []},
            {"name": "ack_blocks_redelivery_after_restart", "pass": after_restart_receipts == []},
            {"name": "command_and_temp_files_clean_after_restart", "pass": not command_path.exists() and list(root.glob("**/*.tmp")) == []},
        ]
        return checks, {
            "initial_child_log": child_log,
            "restart_child_log": restart_log,
            "receipt": receipts[0] if receipts else {},
            "ack_path_name": ack_path.name if ack_path else None,
            "after_restart_receipts": after_restart_receipts,
        }


def _consumer_crash_before_ack() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-consumer-crash-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / "commands"
        responses = root / "responses"
        processed = root / "processed.json"
        consumer_log_path = root / "consumer-read-before-crash.json"
        request = {"tenant_id": TENANT_A, "request_id": "consumer-crash-before-ack-001", "action": "echo", "payload": {"durable_receipt": True}}
        worker.send_command(commands, request)
        child = _run_child(commands, responses, processed, TENANT_A)
        child_log = _load_json(processed)
        consumer = _run_consumer_crash_child(responses, consumer_log_path)
        consumer_log = _load_json(consumer_log_path)
        receipts_after_crash = worker.read_response_receipts(responses, timeout=0.2)
        ack_path = worker.ack_response(responses, receipts_after_crash[0]["receipt_id"]) if receipts_after_crash else None
        after_ack = worker.read_response_receipts(responses, timeout=0.2)
        checks = [
            {"name": "producer_worker_completed", "pass": child.returncode == 0 and child_log.get("used_public_run_loop") is True},
            {"name": "consumer_process_died_after_public_receipt_read_before_ack", "pass": consumer.returncode == 98 and consumer_log.get("used_public_read_response_receipts") is True and consumer_log.get("forced_exit_before_ack") is True},
            {"name": "same_receipt_survives_consumer_death", "pass": len(receipts_after_crash) == 1 and consumer_log.get("receipts") == receipts_after_crash},
            {"name": "receipt_can_be_acknowledged_after_consumer_restart", "pass": ack_path is not None and ack_path.exists()},
            {"name": "no_redelivery_after_ack", "pass": after_ack == []},
        ]
        return checks, {
            "worker_log": child_log,
            "consumer_crash_returncode": consumer.returncode,
            "consumer_crash_log": consumer_log,
            "receipts_after_crash": receipts_after_crash,
            "ack_path_name": ack_path.name if ack_path else None,
            "after_ack_receipts": after_ack,
            "delivery_scope": "durable receipt survives consumer death before ack; no arbitrary exactly-once side-effect claim is made",
        }


def _ack_marker_survives_stale_receipt() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-ack-marker-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / "commands"
        responses = root / "responses"
        processed = root / "processed.json"
        request = {"tenant_id": TENANT_A, "request_id": "ack-marker-stale-receipt-001", "action": "echo", "payload": {"ack_marker_precedes_cleanup": True}}
        worker.send_command(commands, request)
        child = _run_child(commands, responses, processed, TENANT_A)
        child_log = _load_json(processed)
        receipts = worker.read_response_receipts(responses, timeout=2.0)
        receipt = receipts[0] if receipts else {}
        receipt_id = str(receipt.get("receipt_id") or "")
        receipt_path = responses / ".receipts" / f"receipt_{receipt_id}.json"
        response_path = responses / f"resp_{receipt_id}.json"
        ack_path = worker.ack_response(responses, receipt_id) if receipt_id else None

        # Model the exact filesystem residue left by a consumer crash after the
        # durable ack marker was written but before stale receipt/response cleanup.
        if receipt_id:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(receipt_path, {"receipt_id": receipt_id, "response": receipt.get("response", {}), "received_at": time.time()})
            _write_json(response_path, receipt.get("response", {}))
        residue_recreated = receipt_path.exists() and response_path.exists()

        redelivery_after_ack_marker = worker.read_response_receipts(responses, timeout=0.2)
        checks = [
            {"name": "producer_worker_completed", "pass": child.returncode == 0 and child_log.get("used_public_run_loop") is True},
            {"name": "durable_receipt_read_before_ack", "pass": len(receipts) == 1 and receipt.get("response", {}).get("request_id") == request["request_id"]},
            {"name": "ack_marker_persisted", "pass": ack_path is not None and ack_path.exists()},
            {"name": "stale_receipt_and_response_recreated_to_model_after_ack_before_unlink_crash", "pass": residue_recreated},
            {"name": "ack_marker_blocks_stale_receipt_redelivery", "pass": redelivery_after_ack_marker == []},
            {"name": "stale_receipt_and_response_cleaned_after_ack_marker", "pass": not receipt_path.exists() and not response_path.exists()},
        ]
        return checks, {
            "worker_log": child_log,
            "initial_receipt": receipt,
            "ack_path_name": ack_path.name if ack_path else None,
            "modeled_crash_window": "ack marker persisted while stale receipt/response files remain, matching after-ack-before-unlink residue",
            "residue_recreated_before_read": residue_recreated,
            "redelivery_after_ack_marker": redelivery_after_ack_marker,
            "receipt_path_exists_after_read": receipt_path.exists(),
            "response_path_exists_after_read": response_path.exists(),
            "delivery_scope": "ack marker takes precedence over stale durable receipt residue; this does not claim arbitrary exactly-once side effects",
        }


def _abrupt_crash_before_response() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-crash-window-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / "commands"
        responses = root / "responses"
        crash_log = root / "crash-handler-entry.json"
        restart_log_path = root / "restart-processed.json"
        request = {"tenant_id": TENANT_A, "request_id": "crash-before-response-001", "action": "echo", "payload": {"crash_window": "after_handler_entry_before_response_persistence"}}
        command_path = worker.send_command(commands, request)
        crash_child = _run_crash_child(commands, responses, crash_log, TENANT_A)
        crash_observations = _load_json(crash_log)
        responses_after_crash = sorted(path.name for path in responses.glob("resp_*.json"))
        restart_child = _run_child(commands, responses, restart_log_path, TENANT_A, expected_count=0, max_runtime=0.4)
        restart_observations = _load_json(restart_log_path)
        receipts_after_restart = worker.read_response_receipts(responses, timeout=0.2)
        recovered_response = receipts_after_restart[0]["response"] if receipts_after_restart else {}
        if receipts_after_restart:
            worker.ack_response(responses, receipts_after_restart[0]["receipt_id"])
        handler_repeated_after_restart = len(restart_observations.get("seen", [])) > 0
        if not handler_repeated_after_restart and recovered_response.get("status") == "error" and recovered_response.get("outcome") == "indeterminate":
            outcome = "indeterminate_response_after_restart_no_handler_repeat"
        elif not handler_repeated_after_restart and not receipts_after_restart:
            outcome = "no_response_after_restart_no_handler_repeat"
        else:
            outcome = "unclassified_or_replayed"
        checks = [
            {"name": "fresh_child_used_public_run_loop_until_forced_exit", "pass": crash_child.returncode == 97 and crash_observations.get("used_public_run_loop") is True},
            {"name": "handler_entry_observed_before_response_persistence", "pass": crash_observations.get("forced_exit_before_response_persistence") is True and crash_observations.get("events", [{}])[0].get("event") == "handler_entered_before_forced_process_exit" and crash_observations.get("response_files_at_handler_entry") == []},
            {"name": "no_response_file_after_abrupt_crash", "pass": responses_after_crash == []},
            {"name": "fresh_restart_worker_used_public_run_loop", "pass": restart_child.returncode == 0 and restart_observations.get("used_public_run_loop") is True},
            {"name": "restart_did_not_reinvoke_handler_after_handler_entry_crash", "pass": handler_repeated_after_restart is False},
            {"name": "restart_outcome_explicitly_classified", "pass": outcome in {"indeterminate_response_after_restart_no_handler_repeat", "no_response_after_restart_no_handler_repeat"}},
            {"name": "no_temp_residue_after_fault_injection", "pass": list(root.glob("**/*.tmp")) == []},
        ]
        return checks, {
            "fault_injection": "subprocess os._exit(97) from public run_loop handler after handler entry and before handler returns",
            "command_file_before_crash": command_path.name,
            "crash_child_returncode": crash_child.returncode,
            "crash_child_log": crash_observations,
            "responses_after_crash": responses_after_crash,
            "restart_child_returncode": restart_child.returncode,
            "restart_child_log": restart_observations,
            "receipts_after_restart": receipts_after_restart,
            "outcome": outcome,
            "acceptance_effect_limit": "This case proves no handler retry after handler-entry crash; side effects begun by the handler remain indeterminate and exactly-once side effects are not claimed.",
        }


def _legacy_poll_non_durable() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-legacy-poll-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / "commands"
        responses = root / "responses"
        processed = root / "processed.json"
        request = {"tenant_id": TENANT_A, "request_id": "legacy-poll-001", "action": "echo", "payload": {"legacy_poll": True}}
        worker.send_command(commands, request)
        child = _run_child(commands, responses, processed, TENANT_A)
        first_poll = worker.poll_responses(responses, timeout=2.0)
        second_poll = worker.poll_responses(responses, timeout=0.2)
        durable_after_poll = worker.read_response_receipts(responses, timeout=0.2)
        checks = [
            {"name": "legacy_poll_public_api_still_reads_response", "pass": child.returncode == 0 and len(first_poll) == 1 and first_poll[0].get("request_id") == request["request_id"]},
            {"name": "legacy_poll_destructively_consumes_response", "pass": second_poll == [] and durable_after_poll == []},
        ]
        return checks, {
            "first_poll": first_poll,
            "second_poll": second_poll,
            "durable_receipts_after_poll": durable_after_poll,
            "delivery_scope": "poll_responses is backward-compatible but non-durable; consumer crash after poll can lose the response",
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("valid_input", "invalid_input", "tenant_a_b", "durable_restart", "consumer_crash_before_ack", "ack_marker_survives_stale_receipt", "abrupt_crash_before_response", "legacy_poll_non_durable"))
    parser.add_argument("--artifact-output", type=Path)
    parser.add_argument("--binding-json", type=Path)
    parser.add_argument("--command", default="")
    parser.add_argument("--worker-child", action="store_true")
    parser.add_argument("--crash-after-handler-entry-child", action="store_true")
    parser.add_argument("--consumer-read-then-die-child", action="store_true")
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--processed-log", type=Path)
    parser.add_argument("--expected-tenant", default="")
    parser.add_argument("--expected-count", type=int, default=1)
    parser.add_argument("--max-runtime", type=float, default=0.0)
    args = parser.parse_args()
    if args.worker_child:
        return worker_child_main(args.commands, args.responses, args.processed_log, args.expected_tenant, args.expected_count, max_runtime=args.max_runtime)
    if args.crash_after_handler_entry_child:
        return crash_after_handler_entry_child_main(args.commands, args.responses, args.processed_log, args.expected_tenant)
    if args.consumer_read_then_die_child:
        return consumer_read_then_die_child_main(args.responses, args.processed_log)
    if args.case is None or args.artifact_output is None or args.binding_json is None:
        parser.error("--case, --artifact-output and --binding-json are required")
    binding = _load_json(args.binding_json)
    cases = {
        "valid_input": _valid_input,
        "invalid_input": _invalid_input,
        "tenant_a_b": _tenant_a_b,
        "durable_restart": _durable_restart,
        "consumer_crash_before_ack": _consumer_crash_before_ack,
        "ack_marker_survives_stale_receipt": _ack_marker_survives_stale_receipt,
        "abrupt_crash_before_response": _abrupt_crash_before_response,
        "legacy_poll_non_durable": _legacy_poll_non_durable,
    }
    checks, observations = cases[args.case]()
    command = args.command.strip() or os.environ.get("THR_ACCEPTANCE_COMMAND", "").strip()
    if not command:
        command = " ".join(sys.argv)
    _write_artifact(output=args.artifact_output, testcase=f"id165::{args.case}", command=command, binding=binding, checks=checks, observations=observations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
