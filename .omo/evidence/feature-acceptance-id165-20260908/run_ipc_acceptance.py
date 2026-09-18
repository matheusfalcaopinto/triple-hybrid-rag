#!/usr/bin/env python3
"""Trusted local acceptance runner for feature 165 file_based_ipc_for_workers.

This runner exercises the production IPCWorker implementation through real
filesystem command/response directories and, for successful exchanges, a fresh
Python worker process.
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


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return data


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _write_artifact(
    *,
    output: Path,
    testcase: str,
    command: str,
    binding: dict[str, Any],
    checks: list[dict[str, Any]],
    observations: dict[str, Any],
) -> None:
    if not checks or any(check.get("pass") is not True for check in checks):
        raise AssertionError(f"Acceptance case {testcase} has failing checks: {checks}")
    payload = {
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
        },
        "observations": observations,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _worker_child(
    commands: Path,
    responses: Path,
    processed: Path,
    expected_tenant: str,
    expected_count: int,
) -> int:
    import threading

    worker = IPCWorker()
    seen: list[dict[str, Any]] = []
    stop_event = threading.Event()

    def handler(cmd: dict[str, Any]) -> dict[str, Any]:
        seen.append(cmd)
        if len(seen) >= expected_count:
            stop_event.set()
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
            "payload_hash": _sha256(cmd.get("payload")),
            "payload": cmd.get("payload"),
        }

    responses.mkdir(parents=True, exist_ok=True)
    try:
        worker.run_loop(commands, responses, handler, poll_interval=0.02, stop_event=stop_event)
    finally:
        processed.parent.mkdir(parents=True, exist_ok=True)
        processed.write_text(json.dumps(seen, indent=2, sort_keys=True), encoding="utf-8")
    return 0 if len(seen) == expected_count else 3


def _run_child(
    commands: Path,
    responses: Path,
    processed: Path,
    tenant: str,
    *,
    expected_count: int = 1,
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
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
    )


def _valid_input() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tenant = "e2e-a-0a554030f9"
    request = {
        "tenant_id": tenant,
        "request_id": "valid-001",
        "action": "echo",
        "payload": {"message": "hello", "sequence": [1, 2, 3]},
    }
    with tempfile.TemporaryDirectory(prefix="thr-ipc-valid-") as temp:
        root = Path(temp)
        commands = root / "tenant-a" / "commands"
        responses = root / "tenant-a" / "responses"
        processed = root / "tenant-a" / "processed.json"
        worker = IPCWorker()
        command_path = worker.send_command(commands, request)
        complete_command_before_worker = json.loads(command_path.read_text(encoding="utf-8"))
        temp_files_before_worker = list(commands.glob("*.tmp"))
        child = _run_child(commands, responses, processed, tenant)
        polled = worker.poll_responses(responses, timeout=2.0)
        processed_payload = json.loads(processed.read_text(encoding="utf-8")) if processed.exists() else []
        response = polled[0] if polled else {}
        checks = [
            {"name": "complete_json_command_and_no_temp_residue_observed", "pass": complete_command_before_worker == request and temp_files_before_worker == []},
            {"name": "fresh_worker_process_completed", "pass": child.returncode == 0},
            {"name": "single_command_processed", "pass": len(processed_payload) == 1},
            {"name": "single_response_polled", "pass": len(polled) == 1},
            {"name": "response_payload_matches_request", "pass": response.get("payload_hash") == _sha256(request["payload"]) and response.get("request_id") == request["request_id"]},
            {"name": "response_file_consumed", "pass": list(responses.glob("resp_*.json")) == []},
        ]
        observations = {
            "worker_process_returncode": child.returncode,
            "worker_stderr": child.stderr[-500:],
            "command_file_consumed_by_run_loop": not command_path.exists(),
            "processed_count": len(processed_payload),
            "response_count": len(polled),
            "response": response,
        }
        return checks, observations


def _invalid_input() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    worker = IPCWorker()
    with tempfile.TemporaryDirectory(prefix="thr-ipc-invalid-") as temp:
        root = Path(temp)
        commands = root / "commands"
        responses = root / "responses"
        responses.mkdir(parents=True, exist_ok=True)
        # Malformed command JSON must not produce a false success response and must be removed/ignored.
        malformed = commands / "cmd_malformed.json"
        commands.mkdir(parents=True, exist_ok=True)
        malformed.write_text("{not json", encoding="utf-8")
        stop_after = time.monotonic() + 0.2

        def handler(cmd: dict[str, Any]) -> dict[str, Any]:
            return {"status": "unexpected", "cmd": cmd}

        # Run one bounded loop in a thread-like subprocess is unnecessary here: invalid parsing is local public run_loop behavior.
        import threading

        class Stop:
            def is_set(self) -> bool:
                return time.monotonic() > stop_after

        thread = threading.Thread(
            target=worker.run_loop,
            args=(commands, responses, handler),
            kwargs={"poll_interval": 0.02, "stop_event": Stop()},
            daemon=True,
        )
        thread.start()
        thread.join(timeout=2.0)
        traversal_like_request_id = "../../escape/dup"
        duplicate_payload = {"tenant_id": "e2e-a-0a554030f9", "request_id": traversal_like_request_id, "action": "echo"}
        first_path = worker.send_command(commands, duplicate_payload)
        second_path = worker.send_command(commands, duplicate_payload)
        unsupported_commands = root / "unsupported" / "commands"
        unsupported_responses = root / "unsupported" / "responses"
        unsupported_processed = root / "unsupported" / "processed.json"
        unsupported_request = {"tenant_id": "e2e-a-0a554030f9", "request_id": "unsupported", "action": "unknown"}
        worker.send_command(unsupported_commands, unsupported_request)
        unsupported_child = _run_child(
            unsupported_commands,
            unsupported_responses,
            unsupported_processed,
            "e2e-a-0a554030f9",
        )
        unsupported_polled = worker.poll_responses(unsupported_responses, timeout=2.0)
        unsupported_response = unsupported_polled[0] if unsupported_polled else {}
        checks = [
            {"name": "malformed_command_does_not_generate_success_response", "pass": list(responses.glob("resp_*.json")) == []},
            {"name": "malformed_command_remains_for_operator_inspection", "pass": malformed.exists()},
            {"name": "loop_exits_after_stop", "pass": not thread.is_alive()},
            {"name": "duplicate_payload_gets_distinct_files", "pass": first_path.name != second_path.name and first_path.exists() and second_path.exists()},
            {"name": "generated_filenames_do_not_accept_request_path", "pass": "escape" not in first_path.name and "dup" not in first_path.name and "escape" not in second_path.name and "dup" not in second_path.name and first_path.parent == commands and second_path.parent == commands},
            {"name": "handler_error_response_is_written_by_run_loop", "pass": unsupported_child.returncode == 0 and unsupported_response.get("status") == "error" and unsupported_response.get("error") == "unsupported_action"},
        ]
        observations = {
            "remaining_response_files": [p.name for p in responses.glob("resp_*.json")],
            "duplicate_command_files": sorted([first_path.name, second_path.name]),
            "public_path_surface": "send_command generates UUID filenames; caller payload request_id is not used as a filesystem path",
            "traversal_like_request_id": traversal_like_request_id,
            "unsupported_response": unsupported_response,
        }
        return checks, observations


def _tenant_a_b() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tenant_a = "e2e-a-0a554030f9"
    tenant_b = "e2e-b-0a554030f9"
    with tempfile.TemporaryDirectory(prefix="thr-ipc-tenant-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        dirs = {
            tenant_a: (root / tenant_a / "commands", root / tenant_a / "responses", root / tenant_a / "processed.json"),
            tenant_b: (root / tenant_b / "commands", root / tenant_b / "responses", root / tenant_b / "processed.json"),
        }
        payload_a = {"tenant_id": tenant_a, "request_id": "tenant-a", "action": "echo", "payload": {"tenant": "A"}}
        payload_b = {"tenant_id": tenant_b, "request_id": "tenant-b", "action": "echo", "payload": {"tenant": "B"}}
        path_a = worker.send_command(dirs[tenant_a][0], payload_a)
        path_b = worker.send_command(dirs[tenant_b][0], payload_b)
        child_a = _run_child(*dirs[tenant_a], tenant_a)
        child_b = _run_child(*dirs[tenant_b], tenant_b)
        responses_a = worker.poll_responses(dirs[tenant_a][1], timeout=2.0)
        responses_b = worker.poll_responses(dirs[tenant_b][1], timeout=2.0)
        response_a = responses_a[0] if responses_a else {}
        response_b = responses_b[0] if responses_b else {}
        checks = [
            {"name": "tenant_a_command_in_tenant_a_dir", "pass": path_a.parent == dirs[tenant_a][0] and tenant_a in path_a.parts},
            {"name": "tenant_b_command_in_tenant_b_dir", "pass": path_b.parent == dirs[tenant_b][0] and tenant_b in path_b.parts},
            {"name": "fresh_worker_processes_completed", "pass": child_a.returncode == 0 and child_b.returncode == 0},
            {"name": "tenant_a_response_isolated", "pass": response_a.get("tenant_id") == tenant_a and response_a.get("payload", {}).get("tenant") == "A"},
            {"name": "tenant_b_response_isolated", "pass": response_b.get("tenant_id") == tenant_b and response_b.get("payload", {}).get("tenant") == "B"},
            {"name": "no_cross_tenant_response_mix", "pass": response_a.get("request_id") != response_b.get("request_id") and response_a.get("payload") != response_b.get("payload")},
        ]
        observations = {
            "tenant_a_response": response_a,
            "tenant_b_response": response_b,
            "tenant_a_worker_returncode": child_a.returncode,
            "tenant_b_worker_returncode": child_b.returncode,
            "isolation_model": "caller supplies separate tenant-scoped command/response directories; IPCWorker preserves those directories and generated filenames",
        }
        return checks, observations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("valid_input", "invalid_input", "tenant_a_b"))
    parser.add_argument("--artifact-output", type=Path)
    parser.add_argument("--binding-json", type=Path)
    parser.add_argument("--command", default="")
    parser.add_argument("--worker-child", action="store_true")
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--processed-log", type=Path)
    parser.add_argument("--expected-tenant", default="")
    parser.add_argument("--expected-count", type=int, default=1)
    args = parser.parse_args()
    if args.worker_child:
        return _worker_child(
            args.commands,
            args.responses,
            args.processed_log,
            args.expected_tenant,
            args.expected_count,
        )
    if args.case is None or args.artifact_output is None or args.binding_json is None:
        parser.error("--case, --artifact-output and --binding-json are required")
    binding = _load_json(args.binding_json)
    cases = {
        "valid_input": _valid_input,
        "invalid_input": _invalid_input,
        "tenant_a_b": _tenant_a_b,
    }
    checks, observations = cases[args.case]()
    command = args.command.strip() or os.environ.get("THR_ACCEPTANCE_COMMAND", "").strip()
    if not command:
        command = " ".join(sys.argv)
    _write_artifact(
        output=args.artifact_output,
        testcase=f"id165::{args.case}",
        command=command,
        binding=binding,
        checks=checks,
        observations=observations,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
