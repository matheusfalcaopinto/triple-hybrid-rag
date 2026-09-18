#!/usr/bin/env python3
"""Focused public-API acceptance runner for feature 165 filesystem IPC."""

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
VERSION = "feature-acceptance/v3-public-run-loop-crash-window"
DEFAULT_TENANT_A = "resume-a-resume-51d768ac8845"
DEFAULT_TENANT_B = "resume-b-resume-51d768ac8845"
TENANT_A = os.environ.get("THR_ACCEPTANCE_TENANT_A", DEFAULT_TENANT_A)
TENANT_B = os.environ.get("THR_ACCEPTANCE_TENANT_B", DEFAULT_TENANT_B)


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
            "eval_gate_binding": binding,
            "publication_status": "draft_hold_pending_root_freeze",
        },
        "observations": observations,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def worker_child_main(
    commands: Path,
    responses: Path,
    processed: Path,
    expected_tenant: str,
    expected_count: int,
    *,
    max_runtime: float = 0.0,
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
            stop_event.set()
            events.append(
                {
                    "event": "handler_set_stop_event_before_return",
                    "seen_count": len(seen),
                    "request_id": cmd.get("request_id"),
                    "monotonic_ns": time.monotonic_ns(),
                }
            )
        return response

    observations: dict[str, Any] = {
        "seen": seen,
        "events": events,
        "expected_count": expected_count,
        "used_public_run_loop": True,
        "max_runtime": max_runtime,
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
                "tmp_response_files_after_run_loop_return": [
                    path.name for path in responses.glob("*.tmp")
                ],
                "remaining_command_files_after_run_loop_return": [
                    path.name for path in commands.glob("cmd_*.json")
                ],
            }
        )
    finally:
        processed.parent.mkdir(parents=True, exist_ok=True)
        processed.write_text(
            json.dumps(observations, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0 if len(seen) == expected_count else 3


def crash_after_handler_entry_child_main(
    commands: Path, responses: Path, processed: Path, expected_tenant: str
) -> int:
    worker = IPCWorker()
    events: list[dict[str, Any]] = []

    def handler(cmd: dict[str, Any]) -> dict[str, Any]:
        event = {
            "event": "handler_entered_before_forced_process_exit",
            "tenant_id": cmd.get("tenant_id"),
            "request_id": cmd.get("request_id"),
            "expected_tenant": expected_tenant,
            "monotonic_ns": time.monotonic_ns(),
        }
        events.append(event)
        processed.parent.mkdir(parents=True, exist_ok=True)
        processed.write_text(
            json.dumps(
                {
                    "used_public_run_loop": True,
                    "forced_exit_before_response_persistence": True,
                    "events": events,
                    "seen": [cmd],
                    "response_files_at_handler_entry": [
                        path.name for path in responses.glob("resp_*.json")
                    ],
                    "tmp_response_files_at_handler_entry": [
                        path.name for path in responses.glob("*.tmp")
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        os._exit(97)

    worker.run_loop(commands, responses, handler, poll_interval=0.02)
    return 4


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
        timeout=max(10, max_runtime + 2),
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
        polled = worker.poll_responses(responses, timeout=2.0)
        response = polled[0] if polled else {}
        checks = [
            {
                "name": "complete_json_command_and_no_temp_residue_observed",
                "pass": complete_command_before_worker == request and tmp_files_before_worker == [],
            },
            {"name": "fresh_worker_process_completed", "pass": child.returncode == 0},
            {
                "name": "child_used_public_run_loop",
                "pass": child_log.get("used_public_run_loop") is True,
            },
            {
                "name": "handler_stop_event_set_before_return",
                "pass": any(
                    event.get("event") == "handler_set_stop_event_before_return"
                    for event in child_log["events"]
                ),
            },
            {
                "name": "response_written_before_run_loop_exit",
                "pass": len(child_log["response_files_after_run_loop_return"]) == 1
                and child_log["response_payloads_after_run_loop_return"][0].get("request_id")
                == request["request_id"]
                and child_log["stop_event_is_set_after_return"] is True,
            },
            {"name": "single_response_polled", "pass": len(polled) == 1},
            {
                "name": "response_payload_matches_request",
                "pass": response.get("payload_hash") == _sha256(request["payload"])
                and response.get("request_id") == request["request_id"],
            },
            {"name": "response_file_consumed", "pass": list(responses.glob("resp_*.json")) == []},
        ]
        return checks, {
            "worker_process_returncode": child.returncode,
            "worker_stderr": child.stderr[-500:],
            "command_file_consumed_by_run_loop": not command_path.exists(),
            "child_log": child_log,
            "response_count": len(polled),
            "response": response,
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

        import threading

        stop_after = time.monotonic() + 0.2

        class Stop:
            def is_set(self) -> bool:
                return time.monotonic() > stop_after

        handler_called = threading.Event()

        def handler(cmd: dict[str, Any]) -> dict[str, Any]:
            handler_called.set()
            return {"status": "unexpected", "cmd": cmd}

        thread = threading.Thread(
            target=worker.run_loop,
            args=(commands, responses, handler),
            kwargs={"poll_interval": 0.02, "stop_event": Stop()},
            daemon=True,
        )
        thread.start()
        thread.join(timeout=2.0)
        malformed_polled = worker.poll_responses(responses, timeout=0.2)
        malformed_response = malformed_polled[0] if malformed_polled else {}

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
        unsupported_request = {
            "tenant_id": TENANT_A,
            "request_id": "unsupported",
            "action": "unknown",
        }
        worker.send_command(unsupported_commands, unsupported_request)
        unsupported_child = _run_child(
            unsupported_commands, unsupported_responses, unsupported_processed, TENANT_A
        )
        unsupported_log = _load_json(unsupported_processed)
        unsupported_polled = worker.poll_responses(unsupported_responses, timeout=2.0)
        unsupported_response = unsupported_polled[0] if unsupported_polled else {}

        checks = [
            {
                "name": "malformed_command_generates_error_response",
                "pass": len(malformed_polled) == 1
                and malformed_response.get("status") == "error"
                and malformed_response.get("error") == "invalid_command_json"
                and malformed_response.get("outcome") == "failed",
            },
            {
                "name": "malformed_command_claim_completed_without_handler",
                "pass": not malformed.exists()
                and malformed_response.get("request_id") == malformed.stem,
            },
            {
                "name": "malformed_command_did_not_call_handler",
                "pass": handler_called.is_set() is False,
            },
            {"name": "malformed_loop_exits_after_stop", "pass": not thread.is_alive()},
            {
                "name": "duplicate_payload_gets_distinct_files",
                "pass": first_path.name != second_path.name
                and first_path.exists()
                and second_path.exists(),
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
                "name": "handler_error_response_is_written_by_public_run_loop",
                "pass": unsupported_child.returncode == 0
                and unsupported_log.get("used_public_run_loop") is True
                and unsupported_response.get("status") == "error"
                and unsupported_response.get("error") == "unsupported_action",
            },
        ]
        return checks, {
            "malformed_response": malformed_response,
            "remaining_malformed_response_files": [
                path.name for path in responses.glob("resp_*.json")
            ],
            "duplicate_command_files": sorted([first_path.name, second_path.name]),
            "public_path_surface": "send_command generates UUID filenames; caller payload request_id is not used as a filesystem path",
            "traversal_like_request_id": traversal_like_request_id,
            "unsupported_child_log": unsupported_log,
            "unsupported_response": unsupported_response,
        }


def _tenant_a_b() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-tenant-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        dirs = {
            TENANT_A: (
                root / TENANT_A / "commands",
                root / TENANT_A / "responses",
                root / TENANT_A / "processed.json",
            ),
            TENANT_B: (
                root / TENANT_B / "commands",
                root / TENANT_B / "responses",
                root / TENANT_B / "processed.json",
            ),
        }
        payload_a = {
            "tenant_id": TENANT_A,
            "request_id": "tenant-a",
            "action": "echo",
            "payload": {"tenant": "A"},
        }
        payload_b = {
            "tenant_id": TENANT_B,
            "request_id": "tenant-b",
            "action": "echo",
            "payload": {"tenant": "B"},
        }
        path_a = worker.send_command(dirs[TENANT_A][0], payload_a)
        path_b = worker.send_command(dirs[TENANT_B][0], payload_b)
        child_a = _run_child(*dirs[TENANT_A], TENANT_A)
        child_b = _run_child(*dirs[TENANT_B], TENANT_B)
        log_a = _load_json(dirs[TENANT_A][2])
        log_b = _load_json(dirs[TENANT_B][2])
        responses_a = worker.poll_responses(dirs[TENANT_A][1], timeout=2.0)
        responses_b = worker.poll_responses(dirs[TENANT_B][1], timeout=2.0)
        response_a = responses_a[0] if responses_a else {}
        response_b = responses_b[0] if responses_b else {}
        checks = [
            {
                "name": "tenant_a_command_in_tenant_a_dir",
                "pass": path_a.parent == dirs[TENANT_A][0] and TENANT_A in path_a.parts,
            },
            {
                "name": "tenant_b_command_in_tenant_b_dir",
                "pass": path_b.parent == dirs[TENANT_B][0] and TENANT_B in path_b.parts,
            },
            {
                "name": "fresh_worker_processes_completed",
                "pass": child_a.returncode == 0 and child_b.returncode == 0,
            },
            {
                "name": "tenant_a_child_used_public_run_loop",
                "pass": log_a.get("used_public_run_loop") is True,
            },
            {
                "name": "tenant_b_child_used_public_run_loop",
                "pass": log_b.get("used_public_run_loop") is True,
            },
            {
                "name": "tenant_a_response_isolated",
                "pass": response_a.get("tenant_id") == TENANT_A
                and response_a.get("payload", {}).get("tenant") == "A",
            },
            {
                "name": "tenant_b_response_isolated",
                "pass": response_b.get("tenant_id") == TENANT_B
                and response_b.get("payload", {}).get("tenant") == "B",
            },
            {
                "name": "no_cross_tenant_response_mix",
                "pass": response_a.get("request_id") != response_b.get("request_id")
                and response_a.get("payload") != response_b.get("payload"),
            },
        ]
        return checks, {
            "tenant_a_response": response_a,
            "tenant_b_response": response_b,
            "tenant_a_worker_returncode": child_a.returncode,
            "tenant_b_worker_returncode": child_b.returncode,
            "tenant_a_child_log": log_a,
            "tenant_b_child_log": log_b,
            "isolation_model": "caller supplies separate tenant-scoped command/response directories; this is not tenant membership authorization or database RLS coverage",
        }


def _durable_restart() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-restart-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / "commands"
        responses = root / "responses"
        processed = root / "processed.json"
        request = {
            "tenant_id": TENANT_A,
            "request_id": "durable-restart-001",
            "action": "echo",
            "payload": {"persisted_before_worker": True},
        }
        command_path = worker.send_command(commands, request)
        command_survived_before_worker_start = command_path.exists()
        child = _run_child(commands, responses, processed, TENANT_A)
        child_log = _load_json(processed)
        response_files_before_poll = sorted(path.name for path in responses.glob("resp_*.json"))
        restarted_poller = IPCWorker()
        polled_after_restart = restarted_poller.poll_responses(responses, timeout=2.0)
        response = polled_after_restart[0] if polled_after_restart else {}
        checks = [
            {
                "name": "command_file_persisted_until_worker_start",
                "pass": command_survived_before_worker_start,
            },
            {"name": "fresh_worker_process_completed", "pass": child.returncode == 0},
            {
                "name": "child_used_public_run_loop",
                "pass": child_log.get("used_public_run_loop") is True,
            },
            {
                "name": "response_file_persisted_after_worker_exit_before_poll",
                "pass": len(response_files_before_poll) == 1
                and response_files_before_poll == child_log["response_files_after_run_loop_return"],
            },
            {
                "name": "fresh_poller_reads_persisted_response",
                "pass": len(polled_after_restart) == 1
                and response.get("request_id") == request["request_id"],
            },
            {
                "name": "no_temp_residue_after_durable_restart_case",
                "pass": list(root.glob("**/*.tmp")) == [],
            },
        ]
        return checks, {
            "worker_process_returncode": child.returncode,
            "command_path_name": command_path.name,
            "command_consumed_by_worker": not command_path.exists(),
            "response_files_before_poll": response_files_before_poll,
            "child_log": child_log,
            "polled_after_restart": polled_after_restart,
        }


def _abrupt_crash_before_response() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="thr-ipc-crash-window-") as temp:
        root = Path(temp)
        worker = IPCWorker()
        commands = root / TENANT_A / "commands"
        responses = root / TENANT_A / "responses"
        crash_log = root / TENANT_A / "crash-child.json"
        restart_log_path = root / TENANT_A / "restart-child.json"
        request = {
            "tenant_id": TENANT_A,
            "request_id": "crash-before-response-001",
            "action": "echo",
            "payload": {"crash_window": "after_handler_entry_before_response_persistence"},
        }
        command_path = worker.send_command(commands, request)
        command_file_before_crash = command_path.name
        crash_child = _run_crash_child(commands, responses, crash_log, TENANT_A)
        crash_observations = _load_json(crash_log)
        commands_after_crash = sorted(path.name for path in commands.glob("cmd_*.json"))
        responses_after_crash = sorted(path.name for path in responses.glob("resp_*.json"))
        tmp_files_after_crash = sorted(path.name for path in root.glob("**/*.tmp"))

        restart_child = _run_child(
            commands,
            responses,
            restart_log_path,
            TENANT_A,
            expected_count=0,
            max_runtime=0.4,
        )
        restart_observations = _load_json(restart_log_path)
        responses_before_poll_after_restart = sorted(
            path.name for path in responses.glob("resp_*.json")
        )
        responses_after_restart = worker.poll_responses(responses, timeout=0.2)
        commands_after_restart = sorted(path.name for path in commands.glob("cmd_*.json"))

        handler_repeated_after_restart = len(restart_observations.get("seen", [])) > 0
        response_persisted_after_restart = len(responses_after_restart) > 0
        recovered_response = responses_after_restart[0] if responses_after_restart else {}
        if (
            not handler_repeated_after_restart
            and recovered_response.get("status") == "error"
            and recovered_response.get("outcome") == "indeterminate"
        ):
            outcome = "indeterminate_response_after_restart_no_handler_repeat"
        elif handler_repeated_after_restart and response_persisted_after_restart:
            outcome = "replayed_after_restart"
        elif commands_after_restart:
            outcome = "pending_command_after_restart_without_response"
        elif not responses_after_crash and not response_persisted_after_restart:
            outcome = "indeterminate_handler_entered_no_response_no_replay"
        else:
            outcome = "unclassified_crash_window_state"

        checks = [
            {
                "name": "fresh_child_used_public_run_loop_until_forced_exit",
                "pass": crash_child.returncode == 97
                and crash_observations.get("used_public_run_loop") is True,
            },
            {
                "name": "handler_entry_observed_before_response_persistence",
                "pass": crash_observations.get("forced_exit_before_response_persistence") is True
                and crash_observations.get("events", [{}])[0].get("event")
                == "handler_entered_before_forced_process_exit"
                and crash_observations.get("response_files_at_handler_entry") == [],
            },
            {
                "name": "no_response_file_after_abrupt_crash",
                "pass": responses_after_crash == [],
            },
            {
                "name": "fresh_restart_worker_used_public_run_loop",
                "pass": restart_observations.get("used_public_run_loop") is True,
            },
            {
                "name": "restart_outcome_explicitly_classified",
                "pass": outcome
                in {
                    "replayed_after_restart",
                    "pending_command_after_restart_without_response",
                    "indeterminate_handler_entered_no_response_no_replay",
                    "indeterminate_response_after_restart_no_handler_repeat",
                },
            },
            {
                "name": "full_durability_not_claimed_for_handler_entry_crash_window",
                "pass": outcome != "replayed_after_restart" or response_persisted_after_restart,
            },
            {
                "name": "no_temp_residue_after_fault_injection",
                "pass": tmp_files_after_crash == [] and list(root.glob("**/*.tmp")) == [],
            },
        ]
        return checks, {
            "fault_injection": "subprocess os._exit(97) from handler after handler entry and before handler returns",
            "command_file_before_crash": command_file_before_crash,
            "crash_child_returncode": crash_child.returncode,
            "crash_child_log": crash_observations,
            "commands_after_crash": commands_after_crash,
            "responses_after_crash": responses_after_crash,
            "restart_child_returncode": restart_child.returncode,
            "restart_child_log": restart_observations,
            "responses_before_poll_after_restart": responses_before_poll_after_restart,
            "responses_after_restart": responses_after_restart,
            "commands_after_restart": commands_after_restart,
            "outcome": outcome,
            "acceptance_effect_limit": (
                "This case proves the crash-window outcome only. If the handler entered and "
                "no response is persisted, the side-effect state is indeterminate; current "
                "full filesystem durability must not be accepted from clean-boundary cases alone."
            ),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=(
            "valid_input",
            "invalid_input",
            "tenant_a_b",
            "durable_restart",
            "abrupt_crash_before_response",
        ),
    )
    parser.add_argument("--artifact-output", type=Path)
    parser.add_argument("--binding-json", type=Path)
    parser.add_argument("--command", default="")
    parser.add_argument("--worker-child", action="store_true")
    parser.add_argument("--crash-after-handler-entry-child", action="store_true")
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--processed-log", type=Path)
    parser.add_argument("--expected-tenant", default="")
    parser.add_argument("--expected-count", type=int, default=1)
    parser.add_argument("--max-runtime", type=float, default=0.0)
    args = parser.parse_args()
    if args.worker_child:
        return worker_child_main(
            args.commands,
            args.responses,
            args.processed_log,
            args.expected_tenant,
            args.expected_count,
            max_runtime=args.max_runtime,
        )
    if args.crash_after_handler_entry_child:
        return crash_after_handler_entry_child_main(
            args.commands,
            args.responses,
            args.processed_log,
            args.expected_tenant,
        )
    if args.case is None or args.artifact_output is None or args.binding_json is None:
        parser.error("--case, --artifact-output and --binding-json are required")
    binding = _load_json(args.binding_json)
    cases = {
        "valid_input": _valid_input,
        "invalid_input": _invalid_input,
        "tenant_a_b": _tenant_a_b,
        "durable_restart": _durable_restart,
        "abrupt_crash_before_response": _abrupt_crash_before_response,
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
