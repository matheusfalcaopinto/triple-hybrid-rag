"""Tests for IPCWorker file-based IPC."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from triple_hybrid_rag.infrastructure.ipc import IPCWorker


def _run_loop_kill_in_handler(command_dir: str, response_dir: str, marker_path: str) -> None:
    worker = IPCWorker()

    def handler(cmd: dict) -> dict:
        Path(marker_path).write_text(json.dumps(cmd), encoding="utf-8")
        os.kill(os.getpid(), signal.SIGKILL)
        return {"status": "unreachable"}

    worker.run_loop(Path(command_dir), Path(response_dir), handler, poll_interval=0.01)


def _run_loop_kill_after_response(
    command_dir: str, response_dir: str, marker_path: str, before_write: bool = False
) -> None:
    worker = IPCWorker()
    original_write_response_file = worker._write_response_file

    def kill_after_write(response_dir_path: Path, response: dict, response_file: str) -> Path:
        if before_write:
            os.kill(os.getpid(), signal.SIGKILL)
        path = original_write_response_file(response_dir_path, response, response_file)
        os.kill(os.getpid(), signal.SIGKILL)
        return path

    def handler(cmd: dict) -> dict:
        Path(marker_path).write_text(json.dumps(cmd), encoding="utf-8")
        return {"status": "ok", "value": cmd["value"]}

    with patch.object(worker, "_write_response_file", kill_after_write):
        worker.run_loop(Path(command_dir), Path(response_dir), handler, poll_interval=0.01)


def _read_receipt_then_kill(response_dir: str, marker_path: str) -> None:
    worker = IPCWorker()
    receipts = worker.read_response_receipts(Path(response_dir), timeout=2.0)
    Path(marker_path).write_text(json.dumps(receipts), encoding="utf-8")
    os.kill(os.getpid(), signal.SIGKILL)


def _ack_receipt_then_kill(response_dir: str, receipt_id: str, marker_path: str) -> None:
    class KillAfterAckMarkerWorker(IPCWorker):
        def _replace_json(self, path: Path, payload: dict) -> None:
            super()._replace_json(path, payload)
            if path.name == f"ack_{receipt_id}.json":
                Path(marker_path).write_text(json.dumps(payload), encoding="utf-8")
                os.kill(os.getpid(), signal.SIGKILL)

    KillAfterAckMarkerWorker().ack_response(Path(response_dir), receipt_id)


class TestIPCWorker:
    """Tests for IPCWorker command/response file exchange."""

    def test_send_command_writes_json_file(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        cmd = {"action": "embed", "text": "hello world"}

        result_path = worker.send_command(cmd_dir, cmd)

        assert result_path.exists()
        assert result_path.suffix == ".json"
        assert result_path.name.startswith("cmd_")
        data = json.loads(result_path.read_text(encoding="utf-8"))
        assert data == cmd

    def test_send_command_creates_parent_dirs(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        deep_dir = tmp_path / "a" / "b" / "c" / "commands"
        cmd = {"action": "test"}

        result_path = worker.send_command(deep_dir, cmd)

        assert result_path.exists()
        assert json.loads(result_path.read_text(encoding="utf-8")) == cmd

    def test_send_command_uses_atomic_write(self, tmp_path: Path) -> None:
        """Verify the temp file is renamed (no .tmp leftover)."""
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        cmd = {"action": "test"}

        worker.send_command(cmd_dir, cmd)

        assert list(cmd_dir.glob("*.tmp")) == []
        assert len(list(cmd_dir.glob("cmd_*.json"))) == 1

    def test_poll_responses_reads_response_files(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        resp_dir = tmp_path / "responses"
        resp_dir.mkdir(parents=True, exist_ok=True)

        response = {"status": "ok", "result": [1, 2, 3]}
        resp_file = resp_dir / "resp_test.json"
        resp_file.write_text(json.dumps(response), encoding="utf-8")

        results = worker.poll_responses(resp_dir, timeout=1.0)

        assert len(results) == 1
        assert results[0] == response
        assert not resp_file.exists()

    def test_poll_responses_timeout_returns_empty_list(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        resp_dir = tmp_path / "responses"
        resp_dir.mkdir(parents=True, exist_ok=True)

        results = worker.poll_responses(resp_dir, timeout=0.1)

        assert results == []

    def test_full_command_response_cycle(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"

        processed: list[dict] = []

        def handler(cmd: dict) -> dict:
            processed.append(cmd)
            return {"status": "ok", "echo": cmd}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.05},
            daemon=True,
        )
        loop_thread.start()

        cmd = {"action": "ping", "value": 42}
        worker.send_command(cmd_dir, cmd)

        responses = worker.poll_responses(resp_dir, timeout=5.0)

        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert len(processed) == 1
        assert processed[0] == cmd
        assert len(responses) == 1
        assert responses[0]["status"] == "ok"
        assert responses[0]["echo"] == cmd

    def test_run_loop_processes_multiple_commands(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"

        processed: list[dict] = []

        def handler(cmd: dict) -> dict:
            processed.append(cmd)
            return {"status": "ok", "index": len(processed)}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.05},
            daemon=True,
        )
        loop_thread.start()

        cmds = [{"n": 1}, {"n": 2}, {"n": 3}]
        for cmd in cmds:
            worker.send_command(cmd_dir, cmd)

        time.sleep(0.5)

        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert len(processed) == 3
        for cmd in cmds:
            assert cmd in processed

    def test_run_loop_stop_event_exits_cleanly(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"

        def handler(cmd: dict) -> dict:
            return {"status": "ok"}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.05},
            daemon=True,
        )
        loop_thread.start()

        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert not loop_thread.is_alive()

    def test_run_loop_preserves_arbitrary_request_id_in_response(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, lambda cmd: {"status": "ok", "echo": cmd["value"]}),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()

        request_id = "external/request id with spaces"
        worker.send_command(cmd_dir, {"request_id": request_id, "value": 7})
        responses = worker.poll_responses(resp_dir, timeout=2.0)

        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert responses == [{"status": "ok", "echo": 7, "request_id": request_id}]

    def test_malformed_json_command_gets_explicit_error(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        cmd_dir.mkdir()
        (cmd_dir / "cmd_bad.json").write_text("[1, 2, 3]", encoding="utf-8")

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, lambda _cmd: {"status": "unexpected"}),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert responses
        assert responses[0]["status"] == "error"
        assert responses[0]["error"] == "invalid_command"
        assert responses[0]["outcome"] == "failed"
        assert list(cmd_dir.glob("cmd_*.json")) == []

    def test_prehandler_read_failure_restores_command_without_indeterminate_response(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        command_path = worker.send_command(cmd_dir, {"value": "read-retry"})
        raw_path = cmd_dir / ".inflight" / f"raw_{command_path.stem.removeprefix('cmd_')}.json"
        original_read_text = Path.read_text
        failed_once = False
        processed: list[dict] = []

        def flaky_read_text(
            path: Path, encoding: str | None = None, errors: str | None = None
        ) -> str:
            nonlocal failed_once
            if path == raw_path and not failed_once:
                failed_once = True
                raise OSError("synthetic prehandler read failure")
            return original_read_text(path, encoding=encoding, errors=errors)

        monkeypatch.setattr(Path, "read_text", flaky_read_text)

        def handler(cmd: dict) -> dict:
            processed.append(cmd)
            return {"status": "ok", "value": cmd["value"]}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert processed == [{"value": "read-retry"}]
        assert responses == [
            {"status": "ok", "value": "read-retry", "request_id": command_path.stem}
        ]
        assert not raw_path.exists()
        assert not list(cmd_dir.glob("cmd_*.json"))

    def test_raw_command_lifecycle_like_keys_do_not_escape_or_skip_handler(
        self, tmp_path: Path
    ) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        outside_path = tmp_path / "escape.json"
        processed: list[dict] = []

        cmd = {
            "_ipc_claim_version": 1,
            "state": "responded",
            "response_committed": True,
            "response": {"status": "spoofed"},
            "response_file": "../escape.json",
            "request_id": "",
            "value": "safe",
        }

        def handler(received: dict) -> dict:
            processed.append(received)
            return {"status": "ok"}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        worker.send_command(cmd_dir, cmd)
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert processed == [cmd]
        assert responses == [{"status": "ok", "request_id": ""}]
        assert not outside_path.exists()

    def test_claim_persist_failure_retries_unstarted_command(self, tmp_path: Path) -> None:
        class FailingClaimPersistWorker(IPCWorker):
            def __init__(self) -> None:
                self.failed_once = False

            def _replace_json(self, path: Path, payload: dict) -> None:
                if (
                    path.parent.name == ".inflight"
                    and payload.get("state") == "handler_may_have_started"
                    and not self.failed_once
                ):
                    self.failed_once = True
                    raise OSError("synthetic claim persist failure")
                super()._replace_json(path, payload)

        worker = FailingClaimPersistWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        command_path = worker.send_command(cmd_dir, {"value": "claim-retry"})
        processed: list[dict] = []

        def handler(cmd: dict) -> dict:
            processed.append(cmd)
            return {"status": "ok", "value": cmd["value"]}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert processed == [{"value": "claim-retry"}]
        assert responses == [
            {"status": "ok", "value": "claim-retry", "request_id": command_path.stem}
        ]
        assert not list((cmd_dir / ".inflight").glob("claim_*.json"))
        assert not list(cmd_dir.glob("cmd_*.json"))

    def test_missing_request_id_recovery_preserves_cmd_prefixed_fallback(
        self, tmp_path: Path
    ) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        command_path = worker.send_command(cmd_dir, {"value": "fallback"})

        process = multiprocessing.Process(
            target=_run_loop_kill_in_handler,
            args=(str(cmd_dir), str(resp_dir), str(tmp_path / "handler-called.json")),
        )
        process.start()
        process.join(timeout=3.0)
        assert process.exitcode is not None
        assert process.exitcode != 0

        restart_stop = threading.Event()
        restart_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, lambda _cmd: {"status": "unexpected"}),
            kwargs={"stop_event": restart_stop, "poll_interval": 0.01},
            daemon=True,
        )
        restart_thread.start()
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        restart_stop.set()
        restart_thread.join(timeout=2.0)

        assert responses
        assert responses[0]["request_id"] == command_path.stem
        assert responses[0]["error"] == "indeterminate_command"
        assert responses[0]["outcome"] == "indeterminate"

    def test_inflight_subprocess_kill_recovers_indeterminate_without_retry(
        self, tmp_path: Path
    ) -> None:
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        marker = tmp_path / "handler-called.json"
        restart_marker = tmp_path / "restart-handler-called"
        worker = IPCWorker()
        worker.send_command(cmd_dir, {"request_id": "crash-before-response", "value": 1})

        process = multiprocessing.Process(
            target=_run_loop_kill_in_handler,
            args=(str(cmd_dir), str(resp_dir), str(marker)),
        )
        process.start()
        process.join(timeout=3.0)
        assert process.exitcode is not None
        assert process.exitcode != 0
        assert marker.exists()

        stop_event = threading.Event()

        def restart_handler(_cmd: dict) -> dict:
            restart_marker.write_text("called", encoding="utf-8")
            return {"status": "unexpected"}

        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, restart_handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert responses
        assert responses[0]["request_id"] == "crash-before-response"
        assert responses[0]["status"] == "error"
        assert responses[0]["outcome"] == "indeterminate"
        assert responses[0]["error"] == "indeterminate_command"
        assert not restart_marker.exists()
        assert list((cmd_dir / ".inflight").glob("claim_*.json")) == []

    @pytest.mark.parametrize("before_write", [False, True])
    def test_subprocess_kill_with_persisted_result_does_not_retry_handler(
        self, tmp_path: Path, before_write: bool
    ) -> None:
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        marker = tmp_path / "handler-called.json"
        restart_marker = tmp_path / "restart-handler-called"
        worker = IPCWorker()
        worker.send_command(cmd_dir, {"request_id": "after-response", "value": 9})

        process = multiprocessing.Process(
            target=_run_loop_kill_after_response,
            args=(str(cmd_dir), str(resp_dir), str(marker), before_write),
        )
        process.start()
        process.join(timeout=3.0)
        assert process.exitcode is not None
        assert process.exitcode != 0
        assert marker.exists()

        stop_event = threading.Event()

        def restart_handler(_cmd: dict) -> dict:
            restart_marker.write_text("called", encoding="utf-8")
            return {"status": "unexpected"}

        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, restart_handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        deadline = time.monotonic() + 2.0
        while list((cmd_dir / ".inflight").glob("claim_*.json")) and time.monotonic() < deadline:
            time.sleep(0.01)
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert responses == [{"status": "ok", "value": 9, "request_id": "after-response"}]
        assert len(list(resp_dir.glob("resp_*.json"))) == 0
        assert not restart_marker.exists()

    def test_read_response_receipts_survive_consumer_death_before_ack(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        resp_dir = tmp_path / "responses"
        response_path = worker._write_response_file(
            resp_dir,
            {"status": "ok", "request_id": "external"},
            "resp_safe_1.json",
        )
        marker = tmp_path / "consumer-read.json"

        process = multiprocessing.Process(
            target=_read_receipt_then_kill,
            args=(str(resp_dir), str(marker)),
        )
        process.start()
        process.join(timeout=3.0)
        assert process.exitcode is not None
        assert process.exitcode != 0
        assert not response_path.exists()
        assert json.loads(marker.read_text(encoding="utf-8")) == [
            {
                "receipt_id": "safe_1",
                "response": {"status": "ok", "request_id": "external"},
            }
        ]

        receipts = worker.read_response_receipts(resp_dir, timeout=0.2)

        assert receipts == [
            {
                "receipt_id": "safe_1",
                "response": {"status": "ok", "request_id": "external"},
            }
        ]
        assert (resp_dir / ".receipts" / "receipt_safe_1.json").exists()

    def test_ack_response_is_idempotent_after_persisted_ack(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        resp_dir = tmp_path / "responses"
        worker._write_response_file(resp_dir, {"status": "ok"}, "resp_ack_1.json")
        receipts = worker.read_response_receipts(resp_dir, timeout=1.0)
        assert receipts == [{"receipt_id": "ack_1", "response": {"status": "ok"}}]

        first_ack = worker.ack_response(resp_dir, "ack_1")
        second_ack = worker.ack_response(resp_dir, "ack_1")

        assert first_ack == second_ack
        assert first_ack.exists()
        assert not (resp_dir / ".receipts" / "receipt_ack_1.json").exists()
        assert not (resp_dir / "resp_ack_1.json").exists()

    def test_ack_marker_survives_consumer_crash_without_redelivery(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        resp_dir = tmp_path / "responses"
        worker._write_response_file(resp_dir, {"status": "ok"}, "resp_ack_crash.json")
        receipts = worker.read_response_receipts(resp_dir, timeout=1.0)
        assert receipts == [{"receipt_id": "ack_crash", "response": {"status": "ok"}}]

        marker = tmp_path / "ack-marker.json"
        process = multiprocessing.Process(
            target=_ack_receipt_then_kill,
            args=(str(resp_dir), "ack_crash", str(marker)),
        )
        process.start()
        process.join(timeout=3.0)

        assert process.exitcode is not None
        assert process.exitcode != 0
        assert json.loads(marker.read_text(encoding="utf-8"))["receipt_id"] == "ack_crash"
        assert (resp_dir / ".acks" / "ack_ack_crash.json").exists()
        assert (resp_dir / ".receipts" / "receipt_ack_crash.json").exists()

        assert worker.read_response_receipts(resp_dir, timeout=0.2) == []
        assert not (resp_dir / ".receipts" / "receipt_ack_crash.json").exists()
        assert worker.ack_response(resp_dir, "ack_crash").exists()

    def test_ack_rejects_unknown_and_unsafe_receipt_ids(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        resp_dir = tmp_path / "responses"
        for receipt_id in ("", "../x", "a.b", "with/slash"):
            with pytest.raises(ValueError):
                worker.ack_response(resp_dir, receipt_id)
        with pytest.raises(FileNotFoundError):
            worker.ack_response(resp_dir, "missing")

        resp_dir.mkdir(exist_ok=True)
        (resp_dir / "resp_bad.name.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
        assert worker.read_response_receipts(resp_dir, timeout=0.2) == []
        assert not (resp_dir / ".receipts" / "receipt_bad.name.json").exists()

    def test_ack_after_worker_crash_before_claim_commit_blocks_replay_and_handler_retry(
        self, tmp_path: Path
    ) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        marker = tmp_path / "handler-called.json"
        restart_marker = tmp_path / "restart-handler-called"
        command_path = worker.send_command(
            cmd_dir, {"request_id": "ack-before-restart", "value": 12}
        )
        receipt_id = command_path.stem.removeprefix("cmd_")

        process = multiprocessing.Process(
            target=_run_loop_kill_after_response,
            args=(str(cmd_dir), str(resp_dir), str(marker), False),
        )
        process.start()
        process.join(timeout=3.0)
        assert process.exitcode is not None
        assert process.exitcode != 0
        assert marker.exists()

        receipts = worker.read_response_receipts(resp_dir, timeout=2.0)
        assert receipts == [
            {
                "receipt_id": receipt_id,
                "response": {
                    "status": "ok",
                    "value": 12,
                    "request_id": "ack-before-restart",
                },
            }
        ]
        ack_marker = tmp_path / "ack-before-restart-marker.json"
        ack_process = multiprocessing.Process(
            target=_ack_receipt_then_kill,
            args=(str(resp_dir), receipt_id, str(ack_marker)),
        )
        ack_process.start()
        ack_process.join(timeout=3.0)

        assert ack_process.exitcode is not None
        assert ack_process.exitcode != 0
        assert ack_marker.exists()
        assert (resp_dir / ".acks" / f"ack_{receipt_id}.json").exists()
        assert (resp_dir / ".receipts" / f"receipt_{receipt_id}.json").exists()

        restart_stop = threading.Event()

        def restart_handler(_cmd: dict) -> dict:
            restart_marker.write_text("called", encoding="utf-8")
            return {"status": "unexpected"}

        restart_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, restart_handler),
            kwargs={"stop_event": restart_stop, "poll_interval": 0.01},
            daemon=True,
        )
        restart_thread.start()
        time.sleep(0.2)
        restart_stop.set()
        restart_thread.join(timeout=2.0)

        assert not restart_marker.exists()
        assert worker.read_response_receipts(resp_dir, timeout=0.2) == []
        assert worker.poll_responses(resp_dir, timeout=0.2) == []
        assert (resp_dir / ".acks" / f"ack_{receipt_id}.json").exists()
        assert not list((cmd_dir / ".inflight").glob("claim_*.json"))

    def test_worker_does_not_publish_duplicate_response_when_receipt_is_held(
        self, tmp_path: Path
    ) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        marker = tmp_path / "handler-called.json"
        command_path = worker.send_command(cmd_dir, {"request_id": "held-receipt", "value": 4})
        receipt_id = command_path.stem.removeprefix("cmd_")

        process = multiprocessing.Process(
            target=_run_loop_kill_after_response,
            args=(str(cmd_dir), str(resp_dir), str(marker), False),
        )
        process.start()
        process.join(timeout=3.0)
        assert process.exitcode is not None
        assert process.exitcode != 0

        receipts = worker.read_response_receipts(resp_dir, timeout=2.0)
        assert receipts[0]["receipt_id"] == receipt_id

        restart_stop = threading.Event()
        restart_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, lambda _cmd: {"status": "unexpected"}),
            kwargs={"stop_event": restart_stop, "poll_interval": 0.01},
            daemon=True,
        )
        restart_thread.start()
        time.sleep(0.2)
        restart_stop.set()
        restart_thread.join(timeout=2.0)

        assert worker.read_response_receipts(resp_dir, timeout=0.2) == receipts
        assert not (resp_dir / f"resp_{receipt_id}.json").exists()

    def test_slow_handler_is_not_recovered_by_concurrent_worker(self, tmp_path: Path) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        processed: list[str] = []
        lock = threading.Lock()

        def handler(cmd: dict) -> dict:
            time.sleep(2.2)
            with lock:
                processed.append(cmd["request_id"])
            return {"status": "ok"}

        stop_event = threading.Event()
        threads = [
            threading.Thread(
                target=worker.run_loop,
                args=(cmd_dir, resp_dir, handler),
                kwargs={"stop_event": stop_event, "poll_interval": 0.01},
                daemon=True,
            )
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()

        worker.send_command(cmd_dir, {"request_id": "single-claim"})
        responses = worker.poll_responses(resp_dir, timeout=5.0)
        stop_event.set()
        for thread in threads:
            thread.join(timeout=2.0)

        assert processed == ["single-claim"]
        assert responses == [{"status": "ok", "request_id": "single-claim"}]

    def test_response_write_failure_recovers_without_reinvoking_handler(
        self, tmp_path: Path
    ) -> None:
        class FailingResponseWorker(IPCWorker):
            def _write_response_file(
                self, response_dir: Path, response: dict, response_file: str
            ) -> Path:
                raise OSError("synthetic response write failure")

        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        failing_worker = FailingResponseWorker()
        normal_worker = IPCWorker()
        failing_worker.send_command(cmd_dir, {"request_id": "write-failure"})
        handled = threading.Event()
        handler_calls = 0

        def handler(_cmd: dict) -> dict:
            nonlocal handler_calls
            handler_calls += 1
            handled.set()
            return {"status": "ok", "saved": True}

        stop_event = threading.Event()
        failing_thread = threading.Thread(
            target=failing_worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        failing_thread.start()
        assert handled.wait(timeout=2.0)
        time.sleep(0.05)
        stop_event.set()
        failing_thread.join(timeout=2.0)

        restart_stop = threading.Event()
        restart_thread = threading.Thread(
            target=normal_worker.run_loop,
            args=(cmd_dir, resp_dir, lambda _cmd: {"status": "unexpected"}),
            kwargs={"stop_event": restart_stop, "poll_interval": 0.01},
            daemon=True,
        )
        restart_thread.start()
        responses = normal_worker.poll_responses(resp_dir, timeout=2.0)
        restart_stop.set()
        restart_thread.join(timeout=2.0)

        assert handler_calls == 1
        assert responses == [{"status": "ok", "saved": True, "request_id": "write-failure"}]

    def test_unserializable_handler_response_becomes_indeterminate_error(
        self, tmp_path: Path
    ) -> None:
        worker = IPCWorker()
        cmd_dir = tmp_path / "commands"
        resp_dir = tmp_path / "responses"
        handler_calls = 0

        def handler(_cmd: dict) -> dict:
            nonlocal handler_calls
            handler_calls += 1
            return {"status": "ok", "value": object()}

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=worker.run_loop,
            args=(cmd_dir, resp_dir, handler),
            kwargs={"stop_event": stop_event, "poll_interval": 0.01},
            daemon=True,
        )
        loop_thread.start()
        worker.send_command(cmd_dir, {"request_id": "bad-response"})
        responses = worker.poll_responses(resp_dir, timeout=2.0)
        stop_event.set()
        loop_thread.join(timeout=2.0)

        assert handler_calls == 1
        assert responses
        assert responses[0]["request_id"] == "bad-response"
        assert responses[0]["status"] == "error"
        assert responses[0]["error"] == "invalid_handler_response"
        assert responses[0]["outcome"] == "indeterminate"
