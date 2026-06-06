"""Tests for IPCWorker file-based IPC."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from triple_hybrid_rag.infrastructure.ipc import IPCWorker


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
