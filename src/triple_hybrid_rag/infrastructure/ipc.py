"""File-based IPC for worker processes.

Features:
- JSON command/response exchange via the filesystem.
- Atomic writes via temp-file rename to avoid partial reads.
- Polling-based response collection with configurable timeout.
- Continuous command processing loop for worker processes.

Usage:
    worker = IPCWorker()

    # Side A: send a command
    cmd_path = worker.send_command(Path("/tmp/commands"), {"action": "embed", "text": "hello"})

    # Side B: process commands in a loop
    def handler(cmd: dict) -> dict:
        return {"status": "ok", "result": ...}
    worker.run_loop(Path("/tmp/commands"), Path("/tmp/responses"), handler, stop_event=stop_event)

    # Side A: collect responses
    responses = worker.poll_responses(Path("/tmp/responses"))
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)


class IPCWorker:
    """File-based IPC for command/response exchange with worker processes.

    Commands and responses are JSON files exchanged through two directory trees:
    one for commands and one for responses. Atomic writes (write-to-temp then
    rename) prevent partial reads by the other side.
    """

    def send_command(self, command_dir: Path, cmd: dict[str, Any]) -> Path:
        """Write a command file to *command_dir* and return the file path.

        Creates the directory (and parents) if it does not exist.
        The file is written atomically via a temporary file rename.
        """
        command_dir = Path(command_dir)
        command_dir.mkdir(parents=True, exist_ok=True)
        file_id = uuid4().hex
        tmp = command_dir / f".cmd_{file_id}.tmp"
        final = command_dir / f"cmd_{file_id}.json"
        tmp.write_text(json.dumps(cmd), encoding="utf-8")
        tmp.rename(final)
        return final

    def poll_responses(
        self,
        response_dir: Path,
        timeout: float = 5.0,
    ) -> list[dict[str, Any]]:
        """Poll *response_dir* for response files and return parsed results.

        Reads all ``resp_*.json`` files found, deletes them after successful
        parsing, and returns their contents as a list.  If no files are found
        within *timeout* seconds, returns an empty list.

        Args:
            response_dir: Directory to scan for response files.
            timeout: Maximum seconds to wait for at least one response.

        Returns:
            List of parsed response dicts (may be empty on timeout).
        """
        response_dir = Path(response_dir)
        deadline = time.monotonic() + timeout
        results: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            for f in sorted(response_dir.glob("resp_*.json")):
                try:
                    data: dict[str, Any] = json.loads(f.read_text(encoding="utf-8"))
                    f.unlink()
                    results.append(data)
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning(
                        "ipc_response_read_failed",
                        extra={"file": str(f), "error": str(exc)},
                    )
            if results:
                break
            time.sleep(0.05)
        return results

    def run_loop(
        self,
        commands_dir: Path,
        responses_dir: Path,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        poll_interval: float = 0.1,
        stop_event: Any = None,
    ) -> None:
        """Process incoming commands and write responses via *handler*.

        This is a **blocking** loop intended to run in a dedicated thread
        (e.g. via ``threading.Thread`` or ``asyncio.to_thread``).  It
        continuously polls *commands_dir* for ``cmd_*.json`` files, passes
        the parsed dict to *handler*, and writes the returned dict as a
        response file in *responses_dir*.

        Args:
            commands_dir: Directory monitored for command files.
            responses_dir: Directory where response files are written.
            handler: Callable that receives a command dict and returns a
                response dict.
            poll_interval: Seconds between polls when no commands are present.
            stop_event: Optional object with an ``is_set()`` method (e.g.
                ``threading.Event`` or ``asyncio.Event``).  When set, the
                loop exits after the current iteration.
        """
        commands_dir = Path(commands_dir)
        responses_dir = Path(responses_dir)
        responses_dir.mkdir(parents=True, exist_ok=True)

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            for f in sorted(commands_dir.glob("cmd_*.json")):
                try:
                    cmd: dict[str, Any] = json.loads(f.read_text(encoding="utf-8"))
                    f.unlink()
                    response = handler(cmd)
                    self._write_response(responses_dir, response)
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning(
                        "ipc_command_failed",
                        extra={"file": str(f), "error": str(exc)},
                    )
            time.sleep(poll_interval)

    def _write_response(
        self,
        response_dir: Path,
        response: dict[str, Any],
    ) -> Path:
        """Atomically write a response file (internal helper)."""
        response_dir = Path(response_dir)
        response_dir.mkdir(parents=True, exist_ok=True)
        file_id = uuid4().hex
        tmp = response_dir / f".resp_{file_id}.tmp"
        final = response_dir / f"resp_{file_id}.json"
        tmp.write_text(json.dumps(response), encoding="utf-8")
        tmp.rename(final)
        return final
