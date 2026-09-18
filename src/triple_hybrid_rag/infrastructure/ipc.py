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

import fcntl
import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)


class IPCWorker:
    """File-based IPC for command/response exchange with worker processes.

    Commands and responses are JSON files exchanged through two directory trees:
    one for commands and one for responses. Atomic writes (write-to-temp then
    rename) prevent partial reads by the other side.

    Recovery never re-invokes a handler for claimed work. If a worker exits
    after entering handler code but before storing a response, restart emits an
    explicit indeterminate response. Recovery may redeliver a response whose
    commit marker was not stored. Polling consumes responses by deleting them;
    it does not provide durable consumer acknowledgement. Callers should
    de-duplicate by ``request_id`` and account for consumer failure after polling.
    """

    _INFLIGHT_DIR = ".inflight"
    _RECEIPTS_DIR = ".receipts"
    _ACKS_DIR = ".acks"
    _CLAIM_VERSION = 1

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
        within *timeout* seconds, returns an empty list.  The deletion is the
        public consumption contract, not a durable ack. A consumer crash after
        deletion can lose the response; worker recovery before the commit marker
        can redeliver it. Consumers should de-duplicate by ``request_id``.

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

    def read_response_receipts(
        self,
        response_dir: Path,
        timeout: float = 5.0,
    ) -> list[dict[str, Any]]:
        """Read responses through a durable receipt/ack lifecycle.

        Unlike ``poll_responses``, this method does not consume responses by
        deleting them. For each ordinary ``resp_<id>.json`` file, it writes a
        held ``.receipts/receipt_<id>.json`` envelope atomically and then
        removes the ordinary response file. It returns receipt entries shaped as
        ``{"receipt_id": id, "response": payload}``. Held receipts are
        returned again until ``ack_response`` persists an ack marker.
        """

        response_dir = Path(response_dir)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            receipts = self._read_response_receipts_once(response_dir)
            if receipts:
                return receipts
            time.sleep(0.05)
        return []

    def ack_response(self, response_dir: Path, receipt_id: str) -> Path:
        """Persistently acknowledge a durable response receipt.

        Ack is idempotent after the ack marker exists. Unknown receipt IDs are
        rejected instead of blindly deleting arbitrary files.
        """

        response_dir = Path(response_dir)
        self._validate_receipt_id(receipt_id)
        with self._exclusive_response_lock(response_dir):
            receipt_path = self._receipt_path(response_dir, receipt_id)
            ack_path = self._ack_path(response_dir, receipt_id)
            response_path = response_dir / self._response_file_name(receipt_id)
            if ack_path.exists():
                receipt_path.unlink(missing_ok=True)
                response_path.unlink(missing_ok=True)
                return ack_path
            if not receipt_path.exists():
                raise FileNotFoundError(f"No pending IPC receipt for {receipt_id!r}")
            self._replace_json(
                ack_path,
                {"receipt_id": receipt_id, "acked_at": time.time()},
            )
            receipt_path.unlink(missing_ok=True)
            response_path.unlink(missing_ok=True)
            return ack_path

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
        commands_dir.mkdir(parents=True, exist_ok=True)
        responses_dir.mkdir(parents=True, exist_ok=True)
        inflight_dir = commands_dir / self._INFLIGHT_DIR
        inflight_dir.mkdir(parents=True, exist_ok=True)
        lock_path = commands_dir / ".ipc.lock"

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            with self._exclusive_cycle_lock(lock_path) as lock_acquired:
                if lock_acquired:
                    self._recover_inflight(inflight_dir, responses_dir)
                    for f in sorted(commands_dir.glob("cmd_*.json")):
                        self._process_command(f, inflight_dir, responses_dir, handler)
            time.sleep(poll_interval)

    def _read_response_receipts_once(self, response_dir: Path) -> list[dict[str, Any]]:
        response_dir.mkdir(parents=True, exist_ok=True)
        receipts: list[dict[str, Any]] = []
        with self._exclusive_response_lock(response_dir):
            receipts_dir = response_dir / self._RECEIPTS_DIR
            receipts_dir.mkdir(parents=True, exist_ok=True)
            for receipt_path in sorted(receipts_dir.glob("receipt_*.json")):
                receipt_id = receipt_path.stem.removeprefix("receipt_")
                try:
                    self._validate_receipt_id(receipt_id)
                    ack_path = self._ack_path(response_dir, receipt_id)
                    response_path = response_dir / self._response_file_name(receipt_id)
                    if ack_path.exists():
                        receipt_path.unlink(missing_ok=True)
                        response_path.unlink(missing_ok=True)
                        continue
                    data = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if not isinstance(data, dict) or data.get("receipt_id") != receipt_id:
                        raise ValueError("invalid receipt envelope")
                    response = data.get("response")
                    if not isinstance(response, dict):
                        raise ValueError("receipt response must be an object")
                    receipts.append({"receipt_id": receipt_id, "response": response})
                except (json.JSONDecodeError, OSError, ValueError) as exc:
                    logger.warning(
                        "ipc_receipt_read_failed",
                        extra={"file": str(receipt_path), "error": str(exc)},
                    )
            for response_path in sorted(response_dir.glob("resp_*.json")):
                response_receipt_id = self._receipt_id_from_response_path(response_path)
                if response_receipt_id is None:
                    continue
                receipt_path = self._receipt_path(response_dir, response_receipt_id)
                ack_path = self._ack_path(response_dir, response_receipt_id)
                if ack_path.exists():
                    response_path.unlink(missing_ok=True)
                    continue
                if receipt_path.exists():
                    response_path.unlink(missing_ok=True)
                    continue
                try:
                    response = json.loads(response_path.read_text(encoding="utf-8"))
                    if not isinstance(response, dict):
                        raise ValueError("response must be an object")
                    self._replace_json(
                        receipt_path,
                        {
                            "receipt_id": response_receipt_id,
                            "response": response,
                            "received_at": time.time(),
                        },
                    )
                    response_path.unlink()
                    receipts.append({"receipt_id": response_receipt_id, "response": response})
                except (json.JSONDecodeError, OSError, ValueError) as exc:
                    logger.warning(
                        "ipc_response_receipt_failed",
                        extra={"file": str(response_path), "error": str(exc)},
                    )
        return receipts

    @contextmanager
    def _exclusive_response_lock(self, response_dir: Path) -> Iterator[None]:
        response_dir.mkdir(parents=True, exist_ok=True)
        lock_path = response_dir / ".ipc_response.lock"
        with lock_path.open("a", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _exclusive_cycle_lock(self, lock_path: Path) -> Iterator[bool]:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _process_command(
        self,
        command_path: Path,
        inflight_dir: Path,
        responses_dir: Path,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        command_id = self._command_id(command_path)
        raw_path = inflight_dir / f"raw_{command_id}.json"
        claim_path = inflight_dir / f"claim_{command_id}.json"
        try:
            command_path.rename(raw_path)
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.warning(
                "ipc_command_claim_failed",
                extra={"file": str(command_path), "error": str(exc)},
            )
            return

        try:
            raw_command = json.loads(raw_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            response = self._error_response(
                request_id=self._fallback_request_id(command_id),
                error="invalid_command_json",
                message=str(exc),
                outcome="failed",
            )
            self._complete_unstarted(raw_path, responses_dir, response, command_id=command_id)
            return
        except OSError as exc:
            logger.warning(
                "ipc_command_read_failed",
                extra={"file": str(raw_path), "error": str(exc)},
            )
            return

        if not isinstance(raw_command, dict):
            response = self._error_response(
                request_id=self._fallback_request_id(command_id),
                error="invalid_command",
                message="IPC commands must be JSON objects",
                outcome="failed",
            )
            self._complete_unstarted(raw_path, responses_dir, response, command_id=command_id)
            return

        request_id = self._request_id(raw_command, command_path)
        claim = {
            "_ipc_claim_version": self._CLAIM_VERSION,
            "state": "handler_may_have_started",
            "request_id": request_id,
            "command_file": command_path.name,
            "raw_file": raw_path.name,
            "command": raw_command,
            "claimed_at": time.time(),
        }
        try:
            self._replace_json(claim_path, claim)
        except OSError as exc:
            logger.warning(
                "ipc_command_claim_persist_failed",
                extra={"file": str(claim_path), "error": str(exc)},
            )
            return
        raw_path.unlink(missing_ok=True)

        try:
            response = handler(raw_command)
        except Exception as exc:  # noqa: BLE001 - handler failures must become IPC responses.
            response = self._error_response(
                request_id=request_id,
                error="handler_failed",
                message=str(exc),
                outcome="indeterminate",
            )
        if not isinstance(response, dict):
            response = self._error_response(
                request_id=request_id,
                error="invalid_handler_response",
                message="IPC handlers must return JSON objects",
                outcome="indeterminate",
            )
        response = self._correlate_response(response, request_id)
        if not self._is_json_serializable(response):
            response = self._error_response(
                request_id=request_id,
                error="invalid_handler_response",
                message="IPC handler response must be JSON serializable",
                outcome="indeterminate",
            )
        self._complete_claim(claim_path, responses_dir, response, command_id=command_id)

    def _recover_inflight(self, inflight_dir: Path, responses_dir: Path) -> None:
        claimed_command_ids = set()
        for claim_path in sorted(inflight_dir.glob("claim_*.json")):
            command_id = claim_path.stem.removeprefix("claim_")
            claimed_command_ids.add(command_id)
            try:
                claim = json.loads(claim_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                response = self._error_response(
                    request_id=self._fallback_request_id(command_id),
                    error="invalid_command_json",
                    message=str(exc),
                    outcome="failed",
                )
                self._complete_claim(claim_path, responses_dir, response, command_id=command_id)
                continue
            except OSError as exc:
                logger.warning(
                    "ipc_inflight_recovery_read_failed",
                    extra={"file": str(claim_path), "error": str(exc)},
                )
                continue

            raw_path = inflight_dir / f"raw_{command_id}.json"
            if not isinstance(claim, dict) or not self._is_lifecycle_claim(claim):
                response = self._error_response(
                    request_id=self._fallback_request_id(command_id),
                    error="invalid_claim",
                    message="IPC claim file is not a valid lifecycle envelope",
                    outcome="failed",
                )
                self._complete_claim(claim_path, responses_dir, response, command_id=command_id)
                raw_path.unlink(missing_ok=True)
                continue

            if claim.get("response_committed") is True:
                claim_path.unlink(missing_ok=True)
                raw_path.unlink(missing_ok=True)
                continue

            if isinstance(claim.get("response"), dict):
                request_id = self._claim_request_id(claim, command_id)
                response = self._correlate_response(claim["response"], request_id)
                self._complete_claim(claim_path, responses_dir, response, command_id=command_id)
                raw_path.unlink(missing_ok=True)
                continue

            request_id = self._claim_request_id(claim, command_id)
            response = self._error_response(
                request_id=request_id,
                error="indeterminate_command",
                message="Worker restarted with in-flight work; handler outcome is unknown",
                outcome="indeterminate",
            )
            self._complete_claim(claim_path, responses_dir, response, command_id=command_id)
            raw_path.unlink(missing_ok=True)

        for raw_path in sorted(inflight_dir.glob("raw_*.json")):
            command_id = raw_path.stem.removeprefix("raw_")
            if command_id in claimed_command_ids:
                raw_path.unlink(missing_ok=True)
                continue
            self._restore_unstarted_command(raw_path, command_id)

    def _complete_claim(
        self,
        claim_path: Path,
        responses_dir: Path,
        response: dict[str, Any],
        *,
        command_id: str,
    ) -> None:
        try:
            existing_claim: dict[str, Any] = {}
            if claim_path.exists():
                try:
                    parsed = json.loads(claim_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and self._is_lifecycle_claim(parsed):
                        existing_claim = parsed
                except json.JSONDecodeError:
                    existing_claim = {}
            response_file = self._response_file_name(command_id)
            self._replace_json(
                claim_path,
                {
                    **existing_claim,
                    "_ipc_claim_version": self._CLAIM_VERSION,
                    "state": "response_pending",
                    "response": response,
                    "response_file": response_file,
                    "response_committed": False,
                    "responded_at": time.time(),
                },
            )
            with self._exclusive_response_lock(responses_dir):
                response_path = self._write_response_file(responses_dir, response, response_file)
            self._replace_json(
                claim_path,
                {
                    **existing_claim,
                    "_ipc_claim_version": self._CLAIM_VERSION,
                    "state": "responded",
                    "response": response,
                    "response_file": response_path.name,
                    "response_committed": True,
                    "responded_at": time.time(),
                },
            )
            claim_path.unlink()
        except OSError as exc:
            logger.warning(
                "ipc_response_write_failed",
                extra={"file": str(claim_path), "error": str(exc)},
            )

    def _command_id(self, command_path: Path) -> str:
        return command_path.stem.removeprefix("cmd_")

    def _fallback_request_id(self, command_id: str) -> str:
        return f"cmd_{command_id}"

    def _response_file_name(self, command_id: str) -> str:
        return f"resp_{command_id}.json"

    def _receipt_path(self, response_dir: Path, receipt_id: str) -> Path:
        self._validate_receipt_id(receipt_id)
        return response_dir / self._RECEIPTS_DIR / f"receipt_{receipt_id}.json"

    def _ack_path(self, response_dir: Path, receipt_id: str) -> Path:
        self._validate_receipt_id(receipt_id)
        return response_dir / self._ACKS_DIR / f"ack_{receipt_id}.json"

    def _receipt_id_from_response_path(self, response_path: Path) -> str | None:
        if not response_path.name.startswith("resp_") or response_path.suffix != ".json":
            return None
        receipt_id = response_path.stem.removeprefix("resp_")
        try:
            self._validate_receipt_id(receipt_id)
        except ValueError:
            logger.warning("ipc_unsafe_receipt_id", extra={"file": str(response_path)})
            return None
        return receipt_id

    def _validate_receipt_id(self, receipt_id: str) -> None:
        if not receipt_id:
            raise ValueError("IPC receipt id must not be empty")
        if any(not (character.isalnum() or character in {"_", "-"}) for character in receipt_id):
            raise ValueError("IPC receipt id contains unsafe characters")

    def _is_lifecycle_claim(self, payload: dict[str, Any]) -> bool:
        return payload.get("_ipc_claim_version") == self._CLAIM_VERSION

    def _claim_request_id(self, claim: dict[str, Any], command_id: str) -> str:
        if "request_id" not in claim:
            return self._fallback_request_id(command_id)
        request_id = claim["request_id"]
        if isinstance(request_id, str):
            return request_id
        try:
            return json.dumps(request_id, sort_keys=True, separators=(",", ":"))
        except TypeError:
            return str(request_id)

    def _restore_unstarted_command(self, raw_path: Path, command_id: str) -> None:
        command_path = raw_path.parent.parent / f"cmd_{command_id}.json"
        try:
            os.replace(raw_path, command_path)
        except OSError as exc:
            logger.warning(
                "ipc_unstarted_command_restore_failed",
                extra={"file": str(raw_path), "error": str(exc)},
            )

    def _complete_unstarted(
        self,
        raw_path: Path,
        responses_dir: Path,
        response: dict[str, Any],
        *,
        command_id: str,
    ) -> None:
        try:
            with self._exclusive_response_lock(responses_dir):
                self._write_response_file(
                    responses_dir, response, self._response_file_name(command_id)
                )
            raw_path.unlink()
        except OSError as exc:
            logger.warning(
                "ipc_unstarted_response_write_failed",
                extra={"file": str(raw_path), "error": str(exc)},
            )

    def _request_id(self, cmd: dict[str, Any], command_path: Path) -> str:
        if "request_id" not in cmd:
            return command_path.stem
        request_id = cmd["request_id"]
        if isinstance(request_id, str):
            return request_id
        try:
            return json.dumps(request_id, sort_keys=True, separators=(",", ":"))
        except TypeError:
            return str(request_id)

    def _is_json_serializable(self, response: dict[str, Any]) -> bool:
        try:
            json.dumps(response)
        except TypeError:
            return False
        return True

    def _correlate_response(self, response: dict[str, Any], request_id: str) -> dict[str, Any]:
        return {**response, "request_id": request_id}

    def _error_response(
        self,
        *,
        request_id: str,
        error: str,
        message: str,
        outcome: str,
    ) -> dict[str, Any]:
        return {
            "status": "error",
            "error": error,
            "message": message,
            "outcome": outcome,
            "request_id": request_id,
        }

    def _replace_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def _write_response(
        self,
        response_dir: Path,
        response: dict[str, Any],
    ) -> Path:
        """Atomically write a response file (internal helper)."""
        file_id = uuid4().hex
        return self._write_response_file(response_dir, response, f"resp_{file_id}.json")

    def _write_response_file(
        self,
        response_dir: Path,
        response: dict[str, Any],
        response_file: str,
    ) -> Path:
        """Atomically write a response file with a deterministic name."""
        response_dir = Path(response_dir)
        response_dir.mkdir(parents=True, exist_ok=True)
        receipt_id = self._receipt_id_from_response_path(Path(response_file))
        if receipt_id is None:
            raise ValueError("IPC response file name must be a safe deterministic receipt id")
        final = response_dir / response_file
        if self._ack_path(response_dir, receipt_id).exists():
            final.unlink(missing_ok=True)
            return final
        if self._receipt_path(response_dir, receipt_id).exists():
            final.unlink(missing_ok=True)
            return final
        if final.exists():
            return final
        tmp = response_dir / f".{response_file}.{uuid4().hex}.tmp"
        tmp.write_text(json.dumps(response), encoding="utf-8")
        os.replace(tmp, final)
        return final
