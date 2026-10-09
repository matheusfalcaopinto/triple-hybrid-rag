"""Offline contract for the standalone Cartesia connection diagnostic."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import runpy
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus, urlparse

import pytest
from websockets.asyncio import client
from websockets.asyncio.server import ServerConnection, serve

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "debug_stt_connection.py"
SECRET = "synthetic+key/with=encoding"


def _load(monkeypatch: pytest.MonkeyPatch, key: str | None = SECRET) -> ModuleType:
    if key is None:
        monkeypatch.delenv("CARTESIA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("CARTESIA_API_KEY", key)
    spec = importlib.util.spec_from_file_location("stt_diagnostic_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Connection:
    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure
        self.sent: list[str | bytes] = []
        self.closed = False

    async def __aenter__(self) -> _Connection:
        if self.failure is not None:
            raise self.failure
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.closed = True

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)


def test_import_without_credentials_has_no_exit_or_logging_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured: list[dict[str, Any]] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: configured.append(kw))
    module = _load(monkeypatch, None)
    assert callable(module.test_connect)
    assert configured == []


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "", " \t\n"])
async def test_missing_credentials_fail_without_connecting(
    monkeypatch: pytest.MonkeyPatch, key: str | None,
) -> None:
    calls: list[bool] = []

    def unexpected(*args: object, **kwargs: object) -> None:
        calls.append(True)
        raise AssertionError("missing credentials must not connect")

    monkeypatch.setattr(client, "connect", unexpected)
    module = _load(monkeypatch, key)
    assert await module.test_connect() == 1
    assert calls == []


@pytest.mark.asyncio
async def test_connection_uses_header_auth_and_preserves_audio_parameters(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}
    connection = _Connection()

    def connect(url: str, **kwargs: Any) -> _Connection:
        captured.update(url=url, **kwargs)
        logger = kwargs.get("logger", logging.getLogger("websockets.client"))
        logger.debug("handshake %s %s", url, kwargs.get("additional_headers"))
        return connection

    monkeypatch.setattr(client, "connect", connect)
    caplog.set_level(logging.DEBUG)
    module = _load(monkeypatch, f"  {SECRET}  ")
    assert await module.test_connect() == 0
    assert connection.closed
    assert connection.sent == []  # A handshake probe must not send bogus audio/control data.
    query = parse_qs(urlparse(captured["url"]).query)
    assert "api_key" not in query
    assert query["model"] == ["ink-whisper"]
    assert query["encoding"] == ["pcm_s16le"]
    assert query["sample_rate"] == ["8000"]
    assert query["language"] == ["pt"]
    assert query["cartesia_version"] == ["2025-04-16"]
    headers = captured["additional_headers"]
    assert headers["Authorization"] == f"Bearer {SECRET}"
    assert captured["open_timeout"] == 10
    assert captured["close_timeout"] == 5
    output = capsys.readouterr()
    diagnostics = output.out + output.err + caplog.text
    assert "transcription" in diagnostics.lower()
    for form in (SECRET, quote(SECRET, safe=""), quote_plus(SECRET)):
        assert form not in diagnostics


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [RuntimeError, TimeoutError, OSError])
async def test_connection_errors_fail_without_secret_or_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    failure_type: type[Exception],
) -> None:
    connection = _Connection(failure_type(f"secret={SECRET} {quote_plus(SECRET)}"))
    monkeypatch.setattr(client, "connect", lambda *args, **kw: connection)
    module = _load(monkeypatch)
    assert await module.test_connect() == 1
    output = capsys.readouterr()
    diagnostics = output.out + output.err
    assert SECRET not in diagnostics
    assert quote_plus(SECRET) not in diagnostics
    assert "Traceback" not in diagnostics
    assert failure_type.__name__ in diagnostics


@pytest.mark.asyncio
async def test_cancellation_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = _Connection(asyncio.CancelledError())
    monkeypatch.setattr(client, "connect", lambda *args, **kw: connection)
    module = _load(monkeypatch)
    with pytest.raises(asyncio.CancelledError):
        await module.test_connect()


@pytest.mark.parametrize("status", [0, 1])
def test_main_propagates_probe_status(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    module = _load(monkeypatch)

    async def probe() -> int:
        return status

    monkeypatch.setattr(module, "test_connect", probe)
    assert module.main() == status


@pytest.mark.parametrize("failure", [False, True])
def test_direct_script_exit_status(monkeypatch: pytest.MonkeyPatch, failure: bool) -> None:
    monkeypatch.setenv("CARTESIA_API_KEY", SECRET)
    connection = _Connection(OSError("synthetic connection error") if failure else None)
    monkeypatch.setattr(client, "connect", lambda *args, **kw: connection)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert stopped.value.code == int(failure)


@pytest.mark.asyncio
async def test_actual_websocket_client_handshake_closes_without_key_logging(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[tuple[str, str]] = []
    messages: list[str | bytes] = []
    finished = asyncio.Event()
    server_logger = logging.Logger("synthetic.stt.server")
    server_logger.disabled = True  # The synthetic peer receives the test credential.

    async def handler(connection: ServerConnection) -> None:
        assert connection.request is not None
        requests.append((
            connection.request.path, connection.request.headers["Authorization"],
        ))
        async for message in connection:
            messages.append(message)
        finished.set()

    caplog.set_level(logging.DEBUG)
    module = _load(monkeypatch)
    async with serve(handler, "127.0.0.1", 0, logger=server_logger) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        monkeypatch.setattr(module, "WS_URL", f"ws://127.0.0.1:{port}/stt/websocket")
        assert await module.test_connect() == 0
        await asyncio.wait_for(finished.wait(), timeout=2)

    assert len(requests) == 1
    assert requests[0][1] == f"Bearer {SECRET}"
    assert "api_key" not in parse_qs(urlparse(requests[0][0]).query)
    assert messages == []
    output = capsys.readouterr()
    for form in (SECRET, quote(SECRET, safe=""), quote_plus(SECRET)):
        assert form not in output.out + output.err + caplog.text
