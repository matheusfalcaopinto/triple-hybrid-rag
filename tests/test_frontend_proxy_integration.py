from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from textwrap import dedent
from uuid import uuid4

import httpx
import pytest
import websockets

ROOT = Path(__file__).resolve().parents[1]
NGINX_CONF = ROOT / "frontend" / "frontend-mookup" / "nginx.conf"
UPSTREAM_SCRIPT = dedent(
    r"""
    import base64
    import hashlib
    import socket

    GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def read_headers(conn):
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
        return data.decode("latin1")

    def request_path(headers):
        first_line = headers.splitlines()[0]
        return first_line.split(" ", 2)[1]

    def header_value(headers, name):
        prefix = f"{name.lower()}:"
        for line in headers.splitlines():
            if line.lower().startswith(prefix):
                return line.split(":", 1)[1].strip()
        return ""

    def send_http(conn, body=b"upstream-ok\n"):
        response = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/plain\r\n"
            + f"Content-Length: {len(body)}\r\n".encode()
            + b"Connection: close\r\n"
            b"\r\n"
            + body
        )
        conn.sendall(response)

    def send_ws_accept(conn, headers):
        key = ""
        for line in headers.splitlines():
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
                break
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        conn.sendall(
            (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n"
                "\r\n"
            ).encode("ascii")
        )

    def read_ws_text(conn):
        header = conn.recv(2)
        if len(header) != 2:
            return ""
        length = header[1] & 0x7F
        if length == 126:
            length = int.from_bytes(conn.recv(2), "big")
        elif length == 127:
            length = int.from_bytes(conn.recv(8), "big")
        mask = conn.recv(4)
        payload = bytearray(conn.recv(length))
        for index, value in enumerate(payload):
            payload[index] = value ^ mask[index % 4]
        return payload.decode()

    def send_ws_text(conn, text):
        payload = text.encode()
        if len(payload) < 126:
            header = bytes([0x81, len(payload)])
        elif len(payload) < 65536:
            header = bytes([0x81, 126]) + len(payload).to_bytes(2, "big")
        else:
            header = bytes([0x81, 127]) + len(payload).to_bytes(8, "big")
        conn.sendall(header + payload)

    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", 8000))
    server.listen(16)
    print("ready", flush=True)

    while True:
        conn, _addr = server.accept()
        with conn:
            headers = read_headers(conn)
            if "Upgrade: websocket" in headers:
                send_ws_accept(conn, headers)
                message = read_ws_text(conn)
                send_ws_text(conn, f"echo:{message}")
            elif request_path(headers) == "/api/forwarded-for":
                send_http(conn, (header_value(headers, "X-Forwarded-For") + "\n").encode())
            else:
                send_http(conn)
    """
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_FRONTEND_PROXY_INTEGRATION") != "1",
        reason="set RUN_FRONTEND_PROXY_INTEGRATION=1 to run Docker nginx proxy integration",
    ),
]


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["docker", *args],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if check and result.returncode != 0:
        command = " ".join(("docker", *args))
        raise AssertionError(
            f"{command} failed with exit {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


@contextmanager
def _docker_network() -> Iterator[str]:
    network_name = f"voice-agent-v5-proxy-net-{os.getpid()}-{uuid4().hex[:8]}"
    _docker("network", "create", network_name)
    try:
        yield network_name
    finally:
        _docker("network", "rm", network_name, check=False)


@contextmanager
def _upstream_container(network_name: str) -> Iterator[str]:
    container_name = f"voice-agent-v5-proxy-upstream-{os.getpid()}-{uuid4().hex[:8]}"
    try:
        _docker(
            "run",
            "-d",
            "--name",
            container_name,
            "--network",
            network_name,
            "--network-alias",
            "control-plane",
            "--pull",
            "never",
            "python:3.12-slim",
            "python",
            "-u",
            "-c",
            UPSTREAM_SCRIPT,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            logs = _docker("logs", container_name).stdout
            if "ready" in logs:
                yield container_name
                return
            time.sleep(0.2)
        raise AssertionError(f"upstream container {container_name} did not become ready")
    finally:
        _docker("rm", "-f", container_name, check=False)


@contextmanager
def _nginx_container(network_name: str) -> Iterator[int]:
    container_name = f"voice-agent-v5-nginx-proxy-{os.getpid()}-{uuid4().hex[:8]}"
    try:
        result = _docker(
            "run",
            "-d",
            "--name",
            container_name,
            "--network",
            network_name,
            "-p",
            "127.0.0.1::80",
            "-v",
            f"{NGINX_CONF}:/etc/nginx/conf.d/default.conf:ro",
            "--pull",
            "never",
            "nginx:alpine",
        )
        assert result.stdout.strip(), result.stderr
        port_result = _docker("port", container_name, "80/tcp")
        port = int(port_result.stdout.rsplit(":", maxsplit=1)[-1].strip())
        _wait_for_nginx(port)
        yield port
    finally:
        _docker("rm", "-f", container_name, check=False)


def _wait_for_nginx(port: int) -> None:
    deadline = time.monotonic() + 20
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1)
            if response.status_code == 200:
                return
        except Exception as exc:
            last_error = exc
        time.sleep(0.25)
    raise AssertionError(f"nginx did not become ready on port {port}: {last_error}")


async def _assert_websocket_roundtrip(port: int) -> None:
    async with websockets.connect(
        f"ws://127.0.0.1:{port}/api/simulations/test-sim/voice/ws",
        open_timeout=5,
    ) as websocket:
        assert websocket.response.status_code == 101
        await websocket.send("ping")
        assert await websocket.recv() == "echo:ping"


def test_frontend_nginx_proxies_api_http_and_websocket_upgrade() -> None:
    _docker("version")
    with _docker_network() as network_name:
        with _upstream_container(network_name):
            with _nginx_container(network_name) as port:
                response = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=5)
                assert response.status_code == 200
                assert response.text == "upstream-ok\n"

                asyncio.run(_assert_websocket_roundtrip(port))


def test_frontend_nginx_proxy_health_path_still_served_by_nginx() -> None:
    _docker("version")
    with _docker_network() as network_name:
        with _upstream_container(network_name):
            with _nginx_container(network_name) as port:
                response = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=5)
                assert response.status_code == 200
                assert response.text == "healthy\n"


def test_frontend_nginx_appends_forwarded_for_chain_for_api_proxy() -> None:
    _docker("version")
    with _docker_network() as network_name:
        with _upstream_container(network_name):
            with _nginx_container(network_name) as port:
                response = httpx.get(
                    f"http://127.0.0.1:{port}/api/forwarded-for",
                    headers={"X-Forwarded-For": "198.51.100.10"},
                    timeout=5,
                )

    assert response.status_code == 200
    forwarded_for = [part.strip() for part in response.text.split(",")]
    assert forwarded_for[0] == "198.51.100.10"
    assert len(forwarded_for) >= 2
    assert forwarded_for[-1]
    assert forwarded_for[-1] != "198.51.100.10"
