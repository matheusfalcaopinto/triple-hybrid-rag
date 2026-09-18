"""Explicit local HTTPS proof using a temporary certificate and synthetic database."""

from __future__ import annotations

import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


def test_packaged_server_tls(tmp_path):
    database_url = os.environ.get("THR_TLS_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("THR_TLS_TEST_DATABASE_URL must select a synthetic runtime database")
    if not shutil.which("openssl"):
        pytest.skip("openssl is required to generate the temporary test certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1,DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = dict(os.environ)
    env.update(
        DATABASE_URL=database_url,
        RAG_CONFIG_TOML_PATH=str(tmp_path / "absent.toml"),
        THR_DASHBOARD_DOCUMENT_STORAGE_DIR=str(tmp_path / "documents"),
        RAG_MCP_ENABLED="false",
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
    )
    with (tmp_path / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "triple_hybrid_rag.dev",
                "--serve",
                "--port",
                str(port),
                "--ssl-certfile",
                str(cert),
                "--ssl-keyfile",
                str(key),
            ],
            cwd=tmp_path,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(
                verify=ssl.create_default_context(cafile=str(cert)), timeout=2
            ) as client:
                deadline = time.monotonic() + 20
                while True:
                    assert process.poll() is None, "HTTPS server exited before becoming ready"
                    try:
                        response = client.get(f"https://127.0.0.1:{port}/")
                        break
                    except httpx.ConnectError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
                assert response.status_code == 200
                assert "text/html" in response.headers["content-type"]
                assert client.get(f"https://127.0.0.1:{port}/api/auth/me").status_code == 401
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
