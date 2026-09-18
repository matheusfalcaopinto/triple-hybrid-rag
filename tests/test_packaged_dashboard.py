"""Installed dashboard mode must not bootstrap unrelated infrastructure."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from triple_hybrid_rag import dev


def test_packaged_mode_uses_single_server(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(dev, "FRONTEND_DIR", tmp_path)
    monkeypatch.setattr(
        "triple_hybrid_rag.dashboard_server.serve", lambda **kwargs: called.append(kwargs)
    )
    monkeypatch.setattr(
        dev,
        "_start_infrastructure",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected Compose")),
    )
    assert dev.main(["--port", "8019"]) == 0
    assert called == [{"host": "127.0.0.1", "port": 8019}]


def test_development_frontend_failure_stops_started_backend(monkeypatch, tmp_path):
    (tmp_path / "package.json").write_text("{}")
    monkeypatch.setattr(dev, "FRONTEND_DIR", tmp_path)
    for name in ("_start_infrastructure", "_wait_for_postgres", "_install_frontend_dependencies"):
        monkeypatch.setattr(dev, name, lambda: None)
    monkeypatch.setattr(dev, "_ensure_command_exists", lambda command: None)
    backend = object()
    stopped = []

    def start(name, command, cwd):
        if name == "frontend":
            raise OSError("synthetic process failure")
        return backend

    monkeypatch.setattr(dev, "_start_process", start)
    monkeypatch.setattr(dev, "_stop_process", lambda name, process: stopped.append((name, process)))
    with pytest.raises(OSError):
        dev.main([])
    assert stopped == [("backend", backend)]


def test_packaged_tls_requires_certificate_and_key(monkeypatch, tmp_path):
    monkeypatch.setattr(dev, "FRONTEND_DIR", tmp_path)
    with pytest.raises(ValueError, match="Both"):
        dev.main(["--ssl-certfile", "certificate.pem"])


def test_editable_server_selects_checkout_dashboard_outside_checkout(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    stale = tmp_path / "dashboard"
    (stale / "backend").mkdir(parents=True)
    (stale / "__init__.py").write_text("")
    (stale / "backend/__init__.py").write_text("")
    (stale / "backend/main.py").write_text("raise AssertionError('stale wheel selected')")
    environment = {**os.environ, "PYTHONPATH": str(repo / "src")}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from triple_hybrid_rag.dashboard_server import _load_dashboard_module; "
            "print(_load_dashboard_module().__file__)",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert str(repo / "dashboard/backend/main.py") in result.stdout
