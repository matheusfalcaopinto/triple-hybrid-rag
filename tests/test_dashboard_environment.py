"""Dashboard configuration must not mutate other application entry points."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


def _load_bootstrap(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = Path(__file__).resolve().parents[1] / "dashboard/backend/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("isolated_dashboard_bootstrap", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dashboard_import_does_not_export_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    import dotenv

    load_dotenv = Mock()
    monkeypatch.setattr(dotenv, "load_dotenv", load_dotenv)
    before = dict(os.environ)
    _load_bootstrap(monkeypatch)
    load_dotenv.assert_not_called()
    assert dict(os.environ) == before


def test_dashboard_specific_settings_preserve_dotenv_and_environment_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _load_bootstrap(monkeypatch)
    monkeypatch.setattr(module, "_PROJECT_ROOT", tmp_path)
    key = "THR_DASHBOARD_INGESTION_MAX_ACTIVE_JOBS"
    monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(f"{key}=2\n", encoding="utf-8")
    assert module.dashboard_environment_value(key) == "2"
    assert key not in os.environ
    monkeypatch.setenv(key, "5")
    assert module.dashboard_environment_value(key) == "5"
    monkeypatch.setenv(key, "")
    assert module.dashboard_environment_value(key) == ""


def test_missing_dashboard_settings_use_explicit_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _load_bootstrap(monkeypatch)
    monkeypatch.setattr(module, "_PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("THR_TEST_UNCONFIGURED_SETTING", raising=False)
    assert module.dashboard_environment_value("THR_TEST_UNCONFIGURED_SETTING") is None
    assert (
        module.dashboard_environment_value("THR_TEST_UNCONFIGURED_SETTING", "fallback")
        == "fallback"
    )
