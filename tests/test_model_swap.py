"""Deterministic tests for explicit model variant swapping."""

from __future__ import annotations

import importlib.util
import sys
import types
from collections.abc import Iterable
from pathlib import Path

import pytest

from triple_hybrid_rag import cli
from triple_hybrid_rag.config import RAGConfig


def _load_model_swap_module() -> types.ModuleType:
    module_name = "triple_hybrid_rag.core.model_swap"
    module_path = Path(__file__).resolve().parents[1] / "src/triple_hybrid_rag/core/model_swap.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load model_swap.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


model_swap = _load_model_swap_module()
ModelPreflightError = model_swap.ModelPreflightError
ModelSwapDisabledError = model_swap.ModelSwapDisabledError
ModelSwapManager = model_swap.ModelSwapManager


class FakeModelBackend:
    def __init__(self, available: Iterable[str], downloaded: Iterable[str] = ()) -> None:
        self._available = set(available)
        self._downloaded = set(downloaded)
        self.download_calls: list[str] = []

    def available_models(self) -> Iterable[str]:
        return sorted(self._available)

    def is_downloaded(self, model_id: str) -> bool:
        return model_id in self._downloaded

    def download_model(self, model_id: str) -> None:
        self.download_calls.append(model_id)
        self._downloaded.add(model_id)


def _config(**overrides: object) -> RAGConfig:
    return RAGConfig(_env_file=None, **overrides)


def test_model_swapping_is_disabled_by_default() -> None:
    manager = ModelSwapManager(_config())

    preflight = manager.preflight_check("llama3.1")

    assert preflight.enabled is False
    assert preflight.ok is False
    with pytest.raises(ModelSwapDisabledError):
        manager.download_model("llama3.1")


def test_download_model_uses_explicit_backend_without_live_downloads() -> None:
    backend = FakeModelBackend(available=["cheap", "expensive"])
    manager = ModelSwapManager(
        _config(
            rag_model_swap_enabled=True,
            rag_model_swap_allowed_models="cheap,expensive",
            rag_active_model_variant="cheap",
        ),
        backend=backend,
    )

    result = manager.download_model("expensive")

    assert result.ok is True
    assert result.downloaded is True
    assert backend.download_calls == ["expensive"]
    assert "expensive" in manager.state.downloaded_models


def test_swap_model_drains_requests_before_changing_active_state() -> None:
    manager = ModelSwapManager(
        _config(
            rag_model_swap_enabled=True,
            rag_model_swap_allowed_models="cheap,expensive",
            rag_active_model_variant="cheap",
        )
    )
    manager.state.active_requests = 3

    def drain_without_sleep() -> int:
        drained = manager.state.active_requests
        manager.state.active_requests = 0
        manager.state.drained_requests += drained
        return drained

    manager.drain_requests = drain_without_sleep  # type: ignore[method-assign]

    result = manager.swap_model("cheap", "expensive")

    assert result.status == "swapped"
    assert result.active_model == "expensive"
    assert result.previous_model == "cheap"
    assert result.drained_requests == 3
    assert manager.state.active_requests == 0


def test_rollback_restores_previous_model_after_swap() -> None:
    manager = ModelSwapManager(
        _config(
            rag_model_swap_enabled=True,
            rag_model_swap_allowed_models="cheap,expensive",
            rag_active_model_variant="cheap",
        )
    )

    manager.swap_model("cheap", "expensive")
    rollback = manager.rollback_model()

    assert rollback.status == "rolled_back"
    assert rollback.active_model == "cheap"
    assert rollback.previous_model == "expensive"


def test_swap_rejects_unexpected_source_model() -> None:
    manager = ModelSwapManager(
        _config(
            rag_model_swap_enabled=True,
            rag_model_swap_allowed_models="cheap,expensive",
            rag_active_model_variant="cheap",
        )
    )

    with pytest.raises(ModelPreflightError, match="active model"):
        manager.swap_model("other", "expensive")


def test_cli_model_status_reports_disabled_default(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli._build_parser().parse_args(["model", "status"])

    cli._run_model(args)

    output = capsys.readouterr().out
    assert "Model swapping enabled: false" in output
    assert "Active model:" in output


def test_cli_model_swap_requires_enabled_admin_action(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli._build_parser().parse_args(["model", "swap", "llama3.1"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_model(args)

    assert exc_info.value.code == 2
    output = capsys.readouterr().err
    assert "Model swap rejected" in output
