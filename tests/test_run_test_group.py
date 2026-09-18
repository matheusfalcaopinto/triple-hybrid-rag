from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Protocol, cast

import pytest


class RunTestGroupModule(Protocol):
    REPO_ROOT: Path
    TESTS_ROOT: Path
    DASHBOARD_TESTS_ROOT: Path
    subprocess: ModuleType
    sys: ModuleType

    def pytest_expression_for_group(self, group: str) -> str: ...

    def build_pytest_command(self, group: str, *, block_network: bool = False) -> list[str]: ...

    def main(self) -> int: ...


def _load_script_module() -> RunTestGroupModule:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_test_group.py"
    spec = importlib.util.spec_from_file_location("run_test_group", script_path)
    assert spec is not None
    assert spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return cast(RunTestGroupModule, cast(object, module))


def test_build_pytest_command_uses_expected_group_expression() -> None:
    module = _load_script_module()

    assert module.pytest_expression_for_group("contract") == "contract"
    assert module.build_pytest_command("integration") == [
        sys.executable,
        "-m",
        "pytest",
        "-m",
        "integration",
        str(module.TESTS_ROOT),
    ]
    assert module.build_pytest_command("dashboard") == [
        sys.executable,
        "-m",
        "pytest",
        "-m",
        "contract or integration",
        str(module.DASHBOARD_TESTS_ROOT),
    ]


def test_main_runs_pytest_for_requested_group(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script_module()
    recorded: dict[str, object] = {}

    def fake_run(command: list[str], *, cwd: Path, check: bool) -> SimpleNamespace:
        recorded["command"] = command
        recorded["cwd"] = cwd
        recorded["check"] = check
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module.sys, "argv", ["run_test_group.py", "--group", "ci"])

    assert module.main() == 7
    assert recorded["command"] == module.build_pytest_command("ci")
    assert recorded["cwd"] == module.REPO_ROOT
    assert recorded["check"] is False


def test_block_network_is_forwarded_to_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script_module()
    recorded: dict[str, object] = {}

    def fake_run(command: list[str], *, cwd: Path, check: bool) -> SimpleNamespace:
        recorded["command"] = command
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        module.sys,
        "argv",
        ["run_test_group.py", "--group", "unit", "--block-network"],
    )

    assert module.main() == 0
    assert recorded["command"] == [
        *module.build_pytest_command("unit"),
        "--block-network",
    ]


def test_all_safe_expression_keeps_integration_and_excludes_unsafe_markers() -> None:
    module = _load_script_module()

    assert module.pytest_expression_for_group("all-safe") == (
        "not (security or slow or requires_docker or requires_api_key or requires_gpu or requires_browser)"
    )
    assert module.pytest_expression_for_group("ci") == (
        "not (security or slow or requires_docker or requires_api_key or requires_gpu or requires_browser)"
    )
