from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol, cast

import pytest


class _ScriptModule(Protocol):
    DEFAULT_TEST_TARGETS: tuple[str, ...]

    def main(self, argv: tuple[str, ...] | list[str] | None = None) -> int: ...

    def build_pytest_command(
        self,
        record_mode: str,
        test_targets: tuple[str, ...] | list[str],
        extra_pytest_args: tuple[str, ...] | list[str],
        *,
        block_network: bool,
    ) -> list[str]: ...


def _load_script_module() -> _ScriptModule:
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "record_provider_calls.py"
    spec = importlib.util.spec_from_file_location("record_provider_calls_script", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(_ScriptModule, cast(object, module))


def test_build_pytest_command_uses_block_network_for_replay() -> None:
    script = _load_script_module()

    command = script.build_pytest_command(
        "none",
        script.DEFAULT_TEST_TARGETS,
        ["-v"],
        block_network=True,
    )

    assert command[:4] == ["uv", "run", "pytest", "--record-mode=none"]
    assert "--block-network" in command
    assert "-v" in command


def test_build_pytest_command_omits_block_network_for_intentional_recording() -> None:
    script = _load_script_module()

    command = script.build_pytest_command(
        "once",
        ("tests/test_vcr*.py",),
        (),
        block_network=False,
    )

    assert command == ["uv", "run", "pytest", "--record-mode=once", "tests/test_vcr*.py"]


def test_check_mode_validates_local_cassette_policy_without_running_pytest(
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _load_script_module()

    exit_code = script.main(["--check"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "VCR cassette policy check passed" in captured.out
