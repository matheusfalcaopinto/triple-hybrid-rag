"""The terminal suite must use the launcher configuration without starting a server."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

run_local = importlib.import_module("run_local")


def test_v1_diagnostic_overlay_is_explicit_and_caller_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    args = run_local._parser().parse_args(["--manual-twilio", "--v1-stt-diagnostic"])
    monkeypatch.setattr(run_local, "load_project_env", lambda *args, **kwargs: None)
    monkeypatch.setenv("RECORDING_INCLUDE_BOT_AUDIO", "true")
    run_local._prepare_environment(tmp_path, args)

    assert run_local.os.environ["STT_AMBIGUOUS_ACK_GUARD"] == "true"
    assert run_local.os.environ["RECORDING_ENABLED"] == "true"
    assert run_local.os.environ["RECORDING_INCLUDE_BOT_AUDIO"] == "false"
    assert run_local.os.environ["STT_DIAGNOSTIC_CAPTURE_DIR"] == str(
        tmp_path / "data" / "call-validation" / "rodada-v1-diagnostica-20260923"
        / "stt-input"
    )


@pytest.mark.parametrize("result", [0, 1])
def test_text_suite_loads_project_environment_and_propagates_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: int,
) -> None:
    events: list[object] = []

    def prepare(root: Path, args: object) -> None:
        events.append("environment_loaded")

    def run_suite(output_dir: Path) -> int:
        assert events == ["environment_loaded"]
        events.append(output_dir)
        return result

    def no_server(*args: object, **kwargs: object) -> None:
        pytest.fail("text suite must not start the HTTP runtime")

    monkeypatch.setattr(run_local, "_prepare_environment", prepare)
    monkeypatch.setitem(sys.modules, "call_text_suite", SimpleNamespace(run_suite=run_suite))
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=no_server))

    with pytest.raises(SystemExit) as exc:
        run_local.main(["--text-suite", "--text-output-dir", str(tmp_path / "evidence")])

    assert exc.value.code == result
    assert events == ["environment_loaded", tmp_path / "evidence"]


@pytest.mark.parametrize("flags", [
    ["--text-output-dir", "unused"],
    ["--text-suite", "--manual-twilio"],
    ["--text-suite", "--demo-env", "unused"],
    ["--text-suite", "--check-config"],
    ["--text-suite", "--reload"],
    ["--text-suite", "--twilio-env", "unused"],
    ["--text-suite", "--prompt", "unused"],
    ["--text-suite", "--port", "5050"],
    ["--text-suite", "--host", "127.0.0.1"],
    ["--text-suite", "--latency-viz"],
    ["--v1-stt-diagnostic"],
    ["--v1-stt-diagnostic", "--manual-twilio", "--suite-run", "unused"],
    ["--v1-stt-diagnostic", "--manual-twilio", "--reload"],
])
def test_invalid_mode_combinations_fail_before_configuration(
    monkeypatch: pytest.MonkeyPatch, flags: list[str],
) -> None:
    def no_configuration(*args: object) -> None:
        pytest.fail("invalid arguments must be rejected before loading configuration")

    monkeypatch.setattr(run_local, "_prepare_environment", no_configuration)
    with pytest.raises(SystemExit) as exc:
        run_local.main(flags)
    assert exc.value.code == 2
