from __future__ import annotations

import importlib
import json
import os
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice_agent import config
from voice_agent.runtime_profiles import BASELINE_PROFILE, MVP_CORE_TOOL_NAMES

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
run_local = importlib.import_module("run_local")


@pytest.fixture
def isolated_launch(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    original_env = os.environ.copy()
    original_settings = config.SETTINGS
    original_profile = config.RUNTIME_PROFILE
    monkeypatch.setenv("VOICE_AGENT_SETTINGS_ENV_FILE", "__voice_agent_no_implicit_env_file__")
    monkeypatch.setattr(run_local, "load_project_env", lambda *_args, **_kwargs: Path(".env"))
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original_env)
        config.SETTINGS = original_settings
        config.RUNTIME_PROFILE = original_profile


def test_explicit_profile_and_baseline_default(
    isolated_launch: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from voice_agent import logging_config

    observed: list[tuple[str, Path | None, int | None]] = []

    def start(*_args: object, **_kwargs: object) -> None:
        assert config.RUNTIME_PROFILE is not None
        preset = config.RUNTIME_PROFILE.preset
        observed.append((
            config.RUNTIME_PROFILE.profile_id,
            config.SETTINGS.runtime_evidence_dir,
            preset.tts_buffer_ms if preset is not None else None,
        ))

    monkeypatch.setattr(logging_config, "configure_logging", lambda: None)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=start))

    run_local.main(["--port", "5099"])
    assert observed == [("baseline", None, None)]
    assert config.RUNTIME_PROFILE is BASELINE_PROFILE

    preset = tmp_path / "preset.json"
    payload = json.loads(Path("profiles/voice-runtime/mvp-core.json").read_text())
    payload["tts_buffer_ms"] = 50
    preset.write_text(json.dumps(payload), encoding="utf-8")
    os.environ["VOICE_AGENT_RUNTIME_PROFILE"] = "mvp-core"
    os.environ["VOICE_AGENT_RUNTIME_PROFILE_FILE"] = "missing.json"
    os.environ["VOICE_AGENT_RUNTIME_EVIDENCE_DIR"] = str(tmp_path / "wrong-run")
    evidence = tmp_path / "candidate-run"

    run_local.main([
        "--runtime-profile", "mvp-core", "--runtime-profile-file", str(preset),
        "--runtime-evidence-dir", str(evidence), "--port", "5099",
    ])
    assert observed[-1] == ("mvp-core", evidence, 50)
    assert evidence.stat().st_mode & 0o777 == 0o700
    assert config.RUNTIME_PROFILE is not None
    assert config.RUNTIME_PROFILE.tool_names == MVP_CORE_TOOL_NAMES
    payload["tts_buffer_ms"] = 200
    preset.write_text(json.dumps(payload), encoding="utf-8")
    assert config.RUNTIME_PROFILE.preset is not None
    assert config.RUNTIME_PROFILE.preset.tts_buffer_ms == 50

    os.environ.pop("VOICE_AGENT_RUNTIME_PROFILE_FILE")
    os.environ.pop("VOICE_AGENT_RUNTIME_EVIDENCE_DIR")
    run_local.main(["--runtime-profile", "baseline", "--port", "5099"])
    assert observed[-1] == ("baseline", None, None)


def test_invalid_combinations_fail_before_startup(
    isolated_launch: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from voice_agent.tools import server

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid launch reached provider/server startup")

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=forbidden))
    monkeypatch.setattr(run_local, "_prepare_manual_twilio", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    existing = tmp_path / "historical-run"
    existing.mkdir()
    run_dir = tmp_path / "new-run"
    symlink = tmp_path / "historical-link"
    symlink.symlink_to(existing)
    expanded = tmp_path / "expanded-preset.json"
    payload = json.loads(Path("profiles/voice-runtime/mvp-core.json").read_text())
    payload["tool_names"] = [*MVP_CORE_TOOL_NAMES, "unknown_tool"]
    expanded.write_text(json.dumps(payload), encoding="utf-8")
    cases = (
        ["--runtime-profile", "unknown"],
        ["--runtime-profile", "mvp-core"],
        ["--runtime-profile", "baseline", "--runtime-profile-file", "unused"],
        ["--runtime-profile", "mvp-core", "--runtime-evidence-dir", str(existing)],
        ["--runtime-profile", "mvp-core", "--runtime-evidence-dir", str(symlink)],
        ["--runtime-profile", "mvp-core", "--runtime-profile-file", str(expanded),
         "--runtime-evidence-dir", str(run_dir)],
        ["--runtime-profile", "mvp-core", "--check-config"],
        *(
            ["--runtime-profile", "mvp-core", "--runtime-evidence-dir", str(run_dir), *flags]
            for flags in (
                ["--demo-env", "unused"], ["--suite-run", "unused"],
                ["--manual-twilio", "--v1-stt-diagnostic"], ["--text-suite"],
            )
        ),
    )
    for flags in cases:
        with pytest.raises(SystemExit) as exc:
            run_local.main(flags)
        assert exc.value.code == 2
        assert not run_dir.exists()

    monkeypatch.setattr(
        server, "MCPToolsServer",
        lambda: SimpleNamespace(tools={name: {} for name in MVP_CORE_TOOL_NAMES[:-1]}),
    )
    with pytest.raises(SystemExit) as exc:
        run_local.main([
            "--runtime-profile", "mvp-core", "--runtime-evidence-dir", str(run_dir),
        ])
    assert exc.value.code == 2
    assert not run_dir.exists()

    os.environ["VOICE_AGENT_RUNTIME_PROFILE"] = "mvp-core"
    with pytest.raises(SystemExit) as exc:
        run_local.main(["--text-suite"])
    assert exc.value.code == 2


def test_runtime_profile_check_is_local_and_does_not_create_run(
    isolated_launch: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("offline check reached startup")

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=forbidden))
    monkeypatch.setattr(run_local, "_prepare_manual_twilio", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    evidence = tmp_path / "fresh"
    with pytest.raises(SystemExit) as exc:
        run_local.main([
            "--check-runtime-profile", "--runtime-profile", "mvp-core",
            "--runtime-evidence-dir", str(evidence),
        ])
    assert exc.value.code == 0
    assert json.loads(capsys.readouterr().out) == {
        "call_authorization": "not_checked", "evidence_dir": str(evidence),
        "profile_id": "mvp-core", "ready_for_calls": False,
        "structural_status": "valid",
    }
    assert not evidence.exists()
