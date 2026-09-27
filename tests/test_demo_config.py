from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import manual_call_config  # noqa: E402
import run_local  # noqa: E402
import setup_ngrok  # noqa: E402

from voice_agent.config import Settings  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_process_env() -> Iterator[None]:
    original = os.environ.copy()
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


def _valid_demo_env(path: Path, *, extra: str = "") -> Path:
    path.write_text(
        "\n".join(
            [
                "TWILIO_ACCOUNT_SID=ACdemo",
                "TWILIO_AUTH_TOKEN=demo-token",
                "TWILIO_PHONE_NUMBER=+12025550123",
                "APP_PUBLIC_DOMAIN=voice.example",
                "OPENAI_API_KEY=sk-demo",
                "OPENAI_MODEL=gpt-5-nano",
                "OPENAI_BASE_URL=https://api.openai.com/v1",
                "CARTESIA_API_KEY=cartesia-demo",
                "CARTESIA_VOICE_ID=voice-demo",
                "CARTESIA_TTS_MODEL=sonic-2",
                "CARTESIA_STT_MODEL=ink-whisper",
                "CUSTOM_PROMPT_FILE=PROMPT_DEMO.md",
                "LEGACY_TWILIO_RUNTIME_ENABLED=true",
                "TWILIO_VALIDATE_SIGNATURE=true",
                "TWILIO_SIGNATURE_BYPASS=false",
                "VOICE_AGENT_TOOL_ALLOWLIST=get_current_time,calculate,format_date,end_call",
                "AUTO_SAVE_CALL_SUMMARY=false",
                "RECORDING_ENABLED=true",
                "RECORDING_PATH=data/recordings/demo",
                "RECORDING_FORMAT=wav",
                "RECORDING_SAMPLE_RATE=16000",
                "GREETING_AUDIO_ENABLED=false",
                "PARALLEL_CONTEXT_PREFETCH=false",
                extra,
            ]
        ),
        encoding="utf-8",
    )
    return path


def _mini_runtime_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "src" / "voice_agent").mkdir(parents=True)
    (repo / "prompts").mkdir()
    (repo / "data" / "recordings").mkdir(parents=True)
    shutil.copy2(SCRIPTS_DIR / "run_local.py", repo / "scripts" / "run_local.py")
    shutil.copy2(SCRIPTS_DIR / "manual_call_config.py", repo / "scripts" / "manual_call_config.py")
    shutil.copy2(
        REPO_ROOT / "src" / "voice_agent" / "config.py",
        repo / "src" / "voice_agent" / "config.py",
    )
    shutil.copy2(
        REPO_ROOT / "src" / "voice_agent" / "config_env.py",
        repo / "src" / "voice_agent" / "config_env.py",
    )
    (repo / "src" / "voice_agent" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "prompts" / "PROMPT_DEMO.md").write_text("demo prompt\n", encoding="utf-8")
    (repo / ".env").write_text(
        "OPENAI_MAX_OUTPUT_TOKENS=root-secret-must-not-be-read\n"
        "OPENAI_MODEL=root-canary\n",
        encoding="utf-8",
    )
    return repo


def _tree_snapshot(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            snapshot[rel] = f"symlink:{os.readlink(path)}"
        elif path.is_dir():
            snapshot[rel] = "dir"
        elif path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            stat = path.stat()
            snapshot[rel] = f"file:{stat.st_mode:o}:{stat.st_size}:{digest}"
        else:
            snapshot[rel] = "other"
    return snapshot


def _checker_audit_pythonpath(tmp_path: Path, repo: Path) -> str:
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    audit_file = audit_dir / "sitecustomize.py"
    root_env = repo / ".env"
    audit_file.write_text(
        f"""
from __future__ import annotations
import builtins
import pathlib
import socket as _socket

BLOCKED = pathlib.Path({str(root_env)!r}).resolve()
FORBIDDEN_IMPORTS = ("uvicorn", "voice_agent.app", "openai", "cartesia", "pipecat", "twilio")
_open = builtins.open
_path_open = pathlib.Path.open
_import = builtins.__import__
_socket_class = _socket.socket

def _path(file):
    try:
        return pathlib.Path(file).resolve()
    except Exception:
        return None

def _blocked_read(path):
    return path == BLOCKED

def _write_mode(args, kwargs):
    mode = kwargs.get("mode")
    if mode is None and args and isinstance(args[0], str):
        mode = args[0]
    if mode is None:
        mode = "r"
    return any(marker in mode for marker in ("w", "a", "x", "+"))

def guarded_open(file, *args, **kwargs):
    path = _path(file)
    if path is not None and _blocked_read(path):
        raise RuntimeError("root env read blocked by audit hook")
    if _write_mode(args, kwargs):
        raise RuntimeError("checker write blocked by audit hook")
    return _open(file, *args, **kwargs)

def guarded_path_open(self, *args, **kwargs):
    path = self.resolve()
    if _blocked_read(path):
        raise RuntimeError("root env read blocked by audit hook")
    if _write_mode(args, kwargs):
        raise RuntimeError("checker write blocked by audit hook")
    return _path_open(self, *args, **kwargs)

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if any(
        name == forbidden or name.startswith(forbidden + ".")
        for forbidden in FORBIDDEN_IMPORTS
    ):
        raise RuntimeError("checker import blocked by audit hook: " + name)
    return _import(name, globals, locals, fromlist, level)

class GuardedSocket(_socket_class):
    def __new__(cls, *args, **kwargs):
        if cls is GuardedSocket:
            raise RuntimeError("checker network blocked by audit hook")
        return super().__new__(cls, *args, **kwargs)

builtins.open = guarded_open
pathlib.Path.open = guarded_path_open
builtins.__import__ = guarded_import
_socket.socket = GuardedSocket
""".lstrip(),
        encoding="utf-8",
    )
    return str(audit_dir)


@pytest.mark.parametrize(
    ("probe", "expected"),
    [
        ("import socket; socket.socket()", "checker network blocked"),
        ("open('checker-write.txt', 'w').write('x')", "checker write blocked"),
        ("open('../demo.env.local', 'w').write('x')", "checker write blocked"),
        ("open('../outside-repo.txt', 'w').write('x')", "checker write blocked"),
        ("open('.env').read()", "root env read blocked"),
        ("import uvicorn", "checker import blocked"),
        ("import voice_agent.app", "checker import blocked"),
        ("import openai", "checker import blocked"),
        ("import twilio", "checker import blocked"),
    ],
)
def test_checker_audit_guard_blocks_forbidden_child_actions(
    tmp_path: Path,
    probe: str,
    expected: str,
) -> None:
    repo = _mini_runtime_repo(tmp_path)
    _valid_demo_env(tmp_path / "demo.env.local")
    pythonpath = _checker_audit_pythonpath(tmp_path, repo)

    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": pythonpath},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode != 0
    assert expected in result.stdout


def test_demo_env_wins_over_process_env_and_pins_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    (repo_root / ".env").write_text(
        "OPENAI_MODEL=root-canary\nTWILIO_SIGNATURE_BYPASS=true\n",
        encoding="utf-8",
    )
    demo_env = _valid_demo_env(repo_root / "demo.env.local")
    monkeypatch.setenv("OPENAI_MODEL", "process-canary")
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST_AGENT_AGENT_DEMO", "delete_task")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIERS", "production,candidate,mock")
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", "11111111-1111-4111-8111-111111111111")

    selected = manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert selected == demo_env.resolve()
    assert os.environ["OPENAI_MODEL"] == "gpt-5-nano"
    assert os.environ["TWILIO_SIGNATURE_BYPASS"] == "false"
    assert (
        os.environ["VOICE_AGENT_TOOL_ALLOWLIST"]
        == "get_current_time,calculate,format_date,end_call"
    )
    assert "VOICE_AGENT_TOOL_ALLOWLIST_AGENT_AGENT_DEMO" not in os.environ
    assert "VOICE_AGENT_TOOL_TIERS" not in os.environ
    assert "CRM_DEFAULT_ORG_ID" not in os.environ
    assert (
        os.environ["VOICE_AGENT_SETTINGS_ENV_FILE"]
        == manual_call_config.demo_settings_env_disabled_marker()
    )


def test_demo_env_removes_case_insensitive_safety_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    demo_env = _valid_demo_env(repo_root / "demo.env.local")
    monkeypatch.setenv("openai_model", "lowercase-process-model")
    monkeypatch.setenv("twilio_signature_bypass", "true")
    monkeypatch.setenv("crm_default_org_id", "11111111-1111-4111-8111-111111111111")
    monkeypatch.setenv("recording_enabled", "false")
    monkeypatch.setenv("voice_agent_tool_tiers", "production,candidate,mock")
    monkeypatch.setenv("voice_agent_tool_allowlist_agent_agent_demo", "delete_task")

    manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert os.environ["OPENAI_MODEL"] == "gpt-5-nano"
    assert "openai_model" not in os.environ
    assert os.environ["TWILIO_SIGNATURE_BYPASS"] == "false"
    assert "twilio_signature_bypass" not in os.environ
    assert "crm_default_org_id" not in os.environ
    assert "recording_enabled" not in os.environ
    assert "voice_agent_tool_tiers" not in os.environ
    assert "voice_agent_tool_allowlist_agent_agent_demo" not in os.environ


def test_demo_env_selected_values_beat_case_insensitive_inherited_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    demo_env = _valid_demo_env(repo_root / "demo.env.local")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "canonical-process-token")
    monkeypatch.setenv("twilio_auth_token", "lowercase-process-token")

    manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert os.environ["TWILIO_AUTH_TOKEN"] == "demo-token"
    assert "twilio_auth_token" not in os.environ
    assert Settings(_env_file=None).twilio_auth_token == "demo-token"


def test_missing_demo_provider_values_fall_back_to_process_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    demo_env = _valid_demo_env(repo_root / "demo.env.local")
    demo_env.write_text(
        "\n".join(
            line
            for line in demo_env.read_text(encoding="utf-8").splitlines()
            if not line.startswith((
                "OPENAI_MODEL=",
                "OPENAI_BASE_URL=",
                "CARTESIA_TTS_MODEL=",
                "CARTESIA_STT_MODEL=",
            ))
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_MODEL", "process-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://process.example/v1")
    monkeypatch.setenv("CARTESIA_TTS_MODEL", "process-tts")
    monkeypatch.setenv("CARTESIA_STT_MODEL", "process-stt")

    manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert os.environ["OPENAI_MODEL"] == "process-model"
    assert os.environ["OPENAI_BASE_URL"] == "https://process.example/v1"
    assert os.environ["CARTESIA_TTS_MODEL"] == "process-tts"
    assert os.environ["CARTESIA_STT_MODEL"] == "process-stt"
    assert os.environ["PARALLEL_CONTEXT_PREFETCH"] == "false"


def test_missing_demo_provider_values_preserve_lowercase_process_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    demo_env = _valid_demo_env(repo_root / "demo.env.local")
    demo_env.write_text(
        "\n".join(
            line
            for line in demo_env.read_text(encoding="utf-8").splitlines()
            if not line.startswith("OPENAI_MODEL=")
        )
        + "\n",
        encoding="utf-8",
    )
    # Own the complete alias group, independent of the developer's host shell.
    for key in list(os.environ):
        if key.upper() in {"OPENAI_MODEL", "LLM_MODEL"}:
            monkeypatch.delenv(key)
    monkeypatch.setenv("openai_model", "lowercase-process-model")

    manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert "OPENAI_MODEL" not in os.environ
    assert os.environ["openai_model"] == "lowercase-process-model"
    assert Settings(_env_file=None).openai_model == "lowercase-process-model"


def test_twilio_overlay_values_beat_case_insensitive_inherited_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overlay_env = tmp_path / "twilio.env"
    overlay_env.write_text(
        "\n".join(
            [
                "TWILIO_ACCOUNT_SID=ACoverlay",
                "TWILIO_AUTH_TOKEN=overlay-token",
                "TWILIO_PHONE_NUMBER=+12025550999",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "canonical-process-token")
    monkeypatch.setenv("twilio_auth_token", "lowercase-process-token")

    manual_call_config.overlay_twilio_env(overlay_env)

    assert os.environ["TWILIO_AUTH_TOKEN"] == "overlay-token"
    assert "twilio_auth_token" not in os.environ
    assert Settings(_env_file=None).twilio_auth_token == "overlay-token"


def test_explicit_blank_demo_provider_values_remain_blank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    demo_env = _valid_demo_env(repo_root / "demo.env.local")
    monkeypatch.setenv("OPENAI_MODEL", "process-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://process.example/v1")
    monkeypatch.setenv("CARTESIA_TTS_MODEL", "process-tts")
    monkeypatch.setenv("CARTESIA_STT_MODEL", "process-stt")
    demo_env.write_text(
        demo_env.read_text(encoding="utf-8")
        .replace("OPENAI_MODEL=gpt-5-nano", "OPENAI_MODEL=")
        .replace("OPENAI_BASE_URL=https://api.openai.com/v1", "OPENAI_BASE_URL=")
        .replace("CARTESIA_TTS_MODEL=sonic-2", "CARTESIA_TTS_MODEL=")
        .replace("CARTESIA_STT_MODEL=ink-whisper", "CARTESIA_STT_MODEL="),
        encoding="utf-8",
    )

    manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert os.environ["OPENAI_MODEL"] == ""
    assert os.environ["OPENAI_BASE_URL"] == ""
    assert os.environ["CARTESIA_TTS_MODEL"] == ""
    assert os.environ["CARTESIA_STT_MODEL"] == ""


def test_demo_env_rejects_root_env_and_root_symlink(tmp_path: Path) -> None:
    repo_root = tmp_path
    root_env = repo_root / ".env"
    root_env.write_text("OPENAI_MODEL=root-canary\n", encoding="utf-8")
    symlink = repo_root / "demo.env.local"
    symlink.symlink_to(root_env)

    with pytest.raises(manual_call_config.ManualCallConfigError, match="repository \\.env"):
        manual_call_config.load_project_env(repo_root, demo_env=symlink)


def test_settings_marker_suppresses_implicit_root_env(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_MODEL=root-canary\n", encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "VOICE_AGENT_SETTINGS_ENV_FILE": manual_call_config.demo_settings_env_disabled_marker(),
    }

    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from voice_agent.config import Settings; print(Settings().openai_model)",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0, result.stdout
    assert result.stdout.strip() == "gpt-5-nano"


def test_offline_checker_reports_valid_without_writes_or_network(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(tmp_path / "demo.env.local")
    before_repo = _tree_snapshot(repo)
    before_demo_env = demo_env.read_bytes()
    pythonpath = _checker_audit_pythonpath(tmp_path, repo)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": pythonpath},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 0, result.stdout
    assert "offline configuration valid; live services unverified." in result.stdout
    assert "demo-token" not in result.stdout
    assert "sk-demo" not in result.stdout
    assert _tree_snapshot(repo) == before_repo
    assert demo_env.read_bytes() == before_demo_env
    assert not list(repo.rglob("__pycache__"))


def test_offline_checker_redacts_pydantic_invalid_values(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    secret = "super-secret-sample-rate"
    demo_env = _valid_demo_env(
        tmp_path / "demo.env.local",
        extra=f"OPENAI_MAX_OUTPUT_TOKENS={secret}",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "LLM_MAX_OUTPUT_TOKENS" in result.stdout
    assert secret not in result.stdout


def test_offline_checker_rejects_deepseek_thinking_with_demo_tools(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(
        tmp_path / "demo.env.local",
        extra="OPENAI_MODEL=deepseek-v4-flash\nOPENAI_BASE_URL=https://api.deepseek.com\n"
        "DEEPSEEK_THINKING_ENABLED=true",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "LLM_THINKING_ENABLED" in result.stdout


def test_offline_checker_rejects_blank_provider_models(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(
        tmp_path / "demo.env.local",
        extra="OPENAI_MODEL=\nOPENAI_BASE_URL=\nCARTESIA_TTS_MODEL=\nCARTESIA_STT_MODEL=",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    for name in ("LLM_MODEL", "LLM_BASE_URL", "CARTESIA_TTS_MODEL", "CARTESIA_STT_MODEL"):
        assert name in result.stdout


def test_offline_checker_rejects_bad_phone_and_llm_endpoint(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(
        tmp_path / "demo.env.local",
        extra="TWILIO_PHONE_NUMBER=not-a-phone\nOPENAI_BASE_URL=not a url",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "TWILIO_PHONE_NUMBER" in result.stdout
    assert "LLM_BASE_URL" in result.stdout
    assert "not-a-phone" not in result.stdout
    assert "not a url" not in result.stdout


def test_offline_checker_rejects_unsafe_recording_destinations(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    existing_file = tmp_path / "recording-file"
    existing_file.write_text("not a directory\n", encoding="utf-8")
    no_parent = tmp_path / "missing" / "recordings"
    unwritable_parent = tmp_path / "unwritable" / "recordings"
    unwritable_parent.mkdir(parents=True)
    unwritable_parent.chmod(0o555)
    cases = [
        ("file", existing_file),
        ("missing-parent", no_parent),
        ("unwritable", unwritable_parent / "demo"),
        ("root", Path(".")),
    ]

    for label, path in cases:
        demo_env = _valid_demo_env(
            tmp_path / f"{label}.env.local",
            extra=f"RECORDING_PATH={path}",
        )
        result = subprocess.run(
            [
                sys.executable,
                "scripts/run_local.py",
                "--demo-env",
                str(demo_env),
                "--check-config",
            ],
            cwd=repo,
            env={"PATH": os.environ.get("PATH", "")},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

        assert result.returncode == 2, label
        assert "RECORDING_PATH" in result.stdout


def test_offline_checker_rejects_explicit_invalid_demo_prompt(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(tmp_path / "demo.env.local", extra="CUSTOM_PROMPT_FILE=missing.md")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "CUSTOM_PROMPT_FILE" in result.stdout
    assert "missing prompt" in result.stdout


def test_demo_env_can_select_prerecorded_greeting(tmp_path: Path) -> None:
    repo_root = tmp_path
    demo_env = _valid_demo_env(repo_root / "demo.env.local", extra="GREETING_AUDIO_ENABLED=true")

    manual_call_config.load_project_env(repo_root, demo_env=demo_env)

    assert os.environ["GREETING_AUDIO_ENABLED"] == "true"


def test_demo_startup_validates_before_uvicorn_import(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(tmp_path / "demo.env.local", extra="CUSTOM_PROMPT_FILE=missing.md")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "CUSTOM_PROMPT_FILE" in result.stdout
    assert "uvicorn" not in result.stdout


def test_normal_demo_startup_adds_src_path_before_validation_import(
    tmp_path: Path,
) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(tmp_path / "demo.env.local", extra="CUSTOM_PROMPT_FILE=missing.md")

    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert result.returncode == 2
    assert "CUSTOM_PROMPT_FILE" in result.stdout
    assert "ModuleNotFoundError" not in result.stdout


def test_check_config_rejects_reload_and_bad_demo_port(tmp_path: Path) -> None:
    repo = _mini_runtime_repo(tmp_path)
    demo_env = _valid_demo_env(tmp_path / "demo.env.local", extra="PORT=70000")

    bad_port = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(demo_env),
            "--check-config",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    reload_result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local.py",
            "--demo-env",
            str(_valid_demo_env(tmp_path / "valid-demo.env.local")),
            "--check-config",
            "--reload",
        ],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", "")},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    assert bad_port.returncode == 2
    assert "PORT" in bad_port.stdout
    assert reload_result.returncode == 2
    assert "--reload is not supported" in reload_result.stdout


def test_demo_startup_pins_uvicorn_to_one_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demo_env = _valid_demo_env(tmp_path / "demo.env.local")
    captured: dict[str, Any] = {}

    class _FakeUvicorn:
        @staticmethod
        def run(*args: Any, **kwargs: Any) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setitem(sys.modules, "uvicorn", _FakeUvicorn)
    monkeypatch.setenv("WEB_CONCURRENCY", "4")

    run_local.main(["--demo-env", str(demo_env), "--port", "5099"])

    assert captured["kwargs"]["workers"] == 1
    assert captured["kwargs"]["reload"] is False


def test_ngrok_demo_env_updates_selected_file_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demo_env = _valid_demo_env(tmp_path / "demo.env.local")
    repo = tmp_path / "repo"
    repo.mkdir()
    root_env = repo / ".env"
    root_env.write_text("APP_PUBLIC_DOMAIN=root-canary\n", encoding="utf-8")
    before = root_env.read_text(encoding="utf-8")
    monkeypatch.setattr(setup_ngrok, "ENV_PATH", root_env)
    monkeypatch.setattr(setup_ngrok, "_ensure_ngrok_running", lambda _port: False)
    monkeypatch.setattr(setup_ngrok, "_fetch_ngrok_https_url", lambda _port: "https://voice.example")

    def _unexpected_twilio(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Twilio network calls must be skipped in this test")

    monkeypatch.setattr(setup_ngrok, "_find_twilio_number_sid", _unexpected_twilio)
    monkeypatch.setattr(setup_ngrok, "_update_twilio_webhook", _unexpected_twilio)

    setup_ngrok.main(["--demo-env", str(demo_env), "--skip-number-webhook", "--port", "5050"])

    updated = demo_env.read_text(encoding="utf-8")
    assert "APP_PUBLIC_DOMAIN=voice.example" in updated
    assert "COMMUNICATION_WEBHOOK_BASE=https://voice.example" in updated
    assert root_env.read_text(encoding="utf-8") == before


def test_ngrok_rejects_root_env_symlink_before_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    root_env = repo / ".env"
    root_env.write_text("APP_PUBLIC_DOMAIN=root-canary\n", encoding="utf-8")
    symlink = repo / "demo.env.local"
    symlink.symlink_to(root_env)
    monkeypatch.setattr(setup_ngrok, "ENV_PATH", root_env)

    def _unexpected_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("network setup must not start for an unsafe demo env")

    monkeypatch.setattr(setup_ngrok, "_ensure_ngrok_running", _unexpected_network)
    monkeypatch.setattr(setup_ngrok, "_fetch_ngrok_https_url", _unexpected_network)
    monkeypatch.setattr(setup_ngrok, "_find_twilio_number_sid", _unexpected_network)
    monkeypatch.setattr(setup_ngrok, "_update_twilio_webhook", _unexpected_network)

    with pytest.raises(SystemExit):
        setup_ngrok.main(["--demo-env", str(symlink), "--skip-number-webhook"])

    assert root_env.read_text(encoding="utf-8") == "APP_PUBLIC_DOMAIN=root-canary\n"
