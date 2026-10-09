from __future__ import annotations

import importlib
import io
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

manual_config = importlib.import_module("manual_call_config")
make_call = importlib.import_module("make_call")
setup_ngrok = importlib.import_module("setup_ngrok")


@pytest.fixture(autouse=True)
def _restore_process_env() -> Iterator[None]:
    original = os.environ.copy()
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


class _JsonResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


def test_normalize_e164_accepts_common_manual_formatting() -> None:
    assert manual_config.normalize_e164("55 11 99999-9999") == "+5511999999999"

    with pytest.raises(manual_config.ManualCallConfigError):
        manual_config.normalize_e164("not-a-number")


def test_overlay_twilio_env_maps_opencall_from_number(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "TWILIO_ACCOUNT_SID=ACdemo\n"
        "TWILIO_AUTH_TOKEN=secret\n"
        "TWILIO_FROM_NUMBER=+12025550123\n",
        encoding="utf-8",
    )
    for key in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_PHONE_NUMBER"):
        monkeypatch.delenv(key, raising=False)

    manual_config.overlay_twilio_env(env_path)

    assert os.environ["TWILIO_ACCOUNT_SID"] == "ACdemo"
    assert os.environ["TWILIO_AUTH_TOKEN"] == "secret"
    assert os.environ["TWILIO_PHONE_NUMBER"] == "+12025550123"


def test_load_project_env_overrides_process_llm_settings_for_manual_demo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path
    (repo_root / ".env").write_text(
        "OPENAI_MODEL=deepseek-v4-flash\n"
        "OPENAI_MAX_OUTPUT_TOKENS=256\n"
        "DEEPSEEK_THINKING_ENABLED=true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_MODEL", "github:copilot")

    manual_config.load_project_env(repo_root)

    assert os.environ["OPENAI_MODEL"] == "deepseek-v4-flash"
    assert os.environ["OPENAI_MAX_OUTPUT_TOKENS"] == "256"
    assert os.environ["DEEPSEEK_THINKING_ENABLED"] == "true"


@pytest.mark.parametrize("file_key,inherited_key", [
    ("LLM_MODEL", "OPENAI_MODEL"), ("OPENAI_MODEL", "LLM_MODEL"),
    ("llm_model", "OPENAI_MODEL"), ("openai_model", "LLM_MODEL"),
])
@pytest.mark.parametrize("demo", [False, True])
@pytest.mark.parametrize("selected", ["selected-model", ""])
def test_selected_file_owns_all_aliases_even_when_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_key: str,
    inherited_key: str,
    demo: bool,
    selected: str,
) -> None:
    from voice_agent.config import Settings

    os.environ.clear()
    monkeypatch.setenv(inherited_key, "must-not-be-used")
    path = tmp_path / ("demo.env.local" if demo else ".env")
    path.write_text(f"{file_key}={selected}\n", encoding="utf-8")
    manual_config.load_project_env(tmp_path, demo_env=path if demo else None)
    assert Settings(_env_file=None).openai_model == selected


def test_missing_demo_model_keeps_inherited_legacy_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_agent.config import Settings

    os.environ.clear()
    monkeypatch.setenv("openai_model", "inherited-model")
    path = tmp_path / "demo.env.local"
    path.write_text("", encoding="utf-8")
    manual_config.load_project_env(tmp_path, demo_env=path)
    assert Settings(_env_file=None).openai_model == "inherited-model"


@pytest.mark.parametrize("demo", [False, True])
@pytest.mark.parametrize("file_key", [
    "LLM_THINKING_ENABLED", "LLM_DEEPSEEK_THINKING_ENABLED", "DEEPSEEK_THINKING_ENABLED",
])
def test_manual_thinking_selection_overrides_all_inherited_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, demo: bool, file_key: str,
) -> None:
    from voice_agent.config import Settings

    os.environ.clear()
    for name in (
        "LLM_THINKING_ENABLED", "LLM_DEEPSEEK_THINKING_ENABLED", "DEEPSEEK_THINKING_ENABLED",
    ):
        monkeypatch.setenv(name.lower(), "true")
    path = tmp_path / ("demo.env.local" if demo else ".env")
    path.write_text(f"{file_key}=false\n", encoding="utf-8")
    manual_config.load_project_env(tmp_path, demo_env=path if demo else None)
    assert Settings(_env_file=None).llm_thinking_enabled is False


def test_ngrok_lookup_selects_only_the_requested_target_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = {
        4040: {
            "tunnels": [
                {
                    "proto": "https",
                    "public_url": "https://wrong.example",
                    "config": {"addr": "http://localhost:8000"},
                }
            ]
        },
        4041: {
            "tunnels": [
                {
                    "proto": "https",
                    "public_url": "https://voice.example",
                    "config": {"addr": "http://localhost:5050"},
                }
            ]
        },
    }

    class _TunnelResponse(io.BytesIO):
        def __enter__(self) -> _TunnelResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    def _urlopen(url: str, timeout: float) -> _TunnelResponse:
        del timeout
        api_port = int(url.split(":")[2].split("/")[0])
        return _TunnelResponse(json.dumps(payloads[api_port]).encode())

    monkeypatch.setattr(setup_ngrok, "NGROK_API_PORTS", (4040, 4041))
    monkeypatch.setattr(setup_ngrok.urllib.request, "urlopen", _urlopen)

    assert setup_ngrok._fetch_ngrok_https_url(5050) == "https://voice.example"


def test_public_runtime_preflight_requires_manual_twilio_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _JsonResponse(
        {
            "framework": "pipecat",
            "config": {
                "manual_twilio_ready": False,
                "manual_twilio_issues": ["legacy_twilio_runtime_disabled"],
            },
        }
    )
    monkeypatch.setattr(make_call.requests, "get", lambda *args, **kwargs: response)

    with pytest.raises(manual_config.ManualCallConfigError, match="runtime_disabled"):
        make_call._check_public_runtime("https://voice.example")


def test_dry_run_never_creates_a_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACdemo")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret")
    monkeypatch.setenv("TWILIO_PHONE_NUMBER", "+12025550123")
    monkeypatch.setattr(make_call, "_check_public_runtime", lambda _url: None)
    monkeypatch.setattr(make_call, "_check_twilio", lambda _credentials: None)

    def _unexpected_call(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise AssertionError("dry-run must not create a Twilio call")

    monkeypatch.setattr(make_call, "_place_call", _unexpected_call)

    make_call.main_cli(
        ["--public-domain", "voice.example", "--dry-run", "+12025550124"]
    )

    assert "Nenhuma chamada foi criada" in capsys.readouterr().out


def test_call_creation_uses_outbound_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _post(url: str, **kwargs: Any) -> _JsonResponse:
        captured["url"] = url
        captured.update(kwargs)
        return _JsonResponse({"sid": "CAdemo", "status": "queued"}, status_code=201)

    monkeypatch.setattr(make_call.requests, "post", _post)
    credentials = manual_config.TwilioCredentials("ACdemo", "secret", "+12025550123")

    payload = make_call._place_call(
        credentials,
        to_number="+12025550124",
        callback_base_url="https://voice.example",
    )

    assert payload["sid"] == "CAdemo"
    assert ("Url", "https://voice.example/outbound-call") in captured["data"]
    assert ("StatusCallback", "https://voice.example/call-status") in captured["data"]
