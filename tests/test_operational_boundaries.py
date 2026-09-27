import asyncio
import importlib
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tool_tests.harness.context import HarnessContext, OutcomeStatus, ToolTestCase
from tool_tests.harness.executor import PipecatToolTestHarness

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

setup_ngrok = importlib.import_module("scripts.setup_ngrok")


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        payload: object | None = None,
        text: str = "",
        json_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self._json_error = json_error

    def json(self) -> object:
        if self._json_error is not None:
            raise self._json_error
        return self._payload


def _patch_twilio_lookup(
    monkeypatch: pytest.MonkeyPatch,
    response: _FakeResponse | Exception,
) -> None:
    def fake_get(*_: object, **__: object) -> _FakeResponse:
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(setup_ngrok.requests, "get", fake_get)


@pytest.mark.parametrize(
    "response",
    [
        _FakeResponse(json_error=ValueError("not json")),
        _FakeResponse(payload=[]),
        _FakeResponse(payload={"incoming_phone_numbers": {}}),
        _FakeResponse(payload={"incoming_phone_numbers": ["not-an-object"]}),
        _FakeResponse(payload={"incoming_phone_numbers": [{"sid": 123}]}),
        _FakeResponse(payload={"incoming_phone_numbers": [{"sid": ""}]}),
        _FakeResponse(payload={"incoming_phone_numbers": [{"sid": "   "}]}),
    ],
)
def test_find_twilio_number_sid_rejects_malformed_lookup_json(
    monkeypatch: pytest.MonkeyPatch,
    response: _FakeResponse,
) -> None:
    _patch_twilio_lookup(monkeypatch, response)

    assert setup_ngrok._find_twilio_number_sid("AC123", "secret-token", "+15550001000") is None


@pytest.mark.parametrize(
    "sid",
    [
        "PN123",
        "not-a-sid",
        "pn" + "a" * 32,
        "AP" + "a" * 32,
        "PN" + "g" * 32,
        "PN" + "a" * 31,
        "PN" + "a" * 33,
        " " + "PN" + "a" * 32,
        "PN" + "a" * 32 + "\n",
        "PN" + "a" * 32 + "/suffix",
    ],
)
def test_find_twilio_number_sid_rejects_invalid_sid_shape(
    monkeypatch: pytest.MonkeyPatch,
    sid: str,
) -> None:
    _patch_twilio_lookup(
        monkeypatch,
        _FakeResponse(payload={"incoming_phone_numbers": [{"sid": sid}]}),
    )

    assert setup_ngrok._find_twilio_number_sid("AC123", "secret-token", "+15550001000") is None


@pytest.mark.parametrize("sid", ["PN" + "a" * 32, "PN" + "A" * 32, "PN" + "aB0F" * 8])
def test_find_twilio_number_sid_accepts_documented_sid_shape(
    monkeypatch: pytest.MonkeyPatch,
    sid: str,
) -> None:
    _patch_twilio_lookup(
        monkeypatch,
        _FakeResponse(payload={"incoming_phone_numbers": [{"sid": sid}]}),
    )

    assert setup_ngrok._find_twilio_number_sid("AC123", "secret-token", "+15550001000") == sid


def test_find_twilio_number_sid_redacts_provider_response_on_http_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_twilio_lookup(
        monkeypatch,
        _FakeResponse(
            status_code=401,
            text='{"message":"auth failed","token":"secret-token","sid":"AC123"}',
        ),
    )

    assert setup_ngrok._find_twilio_number_sid("AC123", "secret-token", "+15550001000") is None

    captured = capsys.readouterr()
    assert "secret-token" not in captured.out
    assert "AC123" not in captured.out
    assert "auth failed" not in captured.out


def test_find_twilio_number_sid_redacts_request_exception_details(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_twilio_lookup(
        monkeypatch,
        setup_ngrok.requests.RequestException("secret-token provider payload"),
    )

    assert setup_ngrok._find_twilio_number_sid("AC123", "secret-token", "+15550001000") is None

    captured = capsys.readouterr()
    assert "secret-token" not in captured.out
    assert "provider payload" not in captured.out


def test_update_twilio_webhook_redacts_provider_response_on_http_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_response = '{"message":"auth failed","token":"secret-token","sid":"AC123"}'

    def fake_post(*_: object, **__: object) -> _FakeResponse:
        return _FakeResponse(status_code=401, text=secret_response)

    monkeypatch.setattr(setup_ngrok.requests, "post", fake_post)

    assert (
        setup_ngrok._update_twilio_webhook(
            "AC123",
            "secret-token",
            "PN123",
            "https://unit.ngrok.app/twilio/voice",
        )
        is False
    )

    captured = capsys.readouterr()
    assert "secret-token" not in captured.out
    assert "AC123" not in captured.out
    assert "PN123" not in captured.out
    assert "auth failed" not in captured.out


def test_update_twilio_webhook_redacts_request_exception_details(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_post(*_: object, **__: object) -> _FakeResponse:
        raise setup_ngrok.requests.RequestException("secret-token provider payload")

    monkeypatch.setattr(setup_ngrok.requests, "post", fake_post)

    assert (
        setup_ngrok._update_twilio_webhook(
            "AC123",
            "secret-token",
            "PN123",
            "https://unit.ngrok.app/twilio/voice",
        )
        is False
    )

    captured = capsys.readouterr()
    assert "secret-token" not in captured.out
    assert "provider payload" not in captured.out


def test_setup_ngrok_main_missing_credentials_skips_twilio_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_env_calls: list[tuple[Any, Path | None]] = []
    env_updates: list[tuple[Path, dict[str, str]]] = []
    find_number_calls: list[tuple[Any, ...]] = []
    update_webhook_calls: list[tuple[Any, ...]] = []

    monkeypatch.setattr(sys, "argv", ["setup_ngrok.py", "--port", "5050"])
    for key in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_PHONE_NUMBER"):
        monkeypatch.delenv(key, raising=False)

    def fake_load_project_env(root: Any, *, demo_env: Path | None = None) -> Path:
        load_env_calls.append((root, demo_env))
        return Path(setup_ngrok.ENV_PATH)

    monkeypatch.setattr(setup_ngrok, "load_project_env", fake_load_project_env)
    monkeypatch.setattr(setup_ngrok, "_ensure_ngrok_running", lambda port: False)
    monkeypatch.setattr(
        setup_ngrok,
        "_fetch_ngrok_https_url",
        lambda port: "https://unit.ngrok.app",
    )
    monkeypatch.setattr(
        setup_ngrok,
        "_update_env_file",
        lambda env_path, entries: env_updates.append((env_path, dict(entries))),
    )
    monkeypatch.setattr(
        setup_ngrok,
        "_find_twilio_number_sid",
        lambda *args: find_number_calls.append(args),
    )
    monkeypatch.setattr(
        setup_ngrok,
        "_update_twilio_webhook",
        lambda *args: update_webhook_calls.append(args),
    )
    monkeypatch.setattr(setup_ngrok.time, "sleep", lambda _: None)

    setup_ngrok.main()

    assert load_env_calls == [(setup_ngrok.ENV_PATH.parent, None)]
    assert env_updates == [
        (
            setup_ngrok.ENV_PATH,
            {
                "APP_PUBLIC_DOMAIN": "unit.ngrok.app",
                "PORT": "5050",
                "WHATSAPP_MEDIA_BASE_URL": "https://unit.ngrok.app/media/whatsapp",
                "COMMUNICATION_WEBHOOK_BASE": "https://unit.ngrok.app",
            },
        )
    ]
    assert find_number_calls == []
    assert update_webhook_calls == []


def test_setup_ngrok_main_invalid_port_env_exits_with_argparse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["setup_ngrok.py"])
    monkeypatch.setenv("PORT", "not-a-port")
    monkeypatch.setattr(
        setup_ngrok,
        "load_project_env",
        lambda root, *, demo_env=None: setup_ngrok.ENV_PATH,
    )

    with pytest.raises(SystemExit) as exc_info:
        setup_ngrok.main()

    assert exc_info.value.code == 2


def test_setup_ngrok_main_explicit_port_overrides_invalid_port_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_updates: list[tuple[Path, dict[str, str]]] = []
    find_number_calls: list[tuple[Any, ...]] = []
    update_webhook_calls: list[tuple[Any, ...]] = []

    monkeypatch.setattr(
        sys,
        "argv",
        ["setup_ngrok.py", "--port", "5050", "--skip-number-webhook"],
    )
    monkeypatch.setenv("PORT", "not-a-port")
    monkeypatch.setattr(
        setup_ngrok,
        "load_project_env",
        lambda root, *, demo_env=None: setup_ngrok.ENV_PATH,
    )
    monkeypatch.setattr(setup_ngrok, "_ensure_ngrok_running", lambda port: False)
    monkeypatch.setattr(
        setup_ngrok,
        "_fetch_ngrok_https_url",
        lambda port: "https://unit.ngrok.app",
    )
    monkeypatch.setattr(
        setup_ngrok,
        "_update_env_file",
        lambda env_path, entries: env_updates.append((env_path, dict(entries))),
    )
    monkeypatch.setattr(
        setup_ngrok,
        "_find_twilio_number_sid",
        lambda *args: find_number_calls.append(args),
    )
    monkeypatch.setattr(
        setup_ngrok,
        "_update_twilio_webhook",
        lambda *args: update_webhook_calls.append(args),
    )

    setup_ngrok.main()

    env_path, updated = env_updates[0]
    assert env_path == setup_ngrok.ENV_PATH
    assert isinstance(updated, dict)
    assert updated["PORT"] == "5050"
    assert find_number_calls == []
    assert update_webhook_calls == []


def _install_fake_whatsapp(monkeypatch: pytest.MonkeyPatch, handler: Any) -> ModuleType:
    module = ModuleType("voice_agent.tools.whatsapp")
    original_send_text_message = object()
    module.__dict__.update(
        _USE_EVOLUTION=True,
        send_text_message=original_send_text_message,
        send_text_message_twilio=object(),
        send_text_message_async_twilio=handler,
    )
    package = ModuleType("voice_agent.tools")
    package.__dict__["whatsapp"] = module
    monkeypatch.setitem(sys.modules, "voice_agent.tools.whatsapp", module)
    monkeypatch.setitem(sys.modules, "voice_agent.tools", package)
    monkeypatch.setattr(
        importlib.import_module("voice_agent"), "tools", package, raising=False,
    )
    return module


def _initialized_harness(
    original_handler: Any,
    temp_root: Path,
    context_mapping: str = "different",
) -> tuple[
    PipecatToolTestHarness,
    dict[str, Any],
    dict[str, Any],
]:
    harness = PipecatToolTestHarness()
    harness._initialized = True
    harness_handlers = {"send_whatsapp_message": original_handler}
    if context_mapping == "shared":
        context_handlers = harness_handlers
    elif context_mapping == "missing":
        context_handlers = {}
    elif context_mapping == "different":
        context_handlers = {"send_whatsapp_message": original_handler}
    else:
        raise AssertionError(f"unknown mapping: {context_mapping}")
    harness.handlers = harness_handlers
    harness.context = HarnessContext(
        handlers=context_handlers,
        temp_root=temp_root,
        resources={},
    )
    return harness, harness_handlers, context_handlers


def _replace_lifecycle(
    harness: PipecatToolTestHarness,
    temp_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    async def new_handler(**_: object) -> dict[str, object]:
        return {"success": True, "source": "replacement lifecycle"}

    new_harness_handlers = {"send_whatsapp_message": new_handler}
    new_context_handlers = {"send_whatsapp_message": new_handler}
    harness.handlers = new_harness_handlers
    harness.context = HarnessContext(
        handlers=new_context_handlers,
        temp_root=temp_root,
        resources={},
    )
    return new_harness_handlers, new_context_handlers


async def _original_handler(**_: object) -> dict[str, object]:
    return {"success": True, "source": "original"}


def _install_minimal_harness_imports(
    monkeypatch: pytest.MonkeyPatch,
    get_tool_handlers: Any,
) -> None:
    config = ModuleType("voice_agent.config")
    config.__dict__["SETTINGS"] = object()

    tools = ModuleType("voice_agent.tools")
    tools.__dict__["get_tool_handlers"] = get_tool_handlers

    crm_scope = ModuleType("voice_agent.tools._crm_scope")

    class CrmScopeError(Exception):
        pass

    crm_scope.__dict__.update(
        CrmScopeError=CrmScopeError,
        resolve_standalone_crm_scope=lambda settings: None,
    )

    monkeypatch.setitem(sys.modules, "voice_agent.config", config)
    monkeypatch.setitem(sys.modules, "voice_agent.tools", tools)
    monkeypatch.setitem(sys.modules, "voice_agent.tools._crm_scope", crm_scope)


@pytest.mark.asyncio
async def test_harness_start_failure_after_tool_env_change_restores_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ENV", "original-env")

    def get_tool_handlers(**_: object) -> dict[str, Any]:
        raise RuntimeError("synthetic discovery failure")

    _install_minimal_harness_imports(monkeypatch, get_tool_handlers)

    harness = PipecatToolTestHarness()
    with pytest.raises(RuntimeError, match="synthetic discovery failure"):
        await harness.start()

    assert harness._initialized is False
    assert harness.context is None
    assert harness.handlers == {}
    assert harness._restore_callbacks == []
    assert sys.modules["voice_agent.tools"].__dict__["get_tool_handlers"] is get_tool_handlers
    assert os.environ["VOICE_AGENT_TOOL_ENV"] == "original-env"


@pytest.mark.asyncio
async def test_harness_start_failure_after_partial_resources_restores_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("VOICE_AGENT_TOOL_ENV", raising=False)
    monkeypatch.setenv("WHATSAPP_BACKEND", "original-backend")

    original_mkdtemp = tempfile.mkdtemp
    created_temp_dirs: list[Path] = []

    def fake_mkdtemp(*, prefix: str) -> str:
        path = Path(original_mkdtemp(prefix=prefix, dir=tmp_path))
        created_temp_dirs.append(path)
        return str(path)

    def get_tool_handlers(**_: object) -> dict[str, Any]:
        return {"send_whatsapp_message": _original_handler}

    _install_minimal_harness_imports(monkeypatch, get_tool_handlers)
    monkeypatch.setattr("tool_tests.harness.executor.tempfile.mkdtemp", fake_mkdtemp)
    monkeypatch.setattr(
        "tool_tests.harness.executor.SampleData.load_defaults",
        classmethod(lambda cls: object()),
    )

    def failing_safety_patches(self: PipecatToolTestHarness) -> None:
        original_backend = os.environ.get("WHATSAPP_BACKEND")
        os.environ["WHATSAPP_BACKEND"] = "twilio"

        def restore_backend() -> None:
            if original_backend is None:
                os.environ.pop("WHATSAPP_BACKEND", None)
            else:
                os.environ["WHATSAPP_BACKEND"] = original_backend

        self._restore_callbacks.append(restore_backend)
        raise RuntimeError("synthetic safety patch failure")

    monkeypatch.setattr(
        PipecatToolTestHarness,
        "_apply_safety_patches",
        failing_safety_patches,
    )

    harness = PipecatToolTestHarness()
    with pytest.raises(RuntimeError, match="synthetic safety patch failure"):
        await harness.start()

    assert harness._initialized is False
    assert harness.context is None
    assert harness.handlers == {}
    assert harness._restore_callbacks == []
    assert created_temp_dirs
    assert all(not path.exists() for path in created_temp_dirs)
    assert os.environ.get("VOICE_AGENT_TOOL_ENV") is None
    assert os.environ["WHATSAPP_BACKEND"] == "original-backend"


@pytest.mark.asyncio
async def test_harness_start_cancellation_restores_environment_and_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ENV", "original-env")
    cancellation = asyncio.CancelledError("synthetic startup cancellation")

    def get_tool_handlers(**_: object) -> dict[str, Any]:
        raise cancellation

    _install_minimal_harness_imports(monkeypatch, get_tool_handlers)

    harness = PipecatToolTestHarness()
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await harness.start()

    assert exc_info.value is cancellation
    assert harness._initialized is False
    assert harness.context is None
    assert harness.handlers == {}
    assert harness._restore_callbacks == []
    assert os.environ["VOICE_AGENT_TOOL_ENV"] == "original-env"


@pytest.mark.asyncio
async def test_harness_shutdown_is_idempotent_after_failed_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("VOICE_AGENT_TOOL_ENV", raising=False)

    def get_tool_handlers(**_: object) -> dict[str, Any]:
        raise RuntimeError("synthetic discovery failure")

    _install_minimal_harness_imports(monkeypatch, get_tool_handlers)
    monkeypatch.setattr(
        "tool_tests.harness.executor.SampleData.load_defaults",
        classmethod(lambda cls: object()),
    )
    monkeypatch.setattr(
        "tool_tests.harness.executor.tempfile.mkdtemp",
        lambda *, prefix: str(tmp_path / f"{prefix}owned"),
    )

    harness = PipecatToolTestHarness()
    with pytest.raises(RuntimeError, match="synthetic discovery failure"):
        await harness.start()

    await harness.shutdown()
    await harness.shutdown()

    assert harness._initialized is False
    assert harness.context is None
    assert harness.handlers == {}
    assert harness._restore_callbacks == []
    assert os.environ.get("VOICE_AGENT_TOOL_ENV") is None


@pytest.mark.parametrize(
    ("mode", "expected_status"),
    [
        ("success_validator_replace", OutcomeStatus.SUCCESS),
        ("handler_failure_teardown_replace", OutcomeStatus.UNEXPECTED_FAILURE),
        ("cancellation_replace", None),
        ("teardown_replace", OutcomeStatus.SUCCESS),
        ("teardown_context_none", OutcomeStatus.SUCCESS),
    ],
)
@pytest.mark.asyncio
async def test_run_single_case_restores_backend_patches_after_lifecycle_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    expected_status: OutcomeStatus | None,
) -> None:
    called: list[str] = []
    harness, harness_handlers, context_handlers = _initialized_harness(
        _original_handler,
        tmp_path,
    )

    async def twilio_handler(**_: object) -> dict[str, object]:
        called.append(mode)
        if mode == "cancellation_replace":
            new_harness_handlers, new_context_handlers = _replace_lifecycle(harness, tmp_path)
            new_dicts["harness"] = new_harness_handlers
            new_dicts["context"] = new_context_handlers
            raise asyncio.CancelledError
        if mode == "handler_failure_teardown_replace":
            raise RuntimeError("synthetic handler failure")
        return {"success": True, "source": "twilio"}

    whatsapp = _install_fake_whatsapp(monkeypatch, twilio_handler)
    original_use_evolution = whatsapp._USE_EVOLUTION
    original_send_text_message = whatsapp.send_text_message
    new_dicts: dict[str, dict[str, Any]] = {}

    async def validator(_: HarnessContext, __: object) -> None:
        if mode == "success_validator_replace":
            new_harness_handlers, new_context_handlers = _replace_lifecycle(harness, tmp_path)
            new_dicts["harness"] = new_harness_handlers
            new_dicts["context"] = new_context_handlers

    async def teardown(_: HarnessContext, __: object) -> None:
        if mode in {"handler_failure_teardown_replace", "teardown_replace"}:
            new_harness_handlers, new_context_handlers = _replace_lifecycle(harness, tmp_path)
            new_dicts["harness"] = new_harness_handlers
            new_dicts["context"] = new_context_handlers
        elif mode == "teardown_context_none":
            harness.context = None

    case = ToolTestCase(
        tool_name="send_whatsapp_message",
        description=f"{mode} restoration",
        metadata={"backend": "twilio"},
        validator=validator,
        teardown=teardown,
    )

    if mode == "cancellation_replace":
        with pytest.raises(asyncio.CancelledError):
            await harness._run_single_case(case)
    else:
        result = await harness._run_single_case(case)
        assert result.status == expected_status

    assert called == [mode]
    assert whatsapp._USE_EVOLUTION is original_use_evolution
    assert whatsapp.send_text_message is original_send_text_message
    assert harness_handlers["send_whatsapp_message"] is _original_handler
    assert context_handlers["send_whatsapp_message"] is _original_handler
    if "harness" in new_dicts:
        assert new_dicts["harness"]["send_whatsapp_message"] is not _original_handler
        assert new_dicts["context"]["send_whatsapp_message"] is not _original_handler
        assert new_dicts["harness"]["send_whatsapp_message"] is not twilio_handler
        assert new_dicts["context"]["send_whatsapp_message"] is not twilio_handler
    if mode == "teardown_context_none":
        assert harness.context is None


@pytest.mark.parametrize("context_mapping", ["shared", "different", "missing"])
@pytest.mark.asyncio
async def test_run_single_case_restores_original_context_handler_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    context_mapping: str,
) -> None:
    called: list[str] = []

    async def twilio_handler(**_: object) -> dict[str, object]:
        called.append("twilio")
        return {"success": True, "source": "twilio"}

    harness, harness_handlers, context_handlers = _initialized_harness(
        _original_handler,
        tmp_path,
        context_mapping,
    )
    if context_mapping == "different":
        async def original_context_handler(**_: object) -> dict[str, object]:
            return {"success": True, "source": "context original"}

        context_handlers["send_whatsapp_message"] = original_context_handler
    original_context_handlers = context_handlers.copy()
    whatsapp = _install_fake_whatsapp(monkeypatch, twilio_handler)
    original_use_evolution = whatsapp._USE_EVOLUTION
    original_send_text_message = whatsapp.send_text_message

    result = await harness._run_single_case(
        ToolTestCase(
            tool_name="send_whatsapp_message",
            description=f"{context_mapping} context mapping restoration",
            metadata={"backend": "twilio"},
        )
    )

    assert result.status == OutcomeStatus.SUCCESS
    assert called == ["twilio"]
    assert whatsapp._USE_EVOLUTION is original_use_evolution
    assert whatsapp.send_text_message is original_send_text_message
    assert harness_handlers["send_whatsapp_message"] is _original_handler
    assert context_handlers == original_context_handlers
