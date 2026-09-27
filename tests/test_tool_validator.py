from __future__ import annotations

import asyncio
import json
import logging
import socket
from collections.abc import AsyncIterator, Callable, Iterator
from types import SimpleNamespace
from typing import Any, Literal, TypedDict, cast

import httpx
import pytest
from openai import AsyncOpenAI
from openai.types.responses import FunctionToolParam

_TOOL_TESTS_LOGGER = logging.getLogger("tool_tests")
_ORIGINAL_TOOL_TESTS_HANDLERS = list(_TOOL_TESTS_LOGGER.handlers)
_TOOL_TESTS_LOGGER.handlers = [logging.NullHandler()]
try:
    from tool_tests import tool_validator
finally:
    _TOOL_TESTS_LOGGER.handlers = list(_ORIGINAL_TOOL_TESTS_HANDLERS)


RawTool = dict[str, Any]
JsonObject = dict[str, object]
JsonList = list[object]


class CapturedRequest(TypedDict):
    model: object
    input: object
    tools: object
    max_output_tokens: object
    store: object
    tool_choice: object


@pytest.fixture(autouse=True)
def restore_tool_validator_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def deny_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("test attempted a real network connection")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    fake_settings = SimpleNamespace(
        openai_api_key="sk-fake-test-key",
        openai_base_url="https://sdk-fixture.invalid/v1",
        openai_model="gpt-test-fixture",
        openai_organization="",
        llm_stream_timeout_s=1,
    )
    monkeypatch.setattr("tool_tests.tool_validator.SETTINGS", fake_settings)
    for key in (
        "OPENAI_API_KEY",
        "SUPABASE_URL",
        "SUPABASE_KEY",
        "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_SERVICE_KEY",
        "RUN_POSTGRES_MIGRATION_INTEGRATION",
        "RUN_REDIS_BROKER_INTEGRATION",
        "RUN_FRONTEND_PROXY_INTEGRATION",
        "RUN_PRODUCT_ENGINE_INTEGRATION",
        "RUN_RELEASE_IMAGE_INTEGRATION",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(_TOOL_TESTS_LOGGER, "handlers", [logging.NullHandler()])
    yield


class FakeStream:
    def __init__(
        self,
        events: list[object],
        *,
        iteration_error: BaseException | None = None,
        exit_error: BaseException | None = None,
    ) -> None:
        self._events = events
        self._iteration_error = iteration_error
        self._exit_error = exit_error
        self.exits = 0

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: object,
    ) -> bool:
        self.exits += 1
        if self._exit_error is not None:
            raise self._exit_error
        return False

    def __aiter__(self) -> AsyncIterator[object]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[object]:
        for event in self._events:
            yield event
        if self._iteration_error is not None:
            raise self._iteration_error


class SameFrameHistoricalCancellationStream:
    def __init__(self) -> None:
        self.exits = 0

    async def __aenter__(self) -> SameFrameHistoricalCancellationStream:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: object,
    ) -> bool:
        self.exits += 1
        return False

    def __aiter__(self) -> AsyncIterator[object]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[object]:
        yield created_event("resp_same_frame_historical")
        try:
            raise asyncio.CancelledError("historical same-frame cancellation")
        except asyncio.CancelledError as exc:
            historical = exc
        failure = RuntimeError("ordinary failure after historical cancellation")
        failure.__context__ = historical
        raise failure


class CapturingResponses:
    def __init__(self, stream_factory: Callable[[], object]) -> None:
        self.requests: list[CapturedRequest] = []
        self._stream_factory = stream_factory

    def stream(self, **kwargs: object) -> object:
        self.requests.append(
            {
                "model": kwargs.get("model"),
                "input": kwargs.get("input"),
                "tools": kwargs.get("tools"),
                "max_output_tokens": kwargs.get("max_output_tokens"),
                "store": kwargs.get("store"),
                "tool_choice": kwargs.get("tool_choice"),
            }
        )
        return self._stream_factory()


class CapturingClient:
    def __init__(
        self,
        stream_factory: Callable[[], object],
        *,
        close_error: BaseException | None = None,
    ) -> None:
        self.responses = CapturingResponses(stream_factory)
        self.close_calls = 0
        self._close_error = close_error

    async def close(self) -> None:
        self.close_calls += 1
        if self._close_error is not None:
            raise self._close_error

    def is_closed(self) -> bool:
        return self.close_calls > 0


class RaisingResponses:
    def stream(self, **_kwargs: object) -> object:
        raise RuntimeError("synthetic stream manager construction failure")


class RaisingClient:
    def __init__(self) -> None:
        self.responses = RaisingResponses()


class EnterRaisesManager:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.exit_calls = 0

    async def __aenter__(self) -> object:
        raise self.exc

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: object,
    ) -> None:
        self.exit_calls += 1


class EnterRaisesResponses:
    def __init__(self, manager: EnterRaisesManager) -> None:
        self.manager = manager

    def stream(self, **_kwargs: object) -> EnterRaisesManager:
        return self.manager


class EnterRaisesClient:
    def __init__(self, manager: EnterRaisesManager) -> None:
        self.responses = EnterRaisesResponses(manager)


class FailingAsyncOpenAI:
    instances: list[FailingAsyncOpenAI] = []

    def __init__(self, **_kwargs: object) -> None:
        FailingAsyncOpenAI.instances.append(self)
        raise RuntimeError("synthetic client construction failure")


class SecretCodeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(f"secret code {code}")
        self.code = code


def raw_tool(name: str = "safe") -> RawTool:
    return {
        "name": name,
        "description": "Safe tool",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    }


def raw_tool_with_optional_value() -> RawTool:
    return {
        "name": "example",
        "description": "Example tool",
        "parameters": {
            "type": "object",
            "properties": {
                "required_value": {"type": "string"},
                "optional_value": {"type": "integer"},
            },
            "required": ["required_value"],
        },
    }


def converted_tool(name: str = "safe") -> FunctionToolParam:
    return tool_validator._convert_tool_for_responses(raw_tool(name))


def converted_optional_tool() -> FunctionToolParam:
    return tool_validator._convert_tool_for_responses(raw_tool_with_optional_value())


def created_event(response_id: str = "resp_fixture") -> SimpleNamespace:
    return SimpleNamespace(
        type="response.created",
        response=SimpleNamespace(id=response_id, status="in_progress", output=[]),
    )


def completed_event(
    response_id: str = "resp_fixture",
    *,
    status: str = "completed",
    error: object = None,
    incomplete_details: object = None,
    output: list[object] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(
            id=response_id,
            status=status,
            error=error,
            incomplete_details=incomplete_details,
            output=[] if output is None else output,
        ),
    )


def terminal_event(
    kind: Literal["response.failed", "response.incomplete", "error"],
) -> SimpleNamespace:
    return SimpleNamespace(type=kind, response=SimpleNamespace(id="resp_terminal"))


def sdk_sse(event: JsonObject) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def sdk_response_event(
    event_type: str,
    status: str,
    response_id: str = "resp_sdk",
    *,
    output: JsonList | None = None,
    error: object = None,
    incomplete_details: object = None,
) -> JsonObject:
    response: JsonObject = {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "gpt-4.1-mini",
        "output": [] if output is None else output,
    }
    if event_type == "response.completed":
        response["error"] = error
        response["incomplete_details"] = incomplete_details
    return {"type": event_type, "sequence_number": 0, "response": response}


async def load_one_tool(_self: tool_validator.ToolValidator) -> list[RawTool]:
    return [raw_tool()]


def install_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    validator: tool_validator.ToolValidator,
    client: object,
) -> None:
    monkeypatch.setattr(validator, "_remote_client", lambda: client)


def test_responses_converter_makes_optional_properties_strict_and_nullable() -> None:
    original = raw_tool_with_optional_value()

    converted = tool_validator._convert_tool_for_responses(original)

    parameters = converted["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["required"] == ["required_value", "optional_value"]
    properties = parameters["properties"]
    assert isinstance(properties, dict)
    assert properties["optional_value"] == {
        "anyOf": [{"type": "integer"}, {"type": "null"}]
    }
    assert parameters["additionalProperties"] is False
    assert original["parameters"]["required"] == ["required_value"]


def test_converter_returns_function_tool_param_shape_without_mutating_input() -> None:
    original = raw_tool_with_optional_value()

    converted = converted_optional_tool()

    assert converted["type"] == "function"
    assert converted["name"] == "example"
    assert converted["description"] == "Example tool"
    assert converted["strict"] is True
    assert original["parameters"]["required"] == ["required_value"]


@pytest.mark.asyncio
async def test_local_validation_never_calls_remote_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def remote_must_not_run(
        _self: tool_validator.ToolValidator,
    ) -> tuple[list[tool_validator.ToolTestResult], list[tool_validator.SchemaIssue]]:
        raise AssertionError("remote validation was called without explicit opt-in")

    def client_must_not_construct(**_kwargs: object) -> object:
        raise AssertionError("local validation constructed a provider client")

    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator.ToolValidator, "validate_all_tools", remote_must_not_run)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", client_must_not_construct)

    assert await tool_validator.run_validation(remote=False) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "expected_message"),
    [
        pytest.param([], None, id="empty stream"),
        pytest.param([created_event(), terminal_event("response.failed")], "failed", id="failed"),
        pytest.param(
            [created_event(), terminal_event("response.incomplete")],
            "incomplete",
            id="incomplete",
        ),
        pytest.param([created_event(), terminal_event("error")], "error", id="error"),
        pytest.param([created_event()], "completed", id="progress then eof"),
    ],
)
async def test_remote_smoke_fails_closed_when_stream_does_not_complete(
    monkeypatch: pytest.MonkeyPatch,
    events: list[object],
    expected_message: str | None,
) -> None:
    client = CapturingClient(lambda: FakeStream(events))
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.mode == "responses"
    if expected_message is not None:
        assert expected_message in result.message.lower()


@pytest.mark.asyncio
async def test_remote_smoke_forbids_tool_choice_dispatch_and_preserves_request_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(lambda: FakeStream([created_event(), completed_event()]))
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is True
    request = client.responses.requests[0]
    assert request["tool_choice"] == "none"
    assert request["max_output_tokens"] == 32
    assert request["store"] is False
    assert request["tools"] == [converted_tool()]
    assert "Acknowledge receipt of tool definitions." in json.dumps(request["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal",
    [
        pytest.param(completed_event(status="failed"), id="completed status failed"),
        pytest.param(completed_event(error={"message": "synthetic"}), id="completed with error"),
        pytest.param(
            completed_event(incomplete_details={"reason": "max_output_tokens"}),
            id="completed with incomplete details",
        ),
        pytest.param(
            completed_event(output=[{"type": "function_call", "name": "safe"}]),
            id="completed with function output",
        ),
    ],
)
async def test_remote_smoke_rejects_contradictory_completed_payload(
    monkeypatch: pytest.MonkeyPatch,
    terminal: SimpleNamespace,
) -> None:
    client = CapturingClient(lambda: FakeStream([created_event(), terminal]))
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_fixture"


@pytest.mark.asyncio
async def test_remote_smoke_rejects_function_call_seen_before_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    function_event = SimpleNamespace(
        type="response.output_item.added",
        item=SimpleNamespace(type="function_call", name="safe"),
        response=SimpleNamespace(id="resp_fixture"),
    )
    client = CapturingClient(
        lambda: FakeStream([created_event(), function_event, completed_event()])
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_fixture"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type",
    [
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
    ],
)
async def test_remote_smoke_rejects_function_argument_events_before_completion(
    monkeypatch: pytest.MonkeyPatch,
    event_type: str,
) -> None:
    function_event = SimpleNamespace(
        type=event_type,
        response=SimpleNamespace(id="resp_argument_event"),
    )
    client = CapturingClient(
        lambda: FakeStream([created_event(), function_event, completed_event()])
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_fixture"


@pytest.mark.asyncio
async def test_remote_failure_preserves_observed_response_id_and_bounds_raw_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-proj-secret-fixture"
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_before_transport_failure")],
            iteration_error=RuntimeError(
                f"synthetic transport failed with Authorization: Bearer {secret} "
                + ("x" * 2048)
            ),
        )
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_before_transport_failure"
    assert result.raw_error is not None
    assert secret not in result.raw_error
    assert "Authorization" not in result.raw_error
    assert len(result.raw_error) <= 512


@pytest.mark.asyncio
async def test_remote_failure_redacts_short_secrets_from_result_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-short-secret"
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_secret")],
            iteration_error=RuntimeError(f"provider rejected key {secret}"),
        )
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    monkeypatch.setattr(_TOOL_TESTS_LOGGER, "propagate", True)
    caplog.set_level(logging.ERROR, logger="tool_tests")

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.raw_error is not None
    assert secret not in result.raw_error
    assert secret not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        pytest.param(
            SimpleNamespace(
                type="response.failed",
                code="sk-event-code-secret",
                response=SimpleNamespace(id="resp_event_code"),
            ),
            id="event code",
        ),
        pytest.param(
            completed_event(
                "resp_error_code",
                error=SecretCodeError("sk-error-code-secret"),
            ),
            id="error code",
        ),
        pytest.param(
            completed_event("resp_status_secret", status="sk-status-secret"),
            id="status string",
        ),
    ],
)
async def test_remote_failure_redacts_event_error_and_status_codes_from_result_export_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    event: object,
) -> None:
    secrets = ("sk-event-code-secret", "sk-error-code-secret", "sk-status-secret")
    client = CapturingClient(lambda: FakeStream([created_event("resp_secret_codes"), event]))
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    monkeypatch.setattr(_TOOL_TESTS_LOGGER, "propagate", True)
    caplog.set_level(logging.ERROR, logger="tool_tests")

    result = await validator.run_remote_test([converted_tool()], label="synthetic")
    exported = validator.export_results([result], [])

    assert result.success is False
    assert result.raw_error is not None
    for secret in secrets:
        assert secret not in result.raw_error
        assert secret not in exported
        assert secret not in caplog.text


@pytest.mark.asyncio
async def test_remote_smoke_reports_manager_construction_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, RaisingClient())

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id is None
    assert result.raw_error is not None
    assert "RuntimeError" in result.raw_error


@pytest.mark.asyncio
async def test_remote_smoke_does_not_exit_manager_when_enter_raises_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = EnterRaisesManager(RuntimeError("synthetic enter failure"))
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, EnterRaisesClient(manager))

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.raw_error is not None
    assert "RuntimeError" in result.raw_error
    assert manager.exit_calls == 0


@pytest.mark.asyncio
async def test_remote_smoke_does_not_exit_manager_when_enter_raises_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation = asyncio.CancelledError("synthetic enter cancellation")
    manager = EnterRaisesManager(cancellation)
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, EnterRaisesClient(manager))

    with pytest.raises(asyncio.CancelledError) as exc:
        await validator.run_remote_test([converted_tool()], label="synthetic")

    assert exc.value is cancellation
    assert manager.exit_calls == 0


@pytest.mark.asyncio
async def test_completed_response_followed_by_stream_close_error_fails_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(
        lambda: FakeStream(
            [
                created_event("resp_close_after_completed"),
                completed_event("resp_close_after_completed"),
            ],
            exit_error=RuntimeError("synthetic stream close failure"),
        )
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_close_after_completed"
    assert result.raw_error is not None
    assert "RuntimeError" in result.raw_error


@pytest.mark.asyncio
async def test_run_validation_closes_owned_remote_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(lambda: FakeStream([created_event(), completed_event()]))
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    assert await tool_validator.run_validation(remote=True) == 0
    assert len(client.responses.requests) == 2
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_owned_client_close_is_idempotent_and_prevents_reuse_after_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(lambda: FakeStream([created_event(), completed_event()]))
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)
    validator = tool_validator.ToolValidator()
    owned_client: object = validator._remote_client()
    assert owned_client is client

    await validator.aclose()
    await validator.aclose()

    assert client.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        validator._remote_client()


@pytest.mark.asyncio
async def test_client_construction_failure_creates_no_cached_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FailingAsyncOpenAI.instances.clear()
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", FailingAsyncOpenAI)
    validator = tool_validator.ToolValidator()

    with pytest.raises(RuntimeError, match="construction failure"):
        validator._remote_client()

    assert validator.client is None
    assert len(FailingAsyncOpenAI.instances) == 1


@pytest.mark.asyncio
async def test_run_validation_uses_one_catalog_snapshot_for_schema_remote_and_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads = 0
    exported_schema_counts: list[int] = []
    client = CapturingClient(lambda: FakeStream([created_event(), completed_event()]))

    async def load_tools(_self: tool_validator.ToolValidator) -> list[RawTool]:
        nonlocal loads
        loads += 1
        if loads > 1:
            return [
                {
                    "name": "late_invalid",
                    "description": "Late invalid tool",
                    "parameters": {"type": "string", "properties": {}},
                }
            ]
        return [raw_tool("first")]

    def capture_export(
        self: tool_validator.ToolValidator,
        results: list[tool_validator.ToolTestResult],
        schema_issues: list[tool_validator.SchemaIssue],
    ) -> str:
        exported_schema_counts.append(len(schema_issues))
        return original_export(self, results, schema_issues)

    original_export = tool_validator.ToolValidator.export_results
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_tools)
    monkeypatch.setattr(tool_validator.ToolValidator, "export_results", capture_export)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    assert await tool_validator.run_validation(remote=True) == 0
    assert loads == 1
    assert len(client.responses.requests) == 2
    assert exported_schema_counts == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
async def test_empty_catalog_is_nonzero_without_client_or_request(
    monkeypatch: pytest.MonkeyPatch,
    remote: bool,
) -> None:
    async def empty_catalog(_self: tool_validator.ToolValidator) -> list[RawTool]:
        return []

    def client_must_not_construct(**_kwargs: object) -> object:
        raise AssertionError("empty catalog constructed a remote client")

    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", empty_catalog)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", client_must_not_construct)

    assert await tool_validator.run_validation(remote=remote) > 0


@pytest.mark.asyncio
async def test_remote_failures_aggregate_to_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(
        lambda: FakeStream([created_event(), terminal_event("response.failed")])
    )
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    assert await tool_validator.run_validation(remote=True) == 2


@pytest.mark.asyncio
async def test_run_validation_attempts_client_cleanup_when_export_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(lambda: FakeStream([created_event(), completed_event()]))

    def export_fails(
        _self: tool_validator.ToolValidator,
        _results: list[tool_validator.ToolTestResult],
        _schema_issues: list[tool_validator.SchemaIssue],
    ) -> str:
        raise RuntimeError("synthetic export failure")

    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator.ToolValidator, "export_results", export_fails)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    with pytest.raises(RuntimeError, match="synthetic export failure"):
        await tool_validator.run_validation(remote=True)
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_run_validation_propagates_cancellation_and_still_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation = asyncio.CancelledError("synthetic cancellation")
    client = CapturingClient(
        lambda: FakeStream([created_event("resp_cancel")], iteration_error=cancellation)
    )
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    with pytest.raises(asyncio.CancelledError) as exc:
        await tool_validator.run_validation(remote=True)

    assert exc.value is cancellation
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_run_validation_cancellation_survives_stream_and_client_close_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation = asyncio.CancelledError("synthetic original cancellation")
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_cancel_both_cleanup")],
            iteration_error=cancellation,
            exit_error=RuntimeError("synthetic stream close failure"),
        ),
        close_error=RuntimeError("synthetic client close failure"),
    )
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    with pytest.raises(asyncio.CancelledError) as exc:
        await tool_validator.run_validation(remote=True)

    assert exc.value is cancellation
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_iteration_cancellation_survives_distinct_stream_close_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = asyncio.CancelledError("synthetic original cancellation")
    cleanup = asyncio.CancelledError("synthetic cleanup cancellation")
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_cancel_precedence")],
            iteration_error=original,
            exit_error=cleanup,
        )
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    with pytest.raises(asyncio.CancelledError) as exc:
        await validator.run_remote_test([converted_tool()], label="synthetic")

    assert exc.value is original


@pytest.mark.asyncio
async def test_client_close_failure_makes_otherwise_successful_validation_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(
        lambda: FakeStream([created_event(), completed_event()]),
        close_error=RuntimeError("synthetic client close failure"),
    )
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    assert await tool_validator.run_validation(remote=True) > 0
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_run_validation_is_nonzero_when_stream_and_client_cleanup_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_double_cleanup"), completed_event("resp_double_cleanup")],
            exit_error=RuntimeError("synthetic stream close failure"),
        ),
        close_error=RuntimeError("synthetic client close failure"),
    )
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    assert await tool_validator.run_validation(remote=True) > 0
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_primary_iteration_failure_survives_stream_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_primary_failure")],
            iteration_error=ValueError("primary secret sk-primary-never-export"),
            exit_error=RuntimeError("synthetic stream close failure"),
        )
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_primary_failure"
    assert result.raw_error is not None
    assert "ValueError" in result.raw_error
    assert "sk-primary-never-export" not in result.raw_error


@pytest.mark.asyncio
async def test_run_validation_primary_stream_and_client_cleanup_failures_are_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_combined_primary")],
            iteration_error=ValueError("primary secret sk-combined-never-export"),
            exit_error=RuntimeError("synthetic stream close failure"),
        ),
        close_error=RuntimeError("synthetic client close failure"),
    )
    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)

    assert await tool_validator.run_validation(remote=True) > 0
    assert client.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name",
    ["load_tools", "load_converted_tools", "run_schema_checks"],
)
async def test_run_validation_closes_and_preserves_primary_setup_failures(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
) -> None:
    primary = RuntimeError(f"synthetic {method_name} failure")
    close_attempts = 0

    async def load_tools(_self: tool_validator.ToolValidator) -> list[RawTool]:
        if method_name == "load_tools":
            raise primary
        return [raw_tool()]

    async def load_converted_tools(
        _self: tool_validator.ToolValidator,
        _tools: list[RawTool],
    ) -> list[FunctionToolParam]:
        if method_name == "load_converted_tools":
            raise primary
        return [converted_tool()]

    def run_schema_checks(
        _self: tool_validator.ToolValidator,
        _converted_tools: list[FunctionToolParam],
    ) -> list[tool_validator.SchemaIssue]:
        if method_name == "run_schema_checks":
            raise primary
        return []

    async def close_spy(_self: tool_validator.ToolValidator) -> None:
        nonlocal close_attempts
        close_attempts += 1

    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_tools)
    monkeypatch.setattr(tool_validator.ToolValidator, "load_converted_tools", load_converted_tools)
    monkeypatch.setattr(tool_validator.ToolValidator, "run_schema_checks", run_schema_checks)
    monkeypatch.setattr(tool_validator.ToolValidator, "aclose", close_spy)

    with pytest.raises(RuntimeError) as exc:
        await tool_validator.run_validation(remote=True)

    assert exc.value is primary
    assert close_attempts == 1


@pytest.mark.asyncio
async def test_run_validation_does_not_create_detached_cleanup_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(lambda: FakeStream([created_event(), completed_event()]))
    created_tasks: list[asyncio.Task[object]] = []

    def create_task_spy(coro: object, *_args: object, **_kwargs: object) -> asyncio.Task[object]:
        raise AssertionError(f"detached task created for {coro!r}")

    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", lambda **_kwargs: client)
    monkeypatch.setattr(asyncio, "create_task", create_task_spy)

    assert await tool_validator.run_validation(remote=True) == 0
    assert created_tasks == []


async def run_real_sdk_case(
    monkeypatch: pytest.MonkeyPatch,
    stream: httpx.AsyncByteStream,
    *,
    status_code: int = 200,
) -> tool_validator.ToolTestResult:
    async def transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    client = AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://sdk-fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    try:
        return await validator.run_remote_test([converted_tool()], label="synthetic")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_real_sdk_run_validation_uses_one_configured_client_and_closes_each_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[JsonObject] = []
    factory_kwargs: list[JsonObject] = []
    response_closes = 0
    created_clients: list[AsyncOpenAI] = []

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress"))
            yield sdk_sse(sdk_response_event("response.completed", "completed"))

        async def aclose(self) -> None:
            nonlocal response_closes
            response_closes += 1

    async def transport(request: httpx.Request) -> httpx.Response:
        requests.append(cast(JsonObject, json.loads(request.content.decode())))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Bytes(),
        )

    def client_factory(**kwargs: object) -> AsyncOpenAI:
        factory_kwargs.append(cast(JsonObject, dict(kwargs)))
        client = AsyncOpenAI(
            api_key=cast(str, kwargs["api_key"]),
            base_url=cast(str, kwargs["base_url"]),
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
        )
        created_clients.append(client)
        return client

    monkeypatch.setattr(tool_validator.ToolValidator, "load_tools", load_one_tool)
    monkeypatch.setattr(tool_validator, "AsyncOpenAI", client_factory)

    assert await tool_validator.run_validation(remote=True) == 0

    assert len(created_clients) == 1
    assert created_clients[0].is_closed()
    assert len(requests) == 2
    assert response_closes == 2
    assert factory_kwargs[0]["api_key"] == "sk-fake-test-key"
    assert factory_kwargs[0]["base_url"] == "https://sdk-fixture.invalid/v1"
    assert requests[0]["model"] == "gpt-test-fixture"
    assert requests[0]["tool_choice"] == "none"
    assert "Acknowledge receipt of tool definitions." in json.dumps(requests[0]["input"])


@pytest.mark.asyncio
async def test_real_sdk_mocktransport_serializes_typed_request_and_completed_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[JsonObject] = []

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress"))
            yield sdk_sse(sdk_response_event("response.completed", "completed"))

    async def transport(request: httpx.Request) -> httpx.Response:
        requests.append(cast(JsonObject, json.loads(request.content.decode())))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Bytes(),
        )

    client = AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://sdk-fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    try:
        result = await validator.run_remote_test([converted_tool()], label="synthetic")
    finally:
        await client.close()

    assert result.success is True
    assert result.request_id == "resp_sdk"
    assert requests[0]["tool_choice"] == "none"
    assert requests[0]["max_output_tokens"] == 32
    assert requests[0]["store"] is False
    assert requests[0]["tools"] == [converted_tool()]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "status"),
    [
        ("response.failed", "failed"),
        ("response.incomplete", "incomplete"),
        ("error", "failed"),
    ],
)
async def test_real_sdk_terminal_failures_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    event_type: str,
    status: str,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_sdk_fail"))
            yield sdk_sse(sdk_response_event(event_type, status, "resp_sdk_fail"))

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id == "resp_sdk_fail"


@pytest.mark.asyncio
async def test_real_sdk_empty_body_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            if False:
                yield b""

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id is None


@pytest.mark.asyncio
async def test_real_sdk_progress_then_eof_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_sdk_eof"))

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id == "resp_sdk_eof"


@pytest.mark.asyncio
async def test_real_sdk_done_before_completed_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_done_only"))
            yield b"data: [DONE]\n\n"

    async def transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Bytes(),
        )

    client = AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://sdk-fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    try:
        result = await validator.run_remote_test([converted_tool()], label="synthetic")
    finally:
        await client.close()

    assert result.success is False
    assert result.request_id == "resp_done_only"


@pytest.mark.asyncio
async def test_real_sdk_done_only_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: [DONE]\n\n"

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id is None


@pytest.mark.asyncio
async def test_real_sdk_terminal_without_created_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.failed", "failed", "resp_terminal_only"))

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id is None


@pytest.mark.asyncio
async def test_real_sdk_completed_without_created_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(
                sdk_response_event("response.completed", "completed", "resp_completed_only")
            )

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id is None


@pytest.mark.asyncio
async def test_real_sdk_inconsistent_completed_payload_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_sdk_bad"))
            yield sdk_sse(sdk_response_event("response.completed", "failed", "resp_sdk_bad"))

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id == "resp_sdk_bad"


@pytest.mark.asyncio
async def test_real_sdk_completed_function_output_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    function_output: JsonList = [
        {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "safe",
            "arguments": "{}",
            "status": "completed",
        }
    ]

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_sdk_tool"))
            yield sdk_sse(
                sdk_response_event(
                    "response.completed",
                    "completed",
                    "resp_sdk_tool",
                    output=function_output,
                )
            )

    result = await run_real_sdk_case(monkeypatch, Bytes())

    assert result.success is False
    assert result.request_id == "resp_sdk_tool"


@pytest.mark.asyncio
async def test_real_sdk_malformed_sse_fails_with_observed_response_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_bad_json"))
            yield b"data: {not-json}\n\n"

    async def transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Bytes(),
        )

    client = AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://sdk-fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    try:
        result = await validator.run_remote_test([converted_tool()], label="synthetic")
    finally:
        await client.close()

    assert result.success is False
    assert result.request_id == "resp_bad_json"


@pytest.mark.asyncio
async def test_real_sdk_transport_failure_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def transport(_request: httpx.Request) -> httpx.Response:
        raise RuntimeError("synthetic transport failure")

    client = AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://sdk-fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    try:
        result = await validator.run_remote_test([converted_tool()], label="synthetic")
    finally:
        await client.close()

    assert result.success is False
    assert result.request_id is None


@pytest.mark.asyncio
async def test_real_sdk_stream_close_failure_preserves_active_cancellation_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation = asyncio.CancelledError("synthetic iteration cancellation")
    cleanup_failure = RuntimeError("synthetic stream close failure")
    closes = 0

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sdk_sse(sdk_response_event("response.created", "in_progress", "resp_cancel_sdk"))
            raise cancellation

        async def aclose(self) -> None:
            nonlocal closes
            closes += 1
            raise cleanup_failure

    async def transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Bytes(),
        )

    client = AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://sdk-fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)),
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)
    try:
        with pytest.raises(asyncio.CancelledError) as exc:
            await validator.run_remote_test([converted_tool()], label="synthetic")
    finally:
        await client.close()

    assert exc.value is cancellation
    assert cleanup_failure.__context__ is cancellation
    assert closes == 1


@pytest.mark.asyncio
async def test_same_frame_historical_cancellation_context_does_not_reclassify_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CapturingClient(lambda: SameFrameHistoricalCancellationStream())
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_same_frame_historical"
    assert result.raw_error is not None
    assert "RuntimeError" in result.raw_error
    assert "CancelledError" not in result.raw_error


@pytest.mark.asyncio
async def test_unrelated_historical_cancellation_context_does_not_reclassify_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    historical = asyncio.CancelledError("historical cancellation")
    cleanup_failure = RuntimeError("synthetic unrelated cleanup failure")
    cleanup_failure.__context__ = historical
    client = CapturingClient(
        lambda: FakeStream(
            [created_event("resp_historical")],
            iteration_error=RuntimeError("synthetic ordinary primary failure"),
            exit_error=cleanup_failure,
        )
    )
    validator = tool_validator.ToolValidator()
    install_fake_client(monkeypatch, validator, client)

    result = await validator.run_remote_test([converted_tool()], label="synthetic")

    assert result.success is False
    assert result.request_id == "resp_historical"
    assert result.raw_error is not None
    assert "RuntimeError" in result.raw_error
    assert "CancelledError" not in result.raw_error
