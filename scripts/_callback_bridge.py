"""Strict callback bridge for script-owned generated tool adapters."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping, Protocol, cast

if TYPE_CHECKING:
    from pipecat.services.llm_service import FunctionCallParams

    from voice_agent.tools._execution import ToolExecutionSession


class _OmittedArguments:
    pass


OMITTED_ARGUMENTS = _OmittedArguments()


class ToolInvocationRejected(Exception):
    """Tool invocation was rejected before handler entry."""

    def __init__(self, payload: Mapping[str, object]) -> None:
        self.payload = dict(payload)
        super().__init__(str(self.payload.get("error", "tool_invocation_rejected")))


class ToolProtocolFault(Exception):
    """Generated callback protocol was violated."""

    def __init__(self, message: str, payload: Mapping[str, object] | None = None) -> None:
        self.payload = dict(payload or protocol_fault_payload(message))
        super().__init__(message)


@dataclass(slots=True)
class _AdapterParams:
    arguments: Mapping[str, Any]
    tool_call_id: str
    result_callback: Callable[[Any], Awaitable[None]]


class GeneratedToolHandler(Protocol):
    async def __call__(self, params: "FunctionCallParams") -> object | None:
        ...


def protocol_fault_payload(message: str, **diagnostics: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "success": False,
        "error": message,
        "operation_status": "unknown",
        "effect_status": "unknown",
        "uncertain": True,
        "retryable": False,
    }
    payload.update(diagnostics)
    return payload


def not_started_payload(message: str) -> dict[str, object]:
    return {
        "success": False,
        "error": message,
        "operation_status": "failed",
        "effect_status": "not_started",
        "uncertain": False,
        "retryable": False,
    }


def validate_invocation_id(invocation_id: object) -> str:
    if not isinstance(invocation_id, str):
        raise ToolInvocationRejected(not_started_payload("tool_invocation_id_required"))
    if not invocation_id or invocation_id.strip() != invocation_id:
        raise ToolInvocationRejected(not_started_payload("tool_invocation_id_required"))
    return invocation_id


def parse_json_object(raw: object) -> dict[str, Any]:
    if raw is OMITTED_ARGUMENTS:
        return {}
    if raw is None:
        raise ToolInvocationRejected(not_started_payload("tool_arguments_must_be_json_object"))
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise ToolInvocationRejected(
                not_started_payload("tool_arguments_invalid_json")
            ) from exc
    else:
        parsed = raw
    if not isinstance(parsed, dict):
        raise ToolInvocationRejected(not_started_payload("tool_arguments_must_be_json_object"))
    _ensure_json_value(parsed)
    return dict(parsed)


async def invoke_generated_tool(
    *,
    handler: GeneratedToolHandler,
    execution_session: "ToolExecutionSession",
    tool_name: str,
    arguments: Mapping[str, Any],
    invocation_id: str,
) -> Any:
    """Invoke one generated root adapter and return its single callback value.

    This intentionally uses a structural cast because generated root adapters
    only read ``arguments``, ``tool_call_id`` and ``result_callback``. The
    script owns session lifetime; this bridge validates provenance but never
    creates, retries, or replaces sessions.
    """

    from voice_agent.tools._execution import validate_handler_provenance

    if execution_session.is_closed:
        raise ToolProtocolFault("tool_execution_session_closed")
    invocation_id = validate_invocation_id(invocation_id)
    _ensure_json_value(arguments)
    if not validate_handler_provenance(handler, execution_session):
        raise ToolProtocolFault("tool_handler_provenance_invalid")

    callbacks: list[Any] = []

    async def result_callback(result: Any, *, properties: Any = None) -> None:
        if properties is not None:
            raise ToolProtocolFault(
                "tool_callback_properties_unsupported",
                protocol_fault_payload(
                    "tool_callback_properties_unsupported",
                    callback_payload=result,
                ),
            )
        callbacks.append(result)

    params = _AdapterParams(
        arguments=dict(arguments),
        tool_call_id=invocation_id,
        result_callback=result_callback,
    )
    try:
        returned = await handler(cast("FunctionCallParams", params))
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        raise
    except ToolProtocolFault:
        raise
    except BaseException:
        raise ToolProtocolFault(
            "tool_execution_protocol_fault",
            protocol_fault_payload("tool_execution_protocol_fault", callback_payloads=callbacks),
        ) from None

    if returned is not None:
        raise ToolProtocolFault(
            "tool_handler_returned_value",
            protocol_fault_payload("tool_handler_returned_value", callback_payload=callbacks[0])
            if callbacks
            else protocol_fault_payload("tool_handler_returned_value"),
        )
    if len(callbacks) != 1:
        raise ToolProtocolFault(
            "tool_callback_count_invalid",
            protocol_fault_payload("tool_callback_count_invalid", callback_payloads=callbacks),
        )
    try:
        _ensure_json_value(callbacks[0])
    except ToolInvocationRejected as exc:
        raise ToolProtocolFault(
            "tool_callback_payload_invalid",
            protocol_fault_payload(
                "tool_callback_payload_invalid",
                validation_error=str(exc),
            ),
        ) from exc
    return callbacks[0]


def result_is_success(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return True
    if payload.get("success") is False:
        return False
    if payload.get("uncertain") is True:
        return False
    if payload.get("retryable") is True:
        return False
    operation_status = payload.get("operation_status")
    if operation_status in {"failed", "pending", "uncertain", "unknown"}:
        return False
    effect_status = payload.get("effect_status")
    if effect_status == "unknown":
        return False
    if payload.get("error"):
        return False
    return True


def error_text(payload: Any) -> str | None:
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, str):
            return error
        operation_status = payload.get("operation_status")
        if isinstance(operation_status, str) and operation_status in {
            "failed",
            "pending",
            "uncertain",
            "unknown",
        }:
            return operation_status
        if payload.get("uncertain") is True:
            return "tool_execution_uncertain"
    return None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _ensure_json_value(value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise ToolInvocationRejected(not_started_payload("tool_arguments_not_json"))
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ToolInvocationRejected(not_started_payload("tool_arguments_not_json"))
            _ensure_json_value(item)
    elif isinstance(value, list):
        for item in value:
            _ensure_json_value(item)
    else:
        raise ToolInvocationRejected(not_started_payload("tool_arguments_not_json"))
