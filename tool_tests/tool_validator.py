from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Dict, List, Optional, Protocol, Tuple

from openai import AsyncOpenAI, AsyncStream
from openai.types.responses.function_tool_param import FunctionToolParam
from openai.types.responses.response_input_param import ResponseInputParam

from voice_agent.config import SETTINGS
from voice_agent.tools.server import get_mcp_server_async

from .logger import configure_logger

logger = configure_logger()

_DIAGNOSTIC_LIMIT = 500
_ASYNC_STREAM_CODE = AsyncStream.__stream__.__code__


class _StreamManager(Protocol):
    async def __aenter__(self) -> AsyncIterable[object]: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


@dataclass
class SchemaIssue:
    tool: str
    path: str
    message: str


@dataclass
class ToolTestResult:
    tool: str
    success: bool
    mode: str
    message: str
    request_id: Optional[str] = None
    raw_error: Optional[str] = None
    schema_issues: List[SchemaIssue] = field(default_factory=list)


class ToolValidator:
    """
    Validates MCP tool schemas and performs lightweight OpenAI Responses API smoke tests.
    """

    def __init__(self) -> None:
        self.client: AsyncOpenAI | None = None
        self._closed = False

    def _remote_client(self) -> AsyncOpenAI:
        """Create the paid-provider client only for an explicit remote validation."""
        if self._closed:
            raise RuntimeError("ToolValidator client owner is closed")
        if self.client is None:
            self.client = AsyncOpenAI(
                api_key=SETTINGS.openai_api_key,
                base_url=SETTINGS.openai_base_url,
                organization=getattr(SETTINGS, "openai_organization", "") or None,
                timeout=getattr(SETTINGS, "llm_stream_timeout_s", 30),
            )
        return self.client

    async def aclose(self) -> None:
        """Close the owned provider client exactly once."""
        if self._closed:
            return
        self._closed = True
        if self.client is not None:
            await self.client.close()

    async def load_tools(self) -> List[Dict[str, Any]]:
        mcp_server = await get_mcp_server_async()
        return mcp_server.list_tools()

    async def load_converted_tools(self, tools: List[Dict[str, Any]]) -> List[FunctionToolParam]:
        converted = [_convert_tool_for_responses(tool) for tool in tools]
        logger.debug("Converted %d tools for Responses API", len(converted))
        return converted

    def run_schema_checks(self, converted_tools: List[FunctionToolParam]) -> List[SchemaIssue]:
        issues: List[SchemaIssue] = []
        for entry in converted_tools:
            name = entry.get("name") or "<unknown>"
            params = entry.get("parameters")
            if params is None:
                issues.append(SchemaIssue(name, "$", "Tool parameters must be an object."))
                continue
            issues.extend(self._validate_parameters_schema(name, params))
        return issues

    def _validate_parameters_schema(self, tool: str, schema: Dict[str, Any]) -> List[SchemaIssue]:
        issues: List[SchemaIssue] = []

        if schema.get("type") != "object":
            issues.append(SchemaIssue(tool, "$", "Root schema type must be 'object'."))

        properties = schema.get("properties")
        if properties is None:
            properties = {}
            schema["properties"] = properties

        if not isinstance(properties, dict):
            issues.append(SchemaIssue(tool, "$", "'properties' must be an object."))
            return issues

        if not properties:
            if schema.get("required"):
                issues.append(
                    SchemaIssue(
                        tool,
                        "$",
                        "Schema with no properties should not declare 'required'.",
                    )
                )
            return issues

        required = schema.get("required", [])
        if not isinstance(required, list):
            issues.append(SchemaIssue(tool, "$", "'required' must be a list."))
            required = []

        for key, prop_schema in properties.items():
            path = f"$.properties.{key}"
            if not isinstance(prop_schema, dict):
                issues.append(SchemaIssue(tool, path, "Property schema must be an object."))
                continue

            prop_type = prop_schema.get("type")
            enum = prop_schema.get("enum")

            if enum and prop_type != "string":
                issues.append(SchemaIssue(tool, path, "Enum properties should have type 'string'."))

            if key not in required and not self._is_nullable(prop_schema):
                issues.append(
                    SchemaIssue(
                        tool,
                        path,
                        "Property not marked as required and not explicitly nullable; "
                        "Responses API may treat it as required. Consider adding 'required'.",
                    )
                )

        if schema.get("additionalProperties") is not False:
            issues.append(
                SchemaIssue(
                    tool,
                    "$",
                    "'additionalProperties' must be false to satisfy strict tools.",
                )
            )

        return issues

    @staticmethod
    def _is_nullable(prop_schema: Dict[str, Any]) -> bool:
        any_of = prop_schema.get("anyOf")
        if isinstance(any_of, list):
            for candidate in any_of:
                if isinstance(candidate, dict) and candidate.get("type") == "null":
                    return True
        return False

    async def run_remote_test(
        self, tools_payload: List[FunctionToolParam], *, label: str
    ) -> ToolTestResult:
        input_payload: ResponseInputParam = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are a calibration assistant. Do not execute tools; "
                            "confirm readiness."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Acknowledge receipt of tool definitions.",
                    }
                ],
            },
        ]

        request_id: Optional[str] = None
        function_call_seen = False
        primary_result: ToolTestResult | None = None
        primary_exc: BaseException | None = None
        primary_tb: TracebackType | None = None
        manager: _StreamManager | None = None
        stream_entered = False

        try:
            manager = self._remote_client().responses.stream(
                model=SETTINGS.openai_model,
                input=input_payload,
                tools=tools_payload,
                tool_choice="none",
                max_output_tokens=32,
                store=False,
            )
            stream = await manager.__aenter__()
            stream_entered = True
            async for event in stream:
                request_id = request_id or _response_id_from_event(event)
                function_call_seen = function_call_seen or _event_has_function_call(event)

                event_type = getattr(event, "type", None)
                if event_type == "response.completed":
                    primary_result = _completed_result(
                        label=label,
                        event=event,
                        request_id=request_id,
                        function_call_seen=function_call_seen,
                    )
                    break
                if event_type in {"response.failed", "response.incomplete", "error"}:
                    primary_result = _failure_result(
                        label=label,
                        message=f"Responses API returned {event_type}",
                        request_id=request_id,
                        raw_error=_event_error_message(event),
                    )
                    break

            if primary_result is None:
                primary_result = _failure_result(
                    label=label,
                    message="Responses stream ended before response.completed",
                    request_id=request_id,
                )
        except asyncio.CancelledError as exc:
            primary_exc = exc
            primary_tb = exc.__traceback__
        except Exception as exc:  # noqa: BLE001
            recovered_cancel = _active_stream_cancelled_error(exc)
            if recovered_cancel is not None:
                primary_exc = recovered_cancel
                primary_tb = recovered_cancel.__traceback__
            else:
                primary_result = _failure_result(
                    label=label,
                    message="Responses API stream failed",
                    request_id=request_id,
                    raw_error=_exception_diagnostic(exc),
                )
                primary_exc = exc
                primary_tb = exc.__traceback__
        finally:
            if manager is not None and stream_entered:
                try:
                    await manager.__aexit__(
                        type(primary_exc) if primary_exc is not None else None,
                        primary_exc,
                        primary_tb,
                    )
                except asyncio.CancelledError as exc:
                    if primary_exc is None:
                        primary_exc = exc
                        primary_tb = exc.__traceback__
                except Exception as exc:  # noqa: BLE001
                    recovered_cancel = _active_stream_cancelled_error(exc)
                    if primary_exc is None and recovered_cancel is not None:
                        primary_exc = recovered_cancel
                        primary_tb = recovered_cancel.__traceback__
                    elif primary_result is None:
                        primary_result = _failure_result(
                            label=label,
                            message="Responses API stream cleanup failed",
                            request_id=request_id,
                            raw_error=_exception_diagnostic(exc),
                        )
                    else:
                        if primary_result.success:
                            primary_result.success = False
                            primary_result.message = "Responses API stream cleanup failed"
                        primary_result.raw_error = _combine_diagnostics(
                            primary_result.raw_error,
                            f"stream cleanup failed: {_exception_diagnostic(exc)}",
                        )

        if isinstance(primary_exc, asyncio.CancelledError):
            raise primary_exc
        if primary_result is not None:
            if not primary_result.success:
                logger.error(
                    "Responses API failure for %s: %s",
                    label,
                    primary_result.raw_error or primary_result.message,
                )
            return primary_result
        if primary_exc is not None:
            logger.error(
                "Responses API failure for %s: %s",
                label,
                _exception_diagnostic(primary_exc),
            )
            return _failure_result(
                label=label,
                message="Responses API rejected the request",
                request_id=request_id,
                raw_error=_exception_diagnostic(primary_exc),
            )
        return _failure_result(
            label=label,
            message="Responses stream ended before response.completed",
            request_id=request_id,
        )

    async def validate_all_tools(
        self,
        raw_tools: List[Dict[str, Any]] | None = None,
        converted_tools: List[FunctionToolParam] | None = None,
        schema_issues: List[SchemaIssue] | None = None,
    ) -> Tuple[List[ToolTestResult], List[SchemaIssue]]:
        if raw_tools is None:
            raw_tools = await self.load_tools()
        if converted_tools is None:
            converted_tools = await self.load_converted_tools(raw_tools)
        if schema_issues is None:
            schema_issues = self.run_schema_checks(converted_tools)

        aggregated_schema: Dict[str, List[SchemaIssue]] = {}
        for issue in schema_issues:
            aggregated_schema.setdefault(issue.tool, []).append(issue)

        results: List[ToolTestResult] = []
        if not converted_tools:
            results.append(
                ToolTestResult(
                    tool="__FULL_CATALOG__",
                    success=False,
                    mode="responses",
                    message="No tools loaded for validation",
                )
            )
            return results, schema_issues

        # First, test the entire catalog
        full_result = await self.run_remote_test(converted_tools, label="__FULL_CATALOG__")
        full_result.schema_issues = aggregated_schema.get("__FULL_CATALOG__", [])
        results.append(full_result)

        # Then, test each tool individually to pinpoint failures
        for tool_entry, converted_entry in zip(raw_tools, converted_tools, strict=False):
            name = tool_entry["name"]
            single_result = await self.run_remote_test([converted_entry], label=name)
            single_result.schema_issues = aggregated_schema.get(name, [])
            results.append(single_result)

        return results, schema_issues

    def export_results(
        self,
        results: List[ToolTestResult],
        schema_issues: List[SchemaIssue],
    ) -> str:
        payload = {
            "results": [
                {
                    "tool": result.tool,
                    "success": result.success,
                    "mode": result.mode,
                    "message": result.message,
                    "request_id": result.request_id,
                    "raw_error": result.raw_error,
                    "schema_issues": [
                        {"path": issue.path, "message": issue.message}
                        for issue in result.schema_issues
                    ],
                }
                for result in results
            ],
            "schema_issues": [
                {"tool": issue.tool, "path": issue.path, "message": issue.message}
                for issue in schema_issues
            ],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)


def _convert_tool_for_responses(tool: Dict[str, Any]) -> FunctionToolParam:
    parameters = copy.deepcopy(tool["parameters"])
    properties = parameters.setdefault("properties", {})
    originally_required = set(parameters.get("required", []))
    for name, schema in properties.items():
        if name not in originally_required and not ToolValidator._is_nullable(schema):
            properties[name] = {"anyOf": [schema, {"type": "null"}]}
    parameters["required"] = list(properties)
    parameters["additionalProperties"] = False
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool["description"],
        "parameters": parameters,
        "strict": True,
    }


async def run_validation(*, remote: bool = False) -> int:
    validator = ToolValidator()
    exit_code = 0
    primary_exc: BaseException | None = None
    primary_tb: TracebackType | None = None
    cleanup_failure: BaseException | None = None
    try:
        raw_tools = await validator.load_tools()
        converted_tools = await validator.load_converted_tools(raw_tools)
        schema_issues = validator.run_schema_checks(converted_tools)
        results: List[ToolTestResult] = []
        if not converted_tools:
            results.append(
                ToolTestResult(
                    tool="__FULL_CATALOG__",
                    success=False,
                    mode="responses" if remote else "local",
                    message="No tools loaded for validation",
                )
            )
        elif remote:
            results, _ = await validator.validate_all_tools(
                raw_tools=raw_tools,
                converted_tools=converted_tools,
                schema_issues=schema_issues,
            )

        for result in results:
            status = "PASS" if result.success else "FAIL"
            logger.info("[%s] %s — %s", status, result.tool, result.message)
            for issue in result.schema_issues:
                logger.warning("  Schema issue %s: %s", issue.path, issue.message)
            if result.raw_error:
                logger.error("  Raw error: %s", result.raw_error)

        summary = validator.export_results(results, schema_issues)
        logger.info("Validation summary:\n%s", summary)
        remote_failures = sum(not result.success for result in results)
        exit_code = len(schema_issues) + remote_failures
    except BaseException as exc:
        primary_exc = exc
        primary_tb = exc.__traceback__
    finally:
        try:
            await validator.aclose()
        except BaseException as exc:  # noqa: BLE001
            cleanup_failure = exc

    if primary_exc is not None:
        if cleanup_failure is not None and not isinstance(cleanup_failure, asyncio.CancelledError):
            logger.error(
                "Validator cleanup failed after primary failure: %s",
                _exception_diagnostic(cleanup_failure),
            )
        raise primary_exc.with_traceback(primary_tb)
    if cleanup_failure is not None:
        if isinstance(cleanup_failure, asyncio.CancelledError):
            raise cleanup_failure
        logger.error("Validator cleanup failed: %s", _exception_diagnostic(cleanup_failure))
        return max(exit_code, 1)
    return exit_code


def _failure_result(
    *,
    label: str,
    message: str,
    request_id: Optional[str] = None,
    raw_error: str | None = None,
) -> ToolTestResult:
    return ToolTestResult(
        tool=label,
        success=False,
        mode="responses",
        message=message,
        request_id=request_id,
        raw_error=raw_error[:_DIAGNOSTIC_LIMIT] if raw_error is not None else None,
    )


def _completed_result(
    *,
    label: str,
    event: object,
    request_id: Optional[str],
    function_call_seen: bool,
) -> ToolTestResult:
    response = getattr(event, "response", None)
    request_id = request_id or _response_id_from_response(response)
    if response is None:
        return _failure_result(
            label=label,
            message="response.completed did not include a response",
            request_id=request_id,
        )
    if getattr(response, "status", None) != "completed":
        return _failure_result(
            label=label,
            message="response.completed carried non-completed status",
            request_id=request_id,
            raw_error="response_status",
        )
    if getattr(response, "error", None) is not None:
        return _failure_result(
            label=label,
            message="response.completed carried an error",
            request_id=request_id,
            raw_error="response_error",
        )
    if getattr(response, "incomplete_details", None) is not None:
        return _failure_result(
            label=label,
            message="response.completed carried incomplete details",
            request_id=request_id,
            raw_error="response_incomplete",
        )
    if function_call_seen or _response_has_function_call(response):
        return _failure_result(
            label=label,
            message="Responses API returned a function call despite tool_choice=none",
            request_id=request_id,
        )
    return ToolTestResult(
        tool=label,
        success=True,
        mode="responses",
        message="Accepted by Responses API",
        request_id=request_id,
    )


def _response_id_from_event(event: object) -> Optional[str]:
    event_id = getattr(event, "id", None)
    if isinstance(event_id, str):
        return event_id
    return _response_id_from_response(getattr(event, "response", None))


def _response_id_from_response(response: object) -> Optional[str]:
    if isinstance(response, dict):
        response_id = response.get("id")
    else:
        response_id = getattr(response, "id", None)
    return response_id if isinstance(response_id, str) else None


def _event_has_function_call(event: object) -> bool:
    if getattr(event, "type", None) in {
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
    }:
        return True
    item = getattr(event, "item", None)
    if _item_is_function_call(item):
        return True
    return _response_has_function_call(getattr(event, "response", None))


def _response_has_function_call(response: object) -> bool:
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return False
    return any(_item_is_function_call(item) for item in output)


def _item_is_function_call(item: object) -> bool:
    if isinstance(item, dict):
        return item.get("type") == "function_call"
    return getattr(item, "type", None) == "function_call"


def _event_error_message(event: object) -> str:
    response = getattr(event, "response", None)
    if getattr(response, "error", None) is not None:
        return "response_error"
    if getattr(response, "incomplete_details", None) is not None:
        return "response_incomplete"
    event_type = getattr(event, "type", None)
    if event_type == "error":
        return "provider_error_event"
    if event_type == "response.failed":
        return "response_failed"
    if event_type == "response.incomplete":
        return "response_incomplete"
    return "provider_event"


def _exception_diagnostic(value: object) -> str:
    if isinstance(value, str):
        return "provider_text"
    if hasattr(value, "status_code"):
        return f"{value.__class__.__name__}:http_status"[:_DIAGNOSTIC_LIMIT]
    if hasattr(value, "code"):
        return f"{value.__class__.__name__}:provider_code"[:_DIAGNOSTIC_LIMIT]
    return value.__class__.__name__[:_DIAGNOSTIC_LIMIT]


def _combine_diagnostics(primary: Optional[str], cleanup: str) -> str:
    if not primary:
        return cleanup[:_DIAGNOSTIC_LIMIT]
    return f"{primary}; {cleanup}"[:_DIAGNOSTIC_LIMIT]


def _active_stream_cancelled_error(exc: BaseException) -> asyncio.CancelledError | None:
    context = exc.__context__
    if type(context) is asyncio.CancelledError and _shares_active_async_stream_frame(exc, context):
        return context
    return None


def _shares_active_async_stream_frame(exc: BaseException, context: BaseException) -> bool:
    exc_tb = exc.__traceback__
    while exc_tb is not None:
        context_tb = context.__traceback__
        while context_tb is not None:
            if (
                exc_tb.tb_frame is context_tb.tb_frame
                and exc_tb.tb_frame.f_code is _ASYNC_STREAM_CODE
            ):
                return True
            context_tb = context_tb.tb_next
        exc_tb = exc_tb.tb_next
    return False


if __name__ == "__main__":
    raise SystemExit(1 if asyncio.run(run_validation()) else 0)
